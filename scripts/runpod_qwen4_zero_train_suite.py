#!/usr/bin/env python3
"""Autonomous `1x NVIDIA H200 (141 GB)` Orchestrator & `$25.00` Budget Watchdog
for the 4-Experiment Qwen4-35B-A3B Suite (`Exp D`, `Exp A1/A2`, `Exp B`, `Exp C`).

Hard Safety Guarantees:
  1. Verifies `0` active RunPod pods before launch (unless `--allow-existing-pods`)
     and verifies `0` active pods (`GET` check) in `finally:` after `terminate_pod`.
  2. Queries live `costPerHr` on the provisioned `141 GB` H200 pod, writes `/workspace/JOB.json`,
     installs an on-pod `timeout` + `trap self_terminate EXIT` (`podTerminate` GraphQL), AND
     runs a local 45-second watchdog enforcing `spent_usd < --max-usd` (`$25.00` default, `< $30` cap).
  3. Syncs `/workspace/results_zero_train/` + `/workspace/zero_train_suite.log` incrementally
     to `/Volumes/Mover/model-work/loopedqwen-27b-v4/runs/qwen4_zero_train_20261205/` throughout
     execution and one final time before pod teardown.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
NEXT_ROOT = Path("/Volumes/Mover/model-work/loopedqwen-next")
sys.path.insert(0, str(ROOT / "scripts"))

from runpod_v3_eval import scp_from, scp_to
from runpod_v3_smoke import (
    gql,
    read_gh_token,
    read_hf_token,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v4_open_channel import find_runpod_api_key

JST = timezone(timedelta(hours=9))


def now_jst_str() -> str:
    return datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S JST")


def list_my_pods(api_key: str) -> List[dict]:
    q = "query { myself { clientBalance pods { id name desiredStatus costPerHr } } }"
    me = gql(api_key, q)["myself"]
    print(f"[{now_jst_str()}] RunPod balance=${float(me.get('clientBalance', 0.0)):.2f} active_pods={len(me.get('pods') or [])}", flush=True)
    return list(me.get("pods") or [])


def create_h200_pod(
    api_key: str,
    *,
    gpu_type: str,
    cloud_type: str,
    image: str,
    hf_token: str,
    gh_token: str,
    ssh_pub: str,
    pod_name: str,
    volume_gb: int = 340,
) -> Tuple[str, float]:
    env = [
        {"key": "PUBLIC_KEY", "value": ssh_pub},
        {"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "1"},
        {"key": "RUNPOD_API_KEY", "value": api_key},
    ]
    if hf_token:
        env.append({"key": "HF_TOKEN", "value": hf_token})
    if gh_token:
        env.append({"key": "GITHUB_TOKEN", "value": gh_token})

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus costPerHr
      }
    }
    """
    variables = {
        "input": {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": volume_gb,
            "containerDiskInGb": 50,
            "minVcpuCount": 12,
            "minMemoryInGb": 128,
            "gpuTypeId": gpu_type,
            "name": pod_name,
            "imageName": image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "env": env,
        }
    }
    res = gql(api_key, mutation, variables)["podFindAndDeployOnDemand"]
    cost_hr = float(res.get("costPerHr") or 3.99)
    print(
        f"[{now_jst_str()}] Deployed pod {res['id']} ({res['name']}) gpu={gpu_type} ({cloud_type}) @ ${cost_hr:.2f}/h",
        flush=True,
    )
    return str(res["id"]), cost_hr


OCI_OVERLAY_PY = r"""
import json, os, re, shutil, sys, tarfile, urllib.request
from pathlib import Path

dst_sp = Path(sys.argv[1])
dst_cuda = Path(sys.argv[2])
dst_sp.mkdir(parents=True, exist_ok=True)
dst_cuda.mkdir(parents=True, exist_ok=True)
repo = "vllm/vllm-openai"
tag = "qwen4"
tok = json.loads(urllib.request.urlopen(
    f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=30
).read())["token"]
hdrs = {
    "Authorization": f"Bearer {tok}",
    "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json",
}
req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}", headers=hdrs)
m = json.loads(urllib.request.urlopen(req, timeout=30).read())
if "manifests" in m:
    amd = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")
    req2 = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{amd['digest']}", headers=hdrs)
    m = json.loads(urllib.request.urlopen(req2, timeout=30).read())

layers = m.get("layers", [])
sp_pat = re.compile(r"^usr/local/lib/python3\.14/(?:dist|site)-packages/(.+)$")
cuda_pat = re.compile(r"^usr/local/cuda(?:-13(?:\.\d+)?)?/targets/x86_64-linux/lib/(.+)$")

def _match_root(path_s):
    m1 = sp_pat.match(path_s)
    if m1:
        return dst_sp, m1.group(1)
    m2 = cuda_pat.match(path_s)
    if m2:
        return dst_cuda, m2.group(1)
    return None, ""

tmp_tar = Path("/workspace/_oci_layer.tar.gz")
for idx, lyr in enumerate(layers):
    sz_mb = lyr.get("size", 0) / (1024 ** 2)
    if sz_mb < 0.05:
        continue
    url = f"https://registry-1.docker.io/v2/{repo}/blobs/{lyr['digest']}"
    tok = json.loads(urllib.request.urlopen(
        f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=30
    ).read())["token"]
    b_req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(b_req, timeout=300) as resp, open(tmp_tar, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=8 * 1024 * 1024)
    try:
        with tarfile.open(tmp_tar, mode="r:*") as tf:
            for mem in tf:
                nm = mem.name.lstrip("./")
                root_dir, rel = _match_root(nm)
                if root_dir is None or ".wh..wh." in rel:
                    continue
                if "/.wh." in ("/" + rel):
                    wh_base = rel.rsplit(".wh.", 1)
                    target_rm = root_dir / (wh_base[0] + wh_base[1])
                    if target_rm.is_dir():
                        shutil.rmtree(target_rm, ignore_errors=True)
                    elif target_rm.exists() or target_rm.is_symlink():
                        target_rm.unlink()
                    continue
                out_path = root_dir / rel
                if mem.isdir():
                    out_path.mkdir(parents=True, exist_ok=True)
                elif mem.isfile():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if out_path.is_symlink():
                        out_path.unlink()
                    src_f = tf.extractfile(mem)
                    if src_f is not None:
                        with open(out_path, "wb") as wf:
                            shutil.copyfileobj(src_f, wf)
                        if mem.mode & 0o111:
                            os.chmod(out_path, 0o755)
                elif mem.issym():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if out_path.exists() or out_path.is_symlink():
                        out_path.unlink()
                    os.symlink(mem.linkname, out_path)
                elif mem.islnk():
                    lnk_root, lnk_rel = _match_root(mem.linkname.lstrip("./"))
                    if lnk_root is not None and (lnk_root / lnk_rel).exists():
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        if out_path.exists() or out_path.is_symlink():
                            out_path.unlink()
                        shutil.copy2(lnk_root / lnk_rel, out_path)
    except tarfile.ReadError:
        pass
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()
"""


def build_remote_bash_script(max_seconds: int, job_json_str: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:/workspace/loopedqwen-next/src:${{PYTHONPATH:-}}"

cat <<'EOF_JOB' > /workspace/JOB.json
{job_json_str}
EOF_JOB

mkdir -p /workspace/results_zero_train

mark_phase() {{
  echo "[PHASE $(date -u +%Y-%m-%dT%H:%M:%SZ)] $1" | tee -a /workspace/results_zero_train/phase_progress.log
}}

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/results_zero_train/suite.rc
  echo "[q4-suite-exit] rc=$ec at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # Give local supervisor 75 seconds (3x its 25s poll interval) to pull final logs/results before pod self-destructs
  sleep 75 || true
  python3 -c "
import json, os, urllib.request
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'qwen4-zero-train-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[q4-suite] Self-terminated pod', pid)
    except Exception as e:
        print('[q4-suite] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR=/workspace/.uv_cache
export UV_LINK_MODE=copy

mark_phase "0A_ENV_AND_VLLM_OCI_SETUP"
pip install -q --no-warn-script-location tiktoken xgrammar hf_transfer pyarrow safetensors huggingface_hub pytest || uv pip install --system tiktoken xgrammar hf_transfer pyarrow safetensors huggingface_hub pytest

cat <<'EOF_OCI' > /tmp/overlay_qwen4_vllm.py
{OCI_OVERLAY_PY}
EOF_OCI
uv venv /opt/vllm --python 3.14 --clear
python3 -u /tmp/overlay_qwen4_vllm.py /opt/vllm/lib/python3.14/site-packages /opt/vllm/cuda_lib64
for cand in /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1; do
  if [ -e "$cand" ]; then
    ln -sf "$cand" /opt/vllm/cuda_lib64/libcuda.so
    ln -sf "$cand" /opt/vllm/cuda_lib64/libcuda.so.1
    break
  fi
done
cat <<'EOF_VP' > /opt/vllm/bin/vllm-python
#!/usr/bin/env bash
NV_LIBS=$(find /opt/vllm/lib/python3.14/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: - || true)
export LD_LIBRARY_PATH="/opt/vllm/lib/python3.14/site-packages/torch/lib:${{NV_LIBS}}:/opt/vllm/cuda_lib64:${{LD_LIBRARY_PATH:-}}"
if ! /opt/vllm/bin/python -c "import hf_transfer" >/dev/null 2>&1; then
  unset HF_HUB_ENABLE_HF_TRANSFER
fi
exec /opt/vllm/bin/python "$@"
EOF_VP
chmod +x /opt/vllm/bin/vllm-python

for pkg_spec in "hf_transfer:hf_transfer" "pyarrow:pyarrow" "tiktoken:tiktoken" "xgrammar:xgrammar" "pytest:pytest"; do
  mod_name="${{pkg_spec%%:*}}"
  whl_name="${{pkg_spec##*:}}"
  if ! /opt/vllm/bin/vllm-python -c "import ${{mod_name}}" >/dev/null 2>&1; then
    uv pip install --python /opt/vllm/bin/python --no-deps "${{whl_name}}" || true
  fi
done
uv pip install --python /opt/vllm/bin/python --no-deps einops "fla-core" "flash-linear-attention" || uv pip install --python /opt/vllm/bin/python --no-deps einops "fla-core==0.4.0" "flash-linear-attention==0.4.0" || true
uv pip install --python /opt/vllm/bin/python --no-deps --reinstall /workspace/loopedqwen/vllm_looped_qwen38

mark_phase "0B_ON_POD_UNIT_TESTS_AND_DATA_PREP"
python3 /workspace/loopedqwen/tests/test_qwen4_zero_train_suite.py

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_self_edit_study.py \\
  --mode prepare-splits \\
  --out-dir /workspace/results_zero_train \\
  --sft-jsonl /workspace/assets/sft_verified_qwen4_35b.jsonl

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/curate_qwen4_v11_rows.py \\
  --in-jsonl /workspace/assets/sft_verified_qwen4_35b.jsonl \\
  --out-jsonl /workspace/sft_curated_v11.jsonl \\
  --eval-cache-dir /workspace/results_zero_train/_bench_cache \\
  --extra-eval-json /workspace/results_zero_train/all_eval_prompts.json \\
  --max-sup-tokens 2400000 \\
  --max-ret-tokens 340000 \\
  --max-val-tokens 220000 \\
  --max-row-tokens 12288

cp -f /workspace/sft_curated_v11.summary.json /workspace/results_zero_train/exp_d_curated_summary.json || true

FP8_SNAP=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen4-35B-A3B-FP8'))")
echo "[q4-suite] FP8_SNAP=$FP8_SNAP"

# ==============================================================================
# PHASE D: Surgical Qwen4-35B v1.1 SFT Fix (`100` steps, `0` CoT elision, `0` anchor dropout,
# `lam_stop=0.0`, `ce_doc_norm=sqrt`, `gate_lr_mult=60`, Dual Progressive Margin)
# ==============================================================================
mark_phase "D_SURGICAL_V11_SFT_START"

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/build_qwen4_anchor_rows.py \\
  --model-path "$FP8_SNAP" \\
  --traces-jsonl /workspace/sft_curated_v11.jsonl \\
  --out-jsonl /workspace/qwen4_v11_rows.jsonl \\
  --max-seq-len 12288 \\
  --elide-prob 0.0 \\
  --honor-row-split

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py \\
  --model-path "$FP8_SNAP" \\
  --rows-jsonl /workspace/qwen4_v11_rows.jsonl \\
  --anchor-store /workspace/anchors_qwen4_v11 \\
  --core-start 12 \\
  --max-seq-len 12288

mkdir -p /workspace/results_zero_train/exp_d_v11_sft /workspace/results_zero_train/hibana_sidecars_v11
sft_rc=0
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/train_fp8_sft.py \\
  --model-path "$FP8_SNAP" \\
  --anchor-store /workspace/anchors_qwen4_v11 \\
  --out-dir /workspace/results_zero_train/exp_d_v11_sft \\
  --warmstart-scaffold /workspace/assets/v10_ckpt_best.safetensors \\
  --core-start 12 --core-end 28 \\
  --mixer-layers 15,19,23,27 --mixer-source core_exit \\
  --coda-lora-layers 4 --gate-lora-rank 0 \\
  --delta-rms-match --freeze-lora-steps 50 --phase-b-lora-warmup 10 --steps 100 \\
  --pack-len 12288 --grad-accum 2 \\
  --lr 1.0e-4 --lora-lr 1.5e-5 --gate-lr-mult 60.0 --warmup-steps 6 \\
  --anchor-dropout 0.0 --ce-doc-norm sqrt \\
  --lam-kl 0.20 --lam-stop 0.0 --ret-frac 0.16 \\
  --prog-w-d1 0.50 --prog-m-d1 0.020 --prog-w-prev 0.25 --prog-m-prev 0.010 \\
  --train-passes 2,3 --pin-layers all \\
  --eval-every 25 --abort-check-step 50 --abort-min-loop-gain 0.0005 || sft_rc=$?

if [ -f /workspace/results_zero_train/exp_d_v11_sft/ckpt_best.safetensors ]; then
  V11_V1="/workspace/results_zero_train/exp_d_v11_sft/ckpt_best.safetensors"
  V11_V3="/workspace/results_zero_train/exp_d_v11_sft/ckpt_best_alesha_v3.safetensors"
elif [ -f /workspace/results_zero_train/exp_d_v11_sft/ckpt_0050.safetensors ]; then
  V11_V1="/workspace/results_zero_train/exp_d_v11_sft/ckpt_0050.safetensors"
  V11_V3="/workspace/results_zero_train/exp_d_v11_sft/ckpt_0050_alesha_v3.safetensors"
else
  echo "[Exp D FATAL] train_fp8_sft.py failed (rc=$sft_rc) without producing ckpt_best or ckpt_0050!"
  exit "${{sft_rc:-1}}"
fi

for TP in 2 3; do
  /opt/vllm/bin/vllm-python /workspace/loopedqwen-next/scripts/export_mlx_serve_loop.py \\
    --ckpt "$V11_V1" \\
    --out-dir "/workspace/results_zero_train/hibana_sidecars_v11/qwen4_35b_t${{TP}}" \\
    --num-passes "$TP" \\
    --cd-omega 0.0 \\
    --cd-ref first || true
done

# Reclaim ~49 GB Boundary-12 anchor disk immediately!
rm -rf /workspace/anchors_qwen4_v11 /workspace/qwen4_v11_rows.jsonl /workspace/sft_curated_v11.jsonl
mark_phase "D_SURGICAL_V11_SFT_DONE"

# ==============================================================================
# PHASE A2 + TELEMETRY: Lossless T=1 -> T=3 Floodgates vs MTP -> T=3 (`BS=1`, Same Engine)
# ==============================================================================
mark_phase "A2_FLOODGATES_AND_TELEMETRY_START"
python3 -u /workspace/loopedqwen/scripts/prepare_qwen4_35b_mlx.py \\
  --src "$FP8_SNAP" \\
  --dst /workspace/qwen4_35b_mlx_4bit

python3 -u /workspace/loopedqwen/scripts/qwen4_self_edit_study.py \\
  --mode collect-telemetry-mlx \\
  --out-dir /workspace/results_zero_train \\
  --v10-ckpt /workspace/assets/v10_ckpt_best.safetensors \\
  --v11-ckpt "$V11_V1" \\
  --mlx-model-dir /workspace/qwen4_35b_mlx_4bit

if [ -n "$V11_V3" ] && [ -f "$V11_V3" ]; then
  A2_CKPT="$V11_V3"
else
  A2_CKPT="/workspace/assets/v10_ckpt_best_alesha_v3.safetensors"
fi

python3 -u /workspace/loopedqwen/scripts/qwen4_floodgates_and_router.py \\
  --mlx-model-dir /workspace/qwen4_35b_mlx_4bit \\
  --adapter-ckpt "$A2_CKPT" \\
  --prompts-json /workspace/results_zero_train/exp_a2_prompts.json \\
  --out-json /workspace/results_zero_train/exp_a2_floodgates_summary.json \\
  --num-prompts 16 \\
  --max-tokens 384 \\
  --num-passes 3

rm -rf /workspace/qwen4_35b_mlx_4bit
mark_phase "A2_FLOODGATES_AND_TELEMETRY_DONE"

# ==============================================================================
# PHASE B + A1: 6-Knob Blind Self-Editing vs 6-Point LHS + Auto-Router + Final x 2 Seeds
# ==============================================================================
mark_phase "B_AND_A1_VLLM_T3_STUDY_START"
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_self_edit_study.py \\
  --mode t3-study \\
  --out-dir /workspace/results_zero_train \\
  --model "$FP8_SNAP" \\
  --v10-ckpt /workspace/assets/v10_ckpt_best.safetensors \\
  --v11-ckpt "$V11_V1"

mark_phase "B_AND_A1_VLLM_T1_STUDY_START"
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_self_edit_study.py \\
  --mode t1-study \\
  --out-dir /workspace/results_zero_train \\
  --model "$FP8_SNAP" \\
  --v10-ckpt /workspace/assets/v10_ckpt_best.safetensors

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_self_edit_study.py \\
  --mode finalize-scorecard \\
  --out-dir /workspace/results_zero_train
mark_phase "B_AND_A1_DONE"

# ==============================================================================
# PHASE C: Qwen4-35B Quantization Sensitivity & Mixed468 + HC-Safe G2 Rescue
# ==============================================================================
mark_phase "C_QUANT_RESCUE_START"
mkdir -p /workspace/results_zero_train/exp_c_quant

if [ ! -f /workspace/results_zero_train/exp_c_quant/quant_eval_fp8_master.json ]; then
  /opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_quant_rescue.py \\
    --action eval-vllm \\
    --model-path "$FP8_SNAP" \\
    --adapter-in "$V11_V1" \\
    --splits-json /workspace/results_zero_train/frozen_splits_data.json \\
    --arm-tag fp8_master \\
    --out-json /workspace/results_zero_train/exp_c_quant/quant_eval_fp8_master.json
fi

# Free ~56 GB FP8 snapshot + any Xet/download chunk caches before pulling master BF16 Qwen/Qwen4-35B-A3B (`[CRITICAL-4]`)!
rm -rf /workspace/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8 /workspace/.cache/huggingface/xet /workspace/.cache/huggingface/download

BF16_SNAP=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen4-35B-A3B'))")
echo "[q4-suite] BF16_SNAP=$BF16_SNAP"

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_quant_rescue.py \\
  --action eval-vllm \\
  --model-path "$BF16_SNAP" \\
  --adapter-in "$V11_V1" \\
  --splits-json /workspace/results_zero_train/frozen_splits_data.json \\
  --arm-tag bf16_master \\
  --out-json /workspace/results_zero_train/exp_c_quant/quant_eval_bf16_master.json

for QMODE in w4 mixed468 mixed468_g2; do
  FQ_DIR="/workspace/fq_${{QMODE}}"
  AD_EVAL="$V11_V1"
  EXTRA_AD_ARGS=()
  if [ "$QMODE" = "mixed468_g2" ]; then
    AD_EVAL="/workspace/results_zero_train/exp_c_quant/adapter_g2_conjugated.safetensors"
    EXTRA_AD_ARGS=(--adapter-in "$V11_V1" --adapter-out "$AD_EVAL")
  fi
  /opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_quant_rescue.py \\
    --action build \\
    --bf16-src "$BF16_SNAP" \\
    --out-dir "$FQ_DIR" \\
    --mode "$QMODE" \\
    --out-json "/workspace/results_zero_train/exp_c_quant/quant_build_${{QMODE}}.json" \\
    "${{EXTRA_AD_ARGS[@]}}"

  /opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_quant_rescue.py \\
    --action eval-vllm \\
    --model-path "$FQ_DIR" \\
    --adapter-in "$AD_EVAL" \\
    --splits-json /workspace/results_zero_train/frozen_splits_data.json \\
    --arm-tag "$QMODE" \\
    --out-json "/workspace/results_zero_train/exp_c_quant/quant_eval_${{QMODE}}.json"

  rm -rf "$FQ_DIR"
done

/opt/vllm/bin/vllm-python -u /workspace/loopedqwen/scripts/qwen4_quant_rescue.py \\
  --action summarize \\
  --results-dir /workspace/results_zero_train/exp_c_quant \\
  --out-json /workspace/results_zero_train/QUANT_RESCUE_SCORECARD.json

# Strip bulky intermediate step checkpoints before final sync so scp_from is fast (<300 MB)
rm -f /workspace/results_zero_train/exp_d_v11_sft/ckpt_0025* /workspace/results_zero_train/exp_d_v11_sft/ckpt_0075* /workspace/results_zero_train/exp_d_v11_sft/ckpt_0100* || true
rm -rf /workspace/results_zero_train/_bench_cache || true

mark_phase "ALL_FOUR_EXPERIMENTS_COMPLETE"
"""


def sync_remote_results(host: str, port: int, local_out: Path) -> None:
    """Pull compact JSON/JSONL/checkpoint results + suite log with strict SSH/SCP timeouts (`[HIGH-1]`)."""
    local_out.mkdir(parents=True, exist_ok=True)
    cmd = (
        "tar -C /workspace -czf /tmp/zero_train_sync.tgz "
        "--exclude='_bench_cache' --exclude='frozen_splits_data.json' --exclude='candidates/*.safetensors' "
        "--exclude='ckpt_0025*' --exclude='ckpt_0075*' --exclude='ckpt_0100*' "
        "results_zero_train zero_train_suite.log 2>/dev/null || true"
    )
    try:
        if ssh_run(host, port, cmd, timeout_s=60) == 0:
            tgz_local = local_out / "_sync.tgz"
            scp_rc = subprocess.call(
                [
                    "scp",
                    "-4",
                    "-i",
                    str(Path.home() / ".ssh/id_ed25519"),
                    "-P",
                    str(port),
                    "-o",
                    "ConnectTimeout=15",
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    "UserKnownHostsFile=/dev/null",
                    f"root@{host}:/tmp/zero_train_sync.tgz",
                    str(tgz_local),
                ],
                timeout=90,
            )
            if scp_rc == 0 and tgz_local.is_file():
                subprocess.call(["tar", "-xzf", str(tgz_local), "-C", str(local_out)], timeout=30)
                tgz_local.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[sync warn] {exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--pod-name", default="qwen4-zero-train-h200")
    ap.add_argument("--max-usd", type=float, default=25.0, help="Hard USD ceiling (< $30 user budget)")
    ap.add_argument("--volume-gb", type=int, default=340)
    ap.add_argument(
        "--local-out",
        type=Path,
        default=ROOT / "runs" / "qwen4_zero_train_20261205",
    )
    ap.add_argument("--allow-existing-pods", action="store_true")
    args = ap.parse_args()

    api_key = find_runpod_api_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    existing = list_my_pods(api_key)
    if existing and not args.allow_existing_pods:
        raise RuntimeError(f"Refusing to launch while {len(existing)} RunPod pod(s) already exist: {existing}")

    v10_ckpt = ROOT / "runs/qwen4_35b_v41/hf_release_stage/ckpt_best.safetensors"
    v10_json = ROOT / "runs/qwen4_35b_v41/hf_release_stage/ckpt_best.json"
    sft_traces = ROOT / "runs/qwen4_35b_v41/qwen4_35b_v41/data/sft_verified_qwen4_35b.jsonl"
    for req_p in (v10_ckpt, v10_json, sft_traces):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required local asset: {req_p}")

    args.local_out.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("NVIDIA H200 NVL", "SECURE"),
        ("NVIDIA H200 NVL", "COMMUNITY"),
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200", "SECURE"),
    ]

    pod_id = ""
    host = ""
    port = 0
    cost_hr = 3.99
    t_deploy = time.time()

    try:
        for _round in range(10):
            for gpu_type, cloud_type in candidates:
                try:
                    cand_id, cand_cost = create_h200_pod(
                        api_key,
                        gpu_type=gpu_type,
                        cloud_type=cloud_type,
                        image=args.image,
                        hf_token=hf_token,
                        gh_token=gh_token,
                        ssh_pub=ssh_pub,
                        pod_name=args.pod_name,
                        volume_gb=args.volume_gb,
                    )
                    pod_id = cand_id  # Immediately bind `pod_id` so KeyboardInterrupt/BaseException always cleans up!
                except Exception as exc:
                    print(f"[{now_jst_str()}] {gpu_type} ({cloud_type}) unavailable: {str(exc)[:140]}", flush=True)
                    continue

                if cand_cost > 4.50:
                    print(f"[{now_jst_str()}] Rate ${cand_cost:.2f}/h > $4.50/h cap; terminating {cand_id}", flush=True)
                    terminate_pod(api_key, cand_id)
                    pod_id = ""
                    continue

                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=240)
                    preflight_ok = False
                    for _ in range(6):
                        rc = ssh_run(
                            cand_host,
                            cand_port,
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c \""
                            "import os, subprocess, time, mlx.core as mx; "
                            "a=mx.ones((128,128)); mx.eval(a@a); "
                            "out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip().split(','); "
                            "vram_mb=int(out[0].strip()); drv=int(out[1].strip().split('.')[0]); "
                            "assert vram_mb>=135000, f'VRAM {vram_mb}MB < 135GB'; "
                            "assert drv>=580, f'driver {drv}<580'; "
                            "ram_gb=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/(1024**3); "
                            "assert ram_gb>=96, f'RAM {ram_gb:.1f}GB<96GB'; "
                            "print(f'H200_PREFLIGHT_OK vram_mb={vram_mb} drv={drv} ram_gb={ram_gb:.0f}')\"",
                            timeout_s=45,
                        )
                        if rc == 0:
                            preflight_ok = True
                            break
                        time.sleep(5)
                    if not preflight_ok:
                        raise RuntimeError("H200 preflight gate failed")
                    host, port, cost_hr = cand_host, cand_port, cand_cost
                    t_deploy = time.time()
                    break
                except Exception as exc:
                    print(f"[{now_jst_str()}] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                        pod_id = ""
                    except Exception:
                        pass
            if pod_id:
                break
            time.sleep(20)

        if not pod_id:
            raise RuntimeError("Could not provision a healthy 141 GB NVIDIA H200 pod")

        # Reserve $0.60 safety buffer inside max_seconds so self_terminate + final sync complete cleanly < max_usd
        usable_usd = max(5.0, args.max_usd - 0.60)
        max_seconds = int((usable_usd / max(cost_hr, 0.50)) * 3600)
        job_meta: Dict[str, object] = {
            "pod_id": pod_id,
            "started_at_jst": now_jst_str(),
            "started_epoch": round(t_deploy, 2),
            "cost_per_hr_usd": cost_hr,
            "max_usd": args.max_usd,
            "max_seconds": max_seconds,
            "owner": "qwen4_zero_train_suite",
        }
        (args.local_out / "JOB.json").write_text(json.dumps(job_meta, indent=2), encoding="utf-8")
        print(
            f"[{now_jst_str()}] H200 {pod_id} ready at {host}:{port} (${cost_hr:.2f}/h, max_runtime={max_seconds/3600:.2f}h for ${args.max_usd:.2f} cap)",
            flush=True,
        )

        # Clone base repos & upload all updated local files + compressed SFT traces + v1.0 checkpoint
        clone_cmd = (
            "set -euo pipefail\n"
            "if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi\n"
            "if [ -r /proc/1/environ ]; then\n"
            "  eval \"$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')\" || true\n"
            "fi\n"
            "rm -rf /workspace/loopedqwen /workspace/loopedqwen-next /workspace/assets\n"
            "git clone --depth 1 https://github.com/jasontitus/loopedqwen.git /workspace/loopedqwen\n"
            "git clone --depth 1 https://github.com/jasontitus/loopedqwen-next.git /workspace/loopedqwen-next\n"
            "mkdir -p /workspace/loopedqwen/tests /workspace/loopedqwen/scripts /workspace/assets\n"
        )
        assert ssh_run(host, port, clone_cmd, timeout_s=180) == 0, "Failed cloning repos on H200"

        lq_files = [
            "qwen4_chat_utils.py",
            "qwen4_exp_mlx.py",
            "looped_qwen38_flash.py",
            "looped_head_optim.py",
            "speculative.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "scripts/__init__.py",
            "scripts/prepare_qwen4_35b_mlx.py",
            "scripts/build_qwen4_anchor_rows.py",
            "scripts/curate_qwen4_v11_rows.py",
            "scripts/qwen4_floodgates_and_router.py",
            "scripts/qwen4_self_edit_study.py",
            "scripts/qwen4_quant_rescue.py",
            "scripts/vllm_eval_v4_six_arm.py",
            "scripts/verify_zero_contamination.py",
            "tests/test_qwen4_zero_train_suite.py",
        ]
        for rel in lq_files:
            assert scp_to(host, port, str(ROOT / rel), f"/workspace/loopedqwen/{rel}") == 0, f"scp failed: {rel}"

        next_files = [
            "src/looped_qwen_next/loop_math.py",
            "src/looped_qwen_next/model.py",
            "scripts/produce_fp8_anchors.py",
            "scripts/train_fp8_sft.py",
        ]
        for rel in next_files:
            assert scp_to(host, port, str(NEXT_ROOT / rel), f"/workspace/loopedqwen-next/{rel}") == 0, f"scp failed: {rel}"

        # Upload v1.0 ckpt_best + json + gzip-compressed sft_verified_qwen4_35b.jsonl
        assert scp_to(host, port, str(v10_ckpt), "/workspace/assets/v10_ckpt_best.safetensors") == 0
        assert scp_to(host, port, str(v10_json), "/workspace/assets/v10_ckpt_best.json") == 0
        with tempfile.NamedTemporaryFile(suffix=".jsonl.gz", delete=False) as tf_gz:
            gz_path = Path(tf_gz.name)
        try:
            with sft_traces.open("rb") as f_in, gzip.open(gz_path, "wb", compresslevel=5) as f_out:
                shutil.copyfileobj(f_in, f_out)
            assert scp_to(host, port, str(gz_path), "/workspace/assets/sft_verified_qwen4_35b.jsonl.gz") == 0
            assert ssh_run(host, port, "gunzip -f /workspace/assets/sft_verified_qwen4_35b.jsonl.gz", timeout_s=60) == 0
        finally:
            gz_path.unlink(missing_ok=True)

        # Write & launch remote master runner under `timeout` in background so SSH blips never abort GPU work
        remote_sh = build_remote_bash_script(max_seconds, json.dumps(job_meta, indent=2))
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as tf_sh:
            tf_sh.write(remote_sh)
            sh_local = Path(tf_sh.name)
        try:
            assert scp_to(host, port, str(sh_local), "/workspace/run_zero_train_suite.sh") == 0
        finally:
            sh_local.unlink(missing_ok=True)

        launch_cmd = (
            "chmod +x /workspace/run_zero_train_suite.sh && "
            "python3 -c \""
            "import subprocess, time; "
            "lf = open('/workspace/zero_train_suite.log', 'wb'); "
            f"p = subprocess.Popen(['timeout', '--signal=TERM', '{max_seconds}', 'bash', '/workspace/run_zero_train_suite.sh'], "
            "stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True); "
            "lf.close(); "
            "open('/workspace/zero_train_suite.pid', 'w').write(str(p.pid)); "
            "time.sleep(1.5); "
            "assert p.poll() is None, f'Suite exited immediately: {p.returncode}'; "
            "print('LAUNCHED_PID', p.pid)\""
        )
        assert ssh_run(host, port, launch_cmd, timeout_s=30) == 0, "Failed launching remote suite"
        print(f"[{now_jst_str()}] Remote suite launched! Starting 45s budget watchdog + incremental sync...", flush=True)

        last_sync = 0.0
        suite_exit_code = 0
        while True:
            time.sleep(25)
            elapsed_hr = (time.time() - t_deploy) / 3600.0
            spent_usd = elapsed_hr * cost_hr

            if spent_usd >= args.max_usd:
                print(
                    f"[{now_jst_str()}] HARD BUDGET WATCHDOG TRIGGERED (${spent_usd:.2f} >= ${args.max_usd:.2f})! Syncing & terminating immediately...",
                    flush=True,
                )
                sync_remote_results(host, port, args.local_out)
                suite_exit_code = 124
                break

            try:
                probe_rc = ssh_run(
                    host,
                    port,
                    "echo \"--- [WATCHDOG] $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo 'no-gpu') ---\" && "
                    "tail -n 4 /workspace/results_zero_train/phase_progress.log 2>/dev/null || true && "
                    "tail -n 8 /workspace/zero_train_suite.log 2>/dev/null || true",
                    timeout_s=30,
                )
            except Exception as exc:
                probe_rc = -1
                print(f"[{now_jst_str()}] Transient SSH probe timeout/error ({exc}); continuing watchdog...", flush=True)

            print(
                f"[{now_jst_str()}] Watchdog: elapsed={elapsed_hr*60:.1f}m spent=${spent_usd:.2f}/${args.max_usd:.2f} (ssh_rc={probe_rc})",
                flush=True,
            )

            if time.time() - last_sync >= 180.0:
                sync_remote_results(host, port, args.local_out)
                last_sync = time.time()

            try:
                done_rc = ssh_run(host, port, "test -f /workspace/results_zero_train/suite.rc", timeout_s=20)
            except Exception:
                done_rc = 1
            if done_rc == 0:
                print(f"[{now_jst_str()}] Remote suite finished! Pulling final results before teardown...", flush=True)
                sync_remote_results(host, port, args.local_out)
                rc_file = args.local_out / "results_zero_train" / "suite.rc"
                if rc_file.is_file():
                    try:
                        suite_exit_code = int(rc_file.read_text(encoding="utf-8").strip())
                    except ValueError:
                        suite_exit_code = 1
                break

            try:
                live_pods = [p for p in gql(api_key, "query { myself { pods { id } } }")["myself"]["pods"] if p["id"] == pod_id]
                if not live_pods:
                    print(f"[{now_jst_str()}] Pod {pod_id} already self-terminated.", flush=True)
                    pod_id = ""
                    break
            except Exception as exc:
                print(f"[watchdog gql warn] {exc}", flush=True)

        if suite_exit_code != 0:
            raise RuntimeError(f"Remote suite exited with non-zero rc={suite_exit_code}; check {args.local_out / 'zero_train_suite.log'}")

    finally:
        if pod_id:
            print(f"[{now_jst_str()}] Terminating pod {pod_id}...", flush=True)
            for _ in range(5):
                try:
                    terminate_pod(api_key, pod_id)
                except Exception as exc:
                    print(f"[teardown warn] {exc}", flush=True)
                time.sleep(4)
                rem = [p for p in list_my_pods(api_key) if p["id"] == pod_id]
                if not rem:
                    print(f"[{now_jst_str()}] Confirmed pod {pod_id} terminated (`0` billing).", flush=True)
                    break


if __name__ == "__main__":
    main()
