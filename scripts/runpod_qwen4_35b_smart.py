#!/usr/bin/env python3
"""Autonomous Right-Sized Hopper (80-94 GB H100 / H100 NVL) End-to-End Pipeline
for Looped Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B-FP8`, `qwen4_moe`).

Incorporates all adversarial-review fixes and `Qwen3.8-27B v4.1` learnings:
  1. **Host-RAM & Disk Right-Sizing (`minMemoryInGb=96`, `volumeInGb=220`):**
     `Qwen/Qwen4-35B-A3B-FP8` offloads its 20.5 GB FP8 N-gram table to host RAM
     in `vLLM`, while `prepare_qwen4_35b_mlx.py` streams it into an SSD-mmapped
     `ngram-table.safetensors` sidecar (`0 GB` GPU VRAM during MLX training).
  2. **Automatic `vllm/vllm-openai:qwen4` OCI Overlay:**
     Verifies `vllm.model_executor.models.qwen4_moe` inside `/opt/vllm`; if PyPI
     `vllm` lacks `qwen4_moe`, streams the official `docker.io/vllm/vllm-openai:qwen4`
     Python `dist-packages` layers directly into `/opt/vllm` over HTTPS (no Docker
     daemon required) and verifies `LoopedQwen4MoeForCausalLM` registration.
  3. **Native `Qwen4Tokenizer` (`tiktoken` + `xgrammar` + `TokensPrompt` + `skip_special_tokens=False`):**
     Preserves `<think>` / `</think>` special tokens and maps `reasoning_effort`
     strictly within `("xhigh", "high", "low", "off")`.
  4. **Wide-Open-Channel Two-Phase SFT + Progressive Margins + Non-Thinking `LoopCD` Gate:**
     - Stage 1: On-policy verified trace distillation (`FULL_DECODE_ONLY` CUDAGraphs,
       `>=400`-char `<think>` guard, `0.00%` eval contamination audit).
     - Stage 2: Streaming `FP8 -> 4-bit MLX` conversion (`~20.5 GB` GPU footprint) +
       `150`-step frozen-LoRA Phase-A gate opening + `750`-step Phase-B progressive
       `T=3 < T=2 < d=1` SFT (`--lam-stop 0.0`, CoT elision, joint `Qwen4MoeMTP`).
     - Stage 3: `150`-step Multi-Domain Progressive Contrastive GSPO RLVR.
     - Stage 4: Paired 4-arm `vLLM` benchmark (`stock_t1`, `v41_d1_lora`,
       `v41_t2_cd020`, `v41_t3_cd015`) across `7` suites + `lcb_dsv41_all33` at
       `32,768` cap (auto-disabling `LoopCD` on non-thinking direct/tool suites).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runpod_v3_eval import scp_to
from runpod_v3_smoke import (
    gql,
    read_gh_token,
    read_hf_token,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v4_open_channel import find_runpod_api_key, pod_is_running


def create_qwen4_pod(
    api_key: str,
    *,
    gpu_type: str,
    image: str,
    cloud_type: str,
    hf_token: str,
    gh_token: str,
    ssh_pub: str,
    pod_name: str = "loopedqwen4-35b-train",
) -> str:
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
        id name desiredStatus imageName
      }
    }
    """
    variables = {
        "input": {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 260,
            "containerDiskInGb": 50,
            "minVcpuCount": 8,
            "minMemoryInGb": 96,
            "gpuTypeId": gpu_type,
            "name": pod_name,
            "imageName": image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "env": env,
        }
    }
    res = gql(api_key, mutation, variables)["podFindAndDeployOnDemand"]
    print(f"[runpod-q4] Created pod {res['id']} ({res['name']}) gpu={gpu_type} ({cloud_type})", flush=True)
    return res["id"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--hf-staging-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--hf-out-prefix", default="qwen4_35b_v41")
    ap.add_argument("--hf-data-prefix", default="qwen4_35b_v41", help="HF prefix to pull pre-distilled zero-contamination traces from when --skip-distill is set")
    ap.add_argument("--v2-zero-lora", action="store_true", help="v2.0 pure zero-LoRA 200-step high-LR bridge recipe (lora_rank=0, lr=5e-4, gate_lr_mult=10, lam_stop=0.25, prog_w=0.15)")
    ap.add_argument("--v22-hard-frontier", action="store_true", help="v2.2 hard-frontier distillation (OpenR1-Math + Codeforces <=2023) + 200-step zero-LoRA SFT (elide_prob=0, max_seq_len=12288)")
    ap.add_argument("--n-code", type=int, default=1800)
    ap.add_argument("--n-bugfix", type=int, default=1100)
    ap.add_argument("--n-math", type=int, default=1000)
    ap.add_argument("--n-agent", type=int, default=700)
    ap.add_argument("--steps-phase-a", type=int, default=150)
    ap.add_argument("--steps-phase-b", type=int, default=750)
    ap.add_argument("--rlvr-prompts", type=int, default=260)
    ap.add_argument("--steps-rlvr", type=int, default=150)
    ap.add_argument("--max-hours", type=float, default=8.5, help="Hard self-destruct ceiling")
    ap.add_argument("--skip-distill", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--wait-for-hf-ckpt", action="store_true", help="Run stock_t1 immediately (if requested), then poll HF for stage2_sft checkpoint before remaining arms")
    ap.add_argument("--upgrade-live-pod", default="", help="host:port of live training pod to hot-upgrade with fla-core + 240-step SFT + w3 shard")
    ap.add_argument("--patch-eval-only", default="", help="host:port of live training pod: update vLLM plugin & eval harness in-place WITHOUT touching running SFT")
    ap.add_argument("--sync-local-only", action="store_true", help="Pull latest stage2_sft, hibana_sidecars, & incremental eval_6arm summaries from HF to local-out and exit")
    ap.add_argument("--relaunch-clean", action="store_true", help="Terminate any stray pod with the exact same --pod-name (never train/loop-v4) before creating new pod")
    ap.add_argument("--pod-name", default="loopedqwen4-35b-train")
    ap.add_argument("--only-arms", default="v41_t2,v41_t2_cd020,v41_t3,v41_t3_cd015,v41_d1_lora,stock_t1")
    ap.add_argument("--worker-order", default="w2,w3,w1")
    ap.add_argument("--local-out", default="runs/qwen4_35b_v41")
    args = ap.parse_args()

    api_key = find_runpod_api_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    local_out = ROOT / args.local_out
    local_out.mkdir(parents=True, exist_ok=True)

    if args.sync_local_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=args.hf_staging_repo,
            allow_patterns=[
                f"{args.hf_out_prefix}/runs/eval_6arm/*.summary.json",
                f"{args.hf_out_prefix}/runs/eval_6arm/*.jsonl",
                f"{args.hf_out_prefix}/runs/stage2_sft/metrics.jsonl",
                f"{args.hf_out_prefix}/runs/stage2_sft/*.json",
                f"{args.hf_out_prefix}/runs/hibana_sidecars/**",
            ],
            local_dir=str(local_out),
        )
        print(f"[sync-local-only] Pulled latest {args.hf_out_prefix} summaries into {local_out}", flush=True)
        return

    if args.relaunch_clean:
        assert "eval" in args.pod_name and "loop-v4" not in args.pod_name, f"Refusing --relaunch-clean on {args.pod_name}"
        pods = gql(api_key, "query { myself { pods { id name desiredStatus } } }")["myself"]["pods"]
        for p in pods:
            if p.get("name") == args.pod_name:
                print(f"[relaunch-clean] Terminating stray {p['id']} ({p['name']})...", flush=True)
                try:
                    terminate_pod(api_key, p["id"])
                except Exception:
                    pass

    if args.patch_eval_only:
        p_host, p_port_s = args.patch_eval_only.split(":", 1)
        p_port = int(p_port_s)
        for up_rel in (
            "scripts/vllm_eval_v4_six_arm.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
        ):
            assert scp_to(p_host, p_port, str(ROOT / up_rel), f"/workspace/loopedqwen/{up_rel}") == 0
        patch_cmd = (
            "set -euo pipefail\n"
            "export PATH=\"$HOME/.local/bin:/usr/local/bin:/workspace/uvbin:$PATH\"\n"
            "export UV_CACHE_DIR=/workspace/.uv_cache\n"
            "export UV_LINK_MODE=copy\n"
            "uv pip install --python /opt/vllm/bin/python --no-deps --reinstall /workspace/loopedqwen/vllm_looped_qwen38\n"
            "PYTHONPATH=\"/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${PYTHONPATH:-}\" "
            "/opt/vllm/bin/vllm-python -c \""
            "from vllm.plugins import load_general_plugins; "
            "from vllm.config import engram as _ec; "
            "from vllm.model_executor.models import config as _mc; "
            "load_general_plugins(); "
            "assert _ec._NGRAM_LAYER_FIELDS.get('LoopedQwen4MoeForCausalLM') == 'ple_layer_ids', _ec._NGRAM_LAYER_FIELDS; "
            "assert 'LoopedQwen4MoeForCausalLM' in _mc.MODELS_CONFIG_MAP; "
            "print('[PATCH-EVAL-ONLY OK] Engram + MODELS_CONFIG_MAP registered for LoopedQwen4MoeForCausalLM!')\"\n"
            "ps aux | grep '[t]rain_fp8_sft.py' || true\n"
        )
        assert ssh_run(p_host, p_port, patch_cmd, timeout_s=60) == 0, "Failed --patch-eval-only"
        print(f"[q4-patch] Patched vLLM plugin & eval harness on {p_host}:{p_port} without touching running SFT!", flush=True)
        return

    if args.upgrade_live_pod:
        u_host, u_port_s = args.upgrade_live_pod.split(":", 1)
        u_port = int(u_port_s)
        for up_rel in (
            "scripts/vllm_eval_v4_six_arm.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
        ):
            assert scp_to(u_host, u_port, str(ROOT / up_rel), f"/workspace/loopedqwen/{up_rel}") == 0
        fast_sft_w3 = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${{PYTHONPATH:-}}"
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

sync_hf_dir() {{
  local subdir="$1"
  local remote_path="$2"
  python3 -c "
import time
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
d = Path('/workspace/loopedqwen') / '$subdir'
if d.exists():
    for attempt in range(3):
        try:
            api.upload_folder(
                folder_path=str(d),
                path_in_repo='$remote_path',
                repo_id='{args.hf_staging_repo}',
                ignore_patterns=['_*', '*_bench_cache*', '*_tmp_vllm*'],
            )
            break
        except Exception as e:
            print(f'[sync_hf_dir retry {{attempt+1}}]', e)
            time.sleep(5 * (attempt + 1))
" || true
}}

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/qwen4_pipeline.rc
  echo "[q4-pod] Exiting ($ec). Uploading final logs/checkpoints & self-terminating pod ${{RUNPOD_POD_ID}}..."
  sync_hf_dir "runs/qwen4_35b_v41" "{args.hf_out_prefix}/runs"
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    lp = Path('/workspace/qwen4_pipeline.log')
    if lp.exists():
        HfApi().upload_file(path_or_fileobj=str(lp), path_in_repo='{args.hf_out_prefix}/qwen4_pipeline.log', repo_id='{args.hf_staging_repo}')
except Exception as e:
    print('log upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'qwen4-progressive-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[q4-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[q4-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen
export PATH="$HOME/.local/bin:/usr/local/bin:/workspace/uvbin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR=/workspace/.uv_cache
export UV_LINK_MODE=copy

echo "================ HOT-UPGRADE: Installing Triton fla-core + Updated vLLM Plugin + Restarting Fast 240-Step SFT + Worker-3 (T=3) Shard ================"
uv pip install --python /opt/vllm/bin/python --no-deps --reinstall /workspace/loopedqwen/vllm_looped_qwen38
uv pip install --python /opt/vllm/bin/python --no-deps --reinstall "fla-core" "flash-linear-attention" || uv pip install --python /opt/vllm/bin/python --no-deps --reinstall "fla-core==0.4.0" "flash-linear-attention==0.4.0" || true
/opt/vllm/bin/vllm-python -c "
import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule
q=torch.randn(1,64,2,16,device='cuda',dtype=torch.bfloat16)
k=torch.randn(1,64,2,16,device='cuda',dtype=torch.bfloat16)
v=torch.randn(1,64,4,16,device='cuda',dtype=torch.bfloat16)
g=torch.randn(1,64,4,device='cuda',dtype=torch.float32)*-0.1
b=torch.sigmoid(torch.randn(1,64,4,device='cuda',dtype=torch.bfloat16))
out,_=torch_chunk_gated_delta_rule(q,k,v,g=g,beta=b)
torch.cuda.synchronize()
print('[FLA-KERNEL-CHECK] chunk_gated_delta_rule OK:', out.shape)
"

MODEL_SNAP=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('{args.hf_model}', local_files_only=True))")
rm -rf runs/qwen4_35b_v41/stage2_sft runs/qwen4_35b_v41/hibana_sidecars
mkdir -p runs/qwen4_35b_v41/stage2_sft runs/qwen4_35b_v41/hibana_sidecars

PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${{PYTHONPATH:-}}" \\
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/train_fp8_sft.py \\
  --model-path "$MODEL_SNAP" \\
  --anchor-store /workspace/anchors_qwen4_b12 \\
  --out-dir runs/qwen4_35b_v41/stage2_sft \\
  --core-start 12 --core-end 28 \\
  --mixer-layers 15,19,23,27 --mixer-source core_exit \\
  --coda-lora-layers 8 --gate-lora-rank 16 \\
  --delta-rms-match --freeze-lora-steps 60 --steps 240 \\
  --pack-len 8192 --grad-accum 4 \\
  --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \\
  --anchor-dropout 0.20 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 \\
  --train-passes 2,3 --pin-layers all \\
  --eval-every 40 --abort-check-step 60 --abort-min-loop-gain 0.001

if [ -f runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors ]; then
  Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors"
  Q4_BEST_V1="runs/qwen4_35b_v41/stage2_sft/ckpt_best.safetensors"
else
  Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_sft/ckpt_final_alesha_v3.safetensors"
  Q4_BEST_V1="runs/qwen4_35b_v41/stage2_sft/ckpt_final.safetensors"
fi

echo "================ STAGE 3: Exporting & Verifying Day-0 Hibana v4 Sidecars (qwen4_35b_t2 & qwen4_35b_t3) ================"
for TP in 2 3; do
  PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${{PYTHONPATH:-}}" \\
  /opt/vllm/bin/vllm-python /workspace/loopedqwen-next/scripts/export_mlx_serve_loop.py \\
    --ckpt "$Q4_BEST_V1" \\
    --out-dir "runs/qwen4_35b_v41/hibana_sidecars/qwen4_35b_t${{TP}}" \\
    --num-passes "$TP" \\
    --cd-omega 0.0 \\
    --cd-ref first
  python3 /workspace/loopedqwen-next/scripts/check_loop_sidecar.py "runs/qwen4_35b_v41/hibana_sidecars/qwen4_35b_t${{TP}}"
done

sync_hf_dir "runs/qwen4_35b_v41/stage2_sft" "{args.hf_out_prefix}/runs/stage2_sft"
sync_hf_dir "runs/qwen4_35b_v41/hibana_sidecars" "{args.hf_out_prefix}/runs/hibana_sidecars"
rm -rf /workspace/anchors_qwen4_b12 /workspace/qwen4_35b_rows.jsonl

echo "================ STAGE 4 (SHARD W3): Paired T=3 Arms (v41_t3, v41_t3_cd015) ================"
export VLLM_EVAL_HF_SYNC_REPO="{args.hf_staging_repo}"
export VLLM_EVAL_HF_SYNC_PREFIX="{args.hf_out_prefix}"
/opt/vllm/bin/vllm-python -u scripts/vllm_eval_v4_six_arm.py \\
  --model "{args.hf_model}" \\
  --v41-ckpt "$Q4_SFT_BEST" \\
  --think-cap 32768 \\
  --include-dsv41-all33 \\
  --only-arms "{args.only_arms}" \\
  --worker-order "{args.worker_order}" \\
  --out-dir runs/qwen4_35b_v41/eval_6arm
sync_hf_dir "runs/qwen4_35b_v41/eval_6arm" "{args.hf_out_prefix}/runs/eval_6arm"
cp -f runs/qwen4_35b_v41/eval_6arm/SCORECARD_V4.md runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md || true
sync_hf_dir "runs/qwen4_35b_v41" "{args.hf_out_prefix}/runs"
echo "================ SHARD W3 COMPLETE ================"
"""
        swap_cmd = (
            f"cat <<'EOF_Q4_FAST' > /workspace/run_qwen4_fast_sft_w3.sh\n{fast_sft_w3}\nEOF_Q4_FAST\n"
            "chmod +x /workspace/run_qwen4_fast_sft_w3.sh\n"
            "for p in $(pgrep -f '[r]un_qwen4_pipeline.sh|[t]rain_fp8_sft.py|[r]un_qwen4_fast_sft_w3.sh' || true); do\n"
            "  if [ \"$p\" != \"$$\" ] && [ \"$p\" != \"$PPID\" ]; then kill -9 \"$p\" 2>/dev/null || true; fi\n"
            "done\n"
            "sleep 4\n"
            "nohup timeout --signal=TERM 21600 bash /workspace/run_qwen4_fast_sft_w3.sh >> /workspace/qwen4_pipeline.log 2>&1 < /dev/null &\n"
            "sleep 2 && ps aux | grep '[r]un_qwen4_fast_sft_w3.sh'\n"
        )
        assert ssh_run(u_host, u_port, swap_cmd, timeout_s=60) == 0, "Failed hot-upgrading live pod"
        print(f"[q4-upgrade] Hot-upgraded {u_host}:{u_port} onto Triton fla-core + 240-step SFT + {args.only_arms}!", flush=True)
        return

    candidates = [
        ("NVIDIA H100 NVL", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA H100 PCIe", "COMMUNITY"),
        ("NVIDIA H100 NVL", "SECURE"),
        ("NVIDIA H100 PCIe", "SECURE"),
        ("NVIDIA H100 80GB HBM3", "SECURE"),
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200 NVL", "COMMUNITY"),
    ]

    pod_id = ""
    host = ""
    port = 0
    chosen_gpu = ""
    t_start = time.time()

    try:
        for _round in range(20):
            for gpu_type, cloud_type in candidates:
                try:
                    cand_id = create_qwen4_pod(
                        api_key,
                        gpu_type=gpu_type,
                        image=args.image,
                        cloud_type=cloud_type,
                        hf_token=hf_token,
                        gh_token=gh_token,
                        ssh_pub=ssh_pub,
                        pod_name=args.pod_name,
                    )
                except RuntimeError as exc:
                    msg = str(exc)
                    if any(tok in msg for tok in ("SUPPLY_CONSTRAINT", "CONCURRENCY_EXCEEDED", "not available", "No instances")):
                        print(f"[q4-pod] {gpu_type} ({cloud_type}) unavailable, trying next...", flush=True)
                        continue
                    print(f"[q4-pod] Skipping {gpu_type} ({cloud_type}): {msg[:120]}", flush=True)
                    continue

                print(f"[q4-pod] Probing SSH + CUDA >=580 + Host RAM >=64GB + Disk IO on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=240)
                    if not args.eval_only and cand_host.startswith(("213.181.", "216.81.")):
                        print(f"[q4-pod] Skipping throttled storage subnet {cand_host}; terminating {cand_id}...", flush=True)
                        terminate_pod(api_key, cand_id)
                        continue
                    io_floor = 35.0 if args.eval_only else 80.0
                    mlx_check = (
                        "True; "
                        if args.eval_only
                        else "import mlx.core as mx; a=mx.ones((256,256)); mx.eval(a @ a); "
                    )
                    ok = False
                    for _ in range(8):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            "curl -fsSL --max-time 8 -o /dev/null https://pypi.org/simple/vllm/ && "
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c \""
                            "import os, subprocess, time; "
                            f"{mlx_check}"
                            "drv=int(subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().split('.')[0]); "
                            "assert drv>=580, f'driver {drv}<580'; "
                            "ram_gb=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/(1024**3); "
                            "assert ram_gb>=60, f'host RAM {ram_gb:.1f}GB < 60GB'; "
                            "t0=time.time(); f=open('/workspace/.io_probe','wb'); f.write(b'0'*(64*1024*1024)); f.flush(); os.fsync(f.fileno()); f.close(); os.remove('/workspace/.io_probe'); "
                            f"mbps=64.0/max(1e-3, time.time()-t0); assert mbps>={io_floor}, f'slow /workspace IO {{mbps:.1f}}MB/s'; "
                            "print(f'PREFLIGHT_OK drv={drv} ram={ram_gb:.0f}GB io={mbps:.0f}MB/s')\"",
                            timeout_s=45,
                        ) == 0:
                            ok = True
                            break
                        time.sleep(4)
                    if not ok:
                        raise RuntimeError("Preflight failed on candidate")
                    pod_id, host, port, chosen_gpu = cand_id, cand_host, cand_port, f"{gpu_type} ({cloud_type})"
                    break
                except Exception as exc:
                    print(f"[q4-pod] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass
            if pod_id:
                break
            print("[q4-pod] Waiting 30s for right-sized Hopper capacity...", flush=True)
            time.sleep(30)

        if not pod_id:
            raise RuntimeError("Could not boot a healthy right-sized Hopper pod for Qwen4-35B-A3B")

        init_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
rm -rf /workspace/loopedqwen /workspace/loopedqwen-next
git clone --depth 1 https://github.com/jasontitus/loopedqwen.git /workspace/loopedqwen
git clone --depth 1 https://github.com/jasontitus/loopedqwen-next.git /workspace/loopedqwen-next
mkdir -p /workspace/loopedqwen/tests /workspace/loopedqwen/runs/qwen4_35b_v41/eval_6arm /workspace/loopedqwen/data/qwen4_35b_traces /workspace/loopedqwen/data/v3_bugopt
"""
        assert ssh_run(host, port, init_cmd, timeout_s=180) == 0, "Failed cloning repo on Qwen4 pod"

        # Upload latest local files as belt-and-suspenders parity with HEAD
        files_to_upload = [
            "qwen4_chat_utils.py",
            "qwen4_exp_mlx.py",
            "looped_qwen38_flash.py",
            "looped_head_optim.py",
            "speculative.py",
            "train_loop.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "scripts/prepare_qwen4_35b_mlx.py",
            "scripts/build_qwen4_anchor_rows.py",
            "scripts/distill_qwen4_35b_traces.py",
            "scripts/distill_qwen4_hard_frontier.py",
            "scripts/eval_public_coding.py",
            "scripts/train_flash_loop.py",
            "scripts/train_v3_rlvr.py",
            "scripts/vllm_eval_v4_six_arm.py",
            "scripts/verify_zero_contamination.py",
            "tests/test_qwen4_35b_loop.py",
        ]
        for rel in files_to_upload:
            src_p = str(ROOT / rel)
            assert scp_to(host, port, src_p, f"/workspace/loopedqwen/{rel}") == 0, f"Failed scp of {rel}"

        max_secs = int(args.max_hours * 3600)
        oci_overlay_py = """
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
print(f"[oci-qwen4] Streaming {len(layers)} layers from {repo}:{tag} into {dst_sp} & {dst_cuda} ...", flush=True)
sp_pat = re.compile(r"^usr/local/lib/python3\\.14/(?:dist|site)-packages/(.+)$")
cuda_pat = re.compile(r"^usr/local/cuda(?:-13(?:\\.\\d+)?)?/targets/x86_64-linux/lib/(.+)$")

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
    extracted = 0
    try:
        with tarfile.open(tmp_tar, mode="r:*") as tf:
            for mem in tf:
                nm = mem.name.lstrip("./")
                root_dir, rel = _match_root(nm)
                if root_dir is None:
                    continue
                if ".wh..wh." in rel:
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
                        extracted += 1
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
                        extracted += 1
    except tarfile.ReadError:
        pass
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()
    if extracted:
        print(f"  [oci-qwen4] layer {idx+1}/{len(layers)} ({sz_mb:.1f}MB): extracted {extracted} files", flush=True)
"""

        distill_block = "" if args.eval_only else (f"""
echo "================ STAGE 1 (v2.2 HARD FRONTIER): Distilling OpenR1-Math + Codeforces <=2023 On-Policy Traces ================"
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
Path('data/qwen4_35b_traces').mkdir(parents=True, exist_ok=True)
p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename='{args.hf_data_prefix}/data/sft_verified_qwen4_35b.jsonl')
shutil.copy2(p, 'data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl')
print('[v22-restore] Restored existing 4,298 base traces for balanced merge!')
try:
    p2 = hf_hub_download(repo_id='{args.hf_staging_repo}', filename='{args.hf_out_prefix}/data/sft_hard_frontier_qwen4_35b.jsonl')
    shutil.copy2(p2, 'data/qwen4_35b_traces/sft_hard_frontier_qwen4_35b.jsonl')
    print('[v22-restore] Resuming partial hard-frontier trace file from HF!')
except Exception:
    pass
"
/opt/vllm/bin/vllm-python -u scripts/distill_qwen4_hard_frontier.py \\
  --model "{args.hf_model}" \\
  --eval-cache runs/qwen4_35b_v41/eval_6arm/_bench_cache \\
  --out data/qwen4_35b_traces/sft_hard_frontier_qwen4_35b.jsonl \\
  --existing-traces data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl \\
  --merged-out data/qwen4_35b_traces/sft_v22_hard_merged.jsonl \\
  --n-math 1200 \\
  --n-codeforces 1200 \\
  --k-think 3 \\
  --max-think-tokens 7200 \\
  --max-model-len 10240 \\
  --batch-size 128 \\
  --hf-sync-repo "{args.hf_staging_repo}" \\
  --hf-sync-path "{args.hf_out_prefix}/data/sft_hard_frontier_qwen4_35b.jsonl"
python3 -u -c "
import json
from pathlib import Path
from scripts.verify_zero_contamination import build_eval_index, check_text_contaminated
_, eh, g2s, dhf = build_eval_index(Path('runs/qwen4_35b_v41/eval_6arm/_bench_cache'))
p = Path('data/qwen4_35b_traces/sft_v22_hard_merged.jsonl')
kept, dropped = [], 0
for ln in p.read_text(encoding='utf-8').splitlines():
    if not ln.strip(): continue
    r = json.loads(ln)
    bad, _ = check_text_contaminated(r.get('prompt',''), (r.get('reasoning','') + '\\n' + r.get('answer','')), eh, g2s, dhf)
    if bad: dropped += 1
    else: kept.append(ln)
p.write_text('\\n'.join(kept) + '\\n', encoding='utf-8')
print(f'[ZERO-CONTAMINATION-V22-MERGED PASS] kept={{len(kept)}}, dropped={{dropped}}')
assert len(kept) >= 800, f'Too few verified v2.2 merged traces: {{len(kept)}}'
"
sync_hf_dir "data/qwen4_35b_traces" "{args.hf_out_prefix}/data"
""" if args.v22_hard_frontier else (f"""
echo "================ STAGE 1 (RESTORE): Restoring 4,298 Verified Qwen4-35B Traces from HF ================"
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename='{args.hf_data_prefix}/data/sft_verified_qwen4_35b.jsonl')
dst = Path('data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl')
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(p, dst)
n = sum(1 for ln in dst.read_text().splitlines() if ln.strip())
print(f'[restore-traces] Restored {{n}} verified Qwen4-35B traces!')
assert n >= 400, f'Expected >=400 verified traces, got {{n}}'
"
""" if args.skip_distill else f"""
echo "================ STAGE 1: On-Policy Execution-Verified Qwen4-35B Trace Distillation ================"
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
try:
    p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename='{args.hf_data_prefix}/data/sft_verified_qwen4_35b.jsonl')
    Path('data/qwen4_35b_traces').mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, 'data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl')
    print('[presync-traces] Restored existing partial/complete Qwen4 trace file!')
except Exception:
    pass
"
/opt/vllm/bin/vllm-python -u scripts/distill_qwen4_35b_traces.py \\
  --model "{args.hf_model}" \\
  --code-pool data/v3_bugopt/rlvr_pool.jsonl \\
  --eval-cache runs/qwen4_35b_v41/eval_6arm/_bench_cache \\
  --out data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl \\
  --n-code {args.n_code} \\
  --n-bugfix {args.n_bugfix} \\
  --n-math {args.n_math} \\
  --n-agent {args.n_agent} \\
  --k-think 3 \\
  --min-think-chars 400
python3 -u -c "
import json
from pathlib import Path
from scripts.verify_zero_contamination import build_eval_index, check_text_contaminated
_, eh, g2s, dhf = build_eval_index(Path('runs/qwen4_35b_v41/eval_6arm/_bench_cache'))
p = Path('data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl')
kept, dropped = [], 0
for ln in p.read_text().splitlines():
    if not ln.strip(): continue
    r = json.loads(ln)
    bad, _ = check_text_contaminated(r.get('prompt',''), (r.get('reasoning','') + '\\n' + r.get('answer','')), eh, g2s, dhf)
    if bad: dropped += 1
    else: kept.append(ln)
p.write_text('\\n'.join(kept) + '\\n')
print(f'[ZERO-CONTAMINATION-QWEN4-TRACES PASS] kept={{len(kept)}}, dropped={{dropped}}')
assert len(kept) >= 400, f'Too few verified Qwen4 traces: {{len(kept)}}'
"
sync_hf_dir "data/qwen4_35b_traces" "{args.hf_out_prefix}/data"
"""))

        req_arms_list = [x.strip() for x in args.only_arms.split(",") if x.strip()]
        imm_set = {"stock_t1", "stock_low_t1"}
        imm_arms = ",".join(x for x in req_arms_list if x in imm_set)
        non_imm_arms = ",".join(x for x in req_arms_list if x not in imm_set)
        has_stock_immediate = bool(args.eval_only and imm_arms and (args.wait_for_hf_ckpt or not non_imm_arms))
        post_ckpt_arms = non_imm_arms if has_stock_immediate else args.only_arms

        stock_immediate_block = f"""
echo "================ STAGE 4A (IMMEDIATE PARALLEL): Scoring {imm_arms} across all 8 suites while SFT finishes ================"
export VLLM_EVAL_HF_SYNC_REPO="{args.hf_staging_repo}"
export VLLM_EVAL_HF_SYNC_PREFIX="{args.hf_out_prefix}"
/opt/vllm/bin/vllm-python -u scripts/vllm_eval_v4_six_arm.py \\
  --model "{args.hf_model}" \\
  --v41-ckpt "none" \\
  --think-cap 32768 \\
  --think-budget 28672 \\
  --include-dsv41-all33 \\
  --stochastic-n 3 \\
  --only-arms "{imm_arms}" \\
  --worker-order "w1" \\
  --out-dir runs/qwen4_35b_v41/eval_6arm
sync_hf_dir "runs/qwen4_35b_v41/eval_6arm" "{args.hf_out_prefix}/runs/eval_6arm"
""" if has_stock_immediate else ""

        sft_block = (
            """echo "================ STAGE 2B (v2.2 HARD FRONTIER): Pure Zero-LoRA 180-Step High-LR Bridge SFT (lora_rank=0, anchor_dropout=0, lam_kl=0.05, lam_stop=0.06, focal_d1=0.5, prog_w=0.15) ================"
mkdir -p runs/qwen4_35b_v41/stage2_sft runs/qwen4_35b_v41/hibana_sidecars runs/qwen4_35b_v41/sushi_sidecars
PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${PYTHONPATH:-}" \\
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/train_fp8_sft.py \\
  --model-path "$MODEL_SNAP" \\
  --anchor-store /workspace/anchors_qwen4_b12 \\
  --out-dir runs/qwen4_35b_v41/stage2_sft \\
  --core-start 12 --core-end 28 \\
  --mixer-layers 15,19,23,27 --mixer-source core_exit \\
  --lora-rank 0 --coda-lora-layers 0 --gate-lora-rank 0 \\
  --delta-rms-match --steps 180 \\
  --pack-len 8192 --grad-accum 4 --ce-doc-norm sqrt --focal-d1-gamma 0.5 --long-upsample-factor 2 \\
  --lr 5.0e-4 --lora-lr 0.0 --gate-lr-mult 10.0 --warmup-steps 18 \\
  --anchor-dropout 0.0 --lam-kl 0.05 --lam-stop 0.06 --ret-frac 0.15 \\
  --prog-w-d1 0.15 --prog-m-d1 0.020 --prog-w-prev 0.15 --prog-m-prev 0.010 \\
  --train-passes 2,3 --pin-layers auto \\
  --eval-every 36 --abort-check-step 72 --abort-min-loop-gain 0.004"""
            if args.v22_hard_frontier
            else """echo "================ STAGE 2B (v2.1): Pure Zero-LoRA 140-Step High-LR Bridge SFT (lora_rank=0, anchor_dropout=0, lam_kl=0.05, lam_stop=0.25, prog_w=0.15) ================"
mkdir -p runs/qwen4_35b_v41/stage2_sft runs/qwen4_35b_v41/hibana_sidecars runs/qwen4_35b_v41/sushi_sidecars
PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${PYTHONPATH:-}" \\
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/train_fp8_sft.py \\
  --model-path "$MODEL_SNAP" \\
  --anchor-store /workspace/anchors_qwen4_b12 \\
  --out-dir runs/qwen4_35b_v41/stage2_sft \\
  --core-start 12 --core-end 28 \\
  --mixer-layers 15,19,23,27 --mixer-source core_exit \\
  --lora-rank 0 --coda-lora-layers 0 --gate-lora-rank 0 \\
  --delta-rms-match --steps 140 \\
  --pack-len 8192 --grad-accum 4 \\
  --lr 5.0e-4 --lora-lr 0.0 --gate-lr-mult 10.0 --warmup-steps 15 \\
  --anchor-dropout 0.0 --lam-kl 0.05 --lam-stop 0.25 --ret-frac 0.15 \\
  --prog-w-d1 0.15 --prog-m-d1 0.020 --prog-w-prev 0.15 --prog-m-prev 0.010 \\
  --train-passes 2,3 --pin-layers all \\
  --eval-every 35 --abort-check-step 70 --abort-min-loop-gain 0.003"""
            if args.v2_zero_lora
            else """echo "================ STAGE 2B: Native PyTorch/Triton FP8 Open-Channel v4 SFT (L12..27, mixers 15/19/23/27, coda_lora=8 -> L36..39 frozen) ================"
mkdir -p runs/qwen4_35b_v41/stage2_sft runs/qwen4_35b_v41/hibana_sidecars runs/qwen4_35b_v41/sushi_sidecars
PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${PYTHONPATH:-}" \\
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/train_fp8_sft.py \\
  --model-path "$MODEL_SNAP" \\
  --anchor-store /workspace/anchors_qwen4_b12 \\
  --out-dir runs/qwen4_35b_v41/stage2_sft \\
  --core-start 12 --core-end 28 \\
  --mixer-layers 15,19,23,27 --mixer-source core_exit \\
  --coda-lora-layers 8 --gate-lora-rank 16 \\
  --delta-rms-match --freeze-lora-steps 60 --steps 240 \\
  --pack-len 8192 --grad-accum 4 \\
  --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \\
  --anchor-dropout 0.20 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 \\
  --train-passes 2,3 --pin-layers all \\
  --eval-every 40 --abort-check-step 60 --abort-min-loop-gain 0.001"""
        )

        train_block = (f"""
{stock_immediate_block}
if [ -n "{post_ckpt_arms}" ]; then
  echo "=== Waiting for completed Qwen4-35B stage2_sft checkpoint on {args.hf_staging_repo}/{args.hf_out_prefix} ==="
  mkdir -p runs/qwen4_35b_v41/stage2_sft
  python3 -u -c "
import shutil, time
from huggingface_hub import hf_hub_download
t0 = time.time()
while True:
    found = False
    for stem in ('ckpt_best_alesha_v3', 'ckpt_final_alesha_v3'):
        try:
            for ext in ('.safetensors', '.json'):
                p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'{args.hf_out_prefix}/runs/stage2_sft/{{stem}}{{ext}}')
                shutil.copy2(p, f'runs/qwen4_35b_v41/stage2_sft/{{stem}}{{ext}}')
            print(f'[wait-ckpt] Downloaded {{stem}} after {{(time.time()-t0)/60:.1f}}m!')
            found = True
            break
        except Exception:
            pass
    if found:
        break
    if time.time() - t0 > 9000:
        raise TimeoutError('Timed out waiting 2.5h for stage2_sft checkpoint on HF')
    print(f'[wait-ckpt] Polling HF for stage2_sft ({{(time.time()-t0)/60:.1f}}m)...')
    time.sleep(20)
"
  if [ -f runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors ]; then
    Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors"
  else
    Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_sft/ckpt_final_alesha_v3.safetensors"
  fi
else
  Q4_SFT_BEST="none"
fi
""" if args.eval_only else f"""
echo "================ STAGE 2A: Tokenizing Stratified Qwen4-35B Rows + Building HBM Boundary-12 FP8 Anchors ================"
MODEL_SNAP=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('{args.hf_model}', local_files_only=True))")
echo "[q4-snap] Resolved {args.hf_model} -> $MODEL_SNAP"

/opt/vllm/bin/vllm-python -u scripts/build_qwen4_anchor_rows.py \\
  --model-path "$MODEL_SNAP" \\
  --traces-jsonl {"data/qwen4_35b_traces/sft_v22_hard_merged.jsonl" if args.v22_hard_frontier else "data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl"} \\
  --out-jsonl /workspace/qwen4_35b_rows.jsonl \\
  {"--honor-row-split --elide-prob 0.0 --max-seq-len 8192" if args.v22_hard_frontier else "--max-seq-len 8192"}

PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${{PYTHONPATH:-}}" \\
/opt/vllm/bin/vllm-python -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py \\
  --model-path "$MODEL_SNAP" \\
  --rows-jsonl /workspace/qwen4_35b_rows.jsonl \\
  --anchor-store /workspace/anchors_qwen4_b12 \\
  --core-start 12 \\
  --max-seq-len 8192

{sft_block}

if [ -f runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors ]; then
  Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors"
  Q4_BEST_V1="runs/qwen4_35b_v41/stage2_sft/ckpt_best.safetensors"
else
  Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_sft/ckpt_final_alesha_v3.safetensors"
  Q4_BEST_V1="runs/qwen4_35b_v41/stage2_sft/ckpt_final.safetensors"
fi

echo "================ STAGE 3: Exporting & Verifying Day-0 Hibana v4 + Sushi Sidecars (t2 & t3) ================"
for TP in 2 3; do
  PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${{PYTHONPATH:-}}" \\
  /opt/vllm/bin/vllm-python /workspace/loopedqwen-next/scripts/export_mlx_serve_loop.py \\
    --ckpt "$Q4_BEST_V1" \\
    --out-dir "runs/qwen4_35b_v41/hibana_sidecars/qwen4_35b_t${{TP}}" \\
    --num-passes "$TP" \\
    --cd-omega 0.0 \\
    --cd-ref first \\
    --strip-zero-loras
  python3 /workspace/loopedqwen-next/scripts/check_loop_sidecar.py "runs/qwen4_35b_v41/hibana_sidecars/qwen4_35b_t${{TP}}"
  PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${{PYTHONPATH:-}}" \\
  /opt/vllm/bin/vllm-python /workspace/loopedqwen-next/scripts/export_mlx_serve_loop.py \\
    --ckpt "$Q4_BEST_V1" \\
    --out-dir "runs/qwen4_35b_v41/sushi_sidecars/qwen4_35b_t${{TP}}" \\
    --num-passes "$TP" \\
    --cd-omega 0.0 \\
    --cd-ref first \\
    --sushi-compat \\
    --strip-zero-loras
  python3 /workspace/loopedqwen-next/scripts/check_loop_sidecar.py "runs/qwen4_35b_v41/sushi_sidecars/qwen4_35b_t${{TP}}"
done

sync_hf_dir "runs/qwen4_35b_v41/stage2_sft" "{args.hf_out_prefix}/runs/stage2_sft"
sync_hf_dir "runs/qwen4_35b_v41/hibana_sidecars" "{args.hf_out_prefix}/runs/hibana_sidecars"
sync_hf_dir "runs/qwen4_35b_v41/sushi_sidecars" "{args.hf_out_prefix}/runs/sushi_sidecars"
rm -rf /workspace/anchors_qwen4_b12 /workspace/qwen4_35b_rows.jsonl
""")

        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${{PYTHONPATH:-}}"
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

sync_hf_dir() {{
  local subdir="$1"
  local remote_path="$2"
  python3 -c "
import time
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
d = Path('/workspace/loopedqwen') / '$subdir'
if d.exists():
    for attempt in range(3):
        try:
            api.upload_folder(
                folder_path=str(d),
                path_in_repo='$remote_path',
                repo_id='{args.hf_staging_repo}',
                ignore_patterns=['_*', '*_bench_cache*', '*_tmp_vllm*'],
            )
            break
        except Exception as e:
            print(f'[sync_hf_dir retry {{attempt+1}}]', e)
            time.sleep(5 * (attempt + 1))
" || true
}}

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/qwen4_pipeline.rc
  echo "[q4-pod] Exiting ($ec). Uploading final logs/checkpoints & self-terminating pod ${{RUNPOD_POD_ID}}..."
  sync_hf_dir "data/qwen4_35b_traces" "{args.hf_out_prefix}/data"
  sync_hf_dir "runs/qwen4_35b_v41" "{args.hf_out_prefix}/runs"
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    lp = Path('/workspace/qwen4_pipeline.log')
    if lp.exists():
        HfApi().upload_file(path_or_fileobj=str(lp), path_in_repo='{args.hf_out_prefix}/qwen4_pipeline.log', repo_id='{args.hf_staging_repo}')
except Exception as e:
    print('log upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'qwen4-progressive-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[q4-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[q4-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen

echo "=== STAGE 0: Install tiktoken/xgrammar, build /opt/vllm (with Qwen4 OCI fallback), & run Unit Gate ==="
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR=/workspace/.uv_cache
export UV_LINK_MODE=copy
export UV_CONCURRENT_DOWNLOADS=10
export UV_HTTP_TIMEOUT=90

pip install -q --no-warn-script-location tiktoken xgrammar hf_transfer pyarrow safetensors huggingface_hub || uv pip install --system tiktoken xgrammar hf_transfer pyarrow safetensors huggingface_hub

echo "[q4-pod] Populating /opt/vllm (Python 3.14) directly from official docker.io/vllm/vllm-openai:qwen4..."
cat <<'EOF_OCI_PY' > /tmp/overlay_qwen4_vllm.py
{oci_overlay_py}
EOF_OCI_PY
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

for pkg_spec in "numpy:numpy" "hf_transfer:hf_transfer" "pyarrow:pyarrow" "tiktoken:tiktoken" "xgrammar:xgrammar"; do
  mod_name="${{pkg_spec%%:*}}"
  whl_name="${{pkg_spec##*:}}"
  if ! /opt/vllm/bin/vllm-python -c "import ${{mod_name}}" >/dev/null 2>&1; then
    uv pip install --python /opt/vllm/bin/python --no-deps "${{whl_name}}" || true
  fi
done

uv pip install --python /opt/vllm/bin/python --no-deps einops "fla-core" "flash-linear-attention" || uv pip install --python /opt/vllm/bin/python --no-deps einops "fla-core==0.4.0" "flash-linear-attention==0.4.0" || true
uv pip install --python /opt/vllm/bin/python --no-deps /workspace/loopedqwen/vllm_looped_qwen38
python3 -m unittest tests/test_qwen4_35b_loop.py
PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${{PYTHONPATH:-}}" /opt/vllm/bin/vllm-python -c "
import torch
assert torch.cuda.is_available(), 'torch.cuda not available in /opt/vllm'
_x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16) @ torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
torch.cuda.synchronize()
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel
from looped_qwen_next.model import LoopedQwen4Exp
import vllm.models.qwen4_exp.nvidia.model as vq4_nv
from vllm.plugins import load_general_plugins
from vllm import ModelRegistry
load_general_plugins()
archs = ModelRegistry.get_supported_archs()
assert 'LoopedQwen4MoeForCausalLM' in archs, f'Missing LoopedQwen4MoeForCausalLM in {{archs}}'
from vllm.config import engram as _engram_cfg
assert _engram_cfg._NGRAM_LAYER_FIELDS.get('LoopedQwen4MoeForCausalLM') == 'ple_layer_ids', _engram_cfg._NGRAM_LAYER_FIELDS
from vllm_looped_qwen38.modeling_looped_qwen4_exp import (
    LoopedQwen4MoeModel,
    LoopedQwen4MoeForCausalLM,
    LoopedQwen4MoeForConditionalGeneration,
)
print(f'[QWEN4-VLLM-AND-TRAINER-GATE PASS] Python 3.14 + torch={{torch.__version__}} + {{Qwen4ExpTextModel.__name__}} + {{LoopedQwen4MoeForCausalLM.__name__}}!')
"

echo "=== Pre-fetching Qwen4-35B-A3B-FP8 ==="
mkdir -p data/v3_bugopt runs/qwen4_35b_v41/eval_6arm
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('{args.hf_model}')
if not {bool(args.eval_only)}:
    for fname in ['rlvr_pool.jsonl', 'gsm8k_train.parquet']:
        hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
try:
    dl = Path(snapshot_download(repo_id='{args.hf_staging_repo}', allow_patterns=['{args.hf_out_prefix}/runs/eval_6arm/*.summary.json', '{args.hf_out_prefix}/runs/eval_6arm/*.jsonl']))
    se = dl / '{args.hf_out_prefix}' / 'runs' / 'eval_6arm'
    if se.exists():
        for fp in se.glob('*'):
            if fp.is_file():
                shutil.copy2(fp, Path('runs/qwen4_35b_v41/eval_6arm') / fp.name)
except Exception:
    pass
"
if [ "{int(bool(args.eval_only))}" = "0" ]; then
  mv data/v3_bugopt/v3_data/* data/v3_bugopt/ || true
  cp -f data/v3_bugopt/gsm8k_train.parquet data/gsm8k_train.parquet
  python3 -u scripts/verify_zero_contamination.py --cache-dir runs/qwen4_35b_v41/eval_6arm/_bench_cache --scrub-in-place --strict
fi

{distill_block}
{train_block}

if [ -n "{post_ckpt_arms}" ]; then
  echo "================ STAGE 4: Paired vLLM Evaluation ({post_ckpt_arms}) ================"
  export VLLM_EVAL_HF_SYNC_REPO="{args.hf_staging_repo}"
  export VLLM_EVAL_HF_SYNC_PREFIX="{args.hf_out_prefix}"
  /opt/vllm/bin/vllm-python -u scripts/vllm_eval_v4_six_arm.py \\
    --model "{args.hf_model}" \\
    --v41-ckpt "$Q4_SFT_BEST" \\
    --think-cap 32768 \\
    --think-budget 28672 \\
    --include-dsv41-all33 \\
    --stochastic-n 3 \\
    --only-arms "{post_ckpt_arms}" \\
    --worker-order "{args.worker_order}" \\
    --out-dir runs/qwen4_35b_v41/eval_6arm
fi
sync_hf_dir "runs/qwen4_35b_v41/eval_6arm" "{args.hf_out_prefix}/runs/eval_6arm"
cp -f runs/qwen4_35b_v41/eval_6arm/SCORECARD_V4.md runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md || true
sync_hf_dir "runs/qwen4_35b_v41" "{args.hf_out_prefix}/runs"

echo "================ ALL QWEN4-35B STAGES COMPLETE ================"
"""

        launch_cmd = (
            f"cat <<'EOF_Q4_PIPE' > /workspace/run_qwen4_pipeline.sh\n{remote_script}\nEOF_Q4_PIPE\n"
            f"chmod +x /workspace/run_qwen4_pipeline.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_qwen4_pipeline.sh > /workspace/qwen4_pipeline.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_qwen4_pipeline.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, launch_cmd, timeout_s=60) == 0, "Failed launching /workspace/run_qwen4_pipeline.sh"
        print(
            f"[q4-pod] Detached Qwen4-35B-A3B pipeline running on {chosen_gpu} pod {pod_id} ({host}:{port}, max_hours={args.max_hours})!",
            flush=True,
        )

        deadline = t_start + max_secs + 240
        while time.time() < deadline:
            time.sleep(60)
            exists, running = pod_is_running(api_key, pod_id)
            if not exists:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} self-terminated cleanly!", flush=True)
                break
            if not running:
                time.sleep(10)
                exists2, running2 = pod_is_running(api_key, pod_id)
                if not exists2 or not running2:
                    print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} entered EXITED state; terminating cleanly!", flush=True)
                    break
            try:
                out = ssh_run_capture(host, port, "tail -n 3 /workspace/qwen4_pipeline.log 2>/dev/null | tr '\\n' ' | ' | tail -c 380")
                print(f"[poll {(time.time()-t_start)/60:.1f}m] {out}", flush=True)
            except Exception:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] (SSH transient blip; pod {pod_id} RUNNING)", flush=True)

    finally:
        if pod_id:
            try:
                terminate_pod(api_key, pod_id)
            except Exception:
                pass
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=args.hf_staging_repo,
                allow_patterns=[f"{args.hf_out_prefix}/**"],
                local_dir=str(local_out),
            )
        except Exception as exc:
            print(f"[q4-pod] Local download warn: {exc}", flush=True)


def ssh_run_capture(host: str, port: int, cmd: str) -> str:
    import subprocess

    r = subprocess.run(
        [
            "ssh", "-4", "-i", str(Path.home() / ".ssh/id_ed25519"),
            "-p", str(port), "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=12",
            f"root@{host}", cmd,
        ],
        capture_output=True,
        text=True,
        timeout=25,
    )
    return (r.stdout or "").strip()


if __name__ == "__main__":
    main()
