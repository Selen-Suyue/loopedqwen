#!/usr/bin/env bash
# End-to-End 8-GPU Autonomous Pipeline for "Thinking Fast and Slow" (`FastSlowQwen4`)
# under the Official `jasontitus/loopedqwen v2.2` Zero-LoRA Protocol:
#   Stage 1: Boundary-12 (`L0..L11` + `L2` PLE) anchor verification / completion
#   Stage 2: 6-Arm Parallel Fast-Slow Training on `v2.2` redistributable + hard-frontier traces (`180` steps)
#   Stage 3: 8-Arm Simultaneous 8-Suite (`861` rollouts/arm = `6,888` total rollouts) `v2.2` Budget-Forcing Eval
#   Stage 4: Paired Binomial Scorecard Generation (`docs/FAST_SLOW_THINKING_QWEN4.md`) + optional backup sync
set -euo pipefail

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PY_TRAIN="${PY_TRAIN:-python3}"
PY_VLLM="${PY_VLLM:-$PY_TRAIN}"
MODEL="${QWEN4_MODEL_PATH:-Qwen/Qwen4-35B-A3B-FP8}"
MODEL_VLLM="${QWEN4_VLLM_MODEL_PATH:-$MODEL}"
V22_CKPT="${LOOPED_V22_CKPT:-$REPO/data/v22_protocol/ckpt_best.safetensors}"
ANCHORS="${ANCHOR_DIR:-$REPO/data/anchors_v22_b12}"
OUT_ROOT="${OUT_ROOT:-$REPO/outputs/fast_slow_v22}"
BACKUP_ROOT="${FAST_SLOW_BACKUP_DIR:-}"

mkdir -p "$OUT_ROOT/runs" "$OUT_ROOT/eval_8suite"
if [[ -n "$BACKUP_ROOT" ]]; then
  mkdir -p "$BACKUP_ROOT/runs" "$BACKUP_ROOT/eval_8suite"
fi
cd "$REPO"

echo "=== [STAGE 1] Verifying Boundary-12 Anchor Store ==="
while pgrep -f "build_v22_b12_anchors_8gpu.sh" >/dev/null 2>&1; do
  echo "[stage1] Waiting for running build_v22_b12_anchors_8gpu.sh to finish..."
  sleep 15
done
REPO="$REPO" PY_TRAIN="$PY_TRAIN" QWEN4_MODEL_PATH="$MODEL" ANCHOR_DIR="$ANCHORS" \
  bash "$REPO/scripts/build_v22_b12_anchors_8gpu.sh"
echo "[stage1] Anchor count: $(wc -l < "$ANCHORS/manifest.jsonl")"

echo "=== [STAGE 2] Launching 6-Arm Parallel Fast-Slow Training (180 steps, GPUs 0..5) ==="
tpids=()

launch_train() {
  local gpu=$1 name=$2; shift 2
  mkdir -p "$OUT_ROOT/runs/$name"
  if [[ -f "$OUT_ROOT/runs/$name/ckpt_final.safetensors" ]]; then
    echo "[stage2] $name already trained; skipping."
    return
  fi
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=$gpu "$PY_TRAIN" -u "$REPO/scripts/train_fast_slow_qwen4.py" \
    --model-path "$MODEL" \
    --v22-ckpt "$V22_CKPT" \
    --anchor-store "$ANCHORS" \
    --out-dir "$OUT_ROOT/runs/$name" \
    --steps 180 \
    --grad-accum 4 \
    --eval-every 30 \
    "$@" > "$OUT_ROOT/runs/$name/train.log" 2>&1 &
  tpids+=("$!")
  echo "[stage2] GPU $gpu -> $name (pid=$!)"
}

launch_train 0 fs_cg_coda6      --mode static_fast_gear --num-dropped-routed 6  --coda-only --comp-rank 32
launch_train 1 fs_cg_k10        --mode static_fast_gear --num-dropped-routed 10 --comp-rank 32
launch_train 2 fs_cg_k14        --mode static_fast_gear --num-dropped-routed 14 --comp-rank 32
launch_train 3 fs_cg_k10_nocomp --mode static_fast_gear --num-dropped-routed 10 --comp-rank 0
launch_train 4 fs_dyn_r25_50    --mode dynamic_fast_slow --target-skip-think 0.25 --target-skip-answer 0.50 --comp-rank 32
launch_train 5 fs_dyn_r40_65    --mode dynamic_fast_slow --target-skip-think 0.40 --target-skip-answer 0.65 --comp-rank 32

TFAIL=0
for p in "${tpids[@]}"; do
  if ! wait "$p"; then
    TFAIL=1
  fi
done
if [[ -n "$BACKUP_ROOT" ]]; then
  cp -r "$OUT_ROOT/runs"/* "$BACKUP_ROOT/runs/" 2>/dev/null || true
  chmod -R a+rwX "$BACKUP_ROOT" 2>/dev/null || true
fi
if [[ "$TFAIL" -ne 0 ]]; then
  echo "[stage2] ERROR: One or more training arms failed! Check train.log."
  exit 1
fi
echo "=== [STAGE 2 DONE] All 6 Fast-Slow Training Arms Completed ==="

echo "=== [STAGE 3] Pre-Warming Shared 8-Suite Dataset Cache Before Parallel 8-GPU Launch ==="
"$PY_VLLM" -c "
import sys
from pathlib import Path
sys.path.insert(0, '$REPO')
sys.path.insert(0, '$REPO/scripts')
from scripts.vllm_eval_v4_six_arm import load_all_v4_suites
s = load_all_v4_suites(Path('$OUT_ROOT/eval_8suite/_bench_cache'), think_cap=32768, include_dsv41_all33=True)
print('PREWARMED_SUITES:', {k: len(v['items']) for k, v in s.items()})
"

echo "=== [STAGE 3] Launching 8-Arm Simultaneous 8-Suite (861 rollouts/arm) v2.2 Budget-Forcing Benchmark ==="
CKPT_CODA6="$OUT_ROOT/runs/fs_cg_coda6/ckpt_best.safetensors"
CKPT_K10="$OUT_ROOT/runs/fs_cg_k10/ckpt_best.safetensors"

epids=()
launch_eval_arm() {
  local gpu=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$REPO/vllm_looped_qwen38:$REPO:$REPO/scripts" \
  "$PY_VLLM" -u "$REPO/scripts/eval_fast_slow_v22.py" \
    --model "$MODEL_VLLM" \
    --v22-ckpt "$V22_CKPT" \
    --arm-tag "$tag" \
    --think-cap 32768 \
    --think-budget 28672 \
    --stochastic-n 3 \
    --out-dir "$OUT_ROOT/eval_8suite" \
    "$@" > "$OUT_ROOT/eval_8suite/${tag}.eval.log" 2>&1 &
  epids+=("$!")
  echo "[stage3] GPU $gpu -> $tag (pid=$!)"
}

# 3 Official v2.2 Baselines (incl. 0%-skip stock_t1) + 2 Pure System-1 Fast Controls + 3 Fast-Slow Cascade Variants
launch_eval_arm 0 stock_t1              --variant stock_t1
launch_eval_arm 1 stock_low_t1          --variant stock_low_t1
launch_eval_arm 2 v22_t3                --variant v22_t3
launch_eval_arm 3 fast_coda6_t1         --variant fast_coda6_t1         --fast-sidecar "$CKPT_CODA6"
launch_eval_arm 4 fast_k10_t1           --variant fast_k10_t1           --fast-sidecar "$CKPT_K10"
launch_eval_arm 5 fast_slow_t3_t1       --variant fast_slow_t3_t1
launch_eval_arm 6 fast_slow_unified_k10 --variant fast_slow_unified_k10 --fast-sidecar "$CKPT_K10"
launch_eval_arm 7 fast_slow_gated_w2048 --variant fast_slow_gated_w2048 --fast-sidecar "$CKPT_CODA6"

EFAIL=0
for p in "${epids[@]}"; do
  if ! wait "$p"; then
    EFAIL=1
  fi
done

echo "=== [STAGE 4] Building Replicate-Paired Binomial Scorecard ==="
PYTHONPATH="$REPO/vllm_looped_qwen38:$REPO:$REPO/scripts" \
"$PY_TRAIN" -u "$REPO/scripts/eval_fast_slow_v22.py" \
  --build-scorecard \
  --out-dir "$OUT_ROOT/eval_8suite" \
  --scorecard-md "$REPO/docs/FAST_SLOW_THINKING_QWEN4.md"

if [[ -n "$BACKUP_ROOT" ]]; then
  cp -r "$OUT_ROOT/eval_8suite"/* "$BACKUP_ROOT/eval_8suite/" 2>/dev/null || true
  cp -f "$REPO/docs/FAST_SLOW_THINKING_QWEN4.md" "$BACKUP_ROOT/FAST_SLOW_THINKING_QWEN4.md" 2>/dev/null || true
  chmod -R a+rwX "$BACKUP_ROOT" 2>/dev/null || true
fi

if [[ "$EFAIL" -ne 0 ]]; then
  echo "[stage3] WARNING: One or more eval arms exited nonzero; inspect *.eval.log."
  exit 1
fi
echo "FAST_SLOW_V22_PIPELINE_ALL_DONE"
