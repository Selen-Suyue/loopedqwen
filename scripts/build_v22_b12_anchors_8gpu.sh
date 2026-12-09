#!/usr/bin/env bash
# Build SHA-256 verified Boundary-12 (`L0..L11` + `L2` PLE) anchors across 8 GPUs
# from the official `jasontitus/loopedqwen v2.2` redistributable datasets, preserving
# the exact 78-row `val` split and `298`-row `ret` split.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
NEXT_REPO="${NEXT_REPO:-$(cd "$REPO/../loopedqwen-next" 2>/dev/null && pwd || echo "")}"
PY="${PY_TRAIN:-python3}"
MODEL="${QWEN4_MODEL_PATH:-Qwen/Qwen4-35B-A3B-FP8}"
V22_DIR="${V22_DATA_DIR:-$REPO/data/v22_protocol}"
ANCHOR_DIR="${ANCHOR_DIR:-$REPO/data/anchors_v22_b12}"
NUM_GPUS="${NUM_GPUS:-8}"

if [[ -f "$ANCHOR_DIR/manifest.jsonl" ]] && [[ $(wc -l < "$ANCHOR_DIR/manifest.jsonl") -ge 2400 ]]; then
  echo "[v22-b12-anchors] Existing complete Boundary-12 anchor store found ($(wc -l < "$ANCHOR_DIR/manifest.jsonl") rows); reusing."
  exit 0
fi

if [[ -z "$NEXT_REPO" ]] || [[ ! -f "$NEXT_REPO/scripts/produce_fp8_anchors.py" ]]; then
  echo "[v22-b12-anchors] ERROR: NEXT_REPO ($NEXT_REPO) must point to a checkout of loopedqwen-next."
  exit 1
fi

mkdir -p "$ANCHOR_DIR/entries" "$ANCHOR_DIR/shards"

echo "[v22-b12-anchors] Step 1: Merging v2.2 redistributable + hard_frontier (preserving exact 78 val rows)..."
V22_DIR_ENV="$V22_DIR" ANCHOR_DIR_ENV="$ANCHOR_DIR" "$PY" - << 'PY'
import json
import os
from pathlib import Path

v22_dir = Path(os.environ["V22_DIR_ENV"]) / "data"
anchor_dir = Path(os.environ["ANCHOR_DIR_ENV"])
merged_rows = [
    json.loads(x)
    for x in (v22_dir / "sft_v22_hard_merged_redistributable.jsonl").read_text(encoding="utf-8").splitlines()
    if x.strip()
]
seen_ids = {r["id"] for r in merged_rows if "id" in r}
extra = 0
frontier_p = v22_dir / "sft_hard_frontier_qwen4_35b.jsonl"
if frontier_p.is_file():
    for ln in frontier_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        rid = r.get("id")
        if rid and rid not in seen_ids:
            r["split"] = "sup"
            merged_rows.append(r)
            seen_ids.add(rid)
            extra += 1

out_p = anchor_dir / "v22_union_traces.jsonl"
out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged_rows) + "\n", encoding="utf-8")
counts = {}
for r in merged_rows:
    counts[r.get("split", "sup")] = counts.get(r.get("split", "sup"), 0) + 1
print(f"[v22-b12-anchors] Union traces={len(merged_rows)} (extra_hard_frontier={extra}), splits={counts}")
PY

echo "[v22-b12-anchors] Step 2: Official Qwen4ChatEncoder tokenization (--honor-row-split --elide-prob 0.0)..."
"$PY" -u "$REPO/scripts/build_qwen4_anchor_rows.py" \
  --model-path "$MODEL" \
  --traces-jsonl "$ANCHOR_DIR/v22_union_traces.jsonl" \
  --out-jsonl "$ANCHOR_DIR/v22_tokenized_rows.jsonl" \
  --honor-row-split \
  --elide-prob 0.0 \
  --max-seq-len 8192

echo "[v22-b12-anchors] Step 3: Splitting tokenized rows across $NUM_GPUS GPUs..."
ANCHOR_DIR_ENV="$ANCHOR_DIR" NUM_GPUS_ENV="$NUM_GPUS" "$PY" - << 'PY'
import os
from pathlib import Path

anchor_dir = Path(os.environ["ANCHOR_DIR_ENV"])
num_gpus = int(os.environ["NUM_GPUS_ENV"])
rows = [ln for ln in (anchor_dir / "v22_tokenized_rows.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
for g in range(num_gpus):
    shard = [ln for i, ln in enumerate(rows) if i % num_gpus == g]
    (anchor_dir / "shards" / f"rows_g{g}.jsonl").write_text("\n".join(shard) + "\n", encoding="utf-8")
print(f"[v22-b12-anchors] Split {len(rows)} tokenized rows across {num_gpus} shards.")
PY

echo "[v22-b12-anchors] Step 4: Launching $NUM_GPUS parallel Boundary-12 (L0..L11 + L2 PLE) anchor producers..."
PIDS=()
for ((g = 0; g < NUM_GPUS; g++)); do
  CUDA_VISIBLE_DEVICES=$g "$PY" -u "$NEXT_REPO/scripts/produce_fp8_anchors.py" \
    --model-path "$MODEL" \
    --rows-jsonl "$ANCHOR_DIR/shards/rows_g${g}.jsonl" \
    --anchor-store "$ANCHOR_DIR/shards/store_g${g}" \
    --core-start 12 \
    --max-seq-len 8192 \
    > "$ANCHOR_DIR/shards/anchor_g${g}.log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "[v22-b12-anchors] ERROR: one or more shards failed!"
  tail -n 30 "$ANCHOR_DIR"/shards/anchor_g*.log
  exit 1
fi

echo "[v22-b12-anchors] Step 5: Merging $NUM_GPUS shards into unified BoundaryAnchorStore..."
ANCHOR_DIR_ENV="$ANCHOR_DIR" NUM_GPUS_ENV="$NUM_GPUS" "$PY" - << 'PY'
import json
import os
import shutil
from pathlib import Path

root = Path(os.environ["ANCHOR_DIR_ENV"])
num_gpus = int(os.environ["NUM_GPUS_ENV"])
(root / "entries").mkdir(parents=True, exist_ok=True)
manifest_lines = []
for g in range(num_gpus):
    sdir = root / "shards" / f"store_g{g}"
    for ln in (sdir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        meta = json.loads(ln)
        src_f = sdir / meta["rel_path"]
        dst_f = root / meta["rel_path"]
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        if src_f.exists() and not dst_f.exists():
            shutil.move(str(src_f), str(dst_f))
        manifest_lines.append(json.dumps(meta))
(root / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
print(f"[v22-b12-anchors] MERGED_OK total_anchors={len(manifest_lines)}")
PY
