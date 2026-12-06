#!/usr/bin/env python3
"""Build stratified, official-`Qwen4ChatEncoder`-aligned tokenized rows JSONL
from execution-verified `sft_verified_qwen4_35b.jsonl` traces for Boundary-12
FP8 anchor caching (`produce_fp8_anchors.py`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen4_chat_utils import encode_text_with_specials, load_tokenizer_safe


def _load_qwen4_chat_encoder(model_snap: Path, tok):
    enc_file = model_snap / "encoding_qwen4.py"
    if not enc_file.is_file():
        from huggingface_hub import hf_hub_download

        enc_file = Path(hf_hub_download("Qwen/Qwen4-35B-A3B-FP8", "encoding_qwen4.py", local_files_only=True))
    spec = importlib.util.spec_from_file_location("encoding_qwen4_mod", str(enc_file))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4_mod"] = mod
    spec.loader.exec_module(mod)

    if hasattr(tok, "tokenize_segment"):
        adapter = tok
    else:

        class _TokAdapter:
            def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
                return encode_text_with_specials(tok, text, allow_special=allow_special)

            def decode(self, token_ids, **kw) -> str:
                return tok.decode(token_ids, **kw)

        adapter = _TokAdapter()

    return mod.Qwen4ChatEncoder(adapter)


def _elide_clauses(text: str, rng: random.Random, frac: float = 0.22) -> str:
    paras = [p for p in text.split("\n\n") if p.strip()]
    if len(paras) <= 4:
        return text
    keep = [paras[0]]
    for mid in paras[1:-2]:
        if rng.random() >= frac:
            keep.append(mid)
    keep.extend(paras[-2:])
    return "\n\n".join(keep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True, help="Snapshot directory of Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--traces-jsonl", required=True, help="Verified sft_verified_qwen4_35b.jsonl")
    ap.add_argument("--out-jsonl", required=True, help="Output rows JSONL for produce_fp8_anchors.py")
    ap.add_argument("--max-think", type=int, default=1220)
    ap.add_argument("--max-direct", type=int, default=380)
    ap.add_argument("--n-val", type=int, default=48)
    ap.add_argument("--n-ret", type=int, default=280)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--elide-prob", type=float, default=0.20, help="CoT clause elision probability (set 0.0 for v1.1 clean causality)")
    ap.add_argument("--honor-row-split", action="store_true", help="Use row['split'] ('sup'|'ret'|'val') from curated input JSONL when present")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    model_snap = Path(args.model_path)
    tok = load_tokenizer_safe(str(model_snap), local_files_only=True)
    chat_enc = _load_qwen4_chat_encoder(model_snap, tok)

    src = Path(args.traces_jsonl)
    raw_items = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    if args.honor_row_split and any(r.get("split") in ("sup", "ret", "val") for r in raw_items):
        selected = list(raw_items)
    else:
        rng.shuffle(raw_items)
        by_bucket: Dict[str, List[dict]] = {"think": [], "direct": []}
        for r in raw_items:
            m = "think" if (r.get("mode") == "think" and (r.get("reasoning") or "").strip()) else "direct"
            by_bucket[m].append(r)
        selected = by_bucket["think"][: args.max_think] + by_bucket["direct"][: args.max_direct]
        rng.shuffle(selected)

    out_rows: List[dict] = []
    for idx, r in enumerate(selected):
        use_think = bool(r.get("mode") == "think" and (r.get("reasoning") or "").strip())
        reas = (r.get("reasoning") or "").strip()
        ans = (r.get("answer") or "").strip()
        prompt = (r.get("prompt") or "").strip()
        if not ans or not prompt:
            continue

        explicit_split = str(r.get("split") or "").strip()
        if args.honor_row_split and explicit_split in ("sup", "ret", "val"):
            bkt = explicit_split
        elif len(out_rows) < args.n_val:
            bkt = "val"
        elif len(out_rows) < args.n_val + args.n_ret:
            bkt = "ret"
        else:
            bkt = "sup"

        if bkt == "sup" and use_think and args.elide_prob > 0.0 and rng.random() < args.elide_prob:
            reas = _elide_clauses(reas, rng, 0.22)

        r_toks = len(chat_enc.tok.tokenize_segment(reas, allow_special=False)) if use_think else 0
        explicit_eff = str(r.get("effort") or "").strip().lower()
        if not use_think:
            eff = "off"
        elif explicit_eff in ("xhigh", "high", "low"):
            eff = explicit_eff
        else:
            # Match evaluation prefix distribution (`xhigh` on hard reasoning/coding/agentic, `high` on tool/LCB-33)
            # instead of tagging <2048-tok traces as `low` (which caused 0% `xhigh` anchors at max_seq_len=8192).
            dom = str(r.get("domain") or "").lower()
            if dom == "invoice_tools":
                eff = "high"
            else:
                eff = "xhigh" if (r_toks >= 512 or rng.random() < 0.75) else "high"

        msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "reasoning_content": reas if use_think else "", "content": ans},
        ]
        ids_full, lbl_full = chat_enc.render_tokens_and_labels(
            msgs, enable_thinking=use_think, reasoning_effort=eff
        )
        tr_positions = [i for i, l in enumerate(lbl_full) if l != -100]
        if len(tr_positions) < 8:
            continue
        first_tr, last_tr = tr_positions[0], tr_positions[-1]
        ids_trim = ids_full[: last_tr + 1]
        if len(ids_trim) > args.max_seq_len:
            continue
        # Guarantee contiguous trainable completion [first_tr .. last_tr]
        if not all(lbl_full[i] == ids_trim[i] for i in range(first_tr, len(ids_trim))):
            continue

        safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r.get("id", "item"))).strip("_")[:48] or "item"
        out_rows.append(
            {
                "row_id": f"q4_{idx:04d}_{safe_slug}",
                "input_ids": ids_trim,
                "prompt_len": int(first_tr),
                "effort": eff,
                "bucket": bkt,
            }
        )

    dst = Path(args.out_jsonl)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(x) + "\n" for x in out_rows), encoding="utf-8")

    cnts = {b: sum(1 for x in out_rows if x["bucket"] == b) for b in ("sup", "ret", "val")}
    tot_t = sum(len(x["input_ids"]) for x in out_rows)
    print(f"[q4-rows] Wrote {len(out_rows)} rows ({tot_t:,} tokens) -> buckets={cnts}", flush=True)
    assert cnts["val"] >= 16 and cnts["sup"] >= 250, f"Bad row split: {cnts}"


if __name__ == "__main__":
    main()
