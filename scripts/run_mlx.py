"""Pure-Python Apple Silicon runner for Looped Qwen3.8-27B (no Zig or server required).

Automatically downloads the 240 MB `v3.1` adapter (`v3.1/ckpt_200.safetensors`)
and calibrated BF16 MTP speculative drafter (`model-mtp.safetensors`) from
`sliderforthewin/Looped-Qwen3.8-27B`, wraps any MLX `Qwen3.8-27B` checkpoint,
and runs `T=3 + LoopCD-Hidden (omega=0.15)` with lossless MTP speculative decoding.

Usage:
  pip install -r requirements.txt
  python3 scripts/run_mlx.py --model mlx-community/Qwen3.8-27B-4bit \\
      --prompt "Write a fast Python function to count inversions in an array."
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_HF_ADAPTER_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
VARIANT_FILES = {
    "v3.1": ("v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json"),
    "v3": ("ckpt_final.safetensors", "ckpt_final.json"),
    "v4": ("v4/ckpt_final.safetensors", "v4/ckpt_final.json"),
    "v4-sft": ("v4/sft_phase_b_ckpt_best.safetensors", "v4/sft_phase_b_ckpt_best.json"),
    "v4.1": ("v4.1/ckpt_final.safetensors", "v4.1/ckpt_final.json"),
}


def _abs_no_resolve(p: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(p))))


def _resolve_adapter(ckpt: Optional[str], variant: str, repo_id: str) -> tuple[Path, Optional[Path]]:
    if ckpt:
        p = _abs_no_resolve(Path(ckpt))
        mp = p.with_suffix(".json")
        return p, (mp if mp.is_file() else None)
    from huggingface_hub import hf_hub_download

    ckpt_rel, meta_rel = VARIANT_FILES[variant]
    local_ckpt = _abs_no_resolve(Path(hf_hub_download(repo_id=repo_id, filename=ckpt_rel)))
    local_meta = _abs_no_resolve(Path(hf_hub_download(repo_id=repo_id, filename=meta_rel)))
    return local_ckpt, local_meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--model",
        default="auto",
        help="HuggingFace repo ID, local MLX path, or 'auto' to reuse ~/.mlx-serve/models or HF cache (default: auto)",
    )
    ap.add_argument("--checkpoint", "--adapter", dest="checkpoint", default=None)
    ap.add_argument("--variant", choices=sorted(VARIANT_FILES.keys()), default="v3.1")
    ap.add_argument("--adapter-repo", default=DEFAULT_HF_ADAPTER_REPO)
    ap.add_argument("--passes", type=int, default=3, help="Recurrent core passes T (default: 3)")
    ap.add_argument(
        "--omega",
        type=float,
        default=None,
        help="LoopCD-Hidden extrapolation weight (default: 0.15 when T>=3, else 0.0)",
    )
    ap.add_argument("--no-mtp", action="store_true", help="Disable BF16 MTP speculative decoding")
    ap.add_argument("--no-thinking", action="store_true", help="Disable <think> mode in chat template")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    ap.add_argument(
        "--prompt",
        default="Find all positive integers n such that n^2 + 19n + 89 is a perfect square.",
        help="User prompt to run",
    )
    args = ap.parse_args()
    if not (1 <= int(args.passes) <= 8):
        ap.error(f"--passes must be in 1..8, got {args.passes}")

    import mlx.core as mx
    from huggingface_hub import hf_hub_download
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    from looped_qwen38 import LoopConfig, LoopedQwen38
    from speculative import attach_mtp, mtp_speculative_stream

    ckpt_path, meta_path = _resolve_adapter(args.checkpoint, args.variant, args.adapter_repo)
    raw = json.loads(meta_path.read_text()) if (meta_path and meta_path.is_file()) else None
    lc_meta = raw.get("loop_config", raw) if isinstance(raw, dict) else {}
    has_meta_omega = isinstance(raw, dict) and (
        "loop_cd_omega" in raw or (isinstance(lc_meta, dict) and "loop_cd_omega" in lc_meta)
    )
    if args.no_thinking:
        omega = float(args.omega) if args.omega is not None else 0.0
        effective_omega = 0.0
    elif args.omega is not None:
        omega = float(args.omega)
        effective_omega = omega
    elif has_meta_omega:
        raw_omega = raw.get("loop_cd_omega")
        if raw_omega is None and isinstance(lc_meta, dict):
            raw_omega = lc_meta.get("loop_cd_omega")
        omega = float(raw_omega)
        effective_omega = omega
    else:
        omega = 0.15 if int(args.passes) >= 3 else 0.0
        effective_omega = omega

    if raw is not None:
        cfg = LoopConfig.from_metadata(
            raw,
            num_passes=int(args.passes),
            loop_cd_omega=omega,
            loop_cd_thinking=not bool(args.no_thinking),
        )
    else:
        cfg = LoopConfig(
            num_passes=int(args.passes),
            max_passes=max(8, int(args.passes)),
            loop_cd_omega=omega,
            loop_cd_thinking=not bool(args.no_thinking),
        )

    model_spec = args.model
    if model_spec == "auto":
        from scripts.export_mlx_serve_pack import default_hf_repo_for_ram, find_local_qwen38_base

        local_base = find_local_qwen38_base()
        model_spec = str(local_base) if local_base is not None else default_hf_repo_for_ram()

    print(f"Loading base model: {model_spec} ...")
    base_model, tokenizer = load(model_spec)
    model = LoopedQwen38(base_model, cfg)
    model.load_adapters(str(ckpt_path))
    model.eval()

    use_mtp = not args.no_mtp and args.passes > 1
    if use_mtp:
        mtp_file = hf_hub_download(repo_id=args.adapter_repo, filename="model-mtp.safetensors")
        attach_mtp(model, model_dir=None, mtp_weights=mtp_file, freeze_pretrained=True)
        model.eval()

    messages = [{"role": "user", "content": args.prompt}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=not args.no_thinking,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    prompt_ids = tokenizer.encode(prompt_text)

    eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    sampler = make_sampler(temp=float(args.temp)) if args.temp > 0 else None

    print(
        f"\nGenerating (T={args.passes}, LoopCD omega={effective_omega}, thinking={not args.no_thinking}, MTP={'on' if use_mtp else 'off'})...\n"
        + "-" * 72
    )
    t0 = time.perf_counter()
    emitted: list[int] = []

    if use_mtp:
        from speculative import SpecDecodeStats

        stats = SpecDecodeStats()
        for step in mtp_speculative_stream(
            model,
            prompt_ids,
            max_tokens=args.max_tokens,
            num_passes=args.passes,
            eos_token_ids=tuple(eos_ids),
            sampler=sampler,
            stats_out=stats,
        ):
            emitted.append(step.token)
            sys.stdout.write(tokenizer.decode([step.token]))
            sys.stdout.flush()
        dt = max(1e-6, time.perf_counter() - t0)
        print(
            f"\n{'-' * 72}\n"
            f"Emitted {len(emitted)} tokens in {dt:.2f}s ({len(emitted)/dt:.1f} tok/s, "
            f"MTP accept={stats.acceptance_rate*100:.1f}%, {stats.tokens_per_target_forward:.2f} tok/verify)"
        )
    else:
        cache = model.make_loop_cache(args.passes)
        cur = mx.array([prompt_ids], dtype=mx.int32)
        for _ in range(args.max_tokens):
            logits = model.forward(cur, cache=cache, num_passes=args.passes, deep_supervision=False)
            nxt = int(sampler(logits[0, -1]).item()) if sampler else int(mx.argmax(logits[0, -1]).item())
            emitted.append(nxt)
            if nxt in eos_ids:
                break
            sys.stdout.write(tokenizer.decode([nxt]))
            sys.stdout.flush()
            cur = mx.array([[nxt]], dtype=mx.int32)
        dt = max(1e-6, time.perf_counter() - t0)
        print(f"\n{'-' * 72}\nEmitted {len(emitted)} tokens in {dt:.2f}s ({len(emitted)/dt:.1f} tok/s)")


if __name__ == "__main__":
    main()
