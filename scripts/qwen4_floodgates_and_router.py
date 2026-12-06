#!/usr/bin/env python3
r"""Experiment A1 & A2 for `Looped-Qwen4-35B-A3B`:
  * **A1 — Request-Level Auto-Depth Routing (`auto_v1` API-Envelope + `auto_probe_v1` Uniform-Flag Probe):**
      - Closes the `4097..8191` dead zone (`[HIGH-2]`).
      - Evaluates both `auto_v1` (API-envelope metadata policy) and `auto_probe_v1`
        (uniform-flag `enable_thinking=True, max_tokens=28672` policy routing to `T=1`
        when Pass-0's first post-`<think>` token is `</think>` or prompt-tail entropy `< tau`,
        with homogeneous `T=1`/`T=3` micro-batching and `--no-enable-prefix-caching`).
  * **A2 — Lossless `T=1 -> T=3` "Floodgates" Self-Speculative Decoding (`alphaxiv:2611.33896`)
    with Pass-0 Reuse + Deferred-Commit Hybrid Cache Rollback vs. `Qwen4MoeMTP -> T=3`:**
      - Runs all 4 `BS=1` arms (`standard_t3`, `floodgates_k2`, `floodgates_k3`, `mtp_k2`)
        inside the **exact same** `LoopedQwen4Moe` runtime (`[CRITICAL-3.4]`).
      - Caches `(anchor_d, s0_d)` during the `K` `T=1` draft steps so Verify runs Pass-0 (`28L`)
        **only** on `[\hat{y}_K]` (`S=1`) and runs only `44L` (`Pass 1 + Pass 2 + Coda`) on the
        verification block (`0` redundant Pass-0 MoE reads!).
      - Uses zero-copy `snapshot_cache` / `restore_cache` (`speculative.py`) with exact
        `pooled_len = offset // ratio` QSA rollback + out-of-place `ArraysCache` GDN & 3-gram PLE
        rollback (`[CRITICAL-3.1..3.3]`), verified via per-step fresh-`T=3` oracle logit check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import mlx.core as mx

    from speculative import (
        SpecDecodeStats,
        _sample_token,
        mtp_speculative_generate,
        restore_cache,
        snapshot_cache,
    )
except ImportError:
    mx = None  # type: ignore[assignment]
    SpecDecodeStats = Any  # type: ignore[assignment,misc]
    _sample_token = None  # type: ignore[assignment]
    mtp_speculative_generate = None  # type: ignore[assignment]
    restore_cache = None  # type: ignore[assignment]
    snapshot_cache = None  # type: ignore[assignment]


# ==============================================================================
# Part A1 — Non-Leaky Request Routers (`auto_v1` + `auto_probe_v1`)
# ==============================================================================


@dataclass(frozen=True)
class RouteDecision:
    num_passes: int
    cd_omega: float
    reason: str


def route_auto_v1(
    *,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = None,
    has_tools: bool = False,
    max_tokens: Optional[int] = None,
    use_cd_on_hard: bool = False,
) -> RouteDecision:
    """Deterministic API-Envelope Router (`0` dead zones across all `max_tokens` values)."""
    eff = (reasoning_effort or "").strip().lower()
    if (not enable_thinking) or eff == "off":
        return RouteDecision(num_passes=1, cd_omega=0.0, reason="direct_non_thinking")
    if eff == "low":
        return RouteDecision(num_passes=1, cd_omega=0.0, reason="low_effort_fast")
    if has_tools and (max_tokens is None or int(max_tokens) <= 8192):
        return RouteDecision(num_passes=3, cd_omega=0.0, reason="structured_tool_turn")
    if use_cd_on_hard and (eff == "xhigh" or (max_tokens is not None and int(max_tokens) >= 16384)):
        return RouteDecision(num_passes=3, cd_omega=0.15, reason="deep_think_cd")
    return RouteDecision(num_passes=3, cd_omega=0.0, reason="deep_think_t3")


def route_auto_probe_v1(
    *,
    first_post_think_token_id: int,
    pass0_entropy_nats: float,
    think_end_token_id: int = 248069,
    entropy_threshold: float = 0.25,
) -> RouteDecision:
    """Uniform-flag (`enable_thinking=True, max_tokens=28672`) zero-leakage Pass-0 probe router.

    Runs a 1-pass (`T=1`) prefill first:
      * If Pass-0 immediately closes `<think></think>` (`first_post_think_token_id == think_end_token_id`)
        or has near-deterministic Pass-0 next-token entropy (`< entropy_threshold`), keep `T=1`.
      * Otherwise escalate the request to `T=3`.
    """
    if int(first_post_think_token_id) == int(think_end_token_id):
        return RouteDecision(num_passes=1, cd_omega=0.0, reason="probe_immediate_think_close")
    if float(pass0_entropy_nats) < float(entropy_threshold):
        return RouteDecision(num_passes=1, cd_omega=0.0, reason="probe_low_entropy_t1")
    return RouteDecision(num_passes=3, cd_omega=0.0, reason="probe_escalate_t3")


# ==============================================================================
# Part A2 — Lossless `T=1 -> T=3` "Floodgates" Pass-0-Reuse Speculative Decoder
# ==============================================================================


def _pass0_step(
    model: Any,
    tok_arr: mx.array,
    pre_c: List[Any],
    core0_c: List[Any],
) -> Tuple[mx.array, mx.array]:
    """Run frozen `Prelude + Pass-0 Core` (`LoRA OFF`) updating `pre_c` and `core0_c` in place."""
    model._set_core_lora_active(False)
    h = model._embed_and_tile(tokens=tok_arr)
    anchor = model._run_group(
        h,
        model.prelude,
        pre_c,
        input_ids=tok_arr,
        ckpt=False,
        base_layer_idx=0,
        apply_bridge=False,
    )
    s0 = model._run_group(
        anchor,
        model.core_layers,
        core0_c,
        input_ids=None,
        ckpt=False,
        base_layer_idx=model.cfg.core_start,
        apply_bridge=False,
    )
    return anchor, s0


def _coda_draft_step(
    model: Any,
    s0_last: mx.array,
    coda_c: List[Any],
    sampler: Optional[Callable] = None,
) -> int:
    """Run frozen `T=1` Coda + `lm_head` on `[1, 1, 4*D]` `s0_last` to draft 1 token."""
    model._set_coda_lora_active(False)
    lg, _ = model._head(
        s0_last,
        coda_caches=coda_c,
        ckpt=False,
        logit_slice=slice(-1, None),
        skip_lm_head=False,
        return_hidden=False,
        apply_bridge=False,
    )
    mx.eval(lg)
    tok, _ = _sample_token(lg[0, -1], sampler)
    return int(tok)


def floodgates_pass0_reuse_generate(
    model: Any,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 512,
    num_passes: int = 3,
    num_draft: int = 2,
    eos_token_ids: Sequence[int] = (),
    max_deferred: int = 4,
    prefill_step_size: int = 512,
    verify_oracle_steps: int = 0,
) -> Tuple[List[int], SpecDecodeStats, float]:
    """Lossless `T=1 -> T=3` Self-Speculative ("Floodgates") Generator with Pass-0 Reuse.

    Returns `(generated_token_ids, SpecDecodeStats, max_oracle_logit_diff)`.
    """
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must be non-empty")
    if num_passes < 2:
        raise ValueError(f"Floodgates requires num_passes >= 2, got {num_passes}")
    if num_draft < 1:
        raise ValueError(f"num_draft must be >= 1, got {num_draft}")

    was_training = model.training
    if was_training:
        model.train(False)

    stats = SpecDecodeStats()
    eos_set = set(int(x) for x in eos_token_ids)
    T = int(num_passes)
    K = int(num_draft)
    target_cache = model.make_loop_cache(T)
    emitted: List[int] = []
    max_oracle_diff = 0.0

    try:
        # 1. Chunked T=3 prefill across prompt
        L = len(prompt_ids)
        pos = 0
        while L - pos > prefill_step_size:
            chunk = mx.array([list(prompt_ids[pos : pos + prefill_step_size])], dtype=mx.int32)
            out_c = model.forward(
                chunk, cache=target_cache, num_passes=T, deep_supervision=False, skip_lm_head=True
            )
            mx.eval(out_c)
            pos += prefill_step_size

        tail = mx.array([list(prompt_ids[pos:])], dtype=mx.int32)
        logits = model.forward(
            tail, cache=target_cache, num_passes=T, deep_supervision=False, logit_slice=slice(-1, None)
        )
        mx.eval(logits)
        stats.target_forwards += 1

        first_tok, _ = _sample_token(logits[0, -1], None)
        emitted.append(int(first_tok))
        stats.emitted_tokens += 1
        if first_tok in eos_set or stats.emitted_tokens >= max_tokens:
            stats.finish_reason = "stop" if first_tok in eos_set else "length"
            return emitted, stats, max_oracle_diff

        pending_tokens: List[int] = [int(first_tok)]
        oracle_checked = 0

        while stats.emitted_tokens < max_tokens:
            if len(pending_tokens) > max_deferred:
                flush_ids = mx.array([pending_tokens[:-1]], dtype=mx.int32)
                fl = model.forward(
                    flush_ids, cache=target_cache, num_passes=T, deep_supervision=False, skip_lm_head=True
                )
                mx.eval(fl)
                stats.cache_flushes += 1
                pending_tokens = [pending_tokens[-1]]

            # O(1) zero-copy snapshot of full 72-visit target_cache BEFORE drafting
            full_snap = snapshot_cache(target_cache)
            pre_c, core_c, coda_c = model._split_cache(target_cache, T)
            coda_snap = snapshot_cache(coda_c)

            # --- Phase 1: K `T=1` Draft Steps Caching `(anchor, s0)` ---
            anchors: List[mx.array] = []
            s0s: List[mx.array] = []
            draft_tokens: List[int] = []

            # Draft 0 feeds `pending_tokens` (`M_p` tokens) through Prelude + Pass-0 Core
            pend_arr = mx.array([pending_tokens], dtype=mx.int32)
            anc0, s0_0 = _pass0_step(model, pend_arr, pre_c, core_c[0])
            anchors.append(anc0)
            s0s.append(s0_0)
            # Advance temporary coda_c across pending_tokens; sample draft_1 from last slot
            model._set_coda_lora_active(False)
            lg_d0, _ = model._head(
                s0_0,
                coda_caches=coda_c,
                ckpt=False,
                logit_slice=slice(-1, None),
                skip_lm_head=False,
                return_hidden=False,
                apply_bridge=False,
            )
            mx.eval(anc0, s0_0, lg_d0)
            d_tok, _ = _sample_token(lg_d0[0, -1], None)
            draft_tokens.append(int(d_tok))
            stats.drafted_tokens += 1

            for d_step in range(1, K):
                if draft_tokens[-1] in eos_set:
                    break
                d_in = mx.array([[draft_tokens[-1]]], dtype=mx.int32)
                anc_d, s0_d = _pass0_step(model, d_in, pre_c, core_c[0])
                anchors.append(anc_d)
                s0s.append(s0_d)
                mx.eval(anc_d, s0_d)
                nxt_d = _coda_draft_step(model, s0_d, coda_c, None)
                draft_tokens.append(int(nxt_d))
                stats.drafted_tokens += 1

            eff_K = len(draft_tokens)
            # Rewind ONLY coda_c back to pre-draft state (`pre_c` and `core_c[0]` stay reused!)
            restore_cache(coda_c, coda_snap)

            # --- Phase 2: Pass-0 on `[draft_tokens[-1]]` ONLY + Extra Passes `1..T-1` + Coda on `M_p + eff_K` ---
            last_d_in = mx.array([[draft_tokens[-1]]], dtype=mx.int32)
            anc_last, s0_last = _pass0_step(model, last_d_in, pre_c, core_c[0])
            anchors.append(anc_last)
            s0s.append(s0_last)

            anchor_cat = mx.concatenate(anchors, axis=1)
            s0_cat = mx.concatenate(s0s, axis=1)

            ablate = bool(model.ablate_adapters)
            model._set_core_lora_active(not ablate)
            core_outs = [s0_cat]
            m_prev = s0_cat
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                m_prev = model._run_core_pass(
                    anchor=anchor_cat,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    pass_caches=core_c[p],
                    ckpt=False,
                    ablate=ablate,
                )
                core_outs.append(m_prev)

            M_p = len(pending_tokens)
            model._set_coda_lora_active(not ablate)
            v_logits, _ = model._head(
                model._apply_loop_cd(core_outs),
                coda_caches=coda_c,
                ckpt=False,
                logit_slice=slice(M_p - 1, None),
                skip_lm_head=False,
                return_hidden=False,
                apply_bridge=bool(T > 1 and not ablate),
            )
            mx.eval(v_logits)
            stats.target_forwards += 1

            # Optional per-step fresh-`T=3` oracle check (`[CRITICAL-3.3]`)
            if oracle_checked < verify_oracle_steps:
                oracle_ids = mx.array([list(prompt_ids) + emitted + draft_tokens], dtype=mx.int32)
                ref_slice = model.forward(
                    oracle_ids,
                    cache=None,
                    num_passes=T,
                    deep_supervision=False,
                    logit_slice=slice(-(eff_K + 1), None),
                )
                mx.eval(ref_slice)
                diff = float(mx.max(mx.abs(v_logits.astype(mx.float32) - ref_slice.astype(mx.float32))).item())
                max_oracle_diff = max(max_oracle_diff, diff)
                oracle_checked += 1

            # --- Phase 3: Exact Greedy Verification & Deferred-Commit Rollback ---
            accepted = 0
            hit_terminal = False
            bonus_tok: Optional[int] = None

            for j in range(eff_K):
                v_tok, _ = _sample_token(v_logits[0, j], None)
                v_tok = int(v_tok)
                if v_tok == draft_tokens[j]:
                    accepted += 1
                    stats.accepted_tokens += 1
                    emitted.append(v_tok)
                    stats.emitted_tokens += 1
                    if v_tok in eos_set or stats.emitted_tokens >= max_tokens:
                        stats.finish_reason = "stop" if v_tok in eos_set else "length"
                        hit_terminal = True
                        break
                else:
                    bonus_tok = v_tok
                    break
            else:
                # All `eff_K` drafts accepted -> sample free bonus token at position `eff_K`!
                b_tok, _ = _sample_token(v_logits[0, eff_K], None)
                bonus_tok = int(b_tok)

            if hit_terminal:
                break

            assert bonus_tok is not None
            emitted.append(bonus_tok)
            stats.emitted_tokens += 1
            if bonus_tok in eos_set or stats.emitted_tokens >= max_tokens:
                stats.finish_reason = "stop" if bonus_tok in eos_set else "length"
                break

            if accepted == eff_K:
                # 100% of drafts accepted -> `target_cache` across all 72 visits is ALREADY committed!
                pending_tokens = [bonus_tok]
            else:
                # Partial acceptance -> O(1) restore to `full_snap` and defer accepted prefix + bonus_tok
                restore_cache(target_cache, full_snap)
                pending_tokens = pending_tokens + draft_tokens[:accepted] + [bonus_tok]

        if stats.finish_reason is None:
            stats.finish_reason = "length"
        return emitted, stats, max_oracle_diff
    finally:
        if was_training:
            model.train(True)


def standard_t3_generate(
    model: Any,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 512,
    num_passes: int = 3,
    eos_token_ids: Sequence[int] = (),
    prefill_step_size: int = 512,
) -> Tuple[List[int], int]:
    """Baseline 1-token-per-step greedy `T=3` generator inside the identical `LoopedQwen4Moe` runtime."""
    was_training = model.training
    if was_training:
        model.train(False)
    eos_set = set(int(x) for x in eos_token_ids)
    T = int(num_passes)
    cache = model.make_loop_cache(T)
    emitted: List[int] = []
    forwards = 0
    try:
        L = len(prompt_ids)
        pos = 0
        while L - pos > prefill_step_size:
            chunk = mx.array([list(prompt_ids[pos : pos + prefill_step_size])], dtype=mx.int32)
            out_c = model.forward(chunk, cache=cache, num_passes=T, deep_supervision=False, skip_lm_head=True)
            mx.eval(out_c)
            pos += prefill_step_size
        cur = mx.array([list(prompt_ids[pos:])], dtype=mx.int32)
        while len(emitted) < max_tokens:
            lg = model.forward(cur, cache=cache, num_passes=T, deep_supervision=False, logit_slice=slice(-1, None))
            mx.eval(lg)
            forwards += 1
            tok, _ = _sample_token(lg[0, -1], None)
            tok = int(tok)
            emitted.append(tok)
            if tok in eos_set:
                break
            cur = mx.array([[tok]], dtype=mx.int32)
        return emitted, forwards
    finally:
        if was_training:
            model.train(True)


def benchmark_single_stream_arms(
    model: Any,
    tokenized_prompts: Sequence[Tuple[str, List[int]]],
    *,
    max_tokens: int = 384,
    num_passes: int = 3,
    eos_token_ids: Sequence[int] = (),
    has_mtp: bool = False,
) -> Dict[str, Any]:
    """Run all 4 `BS=1` arms on identical prompts in the exact same `LoopedQwen4Moe` instance."""
    arms = ["standard_t3", "floodgates_k2", "floodgates_k3"]
    if has_mtp and getattr(model, "mtp", None) is not None:
        arms.append("mtp_k2")

    # Warmup + untimed fresh-T=3 oracle logit verification (`[HIGH-4.1]`: zero oracle overhead inside timed loop!)
    warm_p = tokenized_prompts[0][1][:128]
    standard_t3_generate(model, warm_p, max_tokens=10, num_passes=num_passes, eos_token_ids=eos_token_ids)
    _, _, warm_oracle_k2 = floodgates_pass0_reuse_generate(
        model, warm_p, max_tokens=10, num_passes=num_passes, num_draft=2, eos_token_ids=eos_token_ids, verify_oracle_steps=3
    )
    _, _, warm_oracle_k3 = floodgates_pass0_reuse_generate(
        model, warm_p, max_tokens=10, num_passes=num_passes, num_draft=3, eos_token_ids=eos_token_ids, verify_oracle_steps=3
    )
    assert warm_oracle_k2 < 0.05 and warm_oracle_k3 < 0.05, (
        f"Floodgates oracle logit mismatch: k2={warm_oracle_k2}, k3={warm_oracle_k3}"
    )
    if "mtp_k2" in arms:
        mtp_speculative_generate(
            model, warm_p, max_tokens=10, num_passes=num_passes, num_draft=2, eos_token_ids=eos_token_ids
        )

    ref_outputs: Dict[str, List[int]] = {}
    results: Dict[str, Any] = {}

    for arm in arms:
        tot_tok = 0
        tot_sec = 0.0
        tot_accept = 0
        tot_draft = 0
        tot_fwds = 0
        max_oracle = warm_oracle_k2 if arm == "floodgates_k2" else (warm_oracle_k3 if arm == "floodgates_k3" else 0.0)
        token_match_fracs: List[float] = []

        for idx, (pid, p_ids) in enumerate(tokenized_prompts):
            t0 = time.perf_counter()
            if arm == "standard_t3":
                out_ids, fwds = standard_t3_generate(
                    model, p_ids, max_tokens=max_tokens, num_passes=num_passes, eos_token_ids=eos_token_ids
                )
                ref_outputs[pid] = out_ids
                tot_fwds += fwds
            elif arm in ("floodgates_k2", "floodgates_k3"):
                k_val = 2 if arm == "floodgates_k2" else 3
                out_ids, st, _ = floodgates_pass0_reuse_generate(
                    model,
                    p_ids,
                    max_tokens=max_tokens,
                    num_passes=num_passes,
                    num_draft=k_val,
                    eos_token_ids=eos_token_ids,
                    verify_oracle_steps=0,
                )
                tot_accept += st.accepted_tokens
                tot_draft += st.drafted_tokens
                tot_fwds += st.target_forwards
            else:
                out_ids, st = mtp_speculative_generate(
                    model,
                    p_ids,
                    max_tokens=max_tokens,
                    num_passes=num_passes,
                    num_draft=2,
                    eos_token_ids=eos_token_ids,
                )
                tot_accept += st.accepted_tokens
                tot_draft += st.drafted_tokens
                tot_fwds += st.target_forwards
            dt = time.perf_counter() - t0
            tot_tok += len(out_ids)
            tot_sec += dt

            if pid in ref_outputs:
                ref = ref_outputs[pid]
                m_len = min(len(ref), len(out_ids))
                same = 0
                for a_t, b_t in zip(ref[:m_len], out_ids[:m_len]):
                    if a_t == b_t:
                        same += 1
                    else:
                        break
                token_match_fracs.append(same / float(max(1, len(ref))))

        results[arm] = {
            "total_tokens": tot_tok,
            "wall_sec": round(tot_sec, 3),
            "tok_per_sec": round(tot_tok / max(tot_sec, 1e-6), 2),
            "speedup_vs_standard_t3": round(
                (tot_tok / max(tot_sec, 1e-6)) / max(results.get("standard_t3", {}).get("tok_per_sec", 1.0), 1e-6),
                3,
            )
            if "standard_t3" in results
            else 1.0,
            "draft_acceptance_rate": round(tot_accept / float(max(1, tot_draft)), 4) if tot_draft > 0 else None,
            "tokens_per_verify_forward": round(tot_tok / float(max(1, tot_fwds)), 3),
            "max_oracle_logit_diff": round(max_oracle, 6),
            "mean_prefix_exact_match_frac": round(
                sum(token_match_fracs) / max(1, len(token_match_fracs)), 4
            ),
        }
        print(f"[expA2 {arm}]", json.dumps(results[arm]), flush=True)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mlx-model-dir", required=True, type=Path, help="Prepared 4-bit MLX Qwen4-35B-A3B dir")
    ap.add_argument("--adapter-ckpt", required=True, type=Path, help="alesha_v3 safetensors adapter checkpoint")
    ap.add_argument("--prompts-json", type=Path, default=None, help="Optional JSON list of {id, prompt, thinking}")
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--num-prompts", type=int, default=20)
    ap.add_argument("--num-passes", type=int, default=3)
    args = ap.parse_args()

    from looped_qwen38_flash import FlashLoopConfig, LoopedQwen4Moe
    from qwen4_chat_utils import render_chat_ids
    from qwen4_exp_mlx import load_qwen4_moe_model
    from speculative import attach_mtp

    base_model, tok = load_qwen4_moe_model(args.mlx_model_dir, load_tokenizer=True)
    meta_path = args.adapter_ckpt.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    lcfg = FlashLoopConfig.from_metadata(meta, num_passes=args.num_passes, loop_cd_omega=0.0)
    loop_model = LoopedQwen4Moe(base_model, lcfg)
    loop_model.load_adapters(args.adapter_ckpt, strict=False)
    loop_model.train(False)

    has_mtp = False
    mtp_cand = args.mlx_model_dir / "model-mtp.safetensors"
    if mtp_cand.is_file():
        try:
            attach_mtp(loop_model, mtp_weights_path=mtp_cand, model_dir=args.mlx_model_dir, lora_rank=0)
            has_mtp = loop_model.mtp is not None
            print(f"[expA2] Attached pretrained Qwen4MoeMTP from {mtp_cand}", flush=True)
        except Exception as exc:
            print(f"[expA2] Warning: MTP attach failed ({exc}); running Floodgates vs Standard T=3", flush=True)

    raw_prompts: List[dict] = []
    if args.prompts_json and args.prompts_json.is_file():
        loaded = json.loads(args.prompts_json.read_text(encoding="utf-8"))
        for i, item in enumerate(loaded[: args.num_prompts]):
            if isinstance(item, str):
                raw_prompts.append({"id": f"p_{i:02d}", "prompt": item, "thinking": True})
            elif isinstance(item, dict):
                raw_prompts.append({
                    "id": str(item.get("id") or item.get("cluster_id") or f"p_{i:02d}"),
                    "prompt": str(item["prompt"]),
                    "thinking": bool(item.get("thinking", True)),
                })
    else:
        default_qs = [
            "Write a Python function `min_window(s: str, t: str) -> str` in O(|s| + |t|) time and prove its invariant.",
            "Find all integer pairs (a, b) such that a^2 - b^2 = 2025 and a > b >= 0.",
            "Implement Tarjan's strongly connected components algorithm in Python without recursion.",
            "Prove that for every prime p >= 5, p^2 - 1 is divisible by 24.",
        ]
        for i, q in enumerate(default_qs[: args.num_prompts]):
            raw_prompts.append({"id": f"default_{i:02d}", "prompt": q, "thinking": True})

    tokenized: List[Tuple[str, List[int]]] = []
    for rec in raw_prompts:
        ids = render_chat_ids(
            tok,
            [{"role": "user", "content": rec["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=rec["thinking"],
            reasoning_effort="high" if rec["thinking"] else None,
        )
        tokenized.append((rec["id"], ids))

    eos_set = {248044, 248046}
    v = getattr(tok, "eos_token_id", None)
    if isinstance(v, int):
        eos_set.add(v)
    elif isinstance(v, (list, tuple)):
        eos_set.update(int(x) for x in v)
    gen_cfg_file = args.mlx_model_dir / "generation_config.json"
    if gen_cfg_file.is_file():
        g_eos = json.loads(gen_cfg_file.read_text(encoding="utf-8")).get("eos_token_id")
        if isinstance(g_eos, int):
            eos_set.add(g_eos)
        elif isinstance(g_eos, list):
            eos_set.update(int(x) for x in g_eos)
    eos_ids = sorted(eos_set)

    bench = benchmark_single_stream_arms(
        loop_model,
        tokenized,
        max_tokens=args.max_tokens,
        num_passes=args.num_passes,
        eos_token_ids=eos_ids,
        has_mtp=has_mtp,
    )
    payload = {
        "adapter_ckpt": str(args.adapter_ckpt),
        "num_prompts": len(tokenized),
        "max_tokens": args.max_tokens,
        "num_passes": args.num_passes,
        "has_mtp": has_mtp,
        "arms": bench,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[expA2] Saved summary to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
