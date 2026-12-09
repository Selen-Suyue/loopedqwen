#!/usr/bin/env python3
"""Controlled 8-Suite (`861`-Rollout/Arm) `v2.2`-Protocol Evaluator & Fast-Slow Cascade
Runner for `Qwen/Qwen4-35B-A3B-FP8` (`jasontitus/loopedqwen`).

Reuses the exact dataset loaders, prompts, `Qwen4Tokenizer` helpers, `28,672 / 32,768`
Budget-Forcing continuation, `avg@3` multi-seed schedule, and execution graders from
`scripts/vllm_eval_v4_six_arm.py` so every score is 1:1 comparable with `docs/SCORECARD_QWEN4_35B.md`.

Supports 3 single-GPU arm execution modes (all running `FULL_DECODE_ONLY` CUDA Graphs):
  1. `single_gear`:
       - `stock_t1` (`40L`, `xhigh`), `stock_low_t1` (`40L`, `low`), `v22_t3` (`72L`, `T=3`),
       - `fast_coda6_t1` / `fast_k10_t1` / `fast_k14_t1` (`T=1` + `VLLM_FAST_SLOW_GEAR=fast`).
  2. `fast_slow_cascade`:
       Staged 3-Gear "Thinking Fast and Slow" execution on a single GPU:
         * Direct / non-thinking suites -> `Fast Gear` (`<40L` or `40L T=1`).
         * Thinking suites:
             (a) Optional N-token System-1 probe (`--probe-tokens`, e.g. `128` tokens up to `</think>`,
                 `logprobs=5`) to detect early `</think>` closes or low-uncertainty traces
                 (`mean_top5_entropy < --probe-entropy-thresh`);
             (b) System-2 `Slow Gear` (`T=3`, `72L` `v2.2` zero-LoRA bridge) up to `</think>`
                 (`stop_token_ids=[248069]`) or `--slow-think-window` tokens (`2048` / `4096`);
             (c) System-1 `Normal Gear` (`T=1`, `40L`) continuation for any Olympiad/LCB rollout
                 still inside `<think>` past `--slow-think-window` up to `--think-budget` (`28,672`),
                 applying the exact official Qwen early-stop continuation if still open at `28,672`;
             (d) System-1 `Fast Gear` (`<40L` Routed-MoE bypass + `SkipGatedCompensator`, or `40L`)
                 for all post-`</think>` final answer/code emission!
  3. `scorecard`:
       Aggregates all completed `*.summary.json` & `*.jsonl` rollouts, computes exact
       replicate-paired binomial Win/Loss (`W/L` & two-sided `p`-value) against `stock_t1`
       and `v22_t3`, and writes `docs/FAST_SLOW_THINKING_QWEN4.md`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FORCED_THINK_CLOSE_TEXT = (
    "\n\nConsidering the limited time by the user, "
    "I have to give the solution based on the thinking directly now."
)

ALL_V22_SUITES: Tuple[str, ...] = (
    "bfcl_tool_calling",
    "agentic_state_planner",
    "humanevalfix_think",
    "livecodebench_v6",
    "lcb_dsv41_all33",
    "aime_2024",
    "aime_2025",
    "humaneval_plus_direct",
)

# Named ablation presets matching `docs/FAST_SLOW_THINKING_QWEN4.md` so callers can invoke
# `--variant <name>` directly or override individual parameters via CLI flags.
ABLATION_VARIANTS: Dict[str, Dict[str, Any]] = {
    "stock_t1": {
        "cascade": False,
        "num_passes": 1,
        "effort_override": "",
        "fast_gear": "",
    },
    "stock_low_t1": {
        "cascade": False,
        "num_passes": 1,
        "effort_override": "low",
        "fast_gear": "",
    },
    "v22_t3": {
        "cascade": False,
        "num_passes": 3,
        "effort_override": "",
        "fast_gear": "",
    },
    "fast_coda6_t1": {
        "cascade": False,
        "num_passes": 1,
        "effort_override": "",
        "fast_gear": "fast",
    },
    "fast_k10_t1": {
        "cascade": False,
        "num_passes": 1,
        "effort_override": "",
        "fast_gear": "fast",
    },
    "fast_slow_t3_t1": {
        "cascade": True,
        "probe_tokens": 0,
        "slow_think_window": 4096,
        "fast_gear": "normal",
    },
    "fast_slow_unified_k10": {
        "cascade": True,
        "probe_tokens": 0,
        "slow_think_window": 4096,
        "fast_gear": "fast",
    },
    "fast_slow_gated_w2048": {
        "cascade": True,
        "probe_tokens": 128,
        "probe_entropy_thresh": 0.18,
        "slow_think_window": 2048,
        "fast_gear": "fast",
    },
}


def apply_variant_preset(args: argparse.Namespace) -> argparse.Namespace:
    """Populate `args` defaults from `--variant` if specified."""
    vname = getattr(args, "variant", "").strip()
    if not vname:
        return args
    if vname not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown --variant {vname!r}; expected one of {sorted(ABLATION_VARIANTS)}")
    preset = ABLATION_VARIANTS[vname]
    if getattr(args, "arm_tag", "stock_t1") == "stock_t1":
        args.arm_tag = vname
    for k, val in preset.items():
        setattr(args, k, val)
    return args


def _binom_two_sided_pvalue(wins: int, losses: int) -> float:
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    # Exact log-space cumulative binomial tail `2 * sum_{j=0..k} C(n, j) * 0.5^n`
    lg_n = math.lgamma(n + 1)
    ln2_n = n * math.log(2.0)
    tail = 0.0
    for j in range(k + 1):
        log_p = lg_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) - ln2_n
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def _resolve_qwen4_loop_arch(model_path: str) -> str:
    cfg_p = Path(model_path) / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        mt = str(cfg.get("model_type", "")).lower()
        archs = [str(a) for a in cfg.get("architectures", [])]
        is_condgen = any("ConditionalGeneration" in a for a in archs)
        sfx = "ForConditionalGeneration" if is_condgen else "ForCausalLM"
        if mt == "qwen4_exp":
            return f"LoopedQwen4Exp{sfx}"
        if mt == "qwen4_moe":
            return f"LoopedQwen4Moe{sfx}"
    m_low = model_path.lower()
    return "LoopedQwen4ExpForCausalLM" if "flash" in m_low else "LoopedQwen4MoeForCausalLM"


def _init_vllm_engine(
    *,
    model_path: str,
    num_passes: int,
    loop_ckpt: str,
    fast_sidecar: str,
    fast_gear: str,
    max_model_len: int,
):
    import torch
    from vllm import LLM

    os.environ["VLLM_PLUGINS"] = "looped_qwen38"
    os.environ.pop("VLLM_LOOPED_CONTROL_T1", None)
    os.environ["VLLM_LOOPED_NUM_PASSES"] = str(num_passes)
    os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.0"
    resolved_loop_ckpt = "none"
    if num_passes > 1 and loop_ckpt and loop_ckpt != "none":
        lp = Path(loop_ckpt)
        if lp.is_file() and not lp.name.endswith("_alesha_v3.safetensors"):
            mp = lp.with_suffix(".json")
            if mp.is_file():
                _m = json.loads(mp.read_text(encoding="utf-8"))
                if _m.get("format") == "looped-qwen4-exp-v1":
                    from scripts.qwen4_self_edit_study import ensure_alesha_v3_pair

                    lp = ensure_alesha_v3_pair(lp)
        resolved_loop_ckpt = str(lp)
    os.environ["VLLM_LOOPED_CKPT"] = resolved_loop_ckpt

    if fast_sidecar and fast_gear == "fast":
        os.environ["VLLM_FAST_SLOW_SIDECAR"] = str(Path(fast_sidecar).resolve())
        os.environ["VLLM_FAST_SLOW_GEAR"] = "fast"
    else:
        os.environ.pop("VLLM_FAST_SLOW_SIDECAR", None)
        os.environ.pop("VLLM_FAST_SLOW_GEAR", None)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    max_num_seqs = 128 if vram_gb >= 120 else (104 if vram_gb >= 90 else 80)
    topo_tag = f"T{num_passes}_fs_{fast_gear or 'none'}"
    loop_arch = _resolve_qwen4_loop_arch(model_path)
    is_condgen = loop_arch.endswith("ForConditionalGeneration")

    base_kw: Dict[str, Any] = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="auto" if "fp8" in model_path.lower() else "bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.92,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=16384,
        enable_prefix_caching=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cache_dir": f"/tmp/vllm_fs_compile_{topo_tag}_{os.getpid()}",
        },
        hf_overrides={"architectures": [loop_arch]},
        worker_extension_cls="vllm_looped_qwen38.worker_ext.LoopedWorkerExtension",
        additional_config={"gdn_prefill_backend": "triton"},
    )
    if is_condgen:
        base_kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    candidates = [
        {"attention_config": {"indexer_kv_dtype": "fp8"}, "engram_config": {"cpu_offload": True}},
        {"attention_config": {"indexer_kv_dtype": "fp8"}},
        {},
    ]
    llm = None
    for extra_kw in candidates:
        trial_kw = dict(base_kw)
        if "engram_config" not in extra_kw:
            trial_kw["max_num_seqs"] = 64 if vram_gb >= 90 else 44
        try:
            llm = LLM(**trial_kw, **extra_kw)
            print(f"[fs-vllm] Engine ready: T={num_passes} gear={fast_gear or 'normal'} extra={extra_kw}", flush=True)
            break
        except (TypeError, ValueError) as exc:
            print(f"[fs-vllm] Candidate {extra_kw} rejected ({exc}); trying fallback...", flush=True)
    if llm is None:
        llm = LLM(**base_kw)
    return llm


def run_batch_subprocess_worker(args: argparse.Namespace) -> None:
    """Isolated single-gear vLLM subprocess executing a serialized batch of token prompts."""
    from vllm import SamplingParams

    payload = json.loads(Path(args.batch_in).read_text(encoding="utf-8"))
    llm = _init_vllm_engine(
        model_path=args.model,
        num_passes=int(payload["num_passes"]),
        loop_ckpt=str(payload.get("loop_ckpt", "")),
        fast_sidecar=str(payload.get("fast_sidecar", "")),
        fast_gear=str(payload.get("fast_gear", "")),
        max_model_len=int(payload["max_model_len"]),
    )
    prompts = [{"prompt_token_ids": p} for p in payload["prompt_token_ids_list"]]
    sps = []
    for sp_d in payload["sampling_params_list"]:
        sps.append(SamplingParams(**sp_d))

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sps)
    wall_s = time.perf_counter() - t0

    results = []
    for o in outs:
        g = o.outputs[0]
        tids = list(g.token_ids)
        fin = str(g.finish_reason or "stop")
        s_reason = getattr(g, "stop_reason", None)
        # Extract mean top-5 entropy across non-boilerplate tokens (`t >= 4`) if logprobs were requested
        mean_ent: Optional[float] = None
        if getattr(g, "logprobs", None) and len(g.logprobs) > 0:
            start_idx = 4 if len(g.logprobs) > 6 else 0
            ents: List[float] = []
            for lp_dict in g.logprobs[start_idx:]:
                if not lp_dict:
                    continue
                lps = [float(v.logprob) for v in lp_dict.values()]
                mx = max(lps)
                ps = [math.exp(lp - mx) for lp in lps]
                z = sum(ps)
                ps = [p / z for p in ps]
                ents.append(-sum(p * math.log(max(p, 1e-12)) for p in ps))
            if ents:
                mean_ent = sum(ents) / float(len(ents))
        results.append(
            {
                "token_ids": tids,
                "finish_reason": fin,
                "stop_reason": s_reason if isinstance(s_reason, (int, str)) else None,
                "mean_ent": mean_ent,
            }
        )

    Path(args.batch_out).write_text(
        json.dumps({"wall_sec": wall_s, "results": results}), encoding="utf-8"
    )


def _invoke_gear_batch(
    *,
    model_path: str,
    num_passes: int,
    loop_ckpt: str,
    fast_sidecar: str,
    fast_gear: str,
    max_model_len: int,
    prompt_token_ids_list: List[List[int]],
    sampling_params_list: List[Dict[str, Any]],
) -> Tuple[float, List[Dict[str, Any]]]:
    if not prompt_token_ids_list:
        return 0.0, []
    with tempfile.TemporaryDirectory(prefix="fs_gear_") as td:
        in_p = Path(td) / "in.json"
        out_p = Path(td) / "out.json"
        in_p.write_text(
            json.dumps(
                {
                    "num_passes": num_passes,
                    "loop_ckpt": loop_ckpt,
                    "fast_sidecar": fast_sidecar,
                    "fast_gear": fast_gear,
                    "max_model_len": max_model_len,
                    "prompt_token_ids_list": prompt_token_ids_list,
                    "sampling_params_list": sampling_params_list,
                }
            ),
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--subworker",
            "--model",
            model_path,
            "--batch-in",
            str(in_p),
            "--batch-out",
            str(out_p),
        ]
        subprocess.run(cmd, check=True)
        res = json.loads(out_p.read_text(encoding="utf-8"))
        return float(res["wall_sec"]), res["results"]


def _effective_fast_layers(fast_sidecar: str) -> float:
    if not fast_sidecar:
        return 40.0
    mp = Path(fast_sidecar).with_suffix(".json")
    if not mp.is_file():
        return 35.0
    meta = json.loads(mp.read_text(encoding="utf-8"))
    k = len(meta.get("fast_slow_config", {}).get("fast_gear_dropped_routed", []))
    # Routed 512-expert MoE accounts for ~46% of a Qwen4 decoder layer's active compute
    return round(40.0 - 0.46 * k, 2)


def evaluate_arm(args: argparse.Namespace) -> None:
    from qwen4_chat_utils import (
        decode_tokens_keep_think,
        encode_text_with_specials,
        load_tokenizer_safe,
        make_vllm_prompt,
    )
    from scripts.vllm_eval_v4_six_arm import (
        DSV41_ALL33_IDS,
        DSV41_LCB20_IDS,
        DSV41_R13_IDS,
        DSV41_SMOKE4_IDS,
        build_prompt_v4,
        grade_humaneval_plus,
        grade_v4,
        load_all_v4_suites,
    )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_bench_cache"
    suites = load_all_v4_suites(
        cache_dir,
        think_cap=args.think_cap,
        include_dsv41_all33=True,
    )
    if args.only_suites:
        keep = {s.strip() for s in args.only_suites.split(",") if s.strip()}
        suites = {k: v for k, v in suites.items() if k in keep}

    if "humaneval_plus_direct" in suites and suites["humaneval_plus_direct"]["items"]:
        he0 = suites["humaneval_plus_direct"]["items"][0]
        if he0.get("canonical_solution"):
            assert grade_humaneval_plus(he0, he0["canonical_solution"]), "HumanEval/0 self-test failed!"

    tok = load_tokenizer_safe(args.model)
    te_ids = encode_text_with_specials(tok, "</think>", allow_special=True)
    assert len(te_ids) == 1, f"Expected single </think> token id, got {te_ids}"
    think_end_id = int(te_ids[0])
    forced_suffix_ids = encode_text_with_specials(
        tok, FORCED_THINK_CLOSE_TEXT, allow_special=False
    ) + [think_end_id]

    max_model_len = min(args.think_cap + 4096, 40960)
    tag = args.arm_tag
    fast_l_eff = _effective_fast_layers(args.fast_sidecar) if args.fast_gear == "fast" else 40.0

    # If `single_gear`, keep ONE persistent vLLM engine hot across all 8 suites for max speed!
    persistent_llm = None
    if not args.cascade:
        if all((out_dir / f"{sn}_{tag}.summary.json").exists() for sn in suites):
            print(f"[skip-arm] All suites for {tag} already complete!", flush=True)
            return
        persistent_llm = _init_vllm_engine(
            model_path=args.model,
            num_passes=args.num_passes,
            loop_ckpt=args.v22_ckpt,
            fast_sidecar=args.fast_sidecar,
            fast_gear=args.fast_gear,
            max_model_len=max_model_len,
        )

    from vllm import SamplingParams

    for sname, scfg in suites.items():
        sum_path = out_dir / f"{sname}_{tag}.summary.json"
        rec_path = out_dir / f"{sname}_{tag}.jsonl"
        if sum_path.exists():
            print(f"[skip] {sname} :: {tag} already scored", flush=True)
            continue

        thinking = bool(scfg["thinking"])
        items = scfg["items"]
        is_stochastic = float(scfg["temp"]) > 0.0 and sname in ("aime_2024", "aime_2025", "livecodebench_v6")
        k_reps = max(1, int(args.stochastic_n)) if is_stochastic else 1
        arm_effort = ("low" if args.effort_override == "low" else scfg.get("effort")) if thinking else None

        prompt_ids_list: List[List[int]] = []
        sp_dicts: List[Dict[str, Any]] = []
        for rep in range(k_reps):
            for i, it in enumerate(items):
                up = build_prompt_v4(sname, it)
                p_obj, plen = make_vllm_prompt(tok, up, enable_thinking=thinking, reasoning_effort=arm_effort)
                req_max = max(256, min(int(scfg["max_tokens"]), max_model_len - plen - 64))
                sp_d: Dict[str, Any] = {
                    "temperature": float(scfg["temp"]),
                    "top_p": float(scfg["top_p"]),
                    "max_tokens": req_max,
                    "skip_special_tokens": False,
                }
                if int(scfg["top_k"]) > 0:
                    sp_d["top_k"] = int(scfg["top_k"])
                if float(scfg["temp"]) > 0.0:
                    sp_d["seed"] = 42 + rep * 10000 + i
                prompt_ids_list.append(list(p_obj["prompt_token_ids"]))
                sp_dicts.append(sp_d)

        n_reqs = len(prompt_ids_list)
        forced_flags = [False] * n_reqs
        ans_reserve = 4096 if int(scfg["max_tokens"]) >= 16384 else 2048
        eff_budget = min(int(args.think_budget), max(2048, int(scfg["max_tokens"]) - ans_reserve)) if args.think_budget > 0 else int(scfg["max_tokens"])

        slow_tok_total = 0
        normal_tok_total = 0
        fast_tok_total = 0

        if not args.cascade:
            # --- Single-Gear Exact v2.2 Execution ---
            assert persistent_llm is not None
            prompts_v = [{"prompt_token_ids": p} for p in prompt_ids_list]
            t0 = time.perf_counter()
            if args.think_budget > 0 and thinking:
                sps_p1 = []
                for sd in sp_dicts:
                    d1 = dict(sd)
                    d1["max_tokens"] = min(int(sd["max_tokens"]), eff_budget)
                    sps_p1.append(SamplingParams(**d1))
                outs_p1 = persistent_llm.generate(prompts_v, sps_p1)
                gen_ids = [list(o.outputs[0].token_ids) for o in outs_p1]
                fin_reasons = [str(o.outputs[0].finish_reason or "stop") for o in outs_p1]

                cont_idx, cont_prompts, cont_sps = [], [], []
                for j, (g1, f1) in enumerate(zip(gen_ids, fin_reasons)):
                    if f1 != "length" or int(sp_dicts[j]["max_tokens"]) <= len(g1):
                        continue
                    if think_end_id not in g1:
                        forced_flags[j] = True
                        g1 = g1 + forced_suffix_ids
                        gen_ids[j] = g1
                    rem = int(sp_dicts[j]["max_tokens"]) - len(g1)
                    if rem < 32:
                        continue
                    d2 = dict(sp_dicts[j])
                    d2["max_tokens"] = rem
                    if "seed" in d2 and d2["seed"] is not None:
                        d2["seed"] = int(d2["seed"]) + 777777
                    cont_idx.append(j)
                    cont_prompts.append({"prompt_token_ids": prompt_ids_list[j] + g1})
                    cont_sps.append(SamplingParams(**d2))
                if cont_idx:
                    outs_p2 = persistent_llm.generate(cont_prompts, cont_sps)
                    for j, o2 in zip(cont_idx, outs_p2):
                        gen_ids[j] = gen_ids[j] + list(o2.outputs[0].token_ids)
                        fin_reasons[j] = str(o2.outputs[0].finish_reason or "stop")
            else:
                outs_all = persistent_llm.generate(prompts_v, [SamplingParams(**sd) for sd in sp_dicts])
                gen_ids = [list(o.outputs[0].token_ids) for o in outs_all]
                fin_reasons = [str(o.outputs[0].finish_reason or "stop") for o in outs_all]
            wall_s = time.perf_counter() - t0
            tot_t = sum(len(g) for g in gen_ids)
            if args.num_passes >= 3:
                slow_tok_total = tot_t
            elif args.fast_gear == "fast":
                fast_tok_total = tot_t
            else:
                normal_tok_total = tot_t
        else:
            # --- 3-Gear "Thinking Fast and Slow" Cascade Execution ---
            wall_s = 0.0
            gen_ids = [[] for _ in range(n_reqs)]
            fin_reasons = ["stop"] * n_reqs

            if not thinking:
                # Non-thinking direct suite -> 100% System-1 Fast Gear!
                w_dir, res_dir = _invoke_gear_batch(
                    model_path=args.model,
                    num_passes=1,
                    loop_ckpt="",
                    fast_sidecar=args.fast_sidecar,
                    fast_gear=args.fast_gear,
                    max_model_len=max_model_len,
                    prompt_token_ids_list=prompt_ids_list,
                    sampling_params_list=sp_dicts,
                )
                wall_s += w_dir
                for j, r in enumerate(res_dir):
                    gen_ids[j] = r["token_ids"]
                    fin_reasons[j] = r["finish_reason"]
                    fast_tok_total += len(r["token_ids"])
            else:
                slow_indices: List[int] = list(range(n_reqs))
                fast_think_indices: List[int] = []
                if int(args.probe_tokens) > 0:
                    # Optional Stage 0: System-1 Fast Probe (`probe_tokens` up to `</think>`)
                    probe_sps = []
                    for sd in sp_dicts:
                        pd = dict(sd)
                        pd["max_tokens"] = min(int(args.probe_tokens), int(sd["max_tokens"]), eff_budget)
                        pd["logprobs"] = 5
                        pd["stop_token_ids"] = [think_end_id]
                        probe_sps.append(pd)
                    w_pr, res_pr = _invoke_gear_batch(
                        model_path=args.model,
                        num_passes=1,
                        loop_ckpt="",
                        fast_sidecar=args.fast_sidecar,
                        fast_gear=args.fast_gear,
                        max_model_len=max_model_len,
                        prompt_token_ids_list=prompt_ids_list,
                        sampling_params_list=probe_sps,
                    )
                    wall_s += w_pr
                    slow_indices = []
                    n_early_close = 0
                    for j, r in enumerate(res_pr):
                        tids = list(r["token_ids"])
                        if r.get("stop_reason") == think_end_id and (not tids or tids[-1] != think_end_id):
                            tids.append(think_end_id)
                        ment = r.get("mean_ent")
                        if think_end_id in tids:
                            # Trivial item already finished `<think>` inside the System-1 probe!
                            gen_ids[j] = tids
                            fin_reasons[j] = r["finish_reason"]
                            if args.fast_gear == "fast":
                                fast_tok_total += len(tids)
                            else:
                                normal_tok_total += len(tids)
                            n_early_close += 1
                        elif ment is not None and ment < args.probe_entropy_thresh:
                            # Low-uncertainty trace: keep valid probe tokens and continue in System-1
                            gen_ids[j] = tids
                            fin_reasons[j] = r["finish_reason"]
                            if args.fast_gear == "fast":
                                fast_tok_total += len(tids)
                            else:
                                normal_tok_total += len(tids)
                            fast_think_indices.append(j)
                        else:
                            # High-uncertainty problem: escalate to System-2 `T=3` (`72L`)!
                            if args.fast_gear == "fast":
                                fast_tok_total += len(tids)
                            else:
                                normal_tok_total += len(tids)
                            slow_indices.append(j)

                    print(
                        f"[fs-cascade] {sname}::{tag} probe({args.probe_tokens}t)={w_pr:.2f}s -> "
                        f"early_close={n_early_close}, fast_T1={len(fast_think_indices)}, slow_T3={len(slow_indices)}",
                        flush=True,
                    )

                # Stage 1: System-2 Slow Thinking Window (`T=3`, `72L`) up to `</think>` or `slow_think_window`
                if slow_indices:
                    slow_p_list = [prompt_ids_list[j] for j in slow_indices]
                    slow_sp_list = []
                    for j in slow_indices:
                        sd = dict(sp_dicts[j])
                        sd["max_tokens"] = min(int(sd["max_tokens"]), eff_budget, int(args.slow_think_window))
                        sd["stop_token_ids"] = [think_end_id]
                        slow_sp_list.append(sd)
                    w_s1, res_s1 = _invoke_gear_batch(
                        model_path=args.model,
                        num_passes=3,
                        loop_ckpt=args.v22_ckpt,
                        fast_sidecar="",
                        fast_gear="",
                        max_model_len=max_model_len,
                        prompt_token_ids_list=slow_p_list,
                        sampling_params_list=slow_sp_list,
                    )
                    wall_s += w_s1
                    for j, r in zip(slow_indices, res_s1):
                        tids = list(r["token_ids"])
                        if r.get("stop_reason") == think_end_id and (not tids or tids[-1] != think_end_id):
                            tids.append(think_end_id)
                        gen_ids[j] = tids
                        fin_reasons[j] = r["finish_reason"]
                        slow_tok_total += len(tids)

                # Stage 2: Normal `T=1` (`40L`) Thinking Continuation (for fast-probed items AND long tails still thinking!)
                t1_think_idx, t1_think_p, t1_think_sp = [], [], []
                for j in range(n_reqs):
                    g_cur = gen_ids[j]
                    if j in fast_think_indices:
                        rem_b = min(int(sp_dicts[j]["max_tokens"]), eff_budget) - len(g_cur)
                    elif think_end_id not in g_cur and fin_reasons[j] == "length" and len(g_cur) < eff_budget:
                        rem_b = eff_budget - len(g_cur)
                    else:
                        continue
                    if rem_b < 8:
                        continue
                    sd = dict(sp_dicts[j])
                    sd["max_tokens"] = rem_b
                    sd["stop_token_ids"] = [think_end_id]
                    if "seed" in sd and sd["seed"] is not None:
                        sd["seed"] = int(sd["seed"]) + 333333
                    t1_think_idx.append(j)
                    t1_think_p.append(prompt_ids_list[j] + g_cur)
                    t1_think_sp.append(sd)

                if t1_think_idx:
                    w_s2, res_s2 = _invoke_gear_batch(
                        model_path=args.model,
                        num_passes=1,
                        loop_ckpt="",
                        fast_sidecar="",
                        fast_gear="",
                        max_model_len=max_model_len,
                        prompt_token_ids_list=t1_think_p,
                        sampling_params_list=t1_think_sp,
                    )
                    wall_s += w_s2
                    for j, r in zip(t1_think_idx, res_s2):
                        tids = list(r["token_ids"])
                        if r.get("stop_reason") == think_end_id and (not tids or tids[-1] != think_end_id):
                            tids.append(think_end_id)
                        gen_ids[j] = gen_ids[j] + tids
                        fin_reasons[j] = r["finish_reason"]
                        normal_tok_total += len(tids)

                # Budget-Forcing check at `eff_budget` (exact v2.2 protocol)
                for j in range(n_reqs):
                    if think_end_id not in gen_ids[j] and fin_reasons[j] == "length" and int(sp_dicts[j]["max_tokens"]) > len(gen_ids[j]):
                        forced_flags[j] = True
                        gen_ids[j] = gen_ids[j] + forced_suffix_ids

                # Stage 3: System-1 Fast Gear (`<40L` Routed-MoE skip + Compensator) for ALL post-`</think>` final answers!
                ans_idx, ans_p, ans_sp = [], [], []
                for j in range(n_reqs):
                    g_cur = gen_ids[j]
                    if think_end_id not in g_cur:
                        continue
                    rem = int(sp_dicts[j]["max_tokens"]) - len(g_cur)
                    if rem < 32:
                        continue
                    sd = dict(sp_dicts[j])
                    sd["max_tokens"] = rem
                    if "seed" in sd and sd["seed"] is not None:
                        sd["seed"] = int(sd["seed"]) + 777777
                    ans_idx.append(j)
                    ans_p.append(prompt_ids_list[j] + g_cur)
                    ans_sp.append(sd)

                if ans_idx:
                    w_s3, res_s3 = _invoke_gear_batch(
                        model_path=args.model,
                        num_passes=1,
                        loop_ckpt="",
                        fast_sidecar=args.fast_sidecar,
                        fast_gear=args.fast_gear,
                        max_model_len=max_model_len,
                        prompt_token_ids_list=ans_p,
                        sampling_params_list=ans_sp,
                    )
                    wall_s += w_s3
                    for j, r in zip(ans_idx, res_s3):
                        tids = list(r["token_ids"])
                        gen_ids[j] = gen_ids[j] + tids
                        fin_reasons[j] = r["finish_reason"]
                        if args.fast_gear == "fast":
                            fast_tok_total += len(tids)
                        else:
                            normal_tok_total += len(tids)

        # --- Exact v2.2 Grading & Per-Problem Record Serialization ---
        n_pass_sum = 0.0
        n_unforced_pass_sum = 0.0
        tot_gen_toks = 0
        all_think_toks: List[int] = []
        n_len_trunc = 0
        n_forced_tot = sum(1 for x in forced_flags if x)
        rows_out: List[dict] = []
        n_items = len(items)

        for i, it in enumerate(items):
            rep_oks, rep_unforced_oks = [], []
            rep_toks, rep_think_toks = [], []
            rep_forced, rep_fins = [], []
            for rep in range(k_reps):
                flat_idx = rep * n_items + i
                tids = gen_ids[flat_idx]
                fin = fin_reasons[flat_idx]
                ntok = len(tids)
                tot_gen_toks += ntok
                if fin == "length":
                    n_len_trunc += 1
                raw_txt = decode_tokens_keep_think(tok, tids, "")
                full_txt = (
                    f"<think>\n{raw_txt}"
                    if (thinking and not raw_txt.lstrip().startswith("<think>"))
                    else raw_txt
                )
                if not thinking:
                    th_tok = 0
                elif think_end_id in tids:
                    th_tok = tids.index(think_end_id)
                else:
                    cut_pos = raw_txt.find("</think>")
                    th_tok = ntok if cut_pos < 0 else int(round(ntok * cut_pos / max(1, len(raw_txt))))
                all_think_toks.append(th_tok)

                was_forced = bool(forced_flags[flat_idx])
                ok = (fin == "stop") and bool(grade_v4(sname, it, full_txt, thinking=thinking))
                unforced_ok = bool(ok and not was_forced)
                rep_oks.append(ok)
                rep_unforced_oks.append(unforced_ok)
                rep_toks.append(ntok)
                rep_think_toks.append(th_tok)
                rep_forced.append(was_forced)
                rep_fins.append(fin)

            p_cnt = sum(1 for x in rep_oks if x)
            up_cnt = sum(1 for x in rep_unforced_oks if x)
            p_frac = p_cnt / float(k_reps)
            up_frac = up_cnt / float(k_reps)
            n_pass_sum += p_frac
            n_unforced_pass_sum += up_frac
            qid = str(it.get("question_id") or it.get("task_id") or it.get("id") or i)
            rows_out.append(
                {
                    "i": i,
                    "question_id": qid,
                    "passed": bool(p_cnt >= (k_reps + 1) // 2),
                    "passed_count": p_cnt,
                    "k_reps": k_reps,
                    "pass_frac": round(p_frac, 4),
                    "unforced_pass_frac": round(up_frac, 4),
                    "tokens": round(sum(rep_toks) / float(k_reps), 1),
                    "think_tokens": round(sum(rep_think_toks) / float(k_reps), 1),
                    "rep_oks": rep_oks,
                    "rep_unforced_oks": rep_unforced_oks,
                    "rep_toks": rep_toks,
                    "rep_think_toks": rep_think_toks,
                    "rep_forced": rep_forced,
                    "finish": rep_fins[0] if k_reps == 1 else ("length" if all(f == "length" for f in rep_fins) else "stop"),
                }
            )

        with rec_path.open("w", encoding="utf-8") as rf:
            for r in rows_out:
                rf.write(json.dumps(r) + "\n")

        total_rollouts = max(1, len(items) * k_reps)
        sorted_th = sorted(all_think_toks)
        med_th = float(sorted_th[len(sorted_th) // 2]) if sorted_th else 0.0
        tot_counted = max(1, slow_tok_total + normal_tok_total + fast_tok_total)
        mean_l_eff = (
            72.0 * slow_tok_total + 40.0 * normal_tok_total + fast_l_eff * fast_tok_total
        ) / float(tot_counted)

        summary: Dict[str, Any] = {
            "arm": tag,
            "suite": sname,
            "cascade": bool(args.cascade),
            "slow_think_window": int(args.slow_think_window) if args.cascade else 0,
            "fast_gear": args.fast_gear or "none",
            "fast_l_eff": fast_l_eff,
            "mean_effective_layers": round(mean_l_eff, 2),
            "slow_tok_frac": round(slow_tok_total / float(tot_counted), 4),
            "normal_tok_frac": round(normal_tok_total / float(tot_counted), 4),
            "fast_tok_frac": round(fast_tok_total / float(tot_counted), 4),
            "effort": arm_effort or "off",
            "think_budget": int(args.think_budget) if thinking else 0,
            "n": len(items),
            "k_reps": k_reps,
            "passed": round(n_pass_sum, 2) if k_reps > 1 else int(round(n_pass_sum)),
            "acc_pct": round(100.0 * n_pass_sum / max(1, len(items)), 2),
            "unforced_acc_pct": round(100.0 * n_unforced_pass_sum / max(1, len(items)), 2),
            "forced_pct": round(100.0 * n_forced_tot / float(total_rollouts), 2),
            "mean_tokens": round(tot_gen_toks / float(total_rollouts), 1),
            "mean_think_tokens": round(sum(all_think_toks) / float(total_rollouts), 1),
            "median_think_tokens": round(med_th, 1),
            "total_tokens": tot_gen_toks,
            "wall_sec": round(wall_s, 2),
            "tok_per_sec": round(tot_gen_toks / max(wall_s, 1e-6), 1),
            "trunc_pct": round(100.0 * n_len_trunc / float(total_rollouts), 2),
        }
        if sname in ("livecodebench_v6", "lcb_dsv41_all33"):
            by_q = {r["question_id"]: r for r in rows_out}
            dsv_subs = {}
            for sub_name, sub_ids in (
                ("all33", DSV41_ALL33_IDS),
                ("smoke4", DSV41_SMOKE4_IDS),
                ("lcb_v6_20", DSV41_LCB20_IDS),
                ("R13", DSV41_R13_IDS),
            ):
                matched = [by_q[q] for q in sub_ids if q in by_q]
                if matched:
                    p_sub = sum(float(r["pass_frac"]) for r in matched)
                    dsv_subs[sub_name] = {
                        "passed": round(p_sub, 2),
                        "n": len(matched),
                        "acc_pct": round(100.0 * p_sub / len(matched), 2),
                    }
            if dsv_subs:
                summary["dsv41_subsets"] = dsv_subs

        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DONE {sname} :: {tag}] Acc={summary['acc_pct']:.2f}% (unforced {summary['unforced_acc_pct']:.2f}%) | "
            f"think={summary['mean_think_tokens']}/{summary['median_think_tokens']} | "
            f"L_eff={summary['mean_effective_layers']} | wall={summary['wall_sec']}s ({summary['tok_per_sec']} tok/s)",
            flush=True,
        )


def build_scorecard(eval_dir: Path, out_md: Path) -> Dict[str, Any]:
    summaries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for fp in sorted(eval_dir.glob("*.summary.json")):
        d = json.load(fp.open(encoding="utf-8"))
        summaries.setdefault(d["arm"], {})[d["suite"]] = d

    arms = [a for a in (
        "stock_t1",
        "stock_low_t1",
        "v22_t3",
        "fast_coda6_t1",
        "fast_k10_t1",
        "fast_slow_t3_t1",
        "fast_slow_unified_k10",
        "fast_slow_gated_w2048",
    ) if a in summaries]
    for extra in sorted(summaries):
        if extra not in arms:
            arms.append(extra)

    def _paired_wl(arm_a: str, arm_b: str, unforced: bool = False) -> Tuple[int, int, float]:
        w = l = 0
        key = "rep_unforced_oks" if unforced else "rep_oks"
        for sn in ALL_V22_SUITES:
            fa = eval_dir / f"{sn}_{arm_a}.jsonl"
            fb = eval_dir / f"{sn}_{arm_b}.jsonl"
            if not (fa.is_file() and fb.is_file()):
                continue
            ra = {json.loads(x)["question_id"]: json.loads(x) for x in fa.read_text().splitlines() if x.strip()}
            rb = {json.loads(x)["question_id"]: json.loads(x) for x in fb.read_text().splitlines() if x.strip()}
            for qid, row_a in ra.items():
                if qid not in rb:
                    continue
                for oa, ob in zip(row_a[key], rb[qid][key]):
                    if oa and not ob:
                        w += 1
                    elif ob and not oa:
                        l += 1
        return w, l, _binom_two_sided_pvalue(w, l)

    report: Dict[str, Any] = {"arms": {}, "paired_comparisons": {}}
    lines = [
        "# Thinking Fast and Slow (`FastSlowQwen4`) — Controlled `v2.2`-Protocol 8-Suite Scorecard",
        "",
        "Evaluated under the exact `jasontitus/loopedqwen v2.2` non-confounded protocol (`Qwen/Qwen4-35B-A3B-FP8`, "
        "`--think-cap 32768 --think-budget 28672 --stochastic-n 3`, `861` rollouts/arm across 8 suites, "
        "`FULL_DECODE_ONLY` CUDA Graphs on `NVIDIA H20 96 GiB`).",
        "",
        "## 1. Primary 8-Suite Accuracy, Effective Depth (`L_eff`), & Single-GPU Wall-Clock",
        "",
        "| Suite (`Rollouts`) | " + " | ".join(f"`{a}`" for a in arms) + " |",
        "| :--- | " + " | ".join(":---:" for _ in arms) + " |",
    ]

    for sn in ALL_V22_SUITES:
        cells = []
        n_roll = "-"
        for a in arms:
            s = summaries.get(a, {}).get(sn)
            if s:
                n_roll = str(int(s["n"]) * int(s["k_reps"]))
                cells.append(f"`{s['acc_pct']:.2f}%` (`{s['unforced_acc_pct']:.2f}%`)")
            else:
                cells.append("—")
        lines.append(f"| **`{sn}`** (`{n_roll}`) | " + " | ".join(cells) + " |")

    macro_cells, unforced_cells, leff_cells, wall_cells, tps_cells = [], [], [], [], []
    for a in arms:
        by_s = summaries[a]
        present = [by_s[sn] for sn in ALL_V22_SUITES if sn in by_s]
        if not present:
            continue
        m_acc = sum(x["acc_pct"] for x in present) / len(present)
        m_unf = sum(x["unforced_acc_pct"] for x in present) / len(present)
        tot_tok = sum(x["total_tokens"] for x in present)
        tot_wall = sum(x["wall_sec"] for x in present)
        w_leff = sum(x["mean_effective_layers"] * x["total_tokens"] for x in present) / max(1, tot_tok)
        eff_tps = tot_tok / max(tot_wall, 1e-6)
        report["arms"][a] = {
            "suites_completed": len(present),
            "macro_acc_pct": round(m_acc, 2),
            "macro_unforced_acc_pct": round(m_unf, 2),
            "token_weighted_effective_layers": round(w_leff, 2),
            "total_wall_sec": round(tot_wall, 1),
            "total_tokens": tot_tok,
            "overall_tok_per_sec": round(eff_tps, 1),
        }
        macro_cells.append(f"**`{m_acc:.2f}%`**")
        unforced_cells.append(f"`{m_unf:.2f}%`")
        leff_cells.append(f"`{w_leff:.1f}L`")
        wall_cells.append(f"`{tot_wall:.0f}s`")
        tps_cells.append(f"`{eff_tps:.1f}`")

    lines.extend(
        [
            "| **Macro Budgeted `Acc%`** | " + " | ".join(macro_cells) + " |",
            "| **Macro Unforced `Acc%`** | " + " | ".join(unforced_cells) + " |",
            "| **Token-Weighted `L_eff`** | " + " | ".join(leff_cells) + " |",
            "| **Total 1-GPU Wall-Clock (`s`)** | " + " | ".join(wall_cells) + " |",
            "| **Mean Throughput (`tok/s`)** | " + " | ".join(tps_cells) + " |",
            "",
            "## 2. Replicate-Paired Binomial Accuracy Comparisons (`861` Seed-Matched Rollouts)",
            "",
        ]
    )

    for cand in arms:
        for ref in ("stock_t1", "v22_t3", "stock_low_t1"):
            if cand == ref or ref not in summaries:
                continue
            w, l, pv = _paired_wl(cand, ref, unforced=False)
            wu, lu, pvu = _paired_wl(cand, ref, unforced=True)
            key = f"{cand}_vs_{ref}"
            report["paired_comparisons"][key] = {
                "budgeted_wl": [w, l],
                "budgeted_p": round(pv, 4),
                "unforced_wl": [wu, lu],
                "unforced_p": round(pvu, 4),
            }
            lines.append(
                f"- **`{cand}` vs `{ref}`**: Budgeted `W/L = +{w} / -{l}` (`p = {pv:.4f}`) · "
                f"Unforced `W/L = +{wu} / -{lu}` (`p = {pvu:.4f}`)"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (eval_dir / "fast_slow_scorecard.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[scorecard] Wrote {out_md} and {eval_dir / 'fast_slow_scorecard.json'}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subworker", action="store_true")
    ap.add_argument("--batch-in", default="")
    ap.add_argument("--batch-out", default="")
    ap.add_argument("--build-scorecard", action="store_true")
    ap.add_argument("--scorecard-md", default="docs/FAST_SLOW_THINKING_QWEN4.md")
    ap.add_argument("--model", default=os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen4-35B-A3B-FP8"))
    ap.add_argument("--v22-ckpt", default=os.environ.get("LOOPED_V22_CKPT", "ckpt_best.safetensors"))
    ap.add_argument("--fast-sidecar", default="")
    ap.add_argument("--fast-gear", default="", choices=["", "fast", "normal"])
    ap.add_argument(
        "--variant",
        default="",
        choices=["", *ABLATION_VARIANTS.keys()],
        help="Optional named preset matching docs/FAST_SLOW_THINKING_QWEN4.md",
    )
    ap.add_argument("--arm-tag", default="stock_t1")
    ap.add_argument("--num-passes", type=int, default=1)
    ap.add_argument("--effort-override", default="")
    ap.add_argument("--cascade", action="store_true")
    ap.add_argument("--slow-think-window", type=int, default=4096)
    ap.add_argument("--probe-tokens", type=int, default=0, help="Optional System-1 fast probe tokens before T=3 escalation")
    ap.add_argument("--probe-entropy-thresh", type=float, default=0.18)
    ap.add_argument("--think-cap", type=int, default=32768)
    ap.add_argument("--think-budget", type=int, default=28672)
    ap.add_argument("--stochastic-n", type=int, default=3)
    ap.add_argument("--only-suites", default="")
    ap.add_argument("--out-dir", default=os.environ.get("FAST_SLOW_EVAL_DIR", "outputs/fast_slow_v22/eval_8suite"))
    args = ap.parse_args()

    if args.subworker:
        run_batch_subprocess_worker(args)
        return
    if args.build_scorecard:
        build_scorecard(Path(args.out_dir), Path(args.scorecard_md))
        return
    apply_variant_preset(args)
    evaluate_arm(args)


if __name__ == "__main__":
    main()
