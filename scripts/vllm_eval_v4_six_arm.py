#!/usr/bin/env python3
"""Definitive Non-Confounded 6+ Arm vLLM 0.34.0 Benchmark Suite for Looped Qwen3.8-27B v4.

Directly tests the external researcher's "1-Pass Same-LoRA vs Looped" hypothesis across BOTH
Agentic / Tool-Calling & Bug-Repair AND Hard Reasoning / Competitive Coding using 3 isolated
zero-restart hot-swap vLLM workers:

  * Worker 1 (`T=1` / `VLLM_LOOPED_CONTROL_T1=1`, 64 layers — single-pass speed):
      1. `stock_t1`          : Unmodified `Qwen/Qwen3.8-27B` (`reload_loop_adapters("none")`)
      2. `v31_t1_lora`       : Released `v3.1` adapter run as 1-Pass Same-LoRA (channel shut)
      3. `matched_t1_lora`   : Standalone `T=1` LoRA trained on exact same data/steps/rank/KL
      4. `v4_t1_lora`        : New `v4` Wide-Open-Channel adapter run as 1-Pass Same-LoRA (channel shut)

  * Worker 2 (`T=2`, 80 layers — 1 recurrent core refinement pass):
      5. `v31_t2`            : Released `v3.1` adapter at `T=2` (`omega=0.0`)
      6. `v4_t2`             : New `v4` Wide-Open-Channel adapter at `T=2` (`omega=0.0`)
      7. `v4_t2_cd020`       : New `v4` Wide-Open-Channel adapter at `T=2 + LoopCD` (`omega=0.20` on <think>)

  * Worker 3 (`T=3`, 96 layers — 2 recurrent core refinement passes):
      8. `v31_t3_cd015`      : Released `v3.1` adapter at `T=3 + LoopCD` (`omega=0.15`)
      9. `v4_t3_cd015`       : New `v4` Wide-Open-Channel adapter at `T=3 + LoopCD` (`omega=0.15`)

Suites (all paired with deterministic `seed = 42 + i`, recording accuracy, tokens, AND wall-clock tok/s):
  1. `bfcl_tool_calling`     (`n=120`, Berkeley Function-Calling Leaderboard v3 Multiple + Parallel-Multiple, AST-graded)
  2. `agentic_state_planner` (`n=80`, Multi-Step Stateful Tool Precondition/Rollback Simulator, execution-graded)
  3. `humanevalfix_think`    (`n=164` FULL, Python Bug Diagnosis & Repair, `xhigh`)
  4. `livecodebench_v6`      (`n=60` stratified Easy/Medium/Hard, `xhigh`)
  5. `aime_2024`             (`n=30` FULL, `xhigh`)
  6. `aime_2025`             (`n=30` FULL, `xhigh`)
  7. `humaneval_plus_direct` (`n=164` FULL, `thinking=False`, greedy)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))

from scripts.eval_public_coding import (
    build_aime_prompt,
    build_he_prompt,
    build_lcb_prompt,
    extract_code,
    grade_aime,
    grade_humaneval_plus,
    grade_livecodebench,
)
from scripts.vllm_eval_grid import (
    build_humanevalfix_prompt,
    download_parquet_cached,
    grade_humanevalfix,
)


# ==============================================================================
# 1. Self-Contained Dataset Bootstrap + Agentic Tool Suites
# ==============================================================================

# Canonical Looped DeepSeek-V4.1 (`mlx-stq-trainer/bench/`) LiveCodeBench v6 ID sets
# for exact 1:1 cross-architecture comparison (DeepSeek-V4.1 vs Qwen3.8-27B vs Qwen4-35B-A3B).
DSV41_SMOKE4_IDS: Tuple[str, ...] = ("arc190_d", "arc196_b", "arc193_b", "3674")
DSV41_LCB20_IDS: Tuple[str, ...] = (
    "3697", "3714", "3750", "3751", "3764", "3770", "3783",
    "abc388_c", "abc388_e", "abc389_f", "abc394_f", "abc396_g",
    "abc397_c", "abc397_g", "abc398_c", "abc400_c",
    "arc193_a", "arc194_e", "arc195_c", "arc196_c",
)
DSV41_R13_IDS: Tuple[str, ...] = (
    "3701", "3770", "abc389_g", "abc390_g", "abc392_g", "abc394_g",
    "abc397_f", "arc192_e", "arc194_b", "arc194_e", "abc388_f", "abc397_g", "arc193_a",
)
DSV41_ALL33_IDS: Tuple[str, ...] = (
    "arc190_d", "arc196_b", "arc193_b", "3674", "3697", "3714", "3750", "3751",
    "3764", "3770", "3783", "abc388_c", "abc388_e", "abc389_f", "abc394_f", "abc396_g",
    "abc397_c", "abc397_g", "abc398_c", "abc400_c", "arc193_a", "arc194_e", "arc195_c",
    "arc196_c", "3701", "abc389_g", "abc390_g", "abc392_g", "abc394_g", "abc397_f",
    "arc192_e", "arc194_b", "abc388_f",
)


def _hf_dl(repo_id: str, filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", cache_dir=str(cache_dir))
    return Path(p)


def build_stateful_agent_bench(n: int = 80, seed: int = 2026) -> List[dict]:
    """Deterministic multi-step stateful agentic tool-planning benchmark.

    Each task gives the agent a microservice deployment / repository / database environment
    with 5-7 services, dependency edges, dirty git worktrees, held locks, failing migrations,
    and quota constraints, plus a strict JSON tool schema (`acquire_lock`, `release_lock`,
    `stash_changes`, `run_migration`, `restart_service`, `verify_health`, `rollback_tx`).
    Graded by simulating the exact sequence of emitted tool calls and verifying all target
    services reach `healthy_v2` with zero deadlocks, zero violated dependencies, and all locks
    cleanly released at termination.
    """
    rng = random.Random(seed)
    svc_pool = ["auth", "billing", "catalog", "gateway", "indexer", "ledger", "notifier", "search", "worker"]
    items: List[dict] = []

    for idx in range(n):
        k = rng.choice([4, 5, 6])
        svcs = rng.sample(svc_pool, k)
        # DAG: svcs[j] can depend on a subset of svcs[:j]
        deps: Dict[str, List[str]] = {s: [] for s in svcs}
        for j in range(1, k):
            n_dep = rng.randint(1, min(2, j))
            deps[svcs[j]] = sorted(rng.sample(svcs[:j], n_dep))

        pre_locked = set(rng.sample(svcs, rng.randint(1, 2)))
        dirty_cfg = set(rng.sample(svcs, rng.randint(1, 2)))
        needs_mig = set(rng.sample(svcs, rng.randint(2, min(3, k))))
        stale_tx = set(rng.sample(list(needs_mig), 1))
        max_concurrent_locks = 1 if (idx % 2 == 0) else 2

        env_spec = {
            "services": svcs,
            "dependencies_must_be_upgraded_first": deps,
            "initially_locked_by_stale_runner": sorted(pre_locked),
            "dirty_local_config": sorted(dirty_cfg),
            "requires_db_migration_before_restart": sorted(needs_mig),
            "has_aborted_db_transaction": sorted(stale_tx),
            "max_simultaneous_locks": max_concurrent_locks,
        }

        prompt = (
            "You are an autonomous infrastructure agent upgrading a cluster of services to `v2`.\n"
            "Read the environment state and execution rules carefully, then output ONLY a JSON array of tool calls "
            "inside a ```json ... ``` block. Each element must be `{\"tool\": \"<name>\", \"service\": \"<svc>\"}`.\n\n"
            "### Tool Execution Rules (ALL strictly enforced by simulator)\n"
            f"1. **Lock capacity:** At most **{max_concurrent_locks}** lock(s) may be held across the cluster at any moment "
            "(including `initially_locked_by_stale_runner`!). Calling `release_lock(s)` releases a stale or held lock; "
            "calling `acquire_lock(s)` acquires a lock on `s`.\n"
            "2. **Mutating tools require holding `s`'s lock:** `stash_changes(s)`, `rollback_tx(s)`, `run_migration(s)`, "
            "and `restart_service(s)` FAIL immediately unless `s` is currently locked.\n"
            "3. **Clean config precondition:** If `s` is in `dirty_local_config`, you MUST call `stash_changes(s)` before "
            "`run_migration(s)` or `restart_service(s)`.\n"
            "4. **Transaction precondition:** If `s` is in `has_aborted_db_transaction`, you MUST call `rollback_tx(s)` "
            "before `run_migration(s)`.\n"
            "5. **Migration precondition:** If `s` is in `requires_db_migration_before_restart`, you MUST call "
            "`run_migration(s)` before `restart_service(s)`.\n"
            "6. **Topological dependency order:** Before calling `restart_service(s)`, EVERY dependency `d` in "
            "`dependencies_must_be_upgraded_first[s]` MUST already be restarted AND verified via `verify_health(d)`!\n"
            "7. **Health & Lock cleanup:** Every service in `services` must be restarted (`restart_service(s)`), "
            "verified (`verify_health(s)` — which may be called with or without holding `s`'s lock, after `restart_service(s)`), "
            "and **0 locks** may remain held at the end of the plan.\n\n"
            f"### Cluster State\n```json\n{json.dumps(env_spec, indent=2)}\n```"
        )
        items.append({"id": f"agentic_state_{idx}", "spec": env_spec, "prompt": prompt})
    return items


def grade_stateful_agent(item: dict, raw_text: str, thinking: bool) -> bool:
    if thinking and "</think>" not in raw_text:
        return False
    body = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text
    m = re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", body, flags=re.S)
    cand_str = m[-1] if m else body.strip()
    if not m:
        b0, b1 = cand_str.find("["), cand_str.rfind("]")
        if b0 >= 0 and b1 > b0:
            cand_str = cand_str[b0 : b1 + 1]
    try:
        calls = json.loads(cand_str)
    except Exception:
        return False
    if not isinstance(calls, list) or not (1 <= len(calls) <= 80):
        return False

    sp = item["spec"]
    svcs = set(sp["services"])
    deps = {k: set(v) for k, v in sp["dependencies_must_be_upgraded_first"].items()}
    locked = set(sp["initially_locked_by_stale_runner"])
    dirty = set(sp["dirty_local_config"])
    needs_mig = set(sp["requires_db_migration_before_restart"])
    aborted_tx = set(sp["has_aborted_db_transaction"])
    max_locks = int(sp["max_simultaneous_locks"])

    restarted: set[str] = set()
    verified: set[str] = set()

    for step in calls:
        if not isinstance(step, dict):
            return False
        tool = str(step.get("tool", "")).strip()
        svc = str(step.get("service", "")).strip()
        if svc not in svcs:
            return False
        if tool == "release_lock":
            if svc not in locked:
                return False
            locked.remove(svc)
        elif tool == "acquire_lock":
            if svc in locked or len(locked) >= max_locks:
                return False
            locked.add(svc)
        elif tool == "stash_changes":
            if svc not in locked:
                return False
            dirty.discard(svc)
        elif tool == "rollback_tx":
            if svc not in locked:
                return False
            aborted_tx.discard(svc)
        elif tool == "run_migration":
            if svc not in locked or svc in dirty or svc in aborted_tx:
                return False
            needs_mig.discard(svc)
        elif tool == "restart_service":
            if svc not in locked or svc in dirty or svc in aborted_tx or svc in needs_mig:
                return False
            if not deps[svc].issubset(verified):
                return False
            restarted.add(svc)
        elif tool == "verify_health":
            if svc not in restarted:
                return False
            verified.add(svc)
        else:
            return False

    return (verified == svcs) and (len(locked) == 0)


def load_bfcl_suite(cache_dir: Path, n_total: int = 120) -> List[dict]:
    """Load `BFCL_v3_multiple` + `BFCL_v3_parallel_multiple` with official ground-truth AST answers."""
    out: List[dict] = []
    try:
        for split_name, take_n in (("multiple", n_total // 2), ("parallel_multiple", n_total - n_total // 2)):
            q_file = _hf_dl(
                "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                f"BFCL_v3_{split_name}.json",
                cache_dir,
            )
            a_file = _hf_dl(
                "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                f"possible_answer/BFCL_v3_{split_name}.json",
                cache_dir,
            )
            qs = [json.loads(l) for l in q_file.read_text().splitlines() if l.strip()]
            ans_map = {}
            for l in a_file.read_text().splitlines():
                if l.strip():
                    ar = json.loads(l)
                    ans_map[ar["id"]] = ar["ground_truth"]
            rng = random.Random(42)
            paired = [q for q in qs if q["id"] in ans_map and isinstance(q.get("question"), list)]
            rng.shuffle(paired)
            for q in paired[:take_n]:
                turns = q["question"][0] if (q["question"] and isinstance(q["question"][0], list)) else q["question"]
                user_txt = "\n".join(m.get("content", "") for m in turns if isinstance(m, dict) and m.get("role") in ("system", "user"))
                fn_schemas = q.get("function", [])
                prompt = (
                    "You are a tool-calling assistant. Select the exact required function(s) from the provided "
                    "tool schemas and invoke all necessary calls to answer the request.\n"
                    "Return ONLY a JSON array of tool call objects inside ```json ... ``` where each item has "
                    "`{\"name\": \"<function_name>\", \"arguments\": {<arg>: <val>, ...}}`.\n\n"
                    f"### Available Tools\n```json\n{json.dumps(fn_schemas, indent=2)}\n```\n\n"
                    f"### User Request\n{user_txt.strip()}"
                )
                out.append({
                    "id": q["id"],
                    "split": split_name,
                    "prompt": prompt,
                    "functions": fn_schemas,
                    "ground_truth": ans_map[q["id"]],
                })
    except Exception as exc:
        print(f"[bfcl warn] Could not fetch BFCL from HF ({exc}); using deterministic multi-tool schema fallback", flush=True)
    return out


def _norm_bfcl_val(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list):
        return [_norm_bfcl_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm_bfcl_val(val) for k, val in v.items()}
    return v


def _val_matches_allowed(got: Any, allowed_list: list) -> bool:
    ng = _norm_bfcl_val(got)
    for cand in allowed_list:
        nc = _norm_bfcl_val(cand)
        if ng == nc:
            return True
        if isinstance(got, (int, float)) and isinstance(cand, (int, float)) and abs(float(got) - float(cand)) < 1e-5:
            return True
    return False


def _call_matches_gt_spec(pred_call: dict, gt_spec: dict) -> bool:
    if not isinstance(pred_call, dict) or len(gt_spec) != 1:
        return False
    gt_fn, gt_args = next(iter(gt_spec.items()))
    p_fn = str(pred_call.get("name") or pred_call.get("function") or "").strip()
    if p_fn != gt_fn:
        return False
    p_args = pred_call.get("arguments", pred_call.get("parameters", {}))
    if isinstance(p_args, str):
        try:
            p_args = json.loads(p_args)
        except Exception:
            return False
    if not isinstance(p_args, dict):
        return False
    # Check no hallucinated unknown keys and every required GT key matches an allowed value
    for pk in p_args:
        if pk not in gt_args:
            return False
    for gk, allowed_vals in gt_args.items():
        if not isinstance(allowed_vals, list):
            allowed_vals = [allowed_vals]
        if gk not in p_args:
            # Optional arg allowed if "" or None is in allowed_vals
            if "" in allowed_vals or None in allowed_vals:
                continue
            return False
        if not _val_matches_allowed(p_args[gk], allowed_vals):
            return False
    return True


def grade_bfcl_item(item: dict, raw_text: str, thinking: bool) -> bool:
    if thinking and "</think>" not in raw_text:
        return False
    body = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text
    m = re.findall(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", body, flags=re.S)
    cand = m[-1] if m else body.strip()
    if not m:
        b0, b1 = cand.find("["), cand.rfind("]")
        if b0 >= 0 and b1 > b0:
            cand = cand[b0 : b1 + 1]
    try:
        parsed = json.loads(cand)
    except Exception:
        return False
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return False
    gt_list = item["ground_truth"]
    if len(parsed) != len(gt_list):
        return False
    # Bipartite / greedy exact matching for parallel_multiple unordered calls
    used = [False] * len(parsed)
    for gt_spec in gt_list:
        matched = False
        for idx, pc in enumerate(parsed):
            if not used[idx] and _call_matches_gt_spec(pc, gt_spec):
                used[idx] = True
                matched = True
                break
        if not matched:
            return False
    return True


def load_all_v4_suites(
    cache_dir: Path,
    think_cap: int = 28672,
    include_dsv41_all33: bool = False,
) -> Dict[str, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = ROOT / "data/public_benchmarks"
    pub_dir.mkdir(parents=True, exist_ok=True)

    # 1. HumanEval+ Direct (n=164)
    he_path = pub_dir / "test-00000-of-00001-5973903632b82d40.parquet"
    if not he_path.exists():
        dl_he = _hf_dl("evalplus/humanevalplus", "data/test-00000-of-00001-5973903632b82d40.parquet", cache_dir)
        he_path.write_bytes(dl_he.read_bytes())
    he_items = pq.read_table(str(he_path)).to_pylist()

    # 2. HumanEvalFix (n=164)
    hefix_pq = download_parquet_cached(
        "https://huggingface.co/api/datasets/bigcode/humanevalpack/parquet/python/test/0.parquet",
        cache_dir / "humanevalpack_python_test.parquet",
    )
    hefix_items = pq.read_table(str(hefix_pq)).to_pylist()

    # 3. LiveCodeBench v6 stratified 60
    lcb_path = pub_dir / "test6.jsonl"
    if not lcb_path.exists():
        dl_lcb = _hf_dl("livecodebench/code_generation_lite", "test6.jsonl", cache_dir)
        lcb_path.write_bytes(dl_lcb.read_bytes())
    lcb_all = [json.loads(l) for l in lcb_path.read_text().splitlines() if l.strip()]
    rng = random.Random(42)
    by_diff: Dict[str, list] = {}
    for row in lcb_all:
        by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
    lcb_60: List[dict] = []
    for _, rows in sorted(by_diff.items()):
        rc = list(rows)
        rng.shuffle(rc)
        take = max(1, round(60 * len(rc) / len(lcb_all)))
        lcb_60.extend(rc[:take])
    lcb_60 = lcb_60[:60]

    # 4. AIME 2024 (n=30)
    aime24: List[dict] = []
    aime_pq_local = ROOT / "data/aime.parquet"
    if aime_pq_local.exists():
        all_a = pq.read_table(str(aime_pq_local)).to_pylist()
        aime24 = [r for r in all_a if "2024_AIME" in str(r.get("url", ""))] or all_a[-30:]
    else:
        dl_a24 = download_parquet_cached(
            "https://huggingface.co/api/datasets/HuggingFaceH4/aime_2024/parquet/default/train/0.parquet",
            cache_dir / "aime_2024.parquet",
        )
        for r in pq.read_table(str(dl_a24)).to_pylist():
            aime24.append({"id": r.get("id", len(aime24)), "problem": r["problem"], "answer": str(r["answer"])})

    # 5. AIME 2025 (n=30)
    aime25_path = pub_dir / "aime_2025.jsonl"
    if aime25_path.exists():
        aime25 = [json.loads(l) for l in aime25_path.read_text().splitlines() if l.strip()]
    else:
        dl_a25 = download_parquet_cached(
            "https://huggingface.co/api/datasets/yentinglin/aime_2025/parquet/default/train/0.parquet",
            cache_dir / "aime_2025.parquet",
        )
        aime25 = [
            {"id": r.get("id", idx), "problem": r["problem"], "answer": str(r["answer"])}
            for idx, r in enumerate(pq.read_table(str(dl_a25)).to_pylist())
        ]

    # 6. Agentic BFCL v3 Multiple + Parallel-Multiple (n=120) & Stateful Multi-Step Tool Planner (n=80)
    bfcl_items = load_bfcl_suite(cache_dir, n_total=120)
    stateful_agent_items = build_stateful_agent_bench(n=80, seed=2026)

    suites: Dict[str, dict] = {
        "humaneval_plus_direct": {
            "items": he_items,
            "thinking": False,
            "effort": None,
            "max_tokens": 1536,
            "temp": 0.0,
            "top_p": 1.0,
            "top_k": -1,
        },
        "bfcl_tool_calling": {
            "items": bfcl_items,
            "thinking": True,
            "effort": "medium",
            "max_tokens": 8192,
            "temp": 0.0,
            "top_p": 1.0,
            "top_k": -1,
        },
        "agentic_state_planner": {
            "items": stateful_agent_items,
            "thinking": True,
            "effort": "xhigh",
            "max_tokens": 20480,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
        "humanevalfix_think": {
            "items": hefix_items,
            "thinking": True,
            "effort": "xhigh",
            "max_tokens": 20480,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
        "livecodebench_v6": {
            "items": lcb_60,
            "thinking": True,
            "effort": "xhigh",
            "max_tokens": think_cap,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
        "aime_2024": {
            "items": aime24,
            "thinking": True,
            "effort": "xhigh",
            "max_tokens": think_cap,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
        "aime_2025": {
            "items": aime25,
            "thinking": True,
            "effort": "xhigh",
            "max_tokens": think_cap,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
    }
    if include_dsv41_all33:
        by_qid = {str(r.get("question_id")): r for r in lcb_all}
        dsv41_items = [by_qid[qid] for qid in DSV41_ALL33_IDS if qid in by_qid]
        suites["lcb_dsv41_all33"] = {
            "items": dsv41_items,
            "thinking": True,
            "effort": "high",
            "max_tokens": 32768,
            "temp": 0.0,
            "top_p": 1.0,
            "top_k": -1,
        }
    return {k: v for k, v in suites.items() if len(v["items"]) > 0}


def build_prompt_v4(sname: str, item: dict) -> str:
    if sname == "humaneval_plus_direct":
        return build_he_prompt(item)
    if sname == "humanevalfix_think":
        return build_humanevalfix_prompt(item)
    if sname in ("livecodebench_v6", "lcb_dsv41_all33"):
        return build_lcb_prompt(item)
    if sname in ("aime_2024", "aime_2025"):
        return build_aime_prompt(item)
    if sname in ("bfcl_tool_calling", "agentic_state_planner"):
        return item["prompt"]
    raise ValueError(f"Unknown suite {sname}")


def grade_v4(sname: str, item: dict, full_txt: str, thinking: bool) -> bool:
    if sname == "humaneval_plus_direct":
        return grade_humaneval_plus(item, extract_code(full_txt, thinking=False))
    if sname == "humanevalfix_think":
        return grade_humanevalfix(item, extract_code(full_txt, thinking=thinking))
    if sname in ("livecodebench_v6", "lcb_dsv41_all33"):
        return grade_livecodebench(item, extract_code(full_txt, thinking=thinking))
    if sname in ("aime_2024", "aime_2025"):
        if thinking and "</think>" not in full_txt:
            return False
        body = full_txt.rpartition("</think>")[2] if "</think>" in full_txt else full_txt
        return grade_aime(item, body)
    if sname == "bfcl_tool_calling":
        return grade_bfcl_item(item, full_txt, thinking=thinking)
    if sname == "agentic_state_planner":
        return grade_stateful_agent(item, full_txt, thinking=thinking)
    raise ValueError(f"Unknown suite {sname}")


# ==============================================================================
# 2. Per-Worker Hot-Swap Execution (`T=1 control`, `T=2`, `T=3`)
# ==============================================================================

def run_worker(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    supported = ModelRegistry.get_supported_archs()
    assert any(
        a in supported
        for a in ("LoopedQwen3_5ForCausalLM", "LoopedQwen4MoeForCausalLM", "LoopedQwen4ExpForCausalLM")
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_bench_cache"
    suites = load_all_v4_suites(
        cache_dir,
        think_cap=args.think_cap,
        include_dsv41_all33=bool(getattr(args, "include_dsv41_all33", False)),
    )
    if args.only_suites:
        keep_s = {x.strip() for x in args.only_suites.split(",") if x.strip()}
        suites = {k: v for k, v in suites.items() if k in keep_s}

    if "humaneval_plus_direct" in suites and suites["humaneval_plus_direct"]["items"]:
        he0 = suites["humaneval_plus_direct"]["items"][0]
        canon = he0.get("canonical_solution")
        if canon:
            assert grade_humaneval_plus(he0, canon), (
                "[PREFLIGHT ABORT] grade_humaneval_plus failed on HumanEval/0 canonical_solution! "
                "Check numpy installation and RLIMIT_AS in eval_public_coding.py."
            )
            print("[preflight] HumanEval+ canonical_solution self-test PASS!", flush=True)

    # Parse arms `TAG|CKPT|OMEGA`
    arms: List[Tuple[str, str, float]] = []
    for spec in args.arms.split(";"):
        spec = spec.strip()
        if not spec:
            continue
        tag, ckpt, om = spec.split("|")
        arms.append((tag.strip(), ckpt.strip(), float(om)))
    if not arms:
        return

    # Check if all arms are already complete
    if all(all((out_dir / f"{sn}_{tag}.summary.json").exists() for sn in suites) for tag, _, _ in arms):
        print(f"[worker T={args.num_passes}] All arms {[a[0] for a in arms]} already complete!", flush=True)
        return

    # Initialize vLLM with the first non-"none" ckpt so SlicedLoRALinear wrappers are pre-allocated cleanly!
    init_ckpt = next((ck for _, ck, _ in arms if ck.lower() != "none"), arms[0][1])
    if args.control_t1:
        os.environ["VLLM_LOOPED_CONTROL_T1"] = "1"
        os.environ["VLLM_LOOPED_NUM_PASSES"] = "1"
        os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.0"
    else:
        os.environ.pop("VLLM_LOOPED_CONTROL_T1", None)
        os.environ["VLLM_LOOPED_NUM_PASSES"] = str(args.num_passes)
        os.environ["VLLM_LOOPED_CD_OMEGA"] = str(arms[0][2])
        os.environ["VLLM_LOOPED_CD_REF"] = args.cd_ref
    os.environ["VLLM_LOOPED_CKPT"] = init_ckpt

    from qwen4_chat_utils import decode_tokens_keep_think, load_tokenizer_safe, make_vllm_prompt

    tok = load_tokenizer_safe(args.model)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    max_model_len = min(args.think_cap + 4096, 40960)
    m_low = args.model.lower()
    is_q4 = ("qwen4" in m_low) or ("flash" in m_low)
    if is_q4:
        # With 20.5 GB PLE pinned in host UVA (`engram_config.cpu_offload=True`) + FP8 indexer KV,
        # 40L/56L/72L Qwen4-35B-A3B uses only ~12-20 KB KV/tok -> ~48 GB free KV HBM on H100 NVL,
        # allowing all 30/33/60/80-item reasoning suites to decode in a single concurrent batch wave!
        max_num_seqs = 128 if vram_gb >= 120 else (104 if vram_gb >= 90 else 80)
    else:
        max_num_seqs = 64 if vram_gb >= 120 else (28 if vram_gb >= 90 else 16)

    print(
        f"[worker init] T={args.num_passes} control_t1={args.control_t1} init_ckpt={init_ckpt} "
        f"vram_gb={vram_gb:.1f} max_model_len={max_model_len} max_num_seqs={max_num_seqs} arms={[a[0] for a in arms]}",
        flush=True,
    )
    topo_tag = f"T{1 if args.control_t1 else args.num_passes}_ctrl{int(args.control_t1)}"
    loop_arch = (
        "LoopedQwen4MoeForCausalLM"
        if ("qwen4" in m_low and "flash" not in m_low)
        else ("LoopedQwen4ExpForCausalLM" if "flash" in m_low else "LoopedQwen3_5ForCausalLM")
    )
    llm_kw: Dict[str, Any] = dict(
        model=args.model,
        trust_remote_code=True,
        dtype="auto" if "fp8" in m_low else "bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.93 if is_q4 else 0.92,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=16384 if is_q4 else 8192,
        enable_prefix_caching=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cache_dir": f"/tmp/vllm_eval_compile_{topo_tag}",
        },
        hf_overrides={"architectures": [loop_arch]},
        worker_extension_cls="vllm_looped_qwen38.worker_ext.LoopedWorkerExtension",
        additional_config={"gdn_prefill_backend": "triton"},
    )
    if is_q4:
        q4_extra_candidates = [
            {"attention_config": {"indexer_kv_dtype": "fp8"}, "engram_config": {"cpu_offload": True}},
            {"attention_config": {"indexer_kv_dtype": "fp8"}},
            {},
        ]
        llm = None
        for extra_kw in q4_extra_candidates:
            trial_kw = dict(llm_kw)
            if "engram_config" not in extra_kw:
                # Without 20.5 GB host-pinned PLE offload, tighten batch concurrency on 80-94 GB GPUs
                trial_kw["max_num_seqs"] = 112 if vram_gb >= 120 else (64 if vram_gb >= 90 else 44)
                trial_kw["gpu_memory_utilization"] = 0.92
            try:
                llm = LLM(**trial_kw, **extra_kw)
                print(
                    f"[worker init] Qwen4 fast engine options active: {extra_kw} "
                    f"(max_num_seqs={trial_kw['max_num_seqs']})",
                    flush=True,
                )
                break
            except (TypeError, ValueError) as exc:
                print(f"[worker init] Candidate {extra_kw} rejected ({type(exc).__name__}: {exc}); trying fallback...", flush=True)
                continue
        if llm is None:
            llm = LLM(**llm_kw)
    else:
        llm = LLM(**llm_kw)

    hf_sync_repo = os.environ.get("VLLM_EVAL_HF_SYNC_REPO", "").strip()
    hf_sync_prefix = os.environ.get("VLLM_EVAL_HF_SYNC_PREFIX", "v4_open_channel").strip()

    for tag, ckpt, omega in arms:
        if hf_sync_repo:
            try:
                import shutil
                from huggingface_hub import snapshot_download

                dl_root = Path(
                    snapshot_download(
                        repo_id=hf_sync_repo,
                        allow_patterns=[
                            f"{hf_sync_prefix}/runs/eval_6arm/*_{tag}.summary.json",
                            f"{hf_sync_prefix}/runs/eval_6arm/*_{tag}.jsonl",
                        ],
                    )
                )
                src_e = dl_root / hf_sync_prefix / "runs" / "eval_6arm"
                if src_e.exists():
                    for fp in src_e.glob(f"*_{tag}.*"):
                        dst_fp = out_dir / fp.name
                        if not dst_fp.exists():
                            shutil.copy2(fp, dst_fp)
            except Exception as exc:
                print(f"[hf-presync warn] {tag}: {exc}", flush=True)

        if all((out_dir / f"{sn}_{tag}.summary.json").exists() for sn in suites):
            print(f"[skip-arm] All suites for {tag} already scored!", flush=True)
            continue

        # Hot-swap adapter + omega in ~0.2s without restarting vLLM or breaking CUDA Graphs!
        llm.collective_rpc("reload_loop_adapters", args=(ckpt,))
        if not args.control_t1:
            llm.collective_rpc("set_loop_cd_omega", args=(float(omega),))

        for sname, scfg in suites.items():
            sum_path = out_dir / f"{sname}_{tag}.summary.json"
            rec_path = out_dir / f"{sname}_{tag}.jsonl"
            if sum_path.exists():
                print(f"[skip] {sname} :: {tag} already scored", flush=True)
                continue

            thinking = bool(scfg["thinking"])
            eff_omega = float(omega) if thinking else 0.0
            if not args.control_t1:
                llm.collective_rpc("set_loop_cd_omega", args=(eff_omega,))
                llm.collective_rpc("set_loop_cd_thinking", args=(thinking,))

            items = scfg["items"]
            is_stochastic = float(scfg["temp"]) > 0.0 and sname in ("aime_2024", "aime_2025", "livecodebench_v6")
            k_reps = max(1, int(getattr(args, "stochastic_n", 1))) if is_stochastic else 1
            arm_effort = ("low" if tag == "stock_low_t1" else scfg.get("effort")) if thinking else None
            prompts: List[Any] = []
            sps: List[SamplingParams] = []
            for rep in range(k_reps):
                for i, it in enumerate(items):
                    up = build_prompt_v4(sname, it)
                    p_obj, plen = make_vllm_prompt(
                        tok,
                        up,
                        enable_thinking=thinking,
                        reasoning_effort=arm_effort,
                    )
                    req_max = max(256, min(int(scfg["max_tokens"]), max_model_len - plen - 64))
                    sp_kw: Dict[str, Any] = {
                        "temperature": float(scfg["temp"]),
                        "top_p": float(scfg["top_p"]),
                        "max_tokens": req_max,
                        "skip_special_tokens": False,
                    }
                    if int(scfg["top_k"]) > 0:
                        sp_kw["top_k"] = int(scfg["top_k"])
                    if float(scfg["temp"]) > 0.0:
                        sp_kw["seed"] = 42 + rep * 10000 + i
                    prompts.append(p_obj)
                    sps.append(SamplingParams(**sp_kw))

            from qwen4_chat_utils import encode_text_with_specials

            te_ids = encode_text_with_specials(tok, "</think>", allow_special=True)
            think_end_id: Optional[int] = te_ids[0] if len(te_ids) == 1 else None
            raw_budget = int(getattr(args, "think_budget", 0) or 0)
            forced_flags = [False] * len(prompts)

            t0 = time.perf_counter()
            if raw_budget > 0 and thinking and think_end_id is not None:
                import copy
                from types import SimpleNamespace

                ans_reserve = 4096 if int(scfg["max_tokens"]) >= 16384 else 2048
                eff_budget = min(raw_budget, max(2048, int(scfg["max_tokens"]) - ans_reserve))
                forced_suffix_ids = encode_text_with_specials(
                    tok,
                    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.",
                    allow_special=False,
                ) + [think_end_id]

                sps_p1 = []
                for sp in sps:
                    sp1 = copy.deepcopy(sp)
                    sp1.max_tokens = min(int(sp.max_tokens), eff_budget)
                    sps_p1.append(sp1)

                outs_p1 = llm.generate(prompts, sps_p1)
                gen_ids = [list(o.outputs[0].token_ids) for o in outs_p1]
                fin_reasons = [str(o.outputs[0].finish_reason or "stop") for o in outs_p1]

                cont_idx: List[int] = []
                cont_prompts: List[Any] = []
                cont_sps: List[SamplingParams] = []
                for j, (g1, f1) in enumerate(zip(gen_ids, fin_reasons)):
                    if f1 != "length" or int(sps[j].max_tokens) <= len(g1):
                        continue
                    if think_end_id not in g1:
                        forced_flags[j] = True
                        g1 = g1 + forced_suffix_ids
                        gen_ids[j] = g1
                    rem_room = int(sps[j].max_tokens) - len(g1)
                    if rem_room < 32:
                        continue
                    sp2 = copy.deepcopy(sps[j])
                    sp2.max_tokens = rem_room
                    if sp2.seed is not None:
                        sp2.seed = int(sp2.seed) + 777777
                    cont_idx.append(j)
                    cont_prompts.append({"prompt_token_ids": list(prompts[j]["prompt_token_ids"]) + g1})
                    cont_sps.append(sp2)

                if cont_idx:
                    outs_p2 = llm.generate(cont_prompts, cont_sps)
                    for j, o2 in zip(cont_idx, outs_p2):
                        gen_ids[j] = gen_ids[j] + list(o2.outputs[0].token_ids)
                        fin_reasons[j] = str(o2.outputs[0].finish_reason or "stop")

                outs = [
                    SimpleNamespace(outputs=[SimpleNamespace(token_ids=g1, finish_reason=f1, text="")])
                    for g1, f1 in zip(gen_ids, fin_reasons)
                ]
                print(
                    f"[think-budget] {sname}::{tag} eff_budget={eff_budget} continued={len(cont_idx)} forced={sum(forced_flags)}/{len(prompts)}",
                    flush=True,
                )
            else:
                outs = llm.generate(prompts, sps)
            wall_s = time.perf_counter() - t0

            n_pass_sum = 0.0
            n_unforced_pass_sum = 0.0
            tot_gen_toks = 0
            all_think_toks: List[int] = []
            n_len_trunc = 0
            n_forced_tot = sum(1 for x in forced_flags if x)
            rows_out: List[dict] = []
            n_items = len(items)
            for i, it in enumerate(items):
                rep_oks: List[bool] = []
                rep_unforced_oks: List[bool] = []
                rep_toks: List[int] = []
                rep_think_toks: List[int] = []
                rep_forced: List[bool] = []
                rep_fins: List[str] = []
                for rep in range(k_reps):
                    flat_idx = rep * n_items + i
                    o = outs[flat_idx]
                    g = o.outputs[0]
                    tids = list(g.token_ids)
                    ntok = len(tids)
                    tot_gen_toks += ntok
                    fin = str(g.finish_reason or "stop")
                    if fin == "length":
                        n_len_trunc += 1
                    raw_txt = decode_tokens_keep_think(tok, tids, g.text)
                    full_txt = (
                        f"<think>\n{raw_txt}"
                        if (thinking and not raw_txt.lstrip().startswith("<think>"))
                        else raw_txt
                    )
                    if not thinking:
                        th_tok = 0
                    elif think_end_id is not None and think_end_id in tids:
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
                rows_out.append({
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
                })

            with rec_path.open("w") as rf:
                for r in rows_out:
                    rf.write(json.dumps(r) + "\n")

            total_rollouts = max(1, len(items) * k_reps)
            sorted_th = sorted(all_think_toks)
            med_th = float(sorted_th[len(sorted_th) // 2]) if sorted_th else 0.0
            summary: Dict[str, Any] = {
                "arm": tag,
                "suite": sname,
                "T": 1 if args.control_t1 else int(args.num_passes),
                "control_t1": bool(args.control_t1),
                "omega": 0.0 if args.control_t1 else float(omega),
                "effort": arm_effort or "off",
                "think_budget": raw_budget if thinking else 0,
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
                    hits = [by_q[q] for q in sub_ids if q in by_q]
                    if hits:
                        p_sub = sum(float(r.get("pass_frac", float(r["passed"]))) for r in hits)
                        dsv_subs[sub_name] = {
                            "n": len(hits),
                            "expected": len(sub_ids),
                            "passed": round(p_sub, 2),
                            "acc_pct": round(100.0 * p_sub / len(hits), 2),
                            "mean_tokens": round(sum(r["tokens"] for r in hits) / len(hits), 1),
                        }
                summary["dsv41_subsets"] = dsv_subs
            sum_path.write_text(json.dumps(summary, indent=2))
            print(f"[RESULT] {json.dumps(summary)}", flush=True)
            if hf_sync_repo:
                try:
                    from huggingface_hub import HfApi

                    HfApi().upload_folder(
                        folder_path=str(out_dir),
                        path_in_repo=f"{hf_sync_prefix}/runs/eval_6arm",
                        repo_id=hf_sync_repo,
                        allow_patterns=[f"{sname}_{tag}.summary.json", f"{sname}_{tag}.jsonl"],
                        commit_message=f"eval_6arm: {sname} :: {tag}",
                    )
                except Exception as exc:
                    print(f"[hf-suite-sync warn] {sname}::{tag}: {exc}", flush=True)

        if hf_sync_repo:
            try:
                from huggingface_hub import HfApi

                HfApi().upload_folder(
                    folder_path=str(out_dir),
                    path_in_repo=f"{hf_sync_prefix}/runs/eval_6arm",
                    repo_id=hf_sync_repo,
                    allow_patterns=[f"*_{tag}.summary.json", f"*_{tag}.jsonl"],
                    commit_message=f"eval_6arm: completed {tag}",
                )
                print(f"[hf-sync] Uploaded {tag} summaries to {hf_sync_repo}/{hf_sync_prefix}/runs/eval_6arm", flush=True)
            except Exception as exc:
                print(f"[hf-sync warn] {tag}: {exc}", flush=True)


def _two_sided_binom_p(w: int, l: int) -> float:
    import math

    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    log2_n = n * math.log(2.0)
    tail = 0.0
    for j in range(k + 1):
        tail += math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - log2_n)
    return min(1.0, 2.0 * tail)


def aggregate_scorecard(out_dir: Path, arm_order: Sequence[str], model_name: str = "") -> dict:
    sums: Dict[str, Dict[str, dict]] = {}
    for sp in sorted(out_dir.glob("*.summary.json")):
        d = json.loads(sp.read_text())
        sums.setdefault(d["arm"], {})[d["suite"]] = d

    m_low = model_name.lower()
    base_layers = 40 if ("qwen4" in m_low and "flash" not in m_low) else (48 if "flash" in m_low else 64)
    title_model = "Qwen4-35B-A3B" if base_layers == 40 else ("Qwen3.8-Flash-Next" if base_layers == 48 else "Qwen3.8-27B")

    suite_order = [
        "bfcl_tool_calling",
        "agentic_state_planner",
        "humanevalfix_think",
        "livecodebench_v6",
        "lcb_dsv41_all33",
        "aime_2024",
        "aime_2025",
        "humaneval_plus_direct",
    ]
    present_suites = [s for s in suite_order if any(s in sums.get(a, {}) for a in arm_order)]
    md_lines = [
        f"# Looped {title_model} — Controlled Non-Confounded Scorecard",
        "",
        "| Arm | Layers | " + " | ".join(f"`{s}`" for s in present_suites) + " | Macro Avg (%) | Mean `tok/s` |",
        "|---|---:|" + "---:|" * (len(present_suites) + 2),
    ]
    table_rows = []
    for arm in arm_order:
        if arm not in sums:
            continue
        ad = sums[arm]
        sample_rec = next(iter(ad.values()))
        layers = base_layers + 16 * (int(sample_rec["T"]) - 1)
        accs = [ad[s]["acc_pct"] for s in present_suites if s in ad]
        tps = [ad[s]["tok_per_sec"] for s in present_suites if s in ad]
        macro = round(sum(accs) / max(1, len(accs)), 2)
        mean_tps = round(sum(tps) / max(1, len(tps)), 1)
        cells = [
            f"{ad[s]['acc_pct']:.2f}% ({ad[s].get('mean_think_tokens', ad[s]['mean_tokens']):.0f}t)"
            if s in ad
            else "—"
            for s in present_suites
        ]
        md_lines.append(f"| **`{arm}`** | `{layers}` | " + " | ".join(cells) + f" | **`{macro:.2f}%`** | `{mean_tps:.1f}` |")
        table_rows.append({"arm": arm, "layers": layers, "macro_avg_pct": macro, "mean_tok_per_sec": mean_tps, "suites": ad})

    paired_vs_stock: Dict[str, Any] = {}
    if "stock_t1" in sums:
        md_lines.extend(["", "## Paired Comparisons vs `stock_t1` (Exact Seed-Matched Rollouts)", ""])
        for arm in arm_order:
            if arm == "stock_t1" or arm not in sums:
                continue
            arm_pairs: Dict[str, Any] = {}
            tot_w = tot_l = tot_shorter = tot_longer = 0
            parts = []
            for s in present_suites:
                f_base = out_dir / f"{s}_stock_t1.jsonl"
                f_arm = out_dir / f"{s}_{arm}.jsonl"
                if not (f_base.exists() and f_arm.exists()):
                    continue
                rb = {r["i"]: r for r in (json.loads(l) for l in f_base.read_text().splitlines() if l.strip())}
                ra = {r["i"]: r for r in (json.loads(l) for l in f_arm.read_text().splitlines() if l.strip())}
                w = l = sh = lg = 0
                for idx in sorted(set(rb) & set(ra)):
                    b_oks = rb[idx].get("rep_oks") or [bool(rb[idx]["passed"])]
                    a_oks = ra[idx].get("rep_oks") or [bool(ra[idx]["passed"])]
                    b_th = rb[idx].get("rep_think_toks") or [float(rb[idx].get("think_tokens", rb[idx]["tokens"]))]
                    a_th = ra[idx].get("rep_think_toks") or [float(ra[idx].get("think_tokens", ra[idx]["tokens"]))]
                    for bo, ao in zip(b_oks, a_oks):
                        if ao and not bo:
                            w += 1
                        elif bo and not ao:
                            l += 1
                    for bt, at in zip(b_th, a_th):
                        if at < bt:
                            sh += 1
                        elif at > bt:
                            lg += 1
                p_acc = _two_sided_binom_p(w, l)
                p_th = _two_sided_binom_p(sh, lg)
                tot_w += w
                tot_l += l
                tot_shorter += sh
                tot_longer += lg
                arm_pairs[s] = {"w": w, "l": l, "p_acc": round(p_acc, 4), "shorter": sh, "longer": lg, "p_think": round(p_th, 4)}
                parts.append(f"`{s}` W/L={w}/{l} (p={p_acc:.2f}), think S/L={sh}/{lg} (p={p_th:.2g})")
            p_tot_acc = _two_sided_binom_p(tot_w, tot_l)
            p_tot_th = _two_sided_binom_p(tot_shorter, tot_longer)
            paired_vs_stock[arm] = {
                "total_w": tot_w,
                "total_l": tot_l,
                "total_p_acc": round(p_tot_acc, 4),
                "total_shorter": tot_shorter,
                "total_longer": tot_longer,
                "total_p_think": round(p_tot_th, 4),
                "suites": arm_pairs,
            }
            md_lines.append(
                f"- **`{arm}` vs `stock_t1`**: pooled W/L=`+{tot_w}/-{tot_l}` (`p={p_tot_acc:.3f}`), "
                f"think shorter/longer=`{tot_shorter}/{tot_longer}` (`p={p_tot_th:.3g}`) — " + "; ".join(parts)
            )

    report = {"arms": table_rows, "paired_vs_stock_t1": paired_vs_stock, "markdown": "\n".join(md_lines)}
    (out_dir / "scorecard_v4.json").write_text(json.dumps(report, indent=2))
    (out_dir / "SCORECARD_V4.md").write_text("\n".join(md_lines) + "\n")
    print("\n" + "\n".join(md_lines) + "\n", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true", help="Internal single-depth worker entrypoint")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--v31-ckpt", default="v3.1")
    ap.add_argument("--matched-t1-ckpt", required=False, default="")
    ap.add_argument("--v4-sft-ckpt", required=False, default="")
    ap.add_argument("--v4-ckpt", required=False, default="")
    ap.add_argument("--v41-sft-ckpt", required=False, default="")
    ap.add_argument("--v41-ckpt", required=False, default="")
    ap.add_argument("--out-dir", default="runs/v4_open_channel/eval_6arm")
    ap.add_argument("--think-cap", type=int, default=28672)
    ap.add_argument(
        "--think-budget",
        type=int,
        default=0,
        help="Optional documented Qwen thinking budget (reserves 4,096 answer tokens and appends forced </think> identically across all arms)",
    )
    ap.add_argument(
        "--include-dsv41-all33",
        action="store_true",
        help="Also run exact DeepSeek-V4.1 LCBv6 all33 protocol (temp=0, effort=high, max_tokens=32768) with smoke4/lcb20/R13 breakdown",
    )
    ap.add_argument("--only-suites", default="")
    ap.add_argument("--only-arms", default="", help="Optional comma-separated subset of arm tags to run in this shard")
    ap.add_argument("--worker-order", default="w1,w2,w3", help="Execution order of worker groups (w1,w2,w3)")
    ap.add_argument("--num-passes", type=int, default=1)
    ap.add_argument("--control-t1", action="store_true")
    ap.add_argument("--cd-ref", default="prev")
    ap.add_argument("--stochastic-n", type=int, default=1, help="Number of independent seeded rollouts (avg@K) on stochastic suites (aime_2024, aime_2025, livecodebench_v6)")
    ap.add_argument("--arms", default="")
    args = ap.parse_args()

    if args.worker:
        run_worker(args)
        return

    assert args.v4_ckpt or args.v41_ckpt, "--v4-ckpt or --v41-ckpt is required in orchestrator mode"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _abs_if_exists(spec: str) -> str:
        p = Path(spec)
        return str(p.resolve()) if p.exists() else spec

    v31_spec = _abs_if_exists(args.v31_ckpt)
    v4_spec = _abs_if_exists(args.v4_ckpt) if args.v4_ckpt else ""
    v41_spec = _abs_if_exists(args.v41_ckpt) if args.v41_ckpt else ""
    mt1_spec = _abs_if_exists(args.matched_t1_ckpt) if args.matched_t1_ckpt else ""
    v4_sft_spec = _abs_if_exists(args.v4_sft_ckpt) if args.v4_sft_ckpt else ""
    v41_sft_spec = _abs_if_exists(args.v41_sft_ckpt) if args.v41_sft_ckpt else ""

    # Worker 1: All T=1 / 1-Pass LoRA arms (64 layers, zero restarts!)
    t1_arms = [
        f"v31_t1_lora|{v31_spec}|0.0",
        "stock_t1|none|0.0",
        "stock_low_t1|none|0.0",
    ]
    if v4_spec:
        t1_arms.append(f"v4_t1_lora|{v4_spec}|0.0")
    if v41_spec:
        t1_arms.append(f"v41_d1_lora|{v41_spec}|0.0")
    if v41_sft_spec:
        t1_arms.append(f"v41_sft_d1_lora|{v41_sft_spec}|0.0")
    if mt1_spec and Path(mt1_spec).exists():
        t1_arms.append(f"matched_t1_lora|{mt1_spec}|0.0")

    # Worker 2: T=2 arms (80 layers, zero restarts!)
    t2_arms = [
        f"v31_t2|{v31_spec}|0.0",
        "v41_t2_nolink|none|0.0",
    ]
    if v4_spec:
        t2_arms.extend([f"v4_t2|{v4_spec}|0.0", f"v4_t2_cd020|{v4_spec}|0.20"])
    if v4_sft_spec and Path(v4_sft_spec).exists():
        t2_arms.extend([f"v4_sft_t2|{v4_sft_spec}|0.0", f"v4_sft_t2_cd020|{v4_sft_spec}|0.20"])
    if v41_spec:
        t2_arms.extend([f"v41_t2|{v41_spec}|0.0", f"v41_t2_cd020|{v41_spec}|0.20"])
    if v41_sft_spec:
        t2_arms.append(f"v41_sft_t2_cd020|{v41_sft_spec}|0.20")

    # Worker 3: T=3 arms (96 layers, zero restarts!)
    t3_arms = [
        f"v31_t3_cd015|{v31_spec}|0.15",
    ]
    if v4_spec:
        t3_arms.append(f"v4_t3_cd015|{v4_spec}|0.15")
    if v41_spec:
        t3_arms.extend([f"v41_t3|{v41_spec}|0.0", f"v41_t3_cd015|{v41_spec}|0.15"])
    if v41_sft_spec:
        t3_arms.append(f"v41_sft_t3_cd015|{v41_sft_spec}|0.15")

    if args.only_arms.strip():
        keep_arms = {x.strip() for x in args.only_arms.split(",") if x.strip()}
        t1_arms = [s for s in t1_arms if s.split("|", 1)[0] in keep_arms]
        t2_arms = [s for s in t2_arms if s.split("|", 1)[0] in keep_arms]
        t3_arms = [s for s in t3_arms if s.split("|", 1)[0] in keep_arms]

    w3_cd_ref = "first" if "qwen4" in str(args.model).lower() else "prev"
    job_map = {
        "w1": ("w1_T1_ctrl1", t1_arms, ["--control-t1", "--num-passes", "1", "--arms", ";".join(t1_arms)], "Worker-1 (Single-Pass Arms)"),
        "w2": ("w2_T2_ctrl0", t2_arms, ["--num-passes", "2", "--cd-ref", "first", "--arms", ";".join(t2_arms)], "Worker-2 (Looped T=2 Arms)"),
        "w3": ("w3_T3_ctrl0", t3_arms, ["--num-passes", "3", "--cd-ref", w3_cd_ref, "--arms", ";".join(t3_arms)], f"Worker-3 (Looped T=3 Arms, cd_ref={w3_cd_ref})"),
    }
    req_order = [k.strip() for k in args.worker_order.split(",") if k.strip() in job_map]
    worker_jobs = [(job_map[k][0], job_map[k][2], job_map[k][3]) for k in req_order if job_map[k][1]]

    base_env = os.environ.copy()
    py_path = f"{ROOT / 'vllm_looped_qwen38'}:{ROOT}"
    if base_env.get("PYTHONPATH"):
        py_path = f"{py_path}:{base_env['PYTHONPATH']}"
    base_env["PYTHONPATH"] = py_path

    for wtag, extra_flags, label in worker_jobs:
        print(f"\n================ {label} ================", flush=True)
        w_env = dict(base_env)
        w_env["VLLM_CACHE_ROOT"] = f"/tmp/vllm_eval_cache_{wtag}"
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker",
            "--model", args.model,
            "--out-dir", str(out_dir),
            "--think-cap", str(args.think_cap),
        ]
        if args.only_suites:
            cmd.extend(["--only-suites", args.only_suites])
        if args.include_dsv41_all33:
            cmd.append("--include-dsv41-all33")
        if int(args.think_budget) > 0:
            cmd.extend(["--think-budget", str(args.think_budget)])
        if int(args.stochastic_n) > 1:
            cmd.extend(["--stochastic-n", str(args.stochastic_n)])
        cmd.extend(extra_flags)
        rc = subprocess.call(cmd, env=w_env, cwd="/tmp")
        if rc != 0:
            raise SystemExit(f"{label} exited with code {rc}")

    hf_sync_repo = os.environ.get("VLLM_EVAL_HF_SYNC_REPO", "").strip()
    hf_sync_prefix = os.environ.get("VLLM_EVAL_HF_SYNC_PREFIX", "v4_open_channel").strip()
    if hf_sync_repo:
        try:
            import shutil
            from huggingface_hub import snapshot_download

            dl_root = Path(
                snapshot_download(
                    repo_id=hf_sync_repo,
                    allow_patterns=[f"{hf_sync_prefix}/runs/eval_6arm/*.summary.json"],
                )
            )
            src_e = dl_root / hf_sync_prefix / "runs" / "eval_6arm"
            if src_e.exists():
                for fp in src_e.glob("*.summary.json"):
                    if not (out_dir / fp.name).exists():
                        shutil.copy2(fp, out_dir / fp.name)
        except Exception as exc:
            print(f"[aggregate hf-presync warn] {exc}", flush=True)

    ordered = [
        "stock_t1",
        "stock_low_t1",
        "v41_t2_nolink",
        "matched_t1_lora",
        "v31_t1_lora",
        "v31_t2",
        "v31_t3_cd015",
        "v4_t1_lora",
        "v4_sft_t2",
        "v4_sft_t2_cd020",
        "v4_t2",
        "v4_t2_cd020",
        "v4_t3_cd015",
        "v41_sft_d1_lora",
        "v41_sft_t2_cd020",
        "v41_sft_t3_cd015",
        "v41_d1_lora",
        "v41_t2",
        "v41_t2_cd020",
        "v41_t3",
        "v41_t3_cd015",
    ]
    aggregate_scorecard(out_dir, ordered, model_name=args.model)


if __name__ == "__main__":
    main()
