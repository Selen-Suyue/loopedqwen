#!/usr/bin/env python3
"""Hard-Frontier On-Policy Execution-Verified Trace Distiller for Qwen4-35B-A3B (`v2.2`).

Targets the exact reasoning-difficulty gap identified in `v2.1`:
  * Existing `sft_verified_qwen4_35b.jsonl` had a median `<think>` length of only ~350 tokens
    (`nll_base_t1 = 0.16147`, `ppl = 1.175`), so pure bridges mostly learned to compress
    easy traces rather than solve multi-step reasoning failures.
  * This script distills **on-policy** `Qwen/Qwen4-35B-A3B-FP8` traces on genuinely hard,
    strictly zero-contamination competition problems:
      1. **Hard Olympiad / Competition Math** (`open-r1/OpenR1-Math-220k`, filtered to
         `olympiads`/`amc_aime`/`math`, clean integer answers, `correctness_count <= 2`,
         excluding any 2024/2025 AIME references + strict 8-gram/hash scrub).
      2. **Hard Codeforces Competitive Programming** (`open-r1/codeforces`, temporally
         pre-2024 `contest_start_year <= 2023`, `1300 <= rating <= 2200`, `stdio`,
         `executable=True`, `generated_checker is None`, `>= 3` official tests + strict
         8-gram/hash scrub against all 175 LiveCodeBench v6 + HumanEval problems).
  * Uses `K=3` rejection sampling (`max_think_tokens=10240`), retains the **shortest verified**
    trace per solved prompt, records `k_passed` (`1..3`) so frontier problems (`k_passed <= 2`)
    are explicitly tracked, and optionally merges with the hardest slice of our existing
    `sft_verified_qwen4_35b.jsonl` to preserve BFCL / Agentic / HumanEvalFix / Direct skills.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from verify_zero_contamination import build_eval_index, check_text_contaminated

_INT_RE = re.compile(r"^-?\d{1,8}$")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _split_think_and_answer(raw_text: str) -> Tuple[str, str]:
    if "</think>" in raw_text:
        pre, _, post = raw_text.partition("</think>")
        if "<think>" in pre:
            pre = pre.split("<think>", 1)[1]
        return pre.strip(), post.strip()
    return "", raw_text.strip()


def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _verify_math_boxed(answer_gt: str, full_text: str) -> Tuple[bool, str]:
    if "</think>" not in full_text:
        return False, "missing_think_close"
    _, post = _split_think_and_answer(full_text)
    pred = _extract_last_boxed(post)
    if pred is None:
        return False, "no_boxed"
    pred_clean = pred.replace(",", "").replace(" ", "").strip()
    gt_clean = answer_gt.replace(",", "").replace(" ", "").strip()
    try:
        ok = int(pred_clean) == int(gt_clean)
    except ValueError:
        ok = pred_clean == gt_clean
    return ok, ("ok" if ok else f"mismatch:{pred_clean}!={gt_clean}")


def _extract_python_code(post_text: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(post_text)
    if blocks:
        return blocks[-1].strip()
    return post_text.strip()


def _norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in s.replace("\r\n", "\n").strip().splitlines())


def _child_env_single_thread() -> Dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    return env


def _limit_cf_child_mem() -> None:
    if sys.platform.startswith("linux"):
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_DATA, (2 * (1024**3), 2 * (1024**3)))
            resource.setrlimit(resource.RLIMIT_AS, (6 * (1024**3), 6 * (1024**3)))
        except Exception:
            pass


def _verify_codeforces_stdio(tests: List[Dict[str, str]], full_text: str, timeout_s: float = 3.0) -> Tuple[bool, str]:
    if "</think>" not in full_text:
        return False, "missing_think_close"
    _, post = _split_think_and_answer(full_text)
    code = _extract_python_code(post)
    if len(code) < 20:
        return False, "empty_code"
    try:
        compile(code, "<cf_cand>", "exec")
    except SyntaxError:
        return False, "syntax_error"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        script_path = tf.name

    try:
        for t_idx, tc in enumerate(tests[:6]):
            inp = str(tc.get("input") or "")
            exp = _norm_stdout(str(tc.get("output") or ""))
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", script_path],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    start_new_session=True,
                    env=_child_env_single_thread(),
                    preexec_fn=_limit_cf_child_mem if sys.platform.startswith("linux") else None,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout_tc{t_idx}"
            except Exception as exc:
                return False, f"exec_err:{type(exc).__name__}"
            if proc.returncode != 0:
                return False, f"rc{proc.returncode}_tc{t_idx}"
            got = _norm_stdout(proc.stdout)
            if got != exp:
                return False, f"wa_tc{t_idx}"
        return True, "ok"
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def _load_hard_math_prompts(
    n_math: int,
    exact_hashes: Set[str],
    gram_to_suite: Dict[str, str],
    distinctive_he_fns: Set[str],
    seed: int = 42,
) -> Tuple[List[dict], int]:
    if n_math <= 0:
        return [], 0
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    cands: List[dict] = []
    scrubbed = 0
    seen: Set[str] = set()
    want_sources = {"olympiads", "amc_aime", "math", "cn_k12"}

    for shard in range(4):
        fn = f"data/train-{shard:05d}-of-00010.parquet"
        local_p = hf_hub_download("open-r1/OpenR1-Math-220k", fn, repo_type="dataset")
        pf = pq.ParquetFile(local_p)
        cols = [c for c in ("problem", "answer", "source", "uuid", "correctness_count") if c in pf.schema_arrow.names]
        tbl = pf.read(columns=cols)
        for row in tbl.to_pylist():
            src = str(row.get("source") or "").lower()
            if src and src not in want_sources:
                continue
            prob = str(row.get("problem") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if len(prob) < 80 or len(prob) > 4000:
                continue
            if not _INT_RE.match(ans):
                continue
            # Filter to genuinely hard problems when correctness_count is available
            cc = row.get("correctness_count")
            if cc is not None and int(cc) > 2:
                continue
            # Extra temporal safety against 2024/2025 AIME
            low = prob.lower()
            if "aime" in low and ("2024" in low or "2025" in low):
                scrubbed += 1
                continue
            if prob in seen:
                continue
            bad, _ = check_text_contaminated(prob, ans, exact_hashes, gram_to_suite, distinctive_he_fns)
            if bad:
                scrubbed += 1
                continue
            seen.add(prob)
            prompt = (
                f"{prob}\n\n"
                "Solve this problem step by step and put your final integer answer inside \\boxed{}."
            )
            uid = str(row.get("uuid") or f"openr1_math_{shard}_{len(cands)}")
            priority = 0 if src in ("olympiads", "amc_aime") else 1
            cands.append(
                {
                    "id": f"hardmath_{uid[:24]}",
                    "harness": "hard_math_boxed",
                    "domain": f"hard_math_{src or 'olympiad'}",
                    "difficulty": f"{src}_cc{cc}",
                    "prompt": prompt,
                    "answer": ans,
                    "_priority": priority,
                }
            )

    rng.shuffle(cands)
    cands.sort(key=lambda x: x["_priority"])
    out = cands[:n_math]
    for x in out:
        x.pop("_priority", None)
    return out, scrubbed


def _load_hard_codeforces_prompts(
    n_cf: int,
    exact_hashes: Set[str],
    gram_to_suite: Dict[str, str],
    distinctive_he_fns: Set[str],
    min_rating: int = 1300,
    max_rating: int = 2200,
    seed: int = 42,
) -> Tuple[List[dict], int]:
    if n_cf <= 0:
        return [], 0
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed + 17)
    cands: List[dict] = []
    scrubbed = 0
    seen: Set[str] = set()

    for shard in range(5):
        fn = f"data/train-{shard:05d}-of-00011.parquet"
        local_p = hf_hub_download("open-r1/codeforces", fn, repo_type="dataset")
        pf = pq.ParquetFile(local_p)
        cols = [
            c
            for c in (
                "id",
                "contest_start_year",
                "title",
                "description",
                "input_format",
                "output_format",
                "examples",
                "rating",
                "official_tests",
                "input_mode",
                "generated_checker",
                "executable",
            )
            if c in pf.schema_arrow.names
        ]
        tbl = pf.read(columns=cols)
        for row in tbl.to_pylist():
            yr = row.get("contest_start_year")
            if yr is not None and int(yr) > 2023:
                continue
            if str(row.get("input_mode") or "") != "stdio":
                continue
            if row.get("executable") is False:
                continue
            if row.get("generated_checker") not in (None, "", "None"):
                continue
            rating = row.get("rating")
            if rating is None:
                continue
            try:
                rating_i = int(rating)
            except (TypeError, ValueError):
                continue
            if not (min_rating <= rating_i <= max_rating):
                continue
            tests_raw = row.get("official_tests") or []
            if not isinstance(tests_raw, list) or len(tests_raw) < 3:
                continue
            valid_tests = []
            for tc in tests_raw:
                if isinstance(tc, dict) and tc.get("input") is not None and tc.get("output") is not None:
                    inp_s, out_s = str(tc["input"]), str(tc["output"])
                    if 0 < len(inp_s) <= 20000 and 0 < len(out_s) <= 20000:
                        valid_tests.append({"input": inp_s, "output": out_s})
            if len(valid_tests) < 3:
                continue

            desc = str(row.get("description") or "").strip()
            in_fmt = str(row.get("input_format") or "").strip()
            out_fmt = str(row.get("output_format") or "").strip()
            title = str(row.get("title") or "").strip()
            if len(desc) < 100 or len(desc) > 5000:
                continue

            ex_str = ""
            examples = row.get("examples") or []
            if isinstance(examples, list) and examples:
                ex_parts = []
                for ex_i, ex in enumerate(examples[:2]):
                    if isinstance(ex, dict):
                        ex_parts.append(
                            f"Example {ex_i + 1} Input:\n{ex.get('input', '')}\n"
                            f"Example {ex_i + 1} Output:\n{ex.get('output', '')}"
                        )
                if ex_parts:
                    ex_str = "\n\n" + "\n\n".join(ex_parts)

            prompt = (
                f"Solve the following competitive programming problem in Python 3.\n"
                f"Read input from standard input (`sys.stdin`) and write output to standard output.\n\n"
                f"Title: {title}\n\n"
                f"{desc}\n\n"
                f"Input Format:\n{in_fmt}\n\n"
                f"Output Format:\n{out_fmt}{ex_str}\n\n"
                "Provide a complete, standalone Python 3 solution inside a ```python ... ``` code block."
            )
            if prompt in seen:
                continue
            bad, _ = check_text_contaminated(prompt, "", exact_hashes, gram_to_suite, distinctive_he_fns)
            if bad:
                scrubbed += 1
                continue
            seen.add(prompt)
            pid = str(row.get("id") or f"cf_{shard}_{len(cands)}").replace("/", "_")
            cands.append(
                {
                    "id": f"cf_{pid}",
                    "harness": "codeforces_stdio",
                    "domain": "hard_codeforces",
                    "difficulty": f"cf_{rating_i}",
                    "rating": rating_i,
                    "prompt": prompt,
                    "tests": valid_tests[:6],
                }
            )
        if len(cands) >= int(n_cf * 1.4):
            break

    rng.shuffle(cands)
    return cands[:n_cf], scrubbed


def _verify_batch(tasks: List[Tuple[int, int, dict, str, int]]) -> List[Tuple[int, int, bool, str, int]]:
    def _one(t: Tuple[int, int, dict, str, int]) -> Tuple[int, int, bool, str, int]:
        p_idx, c_idx, prob, txt, n_toks = t
        if prob["harness"] == "hard_math_boxed":
            ok, reason = _verify_math_boxed(prob["answer"], txt)
        else:
            ok, reason = _verify_codeforces_stdio(prob["tests"], txt, timeout_s=3.0)
        return p_idx, c_idx, ok, reason, n_toks

    out: List[Tuple[int, int, bool, str, int]] = []
    with cf.ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 8) * 2)) as ex:
        for res in ex.map(_one, tasks):
            out.append(res)
    return out


def merge_hard_with_existing(
    hard_jsonl: Path,
    existing_jsonl: Path,
    merged_out: Path,
    *,
    keep_existing_think: int = 900,
    keep_existing_direct: int = 240,
    n_val: int = 80,
    n_ret: int = 320,
    seed: int = 42,
) -> Dict[str, Any]:
    """Merge hard-frontier traces with existing verified traces and assign deterministic `split` (`sup`|`ret`|`val`)."""
    rng = random.Random(seed)
    raw_hard = [json.loads(ln) for ln in hard_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Filter out trivial 3/3 (<1200 char) traces while keeping 100% of frontier (k_passed < k_total) + >=1200 char traces
    hard_math: List[dict] = []
    hard_cf: List[dict] = []
    dropped_trivial = 0
    for r in raw_hard:
        kp = int(r.get("k_passed", 1))
        kt = int(r.get("k_total", 3))
        r_len = len(r.get("reasoning") or "")
        if kp >= kt and r_len < 1200:
            dropped_trivial += 1
            continue
        if "codeforces" in str(r.get("domain") or ""):
            hard_cf.append(r)
        else:
            hard_math.append(r)

    rng.shuffle(hard_math)
    rng.shuffle(hard_cf)

    ext_think: List[dict] = []
    ext_direct: List[dict] = []
    ext_tool_bug: List[dict] = []
    if existing_jsonl.exists():
        for ln in existing_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            dom = str(r.get("domain") or "")
            if r.get("mode") == "think" and (r.get("reasoning") or "").strip():
                if dom in ("invoice_tools", "bugfix"):
                    ext_tool_bug.append(r)
                else:
                    ext_think.append(r)
            else:
                ext_direct.append(r)

    ext_think.sort(key=lambda r: len(r.get("reasoning") or ""), reverse=True)
    rng.shuffle(ext_tool_bug)
    rng.shuffle(ext_direct)

    # Stratified disjoint `val` split: ~40% hard math, ~40% hard Codeforces, ~20% existing think
    n_val_math = min(len(hard_math) // 5, int(round(n_val * 0.4)))
    n_val_cf = min(len(hard_cf) // 5, int(round(n_val * 0.4)))
    n_val_ext = max(8, n_val - n_val_math - n_val_cf)

    val_rows = hard_math[:n_val_math] + hard_cf[:n_val_cf] + ext_think[:n_val_ext]
    rem_math = hard_math[n_val_math:]
    rem_cf = hard_cf[n_val_cf:]
    rem_ext_think = ext_think[n_val_ext : n_val_ext + keep_existing_think]

    # Retention `ret` split: direct + tool/bugfix traces (preserves BFCL, Agentic, Direct with KL guard)
    n_ret_dir = min(len(ext_direct), keep_existing_direct)
    n_ret_tb = min(len(ext_tool_bug), max(0, n_ret - n_ret_dir))
    ret_rows = ext_direct[:n_ret_dir] + ext_tool_bug[:n_ret_tb]
    sup_tool_bug = ext_tool_bug[n_ret_tb : n_ret_tb + 200]

    # Upsample true frontier problems (k_passed < k_total, where stock_t1 failed >=1 rollout) 2x in `sup`
    sup_rows: List[dict] = []
    frontier_upsampled = 0
    for r in rem_math + rem_cf:
        sup_rows.append(r)
        if int(r.get("k_passed", 1)) < int(r.get("k_total", 3)):
            rc2 = dict(r)
            rc2["id"] = f"{r.get('id')}_up2"
            sup_rows.append(rc2)
            frontier_upsampled += 1
    sup_rows.extend(rem_ext_think)
    sup_rows.extend(sup_tool_bug)

    merged: List[dict] = []
    for split_name, bucket_rows in (("val", val_rows), ("ret", ret_rows), ("sup", sup_rows)):
        for r in bucket_rows:
            rc = dict(r)
            rc["split"] = split_name
            merged.append(rc)
    rng.shuffle(merged)
    merged_out.parent.mkdir(parents=True, exist_ok=True)
    merged_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")

    think_lens = sorted(len(r.get("reasoning") or "") for r in sup_rows if r.get("mode") == "think")
    stats = {
        "raw_hard": len(raw_hard),
        "dropped_trivial_3of3": dropped_trivial,
        "val_rows": len(val_rows),
        "ret_rows": len(ret_rows),
        "sup_rows": len(sup_rows),
        "merged_total": len(merged),
        "sup_think_p50_chars": think_lens[len(think_lens) // 2] if think_lens else 0,
        "sup_think_p75_chars": think_lens[int(len(think_lens) * 0.75)] if think_lens else 0,
    }
    print(f"[merge_hard_frontier] {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--eval-cache", default=str(ROOT / "runs/qwen4_35b_v41/eval_6arm/_bench_cache"))
    ap.add_argument("--out", default=str(ROOT / "data/qwen4_35b_traces/sft_hard_frontier_qwen4_35b.jsonl"))
    ap.add_argument("--existing-traces", default=str(ROOT / "data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl"))
    ap.add_argument("--merged-out", default=str(ROOT / "data/qwen4_35b_traces/sft_v22_hard_merged.jsonl"))
    ap.add_argument("--n-math", type=int, default=1200)
    ap.add_argument("--n-codeforces", type=int, default=1200)
    ap.add_argument("--min-cf-rating", type=int, default=1300)
    ap.add_argument("--max-cf-rating", type=int, default=2200)
    ap.add_argument("--k-think", type=int, default=3)
    ap.add_argument("--max-think-tokens", type=int, default=7200)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--min-think-chars", type=int, default=600)
    ap.add_argument("--keep-existing-think", type=int, default=900)
    ap.add_argument("--keep-existing-direct", type=int, default=240)
    ap.add_argument("--hf-sync-repo", default="", help="Optional HF staging repo for incremental backup")
    ap.add_argument("--hf-sync-path", default="", help="Optional path_in_repo for incremental backup")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--dry-run-pool", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _, exact_hashes, gram_to_suite, distinctive_he_fns = build_eval_index(Path(args.eval_cache))
    math_items, math_scrub = _load_hard_math_prompts(
        args.n_math, exact_hashes, gram_to_suite, distinctive_he_fns, seed=args.seed
    )
    cf_items, cf_scrub = _load_hard_codeforces_prompts(
        args.n_codeforces,
        exact_hashes,
        gram_to_suite,
        distinctive_he_fns,
        min_rating=args.min_cf_rating,
        max_rating=args.max_cf_rating,
        seed=args.seed,
    )
    pool = math_items + cf_items
    random.Random(args.seed).shuffle(pool)
    print(
        f"[hard_frontier_pool] ready: total={len(pool)} math={len(math_items)} (scrubbed={math_scrub}) "
        f"cf={len(cf_items)} (scrubbed={cf_scrub})",
        flush=True,
    )
    if args.dry_run_pool:
        return

    done_ids: Set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(str(json.loads(ln).get("id")))
        print(f"[hard_frontier] Resuming with {len(done_ids)} existing verified rows in {out_path}", flush=True)

    from qwen4_chat_utils import decode_tokens_keep_think, load_tokenizer_safe, make_vllm_prompt
    from vllm import LLM, SamplingParams

    tok = load_tokenizer_safe(args.model)
    llm_kw: Dict[str, Any] = dict(
        model=args.model,
        trust_remote_code=True,
        dtype="auto" if "fp8" in args.model.lower() else "bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        enable_prefix_caching=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        additional_config={"gdn_prefill_backend": "triton"},
    )
    llm = None
    for extra_kw in (
        {"attention_config": {"indexer_kv_dtype": "fp8"}, "engram_config": {"cpu_offload": True}},
        {"attention_config": {"indexer_kv_dtype": "fp8"}},
        {},
    ):
        trial_kw = dict(llm_kw)
        if "engram_config" not in extra_kw:
            trial_kw["max_num_seqs"] = 64
        try:
            llm = LLM(**trial_kw, **extra_kw)
            print(f"[hard_frontier] vLLM engine active with {extra_kw}", flush=True)
            break
        except (TypeError, ValueError) as exc:
            print(f"[hard_frontier] fallback from {extra_kw}: {exc}", flush=True)
            continue
    if llm is None:
        llm = LLM(**llm_kw)

    k_reps = max(1, int(args.k_think))
    t0 = time.time()
    kept = 0
    frontier_kept = 0
    total_gen_toks = 0

    with out_path.open("a", encoding="utf-8") as outf:
        for b_idx, b_start in enumerate(range(0, len(pool), args.batch_size)):
            batch = [it for it in pool[b_start : b_start + args.batch_size] if str(it["id"]) not in done_ids]
            if not batch:
                continue
            prompts_flat: List[Any] = []
            sps_flat: List[SamplingParams] = []
            for rep in range(k_reps):
                for p_i, it in enumerate(batch):
                    p_obj, plen = make_vllm_prompt(tok, it["prompt"], enable_thinking=True, reasoning_effort="xhigh")
                    req_max = max(256, min(int(args.max_think_tokens), int(args.max_model_len) - plen - 64))
                    prompts_flat.append(p_obj)
                    sps_flat.append(
                        SamplingParams(
                            temperature=0.6,
                            top_p=0.95,
                            top_k=20,
                            max_tokens=req_max,
                            skip_special_tokens=False,
                            seed=int(args.seed) + rep * 100000 + b_start + p_i,
                        )
                    )
            outs = llm.generate(prompts_flat, sps_flat, use_tqdm=False)

            ver_tasks: List[Tuple[int, int, dict, str, int]] = []
            cand_texts: Dict[Tuple[int, int], str] = {}
            n_b = len(batch)
            for p_i, it in enumerate(batch):
                for c_i in range(k_reps):
                    comp = outs[c_i * n_b + p_i].outputs[0]
                    n_t = len(comp.token_ids)
                    total_gen_toks += n_t
                    if comp.finish_reason != "stop":
                        continue
                    txt = decode_tokens_keep_think(tok, list(comp.token_ids), comp.text)
                    if "</think>" not in txt:
                        continue
                    cand_texts[(p_i, c_i)] = txt
                    ver_tasks.append((p_i, c_i, it, txt, n_t))

            ver_res = _verify_batch(ver_tasks)
            passed_by_p: Dict[int, List[Tuple[int, int]]] = {}
            for p_i, c_i, ok, _, n_t in ver_res:
                if ok:
                    passed_by_p.setdefault(p_i, []).append((n_t, c_i))

            for p_i, cands_ok in passed_by_p.items():
                k_passed = len(cands_ok)
                cands_ok.sort(key=lambda x: x[0])
                best_nt, best_ci = cands_ok[0]
                best_txt = cand_texts[(p_i, best_ci)]
                reas, ans = _split_think_and_answer(best_txt)
                if len(reas) < args.min_think_chars or not ans:
                    continue
                it = batch[p_i]
                rec = {
                    "id": it["id"],
                    "mode": "think",
                    "effort": "xhigh",
                    "domain": it["domain"],
                    "difficulty": it.get("difficulty", ""),
                    "k_passed": k_passed,
                    "k_total": k_reps,
                    "source_model": args.model,
                    "prompt": it["prompt"],
                    "reasoning": reas,
                    "answer": ans,
                    "tokens": best_nt,
                }
                outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_ids.add(str(it["id"]))
                kept += 1
                if k_passed < args.k_think:
                    frontier_kept += 1
            outf.flush()

            dt = max(1e-3, time.time() - t0)
            print(
                f"[hard_frontier] batch={b_idx + 1} processed={min(b_start + args.batch_size, len(pool))}/{len(pool)} "
                f"kept={kept} (frontier_k<K={frontier_kept}) gen_tok/s={total_gen_toks / dt:.0f} elapsed={dt / 60:.1f}m",
                flush=True,
            )

            if args.hf_sync_repo and args.hf_sync_path and (b_idx + 1) % 4 == 0:
                try:
                    from huggingface_hub import HfApi

                    HfApi().upload_file(
                        path_or_fileobj=str(out_path),
                        path_in_repo=args.hf_sync_path,
                        repo_id=args.hf_sync_repo,
                    )
                except Exception as exc:
                    print(f"[hard_frontier] hf sync warn: {exc}", flush=True)

    if args.merged_out:
        merge_hard_with_existing(
            out_path,
            Path(args.existing_traces),
            Path(args.merged_out),
            keep_existing_think=args.keep_existing_think,
            keep_existing_direct=args.keep_existing_direct,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
