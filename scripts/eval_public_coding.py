"""Interleaved continuous-batching evaluator for public coding benchmarks:
  * HumanEval+ (evalplus/humanevalplus, 164 tasks, full 80x EvalPlus tests)
  * LiveCodeBench v6 (livecodebench/code_generation_lite test6.jsonl, 175 tasks, public + private tests)

Uses ``mlx_lm.generate.BatchGenerator`` with ``prefill_batch_size=1`` (zero DeltaNet
padding leakage, verified 100% bit-exact greedy parity) and ``completion_batch_size=8``
(sharing the 29 GB weight read across 8 concurrent requests), interleaving blocks across
all requested loop depths (e.g. ``T=1,2,3``) with per-item JSONL resume support.
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)


def extract_code(text: str, thinking: bool) -> Optional[str]:
    if "</think>" in text:
        _, _, body = text.rpartition("</think>")
    elif thinking or "<think>" in text:
        return None
    else:
        body = text
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    return stripped if ("def " in stripped or "class Solution" in stripped or "import " in stripped or "input(" in stripped) else None


def _child_python_env() -> dict:
    import os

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


def _limit_child_memory() -> None:
    """Cap untrusted benchmark child Python processes on Linux without breaking `import numpy` on 128-vCPU hosts.

    OpenBLAS / glibc arenas reserve several GiB of virtual address space (`RLIMIT_AS`) even at 1 thread,
    so `RLIMIT_AS` is set to 8 GiB while `RLIMIT_DATA` caps heap growth at 3 GiB (`[0] * 10**10` raises
    instant `MemoryError` instead of triggering the container cgroup OOM-killer against vLLM).
    """
    if sys.platform.startswith("linux"):
        try:
            import resource

            data_cap = 3 * (1024**3)
            as_cap = 8 * (1024**3)
            resource.setrlimit(resource.RLIMIT_DATA, (data_cap, data_cap))
            resource.setrlimit(resource.RLIMIT_AS, (as_cap, as_cap))
        except Exception:
            pass


def grade_humaneval_plus(item: dict, code: Optional[str], timeout_s: float = 8.0) -> bool:
    if not code:
        return False
    ep = item["entry_point"]
    # If the model repeated the full signature `def <ep>(`, run its code directly with prompt header imports;
    # otherwise append indented body to item["prompt"].
    if f"def {ep}" in code:
        full_src = (
            "from typing import *\nimport math, re, collections, heapq, bisect, itertools, functools\n"
            + item["prompt"]
            + "\n    pass\n\n"
            + code
            + "\n\n"
            + item["test"]
            + f"\ncheck({ep})\n"
        )
    else:
        full_src = item["prompt"] + code + "\n\n" + item["test"] + f"\ncheck({ep})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_src],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            start_new_session=True,
            env=_child_python_env(),
            preexec_fn=_limit_child_memory if sys.platform.startswith("linux") else None,
        )
        return proc.returncode == 0
    except Exception:
        return False


def decode_lcb_tests(item: dict) -> list[dict]:
    tests = []
    pub = json.loads(item["public_test_cases"])
    tests.extend(pub)
    priv_raw = item["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    tests.extend(priv)
    return tests


def _norm_stdout(s: str) -> list[str]:
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def grade_livecodebench(item: dict, code: Optional[str], timeout_s: float = 12.0) -> bool:
    if not code:
        return False
    tests = decode_lcb_tests(item)
    if not tests:
        return False
    testtype = tests[0].get("testtype", "stdin")

    if testtype == "functional":
        meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
        fn_name = meta.get("func_name")
        if not fn_name:
            return False
        runner = (
            LCB_IMPORTS
            + code
            + "\n\n"
            + "import json as _json, sys as _sys\n"
            + "_cases = _json.loads(_sys.stdin.read())\n"
            + "_sol = Solution() if 'Solution' in globals() else None\n"
            + f"_fn = getattr(_sol, {fn_name!r}, globals().get({fn_name!r}))\n"
            + "assert _fn is not None\n"
            + "for _tc in _cases:\n"
            + "    _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
            + "    _exp = _json.loads(_tc['output'])\n"
            + "    _got = _fn(*_args)\n"
            + "    if isinstance(_got, tuple): _got = list(_got)\n"
            + "    assert _got == _exp, f'{_got!r} != {_exp!r}'\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", runner],
                input=json.dumps(tests),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                start_new_session=True,
                env=_child_python_env(),
                preexec_fn=_limit_child_memory if sys.platform.startswith("linux") else None,
            )
            return proc.returncode == 0
        except Exception:
            return False

    # stdin/stdout test execution (write once to temp file, verify all public+private cases)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(LCB_IMPORTS + code + "\n")
        script_path = tf.name
    try:
        per_case_to = min(3.0, timeout_s)
        deadline = time.perf_counter() + timeout_s
        for tc in tests:
            rem = deadline - time.perf_counter()
            if rem <= 0.1:
                return False
            proc = subprocess.run(
                [sys.executable, script_path],
                input=tc["input"],
                capture_output=True,
                text=True,
                timeout=min(per_case_to, rem),
                start_new_session=True,
                env=_child_python_env(),
                preexec_fn=_limit_child_memory if sys.platform.startswith("linux") else None,
            )
            if proc.returncode != 0:
                return False
            if _norm_stdout(proc.stdout) != _norm_stdout(tc["output"]):
                return False
        return True
    except Exception:
        return False
    finally:
        try:
            Path(script_path).unlink(missing_ok=True)
        except Exception:
            pass


def build_aime_prompt(item: dict) -> str:
    return (
        "Solve the following AIME math competition problem. Show your reasoning clearly "
        "and put the final integer answer (0 to 999) inside \\boxed{...}.\n\n"
        f"{item['problem'].strip()}"
    )


BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def grade_aime(item: dict, raw_text: Optional[str]) -> bool:
    if not raw_text:
        return False
    text = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text
    gold = str(item["answer"]).strip().lstrip("0") or "0"
    boxed = BOXED_RE.findall(text)
    cand = None
    if boxed:
        nums = re.findall(r"-?\d+", boxed[-1].replace(",", ""))
        if nums:
            cand = nums[-1].lstrip("0") or "0"
    if cand is None:
        m = re.findall(r"####\s*(-?\d+)", text)
        if m:
            cand = m[-1].lstrip("0") or "0"
    if cand is None:
        nums = re.findall(r"\b\d{1,3}\b", text[-200:])
        if nums:
            cand = nums[-1].lstrip("0") or "0"
    return cand == gold


def build_he_prompt(item: dict) -> str:
    return (
        "Complete the following Python function. Return only a single ```python code block "
        "containing the complete, self-contained implementation (including any needed imports).\n\n"
        f"```python\n{item['prompt']}```"
    )


def build_lcb_prompt(item: dict) -> str:
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return (
            "Solve the following programming problem in Python 3. "
            "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}\n\n"
            f"### Starter Code\n```python\n{starter}\n```"
        )
    return (
        "Solve the following competitive programming problem in Python 3, reading from standard input "
        "and writing to standard output. Return only a single ```python code block.\n\n"
        f"### Problem\n{item['question_content']}"
    )


def run_batch_depth(
    model,
    T: int,
    work_items: list[tuple[int, list[int]]],
    *,
    max_tokens: int,
    eos_ids: list[int],
    think_end_seq: Optional[list[int]],
    think_cap: Optional[int],
    batch_size: int = 8,
) -> dict[int, tuple[list[int], str, float]]:
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    from scripts.distill_coding_traces import BatchThinkCapProcessor

    if not work_items:
        return {}
    model.cfg.num_passes = T
    bg = BatchGenerator(
        model,
        max_tokens=max_tokens,
        stop_tokens=[[t] for t in eos_ids],
        sampler=make_sampler(temp=0.0),
        completion_batch_size=min(batch_size, len(work_items)),
        prefill_batch_size=1,
    )
    p_list = [p for _, p in work_items]
    idx_list = [i for i, _ in work_items]
    procs = (
        [[BatchThinkCapProcessor(think_end_seq, think_cap)] for _ in p_list]
        if (think_end_seq and think_cap)
        else None
    )
    t0 = time.perf_counter()
    uids = bg.insert(p_list, [max_tokens] * len(p_list), logits_processors=procs)
    uid_to_idx = dict(zip(uids, idx_list))
    uid_toks: dict[Any, list[int]] = {u: [] for u in uids}
    results: dict[int, tuple[list[int], str, float]] = {}
    try:
        while uid_to_idx:
            resps = bg.next_generated()
            if not resps:
                break
            for r in resps:
                if r.uid not in uid_toks:
                    continue
                if r.finish_reason != "stop":
                    uid_toks[r.uid].append(r.token)
                if r.finish_reason is not None:
                    i_idx = uid_to_idx.pop(r.uid)
                    toks = uid_toks.pop(r.uid)
                    results[i_idx] = (toks, r.finish_reason, time.perf_counter() - t0)
    finally:
        bg.close()
        mx.clear_cache()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--benchmarks", default="livecodebench_v6,aime,humaneval_plus")
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--n-he", type=int, default=164)
    ap.add_argument("--n-lcb", type=int, default=175)
    ap.add_argument("--n-aime", type=int, default=90)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="medium")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--out", default="runs/v2_coder/eval_public")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    mx.set_cache_limit(4 * 1024**3)
    passes = [int(x) for x in args.passes.split(",")]
    ckpt = Path(args.checkpoint)
    meta = json.loads(ckpt.with_suffix(".json").read_text())
    base, tok = load(args.model)
    base.eval()
    model = LoopedQwen38(base, LoopConfig.from_metadata(meta, num_passes=max(passes)))
    model.load_adapters(str(ckpt), strict=True)
    model.eval()
    eos_ids = list(set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id]))

    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for bname in bench_list:
        if bname == "humaneval_plus":
            items = pq.read_table(
                str(ROOT / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")
            ).to_pylist()[: args.n_he]
            prompt_fn = build_he_prompt
            grade_fn = grade_humaneval_plus
            max_toks, think_cap = (1536, 1024) if args.thinking else (1024, None)
            id_key = "task_id"
            use_raw_text = False
        elif bname == "livecodebench_v6":
            items = [
                json.loads(l)
                for l in (ROOT / "data/public_benchmarks/test6.jsonl").read_text().splitlines()
                if l.strip()
            ][: args.n_lcb]
            prompt_fn = build_lcb_prompt
            grade_fn = grade_livecodebench
            max_toks, think_cap = (3072, 2048) if args.thinking else (1536, None)
            id_key = "question_id"
            use_raw_text = False
        elif bname == "aime":
            items = pq.read_table(str(ROOT / "data/aime.parquet")).to_pylist()[: args.n_aime]
            prompt_fn = build_aime_prompt
            grade_fn = grade_aime
            max_toks, think_cap = (4096, 3072) if args.thinking else (2048, None)
            id_key = "id"
            use_raw_text = True
        else:
            raise ValueError(f"Unknown benchmark: {bname}")

        out_file = out_root / f"{bname}.jsonl"
        done: dict[tuple[int, int], dict] = {}
        if out_file.exists():
            for ln in out_file.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not r.get("summary") and "T" in r and "i" in r:
                    done[(int(r["T"]), int(r["i"]))] = r
            with out_file.open("w") as fh:
                for k in sorted(done):
                    fh.write(json.dumps(done[k]) + "\n")

        think_end = (
            tok.encode("</think>\n\n", add_special_tokens=False)
            if (args.thinking and think_cap)
            else None
        )
        n_total = len(items)
        print(f"\n==================== START {bname} (n={n_total}, passes={passes}, thinking={args.thinking}, batch={args.batch_size}) ====================", flush=True)

        with out_file.open("a", buffering=1) as fh:
            for b_start in range(0, n_total, args.block_size):
                b_end = min(n_total, b_start + args.block_size)
                for T in passes:
                    work = []
                    for i in range(b_start, b_end):
                        if (T, i) in done:
                            continue
                        p_ids = tok.apply_chat_template(
                            [{"role": "user", "content": prompt_fn(items[i])}],
                            add_generation_prompt=True,
                            enable_thinking=bool(args.thinking),
                            reasoning_effort=args.effort,
                        )
                        work.append((i, list(p_ids)))
                    if not work:
                        continue
                    t_blk = time.perf_counter()
                    res = run_batch_depth(
                        model, T, work,
                        max_tokens=max_toks, eos_ids=eos_ids,
                        think_end_seq=think_end, think_cap=think_cap,
                        batch_size=args.batch_size,
                    )
                    dt_blk = time.perf_counter() - t_blk
                    blk_toks = sum(len(v[0]) for v in res.values())
                    agg_tps = blk_toks / max(1e-6, dt_blk)
                    for i in sorted(res):
                        out_ids, finish, el = res[i]
                        text = tok.decode(out_ids)
                        if use_raw_text:
                            passed = grade_fn(items[i], text)
                        else:
                            code = extract_code(text, bool(args.thinking))
                            passed = grade_fn(items[i], code)
                        row = {
                            "benchmark": bname,
                            "T": T,
                            "i": i,
                            "id": items[i].get(id_key, str(i)),
                            "difficulty": items[i].get("difficulty"),
                            "passed": passed,
                            "finish": finish,
                            "tokens": len(out_ids),
                            "seconds": el,
                            "tok_per_s": agg_tps,
                        }
                        done[(T, i)] = row
                        fh.write(json.dumps(row) + "\n")
                    t_done = [done[(T, j)] for j in range(b_end) if (T, j) in done]
                    t_pass = sum(r["passed"] for r in t_done)
                    print(
                        f"  [{bname}] T={T} block {b_start+1}..{b_end}/{n_total} | "
                        f"pass@1={t_pass}/{len(t_done)} ({t_pass/len(t_done):.1%}) | "
                        f"batch_tps={agg_tps:.1f} tok/s ({dt_blk:.1f}s)",
                        flush=True,
                    )
                # Interleaved paired summary
                common = [i for i in range(b_end) if all((T, i) in done for T in passes)]
                if common:
                    k = len(common)
                    base_ok = [done[(passes[0], i)]["passed"] for i in common]
                    print(f"\n--- [{bname}] PAIRED SCOREBOARD (n={k}/{n_total}) ---", flush=True)
                    for T in passes:
                        oks = [done[(T, i)]["passed"] for i in common]
                        n_ok = sum(oks)
                        caps = sum(done[(T, i)]["finish"] == "length" for i in common)
                        mt = sum(done[(T, i)]["tokens"] for i in common) / k
                        wins = sum(1 for a, b in zip(base_ok, oks) if (not a and b))
                        losses = sum(1 for a, b in zip(base_ok, oks) if (a and not b))
                        dstr = "baseline" if T == passes[0] else f"+{wins}/-{losses} (net {wins - losses:+d})"
                        print(f"  T={T}: {n_ok:3d}/{k:<3d} ({n_ok/k:6.1%}) | vs T=1: {dstr:<18s} | caps={caps:2d} | mean_tok={mt:6.1f}", flush=True)
                    print("------------------------------------------------------------\n", flush=True)

            for T in passes:
                rows_T = [done[(T, i)] for i in range(n_total)]
                n_pass = sum(r["passed"] for r in rows_T)
                summary = {
                    "summary": True,
                    "benchmark": bname,
                    "T": T,
                    "passed": n_pass,
                    "n": n_total,
                    "pass_at_1": n_pass / n_total,
                    "cap_hits": sum(r["finish"] == "length" for r in rows_T),
                    "mean_tokens": sum(r["tokens"] for r in rows_T) / n_total,
                    "thinking": bool(args.thinking),
                    "effort": args.effort if args.thinking else None,
                }
                fh.write(json.dumps(summary) + "\n")
                print(f"[{bname} FINAL T={T}] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
