"""Experimental Floodgates-style masked suffix drafting on LoopedQwen-27B.

Greedy only, isolated from production inference. See docs/FLOODGATES_EXPERIMENT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floodgates_protocol import draft_cache_indices, run_speculation


def read_data(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids, prompts = set(), set()
    for r in rows:
        if (not isinstance(r.get("id"), str) or not r["id"] or
                r.get("split") not in {"train", "eval"} or
                not isinstance(r.get("prompt"), str) or not r["prompt"].strip()):
            raise ValueError("expected nonempty id, prompt and split=train|eval")
        norm = " ".join(r["prompt"].split()).casefold()
        if r["id"] in ids or norm in prompts:
            raise ValueError("duplicate id or normalized prompt across corpus")
        ids.add(r["id"])
        prompts.add(norm)
    if not all(any(r["split"] == s for r in rows) for s in ("train", "eval")):
        raise ValueError("both splits are required")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Local MLX Qwen3.8-27B directory")
    p.add_argument("--checkpoint", required=True, help="Local loop adapter safetensors with JSON metadata")
    p.add_argument("--data", required=True, help="JSONL with id, split, prompt")
    p.add_argument("--out", required=True, help="New output directory (never overwritten)")
    p.add_argument("--mtp-weights", help="Optional local native MTP checkpoint")
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--omega", type=float, default=0.15)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--mask-id", type=int, default=0, help="Fixed mask embedding (not emitted)")
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--windows", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--train-tokens", type=int, default=256)
    p.add_argument("--eval-tokens", type=int, default=256)
    p.add_argument("--max-prompt", type=int, default=512)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if (not 2 <= a.passes <= 8 or not 1 <= a.block <= 12 or
            min(a.rank, a.steps, a.batch, a.windows, a.repeats, a.max_prompt) < 1 or
            a.train_tokens <= a.block or a.eval_tokens < 2 or
            not math.isfinite(a.lr) or a.lr <= 0 or
            not math.isfinite(a.omega) or not 0 <= a.omega <= 1 or a.mask_id < 0):
        p.error("invalid experiment dimensions or hyperparameters")
    rows = read_data(a.data)
    model_path, ckpt = Path(a.model).expanduser(), Path(a.checkpoint).expanduser()
    if not model_path.is_dir() or not ckpt.is_file() or not ckpt.with_suffix(".json").is_file():
        p.error("model, checkpoint and checkpoint JSON must exist locally")
    if a.mtp_weights and not Path(a.mtp_weights).expanduser().is_file():
        p.error("MTP weights must exist locally")

    from importlib.metadata import version
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm import load
    from mlx_lm.models.cache import ArraysCache, KVCache
    from looped_qwen38 import LoopConfig, LoopedQwen38
    from speculative import snapshot_cache, restore_cache

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    def sha256_file(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    provenance = {"config": vars(a), "model_path": str(model_path.resolve()),
                  "checkpoint_path": str(ckpt.resolve()),
                  "checkpoint_sha256": sha256_file(ckpt),
                  "checkpoint_metadata_sha256": sha256_file(ckpt.with_suffix(".json")),
                  "data_sha256": sha256_file(a.data),
                  "mlx_version": version("mlx"), "mlx_lm_version": version("mlx-lm")}
    if (model_path / "config.json").is_file():
        provenance["model_config_sha256"] = sha256_file(model_path / "config.json")
    if a.mtp_weights:
        provenance["mtp_sha256"] = sha256_file(Path(a.mtp_weights).expanduser())
    (out / "run_config.json").write_text(json.dumps(provenance, indent=2) + "\n")

    def stage(name):
        tmp = out / "stage.tmp"
        tmp.write_text(name + "\n")
        tmp.replace(out / "stage.txt")

    stage("loading and preflight")
    T, K = a.passes, a.block
    rng = random.Random(a.seed)
    omega = 0.0 if a.no_thinking else a.omega
    meta = json.loads(ckpt.with_suffix(".json").read_text())
    cfg = LoopConfig.from_metadata(meta, num_passes=T, loop_cd_omega=omega,
                                   loop_cd_thinking=not a.no_thinking)
    base, tokenizer = load(str(model_path.resolve()))
    model = LoopedQwen38(base, cfg)
    model.load_adapters(str(ckpt.resolve()))
    model.freeze()
    model.eval()
    if T > cfg.max_passes:
        raise ValueError("verifier depth exceeds checkpoint configuration")
    if not hasattr(model.args, "vocab_size") or a.mask_id >= model.args.vocab_size:
        raise ValueError("mask token outside model vocabulary")
    if a.rank > model.args.hidden_size:
        raise ValueError("rank exceeds hidden dimension")
    eos = set(getattr(tokenizer, "eos_token_ids", None) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos.add(int(tokenizer.eos_token_id))

    def encode(prompt):
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=not a.no_thinking)
        ids = list(tokenizer.encode(text))
        if not ids or len(ids) > a.max_prompt:
            raise ValueError("empty or too-long prompt; do not silently truncate")
        return ids

    encoded = {r["id"]: encode(r["prompt"]) for r in rows}
    if len({tuple(v) for v in encoded.values()}) != len(rows):
        raise ValueError("duplicate tokenized prompts")
    layout = {mode: draft_cache_indices(len(model.prelude), len(model.core_layers),
                  len(model.coda), T, mode == "deep") for mode in ("deep", "shallow")}

    def arr(ids):
        return mx.array([list(ids)], dtype=mx.int32)

    def forward(ids, cache, last=False):
        logits = model.forward(arr(ids), cache=cache, num_passes=T, deep_supervision=False,
                               logit_slice=slice(-1, None) if last else None)
        mx.eval(logits)
        return logits

    def prefill_prompt(ids, cache):
        # Identical one-chunk prefill to the existing MTP control. Prompts
        # are bounded by --max-prompt; project only the final position.
        return forward(ids, cache, last=True)

    def advance(ids, cache):
        if not ids:
            raise ValueError("cannot advance an empty sequence")
        for start in range(0, len(ids), 256):
            logits = forward(ids[start:start+256], cache, last=True)
        return logits

    def argmax(logits):
        return int(mx.argmax(logits[0, -1]).item())

    def serial(prompt, cap):
        t0 = time.perf_counter()
        cache = model.make_loop_cache(T)
        pending = argmax(prefill_prompt(prompt, cache))
        prefill = time.perf_counter() - t0
        emitted = [pending]
        while len(emitted) < cap and emitted[-1] not in eos:
            emitted.append(argmax(forward([emitted[-1]], cache, last=True)))
        return emitted, {"seconds": time.perf_counter()-t0, "prefill_seconds": prefill,
                         "decode_target_calls": len(emitted)-1}

    def masked_features(cache, pending, mode, k):
        # Borrow only the correct physical cache slots; do not share verifier
        # core caches across passes. Snapshot and restore even on exceptions.
        selected = [cache[i] for i in layout[mode]]
        if len(cache) != model.cache_slots(T) or len({id(c) for c in cache}) != len(cache):
            raise RuntimeError("invalid or aliased verifier cache layout")
        if not all(type(c) in (ArraysCache, KVCache) for c in selected):
            raise TypeError("probe only supports audited ArraysCache/KVCache slots")
        snap = snapshot_cache(selected)
        loras = list(model._core_loras) + list(model._coda_loras)
        flags = [(l, l._active, l._p_idx, l._rem_idx, l._max_slot) for l in loras]
        n, c = len(model.prelude), len(model.core_layers)
        try:
            model._set_core_lora_active(False)
            model._set_coda_lora_active(False)
            h = model.embed_tokens(arr([pending] + [a.mask_id] * k))
            h = model._run_group(h, model.prelude, selected[:n])
            h = model._run_group(h, model.core_layers, selected[n:n+c])
            h = model._run_group(h, model.coda, selected[n+c:])
            features = mx.stop_gradient(model.norm(h[:, 1:, :]))
            # MLX is lazy. Finish all slot computation BEFORE restoring state.
            mx.eval(features)
            return features
        finally:
            try:
                restore_cache(selected, snap)
            finally:
                for l, active, pi, ri, ms in flags:
                    l.set_active(active)
                    l.set_pass_context(pi, ri, ms)

    def cache_guard(prompt, mode):
        # Same-shape determinism: check full next-token logits with and without
        # a discarded draft on the exact same prefix. The branch aborts on drift.
        cache = model.make_loop_cache(T)
        pending = argmax(prefill_prompt(prompt, cache))
        snap = snapshot_cache(cache)
        control = forward([pending], cache, last=True)
        restore_cache(cache, snap)
        masked_features(cache, pending, mode, K)
        actual = forward([pending], cache, last=True)
        if not bool(mx.all(control == actual).item()):
            raise RuntimeError("discarded draft contaminated cache or nondeterministic forward: " + mode)

    # Freeze the teacher; generate only from the training split. Both cache
    # arms use exactly the same windows, with no future tokens in the prefix.
    first_train = next(r for r in rows if r["split"] == "train")
    for mode in ("deep", "shallow"):
        cache_guard(encoded[first_train["id"]], mode)
    stage("generating teacher traces and collecting features")
    features = {"deep": [], "shallow": []}
    labels = []
    train_stats = []
    for r in rows:
        if r["split"] != "train":
            continue
        prompt = encoded[r["id"]]
        generated, stats = serial(prompt, a.train_tokens)
        seq = prompt + generated
        candidates = range(len(prompt), len(seq)-K)
        positions = sorted(rng.sample(candidates, min(a.windows, len(candidates))))
        train_stats.append({"id": r["id"], "tokens": len(generated),
                            "windows": len(positions), **stats})
        if not positions:
            continue
        cache = model.make_loop_cache(T)
        prefill_prompt(prompt, cache)
        cursor = len(prompt)
        for t in positions:
            if t > cursor:
                advance(seq[cursor:t], cache)
            cursor = t
            for mode in features:
                features[mode].append(masked_features(cache, seq[t], mode, K)[0])
            labels.append(seq[t+1:t+K+1])
        print("teacher", r["id"], len(generated), "tokens", len(positions), "windows", flush=True)
    if not labels:
        raise RuntimeError("teacher produced no eligible training windows")
    y = mx.array(labels, dtype=mx.int32)
    D = model.args.hidden_size

    class Readout(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = mx.random.normal((D, a.rank)) / math.sqrt(D)
            self.b = mx.zeros((a.rank, D), dtype=mx.float32)
            self.pos = mx.zeros((K, D), dtype=mx.float32)

        def __call__(self, h):
            x = h.astype(mx.float32)
            return (x + (x @ self.a) @ self.b + self.pos[:h.shape[-2]]).astype(h.dtype)

    weights = mx.exp(-mx.arange(K, dtype=mx.float32) / 4)
    weights = weights / mx.sum(weights)

    def fit(mode):
        x = mx.stack(features[mode])
        mx.eval(x, y)
        mx.random.seed(a.seed)
        net = Readout()
        opt = optim.Adam(learning_rate=a.lr)

        def loss_fn(net, h, targets):
            logits = model._project_logits(net(h)).astype(mx.float32)
            ce = nn.losses.cross_entropy(logits, targets, reduction="none")
            return mx.mean(mx.sum(ce * weights, axis=-1))

        grad = nn.value_and_grad(net, loss_fn)
        batch_rng = random.Random(a.seed)
        losses = []
        for step in range(a.steps):
            ix = mx.array(batch_rng.sample(range(len(labels)), min(a.batch, len(labels))))
            loss, grads = grad(net, x[ix], y[ix])
            opt.update(net, grads)
            mx.eval(net.parameters(), opt.state, loss)
            value = float(loss.item())
            if not math.isfinite(value):
                raise RuntimeError("nonfinite readout loss")
            losses.append(value)
        net.eval()
        mx.save_safetensors(str(out / (mode + "_readout.safetensors")),
                            {"a": net.a, "b": net.b, "pos": net.pos})
        print(mode, "train loss first/last", losses[0], losses[-1], flush=True)
        return net, losses

    stage("training readout adapters")
    nets, losses = {}, {}
    for mode in features:
        nets[mode], losses[mode] = fit(mode)
    features.clear()

    def speculative(prompt, cap, mode):
        t0 = time.perf_counter()
        cache = model.make_loop_cache(T)
        pending = argmax(prefill_prompt(prompt, cache))
        prefill = time.perf_counter()-t0
        def propose(pending, k):
            h = masked_features(cache, pending, mode, k)
            q = model._project_logits(nets[mode](h))
            return mx.argmax(q[0], axis=-1).tolist()

        def verify(ids):
            v = forward(ids, cache)
            return mx.argmax(v[0], axis=-1).tolist()

        emitted, stats = run_speculation(
            pending, cap, eos, K, propose, verify,
            lambda: snapshot_cache(cache), lambda snap: restore_cache(cache, snap),
            lambda ids: advance(ids, cache))
        return emitted, {"seconds": time.perf_counter()-t0, "prefill_seconds": prefill, **stats}

    def mtp(prompt, cap):
        from speculative import SpecDecodeStats, mtp_speculative_stream
        stats = SpecDecodeStats()
        t0 = time.perf_counter()
        tokens = [step.token for step in mtp_speculative_stream(
            model, prompt, max_tokens=cap, num_passes=T, eos_token_ids=tuple(eos),
            sampler=None, prefill_step_size=max(512, len(prompt)), stats_out=stats)]
        return tokens, {"seconds": time.perf_counter()-t0,
            "accepted": stats.accepted_tokens, "proposed": stats.drafted_tokens,
            "target_forwards_including_prefill": stats.target_forwards,
            "cache_flushes": stats.cache_flushes}

    arms = {"serial": serial, "deep": lambda p,c: speculative(p,c,"deep"),
            "shallow": lambda p,c: speculative(p,c,"shallow")}
    if a.mtp_weights:
        from mlx.utils import tree_flatten
        from speculative import attach_mtp, _strip_mtp_prefix
        mtp_path = Path(a.mtp_weights).expanduser().resolve()
        attach_mtp(model, model_dir=None, mtp_weights_path=mtp_path, freeze_pretrained=True)
        raw = mx.load(str(mtp_path))
        available = {_strip_mtp_prefix(k) or k for k in raw}
        required = {k for k, _ in tree_flatten(model.mtp.parameters())}
        if missing := required - available:
            raise ValueError("MTP checkpoint missing parameters: " + ", ".join(sorted(missing)))
        del raw
        model.eval()
        arms["mtp"] = mtp

    def digest(tokens):
        return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()

    # Persist immutable provenance and partial results after each completed
    # prompt. No pass/fail claims until every prompt and repeat is checked.
    stage("paired held-out evaluation")
    report = {"status": "running", **provenance, "teacher": train_stats,
              "training_windows": len(labels), "losses": losses,
              "cache_layout": layout, "runs": []}

    def save():
        tmp = out / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(out / "report.json")

    save()
    try:
        for r in rows:
            if r["split"] != "eval":
                continue
            prompt = encoded[r["id"]]
            for mode in ("deep", "shallow"):
                cache_guard(prompt, mode)
            canonical = None
            for repeat in range(a.repeats):
                results = {}
                order = list(arms)
                random.Random(a.seed+repeat).shuffle(order)
                for arm in order:
                    if hasattr(mx, "reset_peak_memory"):
                        mx.reset_peak_memory()
                    tokens, stats = arms[arm](prompt, a.eval_tokens)
                    peak = int(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else None
                    results[arm] = (tokens, {"arm": arm, "tokens": len(tokens),
                         "token_sha256": digest(tokens), "mlx_peak_bytes": peak, **stats})
                ref = results["serial"][0]
                if canonical is None:
                    canonical = ref
                for arm, (tokens, stats) in results.items():
                    mismatch = next((i for i,(x,y) in enumerate(zip(tokens,canonical)) if x!=y), None)
                    if mismatch is None and len(tokens)!=len(canonical):
                        mismatch = min(len(tokens),len(canonical))
                    report["runs"].append({"id": r["id"], "repeat": repeat,
                        "parity": tokens == ref and tokens == canonical,
                        "first_mismatch": mismatch, **stats})
                save()
                print("eval", r["id"], repeat, {k: round(v[1]["seconds"],2) for k,v in results.items()}, flush=True)
        summary = {}
        for arm in arms:
            rr = [v for v in report["runs"] if v["arm"]==arm]
            serials = {(v["id"],v["repeat"]):v for v in report["runs"] if v["arm"]=="serial"}
            summary[arm] = {"all_parity": all(v["parity"] for v in rr),
                "median_paired_speedup": statistics.median(
                    serials[v["id"],v["repeat"]]["seconds"]/v["seconds"] for v in rr),
                "aggregate_tokens_per_second": sum(v["tokens"] for v in rr)/sum(v["seconds"] for v in rr)}
            if arm != "serial":
                proposed = sum(v.get("proposed",0) for v in rr)
                summary[arm]["acceptance"] = sum(v.get("accepted",0) for v in rr)/max(1,proposed)
        report["summary"] = summary
        report["floodgates_parity"] = summary["serial"]["all_parity"] and all(
            summary[m]["all_parity"] for m in ("deep", "shallow"))
        report["status"] = "complete" if all(v["all_parity"] for v in summary.values()) else "parity_failed"
    except BaseException as e:
        report["status"] = "failed"
        report["error"] = repr(e)
        stage("evaluation failed")
        save()
        raise
    save()
    stage(report["status"])
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
