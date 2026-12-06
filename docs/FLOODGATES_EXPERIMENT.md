# Floodgates-style experiment: LoopedQwen3.8-27B

Status: initial isolated implementation; full-model acceptance and throughput **not yet measured**. Reference: [Suleymanzade et al., arXiv:2611.33896v1](https://arxiv.org/abs/2611.33896), especially Sections 3–4. This is original experimental code, not a port of their Apache-2.0 repository.

## Hypothesis and scope

A single shallow pass over a known pending token and K masked slots can predict a contiguous continuation more economically when it borrows the verifier's final recurrent-pass prefix state. Qwen repeats only 16/64 layers, so at T=3 the shallow pass still executes 64 vs 96 layer visits; speedup is not assured. The paper's smaller, largely recurrent transformers are not a throughput proxy for Qwen's hybrid attention/GDN, low-bit Metal implementation or existing LoopMTP.

Phase 0 deliberately freezes the complete backbone and verifier. The fixed mask embedding (default vocabulary id 0) and rank-r residual readout with learned slot offsets are a cheap **Floodgates-inspired probe**, not the paper's learned mask and in-block LoRA. It measures whether the current hidden features and cache conditioning carry useful predictive information. A negative result does not rule out full Floodgates. No changes to production mlx-serve, vLLM, normal MLX generation, existing adapters or model weights.

## Run

Use the existing LoopedQwen MLX environment on a Mac with enough RAM for the local model and verifier cache. Python 3.11+; use the repo's pinned-compatible MLX/MLX-LM dependencies. No cloud resources or downloads are started by this experiment. Supply existing local checkpoint and model paths; adapter JSON with matching filename is mandatory. The output path must be new. A short smoke run uses deliberately small synthetic prompts, not a quality benchmark.

```bash
git fetch origin
git switch -c local-floodgates --track origin/experiments/floodgates-probe
python floodgates_protocol.py
python -m py_compile scripts/floodgates_experiment.py
python scripts/floodgates_experiment.py \
  --model /path/to/local/Qwen3.8-27B-4bit \
  --checkpoint /path/to/v3.1/ckpt_200.safetensors \
  --mtp-weights /path/to/model-mtp.safetensors \
  --data experiments/floodgates_smoke.jsonl \
  --out runs/floodgates_smoke_t3_k4 \
  --passes 3 --omega 0.15 --block 4 --rank 32 \
  --train-tokens 128 --eval-tokens 128 --windows 8 --steps 100 --repeats 2
```

Omit `--mtp-weights` only for bring-up; a speed claim requires the existing MTP control. Use a distinct output path for each block size (4, 8, 12), depth (2, 3, 4), precision and rank. Do not change multiple axes in the first comparison. Use the workstation's normal GPU scheduling/locking convention; run arms on the same idle machine. Keep the first run short. The script deliberately does not provision paid hardware, acquire unknown workstation locks, or start a server.

A custom JSONL file uses one object per line: `{"id":"train-01","split":"train","prompt":"..."}` or `split:"eval"`. Both splits are required. IDs, normalized text and tokenized prompts must be unique; semantic duplicates still require human corpus review. For a serious follow-up use separate training prompts from the kernel corpus and held-out tasks, with code/think/direct stratification. Never use benchmark holdout solutions for training.

## Architecture and correctness invariants

1. Full-depth teacher generates greedy continuations for train prompts only. Select deterministic anchor positions within each continuation. For each position t, prefill x[:t] at T; masked slots are [x[t], mask repeated K]. Targets are x[t+1:t+K+1], so there is no answer token in the masked input.
2. Both arms run exactly one base pass with frozen recurrent/coda LoRA off. Same prelude and deep coda cache, same fixed mask, same teacher positions, same seeds and independent rank-r residual readouts. The only cache distinction is first- vs last-core-pass slots. This isolates *core* cache conditioning, not the entire architecture's deep-context effect.
3. Borrow selected verifier cache slots transactionally using existing snapshot/restore utilities; force MLX evaluation before restoring; restore LoRA activity/horizon flags even on errors. Restrict cache types to the audited hybrid ArraysCache/KVCache layout. Single request only. Before feature collection and each held-out prompt, discard a mask draft and demand exact same-shape full-logit parity on a subsequent true-token forward.
4. Train only readout A, B and position offsets against next-K targets using exponentially decaying position weights and the frozen original vocabulary head. Avoid backprop through the 27B backbone or GDN cache. The readouts are independent safetensors files and never overwrite the verifier.
5. The verifier cache contains committed prefix **excluding** the last emitted pending token. Verify [pending, draft...] at original T, ordinary LoopCD, per-pass caches. Commit only a consecutive prefix matching target argmax; emit first target correction or all-match bonus. At rejection restore every target pass and replay pending plus accepted drafts; never replay masks or rejected suffix. EOS/budget terminate immediately; private cache is discarded. No sampling claims or production integration.
6. The serial/MTP/deep/shallow controls use identical tokenized prompts, verifier depth, LoopCD and cap. Each held-out repeat is checked against serial and the first serial run, with timing order shuffled deterministically. Any token divergence makes the run fail (nonzero exit); report records first mismatch position. Floating-point block/serial differences are possible and are not automatically considered harmless.
7. Explicit MTP weights use the actual `mtp_weights_path` API; reject missing parameter keys instead of silently benchmarking a partly random head. Missing MTP file is an error. The experiment is greedy only; no hard think cap or dynamic pass count.

## Measurements and decision criteria

`run_config.json` records settings, resolved model/checkpoint paths, adapter/data/metadata/MTP digests and MLX versions. A model config hash is not a complete model-weight fingerprint; record the exact model revision/quantization separately. `stage.txt` records the current/last phase (a failed early run may have no report). `report.json` is written atomically at evaluation start and after each paired repeat; includes teacher length/window counts, training loss curves, per-prompt token sequence SHA256, parity, first mismatch, total wall time including prefill, per-position proposed/accepted counts, replay calls, and MLX allocator peak bytes where available. The latter is not whole-process RAM. Aggregate throughput includes EOS and prefill. Readout fitting and feature collection are excluded from inference timing, but not from project cost.

* Gate 0: CPU tests plus real-model cache guard and 100% token parity at the chosen depth/quantization. If failing, debug before interpreting speed.
* Gate 1: establish useful contiguous acceptance and actual wall-clock gains versus serial; report deep vs shallow to assess prefix-cache contribution. Initial directional threshold: >=1.2x median paired speedup over serial on a broader corpus with no parity failures; not a statistical claim. Then compare against MTP using identical prompts, repeats and verifier. A win over serial alone is insufficient for deployment.
* Gate 2: broaden to held-out coding/reasoning/kernel tasks and at least three runs on each precision, prompt/decode-length strata, more than one device. Report paired variability and peak memory; measure time per correct task on the existing task graders.
* Gate 3: if useful, replace the fixed mask/readout with learned mask and drafting-only in-block LoRA at ranks 16/32/64 (faithful adaptation), then consider deferred commit to eliminate rejection replay, and integrate with mlx-serve only after parity. If initial readout underperforms, inspect acceptance by slot and measure a small in-block LoRA arm before abandoning the paper.

No claim of a measured LoopedQwen speedup is justified until Gate 1 runs on hardware.

## Adversarial review (design and implementation)

| Failure mode | Mitigation / disposition |
|---|---|
| Future-token leakage / incorrect slot shift | Only prefix before pending is cached; actual future tokens used only as labels. Split uniqueness checks; external semantic dedup remains required. |
| Cache aliasing / GDN non-trimmability | Strict slot count/type/no-alias guard; restore all target slots on rejection; replay accepted prefix. CPU stateful oracle tests plus exact real-model logit guard. |
| MLX lazy evaluation after cache restoration | Explicit evaluation of masked features and verifier logits before restoring; failure aborts private request. |
| Drafting changes verifier LoRA flags | Save and restore all activity and horizon fields in finally; no verifier weight update. |
| EOS or token cap / all match / first or late mismatch | Shared tested protocol; no speculative token emitted after stopping. |
| Rounding differences or nondeterministic serial | Strict token sequence parity across every arm and repeat, no speed claim if divergence. |
| Misleading MTP benchmark | Correct loader argument and missing-key validation; matched prefill, caps and verifier settings; require MTP control before deployment claim. |
| Heavy rejection cost | Replay is counted/timed, not hidden; conservative correctness-first implementation may underestimate optimized performance. |
| Weak drafter / unfair test of paper | Explicitly a frozen-readout probe; full learned-mask/in-block-LoRA is a separate gated phase. Fixed mask choice, short data, model revision, depth, quantization, LoopCD and block size must be recorded. |
| Out-of-memory / unintended cloud costs | Local-only paths, bounded windows/tokens, small default batch, new output dir; no cloud calls. |
| Runtime and dependency drift | Real MLX runner not yet executed; validate quantized LM-head input VJP, Qwen cache semantics, MTP key layout, and memory on the target Mac. |

CPU verification performed in Linux: six unit test groups, 768 exhaustive one-block stateful oracle cases, 540 complete generation cases with random/perfect/reject drafters, cache-layout checks, stop/budget checks and rollback on verification exception. These prove the model-independent protocol, not MLX cache internals. The exact tested protocol blob is `31162175efa14b8738b05725bef84a3881d5e379`. The final real-model integration must be tested separately. No independent reviewer or GPU execution was available in the authoring environment.
