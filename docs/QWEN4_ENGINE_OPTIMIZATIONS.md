# Qwen 4 (`qwen4_moe` / `qwen4_exp`) High-Throughput Training & `vLLM` Evaluation Playbook

This document captures the concrete kernel, memory, tokenization, and orchestration optimizations required to train and evaluate **Looped `Qwen4-35B-A3B`** (`Qwen/Qwen4-35B-A3B-FP8`, `40L`, `256` experts, `3.8B` active) and **Looped `Qwen3.8-Flash-Next`** (`Qwen/Qwen3.8-Flash-Next-FP8`, `48L`, `512` experts, `~6B` active) at full Hopper (`H100` / `H200`) and Blackwell (`B200` / `RTX PRO 6000` / `DGX Spark`) speed.

---

## 1. TL;DR — Recommended `vLLM` Launch & Python `LLM(...)` Configuration

### CLI (`vllm serve`)

```bash
# Qwen4-35B-A3B-FP8 on 1x 80GB/94GB H100 (or Qwen3.8-Flash-Next-FP8 on 1x H200 / NVFP4 on 1x 80GB):
VLLM_LOOPED_CKPT=/path/to/ckpt_best_alesha_v3.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
VLLM_LOOPED_CD_OMEGA=0.20 \
VLLM_LOOPED_CD_REF=first \
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --hf-overrides '{"architectures": ["LoopedQwen4MoeForCausalLM"]}' \
  --tokenizer-mode qwen4 \
  --engram-config '{"cpu_offload": true}' \
  --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --additional-config '{"gdn_prefill_backend": "triton"}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization 0.93 \
  --max-num-seqs 104 \
  --max-num-batched-tokens 16384 \
  --max-model-len 36864 \
  --no-enable-prefix-caching
```

> **Native Qwen4 renderer & SM80 note (contributed by `@mercant1982`):** Pass `--tokenizer-mode qwen4` explicitly for `LoopedQwen4MoeForCausalLM` so vLLM selects the native segment-based Qwen4 chat renderer instead of the generic HF Jinja renderer (retain the HF renderer for older `Qwen3.8-Flash-Next` checkpoints). On SM80 GPUs (A100 / CMP 170HX), use BF16 indexer KV instead of the Hopper FP8 indexer example above.

### Offline Python `vLLM` Benchmark Harness (`LLM(...)`)

```python
llm = LLM(
    model="Qwen/Qwen4-35B-A3B-FP8",
    trust_remote_code=True,
    dtype="auto",
    max_model_len=36864,
    gpu_memory_utilization=0.93,
    # 104 on >=90 GB H100 NVL, 80 on 80 GB H100, 128 on 141 GB H200:
    max_num_seqs=104,
    max_num_batched_tokens=16384,
    enable_prefix_caching=False,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
    },
    hf_overrides={"architectures": ["LoopedQwen4MoeForCausalLM"]},
    engram_config={"cpu_offload": True},
    attention_config={"indexer_kv_dtype": "fp8"},
    additional_config={"gdn_prefill_backend": "triton"},
    worker_extension_cls="vllm_looped_qwen38.worker_ext.LoopedWorkerExtension",
)
```

---

## 2. The Eight Core Optimizations (and Why Each Matters)

### 2.1 Pinned-Host UVA Triton PLE Offload (`--engram-config '{"cpu_offload": true}'`)
- **Problem:** `Qwen4-35B-A3B-FP8` carries a `20.5 GB` FP8 3-gram Per-Layer Embedding (`PLE`) table at `layers[1]` (`51.2 GB` on `Qwen3.8-Flash-Next-FP8`). Keeping it in GPU HBM (`Qwen4ExpPLEDeviceEmbedding`) consumes `25%–36%` of an `80 GB / 94 GB H100` before allocating a single KV-cache block.
- **Fix:** Passing `engram_config={"cpu_offload": True}` activates `vllm/vllm-openai:qwen4`'s `Qwen4ExpPLEPinnedHostEmbedding`:
  1. Pins the FP8 N-gram table in host RAM (`minMemoryInGb >= 96` on cloud pods) and binds a Unified Virtual Addressing (`UVA`) pointer.
  2. Launches `_lookup_ple_embedding_from_pinned_kernel` (a pure GPU Triton UVA gather with **zero CPU synchronization**) on an auxiliary CUDA stream during `layers[0]` (`_start_layer_ple_prefetch`), hiding the tiny PCIe Gen5 gather (`<160 KB` per step) completely behind Layer 0's GDN + MoE compute.
  3. Frees **`+20.5 GB` (`35B`) / `+51.2 GB` (`Flash-Next`) of GPU HBM** while remaining **100% compatible with `FULL_DECODE_ONLY` CUDA Graphs**.
- **Custom-Architecture Plugin Trap (`_NGRAM_LAYER_FIELDS` & `MODELS_CONFIG_MAP`):**
  - When overriding `--hf-overrides '{"architectures": ["LoopedQwen4MoeForCausalLM"]}'` (or `LoopedQwen4ExpForCausalLM`), `vLLM`'s `VllmConfig` Pydantic validator checks `vllm.config.engram._NGRAM_LAYER_FIELDS` for the overridden architecture string and raises `ValidationError: EngramConfig requires a model with supported Engram embeddings and non-empty n-gram layer ids` unless the out-of-tree plugin registers its architecture name in **both** `vllm.config.engram._NGRAM_LAYER_FIELDS` (`"ple_layer_ids"`) and `vllm.model_executor.models.config.MODELS_CONFIG_MAP` during `register()` (`_register_qwen4_vllm_config_maps()` in `vllm_looped_qwen38/__init__.py` & `vllm_looped_qwen4_exp/__init__.py`).
  - Always catch `(TypeError, ValueError)` (since `pydantic.ValidationError` subclasses `ValueError`, not `TypeError`) if probing `engram_config` across `vLLM` versions.

### 2.2 Single-Wave High-Concurrency Batching (`max_num_seqs = 80..128` + FP8 Indexer KV)
- **Problem:** `Qwen4-35B-A3B` has `256` routed experts (`top_k=8`) and only **`10` QSA attention layers** (`1` in `4`, `num_key_value_heads=2`, `head_dim=256`). With `--attention-config '{"indexer_kv_dtype": "fp8"}'`, KV cache costs only **`~12 KB/token` at `T=1` (`~20 KB/token` at `T=3`)**. Leaving `max_num_seqs` at `16–28`:
  1. Splits `LiveCodeBench v6` (`n=60`), `Agentic State Planner` (`n=80`), `LCBv6 all33` (`n=33`), and `AIME` (`n=30`) into **2–5 sequential waves**, multiplying wall-clock latency by the slowest `32k`-token straggler in *each* wave.
  2. Starves `256`-expert FP8 Grouped GEMM (`16 * 8 / 256 = 0.5 tokens/expert`).
- **Fix:** With `+20.5 GB` freed by UVA PLE offload, an `80 GB–94 GB H100` holds **`36–50 GB` of KV cache (`~2.0M–2.5M` tokens)**. Setting `max_num_seqs = 80` (`80 GB H100`), `104` (`94 GB H100 NVL`), or `128` (`141 GB H200`) with `max_num_batched_tokens = 16384` decodes entire `30`–`80`-problem reasoning suites in **one single concurrent wave** (`~3×` faster wall-clock and `3×` higher expert GEMM arithmetic intensity).

### 2.3 Whole-Model Decode CUDA Graphs (`mode=0` + `FULL_DECODE_ONLY`) & Zero-Restart Hot-Swaps
- **Problem:** Default `vLLM` V1 `PIECEWISE` `torch.compile` (`mode=3`) traces `72–80` unrolled hybrid layers slowly (`6–10 min` startup) and inserts graph breaks around recurrent pass boundaries. Conversely, `--enforce-eager` drops `3.8B`-active MoE decode throughput by `3×–5×` due to host kernel-launch overhead across `4`-stream Hyper-Connections.
- **Fix:** `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}` skips Dynamo tracing (`<8s` capture) while capturing **the entire `40L`/`56L`/`72L` decode step — including all recurrent passes, `HCWorkspaceEntry`, `HCCrossPassMixers`, and `LoopCD-Hidden` — into a single whole-model CUDA Graph**, while still dispatching NVIDIA's native C++/CuTe-DSL/Triton custom ops (`hc_down_silu`, `SkinnyGemm`, FlashInfer FP8 QSA, Triton GDN, CUTLASS FP8 MoE).
- **Mandatory Plugin Invariants for CUDA-Graph Safety:**
  1. **Zero `.item()` / host syncs inside `forward`:** Use tensorized boundary masks (`loop_guards.py`) and persistent scalar GPU buffers (`cd_omega_buf`, `cd_thinking_buf`).
  2. **Pointer-invariant `reload_loop_adapters` & Fused 2-Kernel `addmm` LoRA (`SlicedLoRALinear`):** Multi-slice and partial-slice projections (`qkv_proj`, `in_proj_qkvz`, `in_proj_ba`, `gate_up_proj`) pre-pack fixed-address rank-concatenated / block-diagonal `(_fused_a_t, _fused_b_t)` buffers so `forward` executes in 2 `BF16` Tensor-Core GEMMs (`torch.mm` + `torch.addmm`, `0` `.clone()` copies, collapsing `7–13 -> 2` kernels per wrapper; **`3.27×` lower LoRA overhead at `B=1` and `2.00×` lower at `B=64`** across 40 `T=3` layer-passes). `reload_loop_adapters` / `update_slices_` mutates both slice and fused buffers in-place (`.copy_()` / `.zero_()`) so `data_ptr()` never changes across **`~0.2s` zero-restart hot-swaps**.
  3. **Calibrated FP8 KV-scale propagation:** Copy calibrated `_k_scale` / `_v_scale` from base QSA layers onto extra-pass QSA shells (`propagate_loop_pass_kv_scales`) during `load_weights`.

### 2.4 Preserving Hopper/Blackwell CuTe-DSL Delayed-HC Fusion Across Looped Passes
- **Problem:** In `vllm/vllm-openai:qwen4`, `Qwen4ExpDecoderLayer` returns uncombined `(hidden_states, block_output, injection)` so the *next* layer's `attn_hyper_connection.combine_and_mix` can fuse the residual combine + RMSNorm + low-rank down-projection + SiLU into a single Hopper/Blackwell **CuTe-DSL** kernel (`hc_down_silu` + `hc_up_gate_mix_small_m`). Naively materializing `mlp_hyper_connection.combine(...)` and calling an identity `CrossPassMixer` after every layer in extra passes `p >= 1` breaks delayed-HC fusion on all `16` core layers.
- **Fix:** When using macro-block QSA boundary mixers (`[15, 19, 23, 27]` on `40L` `Qwen4-35B-A3B` or `[19, 23, 27, 31]` on `48L` `Flash-Next`), `HCPreFoldedCrossPassMixer` records `has_mixer_slot = False` on the `12` non-mixer GDN layers. `LoopedQwen4MoeModel.forward` keeps `(bo, inj)` deferred across all `3` GDN layers of every macro-block, materializing `combine` and running `pass_mixers[i]` **only** at the `4` active QSA boundaries — **eliminating `75%` of extra-pass HC/mixer kernel launches** with bit-exact parity.

### 2.5 Native Triton `GatedDeltaNet` Prefill & The `fla-core` Split-Wheel Trap (SFT)
- **In `vLLM`:** Always pass `additional_config={"gdn_prefill_backend": "triton"}`.
- **In PyTorch SFT (`Qwen4ExpTextModel`):** `75%` of all decoder layers (`30/40` on `35B`, `36/48` on `Flash-Next`) are `GatedDeltaNet` (`linear_attention`). Starting in `flash-linear-attention >= 0.4`, the top-level `flash-linear-attention` wheel is a **metadata-only wrapper** whose actual `fla` Triton kernels live in **`fla-core`**.
  - **Trap:** Running `uv pip install --no-deps flash-linear-attention` (to protect `vLLM`'s custom PyTorch wheel) installs `0` kernel files, causing `transformers` (`@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")`) to silently fall back to an uncompiled PyTorch chunk loop.
  - **Fix:** Always install **both** wheels together and verify `torch_chunk_gated_delta_rule` at startup:
    ```bash
    uv pip install --python /opt/vllm/bin/python --no-deps --reinstall "fla-core" "flash-linear-attention" einops
    ```

### 2.6 Zero-Daemon `vllm/vllm-openai:qwen4` OCI Layer Overlay (Cloud Pods Without Docker)
- Standard cloud GPU containers (RunPod, Vast, Slurm) do not allow nested `docker pull` daemons, and public PyPI `vllm` wheels lag behind bleeding-edge `qwen4_moe` / CUDA 13.2 Hopper/Blackwell kernels.
- `scripts/runpod_qwen4_35b_smart.py` creates a clean `uv venv /opt/vllm --python 3.14` (`~2s`) and streams the `dist-packages` and `cuda_lib64` layers directly from `docker.io/vllm/vllm-openai:qwen4` over HTTPS (`~3.5 min` on `10 Gbps` links), symlinking the host NVIDIA driver's `libcuda.so.1` (`driver >= 580`).

### 2.7 Exact `Qwen4Tokenizer` & `Qwen4ChatEncoder` (`encoding_qwen4.py`) Protocol
Four `Qwen4` tokenization rules are enforced in `qwen4_chat_utils.py` and `scripts/build_qwen4_anchor_rows.py`:
1. **Allowed Reasoning Efforts:** `Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")`. Passing `"medium"` raises `ValueError` (map `"medium" -> "high"`), and passing `enable_thinking=False` with a non-`"off"` effort raises `ValueError: conflict thinking settings`.
2. **`BatchEncoding` Return Type:** `Qwen4Tokenizer.apply_chat_template(..., tokenize=True)` returns a `BatchEncoding` dict (`{"input_ids": [...]}`), not a bare `list[int]`. Always unpack `res["input_ids"]`.
3. **Preserving `</think>` During `vLLM` Decode:** `<think>` (`248068`) and `</think>` (`248069`) are registered in `all_special_ids` on `Qwen4Tokenizer`. Default `SamplingParams(skip_special_tokens=True)` **strips `</think>` from `output.text`**, breaking downstream answer/code extractors! Always pass `SamplingParams(..., skip_special_tokens=False)` and decode `output.token_ids` with `skip_special_tokens=False` (`decode_tokens_keep_think`).
4. **Tight `<think>` SFT Boundaries (`0` Padding Newlines):** Unlike `Qwen3`, `Qwen4ChatEncoder._render_assistant` uses tight `<think>{reasoning.strip()}</think>{content.strip()}<|im_end|>` (and `<think></think>{content.strip()}<|im_end|>` when `effort="off"`). Always tokenize SFT traces through `Qwen4ChatEncoder.render_tokens_and_labels` and enforce symmetric `finish_reason == "stop"` grading (`Issue #3 A6`).

### 2.8 Boundary-12/16 HBM Anchor Caching + 3-Way Parallel Worker Sharding
1. **Boundary Anchor Pre-Cache (`produce_fp8_anchors.py`):** Runs frozen `embed + L0..11 + 20.5 GiB FP8 PLE` once in HBM at **`~5,900 tok/s`** (`<7 min` for `1,600` traces / `2.31M` tokens), writes SHA-256-verified `[L, 4*D]` BF16 anchors to NVMe, and unloads Prelude + PLE before SFT (`saving ~31 GB` VRAM on `35B` / `~96 GB` on `Flash-Next`).
2. **Sequential `64 MB` `os.pread` + `POSIX_FADV_DONTNEED` (`anchor_store.py`):** Streams safetensors shards sequentially without `mmap` page-fault storms and immediately evicts Linux page cache so container cgroup memory limits never trigger silent `SIGKILL` OOMs.
3. **Zero-Idle 3-Way Eval Sharding (`runpod_qwen4_35b_smart.py --wait-for-hf-ckpt`):**
   - **Shard W1 (`T=1`):** Scores `stock_t1` **immediately in parallel** while SFT is still training, then auto-pulls `ckpt_best_alesha_v3.safetensors` from Hugging Face and hot-swaps to `v41_d1_lora` (`VLLM_LOOPED_CONTROL_T1=1`) with zero model reload.
   - **Shard W2 (`T=2`):** Scores `v41_t2` + `v41_t2_cd020` in one `56L` worker session.
   - **Shard W3 (`T=3`, reusing the SFT pod):** Immediately transitions from Stage 3 Hibana sidecar export (`check_loop_sidecar.py`) into `v41_t3` + `v41_t3_cd015` (`72L`), cutting total end-to-end wall-clock time by **`~3×`** at the exact same GPU-hour cost.
