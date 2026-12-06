"""Self-contained MLX implementation of ``Qwen/Qwen3.8-Flash-Next`` (``qwen4_exp``).

Implements the exact ``Qwen4ExpForConditionalGeneration`` text trunk and native
``Qwen4ExpMTP`` head without depending on private ``mtplx`` runtime state, while
preserving 100% weight-key and numerical parity across:
  * **4-stream Hyper-Connections (``GatedResidual``):** ``GroupedRMSNorm`` fused
    via ``mx.fast.rms_norm`` (no ``bf16 -> fp32`` dtype promotion under ``fp32``
    master weights), low-rank ``silu``->``sigmoid`` read mix, and ``2*sigmoid``
    per-stream write injection.
  * **Hybrid 3:1 ``GatedDeltaNet`` + ``QSA`` (Qwen Sparse Attention):**
    ``SigmoidRMSNormGated`` output norm, exact FLA ``l2norm`` (``sum(x^2)+1e-6``),
    module-qualified ``gd.gated_delta_update`` dispatch (compatible with chunked
    log-space WY training scans), and both stateful ``QSACache`` (with
    ``pos_offset`` support for ``pos = 1..S`` MTP RoPE) and pure-functional
    stateless ``cache=None`` QSA (supporting ``B >= 1`` and ``mx.checkpoint``).
  * **Autograd-safe ``SparseMoeBlock``:** explicit ``mx.stop_gradient`` on
    ``argpartition`` top-k expert indices before ``take_along_axis`` and
    ``SwitchGLU`` so MLX ``0.32.2`` differentiates cleanly through ``scores`` and
    ``x`` without triggering ``GatherAxis::vjp`` / ``Gather::vjp`` index errors.
  * **Hashed N-gram ``PLELayer`` (``ple_layer_ids = [2]``):** exact SplitMix64 +
    prime-table hashing with EOS-reset shifts, dilated depthwise conv, and
    in-memory or lazy SSD-mmapped ``ngram-table.safetensors`` sidecar support.
"""

from __future__ import annotations

import copy
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.gated_delta as gd
import numpy as np
from mlx.utils import tree_flatten
try:
    from mlx_lm.models.activations import swiglu
except ImportError:
    def swiglu(gate: mx.array, x: mx.array) -> mx.array:
        return nn.silu(gate) * x
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear

_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_MASK64 = (1 << 64) - 1

ZERO_CENTERED_NORM_SUFFIXES: Tuple[str, ...] = (
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


def needs_zero_centered_norm_shift(
    name: str,
    w: mx.array,
    *,
    norm_convention: Optional[str] = None,
) -> bool:
    """Detect zero-centered ``(1 + w)`` HF RMSNorm weights per tensor.

    Honors explicit ``qwen4_norm_convention`` (``"folded"`` vs ``"delta"``) when
    supplied, handles all-zero freshly initialized HF norms (``w == 0`` -> ``True``),
    and avoids double-shifting 1-centered ``mtplx`` / ``mlx-serve`` norms (including
    split-brain ``mtp.safetensors`` files where ``hc_norm`` is 1-centered while
    ``pre_fc_norm_*`` is 0-centered). Never touches ``linear_attn.norm.weight``.
    """
    if w.ndim != 1 or not any(name.endswith(s) for s in ZERO_CENTERED_NORM_SUFFIXES):
        return False
    if norm_convention == "folded":
        return False
    if norm_convention == "delta":
        return True
    wf = w.astype(mx.float32)
    mean_v = float(wf.mean().item())
    max_v = float(wf.max().item())
    return bool(abs(mean_v) < 0.35 and max_v < 0.75)


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "qwen4_exp_text"
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    layer_types: Optional[List[str]] = None
    full_attention_interval: int = 4

    # GatedDeltaNet
    linear_num_value_heads: int = 48
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1

    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 320

    # QSA indexer
    indexer_n_heads: Optional[int] = 4
    indexer_kv_heads: Optional[int] = 1
    indexer_head_dim: Optional[int] = 128
    indexer_budget: Optional[int] = 2048
    indexer_compress_ratio: Optional[int] = 4

    # PLE / N-gram embedding
    ple_layer_ids: Optional[List[int]] = None  # 1-indexed per HF config
    ple_embed_dim: Optional[int] = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: Union[int, List[int], None] = 248044
    ngram_sidecar: bool = False

    # MTP overrides
    mtp: Optional[Dict[str, Any]] = None
    mtp_num_hidden_layers: int = 1
    mtp_num_experts: Optional[int] = None
    mtp_num_experts_per_tok: Optional[int] = None

    # RoPE
    rope_parameters: Optional[Dict[str, Any]] = None
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    mrope_section: Optional[List[int]] = None
    mrope_interleaved: bool = False

    def __post_init__(self):
        if self.rope_parameters:
            self.partial_rotary_factor = float(
                self.rope_parameters.get("partial_rotary_factor", self.partial_rotary_factor)
            )
            self.rope_theta = float(self.rope_parameters.get("rope_theta", self.rope_theta))
            sec = self.rope_parameters.get("mrope_section")
            if isinstance(sec, (list, tuple)) and sec:
                self.mrope_section = [int(x) for x in sec]
            self.mrope_interleaved = bool(
                self.rope_parameters.get("mrope_interleaved", self.mrope_interleaved)
            )
        if isinstance(self.mtp, dict):
            if self.mtp_num_experts is None and self.mtp.get("num_experts"):
                self.mtp_num_experts = int(self.mtp["num_experts"])
            if self.mtp_num_experts_per_tok is None and self.mtp.get("num_experts_per_tok"):
                self.mtp_num_experts_per_tok = int(self.mtp["num_experts_per_tok"])
        if self.layer_types is None:
            self.layer_types = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        self.ple_layer_ids = sorted(set(self.ple_layer_ids or []))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def eos_id(self) -> int:
        eos = self.eos_token_id
        if isinstance(eos, list):
            return int(eos[0])
        return int(eos if eos is not None else 0)


def _rope_inv_freq_and_scaling(args: TextArgs) -> Tuple[mx.array, float]:
    rotary_dim = int(args.rotary_dim)
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be positive even, got {rotary_dim}")
    params = args.rope_parameters or {}
    rope_type = str(params.get("rope_type") or "default").strip().lower()
    base = float(params.get("rope_theta", args.rope_theta))
    pos = mx.arange(0, rotary_dim, 2, dtype=mx.float32)
    pos_freq = base ** (pos / rotary_dim)
    if rope_type == "default":
        return 1.0 / pos_freq, 1.0
    if rope_type != "yarn":
        raise ValueError(f"Unsupported rope_type {rope_type!r}")

    factor = float(params["factor"])
    orig_max = int(params["original_max_position_embeddings"])

    def _mscale(scale: float, mult: float = 1.0) -> float:
        return 1.0 if scale <= 1.0 else (0.1 * mult * math.log(scale) + 1.0)

    attn_scale = params.get("attention_factor")
    if attn_scale is None:
        ms = params.get("mscale")
        ms_all = params.get("mscale_all_dim")
        if ms and ms_all:
            attn_scale = _mscale(factor, float(ms)) / _mscale(factor, float(ms_all))
        else:
            attn_scale = _mscale(factor)
    else:
        attn_scale = float(attn_scale)

    beta_fast = float(params.get("beta_fast") or 32.0)
    beta_slow = float(params.get("beta_slow") or 1.0)

    def _corr_dim(rot: float) -> float:
        return rotary_dim * math.log(orig_max / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))

    low = _corr_dim(beta_fast)
    high = _corr_dim(beta_slow)
    if bool(params.get("truncate", True)):
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0.0)
    high = min(high, float(rotary_dim - 1))
    if low == high:
        high += 0.001

    ramp = mx.clip((mx.arange(rotary_dim // 2, dtype=mx.float32) - low) / (high - low), 0.0, 1.0)
    inv_extrap = 1.0 / pos_freq
    inv_interp = inv_extrap / factor
    extrap_f = 1.0 - ramp
    inv_freq = inv_interp * (1.0 - extrap_f) + inv_extrap * extrap_f
    return inv_freq.astype(mx.float32), float(attn_scale)


def _rope_cos_sin(
    positions: mx.array, inv_freq: mx.array, attention_scaling: float = 1.0
) -> Tuple[mx.array, mx.array]:
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    emb = mx.concatenate([angles, angles], axis=-1)
    cos = mx.cos(emb)
    sin = mx.sin(emb)
    if attention_scaling != 1.0:
        s = mx.array(attention_scaling, dtype=mx.float32)
        cos = cos * s
        sin = sin * s
    return cos, sin


def _apply_partial_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply partial RoPE to ``x[..., S, H, D]`` given ``cos, sin`` of ``[S, rot]``."""
    rot = int(cos.shape[-1])
    x_rope = x[..., :rot]
    x_pass = x[..., rot:]
    half = rot // 2
    x1 = x_rope[..., :half]
    x2 = x_rope[..., half:]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    c = cos[:, None, :]
    s = sin[:, None, :]
    out_rope = (x_rope.astype(mx.float32) * c + rotated.astype(mx.float32) * s).astype(x.dtype)
    if x_pass.shape[-1] == 0:
        return out_rope
    return mx.concatenate([out_rope, x_pass], axis=-1)


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm over ``dims = hc_count * group_size``.

    Passes reshaped ``weight`` directly into ``mx.fast.rms_norm`` so ``bf16``
    activations are never promoted to ``fp32`` when ``self.weight`` is kept in
    ``fp32`` during AdamW training, while preserving MLX's fused ``RMSNorm::vjp``.
    """

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6):
        super().__init__()
        if dims % group_size:
            raise ValueError(f"dims ({dims}) not divisible by group_size ({group_size})")
        self.weight = mx.ones((dims,))
        self.group_size = int(group_size)
        self.eps = float(eps)

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        grouped = x.reshape(*shape[:-1], -1, self.group_size)
        normed = mx.fast.rms_norm(grouped, None, self.eps)
        w = self.weight if self.weight.dtype == x.dtype else self.weight.astype(x.dtype)
        return normed.reshape(shape) * w


class SigmoidRMSNormGated(nn.Module):
    """GDN output norm with ``sigmoid`` gate (stored 1-centered in HF checkpoints)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()

        self.weight = mx.ones((hidden_size,))
        self.eps = float(eps)

    def __call__(self, hidden_states: mx.array, gate: Optional[mx.array] = None) -> mx.array:
        x = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is None:
            return x.astype(hidden_states.dtype)
        g = mx.sigmoid(gate.astype(mx.float32))
        return (g * x.astype(mx.float32)).astype(hidden_states.dtype)


class GatedDeltaNet(nn.Module):
    """Qwen4-Exp GatedDeltaNet with ``SigmoidRMSNormGated`` and exact FLA ``l2norm``."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_v_heads = args.linear_num_value_heads
        self.num_k_heads = args.linear_num_key_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_v_heads ({self.num_v_heads}) not divisible by num_k_heads ({self.num_k_heads})"
            )
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.layer_norm_epsilon = args.rms_norm_eps
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.dt_bias = mx.ones((self.num_v_heads,))
        a_init = mx.random.uniform(low=0.1, high=16.0, shape=(self.num_v_heads,))
        self.A_log = mx.log(a_init).astype(mx.float32)

        if getattr(args, "output_gate_type", "sigmoid") == "sigmoid":
            self.norm = SigmoidRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        else:
            from mlx_lm.models.qwen3_next import Qwen3NextRMSNormGated

            self.norm = Qwen3NextRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    @staticmethod
    def _l2norm(x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)).astype(x.dtype)

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        fused_in = getattr(self, "in_proj_fused", None)
        if fused_in is not None:
            qkv, z, b, a = fused_in(inputs)
            z = z.reshape(B, S, self.num_v_heads, self.head_v_dim)
        else:
            qkv = self.in_proj_qkv(inputs)
            z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
            b = self.in_proj_b(inputs)
            a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)

        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if getattr(cache, "lengths", None) is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        state = cache[1] if cache is not None else None
        inv_scale = k.shape[-1] ** -0.5
        q = inv_scale * self._l2norm(q)
        k = self._l2norm(k)

        use_kernel = bool(
            not self.training and mx.default_device() == mx.gpu and mx.metal.is_available()
        )
        out, state = gd.gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            mask,
            use_kernel=use_kernel,
        )
        if cache is not None:
            cache[1] = state
            if hasattr(cache, "advance"):
                cache.advance(S)

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


def hyper_residual_write(hyper: mx.array, block_out: mx.array, inject: mx.array) -> mx.array:
    grouped = hyper.reshape(*hyper.shape[:-1], inject.shape[-1], block_out.shape[-1])
    return (grouped + block_out[..., None, :] * inject[..., :, None]).reshape(hyper.shape)


class GatedResidual(nn.Module):
    """Hyper-Connection multi-stream gated residual read/write mixer."""

    def __init__(self, args: TextArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_hidden, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(hc_hidden, self.hc_count, bias=False)

    def __call__(self, hyper_input: mx.array, pending: Optional[Tuple[mx.array, mx.array]] = None):
        if pending is not None:
            hyper_input = hyper_residual_write(hyper_input, *pending)
        normed = self.hc_norm(hyper_input)
        mix = nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = mx.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.reshape(*mix.shape[:-1], self.hc_count, self.hidden_size)
        grouped = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed_input = mx.mean(mix * grouped, axis=-2)
        if "block_inject_weight" not in self:
            return mixed_input
        logits = self.block_inject_weight(normed)
        inject = (2.0 * mx.sigmoid(logits.astype(mx.float32) / self.hc_count)).astype(
            hyper_input.dtype
        )
        return mixed_input, hyper_input, inject


class SafeSwitchGLU(SwitchGLU):
    """``SwitchGLU`` with CPU ``bf16/fp16`` fallback and unconditional ``stop_gradient`` on indices."""

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        indices = mx.stop_gradient(indices)
        # MLX GatherMM::eval_cpu only supports float32 on CPU for unquantized SwitchLinear
        on_cpu_nonf32 = (
            mx.default_device() == mx.cpu
            and x.dtype != mx.float32
            and isinstance(self.gate_proj, SwitchLinear)
        )
        if not on_cpu_nonf32:
            return super().__call__(x, indices)
        orig_dtype = x.dtype
        xf = mx.expand_dims(x.astype(mx.float32), (-2, -3))
        x_up = mx.gather_mm(
            xf, self.up_proj["weight"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=indices
        )
        x_gate = mx.gather_mm(
            xf, self.gate_proj["weight"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=indices
        )
        out = mx.gather_mm(
            self.activation(x_up, x_gate),
            self.down_proj["weight"].astype(mx.float32).swapaxes(-1, -2),
            rhs_indices=indices,
        )
        return out.squeeze(-2).astype(orig_dtype)


class SharedExpertMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class SparseMoeBlock(nn.Module):
    """Qwen4-Exp sparse MoE with autograd-safe ``stop_gradient`` top-k routing."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob

        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SafeSwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        self.shared_expert = SharedExpertMLP(
            args.hidden_size, args.shared_expert_intermediate_size
        )
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-12)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return (y + shared_y).astype(x.dtype)


class QSACache:
    """Positional KV + raw/pooled indexer cache for one QSA layer.

    Supports ``pos_offset`` (``0`` for trunk, ``1`` for ``Qwen4ExpMTP`` so row ``r``
    rotates at ``pos = 1 + r`` while keeping ``0``-aligned 4-token QSA block
    boundaries) and general batch size ``B >= 1``.
    """

    step = 256

    def __init__(self, compress_ratio: int = 4, pos_offset: int = 0):
        self.kv = KVCache()
        self.ratio = max(1, int(compress_ratio))
        self.pos_offset = int(pos_offset)
        self.raw_keys: Optional[mx.array] = None  # [B, cap, head_dim]
        self.pooled: Optional[mx.array] = None  # [B, cap_blocks, head_dim]
        self.pooled_len: int = 0
        self.pooled_f32_t: Optional[mx.array] = None  # [B, 1, head_dim, cap_blocks]

    @property
    def offset(self) -> int:
        return int(self.kv.offset)

    @property
    def rope_offset(self) -> int:
        return self.pos_offset + int(self.kv.offset)

    @staticmethod
    def _grown_cap(end: int, current: int, step: int) -> int:
        cap = ((end + step - 1) // step) * step
        return max(cap, 2 * current)

    def write_raw(self, keys: mx.array) -> None:
        B, S, D = keys.shape
        start = int(self.kv.offset)
        end = start + S
        if self.raw_keys is None or end > self.raw_keys.shape[1]:
            cur = 0 if self.raw_keys is None else int(self.raw_keys.shape[1])
            cap = self._grown_cap(end, cur, self.step)
            grown = mx.zeros((B, cap, D), dtype=keys.dtype)
            if self.raw_keys is not None:
                grown[:, : self.raw_keys.shape[1], :] = self.raw_keys
            self.raw_keys = grown
        self.raw_keys[:, start:end, :] = keys

    def write_pooled(self, blocks: mx.array, nb_start: int, nb_total: int) -> None:
        B, _, D = blocks.shape
        if self.pooled is None or nb_total > self.pooled.shape[1]:
            cur = 0 if self.pooled is None else int(self.pooled.shape[1])
            cap = self._grown_cap(nb_total, cur, max(1, self.step // self.ratio))
            grown = mx.zeros((B, cap, D), dtype=blocks.dtype)
            if self.pooled is not None:
                grown[:, : self.pooled.shape[1], :] = self.pooled
            self.pooled = grown
        self.pooled[:, nb_start:nb_total, :] = blocks

        cap_b = int(self.pooled.shape[1])
        blk_t = mx.swapaxes(blocks.astype(mx.float32), 1, 2)[:, None]  # [B, 1, D, nb_new]
        if self.pooled_f32_t is None:
            self.pooled_f32_t = mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None]
        elif self.pooled_f32_t.shape[3] < cap_b:
            grown_t = mx.zeros((B, 1, D, cap_b), dtype=mx.float32)
            grown_t[..., : self.pooled_f32_t.shape[3]] = self.pooled_f32_t
            grown_t[..., nb_start:nb_total] = blk_t
            self.pooled_f32_t = grown_t
        else:
            self.pooled_f32_t[..., nb_start:nb_total] = blk_t
        self.pooled_len = nb_total

    def pooled_f32_view(self, nb: int) -> mx.array:
        if self.pooled_f32_t is None or self.pooled_f32_t.shape[3] < nb:
            self.pooled_f32_t = mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None]
        return self.pooled_f32_t[..., :nb]

    def reset(self) -> None:
        self.kv.keys = None
        self.kv.values = None
        self.kv.offset = 0
        self.raw_keys = None
        self.pooled = None
        self.pooled_len = 0
        self.pooled_f32_t = None

    @property
    def state(self) -> List[mx.array]:
        return [
            x
            for x in (self.kv.keys, self.kv.values, self.raw_keys, self.pooled, self.pooled_f32_t)
            if x is not None
        ]

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        if n <= 0:
            return 0
        if n >= self.kv.offset:
            prev = int(self.kv.offset)
            self.reset()
            return prev
        trimmed = self.kv.trim(n)
        self.pooled_len = min(self.pooled_len, int(self.kv.offset) // self.ratio)
        return trimmed

    def __deepcopy__(self, memo: dict) -> "QSACache":
        nc = QSACache(self.ratio, self.pos_offset)
        off = int(self.kv.offset)
        if self.kv.keys is not None and off > 0:
            nc.kv.keys = mx.contiguous(self.kv.keys[..., :off, :] + 0)
            nc.kv.values = mx.contiguous(self.kv.values[..., :off, :] + 0)
            nc.kv.offset = off
        if self.raw_keys is not None and off > 0:
            nc.raw_keys = mx.contiguous(self.raw_keys[:, :off, :] + 0)
        nb = min(int(self.pooled_len), off // max(1, int(self.ratio)))
        if self.pooled is not None and nb > 0:
            nc.pooled = mx.contiguous(self.pooled[:, :nb, :] + 0)
            nc.pooled_len = nb
        nc.pooled_f32_t = None
        return nc


class QSAIndexer(nn.Module):
    """Exact QSA block-sparse selector supporting both stateful ``QSACache`` and
    stateless ``cache=None`` (``B >= 1``, ``mx.checkpoint`` safe).
    """

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = int(args.indexer_n_heads or 4)
        self.kv_heads = int(args.indexer_kv_heads or 1)
        self.head_dim = int(args.indexer_head_dim or 128)
        self.budget = int(args.indexer_budget or 2048)
        self.ratio = max(1, int(args.indexer_compress_ratio or 4))
        self.block_topk = max(1, self.budget // self.ratio)
        self.rms_norm_eps = float(args.rms_norm_eps)
        self.index_qk_proj = nn.Linear(
            args.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False
        )
        self.q_layernorm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_layernorm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self._inv_freq, self._rope_scaling = _rope_inv_freq_and_scaling(args)

    def _pool_blocks(self, raw_k: mx.array, nb_old: int, nb_total: int, pos_offset: int) -> mx.array:
        B = raw_k.shape[0]
        fresh = raw_k.reshape(B, nb_total - nb_old, self.ratio, self.head_dim)
        pooled = mx.mean(fresh.astype(mx.float32), axis=2).astype(raw_k.dtype)
        pooled = self.k_layernorm(pooled)
        starts = mx.arange(nb_old, nb_total, dtype=mx.int32) * self.ratio + int(pos_offset)
        cos, sin = _rope_cos_sin(starts, self._inv_freq, self._rope_scaling)
        return _apply_partial_rope(pooled[:, :, None, :], cos, sin)[:, :, 0, :]

    def _select_mask(
        self,
        q: mx.array,
        pooled_t: mx.array,
        kv_start: int,
        total_tokens: int,
    ) -> mx.array:
        """Return boolean attention mask ``[B, 1, S, total_tokens]``."""
        B, S, _, _ = q.shape
        nb_total = int(pooled_t.shape[3])
        qpos = kv_start + mx.arange(S, dtype=mx.int32)  # [S]
        nb_q = (qpos + 1) // self.ratio  # [S]
        blk = mx.arange(nb_total, dtype=mx.int32)  # [nb]
        valid = blk[None, :] < nb_q[:, None]  # [S, nb]
        k_eff = min(self.block_topk, nb_total)

        div = mx.array(math.sqrt(self.head_dim), dtype=mx.float32)
        scores = mx.matmul(q.astype(mx.float32), pooled_t)  # [B, S, H, nb]
        scores = mx.maximum(scores, 0.0).sum(axis=2) / div  # [B, S, nb]
        neg = mx.array(-mx.inf, dtype=mx.float32)
        masked = mx.where(valid[None, :, :], scores, neg)
        # Deterministic lowest-block-id tie break matching torch.topk
        masked = masked - blk.astype(mx.float32)[None, None, :] * 1e-12
        top_idx = mx.argpartition(masked, kth=nb_total - k_eff, axis=-1)[
            ..., nb_total - k_eff :
        ]  # [B, S, k_eff]

        selected = mx.zeros((B, S, nb_total), dtype=mx.bool_)
        selected = mx.put_along_axis(
            selected, top_idx.astype(mx.int64), mx.array(True), axis=-1
        )
        selected = selected & valid[None, :, :]

        tok_sel = mx.repeat(selected, self.ratio, axis=2)  # [B, S, nb_total * ratio]
        if nb_total * self.ratio < total_tokens:
            pad = mx.zeros((B, S, total_tokens - nb_total * self.ratio), dtype=mx.bool_)
            tok_sel = mx.concatenate([tok_sel, pad], axis=2)

        tpos = mx.arange(total_tokens, dtype=mx.int32)
        tail = tpos[None, :] >= (nb_q[:, None] * self.ratio)  # [S, T]
        causal = tpos[None, :] <= qpos[:, None]  # [S, T]
        mask = (tok_sel | tail[None, :, :]) & causal[None, :, :]
        return mask[:, None, :, :]

    def __call__(
        self,
        hidden: mx.array,
        cache: Optional[QSACache] = None,
        *,
        pos_offset: int = 0,
        qk_rows: Optional[mx.array] = None,
    ) -> Optional[mx.array]:
        B, S, _ = hidden.shape
        if cache is None:
            # Stateless pure-functional path (training / uncached forward):
            # When all complete blocks fit inside block_topk, sparse QSA == dense causal.
            last_nb = S // self.ratio
            if last_nb <= self.block_topk:
                return None
            h_ng = mx.stop_gradient(hidden)
            qk = self.index_qk_proj(h_ng) if qk_rows is None else mx.stop_gradient(qk_rows)
            q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
            q = self.q_layernorm(q.reshape(B, S, self.n_heads, self.head_dim))
            q_pos = int(pos_offset) + mx.arange(S, dtype=mx.int32)
            cos, sin = _rope_cos_sin(q_pos, self._inv_freq, self._rope_scaling)
            q = _apply_partial_rope(q, cos, sin)
            k = k.reshape(B, S, self.head_dim)
            pooled = self._pool_blocks(k[:, : last_nb * self.ratio, :], 0, last_nb, pos_offset)
            pooled_t = mx.swapaxes(pooled.astype(mx.float32), 1, 2)[:, None]
            return mx.stop_gradient(self._select_mask(q, pooled_t, 0, S))

        kv_start = cache.offset
        eff_pos_offset = cache.pos_offset
        total = kv_start + S
        last_nb = total // self.ratio

        qk = self.index_qk_proj(hidden) if qk_rows is None else qk_rows
        q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
        q = self.q_layernorm(q.reshape(B, S, self.n_heads, self.head_dim))
        q_pos = (eff_pos_offset + kv_start) + mx.arange(S, dtype=mx.int32)
        cos, sin = _rope_cos_sin(q_pos, self._inv_freq, self._rope_scaling)
        q = _apply_partial_rope(q, cos, sin)
        k = k.reshape(B, S, self.head_dim)

        cache.write_raw(k)
        nb_old = min(cache.pooled_len, last_nb)
        if last_nb > nb_old:
            fresh = cache.raw_keys[:, nb_old * self.ratio : last_nb * self.ratio, :]
            new_pooled = self._pool_blocks(fresh, nb_old, last_nb, eff_pos_offset)
            cache.write_pooled(new_pooled, nb_old, last_nb)

        if last_nb <= self.block_topk:
            return None
        pooled_t = cache.pooled_f32_view(last_nb)
        return self._select_mask(q, pooled_t, kv_start, total)


class Attention(nn.Module):
    """Gated GQA masked by ``QSAIndexer`` (supports ``cache=None`` and ``QSACache``)."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            args.hidden_size, self.n_heads * self.head_dim * 2, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, args.hidden_size, bias=args.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.indexer = QSAIndexer(args) if args.indexer_n_heads else None
        self._inv_freq, self._rope_scaling = _rope_inv_freq_and_scaling(args)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[QSACache] = None,
        *,
        pos_offset: int = 0,
    ) -> mx.array:
        B, S, _ = x.shape
        kv_start = cache.offset if cache is not None else 0
        rope_start = cache.rope_offset if cache is not None else int(pos_offset)

        fused = getattr(self, "qkv_fused", None)
        if fused is not None:
            outs = fused(x)
            if len(outs) == 4:
                q, k, v, idx_rows = outs
            else:
                q, k, v = outs
                idx_rows = None
            sel_mask = (
                self.indexer(x, cache, pos_offset=pos_offset, qk_rows=idx_rows)
                if self.indexer is not None
                else None
            )
        else:
            sel_mask = (
                self.indexer(x, cache, pos_offset=pos_offset)
                if self.indexer is not None
                else None
            )
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)

        q, gate = mx.split(q.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        k = k.reshape(B, S, self.n_kv_heads, -1)
        v = v.reshape(B, S, self.n_kv_heads, -1)

        q = self.q_norm(q)
        k = self.k_norm(k)
        positions = rope_start + mx.arange(S, dtype=mx.int32)
        cos, sin = _rope_cos_sin(positions, self._inv_freq, self._rope_scaling)
        q = _apply_partial_rope(q, cos, sin).transpose(0, 2, 1, 3)
        k = _apply_partial_rope(k, cos, sin).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if cache is not None:
            k, v = cache.kv.update_and_fetch(k, v)
        T = int(k.shape[2])

        if sel_mask is not None:
            mask = sel_mask
        elif S > 1:
            if kv_start == 0 and T == S:
                mask = "causal"
            else:
                qpos = kv_start + mx.arange(S, dtype=mx.int32)
                tpos = mx.arange(T, dtype=mx.int32)
                mask = (tpos[None, :] <= qpos[:, None])[None, None]
        else:
            mask = None

        out = scaled_dot_product_attention(
            q, k, v, cache=None, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        gated = (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
        return self.o_proj(gated)


def _splitmix64(value: int) -> int:
    v = (value + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _SPLITMIX_M1) & _MASK64
    v = ((v ^ (v >> 27)) * _SPLITMIX_M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _build_layer_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int) -> List[int]:
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab, 1)) // 2)
    base_seed = (seed + _PRIME_1 * ple_index) & _MASK64
    out = []
    for i in range(ngram_size):
        v = (base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64
        out.append(int(2 * (_splitmix64(v) % half_bound) + 1))
    return out


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def _head_vocab_layout(base: int, heads: int, ple_index: int) -> Tuple[List[int], List[int], int]:
    p = max(1, base - 1)
    target_first = ple_index * heads + 1
    sizes: List[int] = []
    offsets: List[int] = []
    total = 0
    seen = 0
    while len(sizes) < heads:
        p += 1
        while not _is_prime(p):
            p += 1
        seen += 1
        if seen >= target_first:
            sizes.append(p)
            offsets.append(total)
            total += p
    return sizes, offsets, total


def resolve_ngram_sidecar(
    model_dir: Union[str, Path], cfg_dict: Optional[dict] = None
) -> Optional[Path]:
    """Locate an n-gram sidecar file across ``mtplx`` and ``mlx-serve`` layouts."""
    d = Path(model_dir)
    candidates: List[str] = []
    if isinstance(cfg_dict, dict):
        nt = cfg_dict.get("ngram_table")
        if isinstance(nt, dict) and nt.get("file"):
            candidates.append(str(nt["file"]))
        extra = cfg_dict.get("mlx_lm_extra_tensors")
        if isinstance(extra, dict) and extra.get("ngram_file"):
            candidates.append(str(extra["ngram_file"]))
    candidates.extend(("ngram-table.safetensors", "ngram_table.bin"))
    for rel in candidates:
        p = d / rel
        if p.is_file():
            return p
    return None


class _MmapSidecarTable:
    """Lazy numpy-memmap reader for ``ngram-table.safetensors`` / ``ngram_table.bin``."""

    def __init__(self, path: Path, ple_index: int = 0):
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        data_off = 8 + hlen
        meta = hdr.get("__metadata__", {})
        raw_bits = meta.get("bits", meta.get("ngram_bits", 0))
        raw_gs = meta.get("group_size", meta.get("ngram_group_size", 32))
        self.bits = int(raw_bits or 0)
        self.group_size = int(raw_gs or 32)
        self._maps: Dict[str, Tuple[np.memmap, str]] = {}
        dt_map = {"U32": np.uint32, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32}
        for name in ("weight", "scales", "biases"):
            hdr_key = None
            for cand in (f"ngram.{ple_index}.{name}", f"ngram.{name}", name):
                if cand in hdr:
                    hdr_key = cand
                    break
            if hdr_key is None:
                continue
            info = hdr[hdr_key]
            b, e = info["data_offsets"]
            np_dt = dt_map[info["dtype"]]
            mm = np.memmap(
                path,
                dtype=np_dt,

                mode="r",
                offset=data_off + b,
                shape=tuple(info["shape"]),
            )
            self._maps[name] = (mm, info["dtype"])
        if "weight" not in self._maps:
            raise ValueError(f"Sidecar {path} missing weight tensor (keys={list(hdr)[:8]})")
        if self.bits == 0 and "scales" in self._maps:
            w_cols = self._maps["weight"][0].shape[-1]
            s_cols = self._maps["scales"][0].shape[-1]
            self.bits = (w_cols * 32) // (s_cols * self.group_size)

    def __call__(self, ids: mx.array) -> mx.array:
        flat = np.asarray(mx.stop_gradient(ids).reshape(-1), dtype=np.int64)
        if "scales" not in self._maps:
            w_mm, w_dt = self._maps["weight"]
            arr = mx.array(np.asarray(w_mm[flat]))
            if w_dt == "BF16":
                arr = arr.view(mx.bfloat16)
            elif w_dt == "F16":
                arr = arr.view(mx.float16)
            return arr.reshape(*ids.shape, -1)
        parts = []
        for name in ("weight", "scales", "biases"):
            mm, dt = self._maps[name]
            arr = mx.array(np.asarray(mm[flat]))
            if dt == "BF16":
                arr = arr.view(mx.bfloat16)
            elif dt == "F16":
                arr = arr.view(mx.float16)
            parts.append(arr)
        deq = mx.dequantize(parts[0], parts[1], parts[2], group_size=self.group_size, bits=self.bits)
        return deq.reshape(*ids.shape, -1)


def _has_indexed_ngram_shards(model_dir: Union[str, Path]) -> bool:
    """Detect ``mlx-serve`` packs storing per-head ``.ple.ple_embedding.ngram_embedding.<h>.weight`` in shards."""
    idx_p = Path(model_dir) / "model.safetensors.index.json"
    if not idx_p.is_file():
        return False
    try:
        wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
    except Exception:
        return False
    return any(
        ".ple.ple_embedding.ngram_embedding." in k
        and k.endswith(".weight")
        and k.rsplit(".ngram_embedding.", 1)[1].split(".", 1)[0].isdigit()
        for k in wm
    )


class _MultiShardIndexMmapTable:
    """Zero-copy SSD ``np.memmap`` N-gram reader for ``mlx-serve`` packs (`ddalcu/Qwen4-*-MLX-Serve-*`).

    Maps each per-head prime table ``ngram_embedding.0..H-1.{weight,scales,biases}`` directly inside
    the pack's ``model-0000X-of-000YY.safetensors`` shards (0 GB GPU VRAM, 0 GB repacking).
    """

    def __init__(
        self,
        model_dir: Path,
        layer_idx: int,
        head_offsets: Sequence[int],
        head_dim: int,
    ):
        idx_p = model_dir / "model.safetensors.index.json"
        wm: Dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        dt_map = {"U32": np.uint32, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32}
        hdr_cache: Dict[str, Tuple[int, dict]] = {}

        def _get_hdr(shard_name: str) -> Tuple[int, dict]:
            if shard_name not in hdr_cache:
                with open(model_dir / shard_name, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                hdr_cache[shard_name] = (8 + hlen, hdr)
            return hdr_cache[shard_name]

        self._offsets = [int(x) for x in head_offsets]
        self._head_dim = int(head_dim)
        self._heads: List[Dict[str, Tuple[np.memmap, str]]] = []
        self._head_meta: List[Tuple[int, int]] = []  # (bits, group_size)

        for h in range(len(self._offsets)):
            h_maps: Dict[str, Tuple[np.memmap, str]] = {}
            for part in ("weight", "scales", "biases"):
                matched_key = None
                for pfx in (
                    f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{h}.{part}",
                    f"language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{h}.{part}",
                    f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{h}.{part}",
                ):
                    if pfx in wm:
                        matched_key = pfx
                        break
                if matched_key is None:
                    continue
                sf = wm[matched_key]
                data_off, hdr = _get_hdr(sf)
                info = hdr[matched_key]
                b, e = info["data_offsets"]
                mm = np.memmap(
                    model_dir / sf,
                    dtype=dt_map[info["dtype"]],
                    mode="r",
                    offset=data_off + b,
                    shape=tuple(info["shape"]),
                )
                h_maps[part] = (mm, info["dtype"])
            if "weight" not in h_maps:
                raise ValueError(f"Missing mlx-serve ngram_embedding.{h}.weight in {model_dir}")
            if "scales" in h_maps:
                w_cols = int(h_maps["weight"][0].shape[-1])
                s_cols = int(h_maps["scales"][0].shape[-1])
                gs = self._head_dim // s_cols
                bits = (w_cols * 32) // self._head_dim
            else:
                bits, gs = 0, 0
            self._heads.append(h_maps)
            self._head_meta.append((bits, gs))

    def __call__(self, ids: mx.array) -> mx.array:
        # `ids` has shape [..., H] where column h holds global index `local_id + offset_h`
        ids_np = np.asarray(mx.stop_gradient(ids), dtype=np.int64)
        orig_prefix = ids_np.shape[:-1]
        n_heads = ids_np.shape[-1]
        flat_2d = ids_np.reshape(-1, n_heads)
        head_outs: List[mx.array] = []
        for h in range(n_heads):
            loc = flat_2d[:, h] - self._offsets[h]
            h_maps = self._heads[h]
            bits, gs = self._head_meta[h]
            if "scales" not in h_maps:
                w_mm, w_dt = h_maps["weight"]
                arr = mx.array(np.asarray(w_mm[loc]))
                if w_dt == "BF16":
                    arr = arr.view(mx.bfloat16)
                elif w_dt == "F16":
                    arr = arr.view(mx.float16)
                head_outs.append(arr)
            else:
                parts = []
                for name in ("weight", "scales", "biases"):
                    mm, dt = h_maps[name]
                    arr = mx.array(np.asarray(mm[loc]))
                    if dt == "BF16":
                        arr = arr.view(mx.bfloat16)
                    elif dt == "F16":
                        arr = arr.view(mx.float16)
                    parts.append(arr)
                head_outs.append(mx.dequantize(parts[0], parts[1], parts[2], group_size=gs, bits=bits))
        stacked = mx.stack(head_outs, axis=1)  # [N_tok, H, head_dim]
        return stacked.reshape(*orig_prefix, n_heads, self._head_dim)


class NGramTable(nn.Module):
    """In-memory embedding or lazy SSD-mmapped sidecar table for ``PLELayer``."""

    def __init__(self, rows: int, head_dim: int, sidecar: bool = False, ple_index: int = 0):
        super().__init__()
        self.rows = int(rows)
        self.head_dim = int(head_dim)
        self.ple_index = int(ple_index)
        self._sidecar_mode = bool(sidecar)
        self._sidecar: Optional[Any] = None
        if not sidecar:
            self.weight = mx.zeros((self.rows, self.head_dim), dtype=mx.bfloat16)

    def attach_sidecar(self, path: Union[str, Path]) -> None:
        self.pop("weight", None)
        self._sidecar_mode = True
        self._sidecar = _MmapSidecarTable(Path(path), ple_index=self.ple_index)

    def attach_indexed_shards(
        self, model_dir: Union[str, Path], layer_idx: int, head_offsets: Sequence[int]
    ) -> None:
        self.pop("weight", None)
        self._sidecar_mode = True
        self._sidecar = _MultiShardIndexMmapTable(
            Path(model_dir), layer_idx=layer_idx, head_offsets=head_offsets, head_dim=self.head_dim
        )

    def __call__(self, ids: mx.array) -> mx.array:
        ids = mx.stop_gradient(ids)
        if self._sidecar is not None:
            return mx.stop_gradient(self._sidecar(ids))
        if self._sidecar_mode:
            raise RuntimeError(
                "qwen4_exp n-gram table sidecar was never attached — "
                "ngram-table.safetensors / ngram_table.bin is missing"
            )
        if "scales" in self:
            w = mx.take(self["weight"], ids, axis=0)
            s = mx.take(self["scales"], ids, axis=0)
            b = mx.take(self["biases"], ids, axis=0) if "biases" in self else None
            return mx.stop_gradient(
                mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits)
            )
        return mx.stop_gradient(mx.take(self.weight, ids, axis=0))


class NGramEmbedding(nn.Module):
    def __init__(self, args: TextArgs, ple_index: int):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.context_len = args.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (args.ngram_size - 1) * args.heads_per_ngram
        self.eos_id = args.eos_id
        head_dim = args.ple_embed_dim // self.ngram_heads

        sizes, offsets, total = _head_vocab_layout(
            args.ngram_vocab_size_base, self.ngram_heads, ple_index
        )
        div = args.make_ngram_vocab_size_divisible_by
        padded = math.ceil(total / div) * div
        self.layer_multipliers = mx.array(
            _build_layer_multipliers(args.vocab_size, args.ngram_size, ple_index, args.seed),
            dtype=mx.int64,
        )
        self.ngram_heads_vocab_sizes = mx.array(sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(offsets, dtype=mx.int64)
        self.ngram_embedding = NGramTable(
            padded,
            head_dim,
            sidecar=getattr(args, "ngram_sidecar", False),
            ple_index=ple_index,
        )

    def _shift_ignore_eos(self, ids: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return ids
        B, L = ids.shape
        pos = mx.arange(L, dtype=mx.int64)[None, :]
        eos_pos = mx.where(ids == self.eos_id, pos, mx.array(-1, dtype=mx.int64))
        prev_incl = mx.cummax(eos_pos, axis=1)
        prev = mx.concatenate(
            [mx.full((B, 1), -1, dtype=mx.int64), prev_incl[:, :-1]], axis=1
        )
        pos_in_seg = pos - (prev + 1)
        src = pos - shift
        shifted = mx.take_along_axis(ids, mx.maximum(src, 0), axis=1)
        valid = (pos_in_seg >= shift) & (src >= 0)
        return mx.where(valid, shifted, mx.array(self.eos_id, dtype=mx.int64))

    def __call__(
        self, input_ids: mx.array, cache: Optional[ArraysCache], state_idx: int
    ) -> mx.array:
        ids = mx.stop_gradient(input_ids).astype(mx.int64)
        B, S = ids.shape
        if cache is not None and cache[state_idx] is not None:
            prev = cache[state_idx]
        else:
            prev = mx.full((B, self.context_len), self.eos_id, dtype=mx.int64)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[state_idx] = mx.contiguous(history[:, -self.context_len :])

        shifted = [self._shift_ignore_eos(history, s) for s in range(self.ngram_size)]
        blocks = []
        mult = mx.stop_gradient(self.layer_multipliers)
        v_sizes = mx.stop_gradient(self.ngram_heads_vocab_sizes)
        v_offs = mx.stop_gradient(self.ngram_heads_offsets)
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * mult[0]
            for p in range(1, ngram):
                mixed = mx.bitwise_xor(mixed, shifted[p] * mult[p])
            head_ids = mx.remainder(mixed[..., None], v_sizes[start:end].reshape(1, 1, -1))
            blocks.append(head_ids + v_offs[start:end].reshape(1, 1, -1))
        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -S:]
        emb = self.ngram_embedding(ngram_ids)
        return emb.reshape(B, S, -1)


class PLELayer(nn.Module):
    """Per-Layer Embedding injection on early linear-attention layers."""

    CONV_IDX = 2
    NGRAM_IDX = 3

    def __init__(self, args: TextArgs, ple_index: int):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_hidden = args.hidden_size * args.hc_count
        self.ple_embedding = NGramEmbedding(args, ple_index)
        self.conv_kernel_size = args.ple_conv_kernel_size
        self.conv_dilation = args.ngram_size
        self.conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_hidden, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, args.hidden_size, bias=False)
        self.norm_key = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.norm_query = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.norm_conv = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.conv_weight = mx.zeros((hc_hidden, self.conv_kernel_size, 1))

    def _short_conv(self, x: mx.array, cache: Optional[ArraysCache]) -> mx.array:
        B, S, C = x.shape
        if cache is not None and cache[self.CONV_IDX] is not None:
            state = cache[self.CONV_IDX]
        else:
            state = mx.zeros((B, self.conv_state_len, C), dtype=x.dtype)
        window = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[self.CONV_IDX] = mx.contiguous(window[:, -self.conv_state_len :, :])
        out = mx.conv1d(
            window,
            self.conv_weight.astype(window.dtype),
            stride=1,
            padding=0,
            dilation=self.conv_dilation,
            groups=C,
        )
        return nn.silu(out[:, -S:, :])

    def __call__(
        self, hidden: mx.array, input_ids: Optional[mx.array], cache: Optional[ArraysCache]
    ) -> mx.array:
        if input_ids is None:
            raise ValueError("PLELayer requires non-None input_ids for n-gram hashing")
        emb = self.ple_embedding(input_ids, cache, self.NGRAM_IDX).astype(hidden.dtype)
        key = self.norm_key(self.key_proj(emb)).reshape(
            *hidden.shape[:-1], self.hc_count, self.hidden_size
        )
        value = self.value_proj(emb)
        query = self.norm_query(hidden).reshape(
            *hidden.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = (key.astype(mx.float32) * query.astype(mx.float32)).sum(
            axis=-1, keepdims=True
        ) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (value[..., None, :].astype(mx.float32) * mx.sigmoid(gate)).astype(
            hidden.dtype
        )
        gated = gated.reshape(hidden.shape)
        return gated + self._short_conv(self.norm_conv(gated), cache)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = SparseMoeBlock(args)
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)
        if (layer_idx + 1) in args.ple_layer_ids:
            self.ple = PLELayer(args, args.ple_layer_ids.index(layer_idx + 1))

    def __call__(
        self,
        hidden: mx.array,
        *,
        input_ids: Optional[mx.array] = None,
        ssm_mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        pos_offset: int = 0,
    ) -> mx.array:
        if "ple" in self:
            hidden = hidden + self.ple(hidden, input_ids, cache)
        mixed, hyper, inject = self.attn_hyper_connection(hidden)
        if self.is_linear:
            block_out = self.linear_attn(mixed, ssm_mask, cache)
        else:
            block_out = self.self_attn(mixed, cache, pos_offset=pos_offset)
        mixed, hyper, inject = self.mlp_hyper_connection(
            hyper, pending=(block_out, inject)
        )
        block_out = self.mlp(mixed)
        return hyper_residual_write(hyper, block_out, inject)


class Qwen4ExpTextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.ssm_idx = (
            args.layer_types.index("linear_attention")
            if "linear_attention" in args.layer_types
            else 0
        )

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[Sequence[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        h = mx.tile(h, (1, 1, self.args.hc_count))
        for layer, c in zip(self.layers, cache):
            h = layer(h, input_ids=inputs, ssm_mask=ssm_mask, cache=c)
        self._last_widened = h
        return self.hyper_connection_mixer(h)


class Qwen4ExpMTP(nn.Module):
    """Native Qwen3.8-Flash-Next 1-layer QSA+MoE MTP head on widened 4-stream states."""

    def __init__(self, args: TextArgs):
        super().__init__()
        mtp_args = copy.deepcopy(args)
        if args.mtp_num_experts is not None and args.mtp_num_experts > 0:
            mtp_args.num_experts = int(args.mtp_num_experts)
        if args.mtp_num_experts_per_tok is not None and args.mtp_num_experts_per_tok > 0:
            mtp_args.num_experts_per_tok = int(args.mtp_num_experts_per_tok)
        mtp_args.ple_layer_ids = []
        self.args = mtp_args

        d = mtp_args.hidden_size
        self._hc = mtp_args.hc_count
        self.pre_fc_norm_embedding = nn.RMSNorm(d, eps=mtp_args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(d * self._hc, eps=mtp_args.rms_norm_eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        fa_idx = next(
            i for i, t in enumerate(mtp_args.layer_types) if t != "linear_attention"
        )
        self.layers = [DecoderLayer(mtp_args, fa_idx)]
        self.hyper_connection_mixer = GatedResidual(mtp_args, use_combine=False)

    def prepare_inputs(self, widened: mx.array, tok_emb: mx.array) -> mx.array:
        B, S, W = widened.shape
        hn = self.pre_fc_norm_hidden(widened.astype(tok_emb.dtype)).reshape(
            B, S, self._hc, -1
        )
        en = self.fc_embedding(self.pre_fc_norm_embedding(tok_emb))
        return (self.fc_hidden(hn) + en[:, :, None, :]).reshape(B, S, W)

    def fuse_and_run(
        self,
        widened: mx.array,
        tok_emb: mx.array,
        cache: Optional[Sequence[Any]] = None,
        *,
        pos_offset: int = 1,
    ) -> mx.array:
        h = self.prepare_inputs(widened, tok_emb)
        layer_cache = cache[0] if cache is not None else None
        return self.layers[0](
            h, input_ids=None, ssm_mask=None, cache=layer_cache, pos_offset=pos_offset
        )

    def __call__(
        self,
        widened: mx.array,
        tok_emb: mx.array,
        cache: Optional[Sequence[Any]] = None,
        *,
        pos_offset: int = 1,
    ) -> mx.array:
        return self.hyper_connection_mixer(
            self.fuse_and_run(widened, tok_emb, cache, pos_offset=pos_offset)
        )


class TextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model = Qwen4ExpTextModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def _head_logits(self, h: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        return self.lm_head(h)

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[Sequence[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        return_hidden: bool = False,
    ):
        out = self.model(inputs, cache, input_embeddings)
        logits = self._head_logits(out)
        if return_hidden:
            return logits, self.model._last_widened
        return logits

    def make_cache(self) -> List[Any]:
        ratio = self.args.indexer_compress_ratio or 4
        caches: List[Any] = []
        for layer in self.model.layers:
            if not layer.is_linear:
                caches.append(QSACache(ratio, pos_offset=0))
            elif "ple" in layer:
                caches.append(ArraysCache(size=4))
            else:
                caches.append(ArraysCache(size=2))
        return caches

    def make_mtp_cache(self) -> List[Any]:
        ratio = self.args.indexer_compress_ratio or 4
        # Ground-truth Flash-Next MTP row r = (stream r, token r+1) rotates at r+1
        return [QSACache(ratio, pos_offset=1)]


QWEN4_35B_A3B_TEXT_DEFAULTS: Dict[str, Any] = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_value_heads": 32,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "hc_count": 4,
    "hc_lowrank": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "max_position_embeddings": 1_048_576,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ngram_vocab_size_base": 10_000_000,
    "make_ngram_vocab_size_divisible_by": 512,
}


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_exp"
    text_config: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, params: dict) -> "ModelArgs":
        mtype = str(params.get("model_type") or "qwen4_exp")
        if "text_config" not in params:
            tc = dict(QWEN4_35B_A3B_TEXT_DEFAULTS) if mtype.startswith("qwen4_moe") else {}
            tc.update(params)
            return cls(model_type=mtype, text_config=tc)
        if mtype.startswith("qwen4_moe") and isinstance(params.get("text_config"), dict):
            merged_tc = dict(QWEN4_35B_A3B_TEXT_DEFAULTS)
            merged_tc.update(params["text_config"])
            params = dict(params)
            params["text_config"] = merged_tc
        return super().from_dict(params)


class Model(nn.Module):
    """Top-level ``qwen4_exp`` wrapper matching ``mlx-lm`` / ``mtplx`` house layout."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        tc = dict(args.text_config)
        self.language_model = TextModel(TextArgs.from_dict(tc))

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[Sequence[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        return_hidden: bool = False,
    ):
        return self.language_model(
            inputs, cache=cache, input_embeddings=input_embeddings, return_hidden=return_hidden
        )

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self) -> List[Any]:
        return self.language_model.make_cache()

    def make_mtp_cache(self) -> List[Any]:
        return self.language_model.make_mtp_cache()

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {}
        stacked: Dict[str, Dict[int, mx.array]] = {}
        hid = self.language_model.args.hidden_size
        explicit_conv = self.args.text_config.get("qwen4_norm_convention")
        is_raw_hf = any(
            k.startswith("model.language_model.") or ".mlp.experts.gate_up_proj" in k
            for k in weights
        )
        norm_conv = explicit_conv or ("delta" if is_raw_hf else None)

        # Dequantize any HF block-wise FP8 (`*_scale_inv`) weight pairs to BF16 first
        deq_inputs = dequantize_fp8_weights(weights)

        hc_lowrank = int(self.language_model.args.hc_lowrank)
        hc_count = int(self.language_model.args.hc_count)

        for k, v in deq_inputs.items():
            if k.startswith(("model.visual.", "model.vision_tower.", "vision_tower.", "mtp.", "language_model.mtp.")):
                continue
            if k.startswith("model.language_model."):
                k = k.replace("model.language_model.", "language_model.model.", 1)
            elif k.startswith("model.") and not k.startswith("model.language_model."):
                k = "language_model." + k
            elif k.startswith("lm_head."):
                k = "language_model." + k
            elif not k.startswith("language_model."):
                k = "language_model." + k

            # Split `mlx-serve` (`ddalcu/Qwen4-*-MLX-Serve-*`) fused Hyper-Connection `[hc_lowrank + hc_count, ...]`
            if ".input_mix_weight_down." in k and v.ndim == 2 and int(v.shape[0]) == hc_lowrank + hc_count:
                hc_pfx, sfx = k.rsplit(".input_mix_weight_down.", 1)
                out[f"{hc_pfx}.input_mix_weight_down.{sfx}"] = v[:hc_lowrank]
                out[f"{hc_pfx}.block_inject_weight.{sfx}"] = v[hc_lowrank:]
                continue

            if ".mlp.experts." in k and "scale_inv" not in k:
                if k.endswith(("gate_up_proj", "down_proj")):
                    prefix = k.split(".mlp.experts.", 1)[0]
                    if k.endswith("gate_up_proj"):
                        if v.shape[1] == hid:
                            gate, up = mx.split(v, 2, axis=-1)
                            gate, up = gate.swapaxes(1, 2), up.swapaxes(1, 2)
                        else:
                            gate, up = mx.split(v, 2, axis=1)
                        out[f"{prefix}.mlp.switch_mlp.gate_proj.weight"] = gate
                        out[f"{prefix}.mlp.switch_mlp.up_proj.weight"] = up
                    else:
                        if v.shape[2] == hid:
                            v = v.swapaxes(1, 2)
                        out[f"{prefix}.mlp.switch_mlp.down_proj.weight"] = v
                    continue
                if ".weight" in k:
                    prefix, rest = k.split(".mlp.experts.", 1)
                    idx_s, proj_rest = rest.split(".", 1)
                    proj = proj_rest.rsplit(".weight", 1)[0]
                    dest = f"{prefix}.mlp.switch_mlp.{proj}.weight"
                    stacked.setdefault(dest, {})[int(idx_s)] = v
                    continue

            if k.endswith("ple.conv1d.weight"):
                k = k.replace("ple.conv1d.weight", "ple.conv_weight")
                if v.ndim == 3 and v.shape[-1] != 1:
                    v = v.moveaxis(2, 1)
            elif k.endswith("linear_attn.conv1d.weight") and v.ndim == 3 and v.shape[-1] != 1:
                v = v.moveaxis(2, 1)

            if needs_zero_centered_norm_shift(k, v, norm_convention=norm_conv):
                v = (v.astype(mx.float32) + 1.0).astype(v.dtype)

            out[k] = v

        for dest, parts in stacked.items():
            out[dest] = mx.stack([parts[i] for i in range(len(parts))])

        shard_keys = [k for k in out if ".ngram_embedding.shard_" in k]
        if shard_keys:
            shards = {}
            for k in shard_keys:
                idx = int(k.rsplit("shard_", 1)[1].split(".")[0])
                shards[idx] = out.pop(k)
            table = mx.concatenate([shards[i] for i in range(len(shards))], axis=0)
            target_key = next(
                (
                    tk
                    for tk, _ in tree_flatten(self.parameters())
                    if tk.endswith("ple.ple_embedding.ngram_embedding.weight")
                ),
                None,
            )
            if target_key is not None:
                want = dict(tree_flatten(self.parameters()))[target_key].shape[0]
                if table.shape[0] < want:
                    pad = mx.zeros((want - table.shape[0], table.shape[1]), dtype=table.dtype)
                    table = mx.concatenate([table, pad], axis=0)
                out[target_key] = table

        return out

    def post_weight_load(
        self, model_dir: Union[str, Path], cfg_dict: Optional[dict] = None
    ) -> None:
        self.language_model.model.post_weight_load(model_dir, cfg_dict=cfg_dict)


def dequantize_fp8_weights(weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
    """Dequantize HF block-scaled FP8 tensors (``*_scale_inv``) into ``bfloat16``."""
    scale_keys = {k for k in weights if k.endswith("_scale_inv")}
    if not scale_keys:
        return weights
    out: Dict[str, mx.array] = {}
    for k, v in weights.items():
        if k in scale_keys:
            continue
        sk = f"{k}_scale_inv"
        if sk not in weights and k.endswith(".weight"):
            cand = k[: -len(".weight")] + ".weight_scale_inv"
            if cand in weights:
                sk = cand
        if sk in weights:
            sc = weights[sk].astype(mx.float32)
            wf = (
                mx.from_fp8(v.view(mx.uint8), dtype=mx.float32)
                if v.dtype == mx.uint8 or "float8" in str(v.dtype)
                else v.astype(mx.float32)
            )
            m, n = int(wf.shape[-2]), int(wf.shape[-1])
            bm = max(1, math.ceil(m / int(sc.shape[-2])))
            bn = max(1, math.ceil(n / int(sc.shape[-1])))
            sc_exp = mx.repeat(mx.repeat(sc, bm, axis=-2), bn, axis=-1)[..., :m, :n]
            out[k] = (wf * sc_exp).astype(mx.bfloat16)
        else:
            out[k] = v
    return out


def _qwen4_text_post_weight_load(
    self: Qwen4ExpTextModel, model_dir: Union[str, Path], cfg_dict: Optional[dict] = None
) -> None:
    sidecar_path = resolve_ngram_sidecar(model_dir, cfg_dict)
    if sidecar_path is not None:
        for layer in self.layers:
            if "ple" in layer:
                layer.ple.ple_embedding.ngram_embedding.attach_sidecar(sidecar_path)
        return
    if _has_indexed_ngram_shards(model_dir):
        for l_idx, layer in enumerate(self.layers):
            if "ple" in layer:
                offs = np.asarray(layer.ple.ple_embedding.ngram_heads_offsets).tolist()
                layer.ple.ple_embedding.ngram_embedding.attach_indexed_shards(
                    model_dir, layer_idx=l_idx, head_offsets=offs
                )


Qwen4ExpTextModel.post_weight_load = _qwen4_text_post_weight_load


def resolve_qwen4_model_dir(model_or_repo: Union[str, Path]) -> Path:
    """Resolve a local MLX pack directory or download a HuggingFace repo (skipping vision shards)."""
    cand = Path(model_or_repo).expanduser()
    if cand.exists():
        return cand.resolve()
    from huggingface_hub import snapshot_download

    dl_kwargs: Dict[str, Any] = {
        "ignore_patterns": ["*vision*", "*.gguf"],
    }
    local_dir_env = os.environ.get("QWEN_NEXT_DOWNLOAD_DIR", "").strip()
    if local_dir_env:
        dl_kwargs["local_dir"] = str(Path(local_dir_env).expanduser())
    return Path(snapshot_download(repo_id=str(model_or_repo), **dl_kwargs)).resolve()


def load_qwen4_exp_model(
    model_dir: Union[str, Path],
    *,
    load_tokenizer: bool = True,
):
    """Load a raw HF (BF16/FP8), ``mlx-community``, ``mlx-serve``, or ``mtplx``
    ``Qwen3.8-Flash-Next`` (``qwen4_exp``) checkpoint directory or HF repo ID cleanly.
    """
    path = resolve_qwen4_model_dir(model_dir)
    cfg_dict = json.loads((path / "config.json").read_text(encoding="utf-8"))
    sidecar_path = resolve_ngram_sidecar(path, cfg_dict)
    indexed_ngram = sidecar_path is None and _has_indexed_ngram_shards(path)
    cfg_for_args = copy.deepcopy(cfg_dict)
    if sidecar_path is not None or indexed_ngram:
        if isinstance(cfg_for_args.get("text_config"), dict):
            cfg_for_args["text_config"]["ngram_sidecar"] = True
        else:
            cfg_for_args["ngram_sidecar"] = True

    model_args = ModelArgs.from_dict(cfg_for_args)
    model = Model(model_args)
    object.__setattr__(model, "_source_model_dir", path)

    skip_names = {
        "mtp.safetensors",
        "model-mtp.safetensors",
        "model-mtp-00001-of-00001.safetensors",
        "ngram-table.safetensors",
        "ngram_table.bin",
        "model-vision.safetensors",
        "optiq/optiq_vision.safetensors",
        "loop_adapter.safetensors",
    }
    if sidecar_path is not None:
        skip_names.add(sidecar_path.name)

    def _is_trunk_shard(fn: str) -> bool:
        low = fn.lower()
        return fn not in skip_names and "vision" not in low and "model-mtp" not in low

    def _is_skipped_key(k: str) -> bool:
        if k.startswith(("model.visual.", "model.vision_tower.", "vision_tower.", "mtp.", "language_model.mtp.")):
            return True
        if indexed_ngram and ".ple.ple_embedding.ngram_embedding." in k:
            return True
        return False

    idx_path = path / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        trunk_shards = {
            fn
            for k, fn in wm.items()
            if not _is_skipped_key(k) and _is_trunk_shard(fn)
        }
        shard_files = [path / fn for fn in sorted(trunk_shards)]
    else:
        shard_files = sorted(
            p for p in path.glob("*.safetensors") if _is_trunk_shard(p.name)
        )

    raw_weights: Dict[str, mx.array] = {}
    for sf in shard_files:
        loaded_sf = mx.load(str(sf))
        for k, v in loaded_sf.items():
            if not _is_skipped_key(k):
                raw_weights[k] = v
        del loaded_sf

    sanitized = model.sanitize(raw_weights)
    del raw_weights

    # Infer exact per-module (bits, group_size) directly from .scales / .weight shapes
    module_in: Dict[str, int] = {}
    for pth, arr in tree_flatten(model.parameters()):
        if pth.endswith(".weight") and arr.ndim >= 2:
            module_in[pth[: -len(".weight")]] = int(arr.shape[-1])

    qcfg = cfg_dict.get("quantization") or {}
    inferred_qmap: Dict[str, Any] = {}
    for mod_path, in_f in module_in.items():
        if isinstance(qcfg.get(mod_path), dict):
            inferred_qmap[mod_path] = qcfg[mod_path]
        elif f"{mod_path}.scales" in sanitized and f"{mod_path}.weight" in sanitized:
            w = sanitized[f"{mod_path}.weight"]
            sc = sanitized[f"{mod_path}.scales"]
            if w.dtype == mx.uint32:
                bits = int(w.shape[-1]) * 32 // in_f
                gs = in_f // int(sc.shape[-1])
                inferred_qmap[mod_path] = {"bits": bits, "group_size": gs}

    if inferred_qmap or qcfg:
        def _qpred(pth: str, mod: nn.Module):
            if not hasattr(mod, "to_quantized"):
                return False
            if pth in inferred_qmap:
                return inferred_qmap[pth]
            if pth in qcfg:
                return qcfg[pth]
            return False

        nn.quantize(
            model,
            group_size=int(qcfg.get("group_size", 32)),
            bits=int(qcfg.get("bits", 4)),
            class_predicate=_qpred,
        )

    model.load_weights(list(sanitized.items()), strict=False)
    model.post_weight_load(path, cfg_dict=cfg_dict)
    mx.eval(model.parameters())

    if not load_tokenizer:
        return model
    try:
        from mlx_lm.tokenizer_utils import load_tokenizer as load_mlx_tokenizer

        tok = load_mlx_tokenizer(Path(path))
    except Exception:
        tok_raw = None
        try:
            from qwen4_chat_utils import load_tokenizer_safe

            tok_raw = load_tokenizer_safe(path, local_files_only=True)
        except Exception:
            tok_json = Path(path) / "tokenizer.json"
            if tok_json.is_file():
                from transformers import PreTrainedTokenizerFast

                tcfg_p = Path(path) / "tokenizer_config.json"
                tcfg = json.loads(tcfg_p.read_text(encoding="utf-8")) if tcfg_p.is_file() else {}

                def _ts(v: Any, d: Optional[str] = None) -> Optional[str]:
                    return v.get("content", d) if isinstance(v, dict) else (str(v) if isinstance(v, str) else d)

                tok_raw = PreTrainedTokenizerFast(
                    tokenizer_file=str(tok_json),
                    eos_token=_ts(tcfg.get("eos_token"), "<|im_end|>"),
                    pad_token=_ts(tcfg.get("pad_token"), "<|endoftext|>"),
                )
                tmpl = tcfg.get("chat_template") or (
                    (Path(path) / "chat_template.jinja").read_text(encoding="utf-8")
                    if (Path(path) / "chat_template.jinja").is_file()
                    else None
                )
                if tmpl:
                    tok_raw.chat_template = tmpl
                tok_raw.name_or_path = str(path)
            else:
                from transformers import AutoTokenizer

                tok_raw = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
        try:
            from mlx_lm.tokenizer_utils import TokenizerWrapper

            tok = tok_raw if isinstance(tok_raw, TokenizerWrapper) else TokenizerWrapper(tok_raw)
        except Exception:
            tok = tok_raw
    return model, tok


# Qwen4-35B-A3B (`model_type="qwen4_moe"`) public aliases
Qwen4MoeTextModel = Qwen4ExpTextModel
Qwen4MoeMTP = Qwen4ExpMTP
load_qwen4_moe_model = load_qwen4_exp_model
