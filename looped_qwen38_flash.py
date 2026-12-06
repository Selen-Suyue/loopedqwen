"""Looped Qwen3.8-Flash-Next (``qwen4_exp``): recurrent-depth wrapper around the
frozen 48-layer hybrid GatedDeltaNet + QSA + 512-expert MoE + PLE + 4-stream
Hyper-Connection checkpoint, with native ``Qwen4ExpMTP``, ``LoopCD-Hidden``,
and ``DFlash2`` hooks.

Default 48-layer structure (12 hybrid macro-blocks of 3x GatedDeltaNet + 1x QSA,
with ``PLE`` at 1-indexed ``ple_layer_ids=[2]`` -> physical ``layers[1]``):

    prelude  layers  0..15   (4 macro-blocks, includes PLE @ L1, run once, frozen)
    core     layers 16..31   (4 macro-blocks = 16 layers, run T times)
    coda     layers 32..47   (4 macro-blocks, run once, frozen + optional LoRA)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as checkpoint_module
from mlx.utils import tree_flatten
try:
    from mlx_lm.models.activations import swiglu
except ImportError:
    def swiglu(gate: mx.array, x: mx.array) -> mx.array:
        return nn.silu(gate) * x
from mlx_lm.models.base import create_ssm_mask
from mlx_lm.models.cache import ArraysCache

try:
    from .qwen4_exp_mlx import GroupedRMSNorm, QSACache, Qwen4ExpMTP
except ImportError:
    from qwen4_exp_mlx import GroupedRMSNorm, QSACache, Qwen4ExpMTP

DFLASH2_QWEN4_35B_DEFAULT_LAYERS: Tuple[int, ...] = (3, 11, 19, 27, 35)


def default_qwen4_loop_geometry(num_layers: int) -> Tuple[int, int, int, Tuple[int, ...]]:
    """Return ``(core_start, core_end, coda_lora_layers, dflash_tap_layers)`` for
    40-layer ``Qwen4-35B-A3B`` (`12..28`) or 48-layer ``Qwen3.8-Flash-Next`` (`16..32`).
    """
    n = int(num_layers)
    if n == 40:
        return (12, 28, 8, DFLASH2_QWEN4_35B_DEFAULT_LAYERS)
    if n == 48:
        return (16, 32, 8, DFLASH2_FLASH_DEFAULT_LAYERS)
    blocks = max(3, n // 4)
    pre_blocks = max(1, (blocks - max(1, round(blocks * 0.4))) // 2)
    core_blocks = max(1, blocks - 2 * pre_blocks)
    cs = pre_blocks * 4
    ce = min(n - 4, (pre_blocks + core_blocks) * 4)
    coda_lora = max(4, ((n - ce) * 2 // 3 // 4) * 4 or min(8, n - ce))
    taps = tuple(sorted({min(n - 1, max(0, int(round((k + 0.5) * n / 5)) - 1)) for k in range(5)}))
    return (cs, ce, coda_lora, taps)


def _linear_dims(mod: nn.Module) -> Tuple[int, int]:
    """Infer ``(in_dims, out_dims)`` from ``nn.Linear`` or ``nn.QuantizedLinear``."""
    out_dims = int(mod.weight.shape[0])
    bits = getattr(mod, "bits", None)
    if bits is not None:
        in_dims = (int(mod.weight.shape[1]) * 32) // int(bits)
    else:
        in_dims = int(mod.weight.shape[1])
    return in_dims, out_dims


def _rms_match(src: mx.array, ref: mx.array, eps: float = 1e-6) -> mx.array:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


def _rms_match_per_stream(src: mx.array, ref: mx.array, hc_count: int, eps: float = 1e-6) -> mx.array:
    """Match per-(token, stream) RMS norm of ``src`` to ``ref`` in FP32."""
    sf = src.astype(mx.float32)
    rf = ref.astype(mx.float32)
    d = int(sf.shape[-1]) // int(hc_count)
    sg = sf.reshape(*sf.shape[:-1], int(hc_count), d)
    rg = rf.reshape(*rf.shape[:-1], int(hc_count), d)
    s_rms = mx.sqrt(mx.mean(sg * sg, axis=-1, keepdims=True) + eps)
    r_rms = mx.sqrt(mx.mean(rg * rg, axis=-1, keepdims=True) + eps)
    return (sg * (r_rms / s_rms)).reshape(sf.shape)


class LoRALinear(nn.Module):
    """Frozen (possibly quantized) linear + rank-r delta with ``B = 0`` init."""

    def __init__(
        self,
        base: nn.Module,
        in_dims: int,
        out_dims: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        fp32_eval: bool = False,
    ):
        super().__init__()
        self.base = base
        eff_rank = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.rank = eff_rank
        self.scale = (
            (alpha / float(eff_rank))
            if (eff_rank > 0 and alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.fp32_eval = bool(fp32_eval)
        self.lora_a = (
            mx.random.normal((eff_rank, in_dims)) * (1.0 / math.sqrt(in_dims))
        ).astype(mx.float32)
        self.lora_b = mx.zeros((out_dims, eff_rank), dtype=mx.float32)
        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
            self.rem_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
        self._active = True
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None
        self._max_slot: Optional[int] = None

    def set_active(self, active: bool):
        self._active = active

    def _clamp_slot(self, idx: int) -> int:
        cap = int(self.pass_delta.shape[0]) - 1
        if self._max_slot is not None:
            cap = min(cap, max(0, int(self._max_slot)))
        return max(0, min(int(idx), cap))

    def set_pass_context(
        self, p_idx: Optional[int] = None, rem_idx: Optional[int] = None, max_slot: Optional[int] = None
    ):
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if not self._active or self.rank <= 0:
            return y
        if self.training or self.fp32_eval:
            h = x.astype(mx.float32) @ self.lora_a.T
            if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
                pi = self._clamp_slot(self._p_idx)
                ri = self._clamp_slot(self._rem_idx)
                h = h * (1.0 + self.pass_delta[pi] + self.rem_delta[ri])
            delta = h @ self.lora_b.T
            if self.scale != 1.0:
                delta = delta * self.scale
            return y + delta.astype(y.dtype)
        dt = x.dtype
        h = x @ self.lora_a.astype(dt).T
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            pi = self._clamp_slot(self._p_idx)
            ri = self._clamp_slot(self._rem_idx)
            h = h * (1.0 + self.pass_delta[pi] + self.rem_delta[ri]).astype(dt)
        delta = h @ (self.lora_b * self.scale).astype(dt).T
        return y + delta


class ResidualTapBridge(nn.Module):
    """Zero-initialised low-rank residual projector for DFlash2 hidden taps."""

    def __init__(self, hidden: int, rank: int = 64):
        super().__init__()
        self.norm = nn.RMSNorm(hidden)
        r = min(rank, hidden)
        self.proj_a = (
            mx.random.normal((r, hidden)) * (1.0 / math.sqrt(hidden))
        ).astype(mx.float32)
        self.proj_b = mx.zeros((hidden, r), dtype=mx.float32)

    def __call__(self, h: mx.array) -> mx.array:
        u = self.norm(h.astype(mx.float32))
        delta = (u @ self.proj_a.T) @ self.proj_b.T
        return h + delta.astype(h.dtype)

DFLASH2_FLASH_DEFAULT_LAYERS: Tuple[int, ...] = (5, 15, 25, 35, 45)


def _rms_per_stream(x: mx.array, hc_count: int, eps: float = 1e-6) -> mx.array:
    """Compute per-(token, stream) RMS ``[..., hc_count, 1]`` in FP32 and broadcast
    back to ``x.shape`` without cross-stream norm contamination.
    """
    xf = x.astype(mx.float32)
    d = int(xf.shape[-1]) // int(hc_count)
    grouped = xf.reshape(*xf.shape[:-1], int(hc_count), d)
    rms = mx.sqrt(mx.mean(grouped * grouped, axis=-1, keepdims=True) + eps)
    return mx.broadcast_to(rms, grouped.shape).reshape(xf.shape)


@dataclass
class FlashLoopConfig:
    core_start: int = 16
    core_end: int = 32
    num_passes: int = 2
    mode: str = "gated_workspace"  # "gated_workspace" | "anchor_reset" | "residual_refine"
    mixer_rank: int = 128
    entry_rank: int = 128
    mixer_layers: Optional[Tuple[int, ...]] = None
    mixer_source: str = "core_exit"  # "core_exit" | "layer_tap"
    s_hat_mode: str = "mul_ref_rms"  # "mul_ref_rms" | "rms_match"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"  # "routing_and_out" | "out_only"
    lora_moe_router: bool = True
    router_lora_rank: int = 16
    coda_router_lora_rank: Optional[int] = None
    coda_lora_rank: int = 16
    coda_lora_layers: int = 8
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    enable_dflash_bridges: bool = False
    dflash_tap_layers: Tuple[int, ...] = DFLASH2_FLASH_DEFAULT_LAYERS
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_passes: int = 8
    t_max: Optional[int] = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"  # "prev" (m_{T-2}) | "first" (m_0)
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "global"  # "global" | "per_stream"
    loop_cd_thinking: bool = True
    delta_rms_match: bool = False
    anchor_dropout: float = 0.0
    control_t1: bool = False

    @classmethod
    def for_num_layers(cls, num_layers: int, **overrides) -> "FlashLoopConfig":
        cs, ce, coda_l, taps = default_qwen4_loop_geometry(num_layers)
        kw = {
            "core_start": cs,
            "core_end": ce,
            "coda_lora_layers": coda_l,
            "dflash_tap_layers": taps,
        }
        kw.update(overrides)
        return cls(**kw)

    def __post_init__(self):
        self.dflash_tap_layers = tuple(int(x) for x in self.dflash_tap_layers)
        if self.mixer_layers is not None:
            self.mixer_layers = tuple(int(x) for x in self.mixer_layers)
        if self.core_start <= 0 or self.core_start >= self.core_end:
            raise ValueError("require 0 < core_start < core_end")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.mode not in ("gated_workspace", "anchor_reset", "residual_refine"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.lora_targets not in ("routing_and_out", "out_only"):
            raise ValueError(f"unknown lora_targets {self.lora_targets!r}")
        if self.num_passes > self.max_passes:
            raise ValueError("num_passes exceeds max_passes")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")

    @property
    def max_trained_slot(self) -> Optional[int]:
        return max(0, int(self.t_max) - 2) if (self.t_max is not None and int(self.t_max) >= 2) else None

    @classmethod
    def from_metadata(cls, meta: dict, **overrides) -> "FlashLoopConfig":
        """Build ``FlashLoopConfig`` from either ``version: 3`` or ``looped-qwen4-exp-v1`` metadata."""
        raw_lc = meta.get("loop_config")
        lc = dict(raw_lc) if isinstance(raw_lc, dict) else dict(meta)
        is_qwen4_v1 = meta.get("format") in ("looped-qwen4-exp-v1", "looped_qwen4_exp_v1")
        is_mlx_sidecar = meta.get("format") == "mlx_serve_looped_qwen4_exp_v1"
        if is_mlx_sidecar:
            lc.setdefault("mode", "gated_workspace")
            lc.setdefault("s_hat_mode", "rms_match")
            lc.setdefault("mixer_source", "core_exit")
            lc.setdefault("loop_cd_rms_mode", "per_stream")
            if bool(lc.get("strip_zero_loras")) and int(lc.get("coda_lora_layers", 0)) == 0:
                lc.setdefault("lora_rank", 0)
                lc.setdefault("coda_lora_rank", 0)
            gr = int(lc.get("gate_lora_rank", 0))
            lc.setdefault("router_lora_rank", gr)
            lc.setdefault("lora_moe_router", gr > 0)
            lc.setdefault("coda_router_lora_rank", int(lc.get("coda_gate_lora_rank", 0)))
        elif is_qwen4_v1:
            lc.setdefault("mode", "gated_workspace")
            lc.setdefault("s_hat_mode", "rms_match")
            lc.setdefault("mixer_source", "layer_tap")
            lc.setdefault("loop_cd_rms_mode", "per_stream")
            if "gate_lora_rank" in lc and "router_lora_rank" not in lc:
                gr = int(lc["gate_lora_rank"])
                lc["router_lora_rank"] = gr
                lc.setdefault("lora_moe_router", gr > 0)
            if "coda_gate_lora_rank" in lc and "coda_router_lora_rank" not in lc:
                lc["coda_router_lora_rank"] = int(lc["coda_gate_lora_rank"])
            elif "coda_router_lora_rank" not in lc:
                lc["coda_router_lora_rank"] = 0
        elif "version" in meta and int(meta["version"]) < 2:
            lc.setdefault("lora_targets", "out_only")
            lc.setdefault("per_pass_conditioning", False)
            lc.setdefault("lora_alpha", 0.0)
            lc.setdefault("fp32_lora_eval", True)

        raw_tmax = lc.pop("T_max", None)
        if raw_tmax is None and "T_max" in meta:
            raw_tmax = meta["T_max"]
        if raw_tmax is None and lc.get("max_trained_passes") is not None:
            raw_tmax = lc.get("max_trained_passes")
        if raw_tmax is not None and lc.get("t_max") is None:
            lc["t_max"] = int(raw_tmax)
        lc.update(overrides)
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in lc.items() if k in valid_fields}
        return cls(**filtered)


class LoRAPair(nn.Module):
    """Standalone low-rank delta module ``delta(x)`` (no base linear inside).

    Registered at canonical unfused attribute paths (e.g. ``la.in_proj_qkv``)
    when wrapping pre-fused ``mtplx`` modules so ``trainable_parameters()``,
    ``nn.value_and_grad``, ``checkpoint_module``, and ``load_weights`` see exact
    canonical parameter keys with zero duplicate registration.
    """

    def __init__(
        self,
        in_dims: int,
        out_dims: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        fp32_eval: bool = False,
    ):
        super().__init__()
        eff_rank = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.rank = eff_rank
        self.scale = (
            (alpha / float(eff_rank))
            if (eff_rank > 0 and alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.fp32_eval = bool(fp32_eval)
        self.lora_a = (
            mx.random.normal((eff_rank, in_dims)) * (1.0 / math.sqrt(in_dims))
        ).astype(mx.float32)
        self.lora_b = mx.zeros((out_dims, eff_rank), dtype=mx.float32)
        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
            self.rem_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
        self._active = True
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None
        self._max_slot: Optional[int] = None

    def set_active(self, active: bool):
        self._active = active

    def _clamp_slot(self, idx: int) -> int:
        cap = int(self.pass_delta.shape[0]) - 1
        if self._max_slot is not None:
            cap = min(cap, max(0, int(self._max_slot)))
        return max(0, min(int(idx), cap))

    def set_pass_context(
        self, p_idx: Optional[int] = None, rem_idx: Optional[int] = None, max_slot: Optional[int] = None
    ):
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def delta(self, x: mx.array, out_dtype: mx.Dtype) -> Optional[mx.array]:
        if not self._active or self.rank <= 0:
            return None
        if self.training or self.fp32_eval:
            h = x.astype(mx.float32) @ self.lora_a.T
            if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
                pi = self._clamp_slot(self._p_idx)
                ri = self._clamp_slot(self._rem_idx)
                gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
                h = h * gate
            d = h @ self.lora_b.T
            if self.scale != 1.0:
                d = d * self.scale
            return d.astype(out_dtype)
        dt = x.dtype
        h = x @ self.lora_a.astype(dt).T
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            pi = self._clamp_slot(self._p_idx)
            ri = self._clamp_slot(self._rem_idx)
            gate = (
                1.0 + self.pass_delta[pi] + self.rem_delta[ri]
            ).astype(dt)
            h = h * gate
        d = h @ (self.lora_b * self.scale).astype(dt).T
        return d.astype(out_dtype)


class _FusedSplitLoRAWrapper(nn.Module):
    """Wraps a list-returning fused module (``_FusedGDNInProj`` or ``_FusedQSAQKV``).

    Holds ``LoRAPair`` references in ``self._holders`` (leading underscore keeps
    them out of ``mlx.nn.Module``'s child parameter walk, avoiding duplicate keys
    while the parent module owns them at canonical unfused attribute names).
    """

    def __init__(self, base: nn.Module, holders: Sequence[Optional[LoRAPair]]):
        super().__init__()
        self.base = base
        object.__setattr__(self, "_holders", tuple(holders))

    def __call__(self, x: mx.array):
        outs = list(self.base(x))
        for i, h in enumerate(self._holders):
            if h is not None and i < len(outs):
                d = h.delta(x, outs[i].dtype)
                if d is not None:
                    outs[i] = outs[i] + d
        return outs


class _FusedGateUpSharedExpertWrapper(nn.Module):
    """Wraps ``mtplx._FusedGateUpMLP`` on ``mlp.shared_expert``, exposing canonical
    ``gate_proj``, ``up_proj``, and ``down_proj`` child modules for LoRA & serialization.
    """

    def __init__(
        self,
        fused_mlp: nn.Module,
        gate_pair: Optional[LoRAPair],
        up_pair: Optional[LoRAPair],
        down_wrapped: nn.Module,
    ):
        super().__init__()
        object.__setattr__(self, "_fused_mlp", fused_mlp)
        if gate_pair is not None:
            self.gate_proj = gate_pair
        if up_pair is not None:
            self.up_proj = up_pair
        self.down_proj = down_wrapped

    def __call__(self, x: mx.array) -> mx.array:
        fm = self._fused_mlp
        gu = mx.quantized_matmul(
            x,
            fm.gu_weight,
            fm.gu_scales,
            fm.gu_biases,
            transpose=True,
            group_size=fm.group_size,
            bits=fm.bits,
            mode=fm.mode,
        )
        gate, up = mx.split(gu, 2, axis=-1)
        gp = getattr(self, "gate_proj", None)
        if gp is not None:
            dg = gp.delta(x, gate.dtype)
            if dg is not None:
                gate = gate + dg
        up_p = getattr(self, "up_proj", None)
        if up_p is not None:
            du = up_p.delta(x, up.dtype)
            if du is not None:
                up = up + du
        return self.down_proj(swiglu(gate, up))


class HCWorkspaceEntry(nn.Module):
    """Multi-stream Hyper-Connection anchor-grounded recurrent entry gate (pass p >= 1).

    Operates on widened stream ``[B, S, hc_count * hidden_size]`` using per-stream
    ``GroupedRMSNorm`` and per-stream anchor RMS scaling ``s_hat = ns * rms_s(anchor)``.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        max_extra_passes: int,
        eps: float = 1e-6,
        s_hat_mode: str = "mul_ref_rms",
        delta_rms_match: bool = False,
        anchor_dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.s_hat_mode = str(s_hat_mode)
        self.delta_rms_match = bool(delta_rms_match)
        self.anchor_dropout = float(anchor_dropout)
        hc_hidden = self.hc_count * self.hidden_size
        self.norm_s = GroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        eff_rank = min(rank, hc_hidden)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.entry_a = (
            mx.random.normal((eff_rank, hc_hidden * 2)) * (1.0 / math.sqrt(hc_hidden * 2))
        ).astype(mx.float32)
        self.entry_b = (mx.random.normal((hc_hidden, eff_rank)) * b_scale).astype(mx.float32)

        self.g_state_base = mx.zeros((hc_hidden,), dtype=mx.float32)
        self.g_mix_base = mx.zeros((hc_hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
            self.g_state_rem = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
            self.g_mix_pass = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
            self.g_mix_rem = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
        object.__setattr__(self, "_pristine_zero_init", True)

    def mark_dirty(self):
        object.__setattr__(self, "_pristine_zero_init", False)

    def update(self, parameters: dict, strict: bool = True):
        self.mark_dirty()
        return super().update(parameters, strict=strict)

    def __call__(
        self,
        anchor: mx.array,
        s_prev: mx.array,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
        force_carry: bool = False,
    ) -> mx.array:
        if not self.training and self._pristine_zero_init and not force_carry:
            return anchor
        af = anchor.astype(mx.float32)
        ref_af = mx.stop_gradient(af)
        if self.training and self.anchor_dropout > 0.0 and not force_carry:
            keep = 1.0 - self.anchor_dropout
            mask = (mx.random.uniform(shape=af.shape[:-1] + (1,)) < keep).astype(mx.float32) / keep
            af = af * mask
        sf = s_prev.astype(mx.float32)
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = (_rms_match_per_stream(ns, ref_af, self.hc_count) if self.s_hat_mode == "rms_match" else ns * _rms_per_stream(ref_af, self.hc_count))

        cat = mx.concatenate([ns, na], axis=-1)
        delta = (cat @ self.entry_a.T) @ self.entry_b.T

        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.g_state_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        gs_eff = mx.ones_like(gs) if force_carry else mx.tanh(gs)
        if self.delta_rms_match:
            delta_scaled = _rms_match_per_stream(delta, ref_af, self.hc_count)
            out = af + gs_eff * (s_hat - af) + mx.tanh(gm) * delta_scaled
        else:
            out = af + gs_eff * (s_hat - af) + gm * delta
        return out.astype(anchor.dtype)


class HCCrossPassMixer(nn.Module):
    """Multi-stream Hyper-Connection low-rank cross-pass message from pass ``p - 1``."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        max_extra_passes: int = 0,
        eps: float = 1e-6,
        delta_rms_match: bool = False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.delta_rms_match = bool(delta_rms_match)
        hc_hidden = self.hc_count * self.hidden_size
        self.norm = GroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        eff_rank = min(rank, hc_hidden)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.mix_a = (
            mx.random.normal((eff_rank, hc_hidden)) * (1.0 / math.sqrt(hc_hidden))
        ).astype(mx.float32)
        self.mix_b = (mx.random.normal((hc_hidden, eff_rank)) * b_scale).astype(mx.float32)
        self.gamma = mx.zeros((hc_hidden,), dtype=mx.float32)
        self.delta_kappa = mx.zeros((hc_hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
            self.gamma_rem = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
            self.dkappa_pass = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
            self.dkappa_rem = mx.zeros((max_extra_passes, hc_hidden), dtype=mx.float32)
        object.__setattr__(self, "_pristine_zero_init", True)

    def mark_dirty(self):
        object.__setattr__(self, "_pristine_zero_init", False)

    def update(self, parameters: dict, strict: bool = True):
        self.mark_dirty()
        return super().update(parameters, strict=strict)

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> mx.array:
        if not self.training and self._pristine_zero_init:
            return x
        u = self.norm(m_prev.astype(mx.float32))
        delta = (u @ self.mix_a.T) @ self.mix_b.T
        xf = x.astype(mx.float32)
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.gamma_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        if self.delta_rms_match:
            delta_scaled = _rms_match_per_stream(delta, mx.stop_gradient(xf), self.hc_count)
            out = xf + mx.tanh(dk) * xf + mx.tanh(g) * delta_scaled
        else:
            out = xf + dk * xf + g * delta
        return out.astype(x.dtype)


class FlashCoreStep(nn.Module):
    """One 4-stream core layer for pass ``p >= 1`` (checkpoint-recompute safe)."""

    def __init__(self, layer: nn.Module, mixer: Optional[HCCrossPassMixer], loras: List[nn.Module]):
        super().__init__()
        self.layer = layer
        self.mixer = mixer
        object.__setattr__(self, "_loras", list(loras))

    def bind_pass_context(self, p_idx: Optional[int], rem_idx: Optional[int], max_slot: Optional[int] = None):
        for lora in self._loras:
            lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: int,
        rem_idx: int,
        ssm_mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        max_slot: Optional[int] = None,
    ) -> mx.array:
        self.bind_pass_context(p_idx, rem_idx, max_slot=max_slot)
        mixed = self.mixer(x, m_prev, p_idx, rem_idx, max_slot=max_slot) if self.mixer is not None else x
        return self.layer(mixed, input_ids=None, ssm_mask=ssm_mask, cache=cache)


class LoopedQwen38Flash(nn.Module):
    """Recurrent-depth wrapper for ``Qwen/Qwen3.8-Flash-Next`` (``qwen4_exp``)."""

    def __init__(self, base: nn.Module, cfg: FlashLoopConfig):
        super().__init__()
        if type(base).__module__.startswith("mtplx."):
            raise TypeError(
                "mtplx runtime Model instances use inference-only kernels and stateful-only "
                "Attention; load the mtplx checkpoint directory with "
                "qwen4_exp_mlx.load_qwen4_exp_model(path) before wrapping in LoopedQwen38Flash."
            )
        base.freeze()
        self.cfg = cfg
        object.__setattr__(self, "_base_ref", base)
        lm = base.language_model if hasattr(base, "language_model") else base
        text = lm.model
        self.args = lm.args
        self.embed_tokens = text.embed_tokens
        self.hyper_connection_mixer = text.hyper_connection_mixer
        self.lm_head = getattr(lm, "lm_head", None)
        self.mtp: Optional[Qwen4ExpMTP] = getattr(lm, "mtp", getattr(base, "mtp", None))
        self.mtp_hidden_state_mode: str = "widened_pre_mixer"

        n_total = len(text.layers)
        interval = getattr(self.args, "full_attention_interval", 4)
        if cfg.core_start % interval or cfg.core_end % interval:
            raise ValueError(
                f"core_start/core_end must be multiples of full_attention_interval={interval}"
            )
        if not (0 < cfg.core_start < cfg.core_end < n_total):
            raise ValueError(
                f"require 0 < core_start < core_end < {n_total} (got {cfg.core_start}..{cfg.core_end})"
            )
        ple_ids = list(getattr(self.args, "ple_layer_ids", None) or [])
        for pid in ple_ids:
            phys = int(pid) - 1
            if phys < 0 or phys >= cfg.core_start:
                raise ValueError(
                    f"PLE layer {pid} (0-indexed {phys}) must reside strictly inside "
                    f"prelude 0..{cfg.core_start - 1} so n-gram sidecar is not looped"
                )
        for lid in range(cfg.core_start, n_total):
            if "ple" in text.layers[lid]:
                raise ValueError(f"Found PLE module at layer {lid} >= core_start={cfg.core_start}")

        hidden = int(self.args.hidden_size)
        hc_count = int(getattr(self.args, "hc_count", 4))
        hc_hidden = hidden * hc_count
        eps = float(getattr(self.args, "rms_norm_eps", 1e-6))
        max_extra = (cfg.max_passes - 1) if cfg.per_pass_conditioning else 0

        self.prelude = list(text.layers[: cfg.core_start])
        raw_core = list(text.layers[cfg.core_start : cfg.core_end])
        self.coda = list(text.layers[cfg.core_end :])

        self.ablate_adapters = False
        object.__setattr__(self, "_core_loras", [])
        object.__setattr__(self, "_coda_loras", [])
        object.__setattr__(self, "_restore_actions", [])

        self.workspace_entry = (
            HCWorkspaceEntry(
                hidden,
                hc_count,
                cfg.entry_rank,
                max_extra,
                eps=eps,
                s_hat_mode=cfg.s_hat_mode,
                delta_rms_match=cfg.delta_rms_match,
                anchor_dropout=cfg.anchor_dropout,
            )
            if cfg.mode == "gated_workspace"
            else None
        )

        mixer_set = set(cfg.mixer_layers) if cfg.mixer_layers is not None else None
        steps: List[FlashCoreStep] = []
        for idx_c, layer in enumerate(raw_core):
            lid = cfg.core_start + idx_c
            layer_loras = self._wrap_layer_lora(
                layer,
                cfg.lora_rank,
                cfg.lora_alpha,
                cfg.lora_targets,
                max_extra,
                include_router=cfg.lora_moe_router,
                router_rank=cfg.router_lora_rank,
            )
            self._core_loras.extend(layer_loras)
            use_mixer = mixer_set is None or lid in mixer_set
            steps.append(
                FlashCoreStep(
                    layer,
                    HCCrossPassMixer(
                        hidden,
                        hc_count,
                        cfg.mixer_rank,
                        max_extra,
                        eps=eps,
                        delta_rms_match=cfg.delta_rms_match,
                    )
                    if use_mixer
                    else None,
                    layer_loras,
                )
            )
        self.core_steps = steps

        eff_coda_router_rank = (
            cfg.router_lora_rank if cfg.coda_router_lora_rank is None else int(cfg.coda_router_lora_rank)
        )
        self._coda_lora_count = min(cfg.coda_lora_layers, len(self.coda))
        for layer in self.coda[: self._coda_lora_count]:
            coda_loras = self._wrap_layer_lora(
                layer,
                cfg.coda_lora_rank,
                cfg.lora_alpha,
                cfg.lora_targets,
                max_extra_passes=0,
                include_router=bool(cfg.lora_moe_router and eff_coda_router_rank > 0),
                router_rank=eff_coda_router_rank,
            )
            self._coda_loras.extend(coda_loras)

        self.residual_gates = (
            [mx.zeros((hc_hidden,), dtype=mx.float32) for _ in range(cfg.max_passes - 1)]
            if cfg.mode == "residual_refine"
            else []
        )

        self.dflash_bridges: Dict[str, ResidualTapBridge] = {}
        if cfg.enable_dflash_bridges:
            for lid in sorted(set(cfg.dflash_tap_layers)):
                if cfg.core_start <= lid < n_total:
                    self.dflash_bridges[f"layer_{lid}"] = ResidualTapBridge(hidden)

    @property
    def norm(self):
        return self.hyper_connection_mixer

    # -------------------------------------------------------------- dirty flag
    def _mark_adapters_dirty(self):
        if self.workspace_entry is not None:
            self.workspace_entry.mark_dirty()
        for step in self.core_steps:
            if step.mixer is not None:
                step.mixer.mark_dirty()

    def train(self, mode: bool = True):
        if mode:
            self._mark_adapters_dirty()
        return super().train(mode)

    def update(self, parameters: dict, strict: bool = True):
        self._mark_adapters_dirty()
        return super().update(parameters, strict=strict)

    # -------------------------------------------------------------- LoRA setup
    def _wrap_proj(
        self,
        owner: nn.Module,
        attr: str,
        rank: int,
        alpha: float,
        max_extra_passes: int,
    ) -> Optional[LoRALinear]:
        proj = getattr(owner, attr, None)
        if proj is None or rank <= 0:
            return None
        if isinstance(proj, LoRALinear):
            proj = proj.base
        in_dims, out_dims = _linear_dims(proj)
        wrapped = LoRALinear(
            proj,
            in_dims=in_dims,
            out_dims=out_dims,
            rank=rank,
            alpha=alpha,
            max_extra_passes=max_extra_passes,
            fp32_eval=self.cfg.fp32_lora_eval,
        )
        setattr(owner, attr, wrapped)
        self._restore_actions.append(("setattr", owner, attr, proj))
        return wrapped

    def _attach_pair(
        self,
        owner: nn.Module,
        attr: str,
        in_dims: int,
        out_dims: int,
        rank: int,
        alpha: float,
        max_extra_passes: int,
    ) -> LoRAPair:
        had_prev = hasattr(owner, attr)
        prev_val = getattr(owner, attr, None)
        pair = LoRAPair(
            in_dims=in_dims,
            out_dims=out_dims,
            rank=rank,
            alpha=alpha,
            max_extra_passes=max_extra_passes,
            fp32_eval=self.cfg.fp32_lora_eval,
        )
        setattr(owner, attr, pair)
        if had_prev:
            self._restore_actions.append(("setattr", owner, attr, prev_val))
        else:
            self._restore_actions.append(("delattr", owner, attr, None))
        return pair

    def _wrap_layer_lora(
        self,
        layer: nn.Module,
        rank: int,
        alpha: float,
        targets: str,
        max_extra_passes: int,
        *,
        include_router: bool,
        router_rank: int,
    ) -> List[nn.Module]:
        created: List[nn.Module] = []
        if rank <= 0:
            return created
        hidden = int(self.args.hidden_size)

        if layer.is_linear:
            la = layer.linear_attn
            fused_in = getattr(la, "in_proj_fused", None)
            if fused_in is not None and targets == "routing_and_out":
                base_f = fused_in.base if isinstance(fused_in, _FusedSplitLoRAWrapper) else fused_in
                splits = list(base_f._splits)  # [qkv, qkv+z, qkv+z+b]
                total_out = int(base_f.scales.shape[0])
                bounds = [0, *splits, total_out]
                names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
                holders = []
                for idx, name in enumerate(names):
                    p = self._attach_pair(
                        la, name, hidden, bounds[idx + 1] - bounds[idx], rank, alpha, max_extra_passes
                    )
                    holders.append(p)
                    created.append(p)
                la.in_proj_fused = _FusedSplitLoRAWrapper(base_f, holders)
                self._restore_actions.append(("setattr", la, "in_proj_fused", base_f))
            elif targets == "routing_and_out":
                for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                    mod = self._wrap_proj(la, name, rank, alpha, max_extra_passes)
                    if mod is not None:
                        created.append(mod)
            mod_out = self._wrap_proj(la, "out_proj", rank, alpha, max_extra_passes)
            if mod_out is not None:
                created.append(mod_out)
        else:
            sa = layer.self_attn
            fused_qkv = getattr(sa, "qkv_fused", None)
            if fused_qkv is not None and targets == "routing_and_out":
                base_q = fused_qkv.base if isinstance(fused_qkv, _FusedSplitLoRAWrapper) else fused_qkv
                splits = list(base_q._splits)
                total_out = int(base_q.scales.shape[0])
                bounds = [0, *splits, total_out]
                # Only wrap q_proj, k_proj, v_proj; never indexer.index_qk_proj (0 gradient!)
                holders = []
                for idx, name in enumerate(("q_proj", "k_proj", "v_proj")):
                    p = self._attach_pair(
                        sa, name, hidden, bounds[idx + 1] - bounds[idx], rank, alpha, max_extra_passes
                    )
                    holders.append(p)
                    created.append(p)
                if len(bounds) - 1 > 3:
                    holders.append(None)  # trailing index_qk_proj slice stays untouched
                sa.qkv_fused = _FusedSplitLoRAWrapper(base_q, holders)
                self._restore_actions.append(("setattr", sa, "qkv_fused", base_q))
            elif targets == "routing_and_out":
                for name in ("q_proj", "k_proj", "v_proj"):
                    mod = self._wrap_proj(sa, name, rank, alpha, max_extra_passes)
                    if mod is not None:
                        created.append(mod)
            mod_o = self._wrap_proj(sa, "o_proj", rank, alpha, max_extra_passes)
            if mod_o is not None:
                created.append(mod_o)

        # SparseMoeBlock: wrap shared_expert (dense path) + optional router gate; keep 512 experts frozen
        mlp = layer.mlp
        se = getattr(mlp, "shared_expert", None)
        if se is not None:
            if hasattr(se, "gu_weight") and not hasattr(se, "up_proj"):
                # Pre-fused mtplx _FusedGateUpMLP
                orig_se = se
                inter = int(se.gu_scales.shape[0]) // 2
                gp = (
                    LoRAPair(hidden, inter, rank, alpha, max_extra_passes, self.cfg.fp32_lora_eval)
                    if targets == "routing_and_out"
                    else None
                )
                up_p = (
                    LoRAPair(hidden, inter, rank, alpha, max_extra_passes, self.cfg.fp32_lora_eval)
                    if targets == "routing_and_out"
                    else None
                )
                in_d, out_d = _linear_dims(se.down_proj)
                dn_w = LoRALinear(
                    se.down_proj, in_d, out_d, rank, alpha, max_extra_passes, self.cfg.fp32_lora_eval
                )
                mlp.shared_expert = _FusedGateUpSharedExpertWrapper(orig_se, gp, up_p, dn_w)
                self._restore_actions.append(("setattr", mlp, "shared_expert", orig_se))
                if gp is not None:
                    created.append(gp)
                if up_p is not None:
                    created.append(up_p)
                created.append(dn_w)
            else:
                se_names = (
                    ("gate_proj", "up_proj", "down_proj")
                    if targets == "routing_and_out"
                    else ("down_proj",)
                )
                for name in se_names:
                    mod = self._wrap_proj(se, name, rank, alpha, max_extra_passes)
                    if mod is not None:
                        created.append(mod)

        if include_router and targets == "routing_and_out" and router_rank > 0:
            rmod = self._wrap_proj(mlp, "gate", router_rank, alpha, max_extra_passes)
            if rmod is not None:
                created.append(rmod)

        return created

    def unwrap_lora(self):
        for kind, owner, attr, orig in reversed(self._restore_actions):
            if kind == "setattr":
                setattr(owner, attr, orig)
            elif kind == "delattr" and hasattr(owner, attr):
                delattr(owner, attr)
        self._restore_actions.clear()
        self._core_loras.clear()
        self._coda_loras.clear()
        if self.mtp is not None:
            from .speculative_flash import _unwrap_flash_mtp_lora

            _unwrap_flash_mtp_lora(self.mtp)

    # ------------------------------------------------------------------ caches
    def _new_cache_for(self, layers) -> List[Any]:
        ratio = getattr(self.args, "indexer_compress_ratio", 4) or 4
        out: List[Any] = []
        for layer in layers:
            if not layer.is_linear:
                out.append(QSACache(ratio, pos_offset=0))
            elif "ple" in layer:
                out.append(ArraysCache(size=4))
            else:
                out.append(ArraysCache(size=2))
        return out

    def make_loop_cache(self, num_passes: Optional[int] = None) -> List[Any]:
        T = self.cfg.num_passes if num_passes is None else num_passes
        cache = self._new_cache_for(self.prelude)
        for _ in range(T):
            cache.extend(self._new_cache_for(self.core_layers))
        cache.extend(self._new_cache_for(self.coda))
        return cache

    def make_cache(self) -> List[Any]:
        return self.make_loop_cache()

    def make_mtp_cache(self) -> Optional[List[Any]]:
        if self.mtp is None:
            return None
        ratio = getattr(self.args, "indexer_compress_ratio", 4) or 4
        return [QSACache(ratio, pos_offset=1) for _ in self.mtp.layers]

    @property
    def core_layers(self):
        return [step.layer for step in self.core_steps]

    @property
    def layers(self):
        return self.prelude + self.core_layers + self.coda

    def cache_slots(self, num_passes: Optional[int] = None) -> int:
        T = self.cfg.num_passes if num_passes is None else num_passes
        return len(self.prelude) + T * len(self.core_layers) + len(self.coda)

    def _split_cache(self, cache, T: int):
        n_pre = len(self.prelude)
        n_core = len(self.core_layers)
        n_coda = len(self.coda)
        expected = n_pre + T * n_core + n_coda
        if len(cache) != expected:
            raise ValueError(
                f"cache has {len(cache)} slots, expected {expected} "
                f"(prelude {n_pre} + {T} x core {n_core} + coda {n_coda})"
            )
        pre = cache[:n_pre]
        core = [cache[n_pre + p * n_core : n_pre + (p + 1) * n_core] for p in range(T)]
        coda = cache[n_pre + T * n_core :]
        return pre, core, coda

    # ----------------------------------------------------------------- forward
    @staticmethod
    def _ssm_mask(h: mx.array, layers, caches) -> Optional[mx.array]:
        ssm_cache = None
        for layer, cache in zip(layers, caches):
            if layer.is_linear:
                ssm_cache = cache
                break
        return create_ssm_mask(h, ssm_cache)

    def _contract_tap(
        self, lid: int, h_widened: mx.array, *, apply_bridge: bool = True
    ) -> mx.array:
        """Contract 4-stream ``[B, S, 10240]`` state to ``[B, S, 2560]`` for DFlash2."""
        tapped = self.hyper_connection_mixer(h_widened)
        if not apply_bridge:
            return tapped
        bridge = self.dflash_bridges.get(f"layer_{lid}")
        return bridge(tapped) if bridge is not None else tapped

    def _run_group(
        self,
        h: mx.array,
        layers,
        caches,
        *,
        input_ids: Optional[mx.array] = None,
        ckpt: bool = False,
        base_layer_idx: int = 0,
        capture_set: Optional[set] = None,
        captured: Optional[Dict[int, mx.array]] = None,
        apply_bridge: bool = True,
    ) -> mx.array:
        ssm_mask = self._ssm_mask(h, layers, caches)
        for i, (layer, cache) in enumerate(zip(layers, caches)):
            if ckpt and cache is None and "ple" not in layer:
                h = checkpoint_module(
                    layer,
                    lambda h_in, ssm_m, _l=layer: _l(
                        h_in, input_ids=None, ssm_mask=ssm_m, cache=None
                    ),
                )(h, ssm_mask)
            else:
                h = layer(h, input_ids=input_ids, ssm_mask=ssm_mask, cache=cache)
            lid = base_layer_idx + i
            if capture_set is not None and lid in capture_set and captured is not None:
                captured[lid] = self._contract_tap(lid, h, apply_bridge=apply_bridge)
        return h

    def _set_core_lora_active(self, active: bool):
        for lora in self._core_loras:
            lora.set_active(active)
            if not active:
                lora.set_pass_context(None, None)

    def _set_coda_lora_active(self, active: bool):
        for lora in self._coda_loras:
            lora.set_active(active)

    def _embed_and_tile(
        self,
        tokens: Optional[mx.array] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(tokens)
        hc = int(getattr(self.args, "hc_count", 4))
        if h.shape[-1] == int(self.args.hidden_size):
            h = mx.tile(h, (1, 1, hc))
        return h

    def _project_logits(self, mixed: mx.array) -> mx.array:
        if getattr(self.args, "tie_word_embeddings", False) or self.lm_head is None:
            return self.embed_tokens.as_linear(mixed)
        return self.lm_head(mixed)

    def chunked_lm_ce_loss(
        self,
        normed_h: mx.array,
        targets: mx.array,
        chunk_size: int = 128,
    ) -> mx.array:
        L = int(normed_h.shape[1])
        if L <= 0:
            return mx.array(0.0, dtype=mx.float32)

        def _slice_ce(h_c: mx.array, t_c: mx.array) -> mx.array:
            lg_c = self._project_logits(h_c)
            return nn.losses.cross_entropy(
                lg_c.reshape(-1, lg_c.shape[-1]),
                mx.stop_gradient(t_c).reshape(-1),
            ).sum()

        ckpt_ce = mx.checkpoint(_slice_ce)
        total = mx.array(0.0, dtype=mx.float32)
        pos = 0
        cs = max(16, int(chunk_size))
        while pos < L:
            end = min(pos + cs, L)
            total = total + ckpt_ce(normed_h[:, pos:end, :], targets[:, pos:end])
            pos = end
        return total / float(L * int(normed_h.shape[0]))

    def compute_prelude(
        self,
        tokens: Optional[mx.array] = None,
        input_embeddings: Optional[mx.array] = None,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[mx.array, Dict[int, mx.array]]:
        """Run the 100%-frozen prelude (embed+tile + L0..core_start-1, including PLE @ L1) outside autograd."""
        was_training = self.training
        if was_training:
            super().train(False)
        try:
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            h = self._embed_and_tile(tokens=tokens, input_embeddings=input_embeddings)
            h = self._run_group(
                h,
                self.prelude,
                [None] * len(self.prelude),
                input_ids=tokens,
                ckpt=False,
                base_layer_idx=0,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=False,
            )
            anchor = mx.stop_gradient(h)
            captured = {k: mx.stop_gradient(v) for k, v in captured.items()}
            return anchor, captured
        finally:
            if was_training:
                super().train(True)

    def forward_control_t1(
        self,
        anchor: mx.array,
        *,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        prelude_captured: Optional[Dict[int, mx.array]] = None,
    ):
        """Execute a single d=1 pass (Prelude -> Core[LoRA ON, p_idx=0, rem_idx=0] -> Coda[LoRA ON])."""
        cfg = self.cfg
        ckpt = bool(self.training and cfg.grad_checkpoint)
        max_slot = cfg.max_trained_slot
        cap_set = set(capture_layers) if capture_layers else None
        captured: Dict[int, mx.array] = dict(prelude_captured or {})

        self._set_core_lora_active(True)
        for step in self.core_steps:
            step.bind_pass_context(0, 0, max_slot=max_slot)

        def _make_t1_core_runner(step_obj: FlashCoreStep, ssm_m):
            def _fn(x_in: mx.array):
                step_obj.bind_pass_context(0, 0, max_slot=max_slot)
                return step_obj.layer(x_in, input_ids=None, ssm_mask=ssm_m, cache=None)
            return _fn

        ssm_mask = self._ssm_mask(anchor, self.core_layers, [None] * len(self.core_layers))
        out = anchor
        for i, step in enumerate(self.core_steps):
            if ckpt and "ple" not in step.layer:
                out = mx.checkpoint(_make_t1_core_runner(step, ssm_mask))(out)
            else:
                step.bind_pass_context(0, 0, max_slot=max_slot)
                out = step.layer(out, input_ids=None, ssm_mask=ssm_mask, cache=None)
            lid = cfg.core_start + i
            if cap_set is not None and lid in cap_set:
                captured[lid] = self._contract_tap(lid, out, apply_bridge=True)

        self._set_coda_lora_active(True)
        logits, hidden_out = self._head(
            out,
            coda_caches=None,
            ckpt=ckpt,
            logit_slice=logit_slice,
            skip_lm_head=skip_lm_head,
            return_hidden=return_hidden,
            capture_set=cap_set,
            captured=captured,
            apply_bridge=True,
        )
        return self._pack_outputs(
            logits,
            hidden_out=hidden_out if return_hidden else None,
            captured=captured if capture_layers is not None else None,
        )

    def compute_pass0_from_anchor(self, anchor: mx.array) -> mx.array:
        """Run frozen pass-0 core ``L[core_start..core_end-1]`` from a pre-cached anchor."""
        was_training = self.training
        if was_training:
            super().train(False)
        try:
            self._set_core_lora_active(False)
            s0 = self._run_group(
                anchor,
                self.core_layers,
                [None] * len(self.core_layers),
                input_ids=None,
                ckpt=False,
                base_layer_idx=self.cfg.core_start,
                apply_bridge=False,
            )
            return mx.stop_gradient(s0)
        finally:
            if was_training:
                super().train(True)

    def compute_stem(
        self,
        tokens: Optional[mx.array] = None,
        input_embeddings: Optional[mx.array] = None,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[mx.array, mx.array, Dict[int, mx.array]]:
        """Run the 100%-frozen 32-layer stem (embed+tile + prelude + pass-0 core)."""
        was_training = self.training
        if was_training:
            super().train(False)
        try:
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            h = self._embed_and_tile(tokens=tokens, input_embeddings=input_embeddings)
            h = self._run_group(
                h,
                self.prelude,
                [None] * len(self.prelude),
                input_ids=tokens,
                ckpt=False,
                base_layer_idx=0,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=False,
            )
            anchor = mx.stop_gradient(h)
            self._set_core_lora_active(False)
            s0 = self._run_group(
                anchor,
                self.core_layers,
                [None] * len(self.core_layers),
                input_ids=None,
                ckpt=False,
                base_layer_idx=self.cfg.core_start,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=False,
            )
            s0 = mx.stop_gradient(s0)
            captured = {k: mx.stop_gradient(v) for k, v in captured.items()}
            return anchor, s0, captured
        finally:
            if was_training:
                super().train(True)

    def head_from_core(
        self,
        core_out: mx.array,
        *,
        ablate_coda_lora: bool = False,
        ckpt: bool = False,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
    ):
        was_training = self.training
        use_fast_eval = bool(was_training and ablate_coda_lora and not ckpt)
        if use_fast_eval:
            super().train(False)
        try:
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            self._set_coda_lora_active(not ablate_coda_lora)
            logits, hidden_out = self._head(
                core_out,
                coda_caches=None,
                ckpt=ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=not ablate_coda_lora,
            )
        finally:
            if use_fast_eval:
                super().train(True)
        if capture_layers is not None and return_hidden:
            return logits, hidden_out, captured
        if capture_layers is not None:
            return logits, captured
        if return_hidden:
            return logits, hidden_out
        return logits

    def _run_core_pass(
        self,
        *,
        anchor: mx.array,
        m_prev: mx.array,
        p: int,
        p_idx: int,
        rem_idx: int,
        pass_caches: List[Any],
        ckpt: bool,
        ablate: bool,
        anchor_only: bool = False,
        force_carry: bool = False,
        prev_taps: Optional[List[mx.array]] = None,
        next_taps_out: Optional[List[mx.array]] = None,
        capture_set: Optional[set] = None,
        captured: Optional[Dict[int, mx.array]] = None,
    ) -> mx.array:
        cfg = self.cfg
        max_slot = cfg.max_trained_slot
        if anchor_only:
            x = anchor
        elif cfg.mode == "gated_workspace":
            if ablate:
                x = anchor
            elif ckpt and self.workspace_entry is not None:
                x = checkpoint_module(self.workspace_entry)(anchor, m_prev, p_idx, rem_idx, max_slot, force_carry)
            else:
                x = self.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot, force_carry=force_carry)
        elif cfg.mode == "anchor_reset":
            x = anchor
        else:
            x = m_prev

        ssm_mask = self._ssm_mask(x, self.core_layers, pass_caches)
        out = x
        n_core = len(self.core_steps)
        for i, (step, step_cache) in enumerate(zip(self.core_steps, pass_caches)):
            if next_taps_out is not None:
                next_taps_out.append(out)  # pre-layer, pre-mixer tap (matches model.py and the vLLM plugin)
            m_src = (
                prev_taps[i]
                if (cfg.mixer_source == "layer_tap" and prev_taps is not None)
                else m_prev
            )
            if ablate:
                out = step.layer(out, input_ids=None, ssm_mask=ssm_mask, cache=step_cache)
            elif anchor_only:
                step.bind_pass_context(p_idx, rem_idx, max_slot=max_slot)
                if ckpt and step_cache is None and "ple" not in step.layer:
                    out = checkpoint_module(
                        step.layer,
                        lambda h_in, ssm_m, _s=step, _pi=p_idx, _ri=rem_idx, _ms=max_slot: (
                            _s.bind_pass_context(_pi, _ri, max_slot=_ms),
                            _s.layer(h_in, input_ids=None, ssm_mask=ssm_m, cache=None),
                        )[1],
                    )(out, ssm_mask)
                else:
                    out = step.layer(out, input_ids=None, ssm_mask=ssm_mask, cache=step_cache)
            elif ckpt and step_cache is None:
                out = checkpoint_module(step)(out, m_src, p_idx, rem_idx, ssm_mask, None, max_slot)
            else:
                out = step(out, m_src, p_idx, rem_idx, ssm_mask, step_cache, max_slot=max_slot)

            if i == n_core - 1 and cfg.mode == "residual_refine" and not ablate and not anchor_only:
                rg_idx = p - 1
                if max_slot is not None:
                    rg_idx = min(rg_idx, max(0, int(max_slot)))
                rg_idx = max(0, min(rg_idx, len(self.residual_gates) - 1))
                g = self.residual_gates[rg_idx]
                xf = m_prev.astype(mx.float32)
                out = (xf + g * (out.astype(mx.float32) - xf)).astype(out.dtype)

            lid = cfg.core_start + i
            if capture_set is not None and lid in capture_set and captured is not None:
                captured[lid] = self._contract_tap(lid, out, apply_bridge=not ablate)

        return out

    def forward_from_stem(
        self,
        anchor: mx.array,
        s0: mx.array,
        *,
        num_passes: Optional[int] = None,
        deep_supervision: Optional[bool] = None,
        decode_passes: Optional[Sequence[int]] = None,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_core: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        stem_captured: Optional[Dict[int, mx.array]] = None,
        ablate_adapters: Optional[bool] = None,
        anchor_only: bool = False,
        force_carry: bool = False,
    ):
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        T = cfg.num_passes if num_passes is None else num_passes
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")
        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1)
        ckpt = bool(self.training and cfg.grad_checkpoint)

        cap_set = set(capture_layers) if capture_layers else None
        captured: Dict[int, mx.array] = dict(stem_captured or {})

        core_outs: List[mx.array] = [s0]
        m_prev = s0
        if T > 1:
            self._set_core_lora_active(not ablate)
            for p in range(1, T):
                is_last = p == T - 1
                out = self._run_core_pass(
                    anchor=anchor,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p - 1,
                    rem_idx=T - 1 - p,
                    pass_caches=[None] * len(self.core_layers),
                    ckpt=ckpt,
                    ablate=ablate,
                    anchor_only=anchor_only,
                    force_carry=force_carry,
                    capture_set=cap_set if is_last else None,
                    captured=captured,
                )
                core_outs.append(out)
                m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits = []
            last_hidden = None
            for p, o in enumerate(core_outs):
                if keep is not None and p not in keep:
                    logits.append(None)
                    continue
                is_final = p == T - 1
                lg, hid = self._head(
                    o,
                    coda_caches=None,
                    ckpt=ckpt,
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    return_hidden=return_hidden and is_final,
                    capture_set=cap_set if is_final else None,
                    captured=captured if is_final else None,
                    apply_bridge=bool(T > 1 and not ablate),
                )
                logits.append(lg)
                if is_final:
                    last_hidden = hid
            hidden_out = last_hidden
        else:
            logits, hidden_out = self._head(
                self._apply_loop_cd(core_outs),
                coda_caches=None,
                ckpt=ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=bool(T > 1 and not ablate),
            )

        return self._pack_outputs(
            logits,
            core_outs=core_outs if return_core else None,
            hidden_out=hidden_out if return_hidden else None,
            captured=captured if capture_layers is not None else None,
        )

    def forward(
        self,
        tokens: Optional[mx.array] = None,
        cache: Optional[List[Any]] = None,
        num_passes: Optional[int] = None,
        input_embeddings: Optional[mx.array] = None,
        deep_supervision: Optional[bool] = None,
        return_core: bool = False,
        return_hidden: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        cache_prelude: bool = False,
        decode_passes: Optional[Sequence[int]] = None,
        cut_frozen: bool = True,
        ablate_adapters: Optional[bool] = None,
        control_t1: Optional[bool] = None,
    ):
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        ctrl_t1 = cfg.control_t1 if control_t1 is None else bool(control_t1)
        if ctrl_t1:
            if cache is None:
                anchor, pre_cap = self.compute_prelude(
                    tokens=tokens,
                    input_embeddings=input_embeddings,
                    capture_layers=[l for l in capture_layers if l < cfg.core_start]
                    if capture_layers is not None
                    else None,
                )
                return self.forward_control_t1(
                    anchor,
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    return_hidden=return_hidden,
                    capture_layers=capture_layers,
                    prelude_captured=pre_cap,
                )
            pre_c, core_c, coda_c = self._split_cache(cache, 1)
            cap_set = set(capture_layers) if capture_layers else None
            captured: Dict[int, mx.array] = {}
            h = self._embed_and_tile(tokens=tokens, input_embeddings=input_embeddings)
            h = self._run_group(
                h,
                self.prelude,
                pre_c,
                input_ids=tokens,
                ckpt=False,
                base_layer_idx=0,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=False,
            )
            self._set_core_lora_active(not ablate)
            max_slot = cfg.max_trained_slot
            for step in self.core_steps:
                step.bind_pass_context(0, 0, max_slot=max_slot)
            out = self._run_group(
                h,
                self.core_layers,
                core_c[0],
                input_ids=None,
                ckpt=False,
                base_layer_idx=cfg.core_start,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=not ablate,
            )
            self._set_coda_lora_active(not ablate)
            logits, hidden_out = self._head(
                out,
                coda_c,
                ckpt=False,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=not ablate,
            )
            return self._pack_outputs(
                logits,
                core_outs=[out] if return_core else None,
                hidden_out=hidden_out if return_hidden else None,
                captured=captured if capture_layers is not None else None,
            )
        T = cfg.num_passes if num_passes is None else num_passes
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")

        if cache_prelude and cache is None:
            anchor, s0, stem_cap = self.compute_stem(
                tokens=tokens,
                input_embeddings=input_embeddings,
                capture_layers=capture_layers
                if T == 1
                else (
                    [l for l in capture_layers if l < cfg.core_start]
                    if capture_layers is not None
                    else None
                ),
            )
            return self.forward_from_stem(
                anchor,
                s0,
                num_passes=T,
                deep_supervision=deep_supervision,
                decode_passes=decode_passes,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_core=return_core,
                return_hidden=return_hidden,
                capture_layers=capture_layers,
                stem_captured=stem_cap,
                ablate_adapters=ablate,
            )

        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1 and cache is None)
        if cache is not None:
            pre_c, core_c, coda_c = self._split_cache(cache, T)
        else:
            pre_c = core_c = coda_c = None

        cap_set = set(capture_layers) if capture_layers else None
        captured: Dict[int, mx.array] = {}

        h = self._embed_and_tile(tokens=tokens, input_embeddings=input_embeddings)
        ckpt = bool(self.training and cfg.grad_checkpoint and cache is None)

        h = self._run_group(
            h,
            self.prelude,
            pre_c or [None] * len(self.prelude),
            input_ids=tokens,
            ckpt=False,
            base_layer_idx=0,
            capture_set=cap_set,
            captured=captured,
        )
        if self.training and cut_frozen:
            h = mx.stop_gradient(h)
        anchor = h

        core_outs: List[mx.array] = []
        m_prev = None
        need_layer_taps = T > 1 and cfg.mixer_source == "layer_tap"
        prev_taps: Optional[List[mx.array]] = None
        for p in range(T):
            pass_caches = (
                core_c[p] if core_c is not None else [None] * len(self.core_layers)
            )
            is_last_pass = p == T - 1
            pass_cap = cap_set if is_last_pass else None

            if p == 0:
                self._set_core_lora_active(False)
                if need_layer_taps:
                    ssm_m0 = self._ssm_mask(anchor, self.core_layers, pass_caches)
                    out = anchor
                    cur_taps: List[mx.array] = []
                    for i0, (lyr0, c0) in enumerate(zip(self.core_layers, pass_caches)):
                        cur_taps.append(out)
                        out = lyr0(out, input_ids=None, ssm_mask=ssm_m0, cache=c0)
                        lid0 = cfg.core_start + i0
                        if pass_cap is not None and lid0 in pass_cap:
                            captured[lid0] = self._contract_tap(lid0, out, apply_bridge=False)
                    prev_taps = cur_taps
                else:
                    out = self._run_group(
                        anchor,
                        self.core_layers,
                        pass_caches,
                        input_ids=None,
                        ckpt=False,
                        base_layer_idx=cfg.core_start,
                        capture_set=pass_cap,
                        captured=captured,
                        apply_bridge=False,
                    )
                if self.training and cut_frozen:
                    out = mx.stop_gradient(out)
            else:
                self._set_core_lora_active(not ablate)
                cur_taps = [] if need_layer_taps else None
                out = self._run_core_pass(
                    anchor=anchor,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p - 1,
                    rem_idx=T - 1 - p,
                    pass_caches=pass_caches,
                    ckpt=ckpt,
                    ablate=ablate,
                    prev_taps=prev_taps,
                    next_taps_out=cur_taps,
                    capture_set=pass_cap,
                    captured=captured,
                )
                if cur_taps is not None:
                    prev_taps = cur_taps
            core_outs.append(out)
            m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits = []
            last_hidden = None
            for p, o in enumerate(core_outs):
                if keep is not None and p not in keep:
                    logits.append(None)
                    continue
                is_final = p == T - 1
                lg, hid = self._head(
                    o,
                    coda_c,
                    ckpt,
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    return_hidden=return_hidden and is_final,
                    capture_set=cap_set if is_final else None,
                    captured=captured if is_final else None,
                    apply_bridge=bool(T > 1 and not ablate),
                )
                logits.append(lg)
                if is_final:
                    last_hidden = hid
            hidden_out = last_hidden
        else:
            logits, hidden_out = self._head(
                self._apply_loop_cd(core_outs),
                coda_c,
                ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                capture_set=cap_set,
                captured=captured,
                apply_bridge=bool(T > 1 and not ablate),
            )

        return self._pack_outputs(
            logits,
            core_outs=core_outs if return_core else None,
            hidden_out=hidden_out if return_hidden else None,
            captured=captured if capture_layers is not None else None,
        )

    def _apply_loop_cd(
        self, core_outs: List[mx.array], *, thinking: Optional[bool] = None
    ) -> mx.array:
        """Ratio-preserving inference-time LoopCD-Hidden across all 4 HC streams."""
        final = core_outs[-1]
        is_thinking = self.cfg.loop_cd_thinking if thinking is None else bool(thinking)
        if self.training or not is_thinking or len(core_outs) < 2 or self.cfg.loop_cd_omega == 0.0:
            return final
        ref = core_outs[0] if self.cfg.loop_cd_ref == "first" else core_outs[-2]
        mf = final.astype(mx.float32)
        rf = ref.astype(mx.float32)
        h_cd = mf + float(self.cfg.loop_cd_omega) * (mf - rf)
        if self.cfg.loop_cd_rms_match:
            if self.cfg.loop_cd_rms_mode == "per_stream":
                hc = int(getattr(self.args, "hc_count", 4))
                h_cd = _rms_match_per_stream(h_cd, mf, hc)
            else:
                h_cd = _rms_match(h_cd, mf)
        return h_cd.astype(final.dtype)

    @staticmethod
    def _pack_outputs(logits, *, core_outs=None, hidden_out=None, captured=None):
        extras = []
        if core_outs is not None:
            extras.append(core_outs)
        if hidden_out is not None:
            extras.append(hidden_out)
        if captured is not None:
            extras.append(captured)
        if not extras:
            return logits
        return (logits, *extras)

    def _head(
        self,
        h: mx.array,
        coda_caches,
        ckpt: bool,
        *,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        capture_set: Optional[set] = None,
        captured: Optional[Dict[int, mx.array]] = None,
        apply_bridge: bool = True,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        caches = coda_caches if coda_caches is not None else [None] * len(self.coda)
        h = self._run_group(
            h,
            self.coda,
            caches,
            input_ids=None,
            ckpt=ckpt,
            base_layer_idx=self.cfg.core_end,
            capture_set=capture_set,
            captured=captured,
            apply_bridge=apply_bridge,
        )
        # Contract sliced rows [B, S_slice, 10240] -> [B, S_slice, 2560] for lm_head,
        # while keeping full un-sliced widened stream ``h`` [B, S, 10240] for Qwen4ExpMTP!
        h_sliced = h if logit_slice is None else h[:, logit_slice, :]
        if ckpt and coda_caches is None:
            mixed = checkpoint_module(self.hyper_connection_mixer)(h_sliced)
        else:
            mixed = self.hyper_connection_mixer(h_sliced)
        out = mixed if skip_lm_head else self._project_logits(mixed)
        if not return_hidden:
            return out, None
        return out, h

    def mtp_forward(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        mtp_cache: Optional[List[Any]] = None,
        *,
        pos_offset: int = 1,
        logit_slice: Optional[slice] = None,
        return_normed: bool = False,
        return_hidden: bool = False,
    ):
        """Predict token ``t + 2`` from widened 4-stream state ``h_t`` + token ``t + 1``.

        Row ``r`` (``h_r``, ``tok_{r+1}``) rotates at ``pos = pos_offset + r``
        (``pos_offset = 1`` on full-prefix prefill/training, matching ground-truth
        ``Qwen4Exp`` MTP). Pass ``logit_slice`` during training to run QSA over
        0-aligned 4-token blocks and slice *before* ``lm_head``.
        """
        if self.mtp is None:
            raise RuntimeError("No MTP module attached; call attach_mtp() first.")
        tok_emb = mx.stop_gradient(self.embed_tokens(mx.stop_gradient(next_token_ids)))
        use_ckpt = bool(self.training and self.cfg.grad_checkpoint and mtp_cache is None)
        if use_ckpt:
            h_in = self.mtp.prepare_inputs(hidden_states, tok_emb)
            layer0 = self.mtp.layers[0]
            h_mtp = checkpoint_module(
                layer0,
                lambda x_in, _l=layer0, _po=pos_offset: _l(
                    x_in, input_ids=None, ssm_mask=None, cache=None, pos_offset=_po
                ),
            )(h_in)
        else:
            h_mtp = self.mtp.fuse_and_run(
                hidden_states, tok_emb, mtp_cache, pos_offset=pos_offset
            )
        h_s = h_mtp if logit_slice is None else h_mtp[:, logit_slice, :]
        mixed = self.mtp.hyper_connection_mixer(h_s)
        if return_normed:
            return (mixed, h_mtp) if return_hidden else mixed
        logits = self._project_logits(mixed)
        return (logits, h_mtp) if return_hidden else logits

    def __call__(
        self,
        tokens=None,
        cache=None,
        input_embeddings=None,
        deep_supervision=False,
        num_passes=None,
        return_core=False,
        return_hidden=False,
        capture_layers=None,
        logit_slice=None,
        skip_lm_head=False,
        cache_prelude=False,
        decode_passes=None,
        cut_frozen=True,
        ablate_adapters=None,
        control_t1=None,
    ):
        return self.forward(
            tokens,
            cache=cache,
            num_passes=num_passes,
            input_embeddings=input_embeddings,
            deep_supervision=deep_supervision,
            return_core=return_core,
            return_hidden=return_hidden,
            capture_layers=capture_layers,
            logit_slice=logit_slice,
            skip_lm_head=skip_lm_head,
            cache_prelude=cache_prelude,
            decode_passes=decode_passes,
            cut_frozen=cut_frozen,
            ablate_adapters=ablate_adapters,
            control_t1=control_t1,
        )

    def gate_diagnostics(self) -> Dict[str, float]:
        """Compute live 4-stream inter-pass gate openness & LoRA RMS diagnostics."""
        st = self.trainable_state()
        out: Dict[str, float] = {}
        if "workspace_entry.g_state_base" in st:
            gs = st["workspace_entry.g_state_base"].astype(mx.float32)
            gm = st["workspace_entry.g_mix_base"].astype(mx.float32)
            if "workspace_entry.g_state_pass" in st:
                gs = (
                    gs
                    + st["workspace_entry.g_state_pass"][0].astype(mx.float32)
                    + st["workspace_entry.g_state_rem"][0].astype(mx.float32)
                )
                gm = (
                    gm
                    + st["workspace_entry.g_mix_pass"][0].astype(mx.float32)
                    + st["workspace_entry.g_mix_rem"][0].astype(mx.float32)
                )
            tgs = mx.abs(mx.tanh(gs))
            tgm = mx.abs(mx.tanh(gm)) if self.cfg.delta_rms_match else mx.abs(gm)
            mx.eval(tgs, tgm)
            out["mean_abs_tanh_gs"] = round(float(mx.mean(tgs).item()), 5)
            out["max_abs_tanh_gs"] = round(float(mx.max(tgs).item()), 5)
            out["mean_abs_gm"] = round(float(mx.mean(tgm).item()), 5)
        gammas = []
        for i in range(len(self.core_steps)):
            gk = f"core_steps.{i}.mixer.gamma"
            if gk in st:
                g = st[gk].astype(mx.float32)
                pk = f"core_steps.{i}.mixer.gamma_pass"
                if pk in st:
                    g = (
                        g
                        + st[pk][0].astype(mx.float32)
                        + st[f"core_steps.{i}.mixer.gamma_rem"][0].astype(mx.float32)
                    )
                gammas.append(mx.mean(mx.abs(mx.tanh(g) if self.cfg.delta_rms_match else g)))
        if gammas:
            g_mean = sum(gammas) / len(gammas)
            mx.eval(g_mean)
            out["mean_abs_gamma"] = round(float(g_mean.item()), 5)
        lora_bs = [
            mx.sqrt(mx.mean(v.astype(mx.float32) ** 2))
            for k, v in st.items()
            if k.endswith(".lora_b")
        ]
        if lora_bs:
            lb = sum(lora_bs) / len(lora_bs)
            mx.eval(lb)
            out["mean_lora_b_rms"] = round(float(lb.item()), 6)
        return out

    # -------------------------------------------------------------- adapters
    def trainable_state(self) -> dict:
        return dict(tree_flatten(self.trainable_parameters()))

    def num_trainable_parameters(self) -> int:
        return sum(v.size for v in self.trainable_state().values())

    @staticmethod
    def is_no_weight_decay_key(key: str) -> bool:
        no_wd_parts = (
            "norm",
            "gamma",
            "delta_kappa",
            "dkappa_",
            "g_state",
            "g_mix",
            "pass_delta",
            "rem_delta",
            "residual_gates",
        )
        return any(part in key for part in no_wd_parts)

    def save_adapters(self, path: str | Path, extra: Optional[dict] = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path), self.trainable_state())
        meta = {
            "version": 3,
            "arch": "qwen4_exp",
            "loop_config": asdict(self.cfg),
        }
        if extra:
            meta.update(extra)
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)

    @staticmethod
    def _convert_v1_weights_to_v3(
        raw_weights: Dict[str, mx.array], core_start: int, core_end: int
    ) -> Dict[str, mx.array]:
        """Convert ``looped-qwen4-exp-v1`` safetensors into ``LoopedQwen38Flash`` v3 layout."""
        if not any(k.startswith("cross_pass_mixers.") or k.startswith("layers.") for k in raw_weights):
            return raw_weights
        out: Dict[str, mx.array] = {}
        router_sub = "mlp.gate.lora_proj."
        for k, v in raw_weights.items():
            vf = v.astype(mx.float32)
            if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
                out[k] = vf
            elif k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
                out[k] = vf.reshape(-1) + 1.0
            elif k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
                out[k] = vf.reshape(-1)
            elif k in (
                "workspace_entry.g_state_pass",
                "workspace_entry.g_state_rem",
                "workspace_entry.g_mix_pass",
                "workspace_entry.g_mix_rem",
            ):
                out[k] = vf.reshape(vf.shape[0], -1)
            elif k.startswith("cross_pass_mixers."):
                parts = k.split(".")
                lid = int(parts[1])
                rest = ".".join(parts[2:])
                pfx = f"core_steps.{lid - core_start}.mixer."
                if rest == "norm.weight":
                    out[pfx + rest] = vf.reshape(-1) + 1.0
                elif rest in ("gamma", "delta_kappa"):
                    out[pfx + rest] = vf.reshape(-1)
                elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                    out[pfx + rest] = vf.reshape(vf.shape[0], -1)
                else:
                    out[pfx + rest] = vf
            elif k.startswith("layers."):
                parts = k.split(".")
                lid = int(parts[1])
                rest = ".".join(parts[2:])
                if rest.startswith(router_sub):
                    rest = "mlp.gate." + rest[len(router_sub) :]
                if core_start <= lid < core_end:
                    out[f"core_steps.{lid - core_start}.layer.{rest}"] = vf
                else:
                    out[f"coda.{lid - core_end}.{rest}"] = vf
            else:
                out[k] = vf
        return out

    @staticmethod
    def _convert_mlx_serve_sidecar_to_v3(
        raw_weights: Dict[str, mx.array],
        core_start: int,
        max_extra: int,
        *,
        delta_rms_match: bool,
        sushi_compat: bool = False,
    ) -> Dict[str, mx.array]:
        """Convert pre-folded ``mlx_serve_looped_qwen4_exp_v1`` sidecar (`loop_adapter_mlx.safetensors`)
        into ``LoopedQwen38Flash`` zero-LoRA / bridge layout.
        """
        if "workspace_entry.entry_a_t" not in raw_weights:
            return raw_weights

        def _safe_atanh(x: mx.array) -> mx.array:
            xc = mx.clip(x.astype(mx.float32), -0.999999, 0.999999)
            return 0.5 * mx.log((1.0 + xc) / (1.0 - xc))

        out: Dict[str, mx.array] = {}
        out["workspace_entry.entry_a"] = raw_weights["workspace_entry.entry_a_t"].astype(mx.float32).T
        out["workspace_entry.entry_b"] = raw_weights["workspace_entry.entry_b_t"].astype(mx.float32).T
        out["workspace_entry.norm_a.weight"] = raw_weights["workspace_entry.norm_a.weight"].astype(mx.float32).reshape(-1) + 1.0
        out["workspace_entry.norm_s.weight"] = raw_weights["workspace_entry.norm_s.weight"].astype(mx.float32).reshape(-1) + 1.0

        pass_ids = sorted(
            int(k.split(".")[1])
            for k in raw_weights
            if k.startswith("pass.") and k.endswith(".workspace_entry.gs_tanh")
        )
        d_flat = int(out["workspace_entry.norm_a.weight"].shape[0])
        out["workspace_entry.g_state_base"] = mx.zeros((d_flat,), dtype=mx.float32)
        out["workspace_entry.g_mix_base"] = mx.zeros((d_flat,), dtype=mx.float32)
        if max_extra > 0:
            gs_rows = [mx.zeros((d_flat,), dtype=mx.float32) for _ in range(max_extra)]
            gm_rows = [mx.zeros((d_flat,), dtype=mx.float32) for _ in range(max_extra)]
            for p in pass_ids:
                if 0 <= p - 1 < max_extra:
                    gs_rows[p - 1] = _safe_atanh(raw_weights[f"pass.{p}.workspace_entry.gs_tanh"].reshape(-1))
                    gm_raw = raw_weights[f"pass.{p}.workspace_entry.gm"].astype(mx.float32).reshape(-1)
                    gm_rows[p - 1] = _safe_atanh(gm_raw) if (sushi_compat and delta_rms_match) else gm_raw
            out["workspace_entry.g_state_pass"] = mx.stack(gs_rows, axis=0)
            out["workspace_entry.g_state_rem"] = mx.zeros((max_extra, d_flat), dtype=mx.float32)
            out["workspace_entry.g_mix_pass"] = mx.stack(gm_rows, axis=0)
            out["workspace_entry.g_mix_rem"] = mx.zeros((max_extra, d_flat), dtype=mx.float32)

        mixer_lids = sorted(
            int(k.split(".")[1])
            for k in raw_weights
            if k.startswith("mixer.") and k.endswith(".norm.weight")
        )
        for lid in mixer_lids:
            pfx = f"core_steps.{lid - core_start}.mixer."
            out[pfx + "norm.weight"] = raw_weights[f"mixer.{lid}.norm.weight"].astype(mx.float32).reshape(-1) + 1.0
            out[pfx + "mix_a"] = raw_weights[f"mixer.{lid}.mix_a_t"].astype(mx.float32).T
            out[pfx + "mix_b"] = raw_weights[f"mixer.{lid}.mix_b_t"].astype(mx.float32).T
            out[pfx + "gamma"] = mx.zeros((d_flat,), dtype=mx.float32)
            out[pfx + "delta_kappa"] = mx.zeros((d_flat,), dtype=mx.float32)
            if max_extra > 0:
                g_rows = [mx.zeros((d_flat,), dtype=mx.float32) for _ in range(max_extra)]
                dk_rows = [mx.zeros((d_flat,), dtype=mx.float32) for _ in range(max_extra)]
                for p in pass_ids:
                    if 0 <= p - 1 < max_extra:
                        g_raw = raw_weights[f"pass.{p}.mixer.{lid}.gamma"].astype(mx.float32).reshape(-1)
                        opd = raw_weights[f"pass.{p}.mixer.{lid}.one_plus_dkappa"].astype(mx.float32).reshape(-1)
                        g_rows[p - 1] = _safe_atanh(g_raw) if (sushi_compat and delta_rms_match) else g_raw
                        dk_rows[p - 1] = _safe_atanh(opd - 1.0) if (sushi_compat and delta_rms_match) else (opd - 1.0)
                out[pfx + "gamma_pass"] = mx.stack(g_rows, axis=0)
                out[pfx + "gamma_rem"] = mx.zeros((max_extra, d_flat), dtype=mx.float32)
                out[pfx + "dkappa_pass"] = mx.stack(dk_rows, axis=0)
                out[pfx + "dkappa_rem"] = mx.zeros((max_extra, d_flat), dtype=mx.float32)
        return out

    def load_adapters(self, path: str | Path, strict: bool = True):
        p_obj = Path(path)
        sushi_compat = False
        if p_obj.is_dir():
            cand_st = p_obj / "loop_adapter_mlx.safetensors"
            cand_js = p_obj / "loop_adapter_mlx.json"
            if cand_js.is_file():
                sushi_compat = bool(json.loads(cand_js.read_text(encoding="utf-8")).get("sushi_compat", False))
            p_obj = cand_st
        elif p_obj.with_suffix(".json").is_file():
            try:
                sushi_compat = bool(json.loads(p_obj.with_suffix(".json").read_text(encoding="utf-8")).get("sushi_compat", False))
            except Exception:
                pass
        loaded = dict(mx.load(str(p_obj)))
        max_extra = (self.cfg.max_passes - 1) if self.cfg.per_pass_conditioning else 0
        if "workspace_entry.entry_a_t" in loaded:
            raw_weights = self._convert_mlx_serve_sidecar_to_v3(
                loaded,
                self.cfg.core_start,
                max_extra,
                delta_rms_match=self.cfg.delta_rms_match,
                sushi_compat=sushi_compat,
            )
        else:
            raw_weights = self._convert_v1_weights_to_v3(
                loaded, self.cfg.core_start, self.cfg.core_end
            )
        current = self.trainable_state()
        if strict:
            missing = set(current) - set(raw_weights)
            unexpected = {
                k
                for k in (set(raw_weights) - set(current))
                if self.cfg.enable_dflash_bridges or not k.startswith("dflash_bridges.")
            }
            if missing or unexpected:
                raise ValueError(
                    f"adapter mismatch: missing={sorted(missing)[:5]} "
                    f"unexpected={sorted(unexpected)[:5]}"
                )
            for k, v in raw_weights.items():
                if k in current and v.shape != current[k].shape:
                    raise ValueError(
                        f"adapter shape mismatch for {k!r}: ckpt={tuple(v.shape)} model={tuple(current[k].shape)}"
                    )
        filtered = [
            (k, v.astype(current[k].dtype))
            for k, v in raw_weights.items()
            if k in current and v.shape == current[k].shape
        ]
        self._mark_adapters_dirty()
        self.load_weights(filtered, strict=False)
        mx.eval(self.trainable_parameters())


Qwen4MoeLoopConfig = FlashLoopConfig
LoopedQwen4Moe = LoopedQwen38Flash
