"""Opt-in Fast-Slow ("Thinking Fast and Slow") extension for `vllm_looped_qwen38`.

When `VLLM_FAST_SLOW_SIDECAR` points to a `fast-slow-qwen4-v1` `.safetensors` file
and `VLLM_FAST_SLOW_GEAR=fast`, replaces the dropped `L12..L38` routed 512-expert MoE
blocks on `LoopedQwen4ExpModel` / `LoopedQwen4MoeModel` (`T=1`) with a CUDA-Graph-exact
`FastGearSharedPlusCompMoeBlock` that:
  1. Completely omits the 512-expert router + permute + FP8 grouped-GEMM + unpermute
     from the captured `FULL_DECODE_ONLY` CUDA graph;
  2. Preserves 100% of Gated DeltaNet recurrent states, QSA sparse-attention KV caches,
     and each layer's gated `shared_expert` (`Qwen3NextMLP` with internal `expert_gate`);
  3. Adds the trained zero-drift `SkipGatedCompensator` (`(1 - 0) * DeltaComp(x)`).

When `VLLM_FAST_SLOW_SIDECAR` is unset (the default), this module is a pure no-op.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn


class VllmSkipCompensator(nn.Module):
    """Inference-time `SkipGatedCompensator` matching `fast_slow_qwen4.SkipGatedCompensator`."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        alpha: float,
        *,
        norm_w: torch.Tensor,
        down_w: torch.Tensor,
        up_w: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.scale = float(alpha) / float(max(1, rank))
        self.eps = 1e-6
        self.register_buffer("norm_w", norm_w.to(device=device, dtype=dtype), persistent=False)
        self.register_buffer("down_w", down_w.to(device=device, dtype=dtype), persistent=False)
        self.register_buffer("up_w", up_w.to(device=device, dtype=dtype), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        xn = (xf * rms).to(self.down_w.dtype) * self.norm_w
        h = F.silu(F.linear(xn, self.down_w))
        out = F.linear(h, self.up_w) * self.scale
        return out.to(orig_dtype)


class FastGearSharedPlusCompMoeBlock(nn.Module):
    """CUDA-Graph-compatible Fast-Gear replacement for `Qwen4ExpSparseMoeBlock`.

    Executes ONLY the layer's `shared_expert` (which in vLLM `Qwen3NextMLP` already
    applies `sigmoid(shared_expert_gate(x))`) plus the trained `VllmSkipCompensator`,
    physically omitting the 512 routed experts from the captured CUDA graph.
    """

    def __init__(self, orig_moe: nn.Module, comp: Optional[VllmSkipCompensator]) -> None:
        super().__init__()
        self.shared_expert = getattr(orig_moe, "shared_expert", None)
        self.shared_expert_gate = getattr(orig_moe, "shared_expert_gate", None)
        self.is_sequence_parallel = bool(getattr(orig_moe, "is_sequence_parallel", False))
        if self.is_sequence_parallel:
            raise ValueError("FastGearSharedPlusCompMoeBlock requires sequence_parallel=False")
        if self.shared_expert is None:
            raise ValueError(
                "FastGearSharedPlusCompMoeBlock requires unfused `orig_moe.shared_expert` "
                "(disable fused shared expert or run TP=1 standard FP8)."
            )
        self.comp = comp
        # Check whether `shared_expert` already owns `expert_gate` internally (vLLM Qwen3NextMLP)
        self._se_has_internal_gate = getattr(self.shared_expert, "expert_gate", None) is not None

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_dim = orig_shape[-1]
        flat_x = hidden_states.view(-1, hidden_dim)

        out = self.shared_expert(flat_x)
        if (not self._se_has_internal_gate) and self.shared_expert_gate is not None:
            gate_out = self.shared_expert_gate(flat_x)
            if isinstance(gate_out, tuple):
                gate_out = gate_out[0]
            out = torch.sigmoid(gate_out) * out

        if self.comp is not None:
            out = out + self.comp(flat_x)
        return out.view(orig_shape)


def maybe_attach_fast_slow_gear(model: nn.Module) -> int:
    """Opt-in attachment invoked at the end of `_LoopedQwen4Model.__init__` / weight load.

    Environment variables:
      * `VLLM_FAST_SLOW_SIDECAR`: path to `ckpt_*.safetensors` (`fast-slow-qwen4-v1`)
      * `VLLM_FAST_SLOW_GEAR`: `"fast"` to enable static CUDA-Graph routed-MoE bypass,
        `"normal"` / `""` to leave all layers untouched (`0.000000` drift).
      * `VLLM_FAST_SLOW_DROP_LAYERS`: optional comma-separated override of layer indices
        (defaults to `fast_gear_dropped_routed` in the sidecar JSON, or top-K thresholded
        router biases if dynamic sidecar is given).
    """
    sidecar = os.environ.get("VLLM_FAST_SLOW_SIDECAR", "").strip()
    gear = os.environ.get("VLLM_FAST_SLOW_GEAR", "").strip().lower()
    if not sidecar or gear != "fast":
        return 0

    ckpt_path = Path(sidecar)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"VLLM_FAST_SLOW_SIDECAR not found: {ckpt_path}")
    meta_path = ckpt_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    fs_cfg = meta.get("fast_slow_config", {})

    sd = st_torch.load_file(str(ckpt_path), device="cpu")
    override_str = os.environ.get("VLLM_FAST_SLOW_DROP_LAYERS", "").strip()
    if override_str:
        drop_set: Set[int] = {int(x.strip()) for x in override_str.split(",") if x.strip()}
    else:
        drop_set = {int(x) for x in fs_cfg.get("fast_gear_dropped_routed", [])}
        if not drop_set:
            # Fallback for dynamic sidecars: drop layers whose learned router output bias is negative.
            for k, tensor in sd.items():
                if k.startswith("routed_routers.") and k.endswith(".up.bias") and float(tensor.reshape(-1)[0].item()) < 0.0:
                    parts = k.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        drop_set.add(int(parts[1]))

    if not drop_set:
        return 0
    comp_rank = int(fs_cfg.get("comp_rank", 32))
    comp_alpha = float(fs_cfg.get("comp_alpha", 64.0))
    hidden_size = int(fs_cfg.get("hidden_size", 2048))

    dev = next(model.parameters()).device
    n_wrapped = 0
    for lid in sorted(drop_set):
        if lid < 0 or lid >= len(model.layers):
            continue
        layer = model.layers[lid]
        orig_mlp = getattr(layer, "mlp", None)
        if orig_mlp is None or isinstance(orig_mlp, FastGearSharedPlusCompMoeBlock):
            continue
        comp: Optional[VllmSkipCompensator] = None
        nk = f"compensators.{lid}.norm.weight"
        dk = f"compensators.{lid}.down.weight"
        uk = f"compensators.{lid}.up.weight"
        if nk in sd and dk in sd and uk in sd:
            comp = VllmSkipCompensator(
                hidden_size,
                comp_rank,
                comp_alpha,
                norm_w=sd[nk],
                down_w=sd[dk],
                up_w=sd[uk],
                device=dev,
            )
        layer.mlp = FastGearSharedPlusCompMoeBlock(orig_mlp, comp)
        n_wrapped += 1
    if n_wrapped > 0:
        print(
            f"[fast_slow_ext] Attached FastGearSharedPlusCompMoeBlock on {n_wrapped} layers: {sorted(drop_set)}",
            flush=True,
        )
    return n_wrapped
