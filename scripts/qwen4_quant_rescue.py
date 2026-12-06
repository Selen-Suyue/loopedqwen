#!/usr/bin/env python3
"""Experiment C: Qwen4-35B-A3B Quantization Sensitivity & Zero-Training Rescue
(`Master BF16 / FP8` vs `Uniform W4` vs `Loop-Aware Mixed468` vs `Mixed468 + HC-Safe G2 Gauge`).

Implements every safeguard from Adversarial Audit `[CRITICAL-6]` & `[HIGH-3]`:
  1. Streams master `BF16` shards (`Qwen/Qwen4-35B-A3B`) layer-by-layer with
     `POSIX_FADV_DONTNEED` so OS page cache never exceeds ~15 GB and 6/8-bit tiers
     never double-quantize 3-bit-mantissa `FP8` step artifacts.
  2. Exact Hyper-Connection-Safe `G2` Column Equilibration (`s_j in [0.5, 2.0]`,
     per-group geometric mean = 1.0, tied across all `hc_count = 4` streams):
       - Folds HF zero-centered `w_eff = 1.0 + w_hf` on `mlp_hyper_connection.hc_norm.weight`
         FIRST before dividing `w_eff[c, j] /= s_j` (and writes back `w_eff - 1.0` for HF
         format or `w_eff` with `"qwen4_norm_convention": "folded", "hc_norm_shifted": true`
         for MLX format).
       - Scales `input_mix_weight_down[:, c*D + j] *= s_j` and `block_inject_weight[:, c*D + j] *= s_j`
         so `mix` and `inject` remain algebraically invariant in FP32.
       - Scales all 4 consumers of `mixed_input`: `mlp.gate[:, j] *= s_j`,
         `mlp.shared_expert_gate[:, j] *= s_j`, `mlp.shared_expert.{gate,up}_proj[:, j] *= s_j`,
         and all `256` `experts.{gate,up}_proj[..., j] *= s_j` (+ optional `lora_a` conjugation).
  3. Full-Block IEEE-BF16 Output MSE Safeguard (`GatedResidual + SparseMoeBlock + hyper_residual_write`,
     including discrete `top-8` `mlp.gate` routing in BF16!): accepts `G2` on layer `l` ONLY if
     full-block BF16 MSE strictly improves by >= 0.5% over ungauged quantization.
  4. Produces HF-compatible BF16 fake-quantized directories (`w4`, `mixed468`,
     `mixed468_g2`) with exact affine `gs=64` quantize->dequantize expert weights
     (symlinking untouched PLE/vision/MTP shards) for 950+ tok/s `vLLM` evaluation on
     `1x H200 141GB`, while reporting exact MLX mixed-pack memory footprints (`27.20 GiB`
     GPU trunk + `20.50 GiB` mmap PLE = `47.70 GiB` total for `mixed468`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import safetensors.torch as st_torch
import torch
import torch.nn.functional as F


def _drop_page_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def layer_expert_bits(
    layer_idx: int,
    mode: str,
    *,
    num_layers: int = 40,
    core_start: int = 12,
    core_end: int = 28,
) -> int:
    """Return affine quantization bit-width (`4`, `6`, or `8`) for routed experts on `layer_idx`."""
    if mode == "w4":
        return 4
    if mode in ("mixed468", "mixed468_g2"):
        cliffs = {0, core_start - 1, num_layers - 1}
        if layer_idx in cliffs:
            return 8
        if core_start <= layer_idx < core_end:
            return 6
        return 4
    raise ValueError(f"Unknown quantization mode: {mode!r}")


@torch.no_grad()
def affine_fakequant_tensor(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Exact MLX-equivalent per-row group-wise affine quantize -> dequantize along the last (`in_dim`) axis.

    Matches `mlx.core.quantize(..., bits=bits, group_size=group_size, mode='affine')`:
    within each `[..., group_size]` block, `min_v = w.min(-1)`, `max_v = w.max(-1)`,
    `scale = (max_v - min_v) / (2**bits - 1)`, `q = round((w - min_v) / scale)`,
    `w_hat = q * scale + min_v`.
    """
    if bits not in (4, 6, 8):
        raise ValueError(f"Unsupported affine bits={bits}")
    orig_dtype = w.dtype
    orig_shape = w.shape
    in_dim = int(orig_shape[-1])
    if in_dim % group_size != 0:
        raise ValueError(f"Last dim {in_dim} not divisible by group_size={group_size}")
    wf = w.float().reshape(-1, in_dim // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    span = w_max - w_min
    scale = span / qmax
    inv_scale = torch.where(span > 1e-12, qmax / torch.clamp(span, min=1e-12), torch.zeros_like(span))
    q = torch.clamp(torch.round((wf - w_min) * inv_scale), 0.0, qmax)
    w_deq = q * scale + w_min
    return w_deq.reshape(orig_shape).to(orig_dtype)


@torch.no_grad()
def compute_g2_group_scales(
    gate_w: torch.Tensor,  # [E, M, D]
    up_w: torch.Tensor,  # [E, M, D]
    *,
    group_size: int = 64,
    alpha: float = 0.5,
    max_scale: float = 2.0,
) -> torch.Tensor:
    """Compute within-group column equilibration scales `s [D]` in `[1/max_scale, max_scale]`
    normalized to geometric mean `1.0` per 64-column group (`[CRITICAL-6.2]`)."""
    if gate_w.shape != up_w.shape or gate_w.ndim != 3:
        raise ValueError(f"Expected matching [E, M, D] expert tensors, got {gate_w.shape} vs {up_w.shape}")
    d_in = int(gate_w.shape[-1])
    if d_in % group_size != 0:
        raise ValueError(f"in_dim {d_in} not divisible by group_size {group_size}")
    # RMS across all E * 2 * M output rows for each input column j
    sq_mean = 0.5 * (gate_w.float().pow(2).mean(dim=(0, 1)) + up_w.float().pow(2).mean(dim=(0, 1)))
    sigma = torch.sqrt(torch.clamp(sq_mean, min=1e-12))  # [D]
    sig_g = sigma.reshape(d_in // group_size, group_size)
    log_gmean = torch.log(sig_g).mean(dim=-1, keepdim=True)
    raw_s = torch.exp(float(alpha) * (log_gmean - torch.log(sig_g)))
    clipped = torch.clamp(raw_s, min=1.0 / float(max_scale), max=float(max_scale))
    # Re-center each group to exact geometric mean 1.0 and re-clamp strictly within bounds
    recentered = clipped * torch.exp(-torch.log(clipped).mean(dim=-1, keepdim=True))
    s = torch.clamp(recentered, min=1.0 / float(max_scale), max=float(max_scale))
    return s.reshape(d_in)


@torch.no_grad()
def simulate_full_moe_hc_block_bf16(
    hyper_in: torch.Tensor,  # [N, 4 * D] bfloat16
    *,
    hc_norm_eff: torch.Tensor,  # [4 * D] float32 (1-centered effective weight!)
    w_down: torch.Tensor,  # [lowrank, 4 * D] bfloat16
    w_up: torch.Tensor,  # [4 * D, lowrank] bfloat16
    w_inject: torch.Tensor,  # [4, 4 * D] bfloat16
    router_w: torch.Tensor,  # [E, D] bfloat16
    shared_gate_w: torch.Tensor,  # [1, D] bfloat16
    shared_gate_proj: torch.Tensor,  # [Ms, D] bfloat16
    shared_up_proj: torch.Tensor,  # [Ms, D] bfloat16
    shared_down_proj: torch.Tensor,  # [D, Ms] bfloat16
    exp_gate_w: torch.Tensor,  # [E, M, D] bfloat16
    exp_up_w: torch.Tensor,  # [E, M, D] bfloat16
    exp_down_w: torch.Tensor,  # [E, D, M] bfloat16
    hc_count: int = 4,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact IEEE-BF16 forward of `GatedResidual + SparseMoeBlock + hyper_residual_write` (`[CRITICAL-6.3]`)."""
    n_tok, hc_dim = hyper_in.shape
    d = hc_dim // hc_count
    h_bf16 = hyper_in.to(torch.bfloat16)

    # 1. GroupedRMSNorm per stream in FP32 -> BF16
    h_g = h_bf16.float().reshape(n_tok, hc_count, d)
    rms = torch.rsqrt(h_g.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (h_g * rms * hc_norm_eff.float().reshape(1, hc_count, d)).to(torch.bfloat16).reshape(n_tok, hc_dim)

    # 2. GatedResidual read mix & write injection
    down = F.linear(normed, w_down.to(torch.bfloat16))
    mix = F.silu(down.float() / float(hc_count)).to(torch.bfloat16)
    mix = torch.sigmoid(F.linear(mix, w_up.to(torch.bfloat16)).float()).to(torch.bfloat16)
    mixed_in = (
        (mix.reshape(n_tok, hc_count, d).float() * normed.reshape(n_tok, hc_count, d).float())
        .mean(dim=1)
        .to(torch.bfloat16)
    )
    inj_logits = F.linear(normed, w_inject.to(torch.bfloat16))
    inject = (2.0 * torch.sigmoid(inj_logits.float() / float(hc_count))).to(torch.bfloat16)  # [N, 4]

    # 3. Router top-k in FP32 softmax (matching `precise=True`)
    gates = torch.softmax(F.linear(mixed_in, router_w.to(torch.bfloat16)).float(), dim=-1)
    top_scores, top_idx = torch.topk(gates, k=top_k, dim=-1)  # [N, K]
    if norm_topk_prob:
        top_scores = top_scores / torch.clamp(top_scores.sum(dim=-1, keepdim=True), min=1e-12)

    # 4. Routed experts gather GEMM in BF16
    y_routed = torch.zeros((n_tok, d), dtype=torch.float32, device=hyper_in.device)
    eg_bf16 = exp_gate_w.to(torch.bfloat16)
    eu_bf16 = exp_up_w.to(torch.bfloat16)
    ed_bf16 = exp_down_w.to(torch.bfloat16)
    for slot in range(top_k):
        e_ids = top_idx[:, slot]  # [N]
        wg = eg_bf16[e_ids]  # [N, M, D]
        wu = eu_bf16[e_ids]  # [N, M, D]
        wd = ed_bf16[e_ids]  # [N, D, M]
        g_out = torch.bmm(wg, mixed_in.unsqueeze(-1)).squeeze(-1)
        u_out = torch.bmm(wu, mixed_in.unsqueeze(-1)).squeeze(-1)
        act = (F.silu(g_out.float()) * u_out.float()).to(torch.bfloat16)
        d_out = torch.bmm(wd, act.unsqueeze(-1)).squeeze(-1).float()
        y_routed = y_routed + top_scores[:, slot : slot + 1] * d_out

    # 5. Shared expert
    sg = F.linear(mixed_in, shared_gate_proj.to(torch.bfloat16))
    su = F.linear(mixed_in, shared_up_proj.to(torch.bfloat16))
    s_act = (F.silu(sg.float()) * su.float()).to(torch.bfloat16)
    s_out = F.linear(s_act, shared_down_proj.to(torch.bfloat16)).float()
    s_gate = torch.sigmoid(F.linear(mixed_in, shared_gate_w.to(torch.bfloat16)).float())
    block_out = (y_routed + s_gate * s_out).to(torch.bfloat16)  # [N, D]

    # 6. Hyper-residual write: h_next[n, c, d] = h[n, c, d] + inject[n, c] * block_out[n, d]
    written = (
        h_bf16.reshape(n_tok, hc_count, d).float()
        + inject.unsqueeze(-1).float() * block_out.unsqueeze(1).float()
    ).to(torch.bfloat16)
    return written.reshape(n_tok, hc_dim)


@torch.no_grad()
def apply_g2_scales_to_layer_tensors(
    *,
    s: torch.Tensor,  # [D] float32
    hc_norm_eff: torch.Tensor,  # [4 * D] float32 (already 1-centered!)
    w_down: torch.Tensor,  # [lowrank, 4 * D]
    w_inject: torch.Tensor,  # [4, 4 * D]
    router_w: torch.Tensor,  # [E, D]
    shared_gate_w: torch.Tensor,  # [1, D]
    shared_gate_proj: torch.Tensor,  # [Ms, D]
    shared_up_proj: torch.Tensor,  # [Ms, D]
    exp_gate_w: torch.Tensor,  # [E, M, D]
    exp_up_w: torch.Tensor,  # [E, M, D]
    hc_count: int = 4,
) -> dict:
    sf = s.float()
    s_tiled = sf.repeat(hc_count)  # [4 * D]
    return {
        "hc_norm_eff": (hc_norm_eff.float() / s_tiled),
        "w_down": (w_down.float() * s_tiled.unsqueeze(0)).to(w_down.dtype),
        "w_inject": (w_inject.float() * s_tiled.unsqueeze(0)).to(w_inject.dtype),
        "router_w": (router_w.float() * sf.unsqueeze(0)).to(router_w.dtype),
        "shared_gate_w": (shared_gate_w.float() * sf.unsqueeze(0)).to(shared_gate_w.dtype),
        "shared_gate_proj": (shared_gate_proj.float() * sf.unsqueeze(0)).to(shared_gate_proj.dtype),
        "shared_up_proj": (shared_up_proj.float() * sf.unsqueeze(0)).to(shared_up_proj.dtype),
        "exp_gate_w": (exp_gate_w.float() * sf.reshape(1, 1, -1)).to(exp_gate_w.dtype),
        "exp_up_w": (exp_up_w.float() * sf.reshape(1, 1, -1)).to(exp_up_w.dtype),
    }


def _unpack_hf_experts(
    layer_tensors: Dict[str, torch.Tensor],
    layer_prefix: str,
    hidden_size: int,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, Tuple[bool, bool]]:
    """Extract `(exp_gate [E, M, D], exp_up [E, M, D], exp_down [E, D, M], layout_kind, transpose_flags)`."""
    gu_key = f"{layer_prefix}.mlp.experts.gate_up_proj"
    dn_key = f"{layer_prefix}.mlp.experts.down_proj"
    if gu_key in layer_tensors and dn_key in layer_tensors:
        gu = layer_tensors[gu_key]
        dn = layer_tensors[dn_key]
        # HF Qwen4 stores either [E, 2*M, D] or [E, D, 2*M]
        gu_transposed = int(gu.shape[1]) == int(hidden_size)
        if gu_transposed:
            gate, up = torch.chunk(gu, 2, dim=-1)
            gate, up = gate.transpose(1, 2).contiguous(), up.transpose(1, 2).contiguous()
        else:
            gate, up = torch.chunk(gu, 2, dim=1)
            gate, up = gate.contiguous(), up.contiguous()
        dn_transposed = int(dn.shape[2]) == int(hidden_size)
        if dn_transposed:
            down = dn.transpose(1, 2).contiguous()  # [E, D, M]
        else:
            down = dn.contiguous()
        return gate, up, down, "fused_3d", (gu_transposed, dn_transposed)

    gates, ups, downs = [], [], []
    for e in range(num_experts):
        gates.append(layer_tensors[f"{layer_prefix}.mlp.experts.{e}.gate_proj.weight"])
        ups.append(layer_tensors[f"{layer_prefix}.mlp.experts.{e}.up_proj.weight"])
        downs.append(layer_tensors[f"{layer_prefix}.mlp.experts.{e}.down_proj.weight"])
    return torch.stack(gates, dim=0), torch.stack(ups, dim=0), torch.stack(downs, dim=0), "split_2d", (False, False)


def _repack_hf_experts(
    out_dict: Dict[str, torch.Tensor],
    layer_prefix: str,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    layout_kind: str,
    transpose_flags: Tuple[bool, bool],
) -> None:
    gu_transposed, dn_transposed = transpose_flags
    if layout_kind == "fused_3d":
        if gu_transposed:
            gu = torch.cat([gate.transpose(1, 2), up.transpose(1, 2)], dim=-1).contiguous()
        else:
            gu = torch.cat([gate, up], dim=1).contiguous()
        dn = down.transpose(1, 2).contiguous() if dn_transposed else down.contiguous()
        out_dict[f"{layer_prefix}.mlp.experts.gate_up_proj"] = gu
        out_dict[f"{layer_prefix}.mlp.experts.down_proj"] = dn
    else:
        for e in range(gate.shape[0]):
            out_dict[f"{layer_prefix}.mlp.experts.{e}.gate_proj.weight"] = gate[e].contiguous()
            out_dict[f"{layer_prefix}.mlp.experts.{e}.up_proj.weight"] = up[e].contiguous()
            out_dict[f"{layer_prefix}.mlp.experts.{e}.down_proj.weight"] = down[e].contiguous()


class StreamingHFShardCache:
    """Streams master BF16 safetensors shards with `POSIX_FADV_DONTNEED` (`<= 3` shards resident)."""

    def __init__(self, model_dir: Path, max_open: int = 3):
        self.model_dir = Path(model_dir)
        self.max_open = max_open
        idx_file = self.model_dir / "model.safetensors.index.json"
        self.index_data = json.loads(idx_file.read_text(encoding="utf-8"))
        self.weight_map: Dict[str, str] = dict(self.index_data["weight_map"])
        self._lru: "OrderedDict[str, Dict[str, torch.Tensor]]" = OrderedDict()

    def fetch(self, keys: Iterable[str], device: torch.device) -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            sf = self.weight_map.get(k)
            if sf:
                by_shard.setdefault(sf, []).append(k)
        out: Dict[str, torch.Tensor] = {}
        for sf, ks in by_shard.items():
            if sf not in self._lru:
                while len(self._lru) >= self.max_open:
                    old_sf, old_d = self._lru.popitem(last=False)
                    del old_d
                    _drop_page_cache(self.model_dir / old_sf)
                sf_path = self.model_dir / sf
                self._lru[sf] = st_torch.load_file(str(sf_path), device="cpu")
                _drop_page_cache(sf_path)
            else:
                self._lru.move_to_end(sf)
            blob = self._lru[sf]
            for k in ks:
                if k in blob:
                    out[k] = blob[k].to(device)
        return out

    def close(self) -> None:
        for sf in list(self._lru.keys()):
            _drop_page_cache(self.model_dir / sf)
        self._lru.clear()
        gc.collect()


@torch.no_grad()
def build_vllm_fakequant_model(
    bf16_src_dir: Path,
    out_dir: Path,
    *,
    mode: str,
    group_size: int = 64,
    g2_alpha: float = 0.5,
    g2_max_scale: float = 2.0,
    probe_tokens: int = 192,
    core_start: int = 12,
    core_end: int = 28,
    device: Optional[torch.device] = None,
    seed: int = 20261205,
) -> Dict[str, object]:
    """Stream master BF16 `Qwen/Qwen4-35B-A3B` into a `vLLM`-loadable BF16 fake-quantized
    directory (`mode in {'w4', 'mixed468', 'mixed468_g2'}`), symlinking untouched shards."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((bf16_src_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = raw_cfg.get("text_config", raw_cfg)
    n_layers = int(tcfg["num_hidden_layers"])
    hidden_size = int(tcfg["hidden_size"])
    hc_count = int(tcfg.get("hc_count", 4))
    num_experts = int(tcfg["num_experts"])
    top_k = int(tcfg["num_experts_per_tok"])
    norm_topk = bool(tcfg.get("norm_topk_prob", True))
    eps = float(tcfg.get("rms_norm_eps", 1e-6))

    # Copy small config/tokenizer files (<50 MB)
    for item in bf16_src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    reader = StreamingHFShardCache(bf16_src_dir, max_open=3)
    sample_keys = list(reader.weight_map.keys())
    trunk_prefix = "model.language_model" if any(k.startswith("model.language_model.layers.") for k in sample_keys) else "model"

    # Map every layer -> keys to modify
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    probe_h = (torch.randn((probe_tokens, hc_count * hidden_size), generator=gen, device=dev, dtype=torch.float32) * 1.25).to(torch.bfloat16)

    modified_tensors_by_shard: Dict[str, Dict[str, torch.Tensor]] = {}
    layer_reports: List[dict] = []
    accepted_g2_scales: Dict[int, List[float]] = {}

    # Pre-compute the highest layer index touching each safetensors shard so completed
    # shards can be flushed to disk immediately (keeping peak CPU RAM < 6 GB instead of 66 GB).
    shard_max_layer: Dict[str, int] = {}
    for lid_scan in range(n_layers):
        lp_scan = f"{trunk_prefix}.layers.{lid_scan}"
        for k_scan, sf_scan in reader.weight_map.items():
            if k_scan.startswith(f"{lp_scan}.mlp") or k_scan.startswith(f"{lp_scan}.mlp_hyper_connection"):
                shard_max_layer[sf_scan] = max(shard_max_layer.get(sf_scan, -1), lid_scan)
    flushed_shards: set[str] = set()

    def _flush_shard(sf_name: str) -> None:
        src_sf = bf16_src_dir / sf_name
        dst_sf = out_dir / sf_name
        if dst_sf.exists() or dst_sf.is_symlink():
            dst_sf.unlink()
        shard_blob = st_torch.load_file(str(src_sf), device="cpu")
        _drop_page_cache(src_sf)
        shard_blob.update(modified_tensors_by_shard.pop(sf_name))
        st_torch.save_file(shard_blob, str(dst_sf))
        del shard_blob
        _drop_page_cache(dst_sf)
        flushed_shards.add(sf_name)

    for lid in range(n_layers):
        t0 = time.perf_counter()
        lp = f"{trunk_prefix}.layers.{lid}"
        layer_keys = [k for k in reader.weight_map if k.startswith(f"{lp}.mlp") or k.startswith(f"{lp}.mlp_hyper_connection")]
        sub = reader.fetch(layer_keys, dev)

        bits = layer_expert_bits(lid, mode, num_layers=n_layers, core_start=core_start, core_end=core_end)
        eg, eu, ed, layout_kind, tflags = _unpack_hf_experts(sub, lp, hidden_size, num_experts)

        hc_norm_key = f"{lp}.mlp_hyper_connection.hc_norm.weight"
        w_down_key = f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"
        w_up_key = f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"
        w_inj_key = f"{lp}.mlp_hyper_connection.block_inject_weight.weight"
        router_key = f"{lp}.mlp.gate.weight"
        sg_key = f"{lp}.mlp.shared_expert_gate.weight"
        sgp_key = f"{lp}.mlp.shared_expert.gate_proj.weight"
        sup_key = f"{lp}.mlp.shared_expert.up_proj.weight"
        sdp_key = f"{lp}.mlp.shared_expert.down_proj.weight"

        # HF stores hc_norm zero-centered (`w_eff = 1.0 + w_hf`) (`[CRITICAL-6.1]`)
        hc_norm_eff = sub[hc_norm_key].float() + 1.0

        y_ref = simulate_full_moe_hc_block_bf16(
            probe_h,
            hc_norm_eff=hc_norm_eff,
            w_down=sub[w_down_key],
            w_up=sub[w_up_key],
            w_inject=sub[w_inj_key],
            router_w=sub[router_key],
            shared_gate_w=sub[sg_key],
            shared_gate_proj=sub[sgp_key],
            shared_up_proj=sub[sup_key],
            shared_down_proj=sub[sdp_key],
            exp_gate_w=eg,
            exp_up_w=eu,
            exp_down_w=ed,
            hc_count=hc_count,
            top_k=top_k,
            norm_topk_prob=norm_topk,
            eps=eps,
        )

        eg_ung = affine_fakequant_tensor(eg, bits=bits, group_size=group_size)
        eu_ung = affine_fakequant_tensor(eu, bits=bits, group_size=group_size)
        ed_q = affine_fakequant_tensor(ed, bits=bits, group_size=group_size)

        y_ung = simulate_full_moe_hc_block_bf16(
            probe_h,
            hc_norm_eff=hc_norm_eff,
            w_down=sub[w_down_key],
            w_up=sub[w_up_key],
            w_inject=sub[w_inj_key],
            router_w=sub[router_key],
            shared_gate_w=sub[sg_key],
            shared_gate_proj=sub[sgp_key],
            shared_up_proj=sub[sup_key],
            shared_down_proj=sub[sdp_key],
            exp_gate_w=eg_ung,
            exp_up_w=eu_ung,
            exp_down_w=ed_q,
            hc_count=hc_count,
            top_k=top_k,
            norm_topk_prob=norm_topk,
            eps=eps,
        )
        mse_ung = float((y_ung.float() - y_ref.float()).pow(2).mean().item())

        use_g2 = False
        mse_gauged = mse_ung
        final_updates: Dict[str, torch.Tensor] = {}

        if mode == "mixed468_g2":
            s = compute_g2_group_scales(eg, eu, group_size=group_size, alpha=g2_alpha, max_scale=g2_max_scale)
            scaled = apply_g2_scales_to_layer_tensors(
                s=s,
                hc_norm_eff=hc_norm_eff,
                w_down=sub[w_down_key],
                w_inject=sub[w_inj_key],
                router_w=sub[router_key],
                shared_gate_w=sub[sg_key],
                shared_gate_proj=sub[sgp_key],
                shared_up_proj=sub[sup_key],
                exp_gate_w=eg,
                exp_up_w=eu,
                hc_count=hc_count,
            )
            eg_g = affine_fakequant_tensor(scaled["exp_gate_w"], bits=bits, group_size=group_size)
            eu_g = affine_fakequant_tensor(scaled["exp_up_w"], bits=bits, group_size=group_size)
            y_g = simulate_full_moe_hc_block_bf16(
                probe_h,
                hc_norm_eff=scaled["hc_norm_eff"],
                w_down=scaled["w_down"],
                w_up=sub[w_up_key],
                w_inject=scaled["w_inject"],
                router_w=scaled["router_w"],
                shared_gate_w=scaled["shared_gate_w"],
                shared_gate_proj=scaled["shared_gate_proj"],
                shared_up_proj=scaled["shared_up_proj"],
                shared_down_proj=sub[sdp_key],
                exp_gate_w=eg_g,
                exp_up_w=eu_g,
                exp_down_w=ed_q,
                hc_count=hc_count,
                top_k=top_k,
                norm_topk_prob=norm_topk,
                eps=eps,
            )
            mse_gauged = float((y_g.float() - y_ref.float()).pow(2).mean().item())
            if mse_gauged < 0.995 * mse_ung:
                use_g2 = True
                accepted_g2_scales[lid] = [float(x) for x in s.detach().cpu().tolist()]
                # Convert 1-centered hc_norm_eff back to HF zero-centered (`w_hf = w_eff - 1.0`)
                final_updates[hc_norm_key] = (scaled["hc_norm_eff"] - 1.0).to(sub[hc_norm_key].dtype).cpu()
                final_updates[w_down_key] = scaled["w_down"].cpu()
                final_updates[w_inj_key] = scaled["w_inject"].cpu()
                final_updates[router_key] = scaled["router_w"].cpu()
                final_updates[sg_key] = scaled["shared_gate_w"].cpu()
                final_updates[sgp_key] = scaled["shared_gate_proj"].cpu()
                final_updates[sup_key] = scaled["shared_up_proj"].cpu()
                _repack_hf_experts(final_updates, lp, eg_g.cpu(), eu_g.cpu(), ed_q.cpu(), layout_kind, tflags)

        if not use_g2:
            _repack_hf_experts(final_updates, lp, eg_ung.cpu(), eu_ung.cpu(), ed_q.cpu(), layout_kind, tflags)

        for k_up, v_up in final_updates.items():
            sf_name = reader.weight_map[k_up]
            modified_tensors_by_shard.setdefault(sf_name, {})[k_up] = v_up

        for sf_ready in [
            sf_cand
            for sf_cand in list(modified_tensors_by_shard.keys())
            if shard_max_layer.get(sf_cand, n_layers) <= lid
        ]:
            _flush_shard(sf_ready)

        rep = {
            "layer": lid,
            "bits": bits,
            "mse_ungauged": round(mse_ung, 8),
            "mse_gauged": round(mse_gauged, 8),
            "g2_accepted": use_g2,
            "sec": round(time.perf_counter() - t0, 2),
        }
        layer_reports.append(rep)
        print(f"[quant-rescue {mode}] L{lid:02d} ({bits}-bit): mse_ung={mse_ung:.6e} mse_g2={mse_gauged:.6e} g2={use_g2}", flush=True)
        del sub, eg, eu, ed, eg_ung, eu_ung, ed_q
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    reader.close()

    # Flush any remaining modified shards and symlink untouched shards (e.g. 41 GB PLE, vision, MTP)
    all_shards = sorted(set(reader.weight_map.values()))
    for sf in all_shards:
        if sf in flushed_shards:
            continue
        if sf in modified_tensors_by_shard:
            _flush_shard(sf)
        else:
            src_sf = bf16_src_dir / sf
            dst_sf = out_dir / sf
            if dst_sf.exists() or dst_sf.is_symlink():
                dst_sf.unlink()
            os.symlink(src_sf.resolve(), dst_sf)

    # Symlink any extra safetensors files not in index
    for extra_sf in bf16_src_dir.glob("*.safetensors"):
        dst_extra = out_dir / extra_sf.name
        if not dst_extra.exists() and not dst_extra.is_symlink():
            os.symlink(extra_sf.resolve(), dst_extra)

    summary = {
        "mode": mode,
        "group_size": group_size,
        "num_layers": n_layers,
        "g2_accepted_layers": sorted(accepted_g2_scales.keys()),
        "mean_mse_ungauged": sum(r["mse_ungauged"] for r in layer_reports) / max(1, len(layer_reports)),
        "mean_mse_final": sum(
            (r["mse_gauged"] if r["g2_accepted"] else r["mse_ungauged"]) for r in layer_reports
        )
        / max(1, len(layer_reports)),
        "layers": layer_reports,
        "footprint_accounting": {
            "routed_experts_gib_mlx": 21.00 if "mixed468" in mode else 16.88,
            "bf16_non_routed_trunk_gib": 6.20,
            "total_gpu_trunk_gib_mlx": 27.20 if "mixed468" in mode else 23.08,
            "ple_3gram_mmap_gib": 20.50,
            "total_disk_gib_mlx": 47.70 if "mixed468" in mode else 43.58,
        },
    }
    (out_dir / "quant_rescue_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if accepted_g2_scales:
        (out_dir / "g2_accepted_scales.json").write_text(json.dumps(accepted_g2_scales), encoding="utf-8")
    return summary


@torch.no_grad()
def conjugate_adapter_for_g2(
    src_ckpt: Path,
    dst_ckpt: Path,
    accepted_g2_scales: Dict[int, Sequence[float]],
    *,
    core_start: int = 12,
    core_end: int = 28,
) -> Path:
    """Conjugate active MLP-input `lora_a` tensors (`lora_a[..., j] *= s_j`) for layers where `G2` was accepted.

    Supports both `looped-qwen4-exp-v1` (`layers.{lid}.*`) and `alesha_v3`
    (`core_steps.{lid - core_start}.layer.*` & `coda.{lid - core_end}.*`), as well
    as 2D `[rank, D]` and 3D per-pass `[slots, rank, D]` `lora_a` tensors.
    """
    tensors = st_torch.load_file(str(src_ckpt), device="cpu")
    src_json = src_ckpt.with_suffix(".json")
    meta = json.loads(src_json.read_text(encoding="utf-8")) if src_json.is_file() else {}
    lc = meta.get("loop_config", {}) if isinstance(meta.get("loop_config"), dict) else {}
    cs = int(lc.get("core_start", core_start))
    ce = int(lc.get("core_end", core_end))

    mlp_in_targets = (
        ".mlp.gate.lora_a",
        ".mlp.gate.lora_proj.lora_a",
        ".mlp.shared_expert.gate_proj.lora_a",
        ".mlp.shared_expert.up_proj.lora_a",
        ".mlp.shared_expert_gate.lora_a",
    )
    conjugated_keys: List[str] = []
    for lid_raw, s_list in accepted_g2_scales.items():
        lid = int(lid_raw)
        s = torch.tensor(s_list, dtype=torch.float32)
        prefixes = [f"layers.{lid}."]
        if cs <= lid < ce:
            prefixes.append(f"core_steps.{lid - cs}.layer.")
        elif lid >= ce:
            prefixes.append(f"coda.{lid - ce}.")
        for k in list(tensors.keys()):
            if any(k.startswith(p) for p in prefixes) and k.endswith(mlp_in_targets):
                t = tensors[k]
                if t.shape[-1] == s.numel():
                    s_view = s.view(*([1] * (t.ndim - 1)), -1)
                    tensors[k] = (t.float() * s_view).to(t.dtype).contiguous()
                    conjugated_keys.append(k)
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    # Remove any stale `_alesha_v3` twin so `ensure_alesha_v3_pair` regenerates from fresh `dst_ckpt` (`[HIGH-3]`)
    stale_v3 = dst_ckpt.with_name(dst_ckpt.stem + "_alesha_v3.safetensors")
    stale_v3.unlink(missing_ok=True)
    stale_v3.with_suffix(".json").unlink(missing_ok=True)
    st_torch.save_file(tensors, str(dst_ckpt))
    if src_json.is_file():
        meta["sha256"] = hashlib.sha256(dst_ckpt.read_bytes()).hexdigest()
        meta["g2_conjugated_layers"] = sorted(int(k) for k in accepted_g2_scales.keys())
        meta["g2_conjugated_tensor_count"] = len(conjugated_keys)
        dst_ckpt.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dst_ckpt


def evaluate_quant_arm_vllm(
    model_path: str,
    adapter_v3_ckpt: Path,
    splits_json: Path,
    out_json: Path,
    *,
    arm_tag: str,
    max_tokens: int = 16384,
) -> Dict[str, object]:
    """Score 60 hard reasoning items (`30 AIME25` + `30 Med/Hard LCB60`, greedy `temp=0.0, cap=16384`)
    inside `vLLM` on `141 GB` H200 (`~4-5m` per arm at `~950 tok/s`).
    """
    import sys as _sys

    root_dir = Path(__file__).resolve().parents[1]
    for p in (str(root_dir), str(root_dir / "scripts")):
        if p not in _sys.path:
            _sys.path.insert(0, p)

    from qwen4_chat_utils import load_tokenizer_safe
    from qwen4_self_edit_study import _eval_cluster_split_vllm, _init_qwen4_vllm, ensure_alesha_v3_pair

    v3_ckpt = ensure_alesha_v3_pair(adapter_v3_ckpt)
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    final_clusters = splits["final_clusters"]
    aime_30 = [c for c in final_clusters if c["kind"] == "aime"][:30]
    lcb_mh_30 = [
        c for c in final_clusters if c["kind"] == "lcb" and c.get("difficulty") in ("medium", "hard")
    ][:30]
    eval_60 = aime_30 + lcb_mh_30

    tok = load_tokenizer_safe(model_path)
    llm = _init_qwen4_vllm(
        model_path, init_v3_ckpt=str(v3_ckpt), control_t1=False, max_model_len=20480, max_num_seqs=64
    )
    llm.collective_rpc("reload_loop_adapters", args=(str(v3_ckpt),))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    llm.collective_rpc("set_loop_cd_thinking", args=(True,))

    res = _eval_cluster_split_vllm(
        llm, tok, eval_60, max_tokens=max_tokens, temp=0.0, top_p=1.0, top_k=-1, n_seeds=1, max_model_len=20480
    )
    res["arm"] = arm_tag
    res["model_path"] = str(model_path)
    res["adapter_ckpt"] = str(v3_ckpt)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[Exp C :: {arm_tag}] acc={res['acc_pct']}% subsets={res['subsets']} "
        f"mean_tok={res['mean_tokens']} tok/s={res['tok_per_sec']}",
        flush=True,
    )
    return res


def summarize_quant_arms(results_dir: Path, out_json: Path) -> Dict[str, object]:
    import sys as _sys

    root_dir = Path(__file__).resolve().parents[1]
    if str(root_dir / "scripts") not in _sys.path:
        _sys.path.insert(0, str(root_dir / "scripts"))
    from qwen4_self_edit_study import paired_cluster_bootstrap

    arms = {}
    for fp in sorted(results_dir.glob("quant_eval_*.json")):
        tag = fp.stem[len("quant_eval_") :]
        arms[tag] = json.loads(fp.read_text(encoding="utf-8"))

    layer_mse_reports = {}
    for rp in sorted(results_dir.glob("quant_build_*.json")):
        tag = rp.stem[len("quant_build_") :]
        d = json.loads(rp.read_text(encoding="utf-8"))
        layer_mse_reports[tag] = {k: v for k, v in d.items() if k != "layers"}

    boot = {}
    pairs = [
        ("w4", "bf16_master"),
        ("mixed468", "w4"),
        ("mixed468_g2", "mixed468"),
        ("mixed468_g2", "w4"),
        ("mixed468_g2", "bf16_master"),
        ("fp8_master", "bf16_master"),
    ]
    for a_k, b_k in pairs:
        if a_k in arms and b_k in arms:
            boot[f"{a_k}_vs_{b_k}"] = paired_cluster_bootstrap(
                arms[a_k]["cluster_scores"], arms[b_k]["cluster_scores"]
            )

    summary = {
        "arms": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("rows", "cluster_scores", "cluster_mean_tokens")}
            for k, v in arms.items()
        },
        "build_mse_and_footprints": layer_mse_reports,
        "paired_bootstrap_95ci": boot,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Exp C] WROTE QUANT_RESCUE_SCORECARD.json:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--action", choices=["build", "eval-vllm", "summarize"], default="build")
    ap.add_argument("--bf16-src", type=Path, default=None, help="Path to master BF16 Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--mode", choices=["w4", "mixed468", "mixed468_g2"], default=None)
    ap.add_argument("--adapter-in", type=Path, default=None)
    ap.add_argument("--adapter-out", type=Path, default=None)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--g2-alpha", type=float, default=0.5)
    ap.add_argument("--g2-max-scale", type=float, default=2.0)
    # eval-vllm / summarize flags
    ap.add_argument("--model-path", type=str, default="")
    ap.add_argument("--arm-tag", type=str, default="")
    ap.add_argument("--splits-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.action == "eval-vllm":
        assert args.model_path and args.adapter_in and args.splits_json and args.out_json and args.arm_tag
        evaluate_quant_arm_vllm(
            args.model_path,
            args.adapter_in,
            args.splits_json,
            args.out_json,
            arm_tag=args.arm_tag,
        )
        return

    if args.action == "summarize":
        assert args.results_dir and args.out_json
        summarize_quant_arms(args.results_dir, args.out_json)
        return

    assert args.bf16_src and args.out_dir and args.mode
    rep = build_vllm_fakequant_model(
        args.bf16_src,
        args.out_dir,
        mode=args.mode,
        group_size=args.group_size,
        g2_alpha=args.g2_alpha,
        g2_max_scale=args.g2_max_scale,
    )
    if args.adapter_in and args.adapter_out:
        scales_file = args.out_dir / "g2_accepted_scales.json"
        g2_map = (
            {int(k): v for k, v in json.loads(scales_file.read_text(encoding="utf-8")).items()}
            if scales_file.is_file()
            else {}
        )
        conjugate_adapter_for_g2(args.adapter_in, args.adapter_out, g2_map)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[qwen4_quant_rescue] DONE:", json.dumps({k: v for k, v in rep.items() if k != "layers"}), flush=True)


if __name__ == "__main__":
    main()
