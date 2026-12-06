"""Native MTP and DFlash2 speculative decoding for stock & Looped Qwen3.8-27B.

Why standard ``mlx-lm`` speculative decoding fails on Qwen3.8-27B / LoopedQwen38:
  1. ``mlx_lm.convert`` drops Qwen3.8's 15 ``mtp.*`` tensors.
  2. ``Qwen3.8`` uses ``ArraysCache`` for its 48 Gated DeltaNet layers (and
     ``48 + 12*(T-1)`` slots in ``LoopedQwen38``), which lacks ``trim()`` in
     ``mlx-lm 0.31.3``.
  3. External ``DFlash2`` drafters tap layers ``[5, 19, 33, 47, 61]``, where
     layer ``33`` lies inside the looped core ``24..39``.

This module provides:
  * Zero-copy ``snapshot_cache`` / ``restore_cache`` / ``clone_cache`` across
    arbitrary ``ArraysCache`` + ``KVCache`` hybrid loop caches.
  * ``Qwen38MTPHead``, ``extract_mtp_weights``, and ``attach_mtp`` (supporting
    stock BF16 MTP weights with automatic ``+1.0`` raw-offset RMSNorm fixup,
    LoRA adaptation, or fresh initialization).
  * ``mtp_speculative_stream`` / ``mtp_speculative_generate`` using
    Deferred-Commit Snapshot Verification (zero extra target replay passes on
    draft rejection, optional ``think_cap`` graceful ``</think>`` closure).
  * ``DFlashTargetAdapter`` and ``dflash_speculative_generate`` exposing exact
    ``[5, 19, 33, 47, 61]`` hidden-state taps and lossless block verification.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import ArraysCache, KVCache

from looped_qwen38 import DFLASH2_DEFAULT_LAYERS, LoRALinear, LoopedQwen38, _linear_dims

_MTP_KEY_PREFIXES = ("mtp.", "language_model.mtp.", "model.mtp.")
_MTP_RMSNORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "pre_fc_norm_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "norm.weight",
)


# ---------------------------------------------------------------------------
# Zero-copy hybrid cache snapshot / restore / clone
# ---------------------------------------------------------------------------
def _is_qsa_cache(c: Any) -> bool:
    return hasattr(c, "kv") and hasattr(c, "pooled_len") and hasattr(c, "raw_keys")


def snapshot_cache(cache: Sequence[Any]) -> List[Tuple]:
    """O(1) zero-copy snapshot of a hybrid ``ArraysCache`` + ``KVCache`` + ``QSACache`` list.

    ``GatedDeltaNet`` / ``PLELayer`` replace ``cache[i]`` out-of-place rather
    than mutating the underlying ``mx.array`` buffers, and ``KVCache`` /
    ``QSACache`` append along sequence axis, so saving references + integer
    offsets is exact.
    """
    snap: List[Tuple] = []
    for c in cache:
        if isinstance(c, ArraysCache):
            snap.append(("arrays", list(c.cache), c.left_padding, c.lengths))
        elif _is_qsa_cache(c):
            snap.append(("qsa", int(c.kv.offset), int(c.pooled_len)))
        elif isinstance(c, KVCache):
            snap.append(("kv", int(c.offset)))
        else:
            snap.append(("generic", copy.deepcopy(c)))
    return snap


def restore_cache(cache: Sequence[Any], snapshot: Sequence[Tuple]) -> None:
    """Restore ``cache`` in-place to a state captured by ``snapshot_cache``."""
    if len(cache) != len(snapshot):
        raise ValueError(f"cache length {len(cache)} != snapshot {len(snapshot)}")
    for idx, (c, entry) in enumerate(zip(cache, snapshot)):
        kind = entry[0]
        if kind == "arrays":
            _, saved_arrays, saved_lp, saved_len = entry
            c.cache = list(saved_arrays)
            c.left_padding = saved_lp
            c.lengths = saved_len
        elif kind == "qsa":
            _, saved_offset, saved_pooled = entry
            if saved_offset == 0:
                if hasattr(c, "reset"):
                    c.reset()
                else:
                    c.kv.keys = None
                    c.kv.values = None
                    c.kv.offset = 0
                    c.raw_keys = None
                    c.pooled = None
                    c.pooled_len = 0
                    c.pooled_f32_t = None
            elif c.kv.offset > saved_offset:
                c.trim(c.kv.offset - saved_offset)
                c.pooled_len = int(saved_offset) // max(1, int(c.ratio))
            elif c.kv.offset < saved_offset:
                raise ValueError(
                    f"cannot roll QSACache forward from {c.kv.offset} to {saved_offset}"
                )
        elif kind == "kv":
            _, saved_offset = entry
            if saved_offset == 0:
                c.keys = None
                c.values = None
                c.offset = 0
            elif c.offset > saved_offset:
                c.trim(c.offset - saved_offset)
            elif c.offset < saved_offset:
                raise ValueError(
                    f"cannot roll KVCache forward from {c.offset} to {saved_offset}"
                )
        else:
            cache[idx] = copy.deepcopy(entry[1])  # type: ignore[index]


def clone_cache(cache: Sequence[Any]) -> List[Any]:
    """Create an independent non-aliased copy suitable for prefix caching."""
    cloned: List[Any] = []
    for c in cache:
        if isinstance(c, ArraysCache):
            nc = ArraysCache(len(c.cache))
            nc.cache = [None if arr is None else (arr + 0) for arr in c.cache]
            nc.left_padding = c.left_padding
            nc.lengths = c.lengths
            cloned.append(nc)
        elif _is_qsa_cache(c):
            nc = type(c)(c.ratio, getattr(c, "pos_offset", 0)) if "pos_offset" in getattr(type(c).__init__, "__code__", ()).co_varnames else type(c)(c.ratio)
            off = int(c.kv.offset)
            if c.kv.keys is not None and off > 0:
                # ``+ 0`` forces a fresh MLX buffer so future in-place slice writes never alias!
                nc.kv.keys = mx.contiguous(c.kv.keys[..., :off, :] + 0)
                nc.kv.values = mx.contiguous(c.kv.values[..., :off, :] + 0)
                nc.kv.offset = off
            if c.raw_keys is not None and off > 0:
                nc.raw_keys = mx.contiguous(c.raw_keys[:, :off, :] + 0)
            nb = min(int(c.pooled_len), off // max(1, int(c.ratio)))
            if c.pooled is not None and nb > 0:
                nc.pooled = mx.contiguous(c.pooled[:, :nb, :] + 0)
                nc.pooled_len = nb
            nc.pooled_f32_t = None
            cloned.append(nc)
        elif isinstance(c, KVCache):
            nc = KVCache()
            if c.keys is not None and c.offset > 0:
                # Materialize fresh buffer via ``+ 0`` so future in-place slice updates don't alias
                nc.keys = mx.contiguous(c.keys[..., : c.offset, :] + 0)
                nc.values = mx.contiguous(c.values[..., : c.offset, :] + 0)
                nc.offset = int(c.offset)
            cloned.append(nc)
        else:
            cloned.append(copy.deepcopy(c))
    return cloned


# ---------------------------------------------------------------------------
# Qwen3.8 Native Multi-Token Prediction (MTP) Head
# ---------------------------------------------------------------------------
def _strip_mtp_prefix(key: str) -> Optional[str]:
    for pfx in _MTP_KEY_PREFIXES:
        if key.startswith(pfx):
            return key[len(pfx) :]
    return None


def _fixup_mtp_rmsnorm_offsets(weights: Dict[str, mx.array]) -> int:
    """Qwen3.5/3.8 HF checkpoints store RMSNorm weights as zero-centered offsets
    (effective gamma = 1 + w), whereas MLX ``nn.RMSNorm`` multiplies by ``w``
    directly. Detect raw-offset 1D norm tensors (mean < 0.5) and add 1.0 once.
    """
    fixed = 0
    for k, w in list(weights.items()):
        if w.ndim == 1 and any(k.endswith(s) for s in _MTP_RMSNORM_SUFFIXES):
            if float(w.astype(mx.float32).mean().item()) < 0.5:
                weights[k] = (w.astype(mx.float32) + 1.0).astype(w.dtype)
                fixed += 1
    return fixed


def extract_mtp_weights(
    hf_source_dir: str | Path,
    dst_file: str | Path,
    dtype: mx.Dtype = mx.bfloat16,
) -> int:
    """Extract ``mtp.*`` tensors from a HuggingFace Qwen3.8 snapshot into a
    standalone BF16 ``model-mtp.safetensors`` file without loading unrelated shards.
    """
    src = Path(hf_source_dir)
    dst = Path(dst_file)
    index_file = src / "model.safetensors.index.json"
    shard_files: List[Path] = []
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text()).get("weight_map", {})
        needed = sorted(
            {
                fname
                for k, fname in weight_map.items()
                if _strip_mtp_prefix(k) is not None
            }
        )
        shard_files = [src / f for f in needed]
    else:
        shard_files = sorted(src.glob("*.safetensors"))

    extracted: Dict[str, mx.array] = {}
    for sf in shard_files:
        raw = mx.load(str(sf))
        for k, v in raw.items():
            clean = _strip_mtp_prefix(k)
            if clean is not None:
                if "conv1d.weight" in clean and v.ndim == 3 and v.shape[-1] != 1:
                    v = v.moveaxis(2, 1)
                extracted[clean] = v.astype(dtype)
        del raw

    if not extracted:
        raise FileNotFoundError(f"No mtp.* tensors found in {src}")

    _fixup_mtp_rmsnorm_offsets(extracted)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst), extracted)
    return len(extracted)


class Qwen38MTPHead(nn.Module):
    """Qwen3.5 / Qwen3.8 1-step (or multi-layer) Full-Attention MTP drafter."""

    def __init__(self, text_args: Any, num_layers: int = 1):
        super().__init__()
        from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

        if not isinstance(text_args, TextModelArgs):
            text_args = TextModelArgs.from_dict(
                text_args if isinstance(text_args, dict) else vars(text_args)
            )
        self.args = text_args
        eps = text_args.rms_norm_eps
        hidden = text_args.hidden_size
        fa_idx = text_args.full_attention_interval - 1

        self.pre_fc_norm_hidden = nn.RMSNorm(hidden, eps=eps)
        self.pre_fc_norm_embedding = nn.RMSNorm(hidden, eps=eps)
        self.fc = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = [DecoderLayer(text_args, layer_idx=fa_idx) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(hidden, eps=eps)

    def wrap_lora(self, rank: int = 16, alpha: float = 32.0) -> List[LoRALinear]:
        """Add trainable LoRA adapters to ``fc`` and MTP decoder projections."""
        wrapped: List[LoRALinear] = []
        if rank <= 0:
            return wrapped
        in_d, out_d = _linear_dims(self.fc)
        self.fc = LoRALinear(self.fc, in_d, out_d, rank=rank, alpha=alpha)
        wrapped.append(self.fc)
        for layer in self.layers:
            for owner, names in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("up_proj", "down_proj")),
            ):
                for name in names:
                    proj = getattr(owner, name, None)
                    if proj is not None:
                        i_d, o_d = _linear_dims(proj)
                        mod = LoRALinear(proj, i_d, o_d, rank=rank, alpha=alpha)
                        setattr(owner, name, mod)
                        wrapped.append(mod)
        return wrapped


def resolve_mtp_file(model_dir: Optional[str | Path], explicit: Optional[str | Path] = None) -> Optional[Path]:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None
    if model_dir is None:
        return None
    d = Path(model_dir)
    for rel in ("mtp.safetensors", "mtp/weights.safetensors", "model-mtp.safetensors"):
        cand = d / rel
        if cand.is_file():
            return cand
    return None


def load_mtp_weights_into(
    mtp: Qwen38MTPHead,
    weight_file: str | Path,
    bits: int = 8,
    group_size: int = 64,
) -> int:
    raw = mx.load(str(weight_file))
    cleaned: Dict[str, mx.array] = {}
    for k, v in raw.items():
        stripped = _strip_mtp_prefix(k)
        cleaned[stripped if stripped is not None else k] = v
    del raw

    # Dequantize any packed quantized triplets to BF16 (MTP is sensitive to low-bit PTQ)
    weights: Dict[str, mx.array] = {}
    done = set()
    for k in sorted(cleaned):
        if k in done or k.endswith((".scales", ".biases")):
            continue
        sk = k.replace(".weight", ".scales")
        bk = k.replace(".weight", ".biases")
        if sk != k and sk in cleaned and bk in cleaned:
            dq = mx.dequantize(
                cleaned[k], cleaned[sk], cleaned[bk], group_size=group_size, bits=bits
            )
            weights[k] = dq.astype(mx.bfloat16)
            done.update((k, sk, bk))
        else:
            weights[k] = cleaned[k]
            done.add(k)

    _fixup_mtp_rmsnorm_offsets(weights)
    mtp.load_weights(list(weights.items()), strict=False)
    mx.eval(mtp.parameters())
    return len(weights)


def load_flash_mtp_weights_into(mtp: nn.Module, weight_file: str | Path) -> int:
    """Load `Qwen4ExpMTP` weights from `mtp.safetensors` (quantized, FP8, or BF16),
    splitting raw HF `.mlp.experts.*` tensors,quantizing 3D `SwitchLinear` experts,
    and applying per-tensor zero-centered `(1+w)` detection.
    """
    from mlx.utils import tree_flatten as _tf
    from qwen4_exp_mlx import dequantize_fp8_weights, needs_zero_centered_norm_shift

    raw = dequantize_fp8_weights(dict(mx.load(str(weight_file))))
    is_raw_hf = any(".mlp.experts." in k for k in raw)
    norm_conv = "delta" if is_raw_hf else None
    hid = int(mtp.args.hidden_size)

    stripped: Dict[str, mx.array] = {}
    stacked: Dict[str, Dict[int, mx.array]] = {}
    for k, v in raw.items():
        s = _strip_mtp_prefix(k)
        key = s if s is not None else k
        if ".mlp.experts." in key and "scale_inv" not in key:
            if key.endswith(("gate_up_proj", "down_proj")):
                prefix = key.split(".mlp.experts.", 1)[0]
                if key.endswith("gate_up_proj"):
                    if v.shape[1] == hid:
                        gate, up = mx.split(v, 2, axis=-1)
                        gate, up = gate.swapaxes(1, 2), up.swapaxes(1, 2)
                    else:
                        gate, up = mx.split(v, 2, axis=1)
                    stripped[f"{prefix}.mlp.switch_mlp.gate_proj.weight"] = gate
                    stripped[f"{prefix}.mlp.switch_mlp.up_proj.weight"] = up
                else:
                    if v.shape[2] == hid:
                        v = v.swapaxes(1, 2)
                    stripped[f"{prefix}.mlp.switch_mlp.down_proj.weight"] = v
                continue
            if ".weight" in key:
                prefix, rest = key.split(".mlp.experts.", 1)
                idx_s, proj_rest = rest.split(".", 1)
                proj = proj_rest.rsplit(".weight", 1)[0]
                dest = f"{prefix}.mlp.switch_mlp.{proj}.weight"
                stacked.setdefault(dest, {})[int(idx_s)] = v
                continue
        if key.endswith("conv1d.weight") and v.ndim == 3 and v.shape[-1] != 1:
            v = v.moveaxis(2, 1)
        if needs_zero_centered_norm_shift(key, v, norm_convention=norm_conv):
            v = (v.astype(mx.float32) + 1.0).astype(v.dtype)
        stripped[key] = v

    for dest, parts in stacked.items():
        stripped[dest] = mx.stack([parts[i] for i in range(len(parts))])

    module_in: Dict[str, int] = {}
    for pth, arr in _tf(mtp.parameters()):
        if pth.endswith(".weight") and arr.ndim >= 2:
            module_in[pth[: -len(".weight")]] = int(arr.shape[-1])

    qmap: Dict[str, dict] = {}
    for mod, in_f in module_in.items():
        w = stripped.get(f"{mod}.weight")
        sc = stripped.get(f"{mod}.scales")
        if w is not None and sc is not None and w.dtype == mx.uint32:
            bits = int(w.shape[-1]) * 32 // in_f
            group = in_f // int(sc.shape[-1])
            qmap[mod] = {"bits": bits, "group_size": group}

    if qmap:
        nn.quantize(mtp, group_size=64, bits=8, class_predicate=lambda p, _m: qmap.get(p, False))
    mtp.load_weights(list(stripped.items()), strict=False)
    mx.eval(mtp.parameters())
    return len(stripped)


def _wrap_flash_mtp_lora(
    mtp: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    fp32_eval: bool = False,
) -> List[nn.Module]:
    from looped_qwen38_flash import (
        LoRAPair,
        _FusedGateUpSharedExpertWrapper,
        _FusedSplitLoRAWrapper,
    )

    wrapped: List[nn.Module] = []
    if rank <= 0:
        return wrapped
    restore = getattr(mtp, "_mtp_restore_actions", None)
    if restore is None:
        restore = []
        object.__setattr__(mtp, "_mtp_restore_actions", restore)

    def _unfreeze_lora(m: nn.Module):
        m.unfreeze(keys=["lora_a", "lora_b"], strict=False)

    hidden = int(mtp.args.hidden_size)
    for attr in ("fc_embedding", "fc_hidden"):
        proj = getattr(mtp, attr, None)
        if isinstance(proj, LoRALinear):
            _unfreeze_lora(proj)
            wrapped.append(proj)
        elif proj is not None:
            i_d, o_d = _linear_dims(proj)
            mod = LoRALinear(proj, i_d, o_d, rank=rank, alpha=alpha, fp32_eval=fp32_eval)
            setattr(mtp, attr, mod)
            restore.append(("setattr", mtp, attr, proj))
            wrapped.append(mod)

    for layer in mtp.layers:
        sa = layer.self_attn
        fused_qkv = getattr(sa, "qkv_fused", None)
        if isinstance(fused_qkv, _FusedSplitLoRAWrapper):
            for h in fused_qkv._holders:
                if h is not None:
                    _unfreeze_lora(h)
                    wrapped.append(h)
        elif fused_qkv is not None:
            splits = list(fused_qkv._splits)
            total_out = int(fused_qkv.scales.shape[0])
            bounds = [0, *splits, total_out]
            holders = []
            for idx, name in enumerate(("q_proj", "k_proj", "v_proj")):
                had = hasattr(sa, name)
                prev = getattr(sa, name, None)
                p = LoRAPair(hidden, bounds[idx + 1] - bounds[idx], rank, alpha, fp32_eval=fp32_eval)
                setattr(sa, name, p)
                restore.append(("setattr", sa, name, prev) if had else ("delattr", sa, name, None))
                holders.append(p)
                wrapped.append(p)
            if len(bounds) - 1 > 3:
                holders.append(None)
            sa.qkv_fused = _FusedSplitLoRAWrapper(fused_qkv, holders)
            restore.append(("setattr", sa, "qkv_fused", fused_qkv))
        else:
            for name in ("q_proj", "k_proj", "v_proj"):
                proj = getattr(sa, name, None)
                if isinstance(proj, (LoRALinear, LoRAPair)):
                    _unfreeze_lora(proj)
                    wrapped.append(proj)
                elif proj is not None:
                    i_d, o_d = _linear_dims(proj)
                    mod = LoRALinear(proj, i_d, o_d, rank=rank, alpha=alpha, fp32_eval=fp32_eval)
                    setattr(sa, name, mod)
                    restore.append(("setattr", sa, name, proj))
                    wrapped.append(mod)

        o_proj = getattr(sa, "o_proj", None)
        if isinstance(o_proj, LoRALinear):
            _unfreeze_lora(o_proj)
            wrapped.append(o_proj)
        elif o_proj is not None:
            i_d, o_d = _linear_dims(o_proj)
            mod = LoRALinear(o_proj, i_d, o_d, rank=rank, alpha=alpha, fp32_eval=fp32_eval)
            sa.o_proj = mod
            restore.append(("setattr", sa, "o_proj", o_proj))
            wrapped.append(mod)

        se = getattr(layer.mlp, "shared_expert", None)
        if isinstance(se, _FusedGateUpSharedExpertWrapper):
            for nm in ("gate_proj", "up_proj", "down_proj"):
                sub = getattr(se, nm, None)
                if sub is not None:
                    _unfreeze_lora(sub)
                    wrapped.append(sub)
        elif se is not None and hasattr(se, "gu_weight") and not hasattr(se, "up_proj"):
            inter = int(se.gu_scales.shape[0]) // 2
            gp = LoRAPair(hidden, inter, rank, alpha, fp32_eval=fp32_eval)
            up_p = LoRAPair(hidden, inter, rank, alpha, fp32_eval=fp32_eval)
            i_d, o_d = _linear_dims(se.down_proj)
            dn_w = LoRALinear(se.down_proj, i_d, o_d, rank=rank, alpha=alpha, fp32_eval=fp32_eval)
            layer.mlp.shared_expert = _FusedGateUpSharedExpertWrapper(se, gp, up_p, dn_w)
            restore.append(("setattr", layer.mlp, "shared_expert", se))
            wrapped.extend([gp, up_p, dn_w])
        elif se is not None:
            for name in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(se, name, None)
                if isinstance(proj, LoRALinear):
                    _unfreeze_lora(proj)
                    wrapped.append(proj)
                elif proj is not None:
                    i_d, o_d = _linear_dims(proj)
                    mod = LoRALinear(proj, i_d, o_d, rank=rank, alpha=alpha, fp32_eval=fp32_eval)
                    setattr(se, name, mod)
                    restore.append(("setattr", se, name, proj))
                    wrapped.append(mod)

        gate = getattr(layer.mlp, "gate", None)
        if isinstance(gate, LoRALinear):
            _unfreeze_lora(gate)
            wrapped.append(gate)
        elif gate is not None:
            i_d, o_d = _linear_dims(gate)
            mod = LoRALinear(gate, i_d, o_d, rank=rank, alpha=alpha, fp32_eval=fp32_eval)
            layer.mlp.gate = mod
            restore.append(("setattr", layer.mlp, "gate", gate))
            wrapped.append(mod)
    return wrapped


def _unwrap_flash_mtp_lora(mtp: Optional[nn.Module]) -> None:
    if mtp is None:
        return
    restore = getattr(mtp, "_mtp_restore_actions", None)
    if not restore:
        return
    for kind, owner, attr, orig in reversed(restore):
        if kind == "setattr":
            setattr(owner, attr, orig)
        elif kind == "delattr" and hasattr(owner, attr):
            delattr(owner, attr)
    restore.clear()


def attach_mtp(
    model: Any,
    mtp_weights_path: Optional[str | Path] = None,
    model_dir: Optional[str | Path] = None,
    num_layers: int = 1,
    lora_rank: int = 0,
    lora_alpha: float = 32.0,
    freeze_pretrained: bool = True,
    hidden_state_mode: str = "pre_norm",
) -> nn.Module:
    """Attach architecture-matched MTP head (`Qwen4ExpMTP` or `Qwen38MTPHead`)."""
    raw_args = getattr(model, "args", None)
    text_cfg = getattr(raw_args, "text_config", raw_args)
    is_qwen4 = (
        getattr(raw_args, "model_type", "") in ("qwen4_exp", "qwen4_exp_text")
        or hasattr(raw_args, "hc_count")
        or (isinstance(text_cfg, dict) and "hc_count" in text_cfg)
        or hasattr(text_cfg, "hc_count")
    )
    resolved = resolve_mtp_file(model_dir, mtp_weights_path)
    if is_qwen4:
        from qwen4_exp_mlx import Qwen4ExpMTP, TextArgs

        text_args = (
            TextArgs.from_dict(dict(text_cfg))
            if isinstance(text_cfg, dict)
            else (
                getattr(model.language_model, "args", text_cfg)
                if hasattr(model, "language_model")
                else text_cfg
            )
        )
        existing = getattr(model, "mtp", None)
        if isinstance(existing, Qwen4ExpMTP) and resolved is None:
            mtp = existing
        else:
            mtp = Qwen4ExpMTP(text_args)
            if resolved is not None:
                load_flash_mtp_weights_into(mtp, resolved)
        if freeze_pretrained:
            mtp.freeze()
        else:
            for lyr in mtp.layers:
                if getattr(lyr.self_attn, "indexer", None) is not None:
                    lyr.self_attn.indexer.freeze()
        fp32_eval = bool(getattr(getattr(model, "cfg", None), "fp32_lora_eval", False))
        if lora_rank > 0:
            _wrap_flash_mtp_lora(mtp, rank=lora_rank, alpha=lora_alpha, fp32_eval=fp32_eval)
        model.mtp = mtp
        model.mtp_hidden_state_mode = "widened_pre_mixer"
        mx.eval(mtp.parameters())
        return mtp

    mtp = Qwen38MTPHead(model.args, num_layers=num_layers)
    if resolved is not None:
        load_mtp_weights_into(mtp, resolved)
        if freeze_pretrained:
            mtp.freeze()
    if lora_rank > 0:
        mtp.wrap_lora(rank=lora_rank, alpha=lora_alpha)
    model.mtp = mtp
    model.mtp_hidden_state_mode = hidden_state_mode
    mx.eval(mtp.parameters())
    return mtp


# ---------------------------------------------------------------------------
# Speculative Decoding Telemetry & Stream Generators
# ---------------------------------------------------------------------------
@dataclass
class SpecDecodeStats:
    emitted_tokens: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    target_forwards: int = 0
    cache_flushes: int = 0
    think_capped: bool = False
    finish_reason: str = "length"

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_tokens / max(1, self.drafted_tokens)

    @property
    def tokens_per_target_forward(self) -> float:
        return self.emitted_tokens / max(1, self.target_forwards)


@dataclass
class SpecStep:
    token: int
    logprobs: mx.array
    finish_reason: Optional[str]
    from_draft: bool


def _sample_token(logits_1d: mx.array, sampler: Optional[Callable] = None) -> Tuple[int, mx.array]:
    f32 = logits_1d.astype(mx.float32)
    logprobs = f32 - mx.logsumexp(f32, axis=-1, keepdims=True)
    if sampler is None:
        tok = int(mx.argmax(logprobs, axis=-1).item())
    else:
        sampled = sampler(logprobs[None, :])
        tok = int(sampled.item())
    return tok, logprobs


def _draft_with_mtp(
    model: Any,
    last_hidden_slice: mx.array,
    newly_emitted: Sequence[int],
    mtp_cache: List[Any],
    num_draft: int = 1,
    sampler: Optional[Callable] = None,
) -> List[int]:
    """Update ``mtp_cache`` with verified ``(last_hidden_slice, newly_emitted)``
    and propose ``num_draft`` speculative tokens.
    """
    tok_arr = mx.array([list(newly_emitted)], dtype=mx.int32)
    chains_hidden = getattr(model, "mtp_hidden_state_mode", "") == "widened_pre_mixer"
    if chains_hidden and num_draft > 1:
        mtp_logits, h_mtp_0 = model.mtp_forward(
            last_hidden_slice, tok_arr, mtp_cache=mtp_cache, return_hidden=True
        )
        mx.eval(mtp_logits, h_mtp_0)
        cur_hid = h_mtp_0[:, -1:, :]
    else:
        mtp_logits = model.mtp_forward(last_hidden_slice, tok_arr, mtp_cache=mtp_cache)
        mx.eval(mtp_logits)
        cur_hid = last_hidden_slice[:, -1:, :]

    d0, _ = _sample_token(mtp_logits[0, -1], sampler)
    drafts = [d0]
    if num_draft <= 1:
        return drafts

    # Optional multi-step chain: snapshot mtp_cache so uncommitted chain steps
    # roll back cleanly before the next verified update.
    chain_snap = snapshot_cache(mtp_cache)
    cur_tok = d0
    for _ in range(1, num_draft):
        if chains_hidden:
            step_logits, next_hid = model.mtp_forward(
                cur_hid,
                mx.array([[cur_tok]], dtype=mx.int32),
                mtp_cache=mtp_cache,
                return_hidden=True,
            )
            mx.eval(step_logits, next_hid)
            cur_hid = next_hid[:, -1:, :]
        else:
            step_logits = model.mtp_forward(
                cur_hid, mx.array([[cur_tok]], dtype=mx.int32), mtp_cache=mtp_cache
            )
            mx.eval(step_logits)
        nxt, _ = _sample_token(step_logits[0, -1], sampler)
        drafts.append(nxt)
        cur_tok = nxt
    restore_cache(mtp_cache, chain_snap)
    return drafts


def mtp_speculative_stream(
    model: LoopedQwen38,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 512,
    num_passes: Optional[int] = None,
    num_draft: int = 1,
    eos_token_ids: Sequence[int] = (),
    sampler: Optional[Callable] = None,
    max_deferred: int = 4,
    think_end_tokens: Optional[Sequence[int]] = None,
    think_cap: Optional[int] = None,
    prefill_step_size: int = 512,
    stats_out: Optional[SpecDecodeStats] = None,
) -> Iterator[SpecStep]:
    """Lossless MTP self-speculative token stream for ``LoopedQwen38``.

    Uses Deferred-Commit Snapshot Verification: when a draft token is rejected,
    ``target_cache`` restores its zero-copy pre-verify snapshot and prepends the
    newly verified token to the next verification batch—avoiding separate 1-token
    replay passes through the 27B hybrid backbone.
    """
    if model.mtp is None:
        raise RuntimeError("model.mtp is None; call attach_mtp(model, ...) first.")
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must be non-empty")
    if max_tokens <= 0:
        return

    T = model.cfg.num_passes if num_passes is None else num_passes
    eos_set = set(eos_token_ids)
    stats = stats_out if stats_out is not None else SpecDecodeStats()
    target_cache = model.make_loop_cache(T)
    mtp_cache = model.make_mtp_cache()
    assert mtp_cache is not None

    # 1. Chunked prefill for long coding contexts (skip full vocab projection on non-final chunks)
    L = len(prompt_ids)
    pos = 0
    while L - pos > prefill_step_size:
        chunk = mx.array([list(prompt_ids[pos : pos + prefill_step_size])], dtype=mx.int32)
        _, chunk_hid = model.forward(
            chunk,
            cache=target_cache,
            num_passes=T,
            deep_supervision=False,
            skip_lm_head=True,
            return_hidden=True,
        )
        # Warm mtp_cache across prompt chunk without projecting 248k-vocab logits
        next_chunk_ids = mx.array(
            [list(prompt_ids[pos + 1 : pos + prefill_step_size + 1])], dtype=mx.int32
        )
        mtp_out = model.mtp_forward(
            chunk_hid, next_chunk_ids, mtp_cache=mtp_cache, return_normed=True
        )
        mx.eval(chunk_hid, mtp_out)
        pos += prefill_step_size

    tail = mx.array([list(prompt_ids[pos:])], dtype=mx.int32)
    logits, tail_hid = model.forward(
        tail,
        cache=target_cache,
        num_passes=T,
        deep_supervision=False,
        logit_slice=slice(-1, None),
        return_hidden=True,
    )
    stats.target_forwards += 1
    if tail.shape[1] > 1:
        mtp_warm = model.mtp_forward(
            tail_hid[:, :-1, :], tail[:, 1:], mtp_cache=mtp_cache, return_normed=True
        )
        mx.eval(logits, tail_hid, mtp_warm)
    else:
        mx.eval(logits, tail_hid)

    first_tok, first_lp = _sample_token(logits[0, -1], sampler)
    stats.emitted_tokens += 1
    if first_tok in eos_set:
        stats.finish_reason = "stop"
        yield SpecStep(first_tok, first_lp, "stop", from_draft=False)
        return
    if stats.emitted_tokens >= max_tokens:
        stats.finish_reason = "length"
        yield SpecStep(first_tok, first_lp, "length", from_draft=False)
        return
    yield SpecStep(first_tok, first_lp, None, from_draft=False)

    think_closed = think_end_tokens is None
    end_seq = list(think_end_tokens) if think_end_tokens else []
    recent_window: List[int] = [first_tok]

    def _update_think_state(tok: int):
        nonlocal think_closed
        if think_closed:
            return
        recent_window.append(tok)
        if len(recent_window) > max(8, len(end_seq) + 2):
            del recent_window[0]
        if end_seq and recent_window[-len(end_seq) :] == end_seq:
            think_closed = True

    draft_tokens = _draft_with_mtp(
        model, tail_hid[:, -1:, :], [first_tok], mtp_cache, num_draft=num_draft, sampler=sampler
    )
    pending_tokens: List[int] = [first_tok]

    while stats.emitted_tokens < max_tokens:
        # Optional hard thinking cap: force-close </think>\n\n so the model still
        # emits a complete code patch / tool call in the remaining token budget.
        if (
            not think_closed
            and think_cap is not None
            and stats.emitted_tokens >= think_cap
            and end_seq
            and stats.emitted_tokens + len(end_seq) < max_tokens
        ):
            stats.think_capped = True
            think_closed = True
            inject_seq = pending_tokens + end_seq
            inj_arr = mx.array([inject_seq], dtype=mx.int32)
            inj_logits, inj_hid = model.forward(
                inj_arr, cache=target_cache, num_passes=T, deep_supervision=False, return_hidden=True
            )
            stats.target_forwards += 1
            mx.eval(inj_logits, inj_hid)
            zero_lp = mx.zeros((inj_logits.shape[-1],), dtype=mx.float32)
            for forced_t in end_seq:
                stats.emitted_tokens += 1
                yield SpecStep(forced_t, zero_lp, None, from_draft=False)
            nxt_tok, nxt_lp = _sample_token(inj_logits[0, -1], sampler)
            stats.emitted_tokens += 1
            fin = "stop" if nxt_tok in eos_set else (
                "length" if stats.emitted_tokens >= max_tokens else None
            )
            yield SpecStep(nxt_tok, nxt_lp, fin, from_draft=False)
            if fin is not None:
                stats.finish_reason = fin
                return
            # Sync mtp_cache across forced closure tokens + nxt_tok
            mtp_sync_h = inj_hid[:, len(pending_tokens) - 1 :, :]
            draft_tokens = _draft_with_mtp(
                model, mtp_sync_h, end_seq + [nxt_tok], mtp_cache, num_draft=num_draft, sampler=sampler
            )
            pending_tokens = [nxt_tok]
            continue

        # Flush pending verified prefix if consecutive rejections accumulated
        if len(pending_tokens) > max_deferred:
            flush_ids = mx.array([pending_tokens[:-1]], dtype=mx.int32)
            fl_out = model.forward(
                flush_ids, cache=target_cache, num_passes=T, deep_supervision=False
            )
            mx.eval(fl_out)
            stats.cache_flushes += 1
            pending_tokens = [pending_tokens[-1]]

        P = len(pending_tokens)
        K = len(draft_tokens)
        stats.drafted_tokens += K

        target_snap = snapshot_cache(target_cache)
        verify_ids = mx.array([pending_tokens + draft_tokens], dtype=mx.int32)
        v_logits, v_hid = model.forward(
            verify_ids, cache=target_cache, num_passes=T, deep_supervision=False, return_hidden=True
        )
        stats.target_forwards += 1
        mx.eval(v_logits, v_hid)

        accepted_count = 0
        newly_emitted: List[int] = []
        stopped = False

        for k in range(K):
            true_tok, true_lp = _sample_token(v_logits[0, P - 1 + k], sampler)
            matched = true_tok == draft_tokens[k]
            if matched:
                accepted_count += 1
                stats.accepted_tokens += 1

            newly_emitted.append(true_tok)
            stats.emitted_tokens += 1
            _update_think_state(true_tok)

            if true_tok in eos_set:
                stats.finish_reason = "stop"
                yield SpecStep(true_tok, true_lp, "stop", from_draft=matched)
                stopped = True
                break
            if stats.emitted_tokens >= max_tokens:
                stats.finish_reason = "length"
                yield SpecStep(true_tok, true_lp, "length", from_draft=matched)
                stopped = True
                break

            yield SpecStep(true_tok, true_lp, None, from_draft=matched)
            if not matched:
                break

        if stopped:
            return

        if accepted_count == K:
            # All drafts accepted! Target cache is 100% valid; emit bonus token!
            bonus_tok, bonus_lp = _sample_token(v_logits[0, P + K - 1], sampler)
            newly_emitted.append(bonus_tok)
            stats.emitted_tokens += 1
            _update_think_state(bonus_tok)

            if bonus_tok in eos_set:
                stats.finish_reason = "stop"
                yield SpecStep(bonus_tok, bonus_lp, "stop", from_draft=False)
                return
            if stats.emitted_tokens >= max_tokens:
                stats.finish_reason = "length"
                yield SpecStep(bonus_tok, bonus_lp, "length", from_draft=False)
                return
            yield SpecStep(bonus_tok, bonus_lp, None, from_draft=False)

            pending_tokens = [bonus_tok]
        else:
            # Roll back target_cache in O(1) and carry newly verified tokens forward
            restore_cache(target_cache, target_snap)
            pending_tokens.extend(newly_emitted)

        mtp_h_slice = v_hid[:, P - 1 : P + accepted_count, :]
        draft_tokens = _draft_with_mtp(
            model, mtp_h_slice, newly_emitted, mtp_cache, num_draft=num_draft, sampler=sampler
        )


def mtp_speculative_generate(
    model: LoopedQwen38,
    prompt_ids: Sequence[int],
    **kwargs,
) -> Tuple[List[int], SpecDecodeStats]:
    stats = SpecDecodeStats()
    tokens = [
        step.token
        for step in mtp_speculative_stream(model, prompt_ids, stats_out=stats, **kwargs)
    ]
    return tokens, stats


# ---------------------------------------------------------------------------
# DFlash2 Block-Diffusion Target Adapter & Verification Loop
# ---------------------------------------------------------------------------
class DFlashTargetAdapter:
    """Exposes ``LoopedQwen38`` or ``LoopedQwen38Flash`` with the exact hidden-state
    tap contract required by ``z-lab/Qwen3.8-27B-DFlash2``, ``incoai/Qwen3.8-Flash-Next-DFlash2``,
    and ``dflash-mlx`` (auto-selecting 48L ``(5, 15, 25, 35, 45)`` vs 64L ``(5, 19, 33, 47, 61)``).
    """

    def __init__(
        self,
        model: Any,
        target_layer_ids: Optional[Sequence[int]] = None,
        num_passes: Optional[int] = None,
    ):
        self.model = model
        if target_layer_ids is None:
            is_qwen4 = getattr(model.args, "model_type", "") in (
                "qwen4_exp",
                "qwen4_exp_text",
            ) or hasattr(model.args, "hc_count")
            if is_qwen4:
                from looped_qwen38_flash import DFLASH2_FLASH_DEFAULT_LAYERS

                n_layers = len(model.layers)
                target_layer_ids = tuple(l for l in DFLASH2_FLASH_DEFAULT_LAYERS if l < n_layers)
            else:
                target_layer_ids = DFLASH2_DEFAULT_LAYERS
        self.target_layer_ids = tuple(target_layer_ids)
        self.num_passes = model.cfg.num_passes if num_passes is None else num_passes

    @property
    def embed_tokens(self):
        return self.model.embed_tokens

    @property
    def lm_head(self):
        return self.model.lm_head

    def make_cache(self) -> List[Any]:
        return self.model.make_loop_cache(self.num_passes)

    def forward_with_taps(
        self,
        tokens: mx.array,
        cache: Optional[List[Any]] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Return ``(logits, stacked_dflash_features)`` where features has shape
        ``[B, S, len(target_layer_ids) * hidden_size]``.
        """
        logits, captured = self.model.forward(
            tokens,
            cache=cache,
            num_passes=self.num_passes,
            deep_supervision=False,
            capture_layers=self.target_layer_ids,
        )
        feats = mx.concatenate([captured[lid] for lid in self.target_layer_ids], axis=-1)
        return logits, feats


def dflash_speculative_generate(
    adapter: DFlashTargetAdapter,
    drafter_fn: Callable[[mx.array, int, int], Sequence[int]],
    prompt_ids: Sequence[int],
    *,
    block_size: int = 5,
    max_tokens: int = 512,
    eos_token_ids: Sequence[int] = (),
    sampler: Optional[Callable] = None,
    max_deferred: int = 6,
) -> Tuple[List[int], SpecDecodeStats]:
    """Lossless block-parallel verification loop for DFlash2 drafters.

    ``drafter_fn(new_target_features, anchor_token_id, num_draft)`` receives the
    newly verified ``[1, M, 5 * hidden]`` target hidden-state taps from layers
    ``[5, 19, 33, 47, 61]`` (updating the drafter's internal context KV cache)
    and returns ``block_size - 1`` speculative candidate token IDs.
    """
    if block_size < 2:
        raise ValueError("block_size must be >= 2 (1 anchor + >=1 draft tokens)")
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must be non-empty")
    stats = SpecDecodeStats()
    if max_tokens <= 0:
        return [], stats
    num_draft = block_size - 1
    eos_set = set(eos_token_ids)
    out_tokens: List[int] = []

    target_cache = adapter.make_cache()
    prompt_arr = mx.array([list(prompt_ids)], dtype=mx.int32)
    logits, prompt_feats = adapter.forward_with_taps(prompt_arr, cache=target_cache)
    stats.target_forwards += 1
    mx.eval(logits, prompt_feats)

    first_tok, _ = _sample_token(logits[0, -1], sampler)
    out_tokens.append(first_tok)
    stats.emitted_tokens += 1
    if first_tok in eos_set or stats.emitted_tokens >= max_tokens:
        stats.finish_reason = "stop" if first_tok in eos_set else "length"
        return out_tokens, stats

    draft_tokens = list(drafter_fn(prompt_feats, first_tok, num_draft))[:num_draft]
    pending_tokens: List[int] = [first_tok]

    while stats.emitted_tokens < max_tokens:
        if len(pending_tokens) > max_deferred:
            flush_arr = mx.array([pending_tokens[:-1]], dtype=mx.int32)
            fl_logits, _ = adapter.forward_with_taps(flush_arr, cache=target_cache)
            mx.eval(fl_logits)
            stats.cache_flushes += 1
            pending_tokens = [pending_tokens[-1]]

        P = len(pending_tokens)
        K = len(draft_tokens)
        stats.drafted_tokens += K

        snap = snapshot_cache(target_cache)
        verify_arr = mx.array([pending_tokens + draft_tokens], dtype=mx.int32)
        v_logits, v_feats = adapter.forward_with_taps(verify_arr, cache=target_cache)
        stats.target_forwards += 1
        mx.eval(v_logits, v_feats)

        accepted = 0
        newly_emitted: List[int] = []
        stopped = False

        for k in range(K):
            true_tok, _ = _sample_token(v_logits[0, P - 1 + k], sampler)
            matched = true_tok == draft_tokens[k]
            if matched:
                accepted += 1
                stats.accepted_tokens += 1
            out_tokens.append(true_tok)
            newly_emitted.append(true_tok)
            stats.emitted_tokens += 1
            if true_tok in eos_set or stats.emitted_tokens >= max_tokens:
                stats.finish_reason = "stop" if true_tok in eos_set else "length"
                stopped = True
                break
            if not matched:
                break

        if stopped:
            return out_tokens, stats

        if accepted == K:
            bonus_tok, _ = _sample_token(v_logits[0, P + K - 1], sampler)
            out_tokens.append(bonus_tok)
            newly_emitted.append(bonus_tok)
            stats.emitted_tokens += 1
            if bonus_tok in eos_set or stats.emitted_tokens >= max_tokens:
                stats.finish_reason = "stop" if bonus_tok in eos_set else "length"
                return out_tokens, stats
            pending_tokens = [bonus_tok]
        else:
            restore_cache(target_cache, snap)
            pending_tokens.extend(newly_emitted)

        valid_feats = v_feats[:, P - 1 : P + accepted, :]
        draft_tokens = list(
            drafter_fn(valid_feats, newly_emitted[-1], num_draft)
        )[:num_draft]

    return out_tokens, stats
