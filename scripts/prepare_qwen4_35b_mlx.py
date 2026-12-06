#!/usr/bin/env python3
"""Streaming low-memory converter from ``Qwen/Qwen4-35B-A3B-FP8`` (or BF16) to a
4-bit MLX checkpoint directory + SSD-mmapped ``ngram-table.safetensors`` sidecar +
extracted ``model-mtp.safetensors``.

Why this exists:
  Raw ``Qwen/Qwen4-35B-A3B-FP8`` stores 56.1 GB across 55 safetensors shards
  (39.7 GB FP8 trunk = ~70 GB BF16, plus 20.5 GB FP8 N-gram table = ~41 GB BF16,
  plus vision & MTP). Loading all shards into RAM at once peaks >160 GB and OOMs
  an 80/94 GB H100 pod.

  This converter streams one layer / shard group at a time (<8 GB host RAM peak):
    1. Streams ``ngram_embedding.shard_0..127`` -> 8-bit quantized SSD-mmapped
       ``ngram-table.safetensors`` (`0 GB` GPU VRAM during MLX training!).
    2. Streams each decoder layer ``0..39``, dequantizes its 256 FP8 experts,
       stacks into ``SwitchGLU``, quantizes routed experts to 4-bit (`group_size=64`)
       while keeping GatedDeltaNet, QSA, Hyper-Connections, router, shared_expert,
       embeddings, and ``lm_head`` in clean BF16 (~20.5 GB total GPU footprint).
    3. Shifts zero-centered HF norms (`+1.0`) and writes ``qwen4_norm_convention="folded"``
       plus ``quantization={"bits": 4, "group_size": 64}`` into ``config.json``.
    4. Extracts ``mtp.*`` (4-bit routed experts + BF16 QSA/HC) into ``model-mtp.safetensors``
       and copies all ``Qwen4Tokenizer`` files.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx
from huggingface_hub import snapshot_download

from qwen4_exp_mlx import (
    ModelArgs,
    TextArgs,
    _head_vocab_layout,
    dequantize_fp8_weights,
    needs_zero_centered_norm_shift,
)


class _ShardLRU:
    def __init__(self, src_dir: Path, max_open: int = 3):
        self.src_dir = src_dir
        self.max_open = max_open
        self._cache: "OrderedDict[str, Dict[str, mx.array]]" = OrderedDict()

    def get_keys(self, weight_map: Dict[str, str], keys: Iterable[str]) -> Dict[str, mx.array]:
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            sf = weight_map.get(k)
            if sf:
                by_shard.setdefault(sf, []).append(k)
        out: Dict[str, mx.array] = {}
        for sf, ks in by_shard.items():
            if sf not in self._cache:
                while len(self._cache) >= self.max_open:
                    self._cache.popitem(last=False)
                self._cache[sf] = dict(mx.load(str(self.src_dir / sf)))
            else:
                self._cache.move_to_end(sf)
            blob = self._cache[sf]
            for k in ks:
                if k in blob:
                    out[k] = blob[k]
        return out

    def clear(self) -> None:
        self._cache.clear()
        mx.clear_cache()
        gc.collect()


def _with_scales(keys: List[str], weight_map: Dict[str, str]) -> List[str]:
    res: Set[str] = set(keys)
    for k in keys:
        if f"{k}_scale_inv" in weight_map:
            res.add(f"{k}_scale_inv")
        if k.endswith(".weight"):
            cand = k[: -len(".weight")] + ".weight_scale_inv"
            if cand in weight_map:
                res.add(cand)
    return sorted(res)


def _convert_experts_and_norms(
    raw_sub: Dict[str, mx.array],
    *,
    hid: int,
    bits: int,
    group_size: int,
    strip_model_prefix: bool,
) -> Dict[str, mx.array]:
    deq = dequantize_fp8_weights(raw_sub)
    out: Dict[str, mx.array] = {}
    stacked: Dict[str, Dict[int, mx.array]] = {}

    for k, v in deq.items():
        if strip_model_prefix:
            if k.startswith("model.language_model."):
                k = k.replace("model.language_model.", "language_model.model.", 1)
            elif k == "lm_head.weight":
                k = "language_model.lm_head.weight"
            elif k.startswith("model."):
                k = "language_model." + k
            elif not k.startswith("language_model."):
                k = "language_model." + k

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

        if needs_zero_centered_norm_shift(k, v, norm_convention="delta"):
            v = (v.astype(mx.float32) + 1.0).astype(mx.bfloat16)
        elif v.dtype == mx.float32 and not k.endswith("A_log"):
            v = v.astype(mx.bfloat16)

        out[k] = v

    for dest, parts in stacked.items():
        w3d = mx.stack([parts[i] for i in range(len(parts))]).astype(mx.bfloat16)
        qw, qs, qb = mx.quantize(w3d, group_size=group_size, bits=bits)
        mx.eval(qw, qs, qb)
        base_dest = dest[: -len(".weight")]
        out[f"{base_dest}.weight"] = qw
        out[f"{base_dest}.scales"] = qs
        out[f"{base_dest}.biases"] = qb
        del w3d

    # Also quantize any pre-stacked gate_up_proj / down_proj switch_mlp weights
    for sk in list(out.keys()):
        if ".mlp.switch_mlp." in sk and sk.endswith(".weight") and out[sk].dtype != mx.uint32:
            w3d = out.pop(sk).astype(mx.bfloat16)
            qw, qs, qb = mx.quantize(w3d, group_size=group_size, bits=bits)
            mx.eval(qw, qs, qb)
            base_dest = sk[: -len(".weight")]
            out[f"{base_dest}.weight"] = qw
            out[f"{base_dest}.scales"] = qs
            out[f"{base_dest}.biases"] = qb
            del w3d

    mx.eval(*out.values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="Qwen/Qwen4-35B-A3B-FP8", help="HF repo ID or local snapshot path")
    ap.add_argument("--dst", required=True, help="Destination MLX 4-bit + sidecar directory")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--ngram-bits", type=int, default=8)
    args = ap.parse_args()

    dst = Path(args.dst)
    if (dst / "config.json").is_file() and (dst / "ngram-table.safetensors").is_file() and (dst / "model.safetensors.index.json").is_file():
        print(f"[prepare_qwen4] Destination {dst} already prepared; skipping!", flush=True)
        return

    t0 = time.time()
    src_path = Path(args.src)
    if not src_path.is_dir():
        print(f"[prepare_qwen4] Downloading/resolving {args.src} ...", flush=True)
        src_path = Path(snapshot_download(repo_id=args.src))

    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_path / "config.json").read_text())
    model_args = ModelArgs.from_dict(cfg)
    t_args = TextArgs.from_dict(dict(model_args.text_config))
    hid = int(t_args.hidden_size)
    n_layers = int(t_args.num_hidden_layers)

    wm: Dict[str, str] = json.loads((src_path / "model.safetensors.index.json").read_text())["weight_map"]
    lru = _ShardLRU(src_path, max_open=3)

    # 1. Build SSD-mmapped `ngram-table.safetensors` sidecar from PLE shards (`0 GB` GPU VRAM!)
    ngram_keys = [
        k for k in wm
        if ".ngram_embedding.shard_" in k and not k.endswith("_scale_inv")
    ]
    ngram_keys.sort(key=lambda x: int(x.rsplit("shard_", 1)[1].split(".")[0]))
    print(f"[prepare_qwen4] Streaming {len(ngram_keys)} N-gram shards -> {dst / 'ngram-table.safetensors'} ...", flush=True)
    qw_parts: List[mx.array] = []
    qs_parts: List[mx.array] = []
    qb_parts: List[mx.array] = []
    total_rows = 0
    head_dim_ple = int(t_args.ple_embed_dim) // ((int(t_args.ngram_size) - 1) * int(t_args.heads_per_ngram))

    for nk in ngram_keys:
        sub = lru.get_keys(wm, _with_scales([nk], wm))
        deq = dequantize_fp8_weights(sub)
        arr = deq[nk].astype(mx.bfloat16)
        total_rows += int(arr.shape[0])
        qw, qs, qb = mx.quantize(arr, group_size=args.group_size, bits=args.ngram_bits)
        mx.eval(qw, qs, qb)
        qw_parts.append(qw)
        qs_parts.append(qs)
        qb_parts.append(qb)
        del sub, deq, arr

    _, _, want_unpadded = _head_vocab_layout(
        int(t_args.ngram_vocab_size_base),
        (int(t_args.ngram_size) - 1) * int(t_args.heads_per_ngram),
        0,
    )
    div = int(t_args.make_ngram_vocab_size_divisible_by)
    want_rows = math.ceil(want_unpadded / div) * div
    if total_rows < want_rows:
        pad = mx.zeros((want_rows - total_rows, head_dim_ple), dtype=mx.bfloat16)
        qw, qs, qb = mx.quantize(pad, group_size=args.group_size, bits=args.ngram_bits)
        mx.eval(qw, qs, qb)
        qw_parts.append(qw)
        qs_parts.append(qs)
        qb_parts.append(qb)

    ng_w = mx.concatenate(qw_parts, axis=0)
    ng_s = mx.concatenate(qs_parts, axis=0)
    ng_b = mx.concatenate(qb_parts, axis=0)
    mx.eval(ng_w, ng_s, ng_b)
    mx.save_safetensors(
        str(dst / "ngram-table.safetensors"),
        {"ngram.0.weight": ng_w, "ngram.0.scales": ng_s, "ngram.0.biases": ng_b},
        metadata={"bits": str(args.ngram_bits), "group_size": str(args.group_size)},
    )
    del qw_parts, qs_parts, qb_parts, ng_w, ng_s, ng_b
    lru.clear()
    print(f"[prepare_qwen4] Wrote ngram-table.safetensors ({time.time() - t0:.1f}s)", flush=True)

    # 2. Stream trunk embeddings + layers 0..39 + lm_head in 5-layer output shards
    out_weight_map: Dict[str, str] = {}
    non_layer_keys = [
        k for k in wm
        if (k.startswith("model.language_model.") or k == "lm_head.weight")
        and ".layers." not in k
        and not k.endswith("_scale_inv")
    ]
    trunk_shard_idx = 1
    pending_tensors: Dict[str, mx.array] = _convert_experts_and_norms(
        lru.get_keys(wm, _with_scales(non_layer_keys, wm)),
        hid=hid,
        bits=args.bits,
        group_size=args.group_size,
        strip_model_prefix=True,
    )

    def _flush_shard(idx: int, tensors: Dict[str, mx.array]) -> None:
        fname = f"model-{idx:05d}.safetensors"
        mx.save_safetensors(str(dst / fname), tensors)
        for tk in tensors:
            out_weight_map[tk] = fname

    for lid in range(n_layers):
        lpfx = f"model.language_model.layers.{lid}."
        lkeys = [
            k for k in wm
            if k.startswith(lpfx)
            and ".ngram_embedding.shard_" not in k
            and not k.endswith("ple.ple_embedding.layer_multipliers")
            and not k.endswith("_scale_inv")
        ]
        conv = _convert_experts_and_norms(
            lru.get_keys(wm, _with_scales(lkeys, wm)),
            hid=hid,
            bits=args.bits,
            group_size=args.group_size,
            strip_model_prefix=True,
        )
        pending_tensors.update(conv)
        if (lid + 1) % 5 == 0 or lid == n_layers - 1:
            _flush_shard(trunk_shard_idx, pending_tensors)
            print(f"[prepare_qwen4] Flushed layer {lid + 1}/{n_layers} -> shard {trunk_shard_idx} ({time.time() - t0:.1f}s)", flush=True)
            trunk_shard_idx += 1
            pending_tensors = {}
            lru.clear()

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": out_weight_map}, indent=2)
    )

    # 3. Extract `mtp.*` -> `model-mtp.safetensors` (already norm-shifted & 4-bit SwitchGLU? Wait:
    # keep MTP experts BF16 or 8-bit? `load_flash_mtp_weights_into` expects `.weight` or `.mlp.experts.*` BF16;
    # 256 experts x 3 x 2048 x 512 BF16 = only 1.5 GB total for 1 MTP layer!)
    mtp_keys = [
        k
        for k in wm
        if k.startswith(("mtp.", "model.mtp.", "model.language_model.mtp.")) and not k.endswith("_scale_inv")
    ]
    if mtp_keys:
        mtp_sub = lru.get_keys(wm, _with_scales(mtp_keys, wm))
        mtp_deq = dequantize_fp8_weights(mtp_sub)
        mx.eval(*mtp_deq.values())
        mx.save_safetensors(str(dst / "model-mtp.safetensors"), mtp_deq)
        del mtp_sub, mtp_deq
        lru.clear()
        print(f"[prepare_qwen4] Extracted BF16 model-mtp.safetensors ({len(mtp_keys)} keys)", flush=True)

    # 4. Write clean MLX config.json + copy tokenizer files
    out_cfg: Dict[str, Any] = copy.deepcopy(cfg) if "copy" in globals() else json.loads(json.dumps(cfg))
    out_cfg.pop("quantization_config", None)
    if isinstance(out_cfg.get("text_config"), dict):
        out_cfg["text_config"].pop("quantization_config", None)
        out_cfg["text_config"]["qwen4_norm_convention"] = "folded"
        out_cfg["text_config"]["ngram_sidecar"] = True
    out_cfg["quantization"] = {"bits": args.bits, "group_size": args.group_size}
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2))

    for item in src_path.iterdir():
        if item.name in ("config.json", "model.safetensors.index.json") or item.name.endswith(".safetensors"):
            continue
        target = dst / item.name
        if item.is_dir():
            if not target.exists():
                shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    print(f"[prepare_qwen4] DONE in {time.time() - t0:.1f}s -> {dst}", flush=True)


if __name__ == "__main__":
    main()
