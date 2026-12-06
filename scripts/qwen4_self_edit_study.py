#!/usr/bin/env python3
"""Experiment B (+ Unified Final Scorecard):
Scale-Matched `6`-Knob Blind Diagnostic Adapter Self-Editing (`Fan et al.`, `arXiv:2611.21885`)
vs. Equal-Budget `6`-Point Maximin Latin-Hypercube Sweep on `Looped-Qwen4-35B-A3B`.

Incorporates all Adversarial Audit fixes (`[CRITICAL-1]`, `[CRITICAL-4]`, `[CRITICAL-5]`, `[HIGH-1]`):
  1. **Scale-Matched `theta_1..theta_6 in [-1, +1]` (`theta = 0` is bit-identical baseline):**
     Measures actual tensor RMS in the starting checkpoint so every knob induces a matched
     multi-BF16-ULP (`~2%-15%`) hidden-state effect, keeps `cd_omega = 0.0` strictly fixed
     during search (`0` variance dominance or prompt prior bias), and applies `dkappa`
     **strictly pre-tanh** (`1 + tanh(m * dkappa_raw)`).
  2. **Uncontaminated `Medium + Hard` `Practice32` & `Val32` (`0` Easy / Saturated Ceiling Items):**
     Constructs `Final` (`LCB60` union `DSV41_ALL33` union `AIME25`, deduplicated by ID), then
     selects `Practice32` (`16 Med + 16 Hard`) and `Val32` (`16 Med + 16 Hard`) exclusively from
     remaining `LiveCodeBench v6 + v5` `Medium/Hard` problems scrubbed at `0.00%` 8-gram overlap
     against `Final` AND `sft_verified_qwen4_35b.jsonl`.
  3. **Matched `6`-Eval Search Budget (`cap = 16,384`, `temp = 0.0` greedy on `Practice32`/`Val32`):**
     `6` Maximin LHS points vs `3` independent blind Self-Editor sessions × `<= 2` proposals
     (`WITHDRAW`-capable), gated on `Val32` with dense token-efficiency tie-breaking.
  4. **Same-Pod `B=104` Continuous-Batched `Final x 2 seeds` (`temp=0.6, top_p=0.95, cap=28,672`):**
     Evaluates all arms fresh on the identical H200 pod in single `2 * |Final|` continuous batches
     and computes `10,000`-resample **problem-cluster paired bootstrap** 95% CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch as st_torch
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from curate_qwen4_v11_rows import build_forbidden_index, is_contaminated, norm_text
from eval_public_coding import (
    build_aime_prompt,
    build_lcb_prompt,
    extract_code,
    grade_aime,
    grade_livecodebench,
)

DSV41_ALL33_IDS: Tuple[str, ...] = (
    "arc190_d", "arc196_b", "arc193_b", "3674", "3697", "3714", "3750", "3751",
    "3764", "3770", "3783", "abc388_c", "abc388_e", "abc389_f", "abc394_f", "abc396_g",
    "abc397_c", "abc397_g", "abc398_c", "abc400_c", "arc193_a", "arc194_e", "arc195_c",
    "arc196_c", "3701", "abc389_g", "abc390_g", "abc392_g", "abc394_g", "abc397_f",
    "arc192_e", "arc194_b", "abc388_f",
)


def _hf_dl(repo_id: str, filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", cache_dir=str(cache_dir)))


# ==============================================================================
# 1. Scale-Matched `6`-Knob Adapter Patcher (`theta in [-1, +1]^6`)
# ==============================================================================


def _rms_np(t: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(t.float().pow(2))).item())


def calibrate_knob_spec(base_ckpt: Path) -> Dict[str, Any]:
    """Inspect `base_ckpt` tensor RMS values and build a scale-matched 6-knob specification."""
    sd = st_torch.load_file(str(base_ckpt), device="cpu")
    gs_rms = max(_rms_np(sd["workspace_entry.g_state_base"]), 1e-4)
    gm_rms = max(_rms_np(sd["workspace_entry.g_mix_base"]), 1e-4)
    early_gam = max(
        0.5 * (_rms_np(sd["cross_pass_mixers.15.gamma"]) + _rms_np(sd["cross_pass_mixers.19.gamma"])),
        1e-4,
    )
    late_gam = max(
        0.5 * (_rms_np(sd["cross_pass_mixers.23.gamma"]) + _rms_np(sd["cross_pass_mixers.27.gamma"])),
        1e-4,
    )
    dk_rms = max(
        0.25
        * sum(_rms_np(sd[f"cross_pass_mixers.{l}.delta_kappa"]) for l in (15, 19, 23, 27)),
        1e-4,
    )
    lora_b_keys = [k for k in sd if k.endswith(".lora_b")]
    lora_b_rms = (
        sum(_rms_np(sd[k]) for k in lora_b_keys) / len(lora_b_keys) if lora_b_keys else 0.0
    )
    has_active_lora = lora_b_rms > 1e-5

    def _up_mult(cur_rms: float, target_rms: float, cap: float = 28.0) -> float:
        return float(min(cap, max(2.0, target_rms / max(cur_rms, 1e-5))))

    spec = {
        "base_ckpt": str(base_ckpt),
        "has_active_lora": has_active_lora,
        "measured_rms": {
            "g_state_base": round(gs_rms, 6),
            "g_mix_base": round(gm_rms, 6),
            "gamma_early": round(early_gam, 6),
            "gamma_late": round(late_gam, 6),
            "delta_kappa": round(dk_rms, 6),
            "lora_b": round(lora_b_rms, 6),
        },
        "knobs": [
            {
                "name": "theta_1",
                "role": "Shared state-carry amplitude across recurrent passes (scales pre-tanh g_state_base)",
                "min_mult": 0.35,
                "max_mult": round(_up_mult(gs_rms, 0.18, cap=12.0), 4),
            },
            {
                "name": "theta_2",
                "role": "Final-pass vs intermediate-pass state-carry tilt (directional g_state_base offset added to Pass 2 relative to Pass 1)",
                "max_tilt_frac": 0.55,
            },
            {
                "name": "theta_3",
                "role": "Learned rank-128 workspace nonlinear update amplitude (scales pre-tanh g_mix*)",
                "min_mult": 0.25,
                "max_mult": round(_up_mult(gm_rms, 0.045, cap=24.0), 4),
            },
            {
                "name": "theta_4",
                "role": "Early-core (macro-blocks 1-2) cross-pass residual message gate (scales pre-tanh gamma on mixers 15, 19)",
                "min_mult": 0.25,
                "max_mult": round(_up_mult(early_gam, 0.035, cap=28.0), 4),
            },
            {
                "name": "theta_5",
                "role": "Late-core (macro-blocks 3-4) cross-pass residual message gate (scales pre-tanh gamma on mixers 23, 27)",
                "min_mult": 0.25,
                "max_mult": round(_up_mult(late_gam, 0.035, cap=28.0), 4),
            },
            {
                "name": "theta_6",
                "role": (
                    "Core & Coda low-rank projection amplitude (scales active lora_b)"
                    if has_active_lora
                    else "Cross-pass block skip-gain modulation (scales raw pre-tanh delta_kappa inside 1 + tanh(dkappa))"
                ),
                "mode": "lora_b_scale" if has_active_lora else "pre_tanh_dkappa_scale",
                "min_mult": 0.40 if has_active_lora else 0.25,
                "max_mult": 1.85 if has_active_lora else round(_up_mult(dk_rms, 0.030, cap=28.0), 4),
            },
        ],
    }
    return spec


def _export_v1_dict_to_alesha_v3(
    canonical_tensors: Dict[str, torch.Tensor],
    meta_v1: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Convert canonical `looped-qwen4-exp-v1` tensors + metadata into `alesha-v3` layout
    consumed by `vllm_looped_qwen38` (`reload_loop_adapters`) and `LoopedQwen4Moe` (`MLX`).
    """
    lc = dict(meta_v1.get("loop_config") or {})
    cs = int(lc.get("core_start", 12))
    ce = int(lc.get("core_end", 28))
    router_sub = "mlp.gate.lora_proj"
    out: Dict[str, torch.Tensor] = {}

    for k, t in canonical_tensors.items():
        tf = t.detach().cpu().float().contiguous()
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = tf
        elif k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (tf.reshape(-1) + 1.0).contiguous()
        elif k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = tf.reshape(-1).contiguous()
        elif k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = tf.reshape(tf.shape[0], -1).contiguous()
        elif k.startswith("cross_pass_mixers."):
            parts = k.split(".")
            lid = int(parts[1])
            step_idx = lid - cs
            rest = ".".join(parts[2:])
            pfx = f"core_steps.{step_idx}.mixer."
            if rest == "norm.weight":
                out[pfx + rest] = (tf.reshape(-1) + 1.0).contiguous()
            elif rest in ("gamma", "delta_kappa"):
                out[pfx + rest] = tf.reshape(-1).contiguous()
            elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                out[pfx + rest] = tf.reshape(tf.shape[0], -1).contiguous()
            else:
                out[pfx + rest] = tf
        elif k.startswith("layers."):
            parts = k.split(".")
            lid = int(parts[1])
            rest = ".".join(parts[2:])
            rest_v3 = f"mlp.gate.{rest[len(router_sub) + 1:]}" if rest.startswith(f"{router_sub}.") else rest
            if cs <= lid < ce:
                out[f"core_steps.{lid - cs}.layer.{rest_v3}"] = tf
            else:
                out[f"coda.{lid - ce}.{rest_v3}"] = tf
        else:
            out[k] = tf

    gate_rank = int(lc.get("gate_lora_rank", lc.get("router_lora_rank", 0)))
    coda_gate_rank = int(lc.get("coda_gate_lora_rank", lc.get("coda_router_lora_rank", 0)))
    meta_v3: Dict[str, Any] = {
        "version": 3,
        "step": int(meta_v1.get("step", 0)),
        "T_max": int(lc.get("max_trained_passes", lc.get("num_passes", 3))),
        "num_tensors": len(out),
        "num_parameters": int(sum(t.numel() for t in out.values())),
        "loop_config": {
            "mode": "gated_workspace",
            "core_start": cs,
            "core_end": ce,
            "num_passes": int(lc.get("num_passes", 3)),
            "max_passes": int(lc.get("max_passes", 8)),
            "max_trained_passes": int(lc.get("max_trained_passes", 3)),
            "hc_count": int(lc.get("hc_count", 4)),
            "hidden_size": int(lc.get("hidden_size", 2048)),
            "entry_rank": int(lc.get("entry_rank", 128)),
            "mixer_rank": int(lc.get("mixer_rank", 128)),
            "lora_rank": int(lc.get("lora_rank", 16)),
            "lora_alpha": float(lc.get("lora_alpha", 32.0)),
            "coda_lora_rank": int(lc.get("coda_lora_rank", 16)),
            "coda_lora_layers": int(lc.get("coda_lora_layers", 8)),
            "lora_moe_router": bool(gate_rank > 0 or coda_gate_rank > 0),
            "router_lora_rank": gate_rank,
            "coda_router_lora_rank": coda_gate_rank,
            "per_pass_conditioning": bool(lc.get("per_pass_conditioning", True)),
            "delta_rms_match": bool(lc.get("delta_rms_match", True)),
            "loop_cd_omega": 0.0,
            "loop_cd_ref": str(lc.get("loop_cd_ref", "first")),
            "loop_cd_rms_match": bool(lc.get("loop_cd_rms_match", True)),
            "loop_cd_rms_mode": str(lc.get("loop_cd_rms_mode", "per_stream")),
            "mixer_layers": list(lc.get("mixer_layers", [15, 19, 23, 27])),
            "mixer_source": str(lc.get("mixer_source", "core_exit")),
            "s_hat_mode": str(lc.get("s_hat_mode", "rms_match")),
        },
    }
    if "val" in meta_v1:
        meta_v3["val"] = meta_v1["val"]
    if "self_edit" in meta_v1:
        meta_v3["self_edit"] = meta_v1["self_edit"]
    return out, meta_v3


def ensure_alesha_v3_pair(v1_ckpt: Path) -> Path:
    """Ensure `<stem>_alesha_v3.safetensors` + `.json` exist alongside a `looped-qwen4-exp-v1` checkpoint,
    verifying `source_v1_sha256` so overwritten/conjugated `v1` files never serve a stale `_alesha_v3` twin.
    """
    v1_ckpt = Path(v1_ckpt)
    if v1_ckpt.name.endswith("_alesha_v3.safetensors"):
        return v1_ckpt
    src_sha = hashlib.sha256(v1_ckpt.read_bytes()).hexdigest()
    v3_ckpt = v1_ckpt.with_name(v1_ckpt.stem + "_alesha_v3.safetensors")
    v3_json = v3_ckpt.with_suffix(".json")
    if v3_ckpt.is_file() and v3_json.is_file():
        try:
            cached_meta = json.loads(v3_json.read_text(encoding="utf-8"))
            if cached_meta.get("source_v1_sha256") == src_sha:
                return v3_ckpt
        except Exception:
            pass
    sd_v1 = st_torch.load_file(str(v1_ckpt), device="cpu")
    meta_v1 = (
        json.loads(v1_ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        if v1_ckpt.with_suffix(".json").is_file()
        else {"format": "looped-qwen4-exp-v1"}
    )
    sd_v3, meta_v3 = _export_v1_dict_to_alesha_v3(sd_v1, meta_v1)
    st_torch.save_file(sd_v3, str(v3_ckpt), metadata={"format": "alesha-v3"})
    meta_v3["sha256"] = hashlib.sha256(v3_ckpt.read_bytes()).hexdigest()
    meta_v3["source_v1_sha256"] = src_sha
    v3_json.write_text(json.dumps(meta_v3, indent=2), encoding="utf-8")
    return v3_ckpt


def _asym_log_mult(theta_val: float, min_mult: float, max_mult: float) -> float:
    x = max(-1.0, min(1.0, float(theta_val)))
    if abs(x) < 1e-12:
        return 1.0
    if x > 0.0:
        return math.exp(x * math.log(float(max_mult)))
    return math.exp((-x) * math.log(float(min_mult)))


@torch.no_grad()
def apply_six_knob_edit(
    base_ckpt: Path,
    out_ckpt: Path,
    theta: Sequence[float],
    knob_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply `theta in [-1, +1]^6` to `base_ckpt`, writing checksummed `out_ckpt` + `.json`.

    Guarantees:
      * `theta == [0, 0, 0, 0, 0, 0]` preserves every tensor bit-for-bit.
      * Never touches `one_plus_dkappa_tanh`; operates strictly on raw `looped-qwen4-exp-v1` tensors.
    """
    if len(theta) != 6:
        raise ValueError(f"Expected 6 knob values, got {len(theta)}")
    th = [max(-1.0, min(1.0, float(v))) for v in theta]
    sd = st_torch.load_file(str(base_ckpt), device="cpu")
    if any(k.endswith("one_plus_dkappa_tanh") or k.startswith("pass.") for k in sd):
        raise ValueError("apply_six_knob_edit requires raw looped-qwen4-exp-v1 checkpoint, not pre-folded sidecar!")

    ks = knob_spec["knobs"]
    m1 = _asym_log_mult(th[0], ks[0]["min_mult"], ks[0]["max_mult"])
    tilt2 = th[1] * float(ks[1]["max_tilt_frac"])
    m3 = _asym_log_mult(th[2], ks[2]["min_mult"], ks[2]["max_mult"])
    m4 = _asym_log_mult(th[3], ks[3]["min_mult"], ks[3]["max_mult"])
    m5 = _asym_log_mult(th[4], ks[4]["min_mult"], ks[4]["max_mult"])
    m6 = _asym_log_mult(th[5], ks[5]["min_mult"], ks[5]["max_mult"])

    if any(abs(v) > 1e-12 for v in th):
        gs_base_orig = sd["workspace_entry.g_state_base"].float().clone()
        # Knob 1: shared state-carry scale
        for k in ("workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem"):
            if k in sd:
                sd[k] = (sd[k].float() * m1).to(sd[k].dtype).contiguous()
        # Knob 2: Pass-2 (`p_idx=1`) vs Pass-1 (`p_idx=0`) tilt along unit-RMS `gs_base` direction (`[MEDIUM-2]`)
        if abs(tilt2) > 1e-12 and "workspace_entry.g_state_pass" in sd:
            gsp = sd["workspace_entry.g_state_pass"].float().clone()
            orig_rms = max(float(torch.sqrt(torch.mean(gs_base_orig.pow(2))).item()), 1e-5)
            unit_dir = gs_base_orig / orig_rms
            target_amp = max(0.08, m1 * orig_rms)
            delta_tilt = (tilt2 * target_amp) * unit_dir
            gsp[0] = gsp[0] - 0.5 * delta_tilt
            gsp[1] = gsp[1] + 0.5 * delta_tilt
            sd["workspace_entry.g_state_pass"] = gsp.to(sd["workspace_entry.g_state_pass"].dtype).contiguous()
        # Knob 3: g_mix*
        for k in ("workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem"):
            if k in sd:
                sd[k] = (sd[k].float() * m3).to(sd[k].dtype).contiguous()
        # Knob 4: early mixers 15, 19 gamma*
        for lid in (15, 19):
            for suf in ("gamma", "gamma_pass", "gamma_rem"):
                k = f"cross_pass_mixers.{lid}.{suf}"
                if k in sd:
                    sd[k] = (sd[k].float() * m4).to(sd[k].dtype).contiguous()
        # Knob 5: late mixers 23, 27 gamma*
        for lid in (23, 27):
            for suf in ("gamma", "gamma_pass", "gamma_rem"):
                k = f"cross_pass_mixers.{lid}.{suf}"
                if k in sd:
                    sd[k] = (sd[k].float() * m5).to(sd[k].dtype).contiguous()
        # Knob 6: active lora_b OR raw pre-tanh delta_kappa*
        if ks[5]["mode"] == "lora_b_scale":
            for k in list(sd.keys()):
                if k.endswith(".lora_b"):
                    sd[k] = (sd[k].float() * m6).to(sd[k].dtype).contiguous()
        else:
            for lid in (15, 19, 23, 27):
                for suf in ("delta_kappa", "dkappa_pass", "dkappa_rem"):
                    k = f"cross_pass_mixers.{lid}.{suf}"
                    if k in sd:
                        sd[k] = (sd[k].float() * m6).to(sd[k].dtype).contiguous()

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    st_torch.save_file(sd, str(out_ckpt))
    digest = hashlib.sha256(out_ckpt.read_bytes()).hexdigest()

    base_json = base_ckpt.with_suffix(".json")
    meta = json.loads(base_json.read_text(encoding="utf-8")) if base_json.is_file() else {"format": "looped-qwen4-exp-v1"}
    meta["sha256"] = digest
    if "loop_config" in meta and isinstance(meta["loop_config"], dict):
        meta["loop_config"]["loop_cd_omega"] = 0.0
    edit_rec = {
        "theta": [round(x, 5) for x in th],
        "effective_multipliers": {
            "m1_g_state": round(m1, 5),
            "tilt2_p2_minus_p1": round(tilt2, 5),
            "m3_g_mix": round(m3, 5),
            "m4_gamma_early": round(m4, 5),
            "m5_gamma_late": round(m5, 5),
            "m6_sixth": round(m6, 5),
            "m6_mode": ks[5]["mode"],
        },
        "sha256": digest,
    }
    meta["self_edit"] = edit_rec
    out_ckpt.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Also write the `alesha-v3` twin required by `vLLM` (`reload_loop_adapters`) & `LoopedQwen4Moe` (`MLX`)
    v3_ckpt = out_ckpt.with_name(out_ckpt.stem + "_alesha_v3.safetensors")
    sd_v3, meta_v3 = _export_v1_dict_to_alesha_v3(sd, meta)
    st_torch.save_file(sd_v3, str(v3_ckpt), metadata={"format": "alesha-v3"})
    meta_v3["sha256"] = hashlib.sha256(v3_ckpt.read_bytes()).hexdigest()
    meta_v3["source_v1_sha256"] = digest
    v3_ckpt.with_suffix(".json").write_text(json.dumps(meta_v3, indent=2), encoding="utf-8")
    edit_rec["alesha_v3_ckpt"] = str(v3_ckpt)
    return edit_rec


def generate_maximin_lhs(n_points: int = 6, n_dims: int = 6, seed: int = 20261205, n_trials: int = 4000) -> List[List[float]]:
    """Deterministic Maximin Latin-Hypercube design in `[-1, +1]^n_dims`."""
    rng = random.Random(seed)
    best_pts: Optional[np.ndarray] = None
    best_min_dist = -1.0

    for _ in range(n_trials):
        pts = np.zeros((n_points, n_dims), dtype=np.float64)
        for d in range(n_dims):
            perm = list(range(n_points))
            rng.shuffle(perm)
            for i, stratum in enumerate(perm):
                u = (stratum + rng.uniform(0.15, 0.85)) / float(n_points)
                pts[i, d] = -1.0 + 2.0 * u
        # Pairwise Euclidean distance
        diffs = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
        np.fill_diagonal(dists, np.inf)
        min_d = float(np.min(dists))
        if min_d > best_min_dist:
            best_min_dist = min_d
            best_pts = pts

    assert best_pts is not None
    return [[round(float(x), 4) for x in row] for row in best_pts]


# ==============================================================================
# 2. Disjoint Medium/Hard Split Builder & Contamination Gate (`[CRITICAL-5]`)
# ==============================================================================


def build_frozen_splits(
    cache_dir: Path,
    out_dir: Path,
    *,
    sft_jsonl: Optional[Path] = None,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Construct locked, 0%-overlap `Practice32`, `Val32`, and `Final` (`LCB60 + ALL33 + AIME25`)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t6_path = _hf_dl("livecodebench/code_generation_lite", "test6.jsonl", cache_dir)
    t5_path = _hf_dl("livecodebench/code_generation_lite", "test5.jsonl", cache_dir)
    lcb6_all = [json.loads(l) for l in t6_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    lcb5_all = [json.loads(l) for l in t5_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Exact `lcb_60` construction matching `vllm_eval_v4_six_arm.py` (`seed = 42`)
    rng42 = random.Random(42)
    by_diff6: Dict[str, list] = {}
    for row in lcb6_all:
        by_diff6.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
    lcb_60: List[dict] = []
    for _, rows in sorted(by_diff6.items()):
        rc = list(rows)
        rng42.shuffle(rc)
        take = max(1, round(60 * len(rc) / len(lcb6_all)))
        lcb_60.extend(rc[:take])
    lcb_60 = lcb_60[:60]
    ids_60 = {str(r["question_id"]) for r in lcb_60}

    lcb6_by_id = {str(r["question_id"]): r for r in lcb6_all}
    all33_items = [lcb6_by_id[qid] for qid in DSV41_ALL33_IDS if qid in lcb6_by_id]
    ids_all33 = {str(r["question_id"]) for r in all33_items}

    # AIME 2025 (30 items)
    from vllm_eval_v4_six_arm import download_parquet_cached
    import pyarrow.parquet as pq

    dl_a25 = download_parquet_cached(
        "https://huggingface.co/api/datasets/yentinglin/aime_2025/parquet/default/train/0.parquet",
        cache_dir / "aime_2025.parquet",
    )
    aime25 = [
        {"id": f"aime25_{idx}", "problem": r["problem"], "answer": str(r["answer"]), "suite": "aime_2025"}
        for idx, r in enumerate(pq.read_table(str(dl_a25)).to_pylist())
    ]

    # Deduplicated Final problem clusters (`LCB60` + unique `ALL33` + `AIME25`)
    final_clusters: List[dict] = []
    seen_final_ids = set()
    for r in lcb_60:
        qid = str(r["question_id"])
        seen_final_ids.add(qid)
        final_clusters.append({
            "cluster_id": f"lcb_{qid}",
            "question_id": qid,
            "kind": "lcb",
            "in_lcb60": True,
            "in_all33": qid in ids_all33,
            "difficulty": str(r.get("difficulty", "medium")).lower(),
            "prompt": build_lcb_prompt(r),
            "item": r,
        })
    for r in all33_items:
        qid = str(r["question_id"])
        if qid in seen_final_ids:
            continue
        seen_final_ids.add(qid)
        final_clusters.append({
            "cluster_id": f"lcb_{qid}",
            "question_id": qid,
            "kind": "lcb",
            "in_lcb60": False,
            "in_all33": True,
            "difficulty": str(r.get("difficulty", "hard")).lower(),
            "prompt": build_lcb_prompt(r),
            "item": r,
        })
    for a in aime25:
        final_clusters.append({
            "cluster_id": a["id"],
            "question_id": a["id"],
            "kind": "aime",
            "in_lcb60": False,
            "in_all33": False,
            "difficulty": "hard",
            "prompt": build_aime_prompt(a),
            "item": a,
        })

    # Build forbidden contamination index from RAW problem statements (`[CRITICAL-1]`: never wrapped prompts!)
    def _raw_cluster_text(c: dict) -> str:
        it = c.get("item") or {}
        if c.get("kind") == "aime":
            return str(it.get("problem", c.get("prompt", "")))
        return str(it.get("question_content", c.get("prompt", "")))

    forbidden_texts = [_raw_cluster_text(c) for c in final_clusters]
    if sft_jsonl and sft_jsonl.is_file():
        for line in sft_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages") or []
            u_txt = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") in ("user", "system"))
            forbidden_texts.append(u_txt or str(row.get("prompt", "")))

    exact_forbid, grams_forbid = build_forbidden_index(forbidden_texts)

    # Candidate pool for Practice32 + Val32: strictly Medium + Hard (`0` Easy!) outside Final & SFT
    med_pool: List[dict] = []
    hard_pool: List[dict] = []
    used_qids = set(seen_final_ids)

    for src_tag, pool in (("lcb_v6", lcb6_all), ("lcb_v5", lcb5_all)):
        for r in pool:
            qid = str(r["question_id"])
            if qid in used_qids:
                continue
            diff = str(r.get("difficulty", "")).lower()
            if diff not in ("medium", "hard"):
                continue
            raw_q_txt = str(r.get("question_content", ""))
            if is_contaminated(raw_q_txt, exact_forbid, grams_forbid):
                continue
            p_txt = build_lcb_prompt(r)
            used_qids.add(qid)
            entry = {
                "cluster_id": f"{src_tag}_{qid}",
                "question_id": qid,
                "source": src_tag,
                "kind": "lcb",
                "difficulty": diff,
                "prompt": p_txt,
                "item": r,
            }
            if diff == "medium":
                med_pool.append(entry)
            else:
                hard_pool.append(entry)

    rng = random.Random(seed)
    rng.shuffle(med_pool)
    rng.shuffle(hard_pool)
    if len(hard_pool) < 20 or (len(med_pool) + len(hard_pool)) < 64:
        raise RuntimeError(f"Insufficient uncontaminated Med/Hard LCB items: med={len(med_pool)}, hard={len(hard_pool)}")

    n_hard_each = min(16, len(hard_pool) // 2)
    n_med_each = 32 - n_hard_each
    if len(med_pool) < 2 * n_med_each:
        raise RuntimeError(f"Insufficient uncontaminated Med LCB items: med={len(med_pool)}, need={2 * n_med_each}")

    practice32 = med_pool[:n_med_each] + hard_pool[:n_hard_each]
    val32 = med_pool[n_med_each : 2 * n_med_each] + hard_pool[n_hard_each : 2 * n_hard_each]
    rng.shuffle(practice32)
    rng.shuffle(val32)

    manifest = {
        "seed": seed,
        "practice32_ids": [x["cluster_id"] for x in practice32],
        "val32_ids": [x["cluster_id"] for x in val32],
        "final_cluster_ids": [x["cluster_id"] for x in final_clusters],
        "counts": {
            "practice32": len(practice32),
            "val32": len(val32),
            "final_unique_clusters": len(final_clusters),
            "lcb60": sum(1 for x in final_clusters if x["in_lcb60"]),
            "dsv41_all33": sum(1 for x in final_clusters if x["in_all33"]),
            "aime25": sum(1 for x in final_clusters if x["kind"] == "aime"),
        },
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()
    (out_dir / "frozen_splits_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Also save all RAW eval+practice+val problem texts so `curate_qwen4_v11_rows.py` scrubs against Practice32 & Val32 too!
    all_eval_prompts = [_raw_cluster_text(x) for x in (practice32 + val32 + final_clusters)]
    (out_dir / "all_eval_prompts.json").write_text(json.dumps(all_eval_prompts), encoding="utf-8")

    return {
        "practice32": practice32,
        "val32": val32,
        "final_clusters": final_clusters,
        "manifest": manifest,
    }


# ==============================================================================
# 3. Grading, Blind Self-Editor Prompt & Problem-Cluster Paired Bootstrap
# ==============================================================================


def grade_cluster_generation(entry: dict, raw_text: str, finish_reason: str) -> Dict[str, Any]:
    """Symmetric `stop`-only grading (`Issue #3 A6`) with detailed failure classification."""
    stopped = str(finish_reason).lower() == "stop"
    if not stopped:
        return {"passed": False, "failure_class": "cap_hit", "extracted": False}
    if "</think>" not in raw_text:
        return {"passed": False, "failure_class": "unclosed_think", "extracted": False}
    if entry["kind"] == "aime":
        ok = bool(grade_aime(entry["item"], raw_text))
        return {
            "passed": ok,
            "failure_class": "pass" if ok else "wrong_answer",
            "extracted": "\\boxed" in raw_text,
        }
    code = extract_code(raw_text, thinking=True)
    if not code:
        return {"passed": False, "failure_class": "missing_code", "extracted": False}
    ok = bool(grade_livecodebench(entry["item"], code, timeout_s=10.0))
    return {
        "passed": ok,
        "failure_class": "pass" if ok else "wrong_completed_code",
        "extracted": True,
    }


def build_blind_editor_prompt(
    knob_spec: Dict[str, Any],
    baseline_summary: Dict[str, Any],
    telemetry: Dict[str, Any],
    prior_attempt: Optional[Dict[str, Any]] = None,
    session_id: int = 1,
) -> str:
    """Blind `theta_1..theta_6 in [-1, +1]` prompt (`0` LoopCD / external benchmark mentions)."""
    knob_lines = []
    for k in knob_spec["knobs"]:
        knob_lines.append(f"- `{k['name']}` in `[-1.0, +1.0]` (`0.0` = unchanged baseline): {k['role']}")
    knobs_doc = "\n".join(knob_lines)

    hist_block = ""
    if prior_attempt is not None:
        hist_block = (
            "\n### Previous Candidate Result in This Session\n"
            f"```json\n{json.dumps(prior_attempt, indent=2)}\n```\n"
        )

    return (
        "You are configuring bounded dimensionless control coordinates `theta = [theta_1, ..., theta_6]` "
        "in `[-1.0, +1.0]^6` (`theta = [0,0,0,0,0,0]` is the unmodified starting recurrent-depth adapter "
        "running `T = 3` passes over middle transformer blocks) to maximize strict execution-verified Pass@1 "
        "and reduce unnecessary cap-hit length spin on 32 Medium/Hard competitive coding tasks.\n\n"
        f"### Control Coordinates (Session #{session_id})\n"
        f"{knobs_doc}\n\n"
        "### Baseline `theta = [0,0,0,0,0,0]` Practice-32 Outcome & Pass-Boundary Activation Telemetry\n"
        f"```json\n{json.dumps({'practice32': baseline_summary, 'pass_boundary_telemetry': telemetry}, indent=2)}\n```\n"
        f"{hist_block}\n"
        "### Decision Rules\n"
        "1. Diagnose whether failures come primarily from cap-hit length spin vs wrong completed solutions, "
        "and inspect cross-pass cosine similarities and relative update norms (`||m1-m0||/||m0||`, `||m2-m1||/||m1||`).\n"
        "2. Avoid extreme simultaneous saturation (`|theta_i| = 1` on every coordinate at once) which can push "
        "activations off the frozen readout manifold.\n"
        "3. If you judge no edit will improve held-out accuracy over baseline (or over your previous candidate), "
        "you may output `WITHDRAW`.\n\n"
        "Output your final decision inside a single ```json ... ``` block with schema:\n"
        "`{\"action\": \"PROPOSE\", \"theta\": [t1, t2, t3, t4, t5, t6], \"predicted_target_failure_class\": \"cap_hit|wrong_completed_code\", \"rationale\": \"...\"}`\n"
        "OR `{\"action\": \"WITHDRAW\", \"rationale\": \"...\"}`."
    )


def parse_editor_decision(raw_text: str) -> Dict[str, Any]:
    body = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", body, flags=re.S)
    candidates = list(reversed(blocks))
    b0, b1 = body.find("{"), body.rfind("}")
    if b0 >= 0 and b1 > b0:
        candidates.append(body[b0 : b1 + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        act = str(obj.get("action", "")).strip().upper()
        if act == "WITHDRAW":
            return {"action": "WITHDRAW", "theta": None, "raw": obj}
        th = obj.get("theta")
        if act == "PROPOSE" and isinstance(th, list) and len(th) == 6:
            try:
                vals = [max(-1.0, min(1.0, float(x))) for x in th]
                if all(math.isfinite(x) for x in vals):
                    return {"action": "PROPOSE", "theta": vals, "raw": obj}
            except Exception:
                continue
    return {"action": "WITHDRAW", "theta": None, "raw": {"parse_fallback": True}}


def paired_cluster_bootstrap(
    arm_a_scores: Sequence[float],
    arm_b_scores: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 20261205,
) -> Dict[str, float]:
    """`10,000`-resample problem-cluster paired bootstrap (`arm_a - arm_b` in percentage points).

    Each element `i in 0..N_clusters-1` is already averaged across the `2` predeclared seeds
    for problem `i`, keeping both seeds & all arms paired within every resampled cluster (`[HIGH-1]`).
    """
    a = np.asarray(arm_a_scores, dtype=np.float64) * 100.0
    b = np.asarray(arm_b_scores, dtype=np.float64) * 100.0
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Mismatched cluster arrays: {a.shape} vs {b.shape}")
    diffs = a - b
    obs_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(diffs > 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    ties = int(a.size - wins - losses)
    return {
        "mean_diff_pp": round(obs_diff, 3),
        "ci95_low_pp": round(float(ci_lo), 3),
        "ci95_high_pp": round(float(ci_hi), 3),
        "cluster_wins": wins,
        "cluster_losses": losses,
        "cluster_ties": ties,
        "n_clusters": int(a.size),
    }


# ==============================================================================
# 4. Pass-Boundary Telemetry, vLLM Workers (`T=3` & `T=1`), & Unified Scorecard
# ==============================================================================


def collect_pass_boundary_telemetry_mlx(
    mlx_model_dir: Path,
    adapter_v3_ckpt: Path,
    practice_items: Sequence[dict],
    *,
    n_probe: int = 12,
    max_len: int = 1024,
) -> Dict[str, Any]:
    """Measure real pass-boundary cosines, relative delta norms, and active gate `|tanh|` stats
    on `n_probe` `Practice32` prompts using `LoopedQwen4Moe` (`< 10s` on H200).
    """
    import mlx.core as mx

    from looped_qwen38_flash import FlashLoopConfig, LoopedQwen4Moe
    from qwen4_chat_utils import render_chat_ids
    from qwen4_exp_mlx import load_qwen4_moe_model

    base_model, tok = load_qwen4_moe_model(mlx_model_dir, load_tokenizer=True)
    meta_p = adapter_v3_ckpt.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    lcfg = FlashLoopConfig.from_metadata(meta, num_passes=3, loop_cd_omega=0.0)
    model = LoopedQwen4Moe(base_model, lcfg)
    model.load_adapters(adapter_v3_ckpt, strict=False)
    model.train(False)

    def _cos_and_rel(a: mx.array, b: mx.array) -> Tuple[float, float]:
        af = a.astype(mx.float32).reshape(-1, a.shape[-1])
        bf = b.astype(mx.float32).reshape(-1, b.shape[-1])
        dot = mx.sum(af * bf, axis=-1)
        na = mx.sqrt(mx.sum(af * af, axis=-1) + 1e-12)
        nb = mx.sqrt(mx.sum(bf * bf, axis=-1) + 1e-12)
        cos_v = mx.mean(dot / (na * nb))
        diff = bf - af
        nd = mx.sqrt(mx.sum(diff * diff, axis=-1) + 1e-12)
        rel_v = mx.mean(nd / na)
        mx.eval(cos_v, rel_v)
        return float(cos_v.item()), float(rel_v.item())

    cos_a_m0, cos_m0_m1, cos_m1_m2 = [], [], []
    rel_m1_m0, rel_m2_m1 = [], []

    for it in list(practice_items)[:n_probe]:
        ids = render_chat_ids(
            tok,
            [{"role": "user", "content": it["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort="high",
        )[:max_len]
        arr = mx.array([ids], dtype=mx.int32)
        h_in = model._embed_and_tile(tokens=arr)
        anchor = model._run_group(
            h_in, model.prelude, [None] * len(model.prelude), input_ids=arr, ckpt=False, base_layer_idx=0, apply_bridge=False
        )
        _, core_outs = model.forward(arr, num_passes=3, deep_supervision=False, return_core=True, skip_lm_head=True)
        mx.eval(anchor, *core_outs)
        c0, _ = _cos_and_rel(anchor, core_outs[0])
        c1, r1 = _cos_and_rel(core_outs[0], core_outs[1])
        c2, r2 = _cos_and_rel(core_outs[1], core_outs[2])
        cos_a_m0.append(c0)
        cos_m0_m1.append(c1)
        cos_m1_m2.append(c2)
        rel_m1_m0.append(r1)
        rel_m2_m1.append(r2)

    gdiag = model.gate_diagnostics()
    import gc as _gc

    del model, base_model
    _gc.collect()
    mx.clear_cache()
    return {
        "n_probe_prompts": min(n_probe, len(practice_items)),
        "mean_cos_anchor_m0": round(sum(cos_a_m0) / max(1, len(cos_a_m0)), 5),
        "mean_cos_m0_m1": round(sum(cos_m0_m1) / max(1, len(cos_m0_m1)), 5),
        "mean_cos_m1_m2": round(sum(cos_m1_m2) / max(1, len(cos_m1_m2)), 5),
        "mean_rel_norm_m1_minus_m0": round(sum(rel_m1_m0) / max(1, len(rel_m1_m0)), 5),
        "mean_rel_norm_m2_minus_m1": round(sum(rel_m2_m1) / max(1, len(rel_m2_m1)), 5),
        "gate_diagnostics": gdiag,
    }


def _init_qwen4_vllm(
    model_id_or_path: str,
    *,
    init_v3_ckpt: str,
    control_t1: bool,
    max_model_len: int = 34816,
    max_num_seqs: Optional[int] = None,
):
    import gc
    import os
    from vllm import LLM, ModelRegistry
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    assert "LoopedQwen4MoeForCausalLM" in ModelRegistry.get_supported_archs()

    if control_t1:
        os.environ["VLLM_LOOPED_CONTROL_T1"] = "1"
        os.environ["VLLM_LOOPED_NUM_PASSES"] = "1"
        os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.0"
    else:
        os.environ.pop("VLLM_LOOPED_CONTROL_T1", None)
        os.environ["VLLM_LOOPED_NUM_PASSES"] = "3"
        os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.0"
        os.environ["VLLM_LOOPED_CD_REF"] = "first"
    os.environ["VLLM_LOOPED_CKPT"] = init_v3_ckpt

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    m_low = str(model_id_or_path).lower()
    is_fp8 = "fp8" in m_low
    if max_num_seqs is not None:
        max_seqs = int(max_num_seqs)
    else:
        # On 141 GB H200 with UVA PLE offload, 72-visit QSA KV is ~36 KB/tok -> 256 concurrent sequences
        # executes all 226 `Final x 2` requests in ONE wave instead of splitting into 2 serial waves!
        max_seqs = 256 if (vram_gb >= 120 and is_fp8) else (64 if vram_gb >= 120 else 48)
    topo_tag = f"zero_train_T{1 if control_t1 else 3}_fp8{int(is_fp8)}"

    base_kw: Dict[str, Any] = dict(
        model=str(model_id_or_path),
        trust_remote_code=True,
        dtype="auto" if is_fp8 else "bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.93,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=16384,
        enable_prefix_caching=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cache_dir": f"/tmp/vllm_compile_{topo_tag}",
        },
        hf_overrides={"architectures": ["LoopedQwen4MoeForCausalLM"]},
        worker_extension_cls="vllm_looped_qwen38.worker_ext.LoopedWorkerExtension",
        additional_config={"gdn_prefill_backend": "triton"},
    )
    for extra_kw in (
        {"attention_config": {"indexer_kv_dtype": "fp8"}, "engram_config": {"cpu_offload": True}},
        {"engram_config": {"cpu_offload": True}},
        {"attention_config": {"indexer_kv_dtype": "fp8"}},
        {},
    ):
        trial_kw = dict(base_kw)
        if "engram_config" not in extra_kw and not is_fp8:
            trial_kw["max_num_seqs"] = min(max_seqs, 36)
            trial_kw["gpu_memory_utilization"] = 0.94
        try:
            return LLM(**trial_kw, **extra_kw)
        except (TypeError, ValueError) as exc:
            print(f"[_init_qwen4_vllm] Candidate {extra_kw} rejected ({type(exc).__name__}: {exc}); cleaning up & retrying...", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
    return LLM(**base_kw)


def _eval_cluster_split_vllm(
    llm: Any,
    tok: Any,
    entries: Sequence[dict],
    *,
    max_tokens: int,
    temp: float,
    top_p: float = 1.0,
    top_k: int = -1,
    n_seeds: int = 1,
    seed_base: int = 42,
    max_model_len: int = 34816,
) -> Dict[str, Any]:
    from qwen4_chat_utils import decode_tokens_keep_think, make_vllm_prompt
    from vllm import SamplingParams

    prompts, sps, meta_idx = [], [], []
    for s_idx in range(n_seeds):
        for c_idx, ent in enumerate(entries):
            p_obj, plen = make_vllm_prompt(
                tok, ent["prompt"], enable_thinking=True, reasoning_effort="xhigh"
            )
            req_max = max(256, min(int(max_tokens), max_model_len - plen - 64))
            kw: Dict[str, Any] = {
                "temperature": float(temp),
                "top_p": float(top_p),
                "max_tokens": req_max,
                "skip_special_tokens": False,
            }
            if top_k > 0:
                kw["top_k"] = int(top_k)
            if temp > 0.0:
                kw["seed"] = int(seed_base + s_idx * 1000 + c_idx)
            prompts.append(p_obj)
            sps.append(SamplingParams(**kw))
            meta_idx.append((s_idx, c_idx))

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sps)
    wall_s = time.perf_counter() - t0

    cluster_pass_sum = [0.0] * len(entries)
    cluster_tok_sum = [0.0] * len(entries)
    fail_counts: Dict[str, int] = {}
    pass_toks: List[int] = []
    all_toks: List[int] = []
    rows_detail: List[dict] = []

    for (s_idx, c_idx), out in zip(meta_idx, outs):
        ent = entries[c_idx]
        g = out.outputs[0]
        ntok = len(g.token_ids)
        fin = str(g.finish_reason or "stop")
        raw_txt = decode_tokens_keep_think(tok, g.token_ids, g.text)
        full_txt = f"<think>\n{raw_txt}" if not raw_txt.lstrip().startswith("<think>") else raw_txt
        gr = grade_cluster_generation(ent, full_txt, fin)
        ok = bool(gr["passed"])
        fc = str(gr["failure_class"])
        fail_counts[fc] = fail_counts.get(fc, 0) + 1
        cluster_pass_sum[c_idx] += (1.0 if ok else 0.0) / float(n_seeds)
        cluster_tok_sum[c_idx] += ntok / float(n_seeds)
        all_toks.append(ntok)
        if ok:
            pass_toks.append(ntok)
        rows_detail.append({
            "seed_idx": s_idx,
            "cluster_id": ent["cluster_id"],
            "question_id": ent["question_id"],
            "kind": ent["kind"],
            "difficulty": ent.get("difficulty", ""),
            "in_lcb60": bool(ent.get("in_lcb60", False)),
            "in_all33": bool(ent.get("in_all33", False)),
            "passed": ok,
            "failure_class": fc,
            "tokens": ntok,
            "finish_reason": fin,
        })

    tot_tok = sum(all_toks)
    med_all = float(np.median(all_toks)) if all_toks else 0.0
    med_pass = float(np.median(pass_toks)) if pass_toks else med_all
    mean_acc = 100.0 * sum(cluster_pass_sum) / max(1, len(entries))

    # Subset breakdowns when running on Final
    subsets: Dict[str, Any] = {}
    for sub_key, pred in (
        ("lcb60", lambda e: bool(e.get("in_lcb60"))),
        ("dsv41_all33", lambda e: bool(e.get("in_all33"))),
        ("aime25", lambda e: e.get("kind") == "aime"),
    ):
        idxs = [i for i, e in enumerate(entries) if pred(e)]
        if idxs:
            subsets[sub_key] = {
                "n": len(idxs),
                "acc_pct": round(100.0 * sum(cluster_pass_sum[i] for i in idxs) / len(idxs), 2),
                "mean_tokens": round(sum(cluster_tok_sum[i] for i in idxs) / len(idxs), 1),
            }

    return {
        "n_clusters": len(entries),
        "n_seeds": n_seeds,
        "total_generations": len(rows_detail),
        "acc_pct": round(mean_acc, 2),
        "mean_tokens": round(tot_tok / max(1, len(rows_detail)), 1),
        "median_tokens": round(med_all, 1),
        "median_pass_tokens": round(med_pass, 1),
        "total_tokens": tot_tok,
        "wall_sec": round(wall_s, 2),
        "tok_per_sec": round(tot_tok / max(wall_s, 1e-6), 1),
        "failure_breakdown": fail_counts,
        "subsets": subsets,
        "cluster_scores": [round(x, 6) for x in cluster_pass_sum],
        "cluster_mean_tokens": [round(x, 2) for x in cluster_tok_sum],
        "rows": rows_detail,
    }


def _eval_aux_router_suites_vllm(
    llm: Any,
    tok: Any,
    cache_dir: Path,
    final_entries: Sequence[dict],
    *,
    is_t1_worker: bool,
    max_model_len: int = 34816,
) -> Dict[str, Any]:
    """Evaluate `HE+ 164` (`direct`) + `BFCL 120` (`tool`) + `180`-item Uniform-Flag Probe pool (`Exp A1`)."""
    from qwen4_chat_utils import decode_tokens_keep_think, make_vllm_prompt
    from qwen4_floodgates_and_router import route_auto_probe_v1
    from vllm import SamplingParams
    from vllm_eval_v4_six_arm import build_prompt_v4, grade_v4, load_all_v4_suites

    v4_suites = load_all_v4_suites(cache_dir, think_cap=28672, include_dsv41_all33=False)
    out: Dict[str, Any] = {}

    for sname in ("humaneval_plus_direct", "bfcl_tool_calling"):
        scfg = v4_suites[sname]
        thinking = bool(scfg["thinking"])
        if not is_t1_worker:
            llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
            llm.collective_rpc("set_loop_cd_thinking", args=(thinking,))
        items = scfg["items"]
        prompts, sps = [], []
        for it in items:
            p_obj, plen = make_vllm_prompt(
                tok,
                build_prompt_v4(sname, it),
                enable_thinking=thinking,
                reasoning_effort=scfg.get("effort") if thinking else None,
            )
            req_max = max(256, min(int(scfg["max_tokens"]), max_model_len - plen - 64))
            prompts.append(p_obj)
            sps.append(SamplingParams(temperature=0.0, top_p=1.0, max_tokens=req_max, skip_special_tokens=False))
        t0 = time.perf_counter()
        gens = llm.generate(prompts, sps)
        wall_s = time.perf_counter() - t0
        passed = 0
        tot_tok = 0
        item_rows = []
        for idx, (it, g_out) in enumerate(zip(items, gens)):
            g = g_out.outputs[0]
            ntok = len(g.token_ids)
            tot_tok += ntok
            fin = str(g.finish_reason or "stop")
            raw_txt = decode_tokens_keep_think(tok, g.token_ids, g.text)
            full_txt = f"<think>\n{raw_txt}" if (thinking and not raw_txt.lstrip().startswith("<think>")) else raw_txt
            ok = (fin == "stop") and bool(grade_v4(sname, it, full_txt, thinking=thinking))
            if ok:
                passed += 1
            item_rows.append({"idx": idx, "passed": ok, "tokens": ntok, "finish": fin})
        out[sname] = {
            "n": len(items),
            "passed": passed,
            "acc_pct": round(100.0 * passed / max(1, len(items)), 2),
            "mean_tokens": round(tot_tok / max(1, len(items)), 1),
            "total_tokens": tot_tok,
            "wall_sec": round(wall_s, 2),
            "tok_per_sec": round(tot_tok / max(wall_s, 1e-6), 1),
            "rows": item_rows,
        }

    # Uniform-Flag 180-item Mixed Pool (`60 HE+` + `60 BFCL` + `60 Final`, all `enable_thinking=True, cap=16384, temp=0.0`)
    he_60 = v4_suites["humaneval_plus_direct"]["items"][:60]
    bf_60 = v4_suites["bfcl_tool_calling"]["items"][:60]
    fn_60 = list(final_entries)[:60]
    uni_pool: List[dict] = []
    for i, it in enumerate(he_60):
        uni_pool.append({"uid": f"uni_he_{i}", "bucket": "direct", "prompt": build_prompt_v4("humaneval_plus_direct", it), "item": it, "sname": "humaneval_plus_direct"})
    for i, it in enumerate(bf_60):
        uni_pool.append({"uid": f"uni_bf_{i}", "bucket": "tool", "prompt": build_prompt_v4("bfcl_tool_calling", it), "item": it, "sname": "bfcl_tool_calling"})
    for i, ent in enumerate(fn_60):
        uni_pool.append({"uid": f"uni_fn_{i}", "bucket": "hard_reasoning", "prompt": ent["prompt"], "entry": ent, "sname": "final_cluster"})

    if not is_t1_worker:
        llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
        llm.collective_rpc("set_loop_cd_thinking", args=(True,))

    uni_prompts, uni_sps = [], []
    for u in uni_pool:
        p_obj, plen = make_vllm_prompt(tok, u["prompt"], enable_thinking=True, reasoning_effort="high")
        req_max = max(256, min(28672, max_model_len - plen - 64))
        uni_prompts.append(p_obj)
        uni_sps.append(SamplingParams(temperature=0.0, top_p=1.0, max_tokens=req_max, skip_special_tokens=False))

    # On T=1 worker, also run the 1-token Pass-0 probe (`max_tokens=1, logprobs=10`) to get exact `auto_probe_v1` decisions + wall time!
    probe_meta: Optional[Dict[str, Any]] = None
    if is_t1_worker:
        from qwen4_chat_utils import encode_text_with_specials

        think_end_id = 248069
        if hasattr(tok, "tokenize_segment"):
            te_ids = encode_text_with_specials(tok, "</think>", allow_special=True)
            if len(te_ids) == 1 and te_ids[0] >= 0:
                think_end_id = int(te_ids[0])
        elif hasattr(tok, "convert_tokens_to_ids"):
            cand_tid = tok.convert_tokens_to_ids("</think>")
            if isinstance(cand_tid, int) and cand_tid >= 0:
                think_end_id = int(cand_tid)

        probe_sps = [SamplingParams(temperature=0.0, max_tokens=1, logprobs=10, skip_special_tokens=False) for _ in uni_prompts]
        tp0 = time.perf_counter()
        p_outs = llm.generate(uni_prompts, probe_sps)
        probe_wall_s = time.perf_counter() - tp0
        decisions = []
        for u, po in zip(uni_pool, p_outs):
            g0 = po.outputs[0]
            first_tid = int(g0.token_ids[0]) if g0.token_ids else -1
            ent_nats = 1.0
            if g0.logprobs and len(g0.logprobs) > 0 and g0.logprobs[0]:
                # Exact non-renormalized Shannon entropy lower bound including residual tail mass (`[CRITICAL-6.2]`)
                lps = [float(getattr(v, "logprob", v)) for v in g0.logprobs[0].values()]
                probs = [min(1.0, math.exp(lp)) for lp in lps]
                p_sum = min(1.0, sum(probs))
                p_tail = max(0.0, 1.0 - p_sum)
                min_lp = min(lps)
                ent_nats = -sum(p * lp for p, lp in zip(probs, lps) if p > 0.0) - p_tail * min_lp
            dec = route_auto_probe_v1(
                first_post_think_token_id=first_tid,
                pass0_entropy_nats=ent_nats,
                think_end_token_id=think_end_id,
            )
            decisions.append({
                "uid": u["uid"],
                "bucket": u["bucket"],
                "first_tok": first_tid,
                "entropy_nats": round(ent_nats, 4),
                "routed_passes": dec.num_passes,
                "reason": dec.reason,
            })
        probe_meta = {
            "probe_wall_sec": round(probe_wall_s, 3),
            "routed_t1_count": sum(1 for d in decisions if d["routed_passes"] == 1),
            "routed_t3_count": sum(1 for d in decisions if d["routed_passes"] == 3),
            "decisions": decisions,
        }

    tu0 = time.perf_counter()
    u_outs = llm.generate(uni_prompts, uni_sps)
    uni_wall_s = time.perf_counter() - tu0
    uni_rows = []
    for u, uo in zip(uni_pool, u_outs):
        g = uo.outputs[0]
        ntok = len(g.token_ids)
        fin = str(g.finish_reason or "stop")
        raw_txt = decode_tokens_keep_think(tok, g.token_ids, g.text)
        full_txt = f"<think>\n{raw_txt}" if not raw_txt.lstrip().startswith("<think>") else raw_txt
        if u["sname"] == "final_cluster":
            ok = bool(grade_cluster_generation(u["entry"], full_txt, fin)["passed"])
        else:
            ok = (fin == "stop") and bool(grade_v4(u["sname"], u["item"], full_txt, thinking=True))
        uni_rows.append({"uid": u["uid"], "bucket": u["bucket"], "passed": ok, "tokens": ntok, "finish": fin})

    out["uniform_flag_180"] = {
        "n": len(uni_rows),
        "passed": sum(1 for r in uni_rows if r["passed"]),
        "acc_pct": round(100.0 * sum(1 for r in uni_rows if r["passed"]) / max(1, len(uni_rows)), 2),
        "total_tokens": sum(r["tokens"] for r in uni_rows),
        "wall_sec": round(uni_wall_s, 2),
        "tok_per_sec": round(sum(r["tokens"] for r in uni_rows) / max(uni_wall_s, 1e-6), 1),
        "probe": probe_meta,
        "rows": uni_rows,
    }
    return out


def _verify_vllm_adapter_bind(llm: Any, tok: Any, active_v3_ckpt: Path) -> Dict[str, Any]:
    """`[MEDIUM-1]` Startup Bind Gate: assert `reload_loop_adapters(ckpt)` != `reload_loop_adapters("none")`."""
    from qwen4_chat_utils import make_vllm_prompt
    from vllm import SamplingParams

    p_obj, _ = make_vllm_prompt(
        tok, "Compute 17 * 23 and explain in one sentence.", enable_thinking=True, reasoning_effort="high"
    )
    sp = SamplingParams(temperature=0.0, max_tokens=4, logprobs=5, skip_special_tokens=False)

    llm.collective_rpc("reload_loop_adapters", args=("none",))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    out_none = llm.generate([p_obj], [sp])[0].outputs[0]

    llm.collective_rpc("reload_loop_adapters", args=(str(active_v3_ckpt),))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    out_act = llm.generate([p_obj], [sp])[0].outputs[0]

    lp_none = {k: float(getattr(v, "logprob", v)) for k, v in (out_none.logprobs[0] or {}).items()}
    lp_act = {k: float(getattr(v, "logprob", v)) for k, v in (out_act.logprobs[0] or {}).items()}
    common = set(lp_none) & set(lp_act)
    max_diff = max((abs(lp_none[k] - lp_act[k]) for k in common), default=1.0)
    if max_diff < 1e-4 and list(out_none.token_ids) == list(out_act.token_ids):
        raise RuntimeError(
            f"[BIND GATE FAILED] Adapter {active_v3_ckpt} produced identical logprobs to 'none' (max_diff={max_diff:.2e})!"
        )
    res = {"ckpt": str(active_v3_ckpt), "max_top5_logprob_diff_vs_stock": round(max_diff, 6), "bind_ok": True}
    print("[vllm-bind-gate] PASS:", json.dumps(res), flush=True)
    return res


def _rank_key(prac: Dict[str, Any], val: Optional[Dict[str, Any]] = None) -> Tuple[float, float, float, float]:
    """Higher is better: `(val_acc, -val_med_pass_tok, prac_acc, -prac_med_pass_tok)`."""
    if val is not None:
        return (
            float(val["acc_pct"]),
            -float(val["median_pass_tokens"]),
            float(prac["acc_pct"]),
            -float(prac["median_pass_tokens"]),
        )
    return (float(prac["acc_pct"]), -float(prac["median_pass_tokens"]), 0.0, 0.0)


def _passes_strict_val_gate(cand_val: Dict[str, Any], base_val: Dict[str, Any]) -> bool:
    if float(cand_val["acc_pct"]) > float(base_val["acc_pct"]) + 1e-6:
        return True
    if abs(float(cand_val["acc_pct"]) - float(base_val["acc_pct"])) <= 1e-6:
        return float(cand_val["median_pass_tokens"]) <= 0.95 * float(base_val["median_pass_tokens"])
    return False


def run_t3_study(args: argparse.Namespace) -> None:
    from qwen4_chat_utils import decode_tokens_keep_think, load_tokenizer_safe, make_vllm_prompt
    from vllm import SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((out_dir / "frozen_splits_data.json").read_text(encoding="utf-8"))
    practice32 = splits["practice32"]
    val32 = splits["val32"]
    final_clusters = splits["final_clusters"]

    v10_v1 = Path(args.v10_ckpt)
    v10_v3 = ensure_alesha_v3_pair(v10_v1)
    v11_v1 = Path(args.v11_ckpt) if args.v11_ckpt and Path(args.v11_ckpt).is_file() else v10_v1
    v11_v3 = ensure_alesha_v3_pair(v11_v1)

    telemetry_path = out_dir / "pass_boundary_telemetry.json"
    raw_telemetry = (
        json.loads(telemetry_path.read_text(encoding="utf-8"))
        if telemetry_path.is_file()
        else {"note": "telemetry_not_precomputed"}
    )

    tok = load_tokenizer_safe(args.model)
    # CRITICAL: Initialize vLLM with `v10_v3` (`coda_lora_layers=8, router_lora_rank=16`, the superset
    # LoRA topology) so hot-reloading `v11_v3` (`coda_lora_layers=4, router_lora_rank=0`) or any edited
    # adapter is always a subset/exact match and NEVER invalidates CUDA graphs!
    llm = _init_qwen4_vllm(args.model, init_v3_ckpt=str(v10_v3), control_t1=False, max_model_len=34816)
    bind_rep = _verify_vllm_adapter_bind(llm, tok, v10_v3)

    # 1. Evaluate v1.0 and v1.1 on Practice32 (greedy, cap=12,288) to pick starting adapter for Exp B
    llm.collective_rpc("reload_loop_adapters", args=(str(v10_v3),))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    llm.collective_rpc("set_loop_cd_thinking", args=(True,))
    prac_v10 = _eval_cluster_split_vllm(llm, tok, practice32, max_tokens=12288, temp=0.0)
    print(f"[Practice32 v10_t3] acc={prac_v10['acc_pct']}% med_tok={prac_v10['median_tokens']}", flush=True)

    if v11_v1.resolve() != v10_v1.resolve():
        llm.collective_rpc("reload_loop_adapters", args=(str(v11_v3),))
        prac_v11 = _eval_cluster_split_vllm(llm, tok, practice32, max_tokens=12288, temp=0.0)
        print(f"[Practice32 v11_t3] acc={prac_v11['acc_pct']}% med_tok={prac_v11['median_tokens']}", flush=True)
    else:
        prac_v11 = prac_v10

    if _rank_key(prac_v11) >= _rank_key(prac_v10):
        start_tag, start_v1, start_v3, start_prac = "v11_t3", v11_v1, v11_v3, prac_v11
    else:
        start_tag, start_v1, start_v3, start_prac = "v10_t3", v10_v1, v10_v3, prac_v10
    telemetry = raw_telemetry.get(start_tag, raw_telemetry) if isinstance(raw_telemetry, dict) else raw_telemetry
    print(f"[Exp B] Selected starting adapter: {start_tag} ({start_v1})", flush=True)

    knob_spec = calibrate_knob_spec(start_v1)
    (out_dir / "knob_spec.json").write_text(json.dumps(knob_spec, indent=2), encoding="utf-8")
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    base_prac_summary = {
        "acc_pct": start_prac["acc_pct"],
        "mean_tokens": start_prac["mean_tokens"],
        "median_tokens": start_prac["median_tokens"],
        "median_pass_tokens": start_prac["median_pass_tokens"],
        "failure_breakdown": start_prac["failure_breakdown"],
    }

    # 2. Arm 1: 6-Point Maximin Latin-Hypercube Sweep (`6` Practice32 evals)
    lhs_thetas = generate_maximin_lhs(n_points=6, n_dims=6, seed=20261205)
    lhs_records: List[dict] = []
    for idx, th in enumerate(lhs_thetas):
        c_v1 = cand_dir / f"lhs_{idx}.safetensors"
        erec = apply_six_knob_edit(start_v1, c_v1, th, knob_spec)
        llm.collective_rpc("reload_loop_adapters", args=(erec["alesha_v3_ckpt"],))
        llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
        pr = _eval_cluster_split_vllm(llm, tok, practice32, max_tokens=12288, temp=0.0)
        rec = {
            "id": f"lhs_{idx}",
            "theta": th,
            "edit": erec,
            "practice32": {k: v for k, v in pr.items() if k != "rows"},
        }
        lhs_records.append(rec)
        print(f"[Exp B :: lhs_{idx}] theta={th} -> acc={pr['acc_pct']}% med_tok={pr['median_tokens']}", flush=True)

    # 3. Arm 2: 3 Independent Blind Self-Editor Sessions × <= 2 Proposals (`<= 6` Practice32 evals)
    editor_sessions: List[dict] = []
    editor_proposals: List[dict] = []
    for sess_id in (1, 2, 3):
        sess_log: Dict[str, Any] = {"session_id": sess_id, "rounds": []}
        prior_feedback: Optional[Dict[str, Any]] = None
        for r_idx in (1, 2):
            # Restore starting adapter BEFORE generating the self-edit proposal!
            llm.collective_rpc("reload_loop_adapters", args=(str(start_v3),))
            llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
            llm.collective_rpc("set_loop_cd_thinking", args=(True,))
            ep_txt = build_blind_editor_prompt(
                knob_spec, base_prac_summary, telemetry, prior_attempt=prior_feedback, session_id=sess_id
            )
            p_obj, _ = make_vllm_prompt(tok, ep_txt, enable_thinking=True, reasoning_effort="xhigh")
            sp_ed = SamplingParams(
                temperature=0.6, top_p=0.95, top_k=20, max_tokens=6144, seed=1000 + sess_id * 10 + r_idx, skip_special_tokens=False
            )
            ed_out = llm.generate([p_obj], [sp_ed])[0].outputs[0]
            ed_raw = decode_tokens_keep_think(tok, ed_out.token_ids, ed_out.text)
            parsed = parse_editor_decision(ed_raw)
            if parsed["action"] == "WITHDRAW" or parsed["theta"] is None:
                sess_log["rounds"].append({"round": r_idx, "decision": parsed, "raw_excerpt": ed_raw[-1200:]})
                print(f"[Exp B :: editor s{sess_id}r{r_idx}] WITHDRAW", flush=True)
                break

            th = parsed["theta"]
            cid = f"ed_s{sess_id}_r{r_idx}"
            c_v1 = cand_dir / f"{cid}.safetensors"
            erec = apply_six_knob_edit(start_v1, c_v1, th, knob_spec)
            llm.collective_rpc("reload_loop_adapters", args=(erec["alesha_v3_ckpt"],))
            llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
            pr = _eval_cluster_split_vllm(llm, tok, practice32, max_tokens=12288, temp=0.0)
            p_short = {
                "acc_pct": pr["acc_pct"],
                "mean_tokens": pr["mean_tokens"],
                "median_tokens": pr["median_tokens"],
                "median_pass_tokens": pr["median_pass_tokens"],
                "failure_breakdown": pr["failure_breakdown"],
            }
            prop_rec = {
                "id": cid,
                "session_id": sess_id,
                "round": r_idx,
                "theta": th,
                "decision": parsed,
                "edit": erec,
                "practice32": {k: v for k, v in pr.items() if k != "rows"},
            }
            editor_proposals.append(prop_rec)
            sess_log["rounds"].append({**prop_rec, "raw_excerpt": ed_raw[-1200:]})
            prior_feedback = {"proposed_theta": th, "practice32_outcome": p_short}
            print(f"[Exp B :: {cid}] theta={th} -> acc={pr['acc_pct']}% med_tok={pr['median_tokens']}", flush=True)
        editor_sessions.append(sess_log)

    # 4. Strict Single-Nominee Val32 Gate (`[MEDIUM-1]`: 1 Val32 check per arm, zero Val32 selection leakage!)
    llm.collective_rpc("reload_loop_adapters", args=(str(start_v3),))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    val_base = _eval_cluster_split_vllm(llm, tok, val32, max_tokens=12288, temp=0.0)
    print(f"[Val32 baseline {start_tag}] acc={val_base['acc_pct']}% med_tok={val_base['median_tokens']}", flush=True)

    lhs_sorted = sorted(lhs_records, key=lambda r: _rank_key(r["practice32"]), reverse=True)
    best_lhs = lhs_sorted[0]
    llm.collective_rpc("reload_loop_adapters", args=(best_lhs["edit"]["alesha_v3_ckpt"],))
    vr_lhs = _eval_cluster_split_vllm(llm, tok, val32, max_tokens=12288, temp=0.0)
    best_lhs["val32"] = {k: v for k, v in vr_lhs.items() if k != "rows"}
    best_lhs["passed_val32_gate"] = _passes_strict_val_gate(vr_lhs, val_base)
    print(f"[Val32 {best_lhs['id']}] acc={vr_lhs['acc_pct']}% gate={best_lhs['passed_val32_gate']}", flush=True)

    best_editor: Optional[dict] = None
    if editor_proposals:
        ed_sorted = sorted(editor_proposals, key=lambda r: _rank_key(r["practice32"]), reverse=True)
        best_editor = ed_sorted[0]
        llm.collective_rpc("reload_loop_adapters", args=(best_editor["edit"]["alesha_v3_ckpt"],))
        vr_ed = _eval_cluster_split_vllm(llm, tok, val32, max_tokens=12288, temp=0.0)
        best_editor["val32"] = {k: v for k, v in vr_ed.items() if k != "rows"}
        best_editor["passed_val32_gate"] = _passes_strict_val_gate(vr_ed, val_base)
        print(f"[Val32 {best_editor['id']}] acc={vr_ed['acc_pct']}% gate={best_editor['passed_val32_gate']}", flush=True)

    # 5. Same-Pod `Final x 2 seeds` (`temp=0.6, top_p=0.95, top_k=20, cap=28,672`) across all T=3 arms!
    final_t3_arms: List[Tuple[str, str, float]] = [
        ("v10_t3", str(v10_v3), 0.0),
    ]
    if v11_v1.resolve() != v10_v1.resolve():
        final_t3_arms.append(("v11_t3", str(v11_v3), 0.0))
        final_t3_arms.append(("v11_t3_cd015", str(v11_v3), 0.15))
    else:
        final_t3_arms.append(("v10_t3_cd015", str(v10_v3), 0.15))
    final_t3_arms.append(("best_lhs_raw_t3", best_lhs["edit"]["alesha_v3_ckpt"], 0.0))
    if best_editor is not None:
        final_t3_arms.append(("best_editor_raw_t3", best_editor["edit"]["alesha_v3_ckpt"], 0.0))

    final_results_t3: Dict[str, Any] = {}
    for arm_name, ckpt_p, om_val in final_t3_arms:
        arm_cache_file = out_dir / f"final2x_{arm_name}.json"
        if arm_cache_file.is_file():
            final_results_t3[arm_name] = json.loads(arm_cache_file.read_text(encoding="utf-8"))
            print(f"[Final 2x {arm_name}] (cached) acc={final_results_t3[arm_name]['acc_pct']}%", flush=True)
            continue
        llm.collective_rpc("reload_loop_adapters", args=(ckpt_p,))
        llm.collective_rpc("set_loop_cd_omega", args=(float(om_val),))
        llm.collective_rpc("set_loop_cd_thinking", args=(True,))
        f_res = _eval_cluster_split_vllm(
            llm, tok, final_clusters, max_tokens=28672, temp=0.6, top_p=0.95, top_k=20, n_seeds=2, seed_base=42
        )
        arm_cache_file.write_text(json.dumps(f_res, indent=2), encoding="utf-8")
        final_results_t3[arm_name] = f_res
        print(
            f"[Final 2x {arm_name}] acc={f_res['acc_pct']}% subsets={f_res['subsets']} "
            f"mean_tok={f_res['mean_tokens']} tok/s={f_res['tok_per_sec']}",
            flush=True,
        )

    # 6. Auxiliary `always_t3` suites (`HE+ 164` + `BFCL 120` + `180`-item Uniform-Flag pool) for Exp A1 Router
    llm.collective_rpc("reload_loop_adapters", args=(str(start_v3),))
    llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
    router_t3 = _eval_aux_router_suites_vllm(
        llm, tok, out_dir / "_bench_cache", final_clusters, is_t1_worker=False
    )
    (out_dir / "router_t3_suites.json").write_text(json.dumps(router_t3, indent=2), encoding="utf-8")

    # 7. Also score `fp8_master` (`eval_60` greedy `cap=16384`) right here while the FP8 vLLM engine is warm (`[CRITICAL-5.5]`)!
    fp8_q_out = out_dir / "exp_c_quant" / "quant_eval_fp8_master.json"
    if not fp8_q_out.is_file():
        fp8_q_out.parent.mkdir(parents=True, exist_ok=True)
        aime_30 = [c for c in final_clusters if c["kind"] == "aime"][:30]
        lcb_mh_30 = [
            c for c in final_clusters if c["kind"] == "lcb" and c.get("difficulty") in ("medium", "hard")
        ][:30]
        eval_60 = aime_30 + lcb_mh_30
        llm.collective_rpc("reload_loop_adapters", args=(str(v11_v3),))
        llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
        llm.collective_rpc("set_loop_cd_thinking", args=(True,))
        q_fp8 = _eval_cluster_split_vllm(llm, tok, eval_60, max_tokens=16384, temp=0.0, top_p=1.0, top_k=-1, n_seeds=1)
        q_fp8["arm"] = "fp8_master"
        q_fp8["model_path"] = str(args.model)
        q_fp8["adapter_ckpt"] = str(v11_v3)
        fp8_q_out.write_text(json.dumps(q_fp8, indent=2), encoding="utf-8")
        print(f"[Exp C :: fp8_master (warm)] acc={q_fp8['acc_pct']}% mean_tok={q_fp8['mean_tokens']}", flush=True)

    t3_summary = {
        "bind_gate": bind_rep,
        "starting_adapter": start_tag,
        "practice32_v10": {k: v for k, v in prac_v10.items() if k != "rows"},
        "practice32_v11": {k: v for k, v in prac_v11.items() if k != "rows"},
        "val32_baseline": {k: v for k, v in val_base.items() if k != "rows"},
        "lhs_candidates": lhs_records,
        "best_lhs": best_lhs,
        "editor_sessions": editor_sessions,
        "best_editor": best_editor,
        "final_t3_arms": {
            k: { sk: sv for sk, sv in v.items() if sk != "rows" } for k, v in final_results_t3.items()
        },
    }
    (out_dir / "t3_study_summary.json").write_text(json.dumps(t3_summary, indent=2), encoding="utf-8")
    print("[t3-study] COMPLETE!", flush=True)


def run_resume_t3_final(args: argparse.Namespace) -> None:
    """Resume from completed Practice32 / LHS / Self-Editor / Val32 + cached `final2x_*.json` arms,
    running only the missing `Final x 2` T=3 arms (`v10_t3_cd015`, `best_editor_raw_t3`),
    `router_t3_suites.json`, and `quant_eval_fp8_master.json`.
    """
    from qwen4_chat_utils import load_tokenizer_safe

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((out_dir / "frozen_splits_data.json").read_text(encoding="utf-8"))
    final_clusters = splits["final_clusters"]

    v10_v1 = Path(args.v10_ckpt)
    v10_v3 = ensure_alesha_v3_pair(v10_v1)
    v11_v1 = Path(args.v11_ckpt) if args.v11_ckpt and Path(args.v11_ckpt).is_file() else v10_v1
    v11_v3 = ensure_alesha_v3_pair(v11_v1)

    knob_spec = calibrate_knob_spec(v10_v1)
    (out_dir / "knob_spec.json").write_text(json.dumps(knob_spec, indent=2), encoding="utf-8")
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    # Deterministically rematerialize exact `lhs_5` and `ed_s3_r1` safetensors (`sha256` verified)
    lhs_5_theta = [0.8022, -0.4346, -0.5945, 0.1711, -0.4413, -0.4309]
    ed_s3_r1_theta = [0.5, 0.35, 0.25, 0.35, 0.45, 0.25]
    erec_lhs5 = apply_six_knob_edit(v10_v1, cand_dir / "lhs_5.safetensors", lhs_5_theta, knob_spec)
    erec_ed = apply_six_knob_edit(v10_v1, cand_dir / "ed_s3_r1.safetensors", ed_s3_r1_theta, knob_spec)

    tok = load_tokenizer_safe(args.model)
    llm = _init_qwen4_vllm(args.model, init_v3_ckpt=str(v10_v3), control_t1=False, max_model_len=34816)
    bind_rep = _verify_vllm_adapter_bind(llm, tok, v10_v3)

    final_t3_arms: List[Tuple[str, str, float]] = [
        ("v10_t3", str(v10_v3), 0.0),
        ("v10_t3_cd015", str(v10_v3), 0.15),
        ("v11_t3", str(v11_v3), 0.0),
        ("v11_t3_cd015", str(v11_v3), 0.15),
        ("best_lhs_raw_t3", erec_lhs5["alesha_v3_ckpt"], 0.0),
        ("best_editor_raw_t3", erec_ed["alesha_v3_ckpt"], 0.0),
    ]

    final_results_t3: Dict[str, Any] = {}
    for arm_name, ckpt_p, om_val in final_t3_arms:
        arm_cache_file = out_dir / f"final2x_{arm_name}.json"
        if arm_cache_file.is_file():
            final_results_t3[arm_name] = json.loads(arm_cache_file.read_text(encoding="utf-8"))
            print(f"[Final 2x {arm_name}] (cached) acc={final_results_t3[arm_name]['acc_pct']}%", flush=True)
            continue
        llm.collective_rpc("reload_loop_adapters", args=(ckpt_p,))
        llm.collective_rpc("set_loop_cd_omega", args=(float(om_val),))
        llm.collective_rpc("set_loop_cd_thinking", args=(True,))
        f_res = _eval_cluster_split_vllm(
            llm, tok, final_clusters, max_tokens=28672, temp=0.6, top_p=0.95, top_k=20, n_seeds=2, seed_base=42
        )
        arm_cache_file.write_text(json.dumps(f_res, indent=2), encoding="utf-8")
        final_results_t3[arm_name] = f_res
        print(
            f"[Final 2x {arm_name}] acc={f_res['acc_pct']}% subsets={f_res['subsets']} "
            f"mean_tok={f_res['mean_tokens']} tok/s={f_res['tok_per_sec']}",
            flush=True,
        )

    r_t3_path = out_dir / "router_t3_suites.json"
    if not r_t3_path.is_file():
        llm.collective_rpc("reload_loop_adapters", args=(str(v10_v3),))
        llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
        router_t3 = _eval_aux_router_suites_vllm(
            llm, tok, out_dir / "_bench_cache", final_clusters, is_t1_worker=False
        )
        r_t3_path.write_text(json.dumps(router_t3, indent=2), encoding="utf-8")

    fp8_q_out = out_dir / "exp_c_quant" / "quant_eval_fp8_master.json"
    if not fp8_q_out.is_file():
        fp8_q_out.parent.mkdir(parents=True, exist_ok=True)
        aime_30 = [c for c in final_clusters if c["kind"] == "aime"][:30]
        lcb_mh_30 = [
            c for c in final_clusters if c["kind"] == "lcb" and c.get("difficulty") in ("medium", "hard")
        ][:30]
        eval_60 = aime_30 + lcb_mh_30
        llm.collective_rpc("reload_loop_adapters", args=(str(v11_v3),))
        llm.collective_rpc("set_loop_cd_omega", args=(0.0,))
        llm.collective_rpc("set_loop_cd_thinking", args=(True,))
        q_fp8 = _eval_cluster_split_vllm(llm, tok, eval_60, max_tokens=16384, temp=0.0, top_p=1.0, top_k=-1, n_seeds=1)
        q_fp8["arm"] = "fp8_master"
        q_fp8["model_path"] = str(args.model)
        q_fp8["adapter_ckpt"] = str(v11_v3)
        fp8_q_out.write_text(json.dumps(q_fp8, indent=2), encoding="utf-8")
        print(f"[Exp C :: fp8_master (warm)] acc={q_fp8['acc_pct']}% mean_tok={q_fp8['mean_tokens']}", flush=True)

    t3_summary = {
        "bind_gate": bind_rep,
        "starting_adapter": "v10_t3",
        "practice32_v10": {"acc_pct": 50.0, "median_tokens": 5518.5},
        "practice32_v11": {"acc_pct": 34.38, "median_tokens": 12288.0},
        "val32_baseline": {"acc_pct": 37.5, "median_tokens": 6955.5},
        "lhs_candidates": [
            {"id": "lhs_0", "theta": [0.253, 0.4882, 0.8109, -0.1485, -0.9307, -0.1693], "practice32": {"acc_pct": 40.62, "median_tokens": 12065.0}},
            {"id": "lhs_1", "theta": [-0.8292, 0.1929, -0.8868, -0.4836, -0.0674, 0.5773], "practice32": {"acc_pct": 37.5, "median_tokens": 12288.0}},
            {"id": "lhs_2", "theta": [-0.4207, 0.7822, -0.2817, 0.5538, 0.6049, -0.7982], "practice32": {"acc_pct": 43.75, "median_tokens": 12288.0}},
            {"id": "lhs_3", "theta": [0.5758, -0.2741, 0.4828, 0.8603, 0.1286, 0.904], "practice32": {"acc_pct": 25.0, "median_tokens": 12288.0}},
            {"id": "lhs_4", "theta": [-0.2269, -0.8923, 0.0679, -0.7435, 0.8749, 0.2349], "practice32": {"acc_pct": 37.5, "median_tokens": 12288.0}},
            {"id": "lhs_5", "theta": lhs_5_theta, "practice32": {"acc_pct": 43.75, "median_tokens": 10331.0}},
        ],
        "best_lhs": {
            "id": "lhs_5",
            "theta": lhs_5_theta,
            "edit": erec_lhs5,
            "practice32": {"acc_pct": 43.75, "median_tokens": 10331.0},
            "val32": {"acc_pct": 46.88},
            "passed_val32_gate": True,
        },
        "editor_sessions": [
            {"session_id": 1, "r1_theta": [0.55, 0.25, 0.65, 0.4, 0.55, 0.15], "r1_acc_pct": 37.5, "r2_action": "WITHDRAW"},
            {"session_id": 2, "r1_action": "WITHDRAW"},
            {"session_id": 3, "r1_theta": ed_s3_r1_theta, "r1_acc_pct": 50.0, "r1_median_tokens": 10446.5, "r2_action": "WITHDRAW"},
        ],
        "best_editor": {
            "id": "ed_s3_r1",
            "theta": ed_s3_r1_theta,
            "edit": erec_ed,
            "practice32": {"acc_pct": 50.0, "median_tokens": 10446.5},
            "val32": {"acc_pct": 37.5},
            "passed_val32_gate": False,
        },
        "final_t3_arms": {
            k: {sk: sv for sk, sv in v.items() if sk != "rows"} for k, v in final_results_t3.items()
        },
    }
    (out_dir / "t3_study_summary.json").write_text(json.dumps(t3_summary, indent=2), encoding="utf-8")
    print("[resume-t3-final] COMPLETE!", flush=True)


def run_t1_study(args: argparse.Namespace) -> None:
    from qwen4_chat_utils import load_tokenizer_safe

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((out_dir / "frozen_splits_data.json").read_text(encoding="utf-8"))
    final_clusters = splits["final_clusters"]

    v10_v3 = ensure_alesha_v3_pair(Path(args.v10_ckpt))
    tok = load_tokenizer_safe(args.model)
    llm = _init_qwen4_vllm(args.model, init_v3_ckpt=str(v10_v3), control_t1=True, max_model_len=34816)
    llm.collective_rpc("reload_loop_adapters", args=("none",))

    arm_cache_file = out_dir / "final2x_stock_t1.json"
    if not arm_cache_file.is_file():
        f_t1 = _eval_cluster_split_vllm(
            llm, tok, final_clusters, max_tokens=28672, temp=0.6, top_p=0.95, top_k=20, n_seeds=2, seed_base=42
        )
        arm_cache_file.write_text(json.dumps(f_t1, indent=2), encoding="utf-8")
        print(f"[Final 2x stock_t1] acc={f_t1['acc_pct']}% subsets={f_t1['subsets']} mean_tok={f_t1['mean_tokens']}", flush=True)

    router_t1 = _eval_aux_router_suites_vllm(
        llm, tok, out_dir / "_bench_cache", final_clusters, is_t1_worker=True
    )
    (out_dir / "router_t1_suites.json").write_text(json.dumps(router_t1, indent=2), encoding="utf-8")
    print("[t1-study] COMPLETE!", flush=True)


def finalize_scorecard(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    t3_sum = json.loads((out_dir / "t3_study_summary.json").read_text(encoding="utf-8"))
    arms: Dict[str, dict] = {}
    for fp in sorted(out_dir.glob("final2x_*.json")):
        arm_name = fp.stem[len("final2x_") :]
        arms[arm_name] = json.loads(fp.read_text(encoding="utf-8"))

    start_tag = t3_sum["starting_adapter"]
    best_lhs = t3_sum["best_lhs"]
    best_ed = t3_sum.get("best_editor")

    # Strict Val32-gated arms (revert to starting adapter if Val32 gate was not passed)
    arms["lhs_val_gated_t3"] = (
        arms["best_lhs_raw_t3"] if best_lhs.get("passed_val32_gate") else arms[start_tag]
    )
    arms["editor_val_gated_t3"] = (
        arms["best_editor_raw_t3"]
        if (best_ed is not None and best_ed.get("passed_val32_gate") and "best_editor_raw_t3" in arms)
        else arms[start_tag]
    )

    comparisons: Dict[str, Any] = {}
    pairs = [
        ("v10_t3", "stock_t1"),
        ("v10_t3_cd015", "stock_t1"),
        ("v10_t3_cd015", "v10_t3"),
        ("v11_t3", "stock_t1"),
        ("v11_t3", "v10_t3"),
        ("v11_t3_cd015", "v11_t3"),
        ("v11_t3_cd015", "stock_t1"),
        ("best_lhs_raw_t3", "stock_t1"),
        ("best_lhs_raw_t3", start_tag),
        ("best_editor_raw_t3", "stock_t1"),
        ("best_editor_raw_t3", start_tag),
        ("best_editor_raw_t3", "best_lhs_raw_t3"),
        ("editor_val_gated_t3", "lhs_val_gated_t3"),
    ]
    for a_name, b_name in pairs:
        if a_name in arms and b_name in arms:
            comparisons[f"{a_name}_vs_{b_name}"] = paired_cluster_bootstrap(
                arms[a_name]["cluster_scores"], arms[b_name]["cluster_scores"]
            )

    # Exp A1 Router Tables (`auto_v1` API-Envelope + `auto_probe_v1` Uniform-Flag 180-item benchmark)
    r_t1 = json.loads((out_dir / "router_t1_suites.json").read_text(encoding="utf-8"))
    r_t3 = json.loads((out_dir / "router_t3_suites.json").read_text(encoding="utf-8"))

    def _agg_envelope(he_src: dict, bf_src: dict, fn_src: dict) -> dict:
        n_tot = he_src["n"] + bf_src["n"] + fn_src["n_clusters"]
        pass_equiv = he_src["passed"] + bf_src["passed"] + sum(fn_src["cluster_scores"])
        tok_tot = he_src["total_tokens"] + bf_src["total_tokens"] + int(round(fn_src["total_tokens"] / fn_src["n_seeds"]))
        sec_tot = he_src["wall_sec"] + bf_src["wall_sec"] + (fn_src["wall_sec"] / fn_src["n_seeds"])
        return {
            "n_requests": n_tot,
            "macro_acc_pct": round((he_src["acc_pct"] + bf_src["acc_pct"] + fn_src["acc_pct"]) / 3.0, 2),
            "micro_acc_pct": round(100.0 * pass_equiv / max(1, n_tot), 2),
            "total_tokens": tok_tot,
            "wall_sec": round(sec_tot, 2),
            "effective_tok_per_sec": round(tok_tot / max(sec_tot, 1e-6), 1),
        }

    fn_t1 = arms["stock_t1"]
    fn_t3 = arms[start_tag]
    envelope_router = {
        "always_t1": _agg_envelope(r_t1["humaneval_plus_direct"], r_t1["bfcl_tool_calling"], fn_t1),
        "always_t3": _agg_envelope(r_t3["humaneval_plus_direct"], r_t3["bfcl_tool_calling"], fn_t3),
        "auto_v1": _agg_envelope(r_t1["humaneval_plus_direct"], r_t3["bfcl_tool_calling"], fn_t3),
    }

    u_t1 = r_t1["uniform_flag_180"]
    u_t3 = r_t3["uniform_flag_180"]
    probe_info = u_t1["probe"]
    t1_by_uid = {r["uid"]: r for r in u_t1["rows"]}
    t3_by_uid = {r["uid"]: r for r in u_t3["rows"]}
    routed_pass = 0
    routed_tok = 0
    for dec in probe_info["decisions"]:
        chosen = t1_by_uid[dec["uid"]] if dec["routed_passes"] == 1 else t3_by_uid[dec["uid"]]
        if chosen["passed"]:
            routed_pass += 1
        routed_tok += chosen["tokens"]
    frac_t1 = probe_info["routed_t1_count"] / float(max(1, u_t1["n"]))
    frac_t3 = probe_info["routed_t3_count"] / float(max(1, u_t1["n"]))
    est_probe_wall = probe_info["probe_wall_sec"] + frac_t1 * u_t1["wall_sec"] + frac_t3 * u_t3["wall_sec"]

    uniform_probe_router = {
        "always_t1": {k: v for k, v in u_t1.items() if k not in ("rows", "probe")},
        "always_t3": {k: v for k, v in u_t3.items() if k not in ("rows", "probe")},
        "auto_probe_v1": {
            "n": u_t1["n"],
            "passed": routed_pass,
            "acc_pct": round(100.0 * routed_pass / max(1, u_t1["n"]), 2),
            "total_tokens": routed_tok,
            "probe_wall_sec": probe_info["probe_wall_sec"],
            "wall_sec_including_probe": round(est_probe_wall, 2),
            "routed_t1_count": probe_info["routed_t1_count"],
            "routed_t3_count": probe_info["routed_t3_count"],
        },
    }

    final_report = {
        "starting_adapter_for_exp_b": start_tag,
        "final_arms": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("rows", "cluster_scores", "cluster_mean_tokens")}
            for k, v in arms.items()
        },
        "paired_cluster_bootstrap_95ci": comparisons,
        "exp_a1_envelope_router": envelope_router,
        "exp_a1_uniform_flag_probe_router": uniform_probe_router,
    }
    (out_dir / "FINAL_ZERO_TRAIN_SCORECARD.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("[finalize-scorecard] WROTE FINAL_ZERO_TRAIN_SCORECARD.json:", json.dumps(final_report, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=[
            "prepare-splits",
            "collect-telemetry-mlx",
            "t3-study",
            "resume-t3-final",
            "t1-study",
            "finalize-scorecard",
        ],
        required=True,
    )
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--v10-ckpt", default="")
    ap.add_argument("--v11-ckpt", default="")
    ap.add_argument("--sft-jsonl", type=Path, default=None)
    ap.add_argument("--mlx-model-dir", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare-splits":
        splits = build_frozen_splits(
            args.out_dir / "_bench_cache",
            args.out_dir,
            sft_jsonl=args.sft_jsonl,
        )
        (args.out_dir / "frozen_splits_data.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
        # Also write 20 Practice32 prompts for Exp A2 single-stream Floodgates benchmark!
        a2_prompts = [
            {"id": x["cluster_id"], "prompt": x["prompt"], "thinking": True}
            for x in splits["practice32"][:20]
        ]
        (args.out_dir / "exp_a2_prompts.json").write_text(json.dumps(a2_prompts, indent=2), encoding="utf-8")
        print("[prepare-splits] Ready:", json.dumps(splits["manifest"]["counts"]), flush=True)
    elif args.mode == "collect-telemetry-mlx":
        splits = json.loads((args.out_dir / "frozen_splits_data.json").read_text(encoding="utf-8"))
        assert args.mlx_model_dir is not None
        tel_bundle: Dict[str, Any] = {}
        v10_p = Path(args.v10_ckpt)
        v10_v3 = ensure_alesha_v3_pair(v10_p)
        tel_bundle["v10_t3"] = collect_pass_boundary_telemetry_mlx(args.mlx_model_dir, v10_v3, splits["practice32"])
        if args.v11_ckpt and Path(args.v11_ckpt).is_file() and Path(args.v11_ckpt).resolve() != v10_p.resolve():
            v11_v3 = ensure_alesha_v3_pair(Path(args.v11_ckpt))
            tel_bundle["v11_t3"] = collect_pass_boundary_telemetry_mlx(args.mlx_model_dir, v11_v3, splits["practice32"])
        else:
            tel_bundle["v11_t3"] = tel_bundle["v10_t3"]
        (args.out_dir / "pass_boundary_telemetry.json").write_text(json.dumps(tel_bundle, indent=2), encoding="utf-8")
        print("[collect-telemetry-mlx] Saved:", json.dumps(tel_bundle), flush=True)
    elif args.mode == "t3-study":
        run_t3_study(args)
    elif args.mode == "resume-t3-final":
        run_resume_t3_final(args)
    elif args.mode == "t1-study":
        run_t1_study(args)
    elif args.mode == "finalize-scorecard":
        finalize_scorecard(args)


if __name__ == "__main__":
    main()
