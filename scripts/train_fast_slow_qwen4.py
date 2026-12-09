#!/usr/bin/env python3
"""Unified "Thinking Fast and Slow" Trainer (`FastSlowQwen4ForTraining`) on `Qwen4-35B-A3B-FP8`
under the Official `jasontitus/loopedqwen v2.2` Zero-LoRA Protocol.

Trains on Boundary-12 (`L0..L11` + `L2` 3-gram PLE) BF16 anchors produced from the
redistributable `v2.2` dataset (`sft_v22_hard_merged_redistributable.jsonl` +
`sft_hard_frontier_qwen4_35b.jsonl`, preserving the official 78-row `val` split):
  1. **System-2 Loop-Demand Controller (`FastSlowLoopController`):**
     Supervised online by exact frozen `T=1` (`40L`) vs `v2.2` `T=3` (`72L`) per-token
     NLL improvement `delta_t = NLL_{T=1}(t) - NLL_{T=3}(t)` (zero extra Pass-0 compute).
  2. **System-1 Routed-MoE Gating + `SkipGatedCompensator` (`L12..L38`):**
     Preserves 100% of GDN recurrent states, QSA KV/indexer caches, and `shared_expert`
     highways, applying `SkipGatedCompensator` strictly via `(1 - g_l) * DeltaComp_l(x)`
     so active tokens (`g_l == 1`) have `0.000000` logit drift from stock `T=1` / `v2.2` `T=3`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

REPO_ROOT = Path(__file__).resolve().parents[1]
_EXTRA_PATHS = [
    str(REPO_ROOT),
    os.environ.get("LOOPED_QWEN_NEXT_SRC", str(REPO_ROOT.parent / "loopedqwen-next" / "src")),
]
for _p in _EXTRA_PATHS:
    if _p and Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from fast_slow_qwen4 import (
    FastSlowConfig,
    FastSlowQwen4ForTraining,
    build_thinking_phase_mask,
    select_fast_gear_layers,
)
from looped_qwen_next.anchor_store import (
    AnchorEntryMeta,
    BoundaryAnchorStore,
    load_qwen4_fp8_causal_lm_selective,
)
from looped_qwen_next.h200_kernels import pack_documents_4tok_aligned
from looped_qwen_next.loop_math import chunked_head_ce_kl_stop
from looped_qwen_next.model import LoopedQwen4Exp


class DualCursorPackedScheduler:
    """Independent `sup` / `ret` epoch cursors with 4-token-aligned bin packing."""

    def __init__(
        self,
        sup_entries: Sequence[AnchorEntryMeta],
        ret_entries: Sequence[AnchorEntryMeta],
        *,
        pack_len: int = 8192,
        ret_frac: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.rng = random.Random(seed)
        self.pack_len = int(pack_len)
        self.ret_frac = float(ret_frac) if len(ret_entries) > 0 else 0.0
        self.sup_pool = list(sup_entries)
        self.ret_pool = list(ret_entries)
        self._sup_bins = self._rebuild_bins(self.sup_pool)
        self._ret_bins = self._rebuild_bins(self.ret_pool) if self.ret_pool else []
        self.k_sup = 0
        self.k_ret = 0

    def _rebuild_bins(self, pool: List[AnchorEntryMeta]):
        if not pool:
            return []
        shuf = list(pool)
        self.rng.shuffle(shuf)
        specs = pack_documents_4tok_aligned([e.seq_len for e in shuf], pack_len=self.pack_len)
        packed = [([shuf[i] for i in sp.doc_indices], sp) for sp in specs]
        self.rng.shuffle(packed)
        return packed

    def next_bin(self):
        if self._ret_bins and self.rng.random() < self.ret_frac:
            if self.k_ret >= len(self._ret_bins):
                self._ret_bins = self._rebuild_bins(self.ret_pool)
                self.k_ret = 0
            docs, sp = self._ret_bins[self.k_ret]
            self.k_ret += 1
            return "ret", docs, sp
        if self.k_sup >= len(self._sup_bins):
            self._sup_bins = self._rebuild_bins(self.sup_pool)
            self.k_sup = 0
        docs, sp = self._sup_bins[self.k_sup]
        self.k_sup += 1
        return "sup", docs, sp


def collate_b12_packed_bin(
    store: BoundaryAnchorStore,
    docs: Sequence[AnchorEntryMeta],
    pack_len: int,
    stream_dim: int,
    device: torch.device,
    *,
    is_retention: bool = False,
    think_start_id: int = 248068,
    think_end_id: int = 248069,
) -> Dict[str, torch.Tensor]:
    anchors = torch.zeros((1, pack_len, stream_dim), dtype=torch.bfloat16, device=device)
    input_ids = torch.zeros((1, pack_len), dtype=torch.long, device=device)
    labels = torch.full((1, pack_len), -100, dtype=torch.long, device=device)
    ce_mask = torch.zeros((1, pack_len), dtype=torch.float32, device=device)
    kl_mask = torch.zeros((1, pack_len), dtype=torch.float32, device=device)
    valid_mask = torch.zeros((1, pack_len), dtype=torch.bool, device=device)
    pos_ids = torch.zeros((1, pack_len), dtype=torch.long, device=device)
    doc_ids = torch.zeros((1, pack_len), dtype=torch.int32, device=device)
    cu = [0]

    cursor = 0
    for d_idx, e in enumerate(docs):
        meta, tensors = store.load_entry(e.row_id, verify_sha256=False, device="cpu")
        a_cpu = tensors["anchor_h"]
        ids_cpu = tensors["input_ids"]
        L = min(int(a_cpu.shape[0]), pack_len - cursor)
        pad_L = min(((L + 3) // 4) * 4, pack_len - cursor)
        if L < 8 or pad_L < 4:
            break
        anchors[0, cursor : cursor + L] = a_cpu[:L].to(device=device, dtype=torch.bfloat16)
        input_ids[0, cursor : cursor + L] = ids_cpu[:L].to(device=device, dtype=torch.long)
        valid_mask[0, cursor : cursor + L] = True

        if L >= 2:
            tgt = ids_cpu[1:L].clone()
            mask_upto = max(0, min(L - 1, int(meta.prompt_len) - 1))
            if mask_upto > 0:
                tgt[:mask_upto] = -100
            tgt_dev = tgt.to(device=device)
            labels[0, cursor : cursor + L - 1] = tgt_dev
            valid_doc = (tgt_dev != -100).float()
            kl_mask[0, cursor : cursor + L - 1] = valid_doc
            if not is_retention:
                ce_mask[0, cursor : cursor + L - 1] = valid_doc

        doc_ids[0, cursor : cursor + pad_L] = d_idx
        pos_ids[0, cursor : cursor + pad_L] = torch.arange(pad_L, device=device, dtype=torch.long)
        cursor += pad_L
        cu.append(cursor)
        if cursor >= pack_len:
            break

    if cursor < pack_len:
        doc_ids[0, cursor:pack_len] = len(docs)
        pos_ids[0, cursor:pack_len] = torch.arange(pack_len - cursor, device=device, dtype=torch.long)
        cu.append(pack_len)

    think_mask = build_thinking_phase_mask(
        input_ids, think_start_id=think_start_id, think_end_id=think_end_id, doc_ids=doc_ids
    )
    return {
        "anchor_h": anchors,
        "input_ids": input_ids,
        "labels": labels,
        "ce_mask": ce_mask,
        "kl_mask": kl_mask,
        "valid_mask": valid_mask,
        "think_mask": think_mask,
        "position_ids": pos_ids,
        "doc_ids": doc_ids,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
    }


@torch.no_grad()
def chunked_per_token_nll(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Compute exact per-token NLL `[B, S]` in `chunk_tokens` slices (`<1 GiB` peak HBM)."""
    bsz, slen, hdim = hidden_states.shape
    flat_h = hidden_states.reshape(-1, hdim)
    flat_y = labels.reshape(-1)
    out = torch.zeros_like(flat_y, dtype=torch.float32)
    w = lm_head_weight
    total = flat_h.shape[0]
    for s in range(0, total, chunk_tokens):
        e = min(total, s + chunk_tokens)
        y_c = flat_y[s:e]
        if not bool((y_c != -100).any().item()):
            continue
        logits = F.linear(flat_h[s:e].to(w.dtype), w).float()
        out[s:e] = F.cross_entropy(logits, y_c, ignore_index=-100, reduction="none")
    return out.view(bsz, slen)


@torch.no_grad()
def evaluate_val_v22(
    model: FastSlowQwen4ForTraining,
    store: BoundaryAnchorStore,
    val_entries: Sequence[AnchorEntryMeta],
    stop_ids: Sequence[int],
    stream_dim: int,
    device: torch.device,
    *,
    max_val_items: int = 36,
) -> Dict[str, Any]:
    was_train = model.training
    model.eval()
    lm_w = model.loop_model.lm_head.weight

    t1_nll_sum = 0.0
    t3_nll_sum = 0.0
    fs_nll_sum = 0.0
    kl_sum = 0.0
    tok_cnt = 0
    act_all_l: List[float] = []
    act_th_l: List[float] = []
    act_an_l: List[float] = []
    loop_pos_probs: List[float] = []
    loop_neg_probs: List[float] = []
    layer_accum: Dict[str, List[float]] = {}

    for e in val_entries[:max_val_items]:
        L_al = max(16, ((e.seq_len + 3) // 4) * 4)
        batch = collate_b12_packed_bin(store, [e], L_al, stream_dim, device, is_retention=False)
        h_t1, h_t3, s_0 = model.forward_oracle_t1_t3(
            batch["anchor_h"],
            batch["position_ids"],
            doc_ids=batch["doc_ids"],
            cu_seqlens=batch["cu_seqlens"],
        )
        out = model.forward_from_b12_anchor(
            batch["anchor_h"],
            batch["position_ids"],
            think_mask=batch["think_mask"],
            sup_mask=(batch["kl_mask"] > 0.5),
            doc_ids=batch["doc_ids"],
            cu_seqlens=batch["cu_seqlens"],
            use_skip=True,
            tau=0.5,
            hard_ste=True,
            hard_eval=True,
            oracle_core_s0=s_0,
        )
        for lk, lv in out.layer_active_means.items():
            layer_accum.setdefault(lk, []).append(lv)

        nll_t1 = chunked_per_token_nll(h_t1, lm_w, batch["labels"])
        nll_t3 = chunked_per_token_nll(h_t3, lm_w, batch["labels"])
        res_fs = chunked_head_ce_kl_stop(
            out.hidden_states,
            lm_w,
            batch["labels"],
            h_teacher=h_t1,
            ce_mask=batch["ce_mask"],
            lam_kl=1.0,
            kl_mask=batch["kl_mask"],
            lam_stop=0.0,
            stop_token_ids=stop_ids,
            chunk_tokens=512,
        )
        vmask = batch["ce_mask"] > 0.5
        n_v = max(1, int(vmask.sum().item()))
        t1_nll_sum += float(nll_t1[vmask].sum().item())
        t3_nll_sum += float(nll_t3[vmask].sum().item())
        fs_nll_sum += float(res_fs["ce"].item()) * n_v
        kl_sum += float(res_fs["kl"].item()) * n_v
        tok_cnt += n_v

        act_all_l.append(float(out.routed_active_overall.item()))
        act_th_l.append(float(out.routed_active_think.item()))
        act_an_l.append(float(out.routed_active_answer.item()))

        gain = (nll_t1 - nll_t3)[vmask]
        lp = out.loop_prob[vmask]
        pos_m = gain > model.cfg.loop_margin_nats
        neg_m = gain <= 0.0
        if bool(pos_m.any().item()):
            loop_pos_probs.append(float(lp[pos_m].mean().item()))
        if bool(neg_m.any().item()):
            loop_neg_probs.append(float(lp[neg_m].mean().item()))

    if was_train:
        model.train()

    t1_nll = t1_nll_sum / max(1, tok_cnt)
    t3_nll = t3_nll_sum / max(1, tok_cnt)
    fs_nll = fs_nll_sum / max(1, tok_cnt)
    fs_kl = kl_sum / max(1, tok_cnt)
    p_pos = sum(loop_pos_probs) / max(1, len(loop_pos_probs))
    p_neg = sum(loop_neg_probs) / max(1, len(loop_neg_probs))
    layer_means = {k: round(sum(v) / len(v), 3) for k, v in layer_accum.items()}
    return {
        "val_t1_nll": round(t1_nll, 5),
        "val_t3_nll": round(t3_nll, 5),
        "val_v22_loop_gain_t3": round(t1_nll - t3_nll, 5),
        "val_fast_nll": round(fs_nll, 5),
        "val_delta_nll_vs_t1": round(fs_nll - t1_nll, 5),
        "val_kl_top128": round(fs_kl, 5),
        "val_routed_active_overall": round(sum(act_all_l) / max(1, len(act_all_l)), 4),
        "val_routed_active_think": round(sum(act_th_l) / max(1, len(act_th_l)), 4),
        "val_routed_active_answer": round(sum(act_an_l) / max(1, len(act_an_l)), 4),
        "val_loop_prob_on_gain_pos": round(p_pos, 4),
        "val_loop_prob_on_gain_neg": round(p_neg, 4),
        "val_loop_prob_sep": round(p_pos - p_neg, 4),
        "layer_active_means": layer_means,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--v22-ckpt", required=True, help="Path to Looped-Qwen4 v2.2 ckpt_best.safetensors")
    ap.add_argument("--anchor-store", required=True, help="Boundary-12 anchor store directory")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["dynamic_fast_slow", "static_fast_gear"], default="dynamic_fast_slow")
    ap.add_argument("--num-dropped-routed", type=int, default=10, help="For static_fast_gear: top-K Phase-0 layers")
    ap.add_argument("--coda-only", action="store_true", help="For static_fast_gear: restrict drops to Coda L28..38")
    ap.add_argument("--target-skip-think", type=float, default=0.25)
    ap.add_argument("--target-skip-answer", type=float, default=0.50)
    ap.add_argument("--comp-rank", type=int, default=32)
    ap.add_argument("--comp-alpha", type=float, default=64.0)
    ap.add_argument("--router-hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--pack-len", type=int, default=8192)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-router", type=float, default=3.0e-3)
    ap.add_argument("--lr-comp", type=float, default=1.0e-3)
    ap.add_argument("--lam-kl", type=float, default=1.0)
    ap.add_argument("--lam-ce", type=float, default=0.15)
    ap.add_argument("--lam-budget", type=float, default=14.0)
    ap.add_argument("--lam-loop-ctrl", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    store = BoundaryAnchorStore(args.anchor_store)
    sup_entries = store.entries("sup")
    ret_entries = store.entries("ret")
    val_entries = store.entries("val")
    print(
        f"[fast-slow-train] Store loaded: sup={len(sup_entries)}, ret={len(ret_entries)}, val={len(val_entries)}",
        flush=True,
    )

    base_lm = load_qwen4_fp8_causal_lm_selective(
        args.model_path,
        mode="suffix",
        core_start=12,
        compute_dtype=torch.bfloat16,
        device=device,
        pin_layers="all",
    )
    loop_model = LoopedQwen4Exp.from_checkpoint(base_lm, args.v22_ckpt, verify_sha256=True)
    if hasattr(loop_model, "unload_prelude_and_ple"):
        loop_model.unload_prelude_and_ple()

    dropped = (
        select_fast_gear_layers(args.num_dropped_routed, coda_only=args.coda_only)
        if args.mode == "static_fast_gear"
        else ()
    )
    cfg = FastSlowConfig(
        mode=args.mode,
        comp_rank=args.comp_rank,
        comp_alpha=args.comp_alpha,
        router_hidden=args.router_hidden,
        target_skip_think=args.target_skip_think,
        target_skip_answer=args.target_skip_answer,
        fast_gear_dropped_routed=dropped,
    )
    model = FastSlowQwen4ForTraining(loop_model, cfg)
    stream_dim = cfg.hc_count * cfg.hidden_size
    stop_ids = [cfg.think_end_token_id]

    n_rp = sum(p.numel() for p in model.router_parameters())
    n_cp = sum(p.numel() for p in model.compensator_parameters())
    print(
        f"[fast-slow-train] mode={cfg.mode} dropped={dropped} router_params={n_rp:,} comp_params={n_cp:,}",
        flush=True,
    )

    param_groups = []
    if model.router_parameters():
        param_groups.append(
            {"params": model.router_parameters(), "lr": args.lr_router, "base_lr": args.lr_router, "weight_decay": 0.0}
        )
    if model.compensator_parameters():
        param_groups.append(
            {"params": model.compensator_parameters(), "lr": args.lr_comp, "base_lr": args.lr_comp, "weight_decay": 1e-4}
        )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    sched = DualCursorPackedScheduler(sup_entries, ret_entries, pack_len=args.pack_len, seed=args.seed)

    # Step 0 baseline validation
    v0 = evaluate_val_v22(model, store, val_entries, stop_ids, stream_dim, device)
    v0_rec = {"step": 0, "stage": "init", **v0}
    print(f"[val step=0] {json.dumps({k: v for k, v in v0_rec.items() if k != 'layer_active_means'})}", flush=True)
    with metrics_path.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps(v0_rec) + "\n")

    best_score = float("inf")
    lm_w = model.loop_model.lm_head.weight

    for step in range(1, args.steps + 1):
        t0 = time.time()
        frac = step / float(max(1, args.steps))
        # 3-stage curriculum for dynamic mode; joint full training for static_fast_gear
        if cfg.mode == "dynamic_fast_slow":
            if frac <= 0.30:
                stage = "stage1_router_warmup"
                for p in model.compensator_parameters():
                    p.requires_grad_(False)
                for p in model.routed_routers.parameters():
                    p.requires_grad_(True)
                hard_eval_step = False
                ramp = min(1.0, frac / 0.25)
                tau = 1.0 - 0.35 * ramp
            elif frac <= 0.83:
                stage = "stage2_joint_ste"
                for p in model.compensator_parameters():
                    p.requires_grad_(True)
                for p in model.routed_routers.parameters():
                    p.requires_grad_(True)
                hard_eval_step = False
                ramp = 1.0
                tau = 0.60
            else:
                stage = "stage3_hard_calibration"
                for p in model.compensator_parameters():
                    p.requires_grad_(True)
                for p in model.routed_routers.parameters():
                    p.requires_grad_(False)
                hard_eval_step = True
                ramp = 1.0
                tau = 0.50
        else:
            stage = "static_fast_gear"
            hard_eval_step = True
            ramp = 1.0
            tau = 0.50

        # Cosine LR decay after 10% warmup
        lr_mult = min(1.0, step / max(1.0, 0.10 * args.steps)) * (
            0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac))
        )
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        optimizer.zero_grad(set_to_none=True)
        kl_acc = ce_acc = bud_acc = lctrl_acc = act_th_acc = act_an_acc = 0.0

        for _ in range(args.grad_accum):
            bucket, docs, _ = sched.next_bin()
            is_ret = bucket == "ret"
            batch = collate_b12_packed_bin(store, docs, args.pack_len, stream_dim, device, is_retention=is_ret)

            h_t1, h_t3, s_0 = model.forward_oracle_t1_t3(
                batch["anchor_h"],
                batch["position_ids"],
                doc_ids=batch["doc_ids"],
                cu_seqlens=batch["cu_seqlens"],
            )
            nll_t1 = chunked_per_token_nll(h_t1, lm_w, batch["labels"])
            nll_t3 = chunked_per_token_nll(h_t3, lm_w, batch["labels"])

            out = model.forward_from_b12_anchor(
                batch["anchor_h"],
                batch["position_ids"],
                think_mask=batch["think_mask"],
                sup_mask=(batch["kl_mask"] > 0.5),
                doc_ids=batch["doc_ids"],
                cu_seqlens=batch["cu_seqlens"],
                use_skip=True,
                tau=tau,
                hard_ste=True,
                hard_eval=hard_eval_step,
                oracle_core_s0=s_0,
            )

            # IMPORTANT: `chunked_head_ce_kl_stop` returns differentiable `res["loss"]`
            # (`ce_val + lam_kl * kl_val + lam_stop * st_val`), while `res["ce"]`, `res["kl"]`,
            # and `res["stop"]` are `.detach()`ed logging scalars. Scale `lam_kl` / `lam_stop`
            # by `1 / lam_ce` on supervised bins so `lam_ce * res["loss"]` yields exact
            # `lam_ce * CE + lam_kl * KL + 0.04 * STOP` with full autograd gradients!
            if (not is_ret) and args.lam_ce > 0.0:
                res = chunked_head_ce_kl_stop(
                    out.hidden_states,
                    lm_w,
                    batch["labels"],
                    h_teacher=h_t1,
                    ce_mask=batch["ce_mask"],
                    lam_kl=args.lam_kl / args.lam_ce,
                    kl_mask=batch["kl_mask"],
                    lam_stop=0.04 / args.lam_ce,
                    stop_token_ids=stop_ids,
                    chunk_tokens=512,
                )
                loss_distill = args.lam_ce * res["loss"]
            else:
                res = chunked_head_ce_kl_stop(
                    out.hidden_states,
                    lm_w,
                    batch["labels"],
                    h_teacher=h_t1,
                    ce_mask=torch.zeros_like(batch["ce_mask"]),
                    lam_kl=args.lam_kl,
                    kl_mask=batch["kl_mask"],
                    lam_stop=0.0,
                    stop_token_ids=stop_ids,
                    chunk_tokens=512,
                )
                loss_distill = res["loss"]
            if step == 1 and int(res["n_valid"].item()) > 0:
                has_backbone_trainable = any(
                    p.requires_grad for p in list(model.compensators.parameters()) + list(model.routed_routers.parameters())
                )
                if has_backbone_trainable and not loss_distill.requires_grad:
                    raise RuntimeError("Distillation loss must carry autograd gradients!")

            # Phase-aware budget loss (`<think>` vs post-`</think>` / direct)
            if cfg.mode == "dynamic_fast_slow" and not hard_eval_step:
                t_act_th = 1.0 - (0.05 + (cfg.target_skip_think - 0.05) * ramp)
                t_act_an = 1.0 - (0.05 + (cfg.target_skip_answer - 0.05) * ramp)
                diff_th = out.routed_active_think - t_act_th
                diff_an = out.routed_active_answer - t_act_an
                loss_bud = args.lam_budget * (diff_th * diff_th + diff_an * diff_an)
            else:
                loss_bud = out.hidden_states.new_zeros((), dtype=torch.float32)

            # System-2 LoopController loss against oracle NLL improvement `NLL_T1 - NLL_T3`
            vmask = batch["kl_mask"] > 0.5
            if bool(vmask.any().item()):
                gain_oracle = (nll_t1 - nll_t3)[vmask]
                y_bin = (gain_oracle > cfg.loop_margin_nats).float()
                pos_frac = float(y_bin.mean().item())
                pos_w = torch.tensor(min(6.0, max(1.0, (1.0 - pos_frac) / max(pos_frac, 0.05))), device=device)
                bce = F.binary_cross_entropy_with_logits(
                    out.loop_logit[vmask], y_bin, pos_weight=pos_w
                )
                reg = F.smooth_l1_loss(out.pred_gain[vmask], gain_oracle.clamp(-0.45, 0.45))
                loss_lctrl = args.lam_loop_ctrl * (bce + 2.0 * reg)
            else:
                loss_lctrl = out.hidden_states.new_zeros((), dtype=torch.float32)

            total_loss = (loss_distill + loss_bud + loss_lctrl) / float(args.grad_accum)
            total_loss.backward()

            kl_acc += float(res["kl"].item()) / args.grad_accum
            ce_acc += float(res["ce"].item()) / args.grad_accum
            bud_acc += float(loss_bud.detach().item()) / args.grad_accum
            lctrl_acc += float(loss_lctrl.detach().item()) / args.grad_accum
            act_th_acc += float(out.routed_active_think.detach().item()) / args.grad_accum
            act_an_acc += float(out.routed_active_answer.detach().item()) / args.grad_accum

        if model.router_parameters():
            clip_grad_norm_(model.router_parameters(), 1.0)
        if model.compensator_parameters():
            clip_grad_norm_(model.compensator_parameters(), 1.0)
        optimizer.step()
        dt = time.time() - t0

        if step % args.log_every == 0 or step == 1:
            rec = {
                "step": step,
                "stage": stage,
                "kl": round(kl_acc, 5),
                "ce": round(ce_acc, 5),
                "bud": round(bud_acc, 5),
                "lctrl": round(lctrl_acc, 5),
                "act_think": round(act_th_acc, 4),
                "act_ans": round(act_an_acc, 4),
                "sec": round(dt, 2),
            }
            print(f"[step {step:03d}/{args.steps}] {json.dumps(rec)}", flush=True)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            vm = evaluate_val_v22(model, store, val_entries, stop_ids, stream_dim, device)
            vrec = {"step": step, "stage": stage, **vm}
            print(
                f"[val step={step:03d}] {json.dumps({k: v for k, v in vrec.items() if k != 'layer_active_means'})}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(vrec) + "\n")

            model.save_sidecar(out_dir / f"ckpt_step{step:04d}.safetensors", step=step, extra_meta={"val": vm})
            # Rank best checkpoint after router warmup
            target_overall = (
                1.0 - (len(dropped) / 27.0)
                if cfg.mode == "static_fast_gear"
                else 1.0 - 0.5 * (cfg.target_skip_think + cfg.target_skip_answer)
            )
            bud_ok = (cfg.mode == "static_fast_gear") or (
                abs(vm["val_routed_active_overall"] - target_overall) <= 0.08 and frac >= 0.45
            )
            if bud_ok and vm["val_kl_top128"] < best_score:
                best_score = vm["val_kl_top128"]
                model.save_sidecar(out_dir / "ckpt_best.safetensors", step=step, extra_meta={"val": vm})

    final_p = model.save_sidecar(out_dir / "ckpt_final.safetensors", step=args.steps)
    if not (out_dir / "ckpt_best.safetensors").exists():
        import shutil

        shutil.copy2(final_p, out_dir / "ckpt_best.safetensors")
        shutil.copy2(final_p.with_suffix(".json"), out_dir / "ckpt_best.json")
    print(f"[fast-slow-train] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
