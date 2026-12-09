#!/usr/bin/env python3
"""Thinking Fast and Slow (`FastSlowQwen4`) — Unified Dynamic Skip & Recurrent-Loop
Depth Routing for `Qwen/Qwen4-35B-A3B-FP8` under the `v2.2` Zero-LoRA Protocol.

Unifies two orthogonal dynamic-depth regimes around frozen `Qwen4-35B-A3B` (`40L`):
  * **System 1 (Fast `< 40L` — Routed-MoE Bypass + Skip-Gated Residual Compensator):**
      Dynamically or statically bypasses the 512-expert routed MoE (`top_k=8`) on
      redundant Core/Coda layers (`L12..L38`), while 100% preserving all Gated DeltaNet
      (GDN) recurrent states, Qwen Sparse Attention (QSA) KV/indexer caches, and each
      layer's gated `shared_expert` highway:
          MLP_l(x) = g_l * RoutedExperts_l(x)
                   + sigmoid(SharedGate_l(x)) * SharedExpert_l(x)
                   + (1 - g_l) * DeltaComp_l(x)
      **Zero-Drift Identity Invariant:** Whenever `g_l == 1`, `(1 - g_l) == 0`, so output
      logits are bit-for-bit identical (`max_abs_diff == 0.000000`) to stock `T=1` (`40L`)
      or `Looped-Qwen4 v2.2` (`T=3`, `72L`). Zero base-weight or LoRA drift!
  * **System 1.5 (Normal `40L`, `T = 1`):**
      Unmodified `Qwen4-35B-A3B-FP8` single pass.
  * **System 2 (Slow `56L / 72L`, `T = 2 / 3` — Zero-LoRA Recurrent Core `L12..L27`):**
      Executes the `Looped-Qwen4-35B-A3B v2.2` pure between-pass recurrence bridge
      (`HCWorkspaceEntry L27->L12` + `4` QSA boundary `HCCrossPassMixers` at `L15,19,23,27`),
      selected by a learned `FastSlowLoopController` trained directly on per-token oracle
      recurrent NLL gain `NLL_{T=1}(t) - NLL_{T=3}(t)`.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

# Empirical 40-layer `drop_routed_keep_shared` KL_top128 ranking on Qwen4-35B-A3B-FP8
# across L12..L38 (27 layers = 16 Core + 11 Coda, keeping final readout L39 intact;
# ordered from flattest / least sensitive to most sensitive).
PHASE0_ROUTED_MOE_RANK_L12_38: Tuple[int, ...] = (
    37, 38, 34, 36, 35, 29, 30, 31, 23, 28, 33, 27, 26, 25,
    22, 32, 12, 13, 17, 18, 24, 21, 16, 15, 20, 19, 14,
)

# Coda-only subset (`L28..L38`, 11 layers) — safest post-recurrence Fast-Gear zone.
PHASE0_CODA_ROUTED_MOE_RANK_L28_38: Tuple[int, ...] = (
    37, 38, 34, 36, 35, 29, 30, 31, 28, 33, 32,
)


@dataclass
class FastSlowConfig:
    mode: str = "dynamic_fast_slow"  # dynamic_fast_slow | static_fast_gear
    core_start: int = 12
    core_end: int = 28
    skip_start: int = 12
    skip_end: int = 39  # exclusive -> L12..L38 (27 layers; L39 readout always active)
    hc_count: int = 4
    hidden_size: int = 2048
    router_hidden: int = 64
    router_init_bias: float = 0.6
    logit_cap: float = 4.0
    comp_rank: int = 32
    comp_alpha: float = 64.0
    loop_ctrl_hidden: int = 128
    loop_margin_nats: float = 0.015
    target_skip_think: float = 0.25
    target_skip_answer: float = 0.50
    fast_gear_dropped_routed: Tuple[int, ...] = ()
    think_start_token_id: int = 248068
    think_end_token_id: int = 248069
    grad_checkpoint: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["fast_gear_dropped_routed"] = list(self.fast_gear_dropped_routed)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "FastSlowConfig":
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if "fast_gear_dropped_routed" in valid:
            valid["fast_gear_dropped_routed"] = tuple(int(x) for x in valid["fast_gear_dropped_routed"])
        return cls(**valid)


def select_fast_gear_layers(num_dropped: int, *, coda_only: bool = False) -> Tuple[int, ...]:
    """Select the `num_dropped` lowest-sensitivity routed-MoE layers from Phase-0 probe."""
    pool = PHASE0_CODA_ROUTED_MOE_RANK_L28_38 if coda_only else PHASE0_ROUTED_MOE_RANK_L12_38
    k = max(0, min(int(num_dropped), len(pool)))
    return tuple(pool[:k])


class BoundedCausalRouter(nn.Module):
    """Per-token causal depth router over 4-stream HyperConnection states `[B, S, 8192]`.

    Uses smooth `logit_cap * tanh(raw / logit_cap)` bounding so sigmoid STE gradients
    never saturate at extreme positive/negative pre-activations.
    """

    def __init__(
        self,
        stream_dim: int,
        *,
        hc_count: int = 4,
        bottleneck: int = 64,
        init_bias: float = 0.6,
        logit_cap: float = 4.0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_dim = stream_dim // self.hc_count
        self.logit_cap = float(logit_cap)
        self.norm = nn.RMSNorm(self.hidden_dim, eps=1e-6, device=device, dtype=torch.float32)
        self.down = nn.Linear(self.hidden_dim, bottleneck, bias=True, device=device, dtype=torch.float32)
        self.up = nn.Linear(bottleneck, 1, bias=True, device=device, dtype=torch.float32)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, float(init_bias))

    def forward(
        self,
        stream_h: torch.Tensor,
        *,
        tau: float = 1.0,
        hard_ste: bool = True,
        hard_eval: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, slen, _ = stream_h.shape
        x = stream_h.view(bsz, slen, self.hc_count, self.hidden_dim).mean(dim=2).float()
        h = F.silu(self.down(self.norm(x)))
        raw_logits = self.up(h).squeeze(-1)
        logits = self.logit_cap * torch.tanh(raw_logits / self.logit_cap)
        prob = torch.sigmoid(logits / max(float(tau), 1e-3))
        if hard_eval:
            gate = (logits > 0.0).to(prob.dtype)
        elif hard_ste:
            hard = (prob > 0.5).to(prob.dtype)
            gate = hard - prob.detach() + prob
        else:
            gate = prob
        return gate, logits


class SkipGatedCompensator(nn.Module):
    """Low-rank residual compensator active ONLY when routed experts are skipped `(1 - g)`.

    Guarantees exact `0.000000` zero-drift parity whenever `g == 1.0` (Normal `T=1` or
    Slow `T=3`), eliminating the global LoRA confound identified in `Looped-Qwen4 v2.2`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        *,
        rank: int = 32,
        alpha: float = 64.0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, rank))
        self.norm = nn.RMSNorm(self.hidden_size, eps=1e-6, device=device, dtype=torch.float32)
        self.down = nn.Linear(self.hidden_size, self.rank, bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(self.rank, self.hidden_size, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xb = x.to(self.down.weight.dtype)
        h = F.silu(self.down(self.norm(xb)))
        return (self.up(h) * self.scale).to(orig_dtype)


class FastSlowLoopController(nn.Module):
    """System-2 Loop-Demand & Expected Recurrent-Gain Predictor `f_psi(anchor_L11, core_s0_L27)`.

    Predicts:
      1. `loop_prob` in `(0, 1)`: probability that extra recurrent passes (`T=3`) reduce token NLL
         by more than `loop_margin_nats` (`NLL_{T=1} - NLL_{T=3} > margin`).
      2. `pred_gain`: continuous predicted NLL improvement (in nats) from running `T=3` vs `T=1`.
    """

    def __init__(
        self,
        stream_dim: int = 8192,
        *,
        hc_count: int = 4,
        hidden_dim: int = 128,
        logit_cap: float = 4.0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hdim = stream_dim // self.hc_count
        self.logit_cap = float(logit_cap)
        self.norm_a = nn.RMSNorm(self.hdim, eps=1e-6, device=device, dtype=torch.float32)
        self.norm_s = nn.RMSNorm(self.hdim, eps=1e-6, device=device, dtype=torch.float32)
        self.fc1 = nn.Linear(self.hdim * 3, hidden_dim, bias=True, device=device, dtype=torch.float32)
        self.fc2 = nn.Linear(hidden_dim, 2, bias=True, device=device, dtype=torch.float32)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, anchor_h: torch.Tensor, core_s0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, slen, _ = anchor_h.shape
        a = self.norm_a(anchor_h.view(bsz, slen, self.hc_count, self.hdim).mean(dim=2).float())
        s = self.norm_s(core_s0.view(bsz, slen, self.hc_count, self.hdim).mean(dim=2).float())
        feat = torch.cat([a, s, s - a], dim=-1)
        out = self.fc2(F.silu(self.fc1(feat)))
        loop_logit = self.logit_cap * torch.tanh(out[..., 0] / self.logit_cap)
        loop_prob = torch.sigmoid(loop_logit)
        pred_gain = 0.5 * torch.tanh(out[..., 1])
        return loop_prob, loop_logit, pred_gain


def apply_fast_slow_moe_block(
    moe_block: nn.Module,
    hidden_states: torch.Tensor,
    gate: Optional[torch.Tensor],
    compensator: Optional[SkipGatedCompensator],
    *,
    hard_eval: bool = False,
) -> torch.Tensor:
    """Execute HuggingFace `Qwen4ExpTextSparseMoeBlock` with System-1 Routed-MoE gating.

    * `gate is None`: Exact unmodified stock MoE (`0.000000` drift).
    * `hard_eval=True`:
        - All tokens `gate == 0`: skips 512 routed experts completely, runs only
          `sigmoid(shared_expert_gate(x)) * shared_expert(x) + compensator(x)`.
        - All tokens `gate == 1`: runs exact unmodified stock MoE (`0.000000` drift).
        - Mixed tokens: compacts ONLY active tokens (`gate > 0.5`) through the 512 routed
          experts, runs `shared_expert` everywhere, and adds `compensator` ONLY on skipped
          tokens (`~active_mask`).
    * `hard_eval=False` (Differentiable STE training):
        Combines `g * routed_out + shared_out + (1 - g) * comp_out`.
    """
    if gate is None:
        return moe_block(hidden_states)

    orig_shape = hidden_states.shape
    hdim = orig_shape[-1]
    flat_x = hidden_states.view(-1, hdim)
    flat_g = gate.reshape(-1)

    if hard_eval:
        active_mask = flat_g > 0.5
        if bool(active_mask.all().item()):
            return moe_block(hidden_states)

        shared_out = F.sigmoid(moe_block.shared_expert_gate(flat_x)) * moe_block.shared_expert(flat_x)
        out = shared_out.clone()

        if bool(active_mask.any().item()):
            act_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            act_x = flat_x.index_select(0, act_idx)
            _, routing_weights, selected_experts = moe_block.gate(act_x)
            routed_act = moe_block.experts(act_x, selected_experts, routing_weights)
            out.index_add_(0, act_idx, routed_act.to(out.dtype))

        if compensator is not None:
            skip_idx = (~active_mask).nonzero(as_tuple=False).squeeze(-1)
            if skip_idx.numel() > 0:
                skip_x = flat_x.index_select(0, skip_idx)
                out.index_add_(0, skip_idx, compensator(skip_x).to(out.dtype))
        return out.view(orig_shape)

    # Differentiable STE training path
    shared_out = F.sigmoid(moe_block.shared_expert_gate(flat_x)) * moe_block.shared_expert(flat_x)
    _, routing_weights, selected_experts = moe_block.gate(flat_x)
    routed_out = moe_block.experts(flat_x, selected_experts, routing_weights)
    g_col = flat_g.unsqueeze(-1).to(routed_out.dtype)
    comp_out = compensator(flat_x).to(routed_out.dtype) if compensator is not None else torch.zeros_like(routed_out)
    combined = g_col * routed_out + shared_out.to(routed_out.dtype) + (1.0 - g_col) * comp_out
    return combined.view(orig_shape)


def build_thinking_phase_mask(
    input_ids: torch.Tensor,
    *,
    think_start_id: int = 248068,
    think_end_id: int = 248069,
    doc_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return boolean mask `[B, S]` that is `True` strictly inside `<think> ... </think>`
    (resets cleanly across packed document boundaries when `doc_ids` is supplied).
    """
    bsz, slen = input_ids.shape
    ids_cpu = input_ids.detach().cpu().tolist()
    docs_cpu = doc_ids.detach().cpu().tolist() if doc_ids is not None else None
    mask = torch.zeros((bsz, slen), dtype=torch.bool, device=input_ids.device)
    out_rows: List[List[bool]] = []
    for b in range(bsz):
        in_think = False
        prev_doc = None
        row: List[bool] = []
        for t in range(slen):
            if docs_cpu is not None:
                d = docs_cpu[b][t]
                if prev_doc is not None and d != prev_doc:
                    in_think = False
                prev_doc = d
            tok = ids_cpu[b][t]
            if tok == think_start_id:
                in_think = True
                row.append(True)
            elif tok == think_end_id:
                row.append(False)
                in_think = False
            else:
                row.append(in_think)
        out_rows.append(row)
    mask.copy_(torch.tensor(out_rows, dtype=torch.bool))
    return mask


# ==============================================================================
# 3-Gear "Thinking Fast and Slow" Inference Cascade Policy (`vLLM` CUDA-Graph)
# ==============================================================================


@dataclass(frozen=True)
class FastSlowPlan:
    """Execution plan across the 3 CUDA-Graphed depth gears:
      - `fast`   (`< 40L` Routed-MoE Skip + SkipGatedCompensator, `T=1`)
      - `normal` (`40L` Stock `T=1`, `0.000000` drift)
      - `slow`   (`72L` Recurrent `T=3`, `Looped-Qwen4 v2.2` zero-LoRA bridge)
    """

    think_gear: str          # "fast" | "normal" | "slow"
    slow_think_budget: int   # Max `<think>` tokens in `slow` (`T=3`) before downshifting to `tail_gear`
    tail_gear: str           # "normal" | "fast" (used if `<think>` exceeds `slow_think_budget`)
    answer_gear: str         # "fast" | "normal" (used for all post-`</think>` final answer/code tokens)
    reason: str


def plan_fast_slow_cascade(
    *,
    enable_thinking: bool = True,
    reasoning_effort: str = "xhigh",
    first_post_think_token_id: Optional[int] = None,
    pass0_entropy_nats: Optional[float] = None,
    loop_demand_score: Optional[float] = None,
    think_end_token_id: int = 248069,
    entropy_fast_thresh: float = 0.22,
    loop_demand_thresh: float = 0.38,
    slow_think_window: int = 4096,
    use_fast_answer_gear: bool = True,
) -> FastSlowPlan:
    """Decide `(think_gear, slow_think_budget, tail_gear, answer_gear)` for a request.

    Key cognitive & systems design ("Thinking Fast and Slow"):
      1. **Direct / non-thinking or immediate `</think>` close:** Route straight to
         System-1 `fast` (`<40L` Routed-MoE skip CUDA graph), avoiding `1.79x` `T=3` waste.
      2. **Low Pass-0 uncertainty / low learned `loop_demand_score`:** Run `<think>` in
         `normal` (`40L`, `T=1`) and emit the post-`</think>` answer in `fast` (`<40L`).
      3. **High-leverage reasoning / planning / code repair:** Start `<think>` in System-2
         `slow` (`72L`, `T=3`) for up to `slow_think_window` tokens (covering 100% of
         structured agentic/tool/bug-fix reasoning where `T=3` compresses CoT by `-46%..-49%`
         and lifts LCB accuracy!). If an Olympiad tail runs past `slow_think_window`,
         seamlessly downshift the verification tail to `normal` (`40L`, `1.8x` faster!),
         and ALWAYS emit the post-`</think>` final answer/code in `fast` (`<40L` or `40L`)!
    """
    ans_gear = "fast" if use_fast_answer_gear else "normal"
    eff = (reasoning_effort or "").strip().lower()

    if (not enable_thinking) or eff == "off":
        return FastSlowPlan("fast", 0, "fast", ans_gear, "direct_non_thinking_fast")

    if first_post_think_token_id is not None and int(first_post_think_token_id) == int(think_end_token_id):
        return FastSlowPlan("fast", 0, "fast", ans_gear, "immediate_think_close_fast")

    if eff == "low":
        return FastSlowPlan("normal", 0, "normal", ans_gear, "low_effort_t1_fast_ans")

    if pass0_entropy_nats is not None and float(pass0_entropy_nats) < float(entropy_fast_thresh):
        if loop_demand_score is None or float(loop_demand_score) < float(loop_demand_thresh):
            return FastSlowPlan("normal", 0, "normal", ans_gear, "low_entropy_t1_fast_ans")

    if loop_demand_score is not None and float(loop_demand_score) < float(loop_demand_thresh):
        return FastSlowPlan("normal", 0, "normal", ans_gear, "low_loop_demand_t1_fast_ans")

    return FastSlowPlan(
        think_gear="slow",
        slow_think_budget=int(slow_think_window),
        tail_gear="normal",
        answer_gear=ans_gear,
        reason="system2_slow_framing_then_fast_emit",
    )


# ==============================================================================
# Unified PyTorch Training Wrapper (`FastSlowQwen4TrainerModel`)
# ==============================================================================


@dataclass
class FastSlowStepOutput:
    hidden_states: torch.Tensor          # [B, S, 2048] post-mixer hidden states
    routed_active_think: torch.Tensor    # scalar mean routed-MoE active rate in `<think>`
    routed_active_answer: torch.Tensor   # scalar mean routed-MoE active rate outside `<think>`
    routed_active_overall: torch.Tensor  # scalar overall routed-MoE active rate across L12..38
    loop_prob: torch.Tensor              # [B, S] predicted System-2 loop probability
    loop_logit: torch.Tensor             # [B, S] bounded loop logit
    pred_gain: torch.Tensor              # [B, S] predicted NLL gain `NLL_T1 - NLL_T3`
    layer_active_means: Dict[str, float] = field(default_factory=dict)


class FastSlowQwen4ForTraining(nn.Module):
    """Wraps `LoopedQwen4Exp` (`L12..L39` + `v2.2` zero-LoRA bridge) with System-1
    `BoundedCausalRouter` + `SkipGatedCompensator` (`L12..L38`) and System-2
    `FastSlowLoopController`.
    """

    def __init__(self, loop_model: nn.Module, cfg: FastSlowConfig) -> None:
        super().__init__()
        self.loop_model = loop_model
        self.cfg = cfg

        # Freeze 100% of base Qwen4 weights AND the v2.2 zero-LoRA recurrent bridge
        for p in self.loop_model.parameters():
            p.requires_grad_(False)

        text_layers = self.loop_model.text_model.layers
        dev = next(text_layers[cfg.skip_start].parameters()).device
        sdim = int(cfg.hc_count * cfg.hidden_size)

        self.static_drop_set = set(int(x) for x in cfg.fast_gear_dropped_routed)
        self.routed_routers = nn.ModuleDict()
        self.compensators = nn.ModuleDict()
        for lid in range(cfg.skip_start, min(cfg.skip_end, len(text_layers))):
            if text_layers[lid] is None:
                continue
            k = str(lid)
            if cfg.mode == "dynamic_fast_slow":
                self.routed_routers[k] = BoundedCausalRouter(
                    sdim,
                    hc_count=cfg.hc_count,
                    bottleneck=cfg.router_hidden,
                    init_bias=cfg.router_init_bias,
                    logit_cap=cfg.logit_cap,
                    device=dev,
                )
            if cfg.comp_rank > 0 and (cfg.mode != "static_fast_gear" or lid in self.static_drop_set):
                self.compensators[k] = SkipGatedCompensator(
                    cfg.hidden_size,
                    rank=cfg.comp_rank,
                    alpha=cfg.comp_alpha,
                    device=dev,
                )

        self.loop_controller = FastSlowLoopController(
            sdim,
            hc_count=cfg.hc_count,
            hidden_dim=cfg.loop_ctrl_hidden,
            logit_cap=cfg.logit_cap,
            device=dev,
        )

    def router_parameters(self) -> List[nn.Parameter]:
        return list(self.routed_routers.parameters()) + list(self.loop_controller.parameters())

    def compensator_parameters(self) -> List[nn.Parameter]:
        return list(self.compensators.parameters())

    def _run_layer_fast_slow(
        self,
        lid: int,
        stream_h: torch.Tensor,
        pos_emb: Tuple[torch.Tensor, torch.Tensor],
        *,
        use_skip: bool,
        tau: float,
        hard_ste: bool,
        hard_eval: bool,
        doc_ids: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        import contextlib
        from looped_qwen_next.h200_kernels import patched_qwen4_attention_forward
        from looped_qwen_next.model import _gdn_forward_varlen_safe

        layer = self.loop_model.text_model.layers[lid]
        k = str(lid)

        ctx_dev = torch.cuda.device(stream_h.device) if stream_h.is_cuda else contextlib.nullcontext()
        with ctx_dev:
            # 1. Attention / GDN: ALWAYS 100% ACTIVE (zero state or KV-cache corruption!)
            mixed_a, hyper_in, inj_a = layer.attn_hyper_connection(stream_h)
            if layer.layer_type == "linear_attention":
                attn_out = _gdn_forward_varlen_safe(
                    layer.linear_attn, mixed_a, cu_seqlens=cu_seqlens, conv_mask=None
                )
            else:
                attn_out, _ = patched_qwen4_attention_forward(
                    layer.self_attn, mixed_a, pos_emb, doc_ids=doc_ids
                )
            stream_h = hyper_in + (attn_out.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)

            # 2. MoE MLP: System-1 Routed-MoE Gating + SkipGatedCompensator
            g_routed: Optional[torch.Tensor] = None
            comp = self.compensators[k] if k in self.compensators else None
            if use_skip:
                if self.cfg.mode == "static_fast_gear":
                    if lid in self.static_drop_set:
                        g_routed = torch.zeros(
                            (stream_h.shape[0], stream_h.shape[1]),
                            dtype=torch.float32,
                            device=stream_h.device,
                        )
                elif k in self.routed_routers:
                    g_routed, _ = self.routed_routers[k](
                        stream_h, tau=tau, hard_ste=hard_ste, hard_eval=hard_eval
                    )

            mixed_m, hyper_in2, inj_m = layer.mlp_hyper_connection(stream_h)
            mlp_out = apply_fast_slow_moe_block(
                layer.mlp,
                mixed_m,
                g_routed,
                comp,
                hard_eval=(hard_eval or self.cfg.mode == "static_fast_gear"),
            )
            stream_h = hyper_in2 + (mlp_out.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
            return stream_h, g_routed

    @torch.no_grad()
    def forward_oracle_t1_t3(
        self,
        anchor_h: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        doc_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass oracle returning `(h_t1 [B,S,2048], h_t3 [B,S,2048], core_s0 [B,S,8192])`."""
        self.loop_model.eval()
        pos_emb = self.loop_model._compute_position_embeddings(anchor_h[..., :1], position_ids)
        n_layers = int(self.loop_model.config.num_hidden_layers)
        cs, ce = self.cfg.core_start, self.cfg.core_end

        # Pass 0 Core (`L12..L27`)
        h = anchor_h
        p0_taps: Dict[int, torch.Tensor] = {}
        mixer_set = set(self.loop_model.loop_cfg.mixer_layers)
        is_core_exit = self.loop_model.loop_cfg.mixer_source == "core_exit"
        for lid in range(cs, ce):
            if not is_core_exit and lid in mixer_set:
                p0_taps[lid] = h
            h = self.loop_model._run_single_layer(
                self.loop_model.text_model.layers[lid], h, pos_emb, doc_ids=doc_ids, cu_seqlens=cu_seqlens
            )
        s_0 = h

        # T=1 Coda (`L28..L39`)
        ht1 = s_0
        for lid in range(ce, n_layers):
            ht1 = self.loop_model._run_single_layer(
                self.loop_model.text_model.layers[lid], ht1, pos_emb, doc_ids=doc_ids, cu_seqlens=cu_seqlens
            )
        h_t1 = self.loop_model.text_model.hyper_connection_mixer(ht1)

        # Extra Passes `p = 1, 2` (`T = 3`, using v2.2 zero-LoRA workspace_entry + cross_pass_mixers)
        s_prev = s_0
        prev_taps = p0_taps
        T = 3
        for p in range(1, T):
            p_eff, r_eff = self.loop_model.loop_cfg.pass_indices(p, T)
            h_cur = self.loop_model.workspace_entry(anchor_h, s_prev, p_eff, r_eff)
            next_taps: Dict[int, torch.Tensor] = {}
            for lid in range(cs, ce):
                if lid in mixer_set:
                    m_ref = s_prev if is_core_exit else prev_taps[lid]
                    if not is_core_exit and p < T - 1:
                        next_taps[lid] = h_cur
                    h_cur = self.loop_model.cross_pass_mixers[str(lid)](h_cur, m_ref, p_eff, r_eff)
                h_cur = self.loop_model._run_single_layer(
                    self.loop_model.text_model.layers[lid], h_cur, pos_emb, doc_ids=doc_ids, cu_seqlens=cu_seqlens
                )
            prev_taps = next_taps
            s_prev = h_cur

        ht3 = s_prev
        for lid in range(ce, n_layers):
            ht3 = self.loop_model._run_single_layer(
                self.loop_model.text_model.layers[lid], ht3, pos_emb, doc_ids=doc_ids, cu_seqlens=cu_seqlens
            )
        h_t3 = self.loop_model.text_model.hyper_connection_mixer(ht3)
        return h_t1, h_t3, s_0

    def forward_from_b12_anchor(
        self,
        anchor_h: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        think_mask: Optional[torch.Tensor] = None,
        sup_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        use_skip: bool = True,
        tau: float = 0.7,
        hard_ste: bool = True,
        hard_eval: bool = False,
        oracle_core_s0: Optional[torch.Tensor] = None,
    ) -> FastSlowStepOutput:
        pos_emb = self.loop_model._compute_position_embeddings(anchor_h[..., :1], position_ids)
        n_layers = int(self.loop_model.config.num_hidden_layers)
        use_ckpt = bool(self.training and self.cfg.grad_checkpoint)

        bsz, slen, _ = anchor_h.shape
        dev = anchor_h.device
        valid_f = sup_mask.float() if sup_mask is not None else torch.ones((bsz, slen), device=dev)
        think_f = (think_mask.float() * valid_f) if think_mask is not None else (0.5 * valid_f)
        ans_f = ((~think_mask).float() * valid_f) if think_mask is not None else (0.5 * valid_f)
        den_all = valid_f.sum().clamp_min(1.0)
        den_th = think_f.sum().clamp_min(1.0)
        den_ans = ans_f.sum().clamp_min(1.0)

        sum_all = anchor_h.new_zeros((), dtype=torch.float32)
        sum_th = anchor_h.new_zeros((), dtype=torch.float32)
        sum_ans = anchor_h.new_zeros((), dtype=torch.float32)
        n_routed_layers = 0
        layer_means: Dict[str, float] = {}

        h = anchor_h
        core_s0_fast: Optional[torch.Tensor] = None

        for lid in range(self.cfg.core_start, n_layers):
            if use_ckpt:
                def _fn(h_in: torch.Tensor, _lid: int = lid):
                    ho, gr = self._run_layer_fast_slow(
                        _lid,
                        h_in,
                        pos_emb,
                        use_skip=use_skip,
                        tau=tau,
                        hard_ste=hard_ste,
                        hard_eval=hard_eval,
                        doc_ids=doc_ids,
                        cu_seqlens=cu_seqlens,
                    )
                    if gr is None:
                        if self.cfg.mode == "static_fast_gear" and self.cfg.skip_start <= _lid < self.cfg.skip_end:
                            o1 = h_in.new_tensor(1.0, dtype=torch.float32)
                            return ho, o1, o1, o1
                        z = h_in.new_tensor(-1.0, dtype=torch.float32)
                        return ho, z, z, z
                    m_all = (gr * valid_f).sum() / den_all
                    m_th = (gr * think_f).sum() / den_th
                    m_an = (gr * ans_f).sum() / den_ans
                    return ho, m_all, m_th, m_an

                h, m_all, m_th, m_an = grad_checkpoint(_fn, h, use_reentrant=False)
                has_g = float(m_all.detach().item()) >= -0.5
            else:
                h, gr = self._run_layer_fast_slow(
                    lid,
                    h,
                    pos_emb,
                    use_skip=use_skip,
                    tau=tau,
                    hard_ste=hard_ste,
                    hard_eval=hard_eval,
                    doc_ids=doc_ids,
                    cu_seqlens=cu_seqlens,
                )
                has_g = gr is not None
                if has_g:
                    m_all = (gr * valid_f).sum() / den_all
                    m_th = (gr * think_f).sum() / den_th
                    m_an = (gr * ans_f).sum() / den_ans
                elif self.cfg.mode == "static_fast_gear" and self.cfg.skip_start <= lid < self.cfg.skip_end:
                    has_g = True
                    m_all = anchor_h.new_tensor(1.0, dtype=torch.float32)
                    m_th = m_all
                    m_an = m_all

            if lid == self.cfg.core_end - 1:
                core_s0_fast = h

            if has_g:
                sum_all = sum_all + m_all
                sum_th = sum_th + m_th
                sum_ans = sum_ans + m_an
                n_routed_layers += 1
                layer_means[f"L{lid:02d}_routed"] = round(float(m_all.detach().item()), 4)

        last_h = self.loop_model.text_model.hyper_connection_mixer(h)
        s0_ref = oracle_core_s0 if oracle_core_s0 is not None else (core_s0_fast.detach() if core_s0_fast is not None else anchor_h.detach())
        loop_prob, loop_logit, pred_gain = self.loop_controller(anchor_h.detach(), s0_ref)

        if n_routed_layers > 0:
            act_all = sum_all / float(n_routed_layers)
            act_th = sum_th / float(n_routed_layers)
            act_an = sum_ans / float(n_routed_layers)
        else:
            act_all = anchor_h.new_tensor(1.0, dtype=torch.float32)
            act_th = act_all
            act_an = act_all

        return FastSlowStepOutput(
            hidden_states=last_h,
            routed_active_think=act_th,
            routed_active_answer=act_an,
            routed_active_overall=act_all,
            loop_prob=loop_prob,
            loop_logit=loop_logit,
            pred_gain=pred_gain,
            layer_active_means=layer_means,
        )

    def fast_slow_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.routed_routers.state_dict().items():
            sd[f"routed_routers.{k}"] = v.detach().cpu()
        for k, v in self.compensators.state_dict().items():
            sd[f"compensators.{k}"] = v.detach().cpu()
        for k, v in self.loop_controller.state_dict().items():
            sd[f"loop_controller.{k}"] = v.detach().cpu()
        return sd

    def save_sidecar(self, path: str | Path, *, step: int = 0, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.fast_slow_state_dict()
        st_torch.save_file(sd, str(ckpt_path), metadata={"format": "fast-slow-qwen4-v1"})
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        meta: Dict[str, Any] = {
            "format": "fast-slow-qwen4-v1",
            "version": 1,
            "step": int(step),
            "sha256": sha,
            "num_tensors": len(sd),
            "num_parameters": int(sum(t.numel() for t in sd.values())),
            "fast_slow_config": self.cfg.to_dict(),
        }
        if extra_meta:
            meta.update(extra_meta)
        ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return ckpt_path

    def load_sidecar(self, path: str | Path, *, verify_sha256: bool = True) -> Dict[str, Any]:
        ckpt_path = Path(path)
        meta_path = ckpt_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if verify_sha256 and meta.get("sha256"):
            sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if sha != meta["sha256"]:
                raise ValueError(f"FastSlow sidecar SHA-256 mismatch: {sha} != {meta['sha256']}")
        sd = st_torch.load_file(str(ckpt_path), device="cpu")
        dev = next(self.loop_controller.parameters()).device

        rr = {k[len("routed_routers."):]: v.to(dev) for k, v in sd.items() if k.startswith("routed_routers.")}
        cp = {k[len("compensators."):]: v.to(dev) for k, v in sd.items() if k.startswith("compensators.")}
        lc = {k[len("loop_controller."):]: v.to(dev) for k, v in sd.items() if k.startswith("loop_controller.")}
        if rr and len(self.routed_routers) > 0:
            self.routed_routers.load_state_dict(rr, strict=True)
        if cp and len(self.compensators) > 0:
            self.compensators.load_state_dict(cp, strict=True)
        if lc:
            self.loop_controller.load_state_dict(lc, strict=True)
        return meta
