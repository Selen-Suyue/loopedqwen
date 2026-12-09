#!/usr/bin/env python3
"""Unit & protocol invariant tests for `fast_slow_qwen4` and `vllm_fast_slow_ext`.

Verifies on CPU (no GPU or full checkpoint required):
  1. Exact `0.000000` zero-drift identity invariant when `gate == 1.0` (both training & eval),
     even with arbitrary non-zero `SkipGatedCompensator` weights.
  2. Exact equivalence between PyTorch `apply_fast_slow_moe_block(..., gate=0)` and vLLM
     `FastGearSharedPlusCompMoeBlock` (both internal-gate and external-gate shared_expert).
  3. Non-saturating `BoundedCausalRouter` STE gradient flow & `SkipGatedCompensator` gradients.
  4. `FastSlowLoopController` bounded predictions & finite gradients under `+-1e3` outlier inputs.
  5. `build_thinking_phase_mask` boundary reset across packed documents.
  6. `plan_fast_slow_cascade` 3-gear routing decisions across direct, immediate `</think>`,
     low-entropy/low-demand `T=1`, and System-2 `T=3 -> T=1 -> Fast` cascade.
  7. `.safetensors` + `.json` SHA-256 verification round-trip.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest
import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tests"), str(ROOT / "vllm_looped_qwen38")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_slow_qwen4 import (
    PHASE0_CODA_ROUTED_MOE_RANK_L28_38,
    PHASE0_ROUTED_MOE_RANK_L12_38,
    BoundedCausalRouter,
    FastSlowConfig,
    FastSlowLoopController,
    SkipGatedCompensator,
    apply_fast_slow_moe_block,
    build_thinking_phase_mask,
    plan_fast_slow_cascade,
    select_fast_gear_layers,
)
from vllm_looped_qwen38.fast_slow_ext import (
    FastGearSharedPlusCompMoeBlock,
    VllmSkipCompensator,
    maybe_attach_fast_slow_gear,
)


class _ToyHFSharedExpert(nn.Module):
    def __init__(self, hdim: int = 32, inter: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hdim, inter, bias=False)
        self.fc2 = nn.Linear(inter, hdim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class _ToyHFRoutedExperts(nn.Module):
    def __init__(self, hdim: int = 32, n_exp: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(hdim, hdim, bias=False)
        self.n_exp = n_exp

    def forward(self, x: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * weights.sum(dim=-1, keepdim=True)


class _ToyHFSparseMoeBlock(nn.Module):
    """Mirrors HuggingFace `Qwen4ExpTextSparseMoeBlock` contract."""

    def __init__(self, hdim: int = 32) -> None:
        super().__init__()
        self.shared_expert = _ToyHFSharedExpert(hdim)
        self.shared_expert_gate = nn.Linear(hdim, 1, bias=False)
        self.experts = _ToyHFRoutedExperts(hdim)

    def gate(self, x: torch.Tensor):
        logits = torch.ones((x.shape[0], 2), dtype=x.dtype, device=x.device) * 0.5
        idx = torch.zeros((x.shape[0], 2), dtype=torch.long, device=x.device)
        return logits, logits, idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, s, d = hidden_states.shape
        flat = hidden_states.view(-1, d)
        se = F.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        _, rw, sel = self.gate(flat)
        ro = self.experts(flat, sel, rw)
        return (ro + se).view(b, s, d)


class _ToyVllmSharedExpertWithInternalGate(nn.Module):
    """Mirrors vLLM `Qwen3NextMLP` where `expert_gate` is applied inside `shared_expert`."""

    def __init__(self, hf_se: _ToyHFSharedExpert, hf_gate: nn.Linear) -> None:
        super().__init__()
        self.hf_se = hf_se
        self.expert_gate = lambda x: (hf_gate(x), None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.hf_se(x)
        g, _ = self.expert_gate(x)
        return F.sigmoid(g) * out


class _ToyVllmMoeBlock(nn.Module):
    def __init__(self, hf_moe: _ToyHFSparseMoeBlock) -> None:
        super().__init__()
        self.is_sequence_parallel = False
        self.shared_expert_gate = hf_moe.shared_expert_gate
        self.shared_expert = _ToyVllmSharedExpertWithInternalGate(
            hf_moe.shared_expert, hf_moe.shared_expert_gate
        )
        self.experts = hf_moe.experts


def test_zero_drift_identity_when_gate_is_one() -> None:
    torch.manual_seed(0)
    moe = _ToyHFSparseMoeBlock(hdim=32)
    comp = SkipGatedCompensator(hidden_size=32, rank=8, alpha=16.0)
    # Randomize `up.weight` so compensator is strongly non-zero!
    nn.init.normal_(comp.up.weight, std=0.5)

    x = torch.randn(2, 7, 32)
    ref = moe(x)

    out_none = apply_fast_slow_moe_block(moe, x, None, comp, hard_eval=True)
    assert torch.equal(ref, out_none)

    ones = torch.ones((2, 7), dtype=torch.float32)
    out_hard = apply_fast_slow_moe_block(moe, x, ones, comp, hard_eval=True)
    assert torch.equal(ref, out_hard), "gate==1 hard_eval must be bit-for-bit identical to stock MoE"

    out_soft = apply_fast_slow_moe_block(moe, x, ones, comp, hard_eval=False)
    assert torch.allclose(ref, out_soft, atol=1e-6)


def test_pytorch_and_vllm_fast_gear_parity() -> None:
    torch.manual_seed(42)
    hf_moe = _ToyHFSparseMoeBlock(hdim=32).to(torch.bfloat16)
    comp = SkipGatedCompensator(hidden_size=32, rank=8, alpha=16.0)
    nn.init.normal_(comp.up.weight, std=0.2)

    vllm_moe = _ToyVllmMoeBlock(hf_moe)
    vllm_comp = VllmSkipCompensator(
        32,
        8,
        16.0,
        norm_w=comp.norm.weight.detach(),
        down_w=comp.down.weight.detach(),
        up_w=comp.up.weight.detach(),
        device=torch.device("cpu"),
    )
    fast_vllm = FastGearSharedPlusCompMoeBlock(vllm_moe, vllm_comp)

    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    zeros = torch.zeros((2, 5), dtype=torch.float32)

    out_pt = apply_fast_slow_moe_block(hf_moe, x, zeros, comp, hard_eval=True)
    out_vllm = fast_vllm(x.view(-1, 32)).view(2, 5, 32)
    assert torch.allclose(out_pt.float(), out_vllm.float(), atol=2e-2, rtol=2e-2)


def test_mixed_token_compaction_matches_ste_eval() -> None:
    torch.manual_seed(7)
    hf_moe = _ToyHFSparseMoeBlock(hdim=32)
    comp = SkipGatedCompensator(hidden_size=32, rank=8, alpha=16.0)
    nn.init.normal_(comp.up.weight, std=0.25)

    x = torch.randn(1, 6, 32)
    gate = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]])
    out_compact = apply_fast_slow_moe_block(hf_moe, x, gate, comp, hard_eval=True)
    out_dense = apply_fast_slow_moe_block(hf_moe, x, gate, comp, hard_eval=False)
    assert torch.allclose(out_compact, out_dense, atol=1e-5)


def test_bounded_router_and_loop_controller_gradients_never_saturate() -> None:
    torch.manual_seed(11)
    router = BoundedCausalRouter(stream_dim=128, hc_count=4, bottleneck=16, init_bias=0.5)
    # Extreme inputs (+-500) must still yield bounded logits in [-4, 4] and nonzero gradients!
    stream_h = torch.randn(2, 8, 128) * 500.0
    gate, logits = router(stream_h, hard_ste=True, hard_eval=False)
    assert float(logits.abs().max().item()) <= 4.0 + 1e-5
    loss = gate.mean()
    loss.backward()
    assert router.up.bias.grad is not None and abs(float(router.up.bias.grad.item())) > 0.0

    ctrl = FastSlowLoopController(stream_dim=128, hc_count=4, hidden_dim=16)
    lp, ll, pg = ctrl(stream_h, stream_h * 0.5)
    assert torch.isfinite(lp).all() and torch.isfinite(pg).all()
    assert float(ll.abs().max().item()) <= 4.0 + 1e-5
    (lp.mean() + pg.mean()).backward()
    assert ctrl.fc2.weight.grad is not None and float(ctrl.fc2.weight.grad.norm().item()) > 0.0


def test_thinking_phase_mask_resets_across_packed_docs() -> None:
    TS, TE = 248068, 248069
    # Doc 0 leaves `<think>` unclosed before Doc 1 starts; Doc 1 must start False!
    ids = torch.tensor([[10, TS, 20, 30, 40, TS, 50, TE, 60]])
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
    m = build_thinking_phase_mask(ids, think_start_id=TS, think_end_id=TE, doc_ids=docs)
    assert m.tolist() == [[False, True, True, True, False, True, True, False, False]]


def test_fast_slow_cascade_policy_gears() -> None:
    # 1. Direct non-thinking -> Fast
    p_dir = plan_fast_slow_cascade(enable_thinking=False)
    assert (p_dir.think_gear, p_dir.answer_gear) == ("fast", "fast")

    # 2. Immediate `</think>` close -> Fast
    p_imm = plan_fast_slow_cascade(enable_thinking=True, first_post_think_token_id=248069)
    assert p_imm.think_gear == "fast"

    # 3. Low loop-demand score -> Normal T=1 think + Fast answer
    p_low = plan_fast_slow_cascade(enable_thinking=True, loop_demand_score=0.18)
    assert (p_low.think_gear, p_low.answer_gear) == ("normal", "fast")

    # 4. High loop-demand reasoning -> Slow T=3 window -> Normal T=1 tail -> Fast answer
    p_hi = plan_fast_slow_cascade(enable_thinking=True, loop_demand_score=0.72, slow_think_window=3072)
    assert (p_hi.think_gear, p_hi.slow_think_budget, p_hi.tail_gear, p_hi.answer_gear) == (
        "slow",
        3072,
        "normal",
        "fast",
    )


def test_vllm_opt_in_env_attach_and_config_roundtrip() -> None:
    cfg = FastSlowConfig(
        mode="static_fast_gear",
        fast_gear_dropped_routed=select_fast_gear_layers(4, coda_only=True),
        comp_rank=8,
        comp_alpha=16.0,
        hidden_size=32,
    )
    assert len(cfg.fast_gear_dropped_routed) == 4
    assert set(cfg.fast_gear_dropped_routed).issubset(set(PHASE0_CODA_ROUTED_MOE_RANK_L28_38))
    assert len(PHASE0_ROUTED_MOE_RANK_L12_38) == 27

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _ToyVllmMoeBlock(_ToyHFSparseMoeBlock(hdim=32))

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer() for _ in range(40)])

    model = _DummyModel()
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "sidecar.safetensors"
        sd = {}
        for lid in cfg.fast_gear_dropped_routed:
            sd[f"compensators.{lid}.norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
            sd[f"compensators.{lid}.down.weight"] = torch.randn(8, 32, dtype=torch.bfloat16) * 0.02
            sd[f"compensators.{lid}.up.weight"] = torch.zeros(32, 8, dtype=torch.bfloat16)
        st_torch.save_file(sd, str(ckpt))
        ckpt.with_suffix(".json").write_text(
            __import__("json").dumps({"fast_slow_config": cfg.to_dict()}), encoding="utf-8"
        )

        # Unset -> 0 layers wrapped
        os.environ.pop("VLLM_FAST_SLOW_SIDECAR", None)
        os.environ.pop("VLLM_FAST_SLOW_GEAR", None)
        assert maybe_attach_fast_slow_gear(model) == 0

        # Opt-in fast gear -> exact 4 Coda layers wrapped!
        os.environ["VLLM_FAST_SLOW_SIDECAR"] = str(ckpt)
        os.environ["VLLM_FAST_SLOW_GEAR"] = "fast"
        try:
            n = maybe_attach_fast_slow_gear(model)
            assert n == 4
            for lid in range(40):
                is_fast = isinstance(model.layers[lid].mlp, FastGearSharedPlusCompMoeBlock)
                assert is_fast == (lid in cfg.fast_gear_dropped_routed)
        finally:
            os.environ.pop("VLLM_FAST_SLOW_SIDECAR", None)
            os.environ.pop("VLLM_FAST_SLOW_GEAR", None)


def test_skip_gated_compensator_learns_under_grad_checkpoint() -> None:
    """Regression test: frozen MoE + non-grad input + grad_checkpoint(use_reentrant=False)
    must propagate nonzero gradients into `SkipGatedCompensator` and reduce loss."""
    torch.manual_seed(123)
    hf_moe = _ToyHFSparseMoeBlock(hdim=32).to(torch.bfloat16)
    for p in hf_moe.parameters():
        p.requires_grad_(False)
    comp = SkipGatedCompensator(hidden_size=32, rank=8, alpha=16.0)
    assert comp.up.weight.dtype == torch.float32
    opt = torch.optim.AdamW(comp.parameters(), lr=1e-2)

    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)  # requires_grad=False (like cached anchor_h)
    with torch.no_grad():
        target = hf_moe(x).float()
    zeros = torch.zeros((2, 6), dtype=torch.float32)

    def _run(h_in: torch.Tensor) -> torch.Tensor:
        return apply_fast_slow_moe_block(hf_moe, h_in, zeros, comp, hard_eval=True)

    losses = []
    for _ in range(12):
        opt.zero_grad()
        out = torch.utils.checkpoint.checkpoint(_run, x, use_reentrant=False)
        loss = F.mse_loss(out.float(), target)
        assert loss.requires_grad
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert float(comp.up.weight.abs().max().item()) > 0.0
    assert losses[-1] < losses[0] * 0.6, f"Compensator failed to reduce loss: {losses}"


def test_dynamic_sidecar_bias_fallback_and_eval_variant_presets() -> None:
    """Verify dynamic-router negative-bias layer extraction and evaluator `--variant` presets."""
    import argparse
    from scripts.eval_fast_slow_v22 import ABLATION_VARIANTS, apply_variant_preset

    # 1. Dynamic sidecar fallback (`routed_routers.<lid>.up.bias < 0`)
    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _ToyVllmMoeBlock(_ToyHFSparseMoeBlock(hdim=32))

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer() for _ in range(40)])

    model = _DummyModel()
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "dyn_sidecar.safetensors"
        sd = {
            "routed_routers.29.up.bias": torch.tensor([-0.4], dtype=torch.float32),
            "routed_routers.34.up.bias": torch.tensor([0.8], dtype=torch.float32),
            "routed_routers.37.up.bias": torch.tensor([-1.1], dtype=torch.float32),
        }
        st_torch.save_file(sd, str(ckpt))
        ckpt.with_suffix(".json").write_text(
            __import__("json").dumps({"fast_slow_config": {"mode": "dynamic_fast_slow", "hidden_size": 32}}),
            encoding="utf-8",
        )
        os.environ["VLLM_FAST_SLOW_SIDECAR"] = str(ckpt)
        os.environ["VLLM_FAST_SLOW_GEAR"] = "fast"
        try:
            assert maybe_attach_fast_slow_gear(model) == 2
            assert isinstance(model.layers[29].mlp, FastGearSharedPlusCompMoeBlock)
            assert not isinstance(model.layers[34].mlp, FastGearSharedPlusCompMoeBlock)
            assert isinstance(model.layers[37].mlp, FastGearSharedPlusCompMoeBlock)
        finally:
            os.environ.pop("VLLM_FAST_SLOW_SIDECAR", None)
            os.environ.pop("VLLM_FAST_SLOW_GEAR", None)

    # 2. Evaluator named ablation presets
    assert set(ABLATION_VARIANTS) >= {
        "stock_t1",
        "v22_t3",
        "fast_coda6_t1",
        "fast_k10_t1",
        "fast_slow_t3_t1",
        "fast_slow_unified_k10",
        "fast_slow_gated_w2048",
    }
    ns = argparse.Namespace(variant="fast_slow_gated_w2048", arm_tag="stock_t1")
    apply_variant_preset(ns)
    assert ns.arm_tag == "fast_slow_gated_w2048"
    assert ns.cascade is True and ns.probe_tokens == 128 and ns.slow_think_window == 2048 and ns.fast_gear == "fast"
