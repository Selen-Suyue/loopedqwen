"""CPU-Only Unit & Mathematical Invariant Suite for Experiments A, B, C, and D.

IMPORTANT: Forces `mx.set_default_device(mx.cpu)` before any model/tensor allocation so
local Metal/GPU resources are NEVER touched.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import mlx.core as mx

mx.set_default_device(mx.cpu)

import tempfile
import unittest

import numpy as np
import safetensors.torch as st_torch
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
NEXT_SRC = Path("/Volumes/Mover/model-work/loopedqwen-next/src")
POD_NEXT_SRC = Path("/workspace/loopedqwen-next/src")

for np_cand in (POD_NEXT_SRC, NEXT_SRC):
    if np_cand.is_dir() and str(np_cand) not in sys.path:
        sys.path.insert(0, str(np_cand))
for p in (str(ROOT / "scripts"), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from qwen4_exp_mlx import Model, ModelArgs, QSACache, needs_zero_centered_norm_shift
from looped_qwen38_flash import FlashLoopConfig, LoopedQwen4Moe
from speculative import restore_cache, snapshot_cache
from qwen4_floodgates_and_router import (
    floodgates_pass0_reuse_generate,
    route_auto_probe_v1,
    route_auto_v1,
    standard_t3_generate,
)
from qwen4_quant_rescue import (
    affine_fakequant_tensor,
    apply_g2_scales_to_layer_tensors,
    compute_g2_group_scales,
    conjugate_adapter_for_g2,
    layer_expert_bits,
    simulate_full_moe_hc_block_bf16,
)
from qwen4_self_edit_study import (
    apply_six_knob_edit,
    calibrate_knob_spec,
    ensure_alesha_v3_pair,
    generate_maximin_lhs,
    paired_cluster_bootstrap,
    parse_editor_decision,
)


# ==============================================================================
# 1. Experiment D: Exact Per-Document `<think>` Dual Progressive Margin Autograd Check
# ==============================================================================


def test_exp_d_dual_progressive_margin_matches_torch_autograd():
    from looped_qwen_next.loop_math import chunked_head_ce_kl_stop, compute_detached_valid_nll

    torch.manual_seed(123)
    B, S, D, V = 1, 12, 32, 48
    h_stu = torch.randn(B, S, D, dtype=torch.float32, requires_grad=True)
    h_stu_ref = h_stu.detach().clone().requires_grad_(True)
    h_tea = torch.randn(B, S, D, dtype=torch.float32)
    h_d1 = torch.randn(B, S, D, dtype=torch.float32) + 0.15
    h_prev = torch.randn(B, S, D, dtype=torch.float32) + 0.05
    w_head = torch.randn(V, D, dtype=torch.float32)

    labels = torch.randint(0, V, (B, S), dtype=torch.long)
    labels[0, 0] = -100
    labels[0, 5] = -100
    # 3 packed docs: doc 0 (think=True), doc 1 (think=False -> MUST NOT get progressive margin!), doc 2 (think=True)
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
    think_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    ce_weights = torch.where(labels >= 0, torch.tensor(0.8), torch.tensor(0.0))

    ref_d1 = compute_detached_valid_nll(h_d1, w_head, labels, chunk_tokens=4)
    ref_prev = compute_detached_valid_nll(h_prev, w_head, labels, chunk_tokens=4)

    res = chunked_head_ce_kl_stop(
        h_stu,
        w_head,
        labels,
        h_teacher=h_tea,
        ce_mask=ce_weights,
        lam_kl=0.20,
        lam_stop=0.0,
        doc_ids=doc_ids,
        prog_think_mask=think_mask,
        ref_nll_d1=ref_d1,
        ref_nll_prev=ref_prev,
        prog_w_d1=0.50,
        prog_m_d1=2.50,
        prog_w_prev=0.25,
        prog_m_prev=1.50,
        chunk_tokens=4,
    )
    res["loss"].backward()

    # Exact PyTorch autograd reference
    logits = h_stu_ref @ w_head.t()
    logits_t = h_tea @ w_head.t()
    flat_lbl = labels.view(-1)
    valid = flat_lbl >= 0
    v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    nll_all = F.cross_entropy(logits.view(-1, V)[v_idx], flat_lbl[v_idx], reduction="none")
    nll_d1_ref = F.cross_entropy((h_d1 @ w_head.t()).view(-1, V)[v_idx], flat_lbl[v_idx], reduction="none")
    nll_pv_ref = F.cross_entropy((h_prev @ w_head.t()).view(-1, V)[v_idx], flat_lbl[v_idx], reduction="none")

    w_v = ce_weights.view(-1)[v_idx]
    ce_ref = (nll_all * w_v).sum() / w_v.sum()

    lp_s = F.log_softmax(logits.view(-1, V)[v_idx], dim=-1)
    lp_t = F.log_softmax(logits_t.view(-1, V)[v_idx], dim=-1)
    kl_ref = (lp_t.exp() * (lp_t - lp_s)).sum(dim=-1).mean()

    d_v = doc_ids.view(-1)[v_idx]
    th_v = think_mask.view(-1)[v_idx]
    prog_terms = []
    for doc_id in (0, 1, 2):
        m_doc = (d_v == doc_id) & th_v
        if m_doc.any():
            stu_doc = nll_all[m_doc].mean()
            d1_doc = nll_d1_ref[m_doc].mean()
            pv_doc = nll_pv_ref[m_doc].mean()
            prog_terms.append(0.50 * F.relu(stu_doc - d1_doc + 2.50) + 0.25 * F.relu(stu_doc - pv_doc + 1.50))
    prog_ref = sum(prog_terms) / len(prog_terms)
    loss_ref = ce_ref + 0.20 * kl_ref + prog_ref
    loss_ref.backward()

    assert float(res["prog"].item()) > 0.25, f"Vacuous progressive margin test: {res['prog']}"
    assert torch.allclose(res["prog"], prog_ref, atol=1e-5)
    assert torch.allclose(res["loss"], loss_ref, atol=1e-5)
    assert torch.allclose(h_stu.grad, h_stu_ref.grad, atol=1e-5, rtol=1e-4)


# ==============================================================================
# 2. Experiment A1 & A2: Non-Leaky Routers, `QSACache` Block Rollback, & Floodgates Exact Parity
# ==============================================================================


def test_exp_a1_routers_have_zero_dead_zones():
    for mt in (256, 2048, 4096, 4097, 6144, 8191, 8192, 16384, 32768):
        r_dir = route_auto_v1(enable_thinking=False, max_tokens=mt)
        assert r_dir.num_passes == 1 and r_dir.cd_omega == 0.0
        r_tool = route_auto_v1(enable_thinking=True, has_tools=True, max_tokens=min(mt, 8192))
        assert r_tool.num_passes == 3 and r_tool.cd_omega == 0.0
        r_think = route_auto_v1(enable_thinking=True, reasoning_effort="high", max_tokens=mt)
        assert r_think.num_passes == 3

    assert route_auto_probe_v1(first_post_think_token_id=248069, pass0_entropy_nats=1.5).num_passes == 1
    assert route_auto_probe_v1(first_post_think_token_id=100, pass0_entropy_nats=0.10).num_passes == 1
    assert route_auto_probe_v1(first_post_think_token_id=100, pass0_entropy_nats=0.75).num_passes == 3


def test_exp_a2_qsa_cache_rollback_across_ratio4_boundary():
    """Verify `[CRITICAL-3.2]`: advancing 15 -> 17 (`pooled_len` 3 -> 4), rolling back to 15,
    and advancing 15 -> 16 -> 20 through a real `Attention + QSAIndexer` (`budget=8, ratio=4`)
    produces bit-identical attention outputs, `pooled`, and `pooled_f32_t` vs clean un-speculated run!
    """
    from qwen4_exp_mlx import Attention, TextArgs

    mx.random.seed(7)
    targs = TextArgs(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    attn = Attention(targs)
    attn.train(False)
    mx.eval(attn.parameters())

    x15 = mx.random.normal((1, 15, 32))
    x_draft2 = mx.random.normal((1, 2, 32))
    x_real5 = mx.random.normal((1, 5, 32))  # crosses 16 and 20 pooled boundaries + triggers _select_mask!

    # Path A: speculate 15 -> 17, rollback to 15, commit real5 -> 20
    c_spec = QSACache(4)
    y0_a = attn(x15, cache=c_spec)
    mx.eval(y0_a)
    assert c_spec.kv.offset == 15 and c_spec.pooled_len == 3

    snap = snapshot_cache([c_spec])
    y_bad = attn(x_draft2, cache=c_spec)
    mx.eval(y_bad)
    assert c_spec.kv.offset == 17 and c_spec.pooled_len == 4

    restore_cache([c_spec], snap)
    assert c_spec.kv.offset == 15 and c_spec.pooled_len == 3

    y_a = attn(x_real5, cache=c_spec)
    mx.eval(y_a)

    # Path B: clean un-speculated 15 -> 20
    c_clean = QSACache(4)
    y0_b = attn(x15, cache=c_clean)
    y_b = attn(x_real5, cache=c_clean)
    mx.eval(y0_b, y_b)

    assert c_spec.pooled_len == c_clean.pooled_len == 5
    assert mx.allclose(y_a, y_b, atol=1e-5)
    assert mx.allclose(c_spec.pooled[:, :5, :], c_clean.pooled[:, :5, :], atol=1e-6)
    assert mx.allclose(c_spec.pooled_f32_view(5), c_clean.pooled_f32_view(5), atol=1e-6)


def test_exp_a2_floodgates_exact_token_and_logit_parity_on_cpu_looped_qwen4():
    """End-to-end CPU `LoopedQwen4Moe` (`12` layers = `3` macro-blocks of `3 GDN + 1 QSA`, `PLE @ L1`)
    verifying `floodgates_pass0_reuse_generate` (`K=2, 3`) matches `standard_t3_generate` bit-for-bit!
    """
    mx.random.seed(42)
    cfg_dict = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 128,
            "hidden_size": 32,
            "num_hidden_layers": 12,
            "full_attention_interval": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "norm_topk_prob": True,
            "hc_count": 4,
            "hc_lowrank": 8,
            "indexer_n_heads": 2,
            "indexer_head_dim": 8,
            "indexer_topk": 8,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "ple_vocab_size": 256,
            "ple_embed_dim": 16,
            "ple_conv_kernel": 2,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
        },
    }
    base = Model(ModelArgs.from_dict(cfg_dict))
    lcfg = FlashLoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        entry_rank=8,
        mixer_rank=8,
        lora_rank=4,
        lora_alpha=8.0,
        router_lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=4,
        delta_rms_match=True,
        grad_checkpoint=False,
    )
    loop_model = LoopedQwen4Moe(base, lcfg)
    # Activate non-zero gates & LoRA B so T=3 genuinely diverges from T=1 on some tokens!
    loop_model.workspace_entry.g_state_base = mx.ones_like(loop_model.workspace_entry.g_state_base) * 0.25
    loop_model.workspace_entry.g_mix_base = mx.random.normal(loop_model.workspace_entry.g_mix_base.shape) * 0.15
    for step in loop_model.core_steps:
        step.mixer.gamma = mx.random.normal(step.mixer.gamma.shape) * 0.12
        for lora in step._loras:
            lora.lora_b = mx.random.normal(lora.lora_b.shape) * 0.05
    loop_model._mark_adapters_dirty()
    loop_model.train(False)
    mx.eval(loop_model.parameters())

    prompt = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59]  # len=15 (tests 15->17 QSA boundary!)
    ref_ids, _ = standard_t3_generate(loop_model, prompt, max_tokens=14, num_passes=3)

    fg2_ids, st2, diff2 = floodgates_pass0_reuse_generate(
        loop_model, prompt, max_tokens=14, num_passes=3, num_draft=2, verify_oracle_steps=6
    )
    fg3_ids, st3, diff3 = floodgates_pass0_reuse_generate(
        loop_model, prompt, max_tokens=14, num_passes=3, num_draft=3, verify_oracle_steps=6
    )

    assert diff2 < 1e-4, f"Floodgates K=2 oracle logit drift {diff2}"
    assert diff3 < 1e-4, f"Floodgates K=3 oracle logit drift {diff3}"
    assert fg2_ids == ref_ids, f"K=2 {fg2_ids} != ref {ref_ids}"
    assert fg3_ids == ref_ids, f"K=3 {fg3_ids} != ref {ref_ids}"
    assert st2.emitted_tokens == 14 and st3.emitted_tokens == 14


# ==============================================================================
# 3. Experiment B: Scale-Matched 6-Knob Editor, Zero-Point Identity, & Cluster Bootstrap
# ==============================================================================


def _make_synthetic_v1_ckpt(tmp_path: Path) -> Path:
    ckpt = tmp_path / "synth_v1.safetensors"
    sd = {
        "workspace_entry.norm_a.weight": torch.zeros(4, 16),
        "workspace_entry.norm_s.weight": torch.zeros(4, 16),
        "workspace_entry.entry_a": torch.randn(8, 128) * 0.02,
        "workspace_entry.entry_b": torch.randn(64, 8) * 0.02,
        "workspace_entry.g_state_base": torch.randn(4, 16) * 0.016,
        "workspace_entry.g_state_pass": torch.zeros(7, 4, 16),
        "workspace_entry.g_state_rem": torch.zeros(7, 4, 16),
        "workspace_entry.g_mix_base": torch.randn(4, 16) * 0.0014,
        "workspace_entry.g_mix_pass": torch.zeros(7, 4, 16),
        "workspace_entry.g_mix_rem": torch.zeros(7, 4, 16),
    }
    for lid in (15, 19, 23, 27):
        sd[f"cross_pass_mixers.{lid}.norm.weight"] = torch.zeros(4, 16)
        sd[f"cross_pass_mixers.{lid}.mix_a"] = torch.randn(8, 64) * 0.02
        sd[f"cross_pass_mixers.{lid}.mix_b"] = torch.randn(64, 8) * 0.02
        sd[f"cross_pass_mixers.{lid}.gamma"] = torch.randn(4, 16) * 0.0006
        sd[f"cross_pass_mixers.{lid}.gamma_pass"] = torch.zeros(7, 4, 16)
        sd[f"cross_pass_mixers.{lid}.gamma_rem"] = torch.zeros(7, 4, 16)
        sd[f"cross_pass_mixers.{lid}.delta_kappa"] = torch.randn(4, 16) * 0.0004
        sd[f"cross_pass_mixers.{lid}.dkappa_pass"] = torch.zeros(7, 4, 16)
        sd[f"cross_pass_mixers.{lid}.dkappa_rem"] = torch.zeros(7, 4, 16)
    sd["layers.12.mlp.shared_expert.gate_proj.lora_a"] = torch.randn(4, 16) * 0.02
    sd["layers.12.mlp.shared_expert.gate_proj.lora_b"] = torch.zeros(32, 4)
    st_torch.save_file(sd, str(ckpt))
    ckpt.with_suffix(".json").write_text(
        '{"format": "looped-qwen4-exp-v1", "version": 1, "loop_config": {"core_start": 12, "core_end": 28, "hc_count": 4, "hidden_size": 16, "delta_rms_match": true}}'
    )
    return ckpt


def test_exp_b_six_knob_zero_identity_alesha_export_and_sidecar_guard(tmp_path: Path):
    real_ckpt = ROOT / "runs/qwen4_35b_v41/hf_release_stage/ckpt_best.safetensors"
    src_ckpt = real_ckpt if real_ckpt.is_file() else _make_synthetic_v1_ckpt(tmp_path)

    spec = calibrate_knob_spec(src_ckpt)
    out0 = tmp_path / "zero_edit.safetensors"
    rec0 = apply_six_knob_edit(src_ckpt, out0, [0.0] * 6, spec)

    sd_orig = st_torch.load_file(str(src_ckpt), device="cpu")
    sd_zero = st_torch.load_file(str(out0), device="cpu")
    assert set(sd_orig.keys()) == set(sd_zero.keys())
    for k in sd_orig:
        assert torch.equal(sd_orig[k], sd_zero[k]), f"Zero-knob drift on {k}"

    v3_path = Path(rec0["alesha_v3_ckpt"])
    assert v3_path.is_file()
    sd_v3 = st_torch.load_file(str(v3_path), device="cpu")
    assert torch.allclose(
        sd_v3["workspace_entry.norm_a.weight"],
        sd_orig["workspace_entry.norm_a.weight"].float().reshape(-1) + 1.0,
        atol=1e-6,
    )
    assert any(k.startswith("core_steps.") for k in sd_v3)

    # Pre-folded Hibana sidecar MUST be rejected
    bad_sidecar = tmp_path / "bad_sidecar.safetensors"
    st_torch.save_file({"pass.0.mixer.15.one_plus_dkappa_tanh": torch.ones(16)}, str(bad_sidecar))
    try:
        apply_six_knob_edit(bad_sidecar, tmp_path / "fail.safetensors", [0.1] * 6, spec)
        raise AssertionError("Expected ValueError on pre-folded sidecar")
    except ValueError as exc:
        assert "pre-folded sidecar" in str(exc)

    lhs = generate_maximin_lhs(n_points=6, n_dims=6)
    assert len(lhs) == 6 and all(len(r) == 6 and all(-1.0 <= v <= 1.0 for v in r) for r in lhs)

    dec_p = parse_editor_decision("<think>ok</think>\n```json\n{\"action\": \"PROPOSE\", \"theta\": [0.5, -0.2, 0, 0.3, 1.4, -2.0]}\n```")
    assert dec_p["action"] == "PROPOSE" and dec_p["theta"] == [0.5, -0.2, 0.0, 0.3, 1.0, -1.0]
    dec_w = parse_editor_decision("<think>risky</think>\n```json\n{\"action\": \"WITHDRAW\", \"rationale\": \"flat\"}\n```")
    assert dec_w["action"] == "WITHDRAW" and dec_w["theta"] is None

    boot = paired_cluster_bootstrap([1.0, 0.5, 1.0, 0.0, 1.0], [0.0, 0.5, 0.5, 0.0, 0.5])
    assert boot["mean_diff_pp"] == 40.0 and boot["cluster_wins"] == 3 and boot["cluster_losses"] == 0


# ==============================================================================
# 4. Experiment C: HC-Safe G2 Exactness (`1 + w_hf`), Norm Double-Shift Guard, & LoRA Conjugation
# ==============================================================================


def test_exp_c_hc_safe_g2_exact_fp32_invariance_and_norm_guard(tmp_path: Path):
    torch.manual_seed(99)
    N, hc, D, M, E, top_k = 24, 4, 64, 32, 6, 2
    probe_h = torch.randn(N, hc * D, dtype=torch.float32)
    w_hf_zero_centered = torch.randn(hc * D, dtype=torch.float32) * 0.15
    hc_norm_eff = w_hf_zero_centered + 1.0

    w_down = torch.randn(8, hc * D, dtype=torch.float32) * 0.1
    w_up = torch.randn(hc * D, 8, dtype=torch.float32) * 0.1
    w_inj = torch.randn(hc, hc * D, dtype=torch.float32) * 0.1
    router_w = torch.randn(E, D, dtype=torch.float32) * 0.2
    sg_w = torch.randn(1, D, dtype=torch.float32) * 0.2
    sgp = torch.randn(M, D, dtype=torch.float32) * 0.1
    sup = torch.randn(M, D, dtype=torch.float32) * 0.1
    sdp = torch.randn(D, M, dtype=torch.float32) * 0.1
    eg = torch.randn(E, M, D, dtype=torch.float32) * 0.15
    eu = torch.randn(E, M, D, dtype=torch.float32) * 0.15
    ed = torch.randn(E, D, M, dtype=torch.float32) * 0.15
    # Inject realistic channel outliers on columns 0..3 so G2 scales are non-trivial (`!= 1.0`)!
    eg[:, :, :4] *= 5.0
    eu[:, :, :4] *= 5.0

    s = compute_g2_group_scales(eg, eu, group_size=16, alpha=0.5, max_scale=2.0)
    assert float((s - 1.0).abs().max().item()) > 0.15

    scaled = apply_g2_scales_to_layer_tensors(
        s=s,
        hc_norm_eff=hc_norm_eff,
        w_down=w_down,
        w_inject=w_inj,
        router_w=router_w,
        shared_gate_w=sg_w,
        shared_gate_proj=sgp,
        shared_up_proj=sup,
        exp_gate_w=eg,
        exp_up_w=eu,
        hc_count=hc,
    )

    # Pure FP32 exact mathematical invariance test across the entire 4-stream HC + SparseMoE block!
    def _fp32_block(hn_e, wd, wi, rw, sgw, sp_g, sp_u, ex_g, ex_u):
        grouped = probe_h.view(N, hc, D)
        inv = torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        normed = (grouped * inv).view(N, hc * D) * hn_e
        mix = torch.sigmoid(F.silu(normed @ wd.t() / float(hc)) @ w_up.t())
        x_in = (mix.view(N, hc, D) * normed.view(N, hc, D)).mean(dim=1)
        inject = 2.0 * torch.sigmoid((normed @ wi.t()) / float(hc))
        probs = F.softmax(x_in @ rw.t(), dim=-1)
        top_w, top_i = torch.topk(probs, k=top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        routed = torch.zeros_like(x_in)
        for slot in range(top_k):
            idx = top_i[:, slot]
            u = F.silu(torch.bmm(ex_g[idx], x_in.unsqueeze(-1)).squeeze(-1)) * torch.bmm(ex_u[idx], x_in.unsqueeze(-1)).squeeze(-1)
            routed = routed + top_w[:, slot : slot + 1] * torch.bmm(ed[idx], u.unsqueeze(-1)).squeeze(-1)
        sh = torch.sigmoid(x_in @ sgw.t()) * ((F.silu(x_in @ sp_g.t()) * (x_in @ sp_u.t())) @ sdp.t())
        moe_out = sh + routed
        return (probe_h.view(N, hc, D) + inject.unsqueeze(-1) * moe_out.unsqueeze(1)).view(N, hc * D)

    y_orig = _fp32_block(hc_norm_eff, w_down, w_inj, router_w, sg_w, sgp, sup, eg, eu)
    y_g2 = _fp32_block(
        scaled["hc_norm_eff"],
        scaled["w_down"],
        scaled["w_inject"],
        scaled["router_w"],
        scaled["shared_gate_w"],
        scaled["shared_gate_proj"],
        scaled["shared_up_proj"],
        scaled["exp_gate_w"],
        scaled["exp_up_w"],
    )
    assert torch.allclose(y_orig, y_g2, atol=1e-5, rtol=1e-4)

    # Verify Mixed468 layer bit schedule & `hc_norm_shifted` guard
    assert layer_expert_bits(0, "mixed468", num_layers=40) == 8
    assert layer_expert_bits(11, "mixed468", num_layers=40) == 8
    assert layer_expert_bits(39, "mixed468", num_layers=40) == 8
    assert layer_expert_bits(15, "mixed468", num_layers=40) == 6
    assert layer_expert_bits(5, "mixed468", num_layers=40) == 4
    assert not needs_zero_centered_norm_shift(
        "language_model.model.layers.0.mlp_hyper_connection.hc_norm.weight",
        mx.zeros((64,)),
        norm_convention="folded",
    )

    # Verify `conjugate_adapter_for_g2` scales both `v1` and `alesha_v3` 2D/3D `lora_a` AND invalidates stale `_alesha_v3` cache!
    v1_c = _make_synthetic_v1_ckpt(tmp_path)
    v3_c = ensure_alesha_v3_pair(v1_c)
    s16 = [2.0] * 16
    conj_v3 = conjugate_adapter_for_g2(v3_c, tmp_path / "conj_v3.safetensors", {12: s16})
    orig_a = st_torch.load_file(str(v3_c), device="cpu")["core_steps.0.layer.mlp.shared_expert.gate_proj.lora_a"]
    new_a = st_torch.load_file(str(conj_v3), device="cpu")["core_steps.0.layer.mlp.shared_expert.gate_proj.lora_a"]
    assert torch.allclose(new_a.float(), orig_a.float() * 2.0, atol=1e-6)

    # Overwrite `v1_c` in-place via `conjugate_adapter_for_g2` and verify `ensure_alesha_v3_pair` regenerates `v3_c` (`[HIGH-3]`)!
    conjugate_adapter_for_g2(v1_c, v1_c, {12: [3.0] * 16})
    v3_refreshed = ensure_alesha_v3_pair(v1_c)
    ref_a = st_torch.load_file(str(v3_refreshed), device="cpu")["core_steps.0.layer.mlp.shared_expert.gate_proj.lora_a"]
    assert torch.allclose(ref_a.float(), orig_a.float() * 3.0, atol=1e-6)


def test_adversarial_regression_guards():
    """Regression tests for `[CRITICAL-1]`, `[CRITICAL-2]`, `[CRITICAL-3.2]`:
      1. Raw LCB problem statements do NOT self-collide via `build_lcb_prompt` wrapper 8-grams.
      2. `produce_fp8_anchors.compute_think_token_mask` returns all-False on `<think></think>` direct rows
         and does NOT mark the `</think>` token itself (whose target is the first answer token) as True.
      3. `curate_rows` honors `row['tokens']` and `max_row_tokens`.
    """
    from curate_qwen4_v11_rows import build_forbidden_index, curate_rows, is_contaminated

    raw_a = "Given a directed weighted graph with N vertices and M edges, compute shortest cycle length modulo 998244353."
    raw_b = "Alice and Bob play a game on a binary string S of length K by flipping adjacent unequal characters."
    eh, fg = build_forbidden_index([raw_a])
    assert is_contaminated(raw_a, eh, fg)
    assert not is_contaminated(raw_b, eh, fg)

    # Check `produce_fp8_anchors.compute_think_token_mask`
    anchor_script_dirs = [Path("/Volumes/Mover/model-work/loopedqwen-next/scripts"), Path("/workspace/loopedqwen-next/scripts")]
    for asd in anchor_script_dirs:
        if (asd / "produce_fp8_anchors.py").is_file():
            if str(asd) not in sys.path:
                sys.path.insert(0, str(asd))
            from produce_fp8_anchors import compute_think_token_mask

            # Direct row: `[user_tok, 248068 (<think>), 248069 (</think>), ans0, ans1]`, `prompt_len = 3`
            direct_ids = torch.tensor([10, 248068, 248069, 55, 56], dtype=torch.long)
            m_dir = compute_think_token_mask(direct_ids, 248068, 248069, prompt_len=3)
            assert not bool(m_dir.any().item()), f"Direct <think></think> leaked True mask: {m_dir.tolist()}"

            # Thinking row: `[10, 248068 (<think>), 30, 31, 248069 (</think>), 55]`, `prompt_len = 2`
            # Pos 1 (`<think>` -> predicts 30): True; Pos 2 (30 -> predicts 31): True; Pos 3 (31 -> predicts `</think>`): True;
            # Pos 4 (`</think>` -> predicts 55 answer!): MUST BE False!
            think_ids = torch.tensor([10, 248068, 30, 31, 248069, 55], dtype=torch.long)
            m_th = compute_think_token_mask(think_ids, 248068, 248069, prompt_len=2)
            assert m_th.tolist() == [False, True, True, True, False, False], f"Bad think mask: {m_th.tolist()}"
            break

    rows, st = curate_rows(
        [{"prompt": raw_b, "mode": "direct", "answer": "def solve(): return 1", "tokens": 999}],
        [raw_a],
        max_row_tokens=500,
    )
    assert len(rows) == 0 and st["sup_rows"] == 0


class TestZeroTrainSuite(unittest.TestCase):
    def test_1_exp_d_dual_progressive_margin(self):
        test_exp_d_dual_progressive_margin_matches_torch_autograd()

    def test_2_exp_a1_routers(self):
        test_exp_a1_routers_have_zero_dead_zones()

    def test_3_exp_a2_qsa_cache_rollback(self):
        test_exp_a2_qsa_cache_rollback_across_ratio4_boundary()

    def test_4_exp_a2_floodgates_parity(self):
        test_exp_a2_floodgates_exact_token_and_logit_parity_on_cpu_looped_qwen4()

    def test_5_exp_b_six_knob_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as td:
            test_exp_b_six_knob_zero_identity_alesha_export_and_sidecar_guard(Path(td))

    def test_6_exp_c_hc_safe_g2(self):
        with tempfile.TemporaryDirectory() as td:
            test_exp_c_hc_safe_g2_exact_fp32_invariance_and_norm_guard(Path(td))

    def test_7_adversarial_regression_guards(self):
        test_adversarial_regression_guards()


if __name__ == "__main__":
    unittest.main()
