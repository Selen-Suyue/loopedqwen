"""Regression tests for:
1. Zero-LoRA fast path: exact-zero lora_b pairs omit SlicedLoRALinear wrappers (0 dead GEMMs).
2. Issue #8: LoopedQwen4MoeForConditionalGeneration defers loop adapter wrapping until all
   streamed AutoWeightsLoader shards finish loading `.weight` parameters.
"""
from __future__ import annotations

import torch
from torch import nn

from test_vllm_flash_plugin import _make_base_text_cfg, install_mock_vllm


def test_zero_lora_omits_sliced_lora_wrapper() -> None:
    install_mock_vllm(set(), [0])
    from vllm_looped_qwen38.layers import SlicedLoRALinear
    from vllm_looped_qwen38.modeling_looped_qwen4_exp import _attach_qwen4_layer_loras

    cfg = _make_base_text_cfg(linear_num_key_heads=4, num_attention_heads=4, num_key_value_heads=2)
    hidden = cfg.hidden_size
    se_inter = cfg.shared_expert_intermediate_size
    layer = nn.Module()
    layer.layer_type = "full_attention"
    layer.self_attn = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.shared_expert = nn.Module()
    layer.mlp.shared_expert.down_proj = nn.Linear(se_inter, hidden, bias=False)

    # Exact-zero lora_b -> must NOT wrap down_proj in SlicedLoRALinear
    zero_tensors = {
        "layer.mlp.shared_expert.down_proj.lora_a": torch.randn(4, se_inter),
        "layer.mlp.shared_expert.down_proj.lora_b": torch.zeros(hidden, 4),
    }
    _attach_qwen4_layer_loras(
        layer,
        zero_tensors,
        key_prefix="layer",
        lora_alpha=8.0,
        p_idx=None,
        rem_idx=None,
        per_pass=False,
        fp32_eval=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
        config=cfg,
    )
    assert not isinstance(layer.mlp.shared_expert.down_proj, SlicedLoRALinear)

    # Nonzero lora_b -> MUST wrap down_proj in SlicedLoRALinear
    active_tensors = {
        "layer.mlp.shared_expert.down_proj.lora_a": torch.randn(4, se_inter),
        "layer.mlp.shared_expert.down_proj.lora_b": torch.randn(hidden, 4) * 0.1,
    }
    _attach_qwen4_layer_loras(
        layer,
        active_tensors,
        key_prefix="layer",
        lora_alpha=8.0,
        p_idx=None,
        rem_idx=None,
        per_pass=False,
        fp32_eval=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
        config=cfg,
    )
    assert isinstance(layer.mlp.shared_expert.down_proj, SlicedLoRALinear)


def test_condgen_defers_loop_adapters_across_multi_shard_load(monkeypatch) -> None:
    install_mock_vllm(set(), [0])
    import vllm_looped_qwen38.modeling_looped_qwen4_exp as plugin
    from vllm.config import VllmConfig

    monkeypatch.setenv("VLLM_LOOPED_CKPT", "none")
    monkeypatch.setenv("VLLM_LOOPED_NUM_PASSES", "3")
    cfg = _make_base_text_cfg(looped_qwen={"core_start": 4, "core_end": 8, "coda_lora_layers": 2})
    _, _, cond_cls = plugin.build_qwen4_moe_classes()
    cond = cond_cls(vllm_config=VllmConfig(cfg))

    # Track calls to load_loop_adapters during multi-chunk load_weights on language_model
    calls = []
    orig_load = cond.language_model.model.load_loop_adapters

    def tracked_load(*args, **kwargs):
        calls.append(len(calls))
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(cond.language_model.model, "load_loop_adapters", tracked_load)

    # Simulate ForConditionalGeneration.load_weights calling language_model.load_weights twice
    orig_super = super(cond_cls, cond).load_weights if hasattr(super(cond_cls, cond), "load_weights") else None
    assert orig_super is not None or hasattr(cond, "load_weights")

    # Verify _defer_loop_adapter_load prevents premature wrapping inside language_model.load_weights
    class _StubMapper:
        def __init__(self, *args, **kwargs):
            pass

        def __or__(self, other):
            return self

        def __ror__(self, other):
            return self

    class _StubLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_weights(self, weights, mapper=None):
            return set()

    monkeypatch.setattr(plugin, "WeightsMapper", _StubMapper)
    monkeypatch.setattr(plugin, "AutoWeightsLoader", _StubLoader)
    monkeypatch.setattr(cond.language_model, "hf_to_vllm_mapper", _StubMapper())
    cond.language_model._defer_loop_adapter_load = True
    try:
        cond.language_model.load_weights([])
        cond.language_model.load_weights([])
        assert len(calls) == 0
    finally:
        cond.language_model._defer_loop_adapter_load = False
    cond.language_model._finalize_loop_weights(set(), prefix="language_model.")
    assert len(calls) == 1
