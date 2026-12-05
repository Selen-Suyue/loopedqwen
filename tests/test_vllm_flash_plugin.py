"""Standalone CPU PyTorch verification for `vllm_looped_qwen38` (`qwen4_exp`).

Covers Round 1 & Round 2 adversarial invariants:
  * Single-instantiation of `LoopedQwen4ExpModel` inside both `LoopedQwen4ExpForCausalLM`
    and `LoopedQwen4ExpForConditionalGeneration` (enforced by a strict duplicate-prefix
    `static_forward_context` detector matching real vLLM).
  * Distinct `QSAIndexer(prefix=...)` per pass sharing stateless weights + shared 512
    routed experts (`mlp.experts`) with zero base-weight duplication.
  * Bidirectional `_resolve_flash_loop_config` precedence (`--hf-overrides` on outer
    multimodal `hf_cfg` AND custom `ckpt.json` layer boundaries).
  * `ple_input_ids` + `reverse_embedding(inputs_embeds)` multimodal PLE token recovery.
  * All three recurrent modes (`gated_workspace`, `anchor_reset`, `residual_refine`)
    plus VLM RPC pass-throughs (`reload_loop_adapters`, `set_loop_cd_omega`) and
    CUDA-Graph `data_ptr()` preservation across hot reloads.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import tempfile
import types
from pathlib import Path

import safetensors.torch as st_torch
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))

from vllm_looped_qwen38.layers import SlicedLoRALinear  # noqa: E402


def install_mock_vllm(static_forward_context: set[str], model_init_counter: list[int]) -> None:
    vllm = types.ModuleType("vllm")
    comp = types.ModuleType("vllm.compilation")
    decs = types.ModuleType("vllm.compilation.decorators")
    decs.support_torch_compile = lambda **_kw: (lambda cls: cls)

    cfg_mod = types.ModuleType("vllm.config")

    class VllmConfig:
        def __init__(self, hf_config, hf_text_config=None):
            text_cfg = hf_text_config if hf_text_config is not None else getattr(hf_config, "text_config", hf_config)
            self.model_config = types.SimpleNamespace(
                hf_config=hf_config,
                hf_text_config=text_cfg,
            )
            self.scheduler_config = None
            self.quant_config = None

    cfg_mod.VllmConfig = VllmConfig

    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod.get_tensor_model_parallel_world_size = lambda: 1
    dist_mod.get_pp_group = lambda: types.SimpleNamespace(
        world_size=1, is_first_rank=True, is_last_rank=True
    )

    log_mod = types.ModuleType("vllm.logger")
    log_mod.init_logger = lambda name: logging.getLogger(name)

    seq_mod = types.ModuleType("vllm.sequence")

    class IntermediateTensors(dict):
        pass

    seq_mod.IntermediateTensors = IntermediateTensors

    me_mod = types.ModuleType("vllm.model_executor")
    layers_mod = types.ModuleType("vllm.model_executor.layers")
    lp_mod = types.ModuleType("vllm.model_executor.layers.logits_processor")
    vpe_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")

    class LogitsProcessor(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.vocab_size = vocab_size

    class ParallelLMHead(nn.Linear):
        def __init__(self, vocab_size: int, hidden_size: int, quant_config=None, prefix: str = ""):
            if prefix in static_forward_context:
                raise ValueError(f"Duplicate layer name in static_forward_context: {prefix}")
            static_forward_context.add(prefix)
            super().__init__(hidden_size, vocab_size, bias=False)

        def tie_weights(self, embed_tokens: nn.Embedding):
            self.weight = embed_tokens.weight
            return self

    lp_mod.LogitsProcessor = LogitsProcessor
    vpe_mod.ParallelLMHead = ParallelLMHead

    models_mod = types.ModuleType("vllm.model_executor.models")
    reg_mod = types.ModuleType("vllm.model_executor.models.registry")
    registered = {}
    reg_mod.ModelRegistry = types.SimpleNamespace(
        register_model=lambda k, v: registered.__setitem__(k, v)
    )
    vllm.ModelRegistry = reg_mod.ModelRegistry

    utils_mod = types.ModuleType("vllm.model_executor.models.utils")

    class WeightsMapper:
        def __init__(self, orig_to_new_prefix=None):
            self.orig_to_new_prefix = orig_to_new_prefix or {}

    class AutoWeightsLoader:
        def __init__(self, model):
            self.model = model

        def load_weights(self, weights, mapper=None):
            sd = dict(self.model.named_parameters())
            loaded = set()
            for k, v in weights:
                nk = k
                if mapper is not None:
                    skip = False
                    for src, dst in mapper.orig_to_new_prefix.items():
                        if nk.startswith(src):
                            if dst is None:
                                skip = True
                            else:
                                nk = dst + nk[len(src) :]
                            break
                    if skip:
                        continue
                if nk in sd:
                    sd[nk].data.copy_(v)
                    loaded.add(nk)
            return loaded

    utils_mod.WeightsMapper = WeightsMapper
    utils_mod.AutoWeightsLoader = AutoWeightsLoader
    utils_mod.maybe_prefix = lambda p, s: f"{p}.{s}" if p else s

    q35_mod = types.ModuleType("vllm.model_executor.models.qwen3_5")
    q35_mod.Qwen3_5Model = nn.Module
    q35_mod.Qwen3_5DecoderLayer = nn.Module
    q35_mod.Qwen3_5ForCausalLMBase = nn.Module
    q35_mod.Qwen3_5ForConditionalGeneration = nn.Module

    q4_mod = types.ModuleType("vllm.model_executor.models.qwen4_exp")

    class MockQSAIndexer(nn.Module):
        def __init__(self, hidden: int, idx_dim: int, prefix: str):
            super().__init__()
            if prefix in static_forward_context:
                raise ValueError(f"Duplicate QSAIndexer prefix: {prefix}")
            static_forward_context.add(prefix)
            self.prefix = prefix
            self.index_qk_proj = nn.Linear(hidden, idx_dim, bias=False)
            self.q_layernorm = nn.LayerNorm(idx_dim // 2)
            self.k_layernorm = nn.LayerNorm(idx_dim // 2)
            self.rotary_emb = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.index_qk_proj(x)

    class MockSharedExpert(nn.Module):
        def __init__(self, hidden: int, inter: int):
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g, u = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(torch.nn.functional.silu(g) * u)

    class MockMoE(nn.Module):
        def __init__(self, hidden: int, num_experts: int, inter: int):
            super().__init__()
            self.gate = nn.Linear(hidden, num_experts, bias=False)
            self.experts = nn.Parameter(torch.randn(num_experts, hidden, hidden) * 0.02)
            self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
            self.shared_expert = MockSharedExpert(hidden, inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            probs = torch.softmax(self.gate(x.float()), dim=-1).to(x.dtype)
            routed = torch.einsum("be,ehd,bh->bd", probs, self.experts.to(x.dtype), x)
            shared = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
            return routed + shared

    class Qwen4ExpDecoderLayer(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = "", layer_idx: int = 0):
            super().__init__()
            if prefix in static_forward_context:
                raise ValueError(f"Duplicate layer name in static_forward_context: {prefix}")
            static_forward_context.add(prefix)

            cfg = vllm_config.model_config.hf_text_config
            self.layer_idx = layer_idx
            self.layer_type = cfg.layer_types[layer_idx]
            self.prefix = prefix
            h = cfg.hidden_size
            hc = cfg.hc_count
            self.attn_hyper_connection = nn.Linear(h * hc, h, bias=False)
            self.mlp_hyper_connection = nn.Linear(h * hc, h, bias=False)
            self.has_ple = (layer_idx + 1) in (cfg.ple_layer_ids or [])
            if self.has_ple:
                self.ple = nn.Embedding(cfg.vocab_size, h)

            if self.layer_type == "linear_attention":
                key_d = cfg.linear_num_key_heads * cfg.linear_key_head_dim
                val_d = cfg.linear_num_value_heads * cfg.linear_value_head_dim
                num_v = cfg.linear_num_value_heads
                la = nn.Module()
                la.prefix = f"{prefix}.linear_attn"
                la.in_proj_qkvz = nn.Linear(h, 2 * key_d + 2 * val_d, bias=False)
                la.in_proj_ba = nn.Linear(h, 2 * num_v, bias=False)
                la.out_proj = nn.Linear(val_d, h, bias=False)
                la.conv1d = nn.Linear(2 * key_d + val_d, 2 * key_d + val_d, bias=False)
                la.A_log = nn.Parameter(torch.zeros(num_v))
                la.dt_bias = nn.Parameter(torch.ones(num_v))
                la.norm = nn.LayerNorm(val_d)
                self.linear_attn = la
            else:
                q_d = cfg.num_attention_heads * cfg.head_dim * 2
                kv_d = cfg.num_key_value_heads * cfg.head_dim
                sa = nn.Module()
                sa.prefix = f"{prefix}.self_attn"
                sa.qkv_proj = nn.Linear(h, q_d + 2 * kv_d, bias=False)
                sa.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, h, bias=False)
                sa.q_norm = nn.LayerNorm(cfg.head_dim)
                sa.k_norm = nn.LayerNorm(cfg.head_dim)
                sa.rotary_emb = nn.Identity()
                sa.indexer = MockQSAIndexer(h, 16, prefix=f"{prefix}.self_attn.indexer")
                self.self_attn = sa

            self.mlp = MockMoE(h, cfg.num_experts, cfg.shared_expert_intermediate_size)

        # Intentionally uses `ple_input_ids` (matching HF Qwen4ExpTextDecoderLayer) to test HIGH-3!
        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            ple_input_ids: torch.Tensor | None = None,
        ):
            h = self.attn_hyper_connection.weight.shape[0]
            hc = hidden_states.shape[-1] // h
            if self.has_ple:
                assert ple_input_ids is not None, "PLE layer must receive non-None ple_input_ids!"
                hidden_states = hidden_states + self.ple(ple_input_ids).repeat(1, hc) * 0.01
            ax = self.attn_hyper_connection(hidden_states)
            if self.layer_type == "linear_attention":
                qkvz = self.linear_attn.in_proj_qkvz(ax)
                ba = self.linear_attn.in_proj_ba(ax)
                val_d = self.linear_attn.out_proj.in_features
                v = qkvz[..., -val_d:] * torch.sigmoid(ba.mean(dim=-1, keepdim=True))
                ao = self.linear_attn.out_proj(self.linear_attn.norm(v))
            else:
                qkv = self.self_attn.qkv_proj(ax)
                _ = self.self_attn.indexer(ax)
                qd = self.self_attn.o_proj.in_features
                ao = self.self_attn.o_proj(qkv[..., :qd])
            hidden_states = hidden_states + ao.repeat(1, hc) * 0.1
            mx = self.mlp_hyper_connection(hidden_states)
            mo = self.mlp(mx)
            return hidden_states + mo.repeat(1, hc) * 0.1

    class Qwen4ExpModel(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = ""):
            super().__init__()
            model_init_counter[0] += 1
            self.config = vllm_config.model_config.hf_text_config
            h = self.config.hidden_size
            hc = self.config.hc_count
            self.embed_tokens = nn.Embedding(self.config.vocab_size, h)
            self.layers = nn.ModuleList(
                [
                    Qwen4ExpDecoderLayer(
                        vllm_config=vllm_config,
                        prefix=f"{prefix}.layers.{i}",
                        layer_idx=i,
                    )
                    for i in range(self.config.num_hidden_layers)
                ]
            )
            self.hyper_connection_mixer = nn.Linear(h * hc, h, bias=False)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_tokens(input_ids)

        def reverse_embedding(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
            return torch.argmax(inputs_embeds @ self.embed_tokens.weight.t(), dim=-1)

        def make_empty_intermediate_tensors(self, *a, **kw):
            return {}

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, ple_input_ids=None):
            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_toks is None and inputs_embeds is not None:
                ple_toks = self.reverse_embedding(inputs_embeds)
            hs = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            if hs.shape[-1] == self.config.hidden_size:
                hs = hs.repeat(1, self.config.hc_count)
            for lyr in self.layers:
                hs = lyr(positions=positions, hidden_states=hs, ple_input_ids=ple_toks)
            return self.hyper_connection_mixer(hs)

    class Qwen4ExpForCausalLM(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = ""):
            super().__init__()
            self.config = vllm_config.model_config.hf_text_config
            self.model = q4_mod.Qwen4ExpModel(vllm_config=vllm_config, prefix=f"{prefix}.model" if prefix else "model")
            self.lm_head = ParallelLMHead(self.config.vocab_size, self.config.hidden_size, prefix=f"{prefix}.lm_head" if prefix else "lm_head")

        def make_empty_intermediate_tensors(self, *a, **kw):
            return {}

    class Qwen4ExpForConditionalGeneration(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = "model"):
            super().__init__()
            self.config = vllm_config.model_config.hf_config
            self.visual = nn.Linear(8, 8)
            with self._mark_language_model(vllm_config):
                self.language_model = q4_mod.Qwen4ExpForCausalLM(
                    vllm_config=vllm_config, prefix=f"{prefix}.language_model"
                )

        def _mark_language_model(self, _cfg):
            return contextlib.nullcontext()

    q4_mod.Qwen4ExpDecoderLayer = Qwen4ExpDecoderLayer
    q4_mod.Qwen4ExpModel = Qwen4ExpModel
    q4_mod.Qwen4ExpForCausalLM = Qwen4ExpForCausalLM
    q4_mod.Qwen4ExpForConditionalGeneration = Qwen4ExpForConditionalGeneration

    for name, mod in {
        "vllm": vllm,
        "vllm.compilation": comp,
        "vllm.compilation.decorators": decs,
        "vllm.config": cfg_mod,
        "vllm.distributed": dist_mod,
        "vllm.logger": log_mod,
        "vllm.sequence": seq_mod,
        "vllm.model_executor": me_mod,
        "vllm.model_executor.layers": layers_mod,
        "vllm.model_executor.layers.logits_processor": lp_mod,
        "vllm.model_executor.layers.vocab_parallel_embedding": vpe_mod,
        "vllm.model_executor.models": models_mod,
        "vllm.model_executor.models.registry": reg_mod,
        "vllm.model_executor.models.utils": utils_mod,
        "vllm.model_executor.models.qwen3_5": q35_mod,
        "vllm.model_executor.models.qwen4_exp": q4_mod,
    }.items():
        sys.modules[name] = mod
    models_mod.qwen4_exp = q4_mod
    models_mod.qwen3_5 = q35_mod


def _make_base_text_cfg(**overrides):
    base = dict(
        hidden_size=32,
        hc_count=4,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_hidden_layers=12,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3,
        ple_layer_ids=[2],
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=8,
        shared_expert_intermediate_size=16,
        tie_word_embeddings=False,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def test_vllm_flash_plugin_end_to_end() -> None:
    fwd_ctx: set[str] = set()
    init_count = [0]
    install_mock_vllm(fwd_ctx, init_count)

    import vllm_looped_qwen38 as plugin
    from vllm.config import VllmConfig
    from vllm_looped_qwen38.modeling_looped_qwen4_exp import (
        LoopedQwen4ExpForCausalLM,
        LoopedQwen4ExpForConditionalGeneration,
        LoopedQwen4ExpModel,
        _resolve_flash_loop_config,
    )

    plugin.register()

    # --- CRITICAL-3: Single instantiation & zero duplicate static_forward_context prefixes ---
    torch.manual_seed(7)
    text_cfg = _make_base_text_cfg(
        looped_qwen={
            "num_passes": 3,
            "core_start": 4,
            "core_end": 8,
            "coda_lora_layers": 4,
            "mixer_rank": 8,
            "entry_rank": 8,
            "lora_alpha": 16.0,
            "per_pass_conditioning": True,
            "loop_cd_omega": 0.0,
        }
    )
    fwd_ctx.clear()
    init_count[0] = 0
    causal = LoopedQwen4ExpForCausalLM(vllm_config=VllmConfig(text_cfg))
    assert init_count[0] == 1, f"Expected 1 Qwen4ExpModel init in CausalLM, got {init_count[0]}"

    fwd_ctx.clear()
    init_count[0] = 0
    outer_vlm_cfg = types.SimpleNamespace(text_config=text_cfg)
    vlm = LoopedQwen4ExpForConditionalGeneration(vllm_config=VllmConfig(outer_vlm_cfg, text_cfg))
    assert init_count[0] == 1, f"Expected 1 Qwen4ExpModel init in VLM, got {init_count[0]}"
    assert isinstance(vlm.language_model, LoopedQwen4ExpForCausalLM)

    # --- HIGH-2: Bidirectional config precedence ---
    # Direction A: --hf-overrides on outer multimodal hf_cfg only
    outer_override = types.SimpleNamespace(
        text_config=_make_base_text_cfg(num_hidden_layers=48),
        looped_qwen={"num_passes": 4},
    )
    rc_a = _resolve_flash_loop_config(VllmConfig(outer_override, outer_override.text_config))
    assert (rc_a.num_passes, rc_a.core_start, rc_a.core_end, rc_a.coda_lora_layers) == (4, 16, 32, 8)

    # Direction B: custom ckpt.json layer boundaries when hf_cfg.looped_qwen is unset
    with tempfile.TemporaryDirectory() as td:
        custom_ckpt = Path(td) / "custom.safetensors"
        custom_ckpt.write_bytes(b"")
        custom_ckpt.with_suffix(".json").write_text(
            json.dumps({"loop_config": {"core_start": 8, "core_end": 20, "coda_lora_layers": 6}})
        )
        old_env = os.environ.get("VLLM_LOOPED_CKPT")
        os.environ["VLLM_LOOPED_CKPT"] = str(custom_ckpt)
        try:
            rc_b = _resolve_flash_loop_config(VllmConfig(_make_base_text_cfg()))
            assert (rc_b.core_start, rc_b.core_end, rc_b.coda_lora_layers) == (8, 20, 6)
        finally:
            if old_env is None:
                os.environ.pop("VLLM_LOOPED_CKPT", None)
            else:
                os.environ["VLLM_LOOPED_CKPT"] = old_env

    # --- Expert sharing + distinct QSAIndexer prefixes ---
    lm: LoopedQwen4ExpModel = causal.model
    lm.eval()
    qsa_lid = 7
    base_qsa = lm.layers[qsa_lid]
    p1_qsa = lm.loop_pass_layers[0][qsa_lid - 4]
    p2_qsa = lm.loop_pass_layers[1][qsa_lid - 4]
    assert base_qsa.mlp.experts is p1_qsa.mlp.experts is p2_qsa.mlp.experts
    assert base_qsa.self_attn.indexer is not p1_qsa.self_attn.indexer
    assert len({base_qsa.self_attn.indexer.prefix, p1_qsa.self_attn.indexer.prefix, p2_qsa.self_attn.indexer.prefix}) == 3

    # --- Step-0 identity + multimodal inputs_embeds PLE recovery (HIGH-3) ---
    ids = torch.tensor([3, 7, 1, 12, 19], dtype=torch.long)
    pos = torch.arange(5, dtype=torch.long)
    lm.loop_cfg.num_passes = 1
    out_t1 = lm(ids, pos)
    lm.loop_cfg.num_passes = 3
    out_t3_zero = lm(ids, pos)
    assert torch.max(torch.abs(out_t1 - out_t3_zero)).item() == 0.0

    # Multimodal forward with input_ids=None & inputs_embeds!=None recovers PLE ids cleanly!
    mm_embeds = lm.embed_input_ids(ids)
    out_mm = lm(None, pos, inputs_embeds=mm_embeds)
    assert torch.max(torch.abs(out_mm - out_t1)).item() < 1e-5

    # --- Adapter loading across gated_workspace, anchor_reset, and residual_refine + VLM RPCs ---
    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": torch.ones(128),
        "workspace_entry.norm_a.weight": torch.ones(128),
        "workspace_entry.entry_a": torch.randn(8, 256) * 0.05,
        "workspace_entry.entry_b": torch.randn(128, 8) * 0.05,
        "workspace_entry.g_state_base": torch.full((128,), 0.2),
        "workspace_entry.g_mix_base": torch.full((128,), 0.1),
        "workspace_entry.g_state_pass": torch.randn(5, 128) * 0.05,
        "workspace_entry.g_state_rem": torch.randn(5, 128) * 0.05,
        "workspace_entry.g_mix_pass": torch.randn(5, 128) * 0.05,
        "workspace_entry.g_mix_rem": torch.randn(5, 128) * 0.05,
    }

    def add_lora(pfx: str, in_f: int, out_f: int, per_pass: bool, rank: int = 4):
        tensors[f"{pfx}.lora_a"] = torch.randn(rank, in_f) * 0.05
        tensors[f"{pfx}.lora_b"] = torch.randn(out_f, rank) * 0.05
        if per_pass:
            tensors[f"{pfx}.pass_delta"] = torch.randn(5, rank) * 0.05
            tensors[f"{pfx}.rem_delta"] = torch.randn(5, rank) * 0.05

    for i in range(4):
        mp = f"core_steps.{i}.mixer."
        tensors[f"{mp}norm.weight"] = torch.ones(128)
        tensors[f"{mp}mix_a"] = torch.randn(8, 128) * 0.05
        tensors[f"{mp}mix_b"] = torch.randn(128, 8) * 0.05
        tensors[f"{mp}gamma"] = torch.full((128,), 0.1)
        tensors[f"{mp}delta_kappa"] = torch.full((128,), 0.02)
        tensors[f"{mp}gamma_pass"] = torch.randn(5, 128) * 0.02
        tensors[f"{mp}gamma_rem"] = torch.randn(5, 128) * 0.02
        tensors[f"{mp}dkappa_pass"] = torch.randn(5, 128) * 0.02
        tensors[f"{mp}dkappa_rem"] = torch.randn(5, 128) * 0.02
        lp = f"core_steps.{i}.layer"
        if i < 3:
            add_lora(f"{lp}.linear_attn.in_proj_qkv", 32, 64, True)
            add_lora(f"{lp}.linear_attn.in_proj_z", 32, 32, True)
            add_lora(f"{lp}.linear_attn.in_proj_b", 32, 4, True)
            add_lora(f"{lp}.linear_attn.in_proj_a", 32, 4, True)
            add_lora(f"{lp}.linear_attn.out_proj", 32, 32, True)
        else:
            add_lora(f"{lp}.self_attn.q_proj", 32, 32, True)
            add_lora(f"{lp}.self_attn.k_proj", 32, 8, True)
            add_lora(f"{lp}.self_attn.v_proj", 32, 8, True)
            add_lora(f"{lp}.self_attn.o_proj", 16, 32, True)
        add_lora(f"{lp}.mlp.gate", 32, 8, True)
        add_lora(f"{lp}.mlp.shared_expert.gate_proj", 32, 16, True)
        add_lora(f"{lp}.mlp.shared_expert.up_proj", 32, 16, True)
        add_lora(f"{lp}.mlp.shared_expert.down_proj", 16, 32, True)

    for j in range(4):
        cp = f"coda.{j}"
        if j < 3:
            add_lora(f"{cp}.linear_attn.out_proj", 32, 32, False)
        else:
            add_lora(f"{cp}.self_attn.o_proj", 16, 32, False)
        add_lora(f"{cp}.mlp.gate", 32, 8, False)
        add_lora(f"{cp}.mlp.shared_expert.down_proj", 16, 32, False)

    with tempfile.TemporaryDirectory() as td:
        ckpt_file = str(Path(td) / "flash_loop.safetensors")
        st_torch.save_file(tensors, ckpt_file)
        vlm.reload_loop_adapters(ckpt_file)
        vlm.set_loop_cd_omega(0.18)
        assert abs(float(vlm.language_model.model.cd_omega_buf.item()) - 0.18) < 1e-6

        causal.reload_loop_adapters(ckpt_file)
        assert not isinstance(lm.layers[4].mlp.gate, SlicedLoRALinear)
        assert isinstance(lm.loop_pass_layers[0][0].mlp.gate, SlicedLoRALinear)
        ptr_before = lm.loop_pass_layers[0][0].mlp.gate.a_t_0.data_ptr()
        causal.reload_loop_adapters(ckpt_file)
        assert ptr_before == lm.loop_pass_layers[0][0].mlp.gate.a_t_0.data_ptr()

        # Verify anchor_reset and residual_refine checkpoints (without workspace_entry.* keys!)
        rr_tensors = {k: v for k, v in tensors.items() if not k.startswith("workspace_entry.")}
        rr_tensors["residual_gates.0"] = torch.full((128,), 0.25)
        rr_tensors["residual_gates.1"] = torch.full((128,), 0.40)
        rr_ckpt = str(Path(td) / "rr_loop.safetensors")
        st_torch.save_file(rr_tensors, rr_ckpt)

        for mode_name in ("anchor_reset", "residual_refine"):
            fwd_ctx.clear()
            m_cfg = _make_base_text_cfg(
                looped_qwen={
                    "num_passes": 3,
                    "core_start": 4,
                    "core_end": 8,
                    "coda_lora_layers": 4,
                    "mixer_rank": 8,
                    "mode": mode_name,
                }
            )
            m_causal = LoopedQwen4ExpForCausalLM(vllm_config=VllmConfig(m_cfg))
            m_causal.reload_loop_adapters(rr_ckpt)
            out_m = m_causal.model(ids, pos)
            assert torch.isfinite(out_m).all()


def test_sliced_lora_linear_fused_addmm_parity_and_ptr_invariance() -> None:
    g = torch.Generator().manual_seed(42)
    base_qkvz = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base_qkvz.weight.copy_(torch.randn((96, 64), generator=g, dtype=torch.float32).to(torch.bfloat16) * 0.1)

    slices = [
        (0, 32, torch.randn((64, 8), generator=g, dtype=torch.bfloat16) * 0.2, torch.randn((8, 32), generator=g, dtype=torch.bfloat16) * 0.2),
        (32, 64, torch.randn((64, 8), generator=g, dtype=torch.bfloat16) * 0.2, torch.randn((8, 32), generator=g, dtype=torch.bfloat16) * 0.2),
        (64, 96, torch.randn((64, 8), generator=g, dtype=torch.bfloat16) * 0.2, torch.randn((8, 32), generator=g, dtype=torch.bfloat16) * 0.2),
    ]
    fused_mod = SlicedLoRALinear(base_qkvz, slices, fp32_eval=False)
    ref_mod = SlicedLoRALinear(base_qkvz, slices, fp32_eval=True)
    assert fused_mod._has_fused
    assert "_fused_a_t" not in fused_mod.state_dict()

    for x in (
        torch.randn((11, 64), generator=g, dtype=torch.bfloat16),
        torch.randn((2, 7, 64), generator=g, dtype=torch.bfloat16),
        torch.randn((5, 128), generator=g, dtype=torch.bfloat16)[:, ::2],
        torch.empty((0, 64), dtype=torch.bfloat16),
    ):
        y_f = fused_mod(x)
        y_r = ref_mod(x)
        assert y_f.shape == y_r.shape and y_f.dtype == torch.bfloat16
        if x.numel() > 0:
            peak = float(y_r.float().abs().max().item())
            assert float((y_f.float() - y_r.float()).abs().max().item()) <= max(1e-3, 1e-2 * peak)

    # Partial slice `(0, 64)` inside `(0, 96)` (`in_proj_qkv` inside `in_proj_qkvz`) preserves `[64:96]` bitwise
    part_mod = SlicedLoRALinear(base_qkvz, slices[:2], fp32_eval=False)
    part_ref = SlicedLoRALinear(base_qkvz, slices[:2], fp32_eval=True)
    assert part_mod._has_fused
    x_p = torch.randn((9, 64), generator=g, dtype=torch.bfloat16)
    yp_f, yp_r, yp_base = part_mod(x_p), part_ref(x_p), base_qkvz(x_p)
    assert torch.equal(yp_f[:, 64:], yp_base[:, 64:])
    assert float((yp_f.float() - yp_r.float()).abs().max().item()) <= 1e-2 * float(yp_r.float().abs().max().item())

    # Pointer stability across zero_slices_ and partial/full update_slices_
    ptrs = (
        fused_mod.a_t_0.data_ptr(),
        fused_mod.b_t_0.data_ptr(),
        fused_mod._fused_a_t.data_ptr(),
        fused_mod._fused_b_t.data_ptr(),
    )
    fused_mod.zero_slices_()
    assert torch.equal(fused_mod(x_p), yp_base)
    fused_mod.update_slices_(slices[:1], allow_partial=True)
    y_one = fused_mod(x_p)
    assert torch.equal(y_one[:, 32:], yp_base[:, 32:])
    fused_mod.update_slices_(slices, allow_partial=False)
    assert (
        fused_mod.a_t_0.data_ptr(),
        fused_mod.b_t_0.data_ptr(),
        fused_mod._fused_a_t.data_ptr(),
        fused_mod._fused_b_t.data_ptr(),
    ) == ptrs

    # Adversarial checks: output_partition_sizes TP>1 inference, meta->to_empty() NaN guard, unsorted slices, rank=0, broadcast x
    class _MockTPMergedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_size = 64
            self.output_size = 192  # global TP=2 width
            self.output_partition_sizes = [32, 32, 32]  # local TP rank width = 96

        def forward(self, x):
            return base_qkvz(x)

    tp_mod = SlicedLoRALinear(_MockTPMergedLinear(), [slices[2], slices[0], slices[1]])
    assert tp_mod._has_fused and tp_mod._fused_b_t.shape == (24, 96)
    x_bcast = torch.randn((1, 64), generator=g, dtype=torch.bfloat16).expand(6, 64)
    assert float((tp_mod(x_bcast).float() - ref_mod(x_bcast.contiguous()).float()).abs().max().item()) < 2e-2
    tp_mod.update_slices_(slices, allow_partial=False)  # different order from __init__ succeeds via range lookup

    with torch.device("meta"):
        meta_b = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
        meta_s = SlicedLoRALinear(meta_b, [(0, 32, torch.empty(64, 4, dtype=torch.bfloat16), torch.empty(4, 32, dtype=torch.bfloat16))])
    meta_s.to_empty(device="cpu")
    meta_s.base.weight.data.zero_()
    assert torch.equal(meta_s(x_p), torch.zeros(9, 96, dtype=torch.bfloat16))

    r0_mod = SlicedLoRALinear(base_qkvz, [(0, 32, torch.zeros((64, 0), dtype=torch.bfloat16), torch.zeros((0, 32), dtype=torch.bfloat16))])
    assert torch.equal(r0_mod(x_p), yp_base)


def test_loop_quant_ignored_layers_propagation():
    """Extra loop-pass layers inherit pass-0 modules_to_not_convert across CausalLM & ConditionalGeneration."""
    from types import SimpleNamespace
    from vllm_looped_qwen38.layers import loop_quant_ignored_layers

    orig_list = [
        "model.language_model.layers.16.mlp.shared_expert.down_proj",
        "model.language_model.layers.17.mlp.shared_expert.down_proj",
        "layers.16.mlp.shared_expert_gate",
        "model.language_model.layers.16",
        "vision_model.encoder.layers.16.self_attn.q_proj",
    ]
    qcfg = SimpleNamespace(ignored_layers=orig_list, exclude_modules=["model.layers.16.mlp.gate"])
    vcfg = SimpleNamespace(quant_config=qcfg)

    for extra_prefix in ("model.loop_pass_a.layers.16", "language_model.loop_pass_a.layers.16"):
        with loop_quant_ignored_layers(vcfg, 16, extra_prefix):
            assert qcfg.ignored_layers is orig_list
            assert f"{extra_prefix}.mlp.shared_expert.down_proj" in orig_list
            assert f"{extra_prefix}.mlp.shared_expert_gate" in orig_list
            assert extra_prefix in orig_list
            assert f"{extra_prefix}.self_attn.q_proj" not in orig_list
            assert f"{extra_prefix}.mlp.gate" in qcfg.exclude_modules
            assert len(orig_list) == 8
        assert qcfg.ignored_layers is orig_list and len(orig_list) == 5
        assert len(qcfg.exclude_modules) == 1

    try:
        with loop_quant_ignored_layers(vcfg, 16, "language_model.loop_pass_b.layers.16"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert len(orig_list) == 5 and len(qcfg.exclude_modules) == 1


if __name__ == "__main__":
    test_vllm_flash_plugin_end_to_end()
    test_sliced_lora_linear_fused_addmm_parity_and_ptr_invariance()
    test_loop_quant_ignored_layers_propagation()
    print("PASS: vLLM PyTorch LoopedQwen4Exp (including Round 2 invariants & fused addmm LoRA)")
