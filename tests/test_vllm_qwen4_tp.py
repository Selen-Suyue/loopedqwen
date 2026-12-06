"""CPU parity checks for Qwen4 Loop adapter loading on vLLM TP ranks."""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

from test_vllm_flash_plugin import _make_base_text_cfg, install_mock_vllm


class _RowShard(nn.Linear):
    def __init__(self, full: nn.Linear, rank: int, size: int, *, reduce_results: bool):
        weight = full.weight.chunk(size, dim=1)[rank]
        super().__init__(weight.shape[1], full.out_features, bias=False)
        self.weight = nn.Parameter(weight.clone())
        self.tp_rank, self.tp_size = rank, size
        self.input_is_parallel = True
        self.input_size = full.in_features
        self.input_size_per_partition = self.in_features
        self.output_size = self.out_features
        self.reduce_results = reduce_results
        self.return_bias = True
        self.skip_bias_add = False
        self.quant_method = SimpleNamespace(apply=lambda layer, x, bias: F.linear(x, layer.weight, bias))


def _column_shard(base, groups, rank, size, *, replicas=1, kv_group_ids=(), replicated_group_ids=()):
    indices = []
    for i, group in enumerate(groups):
        repeat = replicas if i in kv_group_ids else 1
        indices.append(group if i in replicated_group_ids else group.chunk(size // repeat)[rank // repeat])
    indices = torch.cat(indices)
    shard = nn.Linear(base.in_features, indices.numel(), bias=False)
    shard.weight = nn.Parameter(base.weight[indices].clone())
    shard.tp_rank, shard.tp_size = rank, size
    shard.num_kv_head_replicas = replicas
    return shard, indices


def _groups(*widths):
    return torch.arange(sum(widths)).split(widths)


@torch.no_grad()
def _verify_adapter_shards(rank: int, size: int, init_file: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=size,
        timeout=timedelta(seconds=20),
    )
    try:
        _compare_rank_with_full_model(rank, size)
    finally:
        dist.destroy_process_group()


def _compare_rank_with_full_model(rank: int, size: int) -> None:
    install_mock_vllm(set(), [0])
    collective_calls = []

    def all_reduce(x):
        collective_calls.append(x.shape)
        dist.all_reduce(x)
        return x

    sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = all_reduce
    from vllm_looped_qwen38.modeling_looped_qwen4_exp import _attach_qwen4_layer_loras

    config = _make_base_text_cfg(linear_num_key_heads=4, num_attention_heads=4, num_key_value_heads=2)
    hidden = config.hidden_size
    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    val_dim = config.linear_num_value_heads * config.linear_value_head_dim
    nval = config.linear_num_value_heads
    q_dim = config.num_attention_heads * config.head_dim * 2
    kv_dim = config.num_key_value_heads * config.head_dim
    index_dim = 6
    shared_dim = config.shared_expert_intermediate_size
    low_rank = 3

    # Use identical full weights and nonzero adapters on all ranks.
    torch.manual_seed(4)
    x = torch.randn(3, hidden)

    for layer_type in ("linear_attention", "full_attention"):
        single, local = nn.Module(), nn.Module()
        single.layer_type = local.layer_type = layer_type
        tensors = {}
        column_checks = []
        row_checks = []

        def add_pairs(prefix, proj_names, widths, in_features):
            for name, width in zip(proj_names, widths):
                tensors[f"layer.{prefix}.{name}.lora_a"] = torch.randn(low_rank, in_features) * 0.1
                tensors[f"layer.{prefix}.{name}.lora_b"] = torch.randn(width, low_rank) * 0.1

        def add_column(tp_owner, full_owner, name, groups, **shard_layout):
            full = nn.Linear(hidden, sum(group.numel() for group in groups), bias=False)
            shard, indices = _column_shard(full, groups, rank, size, **shard_layout)
            setattr(full_owner, name, full)
            setattr(tp_owner, name, shard)
            column_checks.append((tp_owner, full_owner, name, indices))

        def add_row(tp_owner, full_owner, name, width, *, reduce_results=True):
            full = nn.Linear(width, hidden, bias=False)
            setattr(full_owner, name, full)
            setattr(tp_owner, name, _RowShard(full, rank, size, reduce_results=reduce_results))
            row_checks.append((tp_owner, full_owner, name, torch.randn(3, width), reduce_results))

        if layer_type == "linear_attention":
            local.linear_attn, single.linear_attn = nn.Module(), nn.Module()
            la, full = local.linear_attn, single.linear_attn
            add_column(la, full, "in_proj_qkvz", _groups(key_dim, key_dim, val_dim, val_dim))
            add_column(la, full, "in_proj_ba", _groups(nval, nval))
            add_row(la, full, "out_proj", val_dim)
            add_pairs("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
                      (2 * key_dim + val_dim, val_dim, nval, nval), hidden)
            add_pairs("linear_attn", ("out_proj",), (hidden,), val_dim)
        else:
            local.self_attn, single.self_attn = nn.Module(), nn.Module()
            sa, full = local.self_attn, single.self_attn
            # The fused indexer is replicated on every rank and takes no LoRA delta.
            add_column(sa, full, "qkv_proj", _groups(q_dim, kv_dim, kv_dim, index_dim),
                       replicas=max(1, size // config.num_key_value_heads),
                       kv_group_ids=(1, 2), replicated_group_ids=(3,))
            add_row(sa, full, "o_proj", q_dim // 2)
            add_pairs("self_attn", ("q_proj", "k_proj", "v_proj"), (q_dim, kv_dim, kv_dim), hidden)
            add_pairs("self_attn", ("o_proj",), (hidden,), q_dim // 2)

        for layer in (local, single):
            layer.mlp = nn.Module()
            layer.mlp.shared_expert = nn.Module()
        single.mlp.gate = nn.Linear(hidden, config.num_experts, bias=False)
        local.mlp.gate = nn.Linear(hidden, config.num_experts, bias=False)
        local.mlp.gate.weight.copy_(single.mlp.gate.weight)
        # Replicated gate may still expose the global TP metadata.
        local.mlp.gate.tp_rank, local.mlp.gate.tp_size = rank, size
        local.mlp.experts = SimpleNamespace(gate=local.mlp.gate)
        add_column(local.mlp.shared_expert, single.mlp.shared_expert, "gate_up_proj", _groups(shared_dim, shared_dim))
        add_row(local.mlp.shared_expert, single.mlp.shared_expert, "down_proj", shared_dim, reduce_results=False)
        add_pairs("mlp", ("gate",), (config.num_experts,), hidden)
        add_pairs("mlp.shared_expert", ("gate_proj", "up_proj"), (shared_dim, shared_dim), hidden)
        add_pairs("mlp.shared_expert", ("down_proj",), (hidden,), shared_dim)

        options = dict(key_prefix="layer", lora_alpha=low_rank, p_idx=None, rem_idx=None, per_pass=False,
                       fp32_eval=False, dtype=torch.float32, device=x.device, config=config)
        assert _attach_qwen4_layer_loras(local, tensors, **options) == _attach_qwen4_layer_loras(single, tensors, **options)
        assert local.mlp.experts.gate is local.mlp.gate
        torch.testing.assert_close(local.mlp.gate(x), single.mlp.gate(x))
        for tp_owner, full_owner, name, indices in column_checks:
            tp_module, full_module = getattr(tp_owner, name), getattr(full_owner, name)
            torch.testing.assert_close(tp_module(x), full_module(x)[..., indices])
        for tp_owner, full_owner, name, inp, reduce_results in row_checks:
            n_calls = len(collective_calls)
            tp_module, full_module = getattr(tp_owner, name), getattr(full_owner, name)
            out, bias = tp_module(inp.chunk(size, dim=-1)[rank].contiguous())
            assert bias is None and len(collective_calls) == n_calls + int(reduce_results)
            if not reduce_results:
                dist.all_reduce(out)  # The native MoE runner reduces this partial sum.
            torch.testing.assert_close(out, full_module(inp))

        ptr = local.mlp.shared_expert.down_proj.a_t_0.data_ptr()
        new_tensors = {name: tensor * 0.5 for name, tensor in tensors.items()}
        _attach_qwen4_layer_loras(local, new_tensors, allow_new_wrappers=False, **options)
        assert local.mlp.shared_expert.down_proj.a_t_0.data_ptr() == ptr
        _attach_qwen4_layer_loras(single, new_tensors, allow_new_wrappers=False, **options)
        torch.testing.assert_close(local.mlp.gate(x), single.mlp.gate(x))


def test_qwen4_tensor_parallel_adapters(tmp_path) -> None:
    for size in (2, 4):
        mp.spawn(_verify_adapter_shards, args=(size, str(tmp_path / f"gloo-{size}")), nprocs=size)


def test_qwen4_moe_loop_builds_pass_local_caches(monkeypatch) -> None:
    install_mock_vllm(set(), [0])
    import vllm_looped_qwen38.modeling_looped_qwen4_exp as plugin
    from vllm.config import VllmConfig

    monkeypatch.setattr(plugin, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setenv("VLLM_LOOPED_CKPT", "none")
    monkeypatch.setenv("VLLM_LOOPED_NUM_PASSES", "3")
    config = _make_base_text_cfg(looped_qwen={"core_start": 4, "core_end": 8, "coda_lora_layers": 0})
    _, causal_cls, _ = plugin.build_qwen4_moe_classes()
    model = causal_cls(vllm_config=VllmConfig(config)).model
    attention = [model.layers[7].self_attn, *(layers[3].self_attn for layers in model.loop_pass_layers)]
    assert len(attention) == 3
    assert len({layer.indexer.prefix for layer in attention}) == 3
    assert all(layer.qkv_proj is attention[0].qkv_proj for layer in attention)
    ids = torch.arange(4)
    assert model(ids, ids).shape == (4, config.hidden_size)
