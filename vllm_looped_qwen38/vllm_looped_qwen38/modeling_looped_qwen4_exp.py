"""vLLM model implementation for Looped Qwen3.8-Flash-Next (`LoopedQwen4ExpForCausalLM`
and `LoopedQwen4ExpForConditionalGeneration`).

Key invariants for `qwen4_exp` (48 layers, `hc_count=4`, 512-expert MoE, QSA + PLE):
  * **Zero 512-expert duplication & zero transient OOM:** Extra-pass `Qwen4ExpDecoderLayer`
    shells are constructed one layer at a time with immediate sharing of `mlp.experts`,
    `mlp.shared_expert_gate`, `attn_hyper_connection`, and `mlp_hyper_connection`,
    keeping `mlp` and `mlp.shared_expert` shells distinct for pass-specific LoRAs.
  * **Per-pass QSA + QSAIndexer + GDN cache isolation:** Every extra-pass QSA layer
    allocates its own `Attention(prefix=...)` AND its own `QSAIndexer(prefix=...)`
    (sharing only stateless `index_qk_proj`, `q_layernorm`, `k_layernorm`, `rotary_emb`),
    preventing pass `p >= 1` from overwriting pass `0`'s sparse-indexer cache in
    `forward_context`.
  * **PLE prelude enforcement & 4-stream HC recurrence:** Asserts all `ple_layer_ids`
    live inside `prelude` (`0..core_start-1`), tiles `embed_input_ids` / spliced
    multimodal embeddings `4x` before L0, applies ratio-preserving `LoopCD-Hidden`
    before Coda, and collapses via `self.hyper_connection_mixer` after L47.
"""
from __future__ import annotations

import gc
import inspect
import math
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, List, Optional, Tuple

import safetensors.torch as st_torch
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from .layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    _clamp_slot,
    fold_lora_pair,
    loop_quant_ignored_layers,
    rms_match,
    zero_loop_modules,
)
from .loop_guards import (
    compute_thinking_token_mask,
    outlier_guarded_loopcd_hidden,
    riccati_damp_step,
)
from .modeling_looped_qwen3_5 import (
    LoopedRuntimeConfig,
    _effective_max_slot,
    _resolve_forward_context_query_start_loc,
    check_vllm_loop_compilation_config,
    propagate_loop_pass_kv_scales,
    refresh_loop_cfg_from_ckpt_json,
    resolve_adapter_checkpoint,
    resolve_loop_config,
    sync_loop_cd_buffers,
    validate_loop_cd_buffers,
)

logger = init_logger(__name__)


def _default_qwen4_geometry_for_layers(num_layers: int) -> Tuple[int, int, int]:
    """Return ``(core_start, core_end, coda_lora_layers)`` for 40L ``Qwen4-35B-A3B``
    (`12, 28, 8`) or 48L ``Qwen3.8-Flash-Next`` (`16, 32, 8`).
    """
    n = int(num_layers)
    if n == 40:
        return (12, 28, 8)
    if n == 48:
        return (16, 32, 8)
    blocks = max(3, n // 4)
    pre_blocks = max(1, (blocks - max(1, round(blocks * 0.4))) // 2)
    core_blocks = max(1, blocks - 2 * pre_blocks)
    cs = pre_blocks * 4
    ce = min(n - 4, (pre_blocks + core_blocks) * 4)
    coda_l = max(4, ((n - ce) * 2 // 3 // 4) * 4 or min(8, n - ce))
    return (cs, ce, coda_l)


def _resolve_flash_loop_config(vllm_config: VllmConfig) -> LoopedRuntimeConfig:
    hf_text = getattr(vllm_config.model_config, "hf_text_config", None)
    num_layers = int(getattr(hf_text, "num_hidden_layers", 48) or 48)
    cs, ce, coda_l = _default_qwen4_geometry_for_layers(num_layers)
    return resolve_loop_config(
        vllm_config,
        default_core_start=cs,
        default_core_end=ce,
        default_coda_lora_layers=coda_l,
    )


def _share_qwen4_layer_base_modules(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share all frozen weight-bearing submodules from `src_layer` into `dst_layer`
    while preserving distinct stateful cache/runner owners (`linear_attn`, `self_attn`,
    `self_attn.indexer`, and `mlp.experts` `MoERunner`) and distinct `mlp` /
    `shared_expert` shells for pass-specific LoRA.
    """
    dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection

    # MoE: share 256/512 routed_experts weights without sharing the MoERunner shell
    # (so each pass keeps its own static_forward_context entry and pass-specific `gate`).
    if hasattr(src_layer.mlp, "gate"):
        dst_layer.mlp.gate = src_layer.mlp.gate
    if hasattr(src_layer.mlp, "experts"):
        src_exp = src_layer.mlp.experts
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        if dst_exp is not None and hasattr(src_exp, "routed_experts") and hasattr(dst_exp, "routed_experts"):
            dst_exp.routed_experts = src_exp.routed_experts
            if hasattr(dst_exp, "gate") and hasattr(dst_layer.mlp, "gate"):
                dst_exp.gate = dst_layer.mlp.gate
        else:
            dst_layer.mlp.experts = src_exp
    if hasattr(src_layer.mlp, "shared_expert_gate"):
        dst_layer.mlp.shared_expert_gate = src_layer.mlp.shared_expert_gate
    if (
        hasattr(src_layer.mlp, "shared_expert")
        and src_layer.mlp.shared_expert is not None
        and hasattr(dst_layer.mlp, "shared_expert")
        and dst_layer.mlp.shared_expert is not None
    ):
        dst_se = dst_layer.mlp.shared_expert
        src_se = src_layer.mlp.shared_expert
        for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj", "expert_gate", "act_fn"):
            if hasattr(src_se, attr):
                setattr(dst_se, attr, getattr(src_se, attr))

    if getattr(src_layer, "layer_type", "") == "linear_attention" or hasattr(src_layer, "linear_attn"):
        dst_la = dst_layer.linear_attn
        src_la = src_layer.linear_attn
        for attr in (
            "in_proj_qkvz",
            "in_proj_ba",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
            "conv1d",
            "A_log",
            "dt_bias",
            "norm",
        ):
            if hasattr(src_la, attr):
                setattr(dst_la, attr, getattr(src_la, attr))
    else:
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        for attr in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            if hasattr(src_sa, attr):
                setattr(dst_sa, attr, getattr(src_sa, attr))
        # CRITICAL: Keep `dst_sa` and `dst_sa.indexer` as distinct instances
        # (owning their own KV / raw_key / compressed_key cache prefixes in vLLM's
        # forward_context) and share ONLY weight-bearing children!
        if hasattr(src_sa, "indexer") and src_sa.indexer is not None and hasattr(dst_sa, "indexer") and dst_sa.indexer is not None:
            for i_attr in ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb"):
                if hasattr(src_sa.indexer, i_attr):
                    setattr(dst_sa.indexer, i_attr, getattr(src_sa.indexer, i_attr))


class _RowParallelLoRALinear(SlicedLoRALinear):
    """Add the local LoRA delta before vLLM's row-parallel reduction."""

    def forward(self, x: torch.Tensor):
        base = self.base
        bias = base.bias if base.tp_rank == 0 and not base.skip_bias_add else None
        # Match RowParallelLinear's GEMM on the already-sharded, unquantized input.
        out = base.quant_method.apply(base, x.reshape(-1, x.shape[-1]), bias=bias)
        out = out.reshape(*x.shape[:-1], base.output_size)
        out = self._add_lora(out, x)
        if base.reduce_results:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        if base.return_bias:
            return out, base.bias if base.skip_bias_add else None
        return out


def _shard_qwen4_lora_slices(
    base: nn.Module,
    slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    column_groups: tuple[int, ...],
    kv_groups: tuple[int, ...],
    row_parallel: bool,
) -> list[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Map checkpoint factors to the same TP partition as the base linear.

    Args:
        base: The rank-local vLLM linear.
        slices: Adapter ranges and folded factors in checkpoint order.
        column_groups: Global widths of the logical projections in a fused output.
        kv_groups: Groups whose shards repeat when TP has more ranks than KV heads.
        row_parallel: Whether the base linear shards its input features.
    """
    tp_size = getattr(base, "tp_size", 1)
    if tp_size == 1:
        return slices
    tp_rank = base.tp_rank
    if row_parallel:
        if not base.input_is_parallel:
            raise ValueError("Qwen4 Loop TP expects a rank-local input to row-parallel LoRA")
        width = base.input_size_per_partition
        if any(a.shape[0] != base.input_size for _, _, a, _ in slices):
            raise ValueError("Qwen4 Loop row-parallel LoRA does not match the global input size")
        return [(start, end, a.narrow(0, tp_rank * width, width), b) for start, end, a, b in slices]

    if getattr(base, "gather_output", False):
        raise ValueError("Qwen4 Loop TP expects rank-local output from column-parallel LoRA")

    # QKVZ checkpoints store Q/K/V together, but vLLM shards each head group
    # independently. Fused QSA may also append a replicated, unadapted indexer.
    groups = []
    global_start = local_start = 0
    replicas = getattr(base, "num_kv_head_replicas", 1)
    for i, full_width in enumerate(column_groups or (base.output_size,)):
        repeats = replicas if i in kv_groups else 1
        local_width, remainder = divmod(full_width, tp_size // repeats)
        if remainder:
            raise ValueError(f"Qwen4 Loop LoRA group of width {full_width} cannot be sharded over TP={tp_size}")
        groups.append((global_start, global_start + full_width, local_start, local_width, tp_rank // repeats))
        global_start += full_width
        local_start += local_width

    local_slices = []
    for start, end, a, b in slices:
        covered = [group for group in groups if start <= group[0] and group[1] <= end]
        if not covered or covered[0][0] != start or covered[-1][1] != end or b.shape[1] != end - start:
            raise ValueError(f"Qwen4 Loop LoRA range {(start, end)} must cover whole projection groups")
        segments = [
            b.narrow(1, offset - start + rank * width, width)
            for offset, _, _, width, rank in covered
        ]
        local_end = covered[-1][2] + covered[-1][3]
        local_slices.append((covered[0][2], local_end, a, torch.cat(segments, dim=1)))
    return local_slices


def _plan_qwen4_layer_loras(
    layer: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: Optional[int] = None,
    allow_new_wrappers: bool = True,
) -> Tuple[int, List[Callable[[], None]]]:
    n_attached = 0
    commits: List[Callable[[], None]] = []

    def _fold(projection: str):
        return fold_lora_pair(
            tensors, f"{key_prefix}.{projection}", lora_alpha=lora_alpha,
            p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        )

    def _stage(
        owner: nn.Module,
        attr: str,
        slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        column_groups: tuple[int, ...] = (),
        kv_groups: tuple[int, ...] = (),
        row_parallel: bool = False,
        replicated: bool = False,
    ) -> bool:
        mod = getattr(owner, attr)
        base = mod.base if isinstance(mod, SlicedLoRALinear) else mod
        if not replicated:
            slices = _shard_qwen4_lora_slices(
                base, slices, column_groups=column_groups, kv_groups=kv_groups, row_parallel=row_parallel,
            )
        slices = [(start, end, a.to(device=device), b.to(device=device)) for start, end, a, b in slices]
        if isinstance(mod, SlicedLoRALinear):
            mod.validate_slices(slices, allow_partial=True)
            commits.append(lambda m=mod, s=slices: m.update_slices_(s, allow_partial=True))
            nonlocal n_attached
            n_attached += len(slices)
            return True
        # Zero-LoRA fast path (e.g. Phase-A pure-recurrence checkpoints): when every folded
        # LoRA B matrix is exact zero (and finite), omit the identity SlicedLoRALinear wrapper
        # completely so runtime executes zero dead LoRA GEMMs and preserves bare `.weight` names.
        if all(torch.isfinite(a).all() and torch.isfinite(b).all() and int(torch.count_nonzero(b).item()) == 0 for _, _, a, b in slices):
            return False
        if not allow_new_wrappers:
            raise RuntimeError(
                "Cannot attach new SlicedLoRALinear topology during adapter hot-reload; "
                "reload requires matching or subset LoRA projections to preserve CUDA graphs."
            )
        wrapper = _RowParallelLoRALinear if row_parallel and getattr(base, "tp_size", 1) > 1 else SlicedLoRALinear
        wrapper.validate_base_slices(base, slices)
        commits.append(
            lambda o=owner, a=attr, m=base, s=slices, w=wrapper: setattr(
                o, a, w(m, s, fp32_eval=fp32_eval)
            )
        )
        n_attached += len(slices)
        return True

    hidden = int(config.hidden_size)
    if getattr(layer, "layer_type", "") == "linear_attention" or hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
        val_dim = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)
        qkv_dim = 2 * key_dim + val_dim
        num_v = int(config.linear_num_value_heads)

        pqkv = _fold("linear_attn.in_proj_qkv")
        pz = _fold("linear_attn.in_proj_z")
        if hasattr(la, "in_proj_qkvz"):
            qkvz_slices = []
            if pqkv is not None:
                qkvz_slices.append((0, qkv_dim, pqkv[0], pqkv[1]))
            if pz is not None:
                qkvz_slices.append((qkv_dim, qkv_dim + val_dim, pz[0], pz[1]))
            if qkvz_slices:
                _stage(la, "in_proj_qkvz", qkvz_slices, column_groups=(key_dim, key_dim, val_dim, val_dim))
        else:
            if pqkv is not None and hasattr(la, "in_proj_qkv"):
                _stage(la, "in_proj_qkv", [(0, qkv_dim, *pqkv)], column_groups=(key_dim, key_dim, val_dim))
            if pz is not None and hasattr(la, "in_proj_z"):
                _stage(la, "in_proj_z", [(0, val_dim, pz[0], pz[1])])

        pb = _fold("linear_attn.in_proj_b")
        pa = _fold("linear_attn.in_proj_a")
        if hasattr(la, "in_proj_ba"):
            ba_slices = []
            if pb is not None:
                ba_slices.append((0, num_v, pb[0], pb[1]))
            if pa is not None:
                ba_slices.append((num_v, 2 * num_v, pa[0], pa[1]))
            if ba_slices:
                _stage(la, "in_proj_ba", ba_slices, column_groups=(num_v, num_v))
        else:
            if pb is not None and hasattr(la, "in_proj_b"):
                _stage(la, "in_proj_b", [(0, num_v, pb[0], pb[1])])
            if pa is not None and hasattr(la, "in_proj_a"):
                _stage(la, "in_proj_a", [(0, num_v, pa[0], pa[1])])

        po = _fold("linear_attn.out_proj")
        if po is not None:
            _stage(la, "out_proj", [(0, hidden, *po)], row_parallel=True)
    else:
        sa = layer.self_attn
        q_dim = int(config.num_attention_heads) * int(config.head_dim) * 2
        kv_dim = int(config.num_key_value_heads) * int(config.head_dim)
        pq = _fold("self_attn.q_proj")
        pk = _fold("self_attn.k_proj")
        pv = _fold("self_attn.v_proj")
        if hasattr(sa, "qkv_proj"):
            qkv_slices = []
            if pq is not None:
                qkv_slices.append((0, q_dim, pq[0], pq[1]))
            if pk is not None:
                qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
            if pv is not None:
                qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
            if qkv_slices:
                _stage(sa, "qkv_proj", qkv_slices, column_groups=(q_dim, kv_dim, kv_dim), kv_groups=(1, 2))
        else:
            if pq is not None and hasattr(sa, "q_proj"):
                _stage(sa, "q_proj", [(0, q_dim, pq[0], pq[1])])
            if pk is not None and hasattr(sa, "k_proj"):
                _stage(sa, "k_proj", [(0, kv_dim, *pk)], column_groups=(kv_dim,), kv_groups=(0,))
            if pv is not None and hasattr(sa, "v_proj"):
                _stage(sa, "v_proj", [(0, kv_dim, *pv)], column_groups=(kv_dim,), kv_groups=(0,))

        po = _fold("self_attn.o_proj")
        if po is not None:
            _stage(sa, "o_proj", [(0, hidden, *po)], row_parallel=True)

    # MoE router + shared_expert LoRA
    mlp = layer.mlp
    pr = _fold("mlp.gate")
    if pr is not None and hasattr(mlp, "gate"):
        n_exp = int(config.num_experts)
        if _stage(mlp, "gate", [(0, n_exp, *pr)], replicated=True):
            # Keep MoERunner.gate pointing at the SlicedLoRALinear-wrapped `mlp.gate`!
            commits.append(
                lambda m_blk=mlp: setattr(m_blk.experts, "gate", m_blk.gate)
                if (hasattr(m_blk, "experts") and hasattr(m_blk.experts, "gate"))
                else None
            )

    if hasattr(mlp, "shared_expert") and mlp.shared_expert is not None:
        se = mlp.shared_expert
        se_inter = int(config.shared_expert_intermediate_size)
        pg = _fold("mlp.shared_expert.gate_proj")
        pu = _fold("mlp.shared_expert.up_proj")
        if hasattr(se, "gate_up_proj"):
            gu_slices = []
            if pg is not None:
                gu_slices.append((0, se_inter, pg[0], pg[1]))
            if pu is not None:
                gu_slices.append((se_inter, 2 * se_inter, pu[0], pu[1]))
            if gu_slices:
                _stage(se, "gate_up_proj", gu_slices, column_groups=(se_inter, se_inter))
        else:
            if pg is not None and hasattr(se, "gate_proj"):
                _stage(se, "gate_proj", [(0, se_inter, pg[0], pg[1])])
            if pu is not None and hasattr(se, "up_proj"):
                _stage(se, "up_proj", [(0, se_inter, pu[0], pu[1])])

        pd = _fold("mlp.shared_expert.down_proj")
        if pd is not None and hasattr(se, "down_proj"):
            _stage(se, "down_proj", [(0, hidden, *pd)], row_parallel=True)

    return n_attached, commits


def _attach_qwen4_layer_loras(
    layer: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: Optional[int] = None,
    allow_new_wrappers: bool = True,
) -> int:
    n_attached, commits = _plan_qwen4_layer_loras(
        layer,
        tensors,
        key_prefix=key_prefix,
        lora_alpha=lora_alpha,
        p_idx=p_idx,
        rem_idx=rem_idx,
        per_pass=per_pass,
        fp32_eval=fp32_eval,
        dtype=dtype,
        device=device,
        config=config,
        max_slot=max_slot,
        allow_new_wrappers=allow_new_wrappers,
    )
    for fn in commits:
        fn()
    return n_attached


def _build_qwen4_loop_classes(
    *,
    vq4_module: Any,
    base_prefix: str,
    looped_prefix: str,
):
    """Build ``(Looped*Model, Looped*ForCausalLM, Looped*ForConditionalGeneration)``
    bound dynamically onto ``vllm.model_executor.models.qwen4_moe`` (`Qwen4-35B-A3B`)
    or ``vllm.model_executor.models.qwen4_exp`` (`Qwen3.8-Flash-Next`).
    """
    BaseModelCls = getattr(vq4_module, f"{base_prefix}Model")
    DecoderLayerCls = getattr(vq4_module, f"{base_prefix}DecoderLayer")
    ForCausalLMBase = (
        getattr(vq4_module, f"{base_prefix}ForCausalLM", None)
        or getattr(vq4_module, f"{base_prefix}ForCausalLMBase", None)
    )
    if ForCausalLMBase is None:
        raise ImportError(
            f"{vq4_module.__name__} lacks {base_prefix}ForCausalLM / {base_prefix}ForCausalLMBase"
        )
    ForConditionalGenerationBase = getattr(vq4_module, f"{base_prefix}ForConditionalGeneration")

    model_cls_name = f"{looped_prefix}Model"
    causal_cls_name = f"{looped_prefix}ForCausalLM"
    cond_cls_name = f"{looped_prefix}ForConditionalGeneration"

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": -1,
            "intermediate_tensors": 0,
            "inputs_embeds": 0,
        }
    )
    class _LoopedQwen4Model(BaseModelCls):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            check_vllm_loop_compilation_config(vllm_config, model_cls_name)
            tp_size = get_tensor_model_parallel_world_size()
            if tp_size > 1 and looped_prefix != "LoopedQwen4Moe":
                raise ValueError(f"{model_cls_name} currently requires tensor_parallel_size == 1")
            if get_pp_group().world_size != 1:
                raise ValueError(f"{model_cls_name} currently requires pipeline_parallel_size == 1")
            parallel_config = getattr(vllm_config, "parallel_config", None)
            if tp_size > 1:
                if getattr(parallel_config, "enable_expert_parallel", False):
                    raise ValueError(f"{model_cls_name} tensor parallelism requires expert parallelism to be disabled")
                if getattr(parallel_config, "enable_hc_sp", False) or getattr(
                    parallel_config, "use_sequence_parallel_moe", False
                ):
                    raise ValueError(f"{model_cls_name} tensor parallelism requires HC sequence parallelism to be disabled")
            super().__init__(vllm_config=vllm_config, prefix=prefix)

            self.loop_cfg = _resolve_flash_loop_config(vllm_config)
            self._init_loop_cfg = replace(self.loop_cfg)
            T = self.loop_cfg.num_passes
            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
            ple_ids = list(getattr(self.config, "ple_layer_ids", None) or [])
            for pid in ple_ids:
                if (int(pid) - 1) < 0 or (int(pid) - 1) >= cs:
                    raise ValueError(
                        f"PLE layer {pid} (0-indexed {int(pid)-1}) must precede core_start={cs}"
                    )

            hidden = int(self.config.hidden_size)
            hc_count = int(getattr(self.config, "hc_count", 4))
            hc_hidden = hidden * hc_count
            eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

            self.loop_pass_layers = nn.ModuleList()
            self.workspace_entries = nn.ModuleList()
            self.cross_pass_mixers = nn.ModuleList()
            self.residual_gates = nn.ModuleList()
            self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "cd_thinking_buf",
                torch.tensor([1.0 if self.loop_cfg.loop_cd_thinking else 0.0], dtype=torch.float32),
                persistent=False,
            )

            layer_sig = inspect.signature(DecoderLayerCls.__init__)
            if T > 1:
                for p in range(1, T):
                    pass_tag = chr(ord("a") + p)
                    pass_layers = nn.ModuleList()
                    pass_mixers = nn.ModuleList()
                    for i in range(ce - cs):
                        lid = cs + i
                        extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                        kwargs: dict[str, Any] = {"prefix": extra_prefix}
                        if "vllm_config" in layer_sig.parameters:
                            kwargs["vllm_config"] = vllm_config
                        if "config" in layer_sig.parameters:
                            kwargs["config"] = self.config
                        if "layer_idx" in layer_sig.parameters:
                            kwargs["layer_idx"] = lid
                        if "layer_type" in layer_sig.parameters:
                            kwargs["layer_type"] = self.config.layer_types[lid]
                        if "topk_indices_buffer" in layer_sig.parameters:
                            kwargs["topk_indices_buffer"] = getattr(self, "topk_indices_buffer", None)
                        with loop_quant_ignored_layers(vllm_config, lid, extra_prefix):
                            extra_layer = DecoderLayerCls(**kwargs)
                        _share_qwen4_layer_base_modules(extra_layer, self.layers[lid])
                        pass_layers.append(extra_layer)
                        pass_mixers.append(
                            HCPreFoldedCrossPassMixer(hidden, hc_count, self.loop_cfg.mixer_rank, eps=eps)
                        )
                        gc.collect()
                    self.loop_pass_layers.append(pass_layers)
                    if self.loop_cfg.mode == "gated_workspace":
                        self.workspace_entries.append(
                            HCPreFoldedWorkspaceEntry(hidden, hc_count, self.loop_cfg.entry_rank, eps=eps)
                        )
                    elif self.loop_cfg.mode == "residual_refine":
                        gate_mod = nn.Module()
                        gate_mod.register_buffer("gate", torch.zeros(hc_hidden, dtype=torch.float32))
                        self.residual_gates.append(gate_mod)
                    self.cross_pass_mixers.append(pass_mixers)
                # Keep static_all_moe_layers in exact forward execution order when present
                comp_cfg = getattr(vllm_config, "compilation_config", None)
                moe_list = getattr(comp_cfg, "static_all_moe_layers", None)
                if isinstance(moe_list, list) and moe_list:
                    ordered_moe: list[str] = []
                    seen_moe: set[str] = set()

                    def _collect_moe(lyr: nn.Module) -> None:
                        exp = getattr(getattr(lyr, "mlp", None), "experts", None)
                        ln = getattr(exp, "layer_name", None)
                        if isinstance(ln, str) and ln in moe_list and ln not in seen_moe:
                            ordered_moe.append(ln)
                            seen_moe.add(ln)

                    for lid in range(0, ce):
                        _collect_moe(self.layers[lid])
                    for p_lyrs in self.loop_pass_layers:
                        for lyr in p_lyrs:
                            _collect_moe(lyr)
                    for lid in range(ce, len(self.layers)):
                        _collect_moe(self.layers[lid])
                    for ln in moe_list:
                        if ln not in seen_moe:
                            ordered_moe.append(ln)
                    moe_list[:] = ordered_moe
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self._loop_adapters_loaded = False
            self._loras_topology_frozen = False
            self._layer_fwd_params = set(inspect.signature(self.layers[0].forward).parameters)
            self._base_fwd_params = frozenset(inspect.signature(BaseModelCls.forward).parameters)
            self._uses_deferred_hc = "prev_block_output" in self._layer_fwd_params

        def _call_layer(
            self,
            layer: nn.Module,
            hidden_states: torch.Tensor,
            positions: torch.Tensor,
            ple_toks: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            kw: dict[str, Any] = {
                "positions": positions,
                "hidden_states": hidden_states,
            }
            if "ple_input_ids" in self._layer_fwd_params:
                kw["ple_input_ids"] = ple_toks
            elif "input_ids" in self._layer_fwd_params:
                kw["input_ids"] = ple_toks
            out = layer(**kw)
            if isinstance(out, tuple):
                if len(out) == 2 and out[1] is not None and isinstance(out[1], torch.Tensor):
                    return out[0] + out[1]
                return out[0]
            return out

        @torch.no_grad()
        def _zero_all_adapters(self) -> None:
            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
            n_coda = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
            base_lora_start = cs if self.loop_cfg.control_t1 else ce
            zero_loop_modules(
                self.workspace_entries,
                self.cross_pass_mixers,
                self.loop_pass_layers,
                self.layers[base_lora_start : ce + n_coda],
                residual_gates=self.residual_gates,
            )

        def load_loop_adapters(self, ckpt_override: Optional[str] = None) -> None:
            if self.loop_cfg.num_passes <= 1 and not self.loop_cfg.control_t1:
                return
            if self._loop_adapters_loaded and ckpt_override is None:
                return
            target_ckpt = (
                resolve_adapter_checkpoint(ckpt_override)
                if ckpt_override is not None
                else self.loop_cfg.ckpt_path
            )
            dev = self.embed_tokens.weight.device
            dtype = self.embed_tokens.weight.dtype

            if not target_ckpt:
                new_cfg = (
                    replace(
                        self._init_loop_cfg,
                        ckpt_path=None,
                        t_max=None,
                        loop_cd_omega=0.0,
                        control_t1=self.loop_cfg.control_t1,
                        num_passes=1 if self.loop_cfg.control_t1 else self._init_loop_cfg.num_passes,
                    )
                    if ckpt_override is not None
                    else self.loop_cfg
                )
                validate_loop_cd_buffers(
                    self, dev, topology_frozen=self._loras_topology_frozen, loop_cfg=new_cfg
                )
                self._zero_all_adapters()
                self.loop_cfg = new_cfg
                sync_loop_cd_buffers(
                    self, self.loop_cfg, dev, topology_frozen=self._loras_topology_frozen
                )
                logger.warning(
                    "%s running with num_passes=%d (control_t1=%s) and no VLLM_LOOPED_CKPT; "
                    "adapters remain zero-initialized (exact Stock T=1 identity).",
                    model_cls_name,
                    self.loop_cfg.num_passes,
                    self.loop_cfg.control_t1,
                )
                self._loras_topology_frozen = True
                self._loop_adapters_loaded = True
                return

            if not Path(target_ckpt).is_file():
                raise FileNotFoundError(f"Adapter checkpoint not found: {target_ckpt}")

            # Phase 1: Stage & validate metadata, checkpoint tensors, shapes, and topology
            # BEFORE zeroing or mutating any live weight, buffer, or loop_cfg field.
            staged_cfg = replace(self.loop_cfg, ckpt_path=target_ckpt)
            if ckpt_override is not None:
                refresh_loop_cfg_from_ckpt_json(staged_cfg, target_ckpt, defaults=self._init_loop_cfg)
                if self.loop_cfg.control_t1:
                    staged_cfg.control_t1 = True
                    staged_cfg.num_passes = 1
                    staged_cfg.loop_cd_omega = 0.0
            else:
                staged_cfg.t_max = self.loop_cfg.t_max

            max_slot = _effective_max_slot(staged_cfg)
            allow_new = not self._loras_topology_frozen

            tensors = st_torch.load_file(target_ckpt, device="cpu")
            T = staged_cfg.num_passes
            cs, ce = staged_cfg.core_start, staged_cfg.core_end
            total_loras = 0

            staged_we: List[Tuple[HCPreFoldedWorkspaceEntry, dict[str, torch.Tensor]]] = []
            staged_rg: List[Tuple[nn.Module, torch.Tensor]] = []
            staged_mx: List[Tuple[HCPreFoldedCrossPassMixer, dict[str, torch.Tensor]]] = []
            lora_commits: List[Callable[[], None]] = []

            rg_indices = sorted(
                int(k.split(".", 1)[1])
                for k in tensors
                if k.startswith("residual_gates.") and k.split(".", 1)[1].isdigit()
            )
            n_rg_slots = (max(rg_indices) + 1) if rg_indices else 0

            if staged_cfg.control_t1:
                # Single-pass d=1 LoRA control (40L for Qwen4-35B-A3B, 48L for Flash-Next):
                # attach Core LoRAs (p_idx=0, rem_idx=0) directly onto base core layers
                # with zero WorkspaceEntry / CrossPassMixer recurrence!
                for i in range(ce - cs):
                    n_l, commits = _plan_qwen4_layer_loras(
                        self.layers[cs + i],
                        tensors,
                        key_prefix=f"core_steps.{i}.layer",
                        lora_alpha=staged_cfg.lora_alpha,
                        p_idx=0,
                        rem_idx=0,
                        per_pass=staged_cfg.per_pass_conditioning,
                        fp32_eval=staged_cfg.fp32_lora_eval,
                        dtype=dtype,
                        device=dev,
                        config=self.config,
                        max_slot=max_slot,
                        allow_new_wrappers=allow_new,
                    )
                    total_loras += n_l
                    lora_commits.extend(commits)
            else:
                for p in range(1, T):
                    p_idx = p - 1
                    rem_idx = T - 1 - p
                    if staged_cfg.mode == "gated_workspace":
                        we = self.workspace_entries[p - 1]
                        staged_we.append(
                            (
                                we,
                                we.stage_from_ckpt(
                                    tensors,
                                    p_idx=p_idx,
                                    rem_idx=rem_idx,
                                    per_pass=staged_cfg.per_pass_conditioning,
                                    max_slot=max_slot,
                                    delta_rms_match=staged_cfg.delta_rms_match,
                                ),
                            )
                        )
                    elif staged_cfg.mode == "residual_refine":
                        gm = self.residual_gates[p - 1]
                        if n_rg_slots > 0:
                            rg_slot = _clamp_slot(p_idx, n_rg_slots, max_slot)
                            rk = f"residual_gates.{rg_slot}"
                            if rk in tensors:
                                g_val = tensors[rk].float()
                                if tuple(g_val.shape) != tuple(gm.gate.shape):
                                    raise ValueError(
                                        f"Residual gate shape mismatch for {rk}: "
                                        f"expected {tuple(gm.gate.shape)}, got {tuple(g_val.shape)}"
                                    )
                                staged_rg.append((gm, g_val))
                    for i in range(ce - cs):
                        mx_mod = self.cross_pass_mixers[p - 1][i]
                        staged_mx.append(
                            (
                                mx_mod,
                                mx_mod.stage_from_ckpt(
                                    tensors,
                                    step_idx=i,
                                    p_idx=p_idx,
                                    rem_idx=rem_idx,
                                    per_pass=staged_cfg.per_pass_conditioning,
                                    max_slot=max_slot,
                                    delta_rms_match=staged_cfg.delta_rms_match,
                                ),
                            )
                        )
                        n_l, commits = _plan_qwen4_layer_loras(
                            self.loop_pass_layers[p - 1][i],
                            tensors,
                            key_prefix=f"core_steps.{i}.layer",
                            lora_alpha=staged_cfg.lora_alpha,
                            p_idx=p_idx,
                            rem_idx=rem_idx,
                            per_pass=staged_cfg.per_pass_conditioning,
                            fp32_eval=staged_cfg.fp32_lora_eval,
                            dtype=dtype,
                            device=dev,
                            config=self.config,
                            max_slot=max_slot,
                            allow_new_wrappers=allow_new,
                        )
                        total_loras += n_l
                        lora_commits.extend(commits)

            n_coda = min(staged_cfg.coda_lora_layers, len(self.layers) - ce)
            for j in range(n_coda):
                n_l, commits = _plan_qwen4_layer_loras(
                    self.layers[ce + j],
                    tensors,
                    key_prefix=f"coda.{j}",
                    lora_alpha=staged_cfg.lora_alpha,
                    p_idx=None,
                    rem_idx=None,
                    per_pass=False,
                    fp32_eval=staged_cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                    max_slot=max_slot,
                    allow_new_wrappers=allow_new,
                )
                total_loras += n_l
                lora_commits.extend(commits)

            validate_loop_cd_buffers(
                self, dev, topology_frozen=self._loras_topology_frozen, loop_cfg=staged_cfg
            )

            # Phase 2: Atomic commit (cannot fail on missing keys, topology, or shape mismatch)
            self._zero_all_adapters()
            for we, st_bufs in staged_we:
                we.commit_staged(st_bufs, dev=dev)
            for gm, g_val in staged_rg:
                first_buf = next(gm.buffers(), None)
                if first_buf is not None:
                    if first_buf.is_meta:
                        gm.to_empty(device=dev)
                    elif first_buf.device != dev:
                        gm.to(dev)
                gm.gate.copy_(g_val.to(device=gm.gate.device, dtype=gm.gate.dtype))
            for mx_mod, st_bufs in staged_mx:
                mx_mod.commit_staged(st_bufs, dev=dev)
            for commit_fn in lora_commits:
                commit_fn()

            sync_loop_cd_buffers(
                self, staged_cfg, dev, topology_frozen=self._loras_topology_frozen
            )
            self.loop_cfg = staged_cfg
            self._loras_topology_frozen = True
            self._loop_adapters_loaded = True
            logger.info(
                "Loaded %s adapters from %s (T=%d, control_t1=%s, mode=%s, delta_rms=%s, %d LoRA hooks, cd_omega=%.3f)",
                model_cls_name,
                target_ckpt,
                T,
                self.loop_cfg.control_t1,
                self.loop_cfg.mode,
                self.loop_cfg.delta_rms_match,
                total_loras,
                float(self.cd_omega_buf.item()),
            )

        @torch.no_grad()
        def set_loop_cd_omega(self, omega: float) -> float:
            val = float(omega)
            if not math.isfinite(val):
                raise ValueError(f"omega must be finite, got {omega!r}")
            self.loop_cfg.loop_cd_omega = val
            self.cd_omega_buf.fill_(val)
            return val

        @torch.no_grad()
        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            """Engine-wide global toggle gating `LoopCD-Hidden` for homogeneous thinking vs direct batches."""
            flag = bool(thinking)
            self.loop_cfg.loop_cd_thinking = flag
            self.cd_thinking_buf.fill_(1.0 if flag else 0.0)
            return flag

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            thinking_mask: Optional[torch.Tensor] = None,
            cu_seqlens: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            ngram_context: Optional[torch.Tensor] = None,
            deepstack_input_embeds: IntermediateTensors | None = None,
            **kwargs: Any,
        ) -> torch.Tensor | IntermediateTensors:
            T = self.loop_cfg.num_passes
            if T <= 1:
                sup_params = self._base_fwd_params
                fwd_kw: dict[str, Any] = {}
                if ple_input_ids is not None and "ple_input_ids" in sup_params:
                    fwd_kw["ple_input_ids"] = ple_input_ids
                if query_start_loc is not None and "query_start_loc" in sup_params:
                    fwd_kw["query_start_loc"] = query_start_loc
                if ngram_context is not None and "ngram_context" in sup_params:
                    fwd_kw["ngram_context"] = ngram_context
                if deepstack_input_embeds is not None and "deepstack_input_embeds" in sup_params:
                    fwd_kw["deepstack_input_embeds"] = deepstack_input_embeds
                return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **fwd_kw)

            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_toks is None and inputs_embeds is not None and hasattr(self, "reverse_embedding"):
                ple_toks = self.reverse_embedding(inputs_embeds)

            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)

            # Tile 4x AFTER embed / multimodal feature splice into 4 Hyper-Connection streams
            hc_count = int(getattr(self.config, "hc_count", 4))
            if hidden_states.shape[-1] == int(self.config.hidden_size):
                if hidden_states.ndim == 2:
                    hidden_states = torch.cat([hidden_states] * hc_count, dim=-1)
                else:
                    hidden_states = hidden_states.repeat(*([1] * (hidden_states.ndim - 1)), hc_count)

            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end

            if self._uses_deferred_hc:
                # vllm >= 0.34.x (`vllm.models.qwen4_exp.nvidia.model`) delayed-HC path
                block_output = None
                injection = None
                if cs > 0 and hasattr(self, "_start_layer_ple_prefetch"):
                    self._start_layer_ple_prefetch(
                        self.layers[0], ple_toks, query_start_loc, ngram_context
                    )
                for lid in range(0, cs):
                    if lid + 1 < cs and hasattr(self, "_start_layer_ple_prefetch"):
                        self._start_layer_ple_prefetch(
                            self.layers[lid + 1], ple_toks, query_start_loc, ngram_context
                        )
                    hidden_states, block_output, injection = self.layers[lid](
                        hidden_states=hidden_states,
                        prev_block_output=block_output,
                        prev_injection=injection,
                        positions=positions,
                        input_ids=ple_toks,
                        query_start_loc=query_start_loc,
                        ngram_context=ngram_context,
                    )
                    if deepstack_input_embeds is not None and lid < len(deepstack_input_embeds):
                        ds_emb = deepstack_input_embeds[f"deepstack_input_embeds_{lid}"]
                        ds_emb = (
                            ds_emb.unsqueeze(-2)
                            .expand(*ds_emb.shape[:-1], hc_count, int(self.config.hidden_size))
                            .flatten(-2)
                        )
                        hidden_states = self.layers[lid].mlp_hyper_connection.combine(
                            hidden_states, block_output, injection
                        )
                        block_output = None
                        injection = None
                        hidden_states = hidden_states + ds_emb
                if block_output is not None and cs > 0:
                    hidden_states = self.layers[cs - 1].mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                anchor = hidden_states

                hidden_states = anchor
                for lid in range(cs, ce):
                    hidden_states, block_output, injection = self.layers[lid](
                        hidden_states=hidden_states,
                        prev_block_output=block_output,
                        prev_injection=injection,
                        positions=positions,
                        input_ids=None,
                        query_start_loc=None,
                        ngram_context=None,
                    )
                if block_output is not None and ce > cs:
                    hidden_states = self.layers[ce - 1].mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                m0 = hidden_states
            else:
                for lid in range(0, cs):
                    hidden_states = self._call_layer(self.layers[lid], hidden_states, positions, ple_toks)
                anchor = hidden_states

                hidden_states = anchor
                for lid in range(cs, ce):
                    hidden_states = self._call_layer(self.layers[lid], hidden_states, positions, None)
                m0 = hidden_states

            m_prev = m0
            m_penult = m0
            prev_m_before = m0

            mode = self.loop_cfg.mode
            max_slot = _effective_max_slot(self.loop_cfg)
            for p in range(1, T):
                m_penult = m_prev
                prev_delta = (m_prev - prev_m_before) if p >= 2 else None
                prev_m_before = m_prev
                if mode == "gated_workspace":
                    x = self.workspace_entries[p - 1](anchor, m_prev)
                elif mode == "anchor_reset":
                    x = anchor
                else:
                    x = m_prev
                pass_layers = self.loop_pass_layers[p - 1]
                pass_mixers = self.cross_pass_mixers[p - 1]
                if self._uses_deferred_hc:
                    bo = None
                    inj = None
                    for i in range(ce - cs):
                        if pass_mixers[i].has_mixer_slot is not False:
                            if bo is not None and i > 0:
                                x = pass_layers[i - 1].mlp_hyper_connection.combine(x, bo, inj)
                                bo = None
                                inj = None
                            x = pass_mixers[i](x, m_prev)
                        x, bo, inj = pass_layers[i](
                            hidden_states=x,
                            prev_block_output=bo,
                            prev_injection=inj,
                            positions=positions,
                            input_ids=None,
                            query_start_loc=None,
                            ngram_context=None,
                        )
                    if bo is not None and (ce - cs) > 0:
                        x = pass_layers[ce - cs - 1].mlp_hyper_connection.combine(x, bo, inj)
                        bo = None
                        inj = None
                else:
                    for i in range(ce - cs):
                        x = pass_mixers[i](x, m_prev)
                        x = self._call_layer(pass_layers[i], x, positions, None)
                if mode == "residual_refine":
                    rg_idx = _clamp_slot(p - 1, len(self.residual_gates), max_slot)
                    g = self.residual_gates[rg_idx].gate
                    xf = m_prev.float()
                    x = (xf + g * (x.float() - xf)).to(x.dtype)
                if self.loop_cfg.riccati_rho_guard > 0.0 and p >= 3 and prev_delta is not None:
                    x, _ = riccati_damp_step(
                        m_prev,
                        x,
                        prev_delta,
                        pass_idx=p,
                        rho_guard=self.loop_cfg.riccati_rho_guard,
                        return_stats=False,
                    )
                m_prev = x

            # Global ratio-preserving LoopCD-Hidden across all 4 Hyper-Connection streams
            m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
            if thinking_mask is not None:
                omega_eff = self.cd_omega_buf
                thinking_arg: bool | torch.Tensor = thinking_mask
            elif (
                self.loop_cfg.think_start_token_id is not None
                and self.loop_cfg.think_end_token_id is not None
                and input_ids is not None
            ):
                qsl_eff = query_start_loc
                if (
                    qsl_eff is None
                    and cu_seqlens is None
                    and (input_ids.ndim == 1 or input_ids.shape[0] == 1)
                ):
                    qsl_eff = _resolve_forward_context_query_start_loc()
                omega_eff = self.cd_omega_buf * self.cd_thinking_buf
                thinking_arg = compute_thinking_token_mask(
                    input_ids,
                    self.loop_cfg.think_start_token_id,
                    self.loop_cfg.think_end_token_id,
                    positions=positions,
                    cu_seqlens=cu_seqlens,
                    query_start_loc=qsl_eff,
                    default_thinking=False,
                    continuation_thinking=False,
                    include_end_token=False,
                )
            else:
                omega_eff = self.cd_omega_buf * self.cd_thinking_buf
                thinking_arg = True
            m_prev, _ = outlier_guarded_loopcd_hidden(
                m_prev,
                m_ref,
                omega=omega_eff,
                rms_match_enabled=self.loop_cfg.loop_cd_rms_match,
                outlier_rms_thresh=self.loop_cfg.loop_cd_outlier_thresh,
                thinking=thinking_arg,
                return_stats=False,
            )

            hidden_states = m_prev
            if self._uses_deferred_hc:
                block_output = None
                injection = None
                for lid in range(ce, len(self.layers)):
                    hidden_states, block_output, injection = self.layers[lid](
                        hidden_states=hidden_states,
                        prev_block_output=block_output,
                        prev_injection=injection,
                        positions=positions,
                        input_ids=None,
                        query_start_loc=None,
                        ngram_context=None,
                    )
                final_mixer = self.hyper_connection_mixer
                if final_mixer is None:
                    raise RuntimeError("hyper_connection_mixer must not be None on deferred-HC model")
                multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
                    hidden_states, block_output, injection
                )
                mtp_buf = getattr(self, "_mtp_hidden_buffer", None)
                if mtp_buf is not None:
                    mtp_buf[: multi_hidden.shape[0]].copy_(multi_hidden)
                return sample_hidden_states

            for lid in range(ce, len(self.layers)):
                hidden_states = self._call_layer(self.layers[lid], hidden_states, positions, None)

            return self.hyper_connection_mixer(hidden_states)

    _LoopedQwen4Model.__name__ = model_cls_name
    _LoopedQwen4Model.__qualname__ = model_cls_name

    class _LoopedQwen4ForCausalLM(ForCausalLMBase):
        hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                "model.visual.": None,
                "visual.": None,
                "mtp.": None,
            },
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            # Initialize nn.Module directly (never super().__init__) so BaseModelCls
            # is instantiated ONCE with zero duplicate prefix registrations or 2x VRAM!
            nn.Module.__init__(self)
            config = vllm_config.model_config.hf_text_config
            self.vllm_config = vllm_config
            self.model_config = vllm_config.model_config
            self.scheduler_config = getattr(vllm_config, "scheduler_config", None)
            self.quant_config = getattr(vllm_config, "quant_config", None)
            self.config = config

            self.model = _LoopedQwen4Model(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
            )

            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if getattr(config, "tie_word_embeddings", False):
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.make_empty_intermediate_tensors = getattr(
                self.model, "make_empty_intermediate_tensors", lambda *a, **kw: {}
            )
            if hasattr(self, "set_moe_parameters"):
                self.set_moe_parameters(self.model.layers)
            enable_ll_gemm = getattr(vq4_module, "enable_qwen4_exp_low_latency_gemm", None)
            if callable(enable_ll_gemm):
                enable_ll_gemm(self, self.model_config.dtype)
            warmup_hc = getattr(vq4_module, "request_hc_down_silu_warmup", None)
            if callable(warmup_hc) and self.model_config.dtype == torch.bfloat16:
                comp_cfg = getattr(vllm_config, "compilation_config", None)
                warmup_hc(
                    getattr(comp_cfg, "cudagraph_capture_sizes", None) or (),
                    self.config.hc_lowrank,
                    self.config.hc_count,
                    self.config.hidden_size * self.config.hc_count,
                )

        def _finalize_loop_weights(self, loaded: set[str], prefix: str = "") -> set[str]:
            import re

            propagate_loop_pass_kv_scales(
                self.model.layers,
                self.model.loop_pass_layers,
                self.model.loop_cfg.core_start,
                self.model.loop_cfg.core_end,
            )
            self.model.load_loop_adapters()
            from .fast_slow_ext import maybe_attach_fast_slow_gear
            n_fs = maybe_attach_fast_slow_gear(self.model)
            if n_fs > 0:
                logger.info("Attached Fast-Slow Routed-MoE bypass on %d layers", n_fs)
            for name, _ in self.named_parameters():
                full_name = f"{prefix}{name}"
                if full_name not in loaded:
                    cand = full_name.replace(".base.", ".")
                    cand = re.sub(r"\.loop_pass_[a-z]+\.layers\.", ".layers.", cand)
                    if cand in loaded:
                        loaded.add(full_name)
            return loaded

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            ignored_sfx = list(getattr(vq4_module, "_QWEN4_EXP_IGNORED_MISSING_SUFFIXES", ()))
            mapper = self.hf_to_vllm_mapper | WeightsMapper(
                orig_to_new_substr={"mtp.": None}
            )
            loader = AutoWeightsLoader(
                self,
                ignore_unexpected_suffixes=ignored_sfx if ignored_sfx else None,
            )
            loaded = loader.load_weights(weights, mapper=mapper)
            if not getattr(self, "_defer_loop_adapter_load", False):
                self._finalize_loop_weights(loaded)
            return loaded

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            thinking_mask: Optional[torch.Tensor] = None,
            cu_seqlens: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor | IntermediateTensors:
            fwd_kw: dict[str, Any] = dict(kwargs)
            if ple_input_ids is not None:
                fwd_kw["ple_input_ids"] = ple_input_ids
            if thinking_mask is not None:
                fwd_kw["thinking_mask"] = thinking_mask
            if cu_seqlens is not None:
                fwd_kw["cu_seqlens"] = cu_seqlens
            if query_start_loc is not None:
                fwd_kw["query_start_loc"] = query_start_loc
            return self.model(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **fwd_kw,
            )

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            self.model.load_loop_adapters(ckpt_override=ckpt_path)
            return ckpt_path

        def set_loop_cd_omega(self, omega: float) -> float:
            return self.model.set_loop_cd_omega(omega)

        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            return self.model.set_loop_cd_thinking(thinking)

    _LoopedQwen4ForCausalLM.__name__ = causal_cls_name
    _LoopedQwen4ForCausalLM.__qualname__ = causal_cls_name

    causal_attr = f"{base_prefix}ForCausalLM"
    model_attr = f"{base_prefix}Model"

    class _LoopedQwen4ForConditionalGeneration(ForConditionalGenerationBase):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
            # Swap vq4's language-model symbol during super().__init__ so the VLM
            # base builds its vision tower + _LoopedQwen4ForCausalLM ONCE with
            # zero duplicate static_forward_context layer prefixes!
            had_causal = hasattr(vq4_module, causal_attr)
            orig_causal = getattr(vq4_module, causal_attr, None)
            orig_model = getattr(vq4_module, model_attr)
            setattr(vq4_module, causal_attr, _LoopedQwen4ForCausalLM)
            setattr(vq4_module, model_attr, _LoopedQwen4Model)
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                setattr(vq4_module, model_attr, orig_model)
                if had_causal:
                    setattr(vq4_module, causal_attr, orig_causal)
                elif hasattr(vq4_module, causal_attr):
                    delattr(vq4_module, causal_attr)

            if not isinstance(getattr(self, "language_model", None), _LoopedQwen4ForCausalLM):
                with self._mark_language_model(vllm_config):
                    self.language_model = _LoopedQwen4ForCausalLM(
                        vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
                    )
            self.make_empty_intermediate_tensors = (
                self.language_model.make_empty_intermediate_tensors
            )

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            # Defer SlicedLoRALinear wrapping until ALL streamed shards finish loading into
            # `self.language_model`, preventing `.weight` -> `.base.weight` mismatch across
            # multi-chunk AutoWeightsLoader calls (jasontitus/loopedqwen#8).
            self.language_model._defer_loop_adapter_load = True
            try:
                loaded = super().load_weights(weights)
            finally:
                self.language_model._defer_loop_adapter_load = False
            self.language_model._finalize_loop_weights(loaded, prefix="language_model.")
            return loaded

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            return self.language_model.reload_loop_adapters(ckpt_path)

        def set_loop_cd_omega(self, omega: float) -> float:
            return self.language_model.set_loop_cd_omega(omega)

        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            return self.language_model.set_loop_cd_thinking(thinking)

    _LoopedQwen4ForConditionalGeneration.__name__ = cond_cls_name
    _LoopedQwen4ForConditionalGeneration.__qualname__ = cond_cls_name

    return (
        _LoopedQwen4Model,
        _LoopedQwen4ForCausalLM,
        _LoopedQwen4ForConditionalGeneration,
    )


def _resolve_vq4_module(*, prefer_moe: bool = False) -> Tuple[Any, str]:
    """Locate the active vLLM Qwen4 implementation across vLLM releases:
    - ``vllm >= 0.34.x`` (`vllm/vllm-openai:qwen4`): ``vllm.models.qwen4_exp.{nvidia,amd}.model``
    - standalone ``qwen4_moe`` module if present
    - ``vllm 0.34.0``: ``vllm.model_executor.models.qwen4_exp``
    """
    import importlib

    candidates: list[str] = []
    if prefer_moe:
        candidates.extend([
            "vllm.models.qwen4_moe.nvidia.model",
            "vllm.model_executor.models.qwen4_moe",
        ])
    try:
        from vllm.platforms import current_platform

        is_rocm = bool(current_platform.is_rocm())
    except Exception:
        is_rocm = False
    if is_rocm:
        candidates.append("vllm.models.qwen4_exp.amd.model")
    candidates.extend([
        "vllm.models.qwen4_exp.nvidia.model",
        "vllm.model_executor.models.qwen4_exp",
    ])
    last_err: Optional[Exception] = None
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            base_pfx = "Qwen4Moe" if hasattr(mod, "Qwen4MoeModel") else "Qwen4Exp"
            return mod, base_pfx
        except ModuleNotFoundError as exc:
            last_err = exc
            continue
    raise ModuleNotFoundError(
        f"Could not find vLLM Qwen4 module in any of {candidates}"
    ) from last_err


def build_qwen4_exp_classes():
    """Dynamically bind onto vLLM's ``qwen4_exp`` implementation."""
    vq4, base_pfx = _resolve_vq4_module(prefer_moe=False)
    return _build_qwen4_loop_classes(
        vq4_module=vq4,
        base_prefix=base_pfx,
        looped_prefix="LoopedQwen4Exp",
    )


def build_qwen4_moe_classes():
    """Dynamically bind onto vLLM's ``qwen4_moe`` / ``qwen4_exp`` implementation
    for ``Qwen/Qwen4-35B-A3B*`` (`40` layers, `hc_count=4`, `3:1` GDN/QSA, MoE + PLE).
    """
    vq4, base_pfx = _resolve_vq4_module(prefer_moe=True)
    return _build_qwen4_loop_classes(
        vq4_module=vq4,
        base_prefix=base_pfx,
        looped_prefix="LoopedQwen4Moe",
    )


def __getattr__(name: str):
    if name in (
        "LoopedQwen4ExpModel",
        "LoopedQwen4ExpForCausalLM",
        "LoopedQwen4ExpForConditionalGeneration",
    ):
        m_cls, c_cls, cg_cls = build_qwen4_exp_classes()
        globals()["LoopedQwen4ExpModel"] = m_cls
        globals()["LoopedQwen4ExpForCausalLM"] = c_cls
        globals()["LoopedQwen4ExpForConditionalGeneration"] = cg_cls
        return globals()[name]
    if name in (
        "LoopedQwen4MoeModel",
        "LoopedQwen4MoeForCausalLM",
        "LoopedQwen4MoeForConditionalGeneration",
    ):
        m_cls, c_cls, cg_cls = build_qwen4_moe_classes()
        globals()["LoopedQwen4MoeModel"] = m_cls
        globals()["LoopedQwen4MoeForCausalLM"] = c_cls
        globals()["LoopedQwen4MoeForConditionalGeneration"] = cg_cls
        return globals()[name]
    raise AttributeError(name)
