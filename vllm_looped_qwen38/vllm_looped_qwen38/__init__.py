"""vLLM general plugin registering Looped Qwen3.8-27B (`qwen3_5`), Looped
Qwen3.8-Flash-Next (`qwen4_exp`), and Looped Qwen4-35B-A3B (`qwen4_moe`).
"""
from __future__ import annotations


def register() -> None:
    """Register Looped Qwen3.8-27B (`qwen3_5`), Looped Qwen3.8-Flash-Next
    (`qwen4_exp`), and Looped Qwen4-35B-A3B (`qwen4_moe`) architectures using
    lazy string imports so parent processes never initialize CUDA early.
    """
    import importlib.util
    import os
    import sys
    from vllm import ModelRegistry

    # Isolate vLLM AOT/Inductor compile cache per `(num_passes, control_t1)` topology
    # so single-pass `control_t1` (`d=1`) and looped (`T=2`, `T=3`) never collide on cached AOT graphs.
    ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "0").strip().lower() in ("1", "true", "yes")
    num_p = "1" if ctrl else os.environ.get("VLLM_LOOPED_NUM_PASSES", "auto").strip()
    fs_gear = os.environ.get("VLLM_FAST_SLOW_GEAR", "").strip().lower()
    topo_tag = f"loop_T{num_p}_ctrl{int(ctrl)}" + (f"_fs_{fs_gear}" if fs_gear else "")
    base_cache = os.path.expanduser(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm"))
    if topo_tag not in base_cache:
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(base_cache, topo_tag)

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )

    def _has_vllm_model_mod(mod_name: str) -> bool:
        for full in (f"vllm.models.{mod_name}", f"vllm.model_executor.models.{mod_name}"):
            try:
                if full in sys.modules or importlib.util.find_spec(full) is not None:
                    return True
            except (ModuleNotFoundError, ValueError):
                if full in sys.modules:
                    return True
        return False

    has_qwen4_exp = _has_vllm_model_mod("qwen4_exp")
    has_qwen4_moe = _has_vllm_model_mod("qwen4_moe")

    if has_qwen4_exp:
        ModelRegistry.register_model(
            "LoopedQwen4ExpForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4ExpForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
        )
    if has_qwen4_moe or has_qwen4_exp:
        ModelRegistry.register_model(
            "LoopedQwen4MoeForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4MoeForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4MoeForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4MoeForConditionalGeneration",
        )
        _register_qwen4_vllm_config_maps()


def _register_qwen4_vllm_config_maps() -> None:
    """Register LoopedQwen4Exp / LoopedQwen4Moe in vLLM V1's hybrid-cache
    `MODELS_CONFIG_MAP` and `EngramConfig` PLE offload validators so
    `--hf-overrides '{"architectures": ["LoopedQwen4MoeForCausalLM"]}'` works
    natively with `--engram-config '{"cpu_offload": true}'`.
    """
    looped_causal = ("LoopedQwen4ExpForCausalLM", "LoopedQwen4MoeForCausalLM")
    looped_cond = ("LoopedQwen4ExpForConditionalGeneration", "LoopedQwen4MoeForConditionalGeneration")
    all_looped = looped_causal + looped_cond

    try:
        from vllm.model_executor.models import config as _model_cfg

        cfg_map = getattr(_model_cfg, "MODELS_CONFIG_MAP", None)
        if isinstance(cfg_map, dict):
            exp_c = cfg_map.get("Qwen4ExpForCausalLM") or cfg_map.get("Qwen4MoeForCausalLM")
            moe_c = cfg_map.get("Qwen4MoeForCausalLM") or exp_c
            if exp_c is not None:
                cfg_map["LoopedQwen4ExpForCausalLM"] = exp_c
            if moe_c is not None:
                cfg_map["LoopedQwen4MoeForCausalLM"] = moe_c
            exp_g = cfg_map.get("Qwen4ExpForConditionalGeneration") or cfg_map.get("Qwen4MoeForConditionalGeneration")
            moe_g = cfg_map.get("Qwen4MoeForConditionalGeneration") or exp_g
            if exp_g is not None:
                cfg_map["LoopedQwen4ExpForConditionalGeneration"] = exp_g
            if moe_g is not None:
                cfg_map["LoopedQwen4MoeForConditionalGeneration"] = moe_g
    except Exception:
        pass

    try:
        from vllm.config import engram as _engram_cfg

        ngram_fields = getattr(_engram_cfg, "_NGRAM_LAYER_FIELDS", None)
        if isinstance(ngram_fields, dict):
            ple_field = (
                ngram_fields.get("Qwen4MoeForCausalLM")
                or ngram_fields.get("Qwen4ExpForCausalLM")
                or "ple_layer_ids"
            )
            for cname in all_looped:
                ngram_fields[cname] = ple_field

        for attr_val in vars(_engram_cfg).values():
            if isinstance(attr_val, dict) and (
                "Qwen4ExpForCausalLM" in attr_val or "Qwen4MoeForCausalLM" in attr_val
            ):
                ref_val = attr_val.get("Qwen4MoeForCausalLM", attr_val.get("Qwen4ExpForCausalLM"))
                for cname in all_looped:
                    attr_val.setdefault(cname, ref_val)
            elif isinstance(attr_val, set) and (
                "Qwen4ExpForCausalLM" in attr_val or "Qwen4MoeForCausalLM" in attr_val
            ):
                attr_val.update(all_looped)
    except Exception:
        pass
