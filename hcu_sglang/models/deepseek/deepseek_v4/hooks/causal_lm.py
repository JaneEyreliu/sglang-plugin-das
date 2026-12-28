from hcu_sglang.utils.detection import is_hcu
from hcu_sglang.models.deepseek.hook_utils import register_method_replaces_from_path
from sglang.srt.plugins.hook_registry import HookRegistry, HookType


def around_precompile_kernels(original, model):
    result = original(model)
    if getattr(model, "encoder_only", False):
        return result

    from sglang.srt.utils import get_bool_env_var

    if get_bool_env_var("SGLANG_HCU_DSV41_UNIFIED_PREFILL"):
        from hcu_sglang.layers.moe.dsv41_prefill_graph import reserve_for_model

        reserve_for_model(model)
    return result


def register_hooks():
    if not is_hcu():
        return 0
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from hcu_sglang.models.deepseek.current_v4.execution import core
    if not hasattr(DeepseekV4ForCausalLM, "logits_from_body_output"):
        DeepseekV4ForCausalLM.logits_from_body_output = core.DeepseekV4ForCausalLM.logits_from_body_output
    DeepseekV4ForCausalLM.preprocess_mm_for_encoder = core.DeepseekV4ForCausalLM.preprocess_mm_for_encoder
    if not hasattr(DeepseekV4ForCausalLM, "post_ipc_weight_load"):
        DeepseekV4ForCausalLM.post_ipc_weight_load = core.DeepseekV4ForCausalLM.post_ipc_weight_load
    HookRegistry.register(
        "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.precompile_kernels_after_loading",
        around_precompile_kernels,
        HookType.AROUND,
    )
    return 1 + register_method_replaces_from_path(
        "sglang.srt.models.deepseek_v4", "DeepseekV4ForCausalLM", ('__init__', 'pad_input_ids', 'set_dspark_layers_to_capture', 'prepare_language_model_inputs', 'forward', 'post_load_weights', '_prewarm_mhc_kernels', 'load_weights', 'get_image_feature', '_prepare_mm_embeddings', 'get_input_embeddings', 'wants_prefill_autotune', 'autotune_prefill_kernels', 'precompile_kernels_after_loading'),
        "hcu_sglang.models.deepseek.deepseek_v4.methods.causal_lm",
    )
