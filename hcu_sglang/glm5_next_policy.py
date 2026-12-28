from __future__ import annotations

from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.runtime_context import get_server_args
from sglang.srt.configs.model_config import get_dsa_index_kpool
from sglang.srt.environ import envs
from sglang.srt.utils import is_cuda
from hcu_sglang.utils.detection import get_gcn_arch, is_hcu


def is_glm5_next_hcu(config) -> bool:
    config = getattr(config, "text_config", None) or config
    return is_hcu() and getattr(config, "model_type", "") in (
        "glm5_next",
        "glm5v_next",
        "glm5next_text",
        "glm5_next_text",
    )


def _is_glm53_flash(config):
    text = getattr(config, "text_config", None) or config
    return (
        is_glm5_next_hcu(config)
        and get_dsa_index_kpool(text) == 4
        and getattr(text, "hidden_size", None) == 4096
        and getattr(text, "n_routed_experts", None) == 288
        and getattr(text, "qk_rope_head_dim", None) == 0
    )


def use_glm5_native_dsa(config):
    if not _is_glm53_flash(config):
        return is_glm5_next_hcu(config)
    args = get_glm5_next_runtime_args()
    return not (
        uses_glm5_flash_fp8_kpool(args, config)
        or uses_glm5_flash_integer_kpool(args, config)
    )


def get_glm5_next_runtime_args():
    return resolved_view(get_server_args())


def is_glm5_flash_channel_fp8(config, quant_config) -> bool:
    if (
        not _is_glm53_flash(config)
        or quant_config is None
        or quant_config.get_name() != "compressed_tensors"
    ):
        return False

    from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

    scheme = getattr(quant_config, "target_scheme_map", {}).get("Linear", {})
    weight = scheme.get("weights")
    activation = scheme.get("input_activations")
    return (
        weight is not None
        and activation is not None
        and weight.type == activation.type == QuantizationType.FLOAT
        and weight.num_bits == activation.num_bits == 8
        and weight.strategy == QuantizationStrategy.CHANNEL
        and activation.strategy == QuantizationStrategy.TOKEN
        and not weight.dynamic
        and activation.dynamic
    )


def uses_glm5_flash_fp8_kpool(server_args, hf_config) -> bool:
    config = getattr(hf_config, "text_config", None) or hf_config
    if not (
        _is_glm53_flash(hf_config)
        and (
            server_args.disaggregation_mode in ("prefill", "decode")
            or (server_args.disaggregation_mode == "null" and server_args.attn_cp_size == 1)
        )
        and server_args.dcp_size == 1
        and server_args.kv_cache_dtype == "fp8_e4m3"
    ):
        return False

    quant = (
        getattr(hf_config, "quantization_config", None)
        or getattr(config, "quantization_config", None)
        or getattr(hf_config, "compression_config", None)
        or getattr(config, "compression_config", None)
    )
    if not isinstance(quant, dict) or quant.get("quant_method") not in (
        "compressed-tensors", "compressed_tensors"
    ):
        return False
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        return False
    for group in groups.values():
        weights = group.get("weights") or {}
        activations = group.get("input_activations") or {}
        if not (
            weights.get("type") == activations.get("type") == "float"
            and weights.get("num_bits") == activations.get("num_bits") == 8
            and weights.get("strategy") == "channel"
            and not weights.get("dynamic", False)
            and activations.get("strategy") == "token"
            and activations.get("dynamic") is True
        ):
            return False
    return True


def should_remap_pd_dsa_seed_to_local_slots(
    server_args: "ServerArgs", model_config=None
) -> bool:
    """Whether a PD IndexShare seed can be localized for fused TopK.

    Prefill transfers request-relative positions.  A decode worker can safely
    turn those positions into its own allocator slots only when it owns the
    complete, non-CP page table and does not need a HiSparse page swap.
    """

    hf_config = getattr(model_config, "hf_config", None)
    hcu_glm5_no_kpool = (
        is_glm5_next_hcu(hf_config) and get_dsa_index_kpool(hf_config) <= 1
    )
    return (
        (is_cuda() or is_hcu())
        and envs.SGLANG_DSA_FUSE_TOPK.get()
        and server_args.disaggregation_mode == "decode"
        and not server_args.enable_hisparse
        and server_args.attn_cp_size == 1
        and not hcu_glm5_no_kpool
    )


def uses_glm5_flash_integer_kpool(server_args, hf_config) -> bool:
    if not _is_glm53_flash(hf_config):
        return False
    text = getattr(hf_config, "text_config", None) or hf_config
    quant = getattr(hf_config, "quantization_config", None) or getattr(
        text, "quantization_config", None
    )
    method = server_args.quantization or (quant.get("quant_method") if isinstance(quant, dict) else None)
    return (
        method in ("slimquant_w4a8", "slimquant_w4a8_marlin", "w8a8_int8")
        and get_gcn_arch().split(":", 1)[0] == "gfx936"
    )
