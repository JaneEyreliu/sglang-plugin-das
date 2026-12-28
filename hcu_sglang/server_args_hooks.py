"""Method-level HCU adaptations for ``sglang.srt.server_args``."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from sglang.srt.arg_groups.arg_utils import is_record

from hcu_sglang.config import (
    CUSTOM_ALL_REDUCE_BACKENDS,
    configure_cp_cache_layer_split,
    configure_custom_all_reduce_backend,
    configure_hy3_sp,
    configure_minimax_opt,
    cp_cache_layer_split_enabled,
    hy3_sp_enabled,
    minimax_opt_enabled,
)
from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)

_DEEPSEEK_V4_HIP_OVERRIDES = (
    "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE",
    "SGLANG_OPT_USE_TILELANG_MHC_POST",
)

_EXTENSION_DEFAULTS = {
    "minimax_opt": False,
}


def _model_arch(server_args: Any) -> str | None:
    from sglang.srt.arg_groups.model_override_base import model_config_of
    config = (server_args.get_model_config() if hasattr(server_args, "get_model_config")
              else model_config_of(server_args))
    architectures = getattr(config.hf_config, "architectures", None)
    return architectures[0] if architectures else None


def _uses_bfloat16(view):
    if view.dtype in ("bfloat16", "bf16"):
        return True
    if view.dtype != "auto":
        return False
    from sglang.srt.arg_groups.model_override_base import model_config_of
    config = (view.get_model_config() if hasattr(view, "get_model_config")
              else model_config_of(view))
    return str(getattr(config, "dtype", None)) in ("torch.bfloat16", "bfloat16", "bf16")


def around_qwen4_fa3_fp8_fallback(original, view):
    from sglang.srt.environ import envs

    from hcu_sglang.utils.detection import get_gcn_arch

    if (is_hcu() and view.attention_backend == "fa3"
            and view.kv_cache_dtype == "fp8_e5m2"
            and _uses_bfloat16(view) and view.page_size == 64
            and get_gcn_arch().split(":", 1)[0] == "gfx936"
            and envs.SGLANG_KV_LAYOUT_HCU_FA.get()
            and _model_arch(view) in (
                "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP",
                "Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration")):
        logger.info("HCU FA keeps fp8_e5m2 KV with BF16 attention")
        return {}
    return original(view)


def _snapshot_env_fields(envs: Any, names: tuple[str, ...]) -> dict[str, str | None]:
    return {name: os.environ.get(getattr(envs, name).name) for name in names}


def _restore_env_fields(envs: Any, snapshot: dict[str, str | None]) -> None:
    for name, value in snapshot.items():
        field = getattr(envs, name)
        if value is None:
            field.clear()
        else:
            os.environ[field.name] = value


def handle_model_specific_adjustments(
    original: Callable[..., Any], server_args: Any
) -> Any:
    if not is_hcu() or _model_arch(server_args) != "DeepseekV4ForCausalLM":
        return original(server_args)

    from sglang.srt.environ import envs

    snapshot = _snapshot_env_fields(envs, _DEEPSEEK_V4_HIP_OVERRIDES)
    result = original(server_args)
    _restore_env_fields(envs, snapshot)
    for name, value in (
        ("SGLANG_OPT_DEEPGEMM_HC_PRENORM", False),
        ("SGLANG_OPT_USE_JIT_INDEXER_METADATA", False),
        ("SGLANG_OPT_USE_TOPK_V2", True),
        ("SGLANG_OPT_USE_TILELANG_MHC_PRE", False),
        ("SGLANG_OPT_USE_TILELANG_MHC_POST", False),
        ("SGLANG_OPT_USE_MULTI_STREAM_OVERLAP", False),
        ("SGLANG_EAGER_INPUT_NO_COPY", True),
    ):
        field = getattr(envs, name)
        if not field.is_set():
            field.set(value)
    envs.SGLANG_OPT_USE_FUSED_COMPRESS.set(True)
    return result


def after_deepseek_family_overrides(
    result: dict[str, Any], server_args: Any, hf_config: Any
) -> dict[str, Any]:
    if not is_hcu():
        return result
    from sglang.srt.configs.model_config import get_dsa_index_kpool, is_deepseek_dsa

    if is_deepseek_dsa(hf_config):
        text = getattr(hf_config, "text_config", None) or hf_config
        result["page_size"] = 64 * get_dsa_index_kpool(text)
    return result


def after_dsa_split_backend_resolution(result: dict[str, Any], view: Any):
    if not is_hcu() or view.enable_hisparse:
        return result
    if view.dsa_prefill_backend is not None or view.dsa_decode_backend is not None:
        return result
    if view.kv_cache_dtype == "fp8_e4m3":
        result["dsa_prefill_backend"] = "flashmla_auto"
        result["dsa_decode_backend"] = "flashmla_kv"
    else:
        result["dsa_prefill_backend"] = "flashmla_sparse"
        result["dsa_decode_backend"] = "flashmla_sparse"
    return result


def after_a2a_backend_overrides(result: dict[str, Any], view: Any):
    from sglang.srt.environ import envs

    if envs.SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE.get():
        return {"moe_a2a_backend": "megamoe"}
    return result


def _declare_values(server_args, source, **values):
    if hasattr(server_args, "_declare"):
        server_args._declare(source, **values)
    else:
        from sglang.srt.arg_groups.overrides import declare_resolution
        declare_resolution(server_args, source, **values)


def _resolving_view(server_args):
    if hasattr(server_args, "_resolved"):
        return server_args._resolved()
    from sglang.srt.arg_groups.model_override_base import resolving_view
    return resolving_view(server_args)


def around_check_mega_moe_compat(original: Callable[..., Any], server_args: Any) -> Any:
    cfg = _resolving_view(server_args)
    if (
        is_hcu()
        and cfg.moe_a2a_backend == "megamoe"
        and not (cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap)
    ):
        from sglang.srt.environ import envs

        if envs.SGLANG_HCU_MEGA_MOE_RUNTIME.get().strip().lower() == "megamoe":
            logger.info("HCU MegaMoE platform validation accepted.")
            return None
    return original(server_args)


def handle_a2a_moe(result: Any, server_args: Any) -> Any:
    if not is_hcu():
        return result

    from sglang.srt.environ import envs
    from sglang.srt.model_executor.cuda_graph_config import Backend

    view = _resolving_view(server_args)
    if (
        view.moe_a2a_backend == "megamoe"
        and envs.SGLANG_HCU_MEGA_MOE_RUNTIME.get().strip().lower() == "megamoe"
        and view.quantization == "w8a8_int8"
    ):
        graph = getattr(view, "cuda_graph_config", None)
        if graph is None:
            graph = server_args.cuda_graph_config
        graph = deepcopy(graph)
        graph.decode.backend = Backend.DISABLED
        graph.prefill.backend = Backend.DISABLED
        _declare_values(server_args, "hcu_sglang:int8_megamoe",
                        disable_shared_experts_fusion=True, cuda_graph_config=graph)
        logger.info(
            "HCU INT8 MegaMoE disables shared-expert fusion and CUDA graph "
            "because the standalone INT8 normal backend is eager-only."
        )

    if (
        view.moe_a2a_backend == "megamoe"
        and not envs.SGLANG_OPT_FIX_MEGA_MOE_MEMORY.is_set()
    ):
        envs.SGLANG_OPT_FIX_MEGA_MOE_MEMORY.set(True)

    return result


def enforce_hcu_mla_page_size(result: Any, server_args: Any) -> Any:
    view = _resolving_view(server_args)
    if (
        view.attention_backend == "hcu_mla"
        or view.decode_attention_backend == "hcu_mla"
        or view.prefill_attention_backend == "hcu_mla"
    ) and view.page_size != 64:
        logger.warning(
            "HCU MLA only supports a page_size of 64; changing page_size from %s to 64.",
            view.page_size,
        )
        if hasattr(server_args, "_declare"):
            server_args._declare("hcu_sglang:hcu_mla", page_size=64)
        else:
            from sglang.srt.arg_groups.overrides import declare_resolution
            declare_resolution(server_args, "hcu_sglang:hcu_mla", page_size=64)
    return result


def after_add_cli_args(result: Any, parser: Any) -> Any:
    from hcu_sglang.mem_cache.gdn_ssm_replay import add_cli_flag

    add_cli_flag(parser)
    existing = parser._option_string_actions
    # The user's serving recipe uses the pre-split decode graph flag.
    # An exact alias also prevents argparse's ambiguous-prefix rejection.
    if "--cuda-graph-max-bs" not in existing and "--cuda-graph-max-bs-decode" in existing:
        import argparse
        canonical = existing["--cuda-graph-max-bs-decode"]
        parser.add_argument("--cuda-graph-max-bs", dest=canonical.dest,
                            type=canonical.type, default=argparse.SUPPRESS,
                            help="Compatibility alias for --cuda-graph-max-bs-decode.")
    for alias, canonical in (("--nsa-prefill-backend", "--dsa-prefill-backend"), ("--nsa-decode-backend", "--dsa-decode-backend")):
        if alias not in existing and canonical in existing:
            import argparse

            from sglang.srt.arg_groups.argparse_actions import (
                DeprecatedAliasStoreAction,
            )
            parser.add_argument(
                alias, dest=existing[canonical].dest, action=DeprecatedAliasStoreAction,
                new_flag=canonical, default=argparse.SUPPRESS, type=str,
                choices=["flashmla_sparse", "flashmla_sparse_q8", "flashmla_kv", "flashmla_auto", "flashinfer_sparse_mla", "fa3", "tilelang", "aiter", "trtllm"],
                help=f"[Deprecated] Use {canonical} instead.",
            )
    if "--custom-all-reduce-backend" not in existing:
        parser.add_argument(
            "--custom-all-reduce-backend", choices=CUSTOM_ALL_REDUCE_BACKENDS,
            default="auto",
            help="Custom all-reduce backend: auto, native, aiter or off; disable-custom-all-reduce takes precedence.",
        )
    if "--minimax-opt" not in existing:
        parser.add_argument(
            "--minimax-opt",
            action="store_true",
            default=None,
            help="Enable MiniMax M2 sequence-parallel prefill optimization.",
        )
    if "--hy3-sp" not in existing:
        parser.add_argument("--hy3-sp", action="store_true", default=None,
                            help="Enable Hunyuan V3 sequence parallelism over TP ranks.")
    if "--enable-cp-cache-layer-split" not in existing:
        group=parser.add_mutually_exclusive_group()
        group.add_argument("--enable-cp-cache-layer-split", "--hcu-cp-cache-layer-split",
            dest="hcu_plugin_cp_cache_layer_split", action="store_true", default=None,
            help="Enable HCU DeepSeek V4.1 prefill KV layer splitting across CP ranks.")
        group.add_argument("--disable-cp-cache-layer-split",
            dest="hcu_plugin_cp_cache_layer_split", action="store_false", default=None,
            help="Disable HCU CP KV layer splitting for this process and its workers.")
    return result


def before_add_cli_args(*args, **kwargs):
    from sglang.srt import server_args

    from hcu_sglang.server_args import ensure_choices

    ensure_choices(server_args)


def before_from_cli_args(cls, args):
    configure_custom_all_reduce_backend(getattr(args, "custom_all_reduce_backend", None))
    configure_minimax_opt(getattr(args, "minimax_opt", None))
    configure_hy3_sp(getattr(args, "hy3_sp", None))
    configure_cp_cache_layer_split(getattr(args, "hcu_plugin_cp_cache_layer_split", None))


def after_from_cli_args(result: Any, cls: Any, args: Any) -> Any:
    from hcu_sglang.mem_cache.gdn_ssm_replay import configure_from_cli

    configure_from_cli(result, args)
    configure_custom_all_reduce_backend(getattr(args, "custom_all_reduce_backend", None))
    configure_minimax_opt(getattr(args, "minimax_opt", None))
    configure_hy3_sp(getattr(args, "hy3_sp", None))
    configure_cp_cache_layer_split(getattr(args, "hcu_plugin_cp_cache_layer_split", None))
    if not is_record(result):
        result.minimax_opt = minimax_opt_enabled()
        result.hy3_sp = hy3_sp_enabled()
    return result


_RESOLUTION_REGISTERED = False


def _validate_external_linker_cache(view):
    if view.enable_unified_cache_external_linker and view.disable_radix_cache:
        raise ValueError(
            "--enable-unified-cache-external-linker requires radix cache; "
            "remove --disable-radix-cache."
        )
    return {}


def _cache_resolution(server_args, previous):
    _validate_external_linker_cache(_resolving_view(server_args))
    result = previous(server_args)
    _validate_external_linker_cache(_resolving_view(server_args))
    return result


def _hcu_model_defaults(server_args, hf_config):
    return after_deepseek_family_overrides({}, server_args, hf_config)


def _hcu_post_process(view):
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.configs.model_config import is_deepseek_dsa
    changes = {}
    if not is_hcu():
        if cp_cache_layer_split_enabled():
            raise ValueError("--enable-cp-cache-layer-split requires the HCU plugin platform")
        return changes
    from hcu_sglang.speculative_vp.config import validate as validate_draft_vp
    validate_draft_vp(view)
    if cp_cache_layer_split_enabled():
        from hcu_sglang.mem_cache.cp_cache_layer_split.validation import (
            validate_cp_cache_layer_split,
        )
        validate_cp_cache_layer_split(view, model_config_of(view).hf_config)
    if is_deepseek_dsa(model_config_of(view).hf_config):
        changes.update(after_dsa_split_backend_resolution({}, view))
    changes.update(after_a2a_backend_overrides({}, view))
    return changes


def _model_resolution(server_args, previous):
    if is_hcu() and _model_arch(server_args) == "GlmLoopForConditionalGeneration":
        cfg = _resolving_view(server_args)
        steps = os.getenv("SGLANG_HCU_GLM_MTP_STEPS")
        if steps is not None and cfg.enable_prefill_cp and cfg.speculative_algorithm == "EAGLE":
            if steps not in ("3", "5"):
                raise ValueError("SGLANG_HCU_GLM_MTP_STEPS must be 3 or 5")
            _declare_values(server_args, "hcu_sglang:glm_loop",
                speculative_num_steps=int(steps),
                speculative_num_draft_tokens=int(steps) + 1,
            )

    if is_hcu() and _resolving_view(server_args).enable_dsa_cache_layer_split:
        from hcu_sglang.layer_split_pipeline import adapt_model_adjustments

        previous = adapt_model_adjustments(previous)
    from hcu_sglang.models.hyv4_prefill_cp import adapt_if_requested

    if _resolving_view(server_args).enable_prefill_cp and is_hcu():
        previous = adapt_if_requested(
            previous, server_args, model_arch=_model_arch(server_args)
        )
    return handle_model_specific_adjustments(previous, server_args)


def _context_parallelism(server_args, previous):
    cfg = _resolving_view(server_args)
    if is_hcu() and _model_arch(server_args) == "GlmLoopForConditionalGeneration":
        decode_v3 = (
            getattr(cfg, "disaggregation_mode", None) == "decode"
            and cfg.kv_cache_dtype == "fp8_e4m3"
            and cfg.dsa_decode_backend == "flashmla_kv"
            and cfg.dsa_topk_backend == "sgl-kernel"
            and getattr(cfg, "dcp_size", 1) == 1
        )
        # Respect both explicit spellings, including an explicit opt-out.
        os.environ.setdefault(
            "SGLANG_DSA_FUSE_TOPK",
            os.environ.get("SGLANG_NSA_FUSE_TOPK", "1" if cfg.enable_prefill_cp or decode_v3 else "0"),
        )
        if not cfg.enable_prefill_cp:
            return previous(server_args)
        from hcu_sglang.disaggregation_glm5 import adapt_loop_cp

        previous = adapt_loop_cp(previous)
    return previous(server_args)


def _attention_resolution(server_args, previous):
    result = previous(server_args)
    return enforce_hcu_mla_page_size(result, server_args)


def _load_balance_resolution(server_args, previous):
    from sglang.srt.environ import envs

    cfg = _resolving_view(server_args)
    if (
        envs.SGLANG_HCU_PD_BALANCE.get()
        and cfg.disaggregation_mode in ("prefill", "decode")
        and cfg.load_balance_method == "auto"
    ):
        _declare_values(
            server_args,
            "hcu_sglang:pd_balance",
            load_balance_method=(
                "round_robin" if cfg.disaggregation_mode == "prefill" else "total_requests"
            ),
        )
    return previous(server_args)


def _moe_resolution(server_args, previous):
    view = _resolving_view(server_args)
    if (
        is_hcu() and view.moe_a2a_backend == "megamoe"
        and view.quantization == "compressed-tensors"
        and _model_arch(server_args) == "GlmLoopForConditionalGeneration"
    ):
        if not (view.enable_prefill_cp and view.nnodes == 1
                and view.attn_cp_size == view.tp_size == view.ep_size
                and view.disaggregation_mode in ("null", "prefill")):
            raise ValueError("GLM Loop MegaMoE requires single-node TP=CP=EP prefill")
        # Keep the raw backend selection. DeepEPMoE owns the layer and
        # the GLM scheme runs its IPC forward before dispatcher.dispatch.
        _declare_values(server_args, "hcu_sglang:glm_loop_ipc", moe_a2a_backend="deepep")
    result = previous(server_args)
    if is_hcu():
        from sglang.srt.environ import envs

        from hcu_sglang.eplb import glm54

        path = envs.SGLANG_HCU_GLM54_EPLB_MAP.get()
        dump = glm54.dump_directory()
        if path or dump:
            from sglang.srt.arg_groups.model_override_base import model_config_of
            from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

            if _model_arch(server_args) != "GlmLoopForConditionalGeneration":
                raise ValueError("GLM-5.4 EPLB requires the GLM Loop model")
            if dump and (server_args.moe_a2a_backend != "megamoe" or view.quantization != "compressed-tensors"):
                raise ValueError("GLM-5.4 EPLB dump requires CT W4A8 Humming MegaMoE")
            config = model_config_of(server_args).hf_config
            overrides = glm54.resolve(
                _resolving_view(server_args), config, resolve_glm_loop_layout(config), path, dump
            )
            if overrides:
                _declare_values(server_args, "hcu_sglang:glm54_eplb", **overrides)
                logger.info("GLM-5.4 static expert placement loaded from %s", path)
    return handle_a2a_moe(result, server_args)


def _load_format_resolution(server_args, previous):
    if not is_hcu():
        return previous(server_args)
    view = _resolving_view(server_args)
    try:
        return previous(server_args)
    except ValueError as err:
        if (
            view.weight_cache_mode != "off"
            and view.speculative_algorithm in ("EAGLE", "EAGLE3", "DSPARK")
            and "--weight-cache-mode is not supported together with speculative decoding"
            in str(err)
        ):
            return None
        raise


# This bundle replaces the earlier generic compatibility hook before registration.
def around_check_mega_moe_compat(original, server_args):  # noqa: F811
    from importlib.util import find_spec

    from sglang.srt.environ import envs

    if not is_hcu():
        return original(server_args)
    view = _resolving_view(server_args)
    provider = envs.SGLANG_HCU_MEGA_MOE_RUNTIME.get().strip().lower()
    if (
        view.moe_a2a_backend != "megamoe"
        or provider not in {"megamoe", "deep_gemm"}
    ):
        return original(server_args)
    if view.enable_two_batch_overlap or view.enable_single_batch_overlap:
        raise ValueError("HCU MegaMoE does not support two-batch or single-batch overlap")
    is_prefill_cp = (
        view.disaggregation_mode == "null"
        and getattr(view, "enable_prefill_cp", False)
        and getattr(view, "attn_cp_size", 1) > 1
    )
    is_dp_decode = (
        view.disaggregation_mode == "null"
        and (
            getattr(view, "enable_dp_attention", False)
            or getattr(view, "attn_dp_size", 1) > 1
        )
    )
    if provider == "deep_gemm":
        if view.disaggregation_mode not in {"prefill", "decode"} and not (
            is_prefill_cp or is_dp_decode
        ):
            raise ValueError(
                "HCU deep_gemm MegaMoE requires prefill/decode disaggregation, standalone prefill CP, or DP attention"
            )
    elif view.disaggregation_mode != "prefill" and not is_prefill_cp:
        raise ValueError("HCU MegaMoE requires prefill disaggregation or standalone prefill CP")
    if provider == "deep_gemm":
        if find_spec("deepgemm") is None:
            raise RuntimeError("HCU W4A8 MegaMoE requires the deep_gemm provider package")
    elif find_spec("megamoe") is None:
        raise RuntimeError("HCU standalone MegaMoE requires the megamoe provider package")


def register() -> None:
    """Use official named resolution seams instead of removed ServerArgs methods."""
    global _RESOLUTION_REGISTERED
    from sglang.srt.arg_groups.model_override_base import (
        register_model_override_predicate,
    )
    from sglang.srt.arg_groups.overrides import register_post_process
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from hcu_sglang.disagg.decode_routing import (
        register_hooks as register_decode_routing,
    )

    for target, hook, kind in (
        ("add_cli_args", before_add_cli_args, HookType.BEFORE),
        ("add_cli_args", after_add_cli_args, HookType.AFTER),
        ("from_cli_args", before_from_cli_args, HookType.BEFORE),
        ("from_cli_args", after_from_cli_args, HookType.AFTER),
    ):
        HookRegistry.register(f"sglang.srt.server_args.ServerArgs.{target}", hook, kind)
    HookRegistry.register(
        "sglang.srt.arg_groups.overrides._attention_backend_fa3_fp8_fallback",
        around_qwen4_fa3_fp8_fallback, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.arg_groups.mega_moe_hook.check_mega_moe_compat",
        around_check_mega_moe_compat, HookType.AROUND)
    register_decode_routing()
    if not _RESOLUTION_REGISTERED:
        from hcu_sglang.disagg.glm53_decode_radix import resolve_pd_disaggregation
        from hcu_sglang.mem_cache.gdn_ssm_replay import validate_resolution

        for name, wrapper in (
            ("handle_pd_disaggregation", resolve_pd_disaggregation),
            ("handle_hicache_ratio_default", _cache_resolution),
            ("handle_cache_compatibility", _cache_resolution),
            ("handle_model_specific_adjustments", _model_resolution),
            ("handle_context_parallelism", _context_parallelism),
            ("handle_attention_backend_compatibility", _attention_resolution),
            ("handle_a2a_moe", _moe_resolution),
            ("handle_load_balance_method", _load_balance_resolution),
            ("handle_load_format", _load_format_resolution),
            ("handle_other_validations", validate_resolution),
        ):
            register_resolution_hook(name)(wrapper)
        register_model_override_predicate(lambda _architecture: True)(_hcu_model_defaults)
        register_post_process(_hcu_post_process)
        _RESOLUTION_REGISTERED = True
