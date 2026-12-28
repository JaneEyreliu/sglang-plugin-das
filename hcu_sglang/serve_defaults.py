# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys

from hcu_sglang import recipes

logger = logging.getLogger(__name__)

_ALIASES = {
    "--model-path": ("--model",),
    "--tp-size": ("--tp", "--tensor-parallel-size"),
    "--ep-size": ("--ep", "--expert-parallel-size"),
    "--pp-size": ("--pp", "--pipeline-parallel-size"),
    "--dcp-size": ("--decode-context-parallel-size",),
}


def _option(args, name, default=None):
    names = (name, *_ALIASES.get(name, ()))
    value = default
    for i, arg in enumerate(args):
        key, sep, inline = arg.partition("=")
        if key not in names:
            continue
        if sep:
            value = inline
        elif i + 1 < len(args):
            value = args[i + 1]
    return value


def apply_qwen4_serve_defaults(argv=None):
    return recipes.apply(argv=argv, restart=argv is None)


_GLM53_BASE = {
    "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
    "SGLANG_USE_LIGHTOP": "1",
    "SGLANG_ROCM_USE_AITER_MOE": "0",
    "ALLREDUCE_STREAM_WITH_COMPUTE": "1",
    "SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT": "120",
}

_FLASH_DEFAULTS = {
    "W8A8_SUPPORT_METHODS": "3",
    "SGLANG_ROCM_USE_AITER_TILELANG_MHC": "1",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "1",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "1",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
    "SGLANG_OPT_SWIGLU_CLAMP_FUSION": "0",
    "SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP": "1",
    "SGLANG_USE_FUSED_RMS_QUANT": "1",
    "SGLANG_USE_FUSED_SILU_MUL_QUANT": "1",
    "SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT": "1",
    "SGLANG_DSA_ENABLE_MTP_PRECOMPUTE_METADATA": "0",
    "SGLANG_DSA_KPOOL_LIGHTOP_TOPK": "1",
}


def _glm53_family(config, args):
    if not isinstance(config, dict):
        return None
    text = config.get("text_config") or config
    if not isinstance(text, dict):
        return None
    model_type = text.get("model_type") or config.get("model_type")
    shape = text.get("hidden_size"), text.get("n_routed_experts")
    flash = model_type in ("glm5_next", "glm5v_next", "glm5next_text", "glm5_next_text")
    if flash:
        if shape != (4096, 288) or text.get("index_kpool", 4) != 4 or text.get("qk_rope_head_dim", 0) != 0:
            return None
    elif model_type != "glm_moe_dsa" or shape != (6144, 256) or text.get("num_hidden_layers") != 78:
        return None
    quant = (config.get("quantization_config") or text.get("quantization_config")
             or config.get("compression_config") or text.get("compression_config") or {})
    if not isinstance(quant, dict):
        return None
    method = quant.get("quant_method") or _option(args, "--quantization")
    if flash and not method and "--encoder-only" in args:
        return "glm53-flash-encoder"
    if flash and method in ("slimquant_w4a8", "slimquant_w4a8_marlin"):
        return "glm53-flash-w4a8"
    if flash and method == "w8a8_int8":
        return "glm53-flash-int8"
    if method not in ("compressed-tensors", "compressed_tensors"):
        return None
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        return None
    formats = set()
    for group in groups.values():
        if not isinstance(group, dict):
            return None
        weight, act = group.get("weights"), group.get("input_activations")
        if not isinstance(weight, dict) or not isinstance(act, dict):
            return None
        if (weight.get("strategy") != "channel" or weight.get("dynamic", False)
                or act.get("strategy") != "token" or act.get("dynamic") is not True
                or act.get("num_bits") != 8 or weight.get("type") != act.get("type")):
            return None
        if weight.get("type") not in ("int", "float") or weight.get("num_bits") not in (4, 8):
            return None
        formats.add((weight["type"], weight["num_bits"]))
    if formats == {("float", 8)}:
        return "glm53-flash-fp8" if flash else "glm53-fp8"
    if flash and formats == {("int", 8)}:
        return "glm53-flash-int8"
    if ("int", 4) in formats and formats <= {("int", 4), ("int", 8)}:
        return "glm53-flash-w4a8" if flash else "glm53-w4a8"
    return None


def _glm53_defaults(family, args):
    defaults = dict(_GLM53_BASE)
    role = _option(args, "--disaggregation-mode", "null")
    pd = role in ("prefill", "decode")
    prefill = role == "prefill"
    backend = _option(args, "--moe-a2a-backend")
    ep = int(_option(args, "--ep-size", 1))
    dp = int(_option(args, "--attn-dp-size", 1))
    if "--enable-dp-attention" in args:
        dp = max(dp, int(_option(args, "--dp-size", 1)))
    distributed = pd or ep > 1 or dp > 1 or backend in ("deepep", "megamoe")
    if int(_option(args, "--dcp-size", 1)) > 1:
        defaults["SGLANG_DSA_FUSE_TOPK"] = "0"
    elif distributed:
        defaults["SGLANG_DSA_FUSE_TOPK"] = "1"
    if prefill:
        defaults["SGLANG_ENABLE_PP_SPEC"] = "0"
    if "--encoder-only" in args:
        return defaults
    if family.startswith("glm53-flash-"):
        defaults.update(_FLASH_DEFAULTS)
        if family == "glm53-flash-fp8":
            if ep > 1 or pd:
                defaults.update(SGLANG_USE_FP8_W8A8_MOE="1", SGLANG_USE_DEEPGEMM_MOE="1")
            if not prefill:
                defaults["SGLANG_KDA_USE_TILELANG_VERIFY"] = "1"
                if os.environ.get("SGLANG_KDA_USE_TILELANG_VERIFY", "1").lower() in (
                    "1", "true", "yes", "y", "on"
                ):
                    defaults["SGLANG_KDA_REPLAYSSM_DEFER_COMMIT"] = "1"
        else:
            defaults.update(
                SGLANG_USE_DEEPGEMM_MOE="1",
                SGLANG_INT8_DEEPGEMM_ASM="1",
                SGLANG_USE_LIGHTOP_PREFILL_DEQUANT="1",
                SGLANG_REUSE_W8A8_INT8_EP_MOE_WORKSPACE="65536",
                SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER="1",
                SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON="1",
                SGLANG_GET_LAST_LOC="1",
            )
            if family == "glm53-flash-w4a8":
                defaults["HCU_SLIMQUANT"] = "0"
        return defaults
    defaults["SGLANG_HCU_USE_LIGHTOP_ROPE"] = "1"
    if family == "glm53-fp8":
        defaults.update(
            SGLANG_USE_FP8_W8A8_MOE="1",
            SGLANG_USE_DEEPGEMM_MOE="1",
            SGLANG_GLM_HCU_GEMM="1",
            SGLANG_HCU_GLM_CT_BF16_ROUTER="1",
        )
        if prefill and int(_option(args, "--pp-size", 1)) == 1:
            defaults["SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD"] = "1"
        return defaults
    defaults.update(HCU_W4A8_MOE="native", SGLANG_HCU_W8A8_USE_LIGHTOP="1")
    if not distributed:
        defaults.update(
            SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE="1",
            SGLANG_W4A8_TPMOE_BACKEND="lightop",
            SGLANG_DSA_MQA_SPLIT_BY_SEQ="1",
            SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK="1",
        )
        return defaults
    defaults.update(
        SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE="0",
        SGLANG_HCU_GLM_CT_BF16_ROUTER="1",
        SGLANG_LIGHTOP_KVALLOC_KERNEL="1",
        SGLANG_LIGHTOP_TOPK="1",
    )
    if prefill:
        defaults.update(
            SGLANG_GLM_OPT_PREFILL="1",
            SGLANG_DSA_HCU_REUSE_SORTED_TOPK="1",
            SGLANG_HCU_W4A8_SHARED_OVERLAP="1",
        )
    else:
        defaults.update(
            SGLANG_GLM_OPT_DECODE="1",
            SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK="1",
            SGLANG_HCU_DRAFT_CONCAT="1",
            SGLANG_LIGHTOP_MLA_KV_FUSED="1",
            SGLANG_LIGHTOP_FUSION_PHASES="verify,draft_decode,draft_extend",
        )
    if backend == "megamoe" or (prefill and backend is None):
        defaults.update(
            SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE="1",
            SGLANG_HCU_MEGA_MOE_RUNTIME="megamoe",
            MEGAMOE_DCU_PEER_MEMORY="ipc",
            SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="32768",
            SGLANG_USE_DEEPGEMM_MOE="1",
        )
    elif backend in (None, "deepep"):
        defaults["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] = "256"
        mode = _option(args, "--deepep-mode", "normal" if prefill else "auto")
        if mode in ("auto", "normal"):
            defaults["SGLANG_USE_W4A8_CONTIGUOUS_HIPC"] = "1"
        if mode in ("auto", "low_latency"):
            defaults["SGLANG_USE_W4A8_MASKED_HIPC"] = "1"
    return defaults


def apply_glm53_serve_defaults(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    model_path = _option(args, "--model-path")
    if not model_path and args[:1] == ["serve"] and len(args) > 1 and not args[1].startswith("-"):
        model_path = args[1]
    if not model_path:
        return {}
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    family = _glm53_family(config, args)
    if not family:
        return {}
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return {}
    defaults = _glm53_defaults(family, args)
    applied = {}
    for name, value in defaults.items():
        if name not in os.environ:
            os.environ.setdefault(name, value)
            applied[name] = value
    logger.info("HCU %s serve settings: %s", family, {
        name: (os.environ[name], "default" if name in applied else "environment")
        for name in defaults
    })
    return applied
