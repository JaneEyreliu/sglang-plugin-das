from __future__ import annotations

import json
import math

from sglang.srt.arg_groups.overrides import model_config_of, resolving_view
from sglang.srt.model_executor.cuda_graph_config import Backend
from hcu_sglang.utils.detection import is_hcu


def is_v41(config):
    return getattr(config.hf_config, "model_type", None) == "deepseek_v41"


def validate(server_args):
    try:
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton
    except ImportError:
        from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton

    cfg = resolving_view(server_args)
    checks = (
        (not cfg.disable_radix_cache, "requires --disable-radix-cache"),
        (cfg.disaggregation_mode != "decode", "requires PD decode mode"),
        (cfg.disaggregation_transfer_backend != "mooncake", "requires Mooncake PD transfer"),
        (cfg.pp_size != 1, "requires PP=1"),
        (cfg.attn_cp_size != 1 or cfg.dcp_size != 1 or cfg.enable_prefill_cp, "requires decode CP=1 and DCP=1"),
        (cfg.enable_encoder_swa_bounded_replay, "does not support encoder SWA replay"),
        (cfg.enable_mixed_chunk, "does not support mixed chunk batches"),
        (cfg.cuda_graph_config.decode.backend not in (Backend.DISABLED, Backend.FULL), "requires decode CUDA graphs full or disabled"),
        (cfg.cuda_graph_config.prefill.backend != Backend.DISABLED, "requires --cuda-graph-backend-prefill disabled"),
        (cfg.enable_hierarchical_cache or cfg.enable_unified_cache_external_linker, "cannot share the decode instance with HiCache or an external linker"),
        (cfg.disaggregation_decode_enable_radix_cache, "does not support decode-side radix caching"),
        (cfg.kv_cache_dtype not in ("auto", "fp8_e4m3"), "requires quantized paged KV"),
        (cfg.dsv4_attn_backend == "trtllm" or is_unified_kv_triton(), "requires the separate packed KV layout"),
        (not is_hcu(), "currently requires HCU logical Top-K outputs"),
    )
    for invalid, message in checks:
        if invalid:
            raise ValueError(f"DeepSeek-V4.1 HiSparse {message}.")
    model = model_config_of(server_args)
    if any(ratio not in (0, 1, 2) for ratio in model.compress_ratios):
        raise ValueError("V4.1 HiSparse currently supports C1/C2 compressed KV only")
    try:
        values = json.loads(cfg.hisparse_config or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"Failed to parse hisparse_config: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("V4.1 hisparse_config must be a JSON object")
    ratio = values.get("host_to_device_ratio", 2)
    ratio_error = "V4.1 HiSparse host_to_device_ratio must be finite and >= 1"

    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise ValueError(ratio_error)

    try:
        finite = math.isfinite(ratio)
    except OverflowError as error:
        raise ValueError(ratio_error) from error

    if not finite or ratio < 1:
        raise ValueError(ratio_error)
    buffer_size = values.get("device_buffer_size", 2 * values.get("top_k", 2048))
    top_k = model.hf_config.index_topk
    if (
        isinstance(buffer_size, bool) or not isinstance(buffer_size, int)
        or not top_k <= buffer_size < 32768
        or (cfg.page_size is not None and buffer_size % cfg.page_size)
    ):
        raise ValueError("V4.1 HiSparse device_buffer_size must align to page_size and satisfy index_topk <= size < 32768")
    if cfg.speculative_algorithm is not None:
        from sglang.srt.speculative.ragged_verify import RaggedVerifyMode, read_ragged_verify_mode

        if str(cfg.speculative_algorithm).upper() != "DSPARK":
            raise ValueError("V4.1 HiSparse supports speculative decoding only with DSPARK")
        width = cfg.speculative_num_draft_tokens
        if cfg.speculative_adaptive or read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
            raise ValueError("V4.1 HiSparse DSPARK requires fixed-width static verify without adaptive speculation")
        if width is None or not 2 <= width <= 16 or width * top_k > 8192 or top_k < 64 or top_k % 64:
            raise ValueError("V4.1 HiSparse DSPARK requires verify width 2-16, width * index_topk <= 8192, and index_topk % 64 == 0")


def around_validate(original, server_args):
    cfg = resolving_view(server_args)
    if cfg.enable_hisparse and is_v41(model_config_of(server_args)):
        return validate(server_args)
    return original(server_args)
