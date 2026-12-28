"""Plugin-owned process options, inherited by spawned SGLang workers."""
import os

FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV = "HCU_PLUGIN_FP8_PER_TOKEN_PER_TENSOR_IMPL"
DIFFUSION_FP8_WEIGHT_SCALE_ENV = "HCU_PLUGIN_DIFFUSION_FP8_WEIGHT_SCALE"


def fp8_per_token_per_tensor_impl():
    value = os.environ.get(FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV, "auto").lower()
    if value not in ("auto", "stock", "lightop"):
        raise ValueError(f"{FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV}: invalid backend {value!r}")
    return value


def diffusion_fp8_weight_scale():
    value = os.environ.get(DIFFUSION_FP8_WEIGHT_SCALE_ENV, "auto").strip().lower()
    if value not in ("auto", "per_channel", "per_tensor", "stock"):
        raise ValueError(f"{DIFFUSION_FP8_WEIGHT_SCALE_ENV}: invalid weight scale {value!r}")
    return "per_channel" if value == "auto" else value


LTX_VAE_TILE_PARALLEL_ENV = "HCU_PLUGIN_LTX_VAE_TILE_PARALLEL"
LTX_VAE_TILE_SIZE_ENV = "HCU_PLUGIN_LTX_VAE_TILE_SIZE"
LTX_VAE_TILE_STRIDE_ENV = "HCU_PLUGIN_LTX_VAE_TILE_STRIDE"


def ltx_vae_tiles():
    enabled = os.environ.get(LTX_VAE_TILE_PARALLEL_ENV, "0").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        return None
    if enabled not in {"1", "true", "yes", "on"}:
        raise ValueError(f"{LTX_VAE_TILE_PARALLEL_ENV}: invalid boolean {enabled!r}")
    values = []
    for key, default in ((LTX_VAE_TILE_SIZE_ENV, "384"), (LTX_VAE_TILE_STRIDE_ENV, "320")):
        raw = os.environ.get(key, default).strip()
        if not raw.isdecimal() or int(raw) <= 0 or int(raw) % 32:
            raise ValueError(f"{key} must be a positive multiple of 32, got {raw!r}")
        values.append(int(raw))
    tile, stride = values
    if stride >= tile:
        raise ValueError(f"{LTX_VAE_TILE_STRIDE_ENV} must be smaller than {LTX_VAE_TILE_SIZE_ENV}")
    return tile, stride


MINIMAX_OPT_ENV = "HCU_PLUGIN_MINIMAX_OPT"


def minimax_opt_enabled():
    raw = os.environ.get(MINIMAX_OPT_ENV, "0").lower()
    if raw not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise ValueError(f"{MINIMAX_OPT_ENV}: invalid boolean {raw!r}")
    return raw in {"1", "true", "yes", "on"}


def configure_minimax_opt(value):
    if value is not None:
        os.environ[MINIMAX_OPT_ENV] = "1" if value else "0"


MINIMAX_CP_PACK_PREFILL_SEGMENTS_ENV = "SGLANG_MINIMAX_CP_PACK_PREFILL_SEGMENTS"


def minimax_cp_pack_prefill_segments_enabled():
    return os.environ.get(MINIMAX_CP_PACK_PREFILL_SEGMENTS_ENV, "0") == "1"


def minimax_batch_invariant_router_enabled():
    return os.environ.get("SGLANG_MINIMAX_BATCH_INVARIANT_ROUTER", "0") == "1"


def mori_shared_oai_int8_enabled():
    return os.environ.get("HCU_MORI_SHARED_OAI_INT8", "0") == "1"


def mori_shared_oai_int8_min_rows():
    name = "HCU_MORI_SHARED_OAI_INT8_MIN_ROWS"
    raw = os.environ.get(name, "16")
    if not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return int(raw)


CP_CACHE_LAYER_SPLIT_ENV = "HCU_PLUGIN_CP_CACHE_LAYER_SPLIT"


def cp_cache_layer_split_enabled():
    """Candidate CP selection, inherited by workers; full service remains WIP."""
    raw = os.environ.get(CP_CACHE_LAYER_SPLIT_ENV, "0").lower()
    if raw not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise ValueError(f"{CP_CACHE_LAYER_SPLIT_ENV}: invalid boolean {raw!r}")
    return raw in {"1", "true", "yes", "on"}


def configure_cp_cache_layer_split(value):
    if value is not None:
        os.environ[CP_CACHE_LAYER_SPLIT_ENV] = "1" if value else "0"


CUSTOM_ALL_REDUCE_BACKEND_ENV = "HCU_PLUGIN_CUSTOM_ALL_REDUCE_BACKEND"
CUSTOM_ALL_REDUCE_BACKENDS = ("auto", "native", "aiter", "off")


def custom_all_reduce_backend():
    value = os.environ.get(CUSTOM_ALL_REDUCE_BACKEND_ENV, "auto").lower()
    if value not in CUSTOM_ALL_REDUCE_BACKENDS:
        raise ValueError(f"{CUSTOM_ALL_REDUCE_BACKEND_ENV}: invalid backend {value!r}")
    return value


def configure_custom_all_reduce_backend(value):
    if value is not None:
        if value not in CUSTOM_ALL_REDUCE_BACKENDS:
            raise ValueError(f"Invalid custom all-reduce backend: {value!r}")
        os.environ[CUSTOM_ALL_REDUCE_BACKEND_ENV] = value


def resolved_custom_all_reduce_backend(disabled=False):
    from hcu_sglang.utils.detection import is_hcu
    from sglang.srt.utils import get_bool_env_var
    backend = custom_all_reduce_backend()
    if disabled:
        return "off"
    if backend == "auto" and is_hcu() and get_bool_env_var("SGLANG_USE_AITER_AR", default="false"):
        return "aiter"
    return backend


EP_STATIC_DISPATCH_POLICY_ENV = "HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY"


def ep_static_dispatch_policy():
    value = os.environ.get(EP_STATIC_DISPATCH_POLICY_ENV, "nearest")
    if value not in ("nearest", "locality_fair"):
        raise ValueError(f"Invalid static expert dispatch policy: {value!r}")
    return value


def configure_ep_static_dispatch_policy(value):
    if value is not None:
        if value not in ("nearest", "locality_fair"):
            raise ValueError(f"Invalid static expert dispatch policy: {value!r}")
        os.environ[EP_STATIC_DISPATCH_POLICY_ENV] = value


HY3_SP_ENV = "HCU_PLUGIN_HY3_SP"


def hy3_sp_enabled():
    raw = os.environ.get(HY3_SP_ENV, "0").lower()
    if raw not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise ValueError(f"{HY3_SP_ENV}: invalid boolean {raw!r}")
    return raw in {"1", "true", "yes", "on"}


def configure_hy3_sp(value):
    if value is not None:
        os.environ[HY3_SP_ENV] = "1" if value else "0"


def minimax_opt_from_config(config):
    return minimax_opt_enabled()


def hy3_sp_from_config(config):
    return hy3_sp_enabled()


def register_parallel_options():
    from hcu_sglang.utils.detection import is_hcu
    if not is_hcu():
        return
    from sglang.srt.arg_groups.arg_utils import Derived
    from sglang.srt.arg_groups.fields.parallel import Parallel
    from sglang.srt import runtime_context
    for name, provider in (
        ("minimax_opt", "hcu_sglang.config.minimax_opt_from_config"),
        ("hy3_sp", "hcu_sglang.config.hy3_sp_from_config"),
        ("enable_dsa_prefill_context_parallel", "hcu_sglang.config.dsa_legacy_cp_enabled"),
        ("enable_prefill_context_parallel", "hcu_sglang.config.generic_legacy_cp_enabled"),
        ("dsa_prefill_cp_mode", "hcu_sglang.config.dsa_legacy_cp_mode"),
        ("prefill_cp_mode", "hcu_sglang.config.generic_legacy_cp_mode"),
    ):
        if not hasattr(Parallel, name):
            setattr(Parallel, name, Derived(fn=provider))
    runtime_context._parallel_fields.cache_clear()
    runtime_context._install_parallel_properties()


def _legacy_cp_configured(config):
    return bool(config.enable_prefill_cp and config.cp_strategy is not None)


def dsa_legacy_cp_enabled(config):
    return _legacy_cp_configured(config) and getattr(config, "attention_backend", None) in ("dsa", "dsv4")


def generic_legacy_cp_enabled(config):
    return _legacy_cp_configured(config) and not dsa_legacy_cp_enabled(config)


def dsa_legacy_cp_mode(config):
    if not _legacy_cp_configured(config):
        return "round-robin-split"
    return {"zigzag": "in-seq-split", "interleave": "round-robin-split"}[config.cp_strategy]


def generic_legacy_cp_mode(config):
    if not _legacy_cp_configured(config):
        return "in-seq-split"
    return {"zigzag": "in-seq-split", "interleave": "round-robin-split"}[config.cp_strategy]


GLM5_DISABLE_DECODE_ALT_STREAM_ENV = "HCU_PLUGIN_GLM5_DISABLE_DECODE_ALT_STREAM"


def glm5_disable_decode_alt_stream():
    raw = os.environ.get(GLM5_DISABLE_DECODE_ALT_STREAM_ENV, "0").lower()
    if raw not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise ValueError(f"{GLM5_DISABLE_DECODE_ALT_STREAM_ENV}: invalid boolean {raw!r}")
    return raw in {"1", "true", "yes", "on"}


def glm5_decode_single_stream_enabled():
    if not glm5_disable_decode_alt_stream():
        return False

    from hcu_sglang.utils.detection import is_hcu
    from sglang.srt.runtime_context import get_disagg

    return is_hcu() and get_disagg().disaggregation_mode == "decode"


DEEPEP_DISABLE_RECV_HOOK_ENV = "HCU_PLUGIN_DEEPEP_DISABLE_RECV_HOOK"


def deepep_disable_recv_hook():
    raw = os.environ.get(DEEPEP_DISABLE_RECV_HOOK_ENV, "0").lower()
    if raw not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
        raise ValueError(f"{DEEPEP_DISABLE_RECV_HOOK_ENV}: invalid boolean {raw!r}")
    return raw in {"1", "true", "yes", "on"}
