# SPDX-License-Identifier: Apache-2.0
from contextvars import ContextVar

_IN_DRAFT_LOAD = ContextVar("hcu_weight_cache_in_draft_load", default=False)


def around_ipc_load(original_fn, loader, *, model_config, device_config):
    model_arch = (getattr(model_config.hf_config, "architectures", None) or [""])[0]
    model_type = getattr(model_config.hf_config, "model_type", None)
    if model_type not in ("deepseek_v41", "deepseek_v4") and model_arch not in ("DeepseekV41ForCausalLM", "DeepseekV4ForCausalLM"):
        return original_fn(loader, model_config=model_config, device_config=device_config)
    from .client import ChannelwiseIpcLoader
    from .protocol import _hcu_channelwise_fp8_round_trips_via_ipc, is_hcu_dsv41_w4a8_ipc

    method, config = loader._resolve_engine_quant(model_config)
    if not ((method == "compressed-tensors" and _hcu_channelwise_fp8_round_trips_via_ipc(config)) or is_hcu_dsv41_w4a8_ipc(method, config, model_arch)):
        return original_fn(loader, model_config=model_config, device_config=device_config)
    client = ChannelwiseIpcLoader(load_config=loader.load_config, socket_path=loader.socket_path,
                                  weight_cache_mode=loader.weight_cache_mode,
                                  fallback_loader_cls=loader._fallback_loader_cls,
                                  fallback_load_format=loader._fallback_load_format)
    model = client.load_model(model_config=model_config, device_config=device_config)
    loader.preloaded_weights_bytes = client.preloaded_weights_bytes
    return model


def around_model_runner_load_model(original_fn, self, *args, **kwargs):
    if getattr(self, "is_draft_worker", False):
        token = _IN_DRAFT_LOAD.set(True)
        try:
            return original_fn(self, *args, **kwargs)
        finally:
            _IN_DRAFT_LOAD.reset(token)
    return original_fn(self, *args, **kwargs)


def around_maybe_enable_ipc_weight_cache(original_fn, *, load_config):
    if _IN_DRAFT_LOAD.get():
        load_config.weight_cache_mode = "off"
        load_config.weight_cache_socket = None
        return None
    return original_fn(load_config=load_config)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if is_hcu():
        HookRegistry.register("sglang.srt.weight_cache.ipc_loader.IpcModelLoader.load_model",
                              around_ipc_load, HookType.AROUND)
        HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model",
                              around_model_runner_load_model, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner_components.load_model_utils.maybe_enable_ipc_weight_cache",
            around_maybe_enable_ipc_weight_cache, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.maybe_enable_ipc_weight_cache",
            around_maybe_enable_ipc_weight_cache, HookType.AROUND)
