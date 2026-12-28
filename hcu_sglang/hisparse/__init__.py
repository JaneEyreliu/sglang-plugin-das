from hcu_sglang.utils.detection import is_hcu


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.hisparse import config, integration

    for target, wrapper in (
        ("sglang.srt.arg_groups.hisparse_hook.validate_hisparse", config.around_validate),
        ("sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_token_to_kv_pool_allocator", integration.around_build_allocator),
        ("sglang.srt.model_executor.model_runner.ModelRunner.maybe_init_hisparse_coordinator", integration.around_init_coordinator),
        ("sglang.srt.model_executor.model_runner.ModelRunner._prepare_eager_forward_batch", integration.around_prepare_eager),
        ("sglang.srt.model_executor.model_runner.ModelRunner._forward_raw", integration.around_forward_raw),
        ("sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_prepare", integration.around_capture_prepare),
    ):
        HookRegistry.register(target, wrapper, HookType.AROUND)
