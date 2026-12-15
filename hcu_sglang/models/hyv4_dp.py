def requested(cfg):
    return cfg.enable_dp_attention or cfg.attn_dp_size > 1


def active():
    from sglang.srt.runtime_context import get_parallel
    return get_parallel().attn_dp_enabled


def validate_profile(cfg, *, flash=False):
    capacity = getattr(cfg, "max_running_requests", None)
    if capacity is not None and capacity < 8:
        raise ValueError("HY4 DP8 requires max_running_requests >= 8 before per-rank division")
    if not (
        cfg.attn_dp_size == 8
        and cfg.tp_size == cfg.ep_size == 8
        and cfg.dp_size == 1
        and cfg.moe_dense_tp_size == 1
        and cfg.moe_a2a_backend == "deepep"
        and cfg.attn_cp_size == cfg.dcp_size == cfg.pp_size == 1
        and not cfg.enable_prefill_cp
        and cfg.speculative_algorithm in (None, "DFLY")
        # PD is supported on the decode role only; prefill keeps CP8/EP8.
        and cfg.disaggregation_mode in ("null", "decode")
        and cfg.language_model_only
        and not cfg.enable_dsa_cache_layer_split
        and cfg.deepep_mode in ("normal", "low_latency")
    ):
        raise ValueError("HY4 DP requires text-only TP8/DP8/EP8, DeepEP, dense TP1, CP1/DCP1/PP1, without PD prefill or cache sharding")
    if cfg.speculative_algorithm == "DFLY" and not (
        cfg.enable_dp_lm_head
        and cfg.kv_cache_dtype in ("auto", "bfloat16", "fp8_e4m3")
        and cfg.dtype in ("auto", "bfloat16")
        and cfg.disable_prefill_cuda_graph
    ):
        raise ValueError("HY4 DP8 DFLY requires DP lm_head, BF16 dtype, BF16/E4M3 KV, and prefill graph disabled")


def prepare(batch, rows):
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    if torch.cuda.is_current_stream_capturing():
        batch.hy4_dp_token_counts = (rows,) * parallel.tp_size
        return
    counts = [None] * parallel.tp_size
    dist.all_gather_object(counts, rows, group=parallel.tp_group.cpu_group)
    batch.hy4_dp_token_counts = tuple(counts)


def gather(x, batch):
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    counts = batch.hy4_dp_token_counts
    if counts[parallel.tp_rank] != x.shape[0]:
        raise ValueError("HY4 Engram local rows do not match the published DP layout")
    width = max(counts)
    if width == 0:
        return x.new_empty((0, *x.shape[1:]))
    local = x.new_zeros((width, *x.shape[1:]))
    local[:x.shape[0]].copy_(x)
    output = x.new_empty((parallel.tp_size * width, *x.shape[1:]))
    dist.all_gather_into_tensor(output, local, group=parallel.tp_group.device_group)
    if all(n == width for n in counts):
        return output
    return torch.cat([output[i * width:i * width + n] for i, n in enumerate(counts)], dim=0)


def shard(x, rows, batch):
    from sglang.srt.runtime_context import get_parallel
    rank = get_parallel().tp_rank
    counts = batch.hy4_dp_token_counts
    if counts[rank] != rows or sum(counts) != x.shape[0]:
        raise ValueError("HY4 Engram projection rows do not match the published DP layout")
    return x.narrow(0, sum(counts[:rank]), rows).contiguous()


_hooks_registered = False
_uniform_graph_logged = False


def _needs_uniform_dp_graph_bs(runner) -> bool:
    if runner.require_mlp_tp_gather or not active():
        return False
    target = getattr(runner.model_runner, "model", None)
    inner = getattr(target, "language_model", target)
    body = getattr(inner, "model", None)
    return getattr(body, "engram_hasher", None) is not None


def _around_uniform_dp_graph_call(original, self, forward_batch, *args, **kwargs):
    global _uniform_graph_logged
    counts = getattr(forward_batch, "hy4_dp_global_num_tokens", None)
    if counts is None or not _needs_uniform_dp_graph_bs(self):
        return original(self, forward_batch, *args, **kwargs)
    if not _uniform_graph_logged and counts and max(counts) != forward_batch.batch_size:
        import logging
        logging.getLogger(__name__).info(
            "HY4-Flash DP uniform CUDA graph bs active: local_bs=%d global_counts=%s",
            forward_batch.batch_size,
            counts,
        )
        _uniform_graph_logged = True
    prev_orig = forward_batch.original_global_num_tokens_cpu
    forward_batch.original_global_num_tokens_cpu = counts
    self.require_mlp_tp_gather = True
    try:
        return original(self, forward_batch, *args, **kwargs)
    finally:
        self.require_mlp_tp_gather = False
        forward_batch.original_global_num_tokens_cpu = prev_orig


def register_hooks():
    global _hooks_registered
    if _hooks_registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.can_run_graph",
        _around_uniform_dp_graph_call,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.load_batch",
        _around_uniform_dp_graph_call,
        HookType.AROUND,
    )
    _hooks_registered = True
