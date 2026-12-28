from hcu_sglang.utils.detection import is_hcu


def _around(implementation):
    def hook(original, *args, **kwargs):
        if not is_hcu():
            return original(*args, **kwargs)
        return implementation(*args, **kwargs)
    return hook


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.layers.moe import topk_source as T, hash_topk_source as H
    for name in ("forward_hcu_mega_gate", "_hcu_mega_gate_routing_supported", "record_mega_gate_output"):
        previous = getattr(T.N.TopK, name, None)
        implementation = getattr(T.TopK, name)
        if previous is not None and previous is not implementation:
            raise RuntimeError(f"TopK.{name} already exists; re-review the routing contract")
        setattr(T.N.TopK, name, implementation)
    targets = [
        ("sglang.srt.layers.moe.topk.fused_topk", T.fused_topk),
        ("sglang.srt.layers.moe.topk.grouped_topk_gpu", T.grouped_topk_gpu),
        ("sglang.srt.layers.moe.topk._biased_grouped_topk_postprocess", T._biased_grouped_topk_postprocess),
        ("sglang.srt.layers.moe.topk.biased_grouped_topk_gpu", T.biased_grouped_topk_gpu),
        ("sglang.srt.layers.moe.topk._post_process_topk_ids", T._post_process_topk_ids),
        ("sglang.srt.layers.moe.topk.select_experts", T.select_experts),
        ("sglang.srt.layers.moe.topk.can_postprocess_precomputed_topk", T.can_postprocess_precomputed_topk),
        ("sglang.srt.layers.moe.topk.TopK.__init__", T.TopK.__init__),
        ("sglang.srt.layers.moe.topk.TopK.forward_cuda", T.TopK.forward_cuda),
        ("sglang.srt.layers.moe.topk.TopK.forward_npu", T.TopK.forward_npu),
        ("sglang.srt.layers.moe.hash_topk.HashTopK.__init__", H.HashTopK.__init__),
        ("sglang.srt.layers.moe.hash_topk.HashTopK.forward", H.HashTopK.forward),
    ]
    for target, implementation in targets:
        HookRegistry.register(target, _around(implementation), HookType.AROUND)
