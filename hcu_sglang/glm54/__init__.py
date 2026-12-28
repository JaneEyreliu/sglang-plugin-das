def gfx938(device=None):
    import torch

    return (
        bool(torch.version.hip)
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx938"
    )


def gfx936(device=None):
    import torch

    return (
        bool(torch.version.hip)
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx936"
    )


def humming_config(arch):
    from pathlib import Path

    return (
        Path(__file__).resolve().parents[1]
        / "layers"
        / "quantization"
        / f"tuned_config_{arch}.json"
    )


def selected_humming_config(arch, cu):
    from humming.tune.hcu_config import get_config_manager

    manager = get_config_manager()
    configured = manager.configured_path()
    if configured:
        manager.get_external(arch, cu, config_path=configured)
        return configured
    bundled = humming_config(arch)
    profile = manager.get_external(arch, config_path=bundled)
    return str(bundled) if profile.num_cu == cu else None


def register():
    import os

    from hcu_sglang.hook_guard import register_around_once

    from . import draft_prefill
    from .lm import compute, prepare, scope
    from .ops import UK_AG_OVERLAP, blend, uk_scope

    if draft_prefill.ENABLED:
        register_around_once(
            "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._run_draft_extend_for_prefill",
            draft_prefill.draft_scope,
        )

    if UK_AG_OVERLAP:
        register_around_once(
            "sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA.forward",
            uk_scope,
        )

    if os.environ.get("RSI_TRACE_TOPK") == "1":
        from .topk import start_trace, stop_trace

        scheduler = "sglang.srt.managers.scheduler_components.profiler_manager.SchedulerProfilerManager."
        torch_profile = "sglang.srt.observability.profile_utils._ProfilerTorch."
        register_around_once(scheduler + "_start_profile", start_trace)
        register_around_once(scheduler + "_stop_profile", stop_trace)
        register_around_once(torch_profile + "start", start_trace)
        register_around_once(torch_profile + "stop", stop_trace)

    register_around_once("sglang.srt.models.glm_loop.blend_cycle_output", blend)
    register_around_once(
        "sglang.srt.models.glm_loop.GlmLoopForConditionalGeneration.post_load_weights",
        prepare,
    )
    target = "sglang.srt.layers.logits_processor.LogitsProcessor."
    register_around_once(target + "_get_logits", scope)
    register_around_once(target + "_compute_lm_head", compute)
