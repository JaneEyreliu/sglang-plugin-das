# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep HCU hook registration from flooding startup logs with tracebacks.

SGLang resolves every registered target lazily inside
``HookRegistry._apply_target()`` and ``apply_hooks()`` logs a full traceback per
unresolvable target. The HCU plugin registers hooks for optional surfaces --
multimodal / video-generation pipelines, CuTeDSL-only kernels and upstream
private helpers that get renamed between revisions -- so one startup can emit
hundreds of tracebacks whose only meaning is "this optional target is not
present in the current build".

Measured on the 2026-11-09 Qwen3.8-Flash-Next PD run against official v0.5.22:
226 tracebacks, 210 of them ``Failed to apply hooks to <target>`` over 15
targets x 7 processes. 14 of those 15 targets are multimodal/video-generation
surfaces that a text model never loads.

This module wraps ``HookRegistry._apply_target`` once per process so that an
unresolvable target is skipped and reported once in a summary line at INFO,
instead of one traceback per target per process.

``HCU_HOOK_GUARD=0`` restores the unguarded behaviour for debugging.

Why wrap ``_apply_target`` instead of ``register``: resolution is attempted
first and only a *failed* attempt is diverted. Every target that does resolve
takes the original code path unchanged, so the guard cannot skip a hook that
would otherwise have been applied -- which a pre-resolution filter could, since
some target modules only become importable after every plugin has registered.
Registration itself is untouched, so ``HookRegistry._hooks`` still lists exactly
what the plugin declared and the target-contract tooling keeps working.

Scope note: this guard deliberately does not merge or drop the pairs of AROUND
hooks SGLang flags with its "Multiple AROUND hooks" notice. Those pairs wrap
mutually exclusive or complementary runner-backend paths (``w8a8_lightop`` vs
``w8a8_aiter``, marlin vs aiter for unquantized MoE), and every one of them
falls back to ``original(...)`` when its gate misses, so chain order cannot drop
a call. What it does do is *silence the notice for the pairs audited to be
safe*, so a genuinely risky future duplicate stands out. See ``SAFE_AROUND_PAIRS``.
"""

from __future__ import annotations

import logging
import os
from importlib import import_module
from threading import RLock

logger = logging.getLogger(__name__)

# Targets where this plugin intentionally registers two AROUND wrappers, both of
# which call ``original(...)`` when their own gate misses, so the inner wrapper
# is never bypassed. Audited 2026-11-10; each entry names the pair and why it is
# safe. SGLang's "Multiple AROUND hooks" warning is suppressed for exactly these
# targets and nothing else -- a new duplicate elsewhere still warns.
_LM_HEAD = "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head"
_M31_MOE = "sglang.srt.models.minimax_m3.MiniMaxM3MoE.forward_deepep"
_M31_DECODE = "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2._forward_decode"

SAFE_AROUND_PAIRS: dict[str, str] = {
    "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.prepare_paged_mha_query":
        "outer descale fill always calls through first; inner keeps unscaled BF16 queries "
        "for FP8 KV without RoPE and delegates otherwise",
    "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend.init_forward_metadata":
        "GLM layer-split page setup always delegates; only empty HCU target verification "
        "builds metadata locally",
    "hcu_sglang.layers.attention.glm5_next.dsa_backend.NativeSparseAttnBackend.init_forward_metadata":
        "GLM layer-split page setup always delegates to the same empty-verify guard "
        "as the SGLang DSA backend",
    "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8MoEMethod.process_weights_after_loading":
        "LightOp runner vs use_int8_w8a8_deepgemm (DeepGEMM runner plus DeepEP); "
        "both delegate on other routes",
    _LM_HEAD:
        "optional GEMM provider gets first refusal on bias-free BF16, then GLM skinny "
        "GEMM without FP32 vs channelwise FP8 with FP32; all delegate for out buffers",
    "sglang.srt.model_executor.model_runner.ModelRunner.load_model":
        "draft cache context surrounds the original load; GEMM conversion runs after it returns",
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore._get_hybrid_page_component_keys":
        "only hcu_qwen_schema uses packed keys; other pools reach CPU cache layout "
        "dispatch, which delegates off HCU",
    "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_linear_kv_pool":
        "MHA class substitution always delegates; GLM FP8 index context wraps the build "
        "and resets in finally",
    "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost._backup_from_device_per_layer":
        "packed draft backup skips non-owners and passes an owner view as non-draft; "
        "other backups retain GLM draft remapping and delegate",
    "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost.load_to_device_per_layer":
        "packed draft load skips non-owners and passes an owner view as non-draft; "
        "other loads retain GLM draft remapping and delegate",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward":
        "out_proj scheme must be dynamic symmetric W8A8Int8 vs W8A8Fp8 with FP8 "
        "prequantized input; both delegate on misses",
    "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.forward":
        "INT8 and FP8 RMS contexts select compatible QKV/FFN projections independently; "
        "both always delegate and reset their own context",
    "sglang.srt.models.qwen3_5.Qwen3_5LinearDecoderLayer.forward":
        "INT8 and FP8 RMS contexts select compatible GDN/FFN projections independently; "
        "both always delegate and reset their own context",
    "sglang.srt.models.qwen2_moe.Qwen2MoeMLP.forward":
        "SiLU down_proj uses dynamic symmetric INT8 vs FP8-capable float8 weights; "
        "both delegate on misses",
    _M31_DECODE:
        "HiSparse verification consumes published lengths before window allocation; "
        "other batches delegate to the length consumer wrapping normal decode",
    _M31_MOE:
        "normal dispatch for extend/split prefill vs low latency for decode/verify; "
        "both delegate on misses and optional layer diagnostics always call through",
    "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors."
    "CompressedTensorsConfig.get_moe_scheme":
        "W4A8 channel-INT4/token-INT8 selection and W8A8-INT8 fallback have "
        "disjoint weight-bit predicates; both miss-cases retain original",
    "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8MoEMethod.apply":
        "lightop gate (_requested_lightop) and aiter gate (_use_aiter_runner) are "
        "mutually exclusive; both miss-cases return original(...)",
    "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8MoEMethod.create_moe_runner":
        "same lightop/aiter pair; lightop and aiter each delegate when their "
        "backend gate misses",
    "sglang.srt.layers.quantization.w8a8_fp8.W8A8FP8MoEMethod.apply":
        "same lightop/aiter pair; both miss-cases return original(...)",
    "sglang.srt.layers.quantization.w8a8_fp8.W8A8FP8MoEMethod.create_moe_runner":
        "same lightop/aiter pair; both miss-cases return original(...)",
    "sglang.srt.layers.quantization.unquant.UnquantizedFusedMoEMethod.forward_cuda":
        "marlin wrapper additionally requires layer._marlin_w16a16_moe_packed and "
        "the aiter wrapper requires its own gate; both miss-cases call original",
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_w8a8_fp8_moe.CompressedTensorsW8A8Fp8MoE.apply_weights":
        "lightop channelwise gate vs aiter gate, both fall through to original",
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_w8a8_fp8_moe.CompressedTensorsW8A8Fp8MoE."
    "process_weights_after_loading":
        "MegaMoE owns its expert packing before LightOp/DeepEP preprocessing; other routes delegate",
    "sglang.srt.arg_groups.parallel_hook.handle_eplb_and_dispatch":
        "placement and integration each call original(server_args) first, then "
        "apply their own validation; neither can skip the other",
}

# Target -> exception type name that made it unresolvable, in encounter order.
_skipped: dict[str, str] = {}
_installed = False
_registration_lock = RLock()


def register_around_once(target, hook):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    entries = getattr(HookRegistry, "_hooks", {}).get(target, ())
    if not any(fn is hook and kind == HookType.AROUND for kind, fn, _ in entries):
        HookRegistry.register(target, hook, HookType.AROUND)


def register_once(callback, *, guard_targets=False) -> None:
    hook_registry = import_module("sglang.srt.plugins.hook_registry")
    registry = hook_registry.HookRegistry
    with _registration_lock:
        state = vars(registry).get("_hcu_registration")
        hooks = vars(registry).get("_hooks")
        if state in ("complete", "failed") and hooks is not None:
            anchor = registry._hcu_registration_anchor
            if anchor is not None and hooks.get(anchor[0]) is not anchor[1]:
                state = None
        if state == "failed":
            raise RuntimeError("Cannot repeat failed HCU hook registration in this process")
        if state:
            return
        registry._hcu_registration = "running"
        try:
            if guard_targets:
                install()
            elif os.environ.get("HCU_HOOK_GUARD", "1") != "0":
                _install_known_pair_filter(hook_registry)
            callback()
        except BaseException:
            registry._hcu_registration = "failed" if hooks is None or hooks else None
            raise
        finally:
            registry._hcu_registration_anchor = next(iter(hooks.items()), None) if hooks else None
        registry._hcu_registration = "complete"


def _report() -> None:
    """Emit one summary line per failure kind for targets this build lacks.

    Logged at WARNING, not INFO: ``register()`` runs before SGLang configures
    logging, so an INFO record emitted from this phase is dropped by the root
    logger's last-resort handler and the operator sees nothing at all. WARNING
    survives that window and still reads as a notice rather than an error.
    """
    if not _skipped:
        return
    grouped: dict[str, list[str]] = {}
    for target, reason in _skipped.items():
        grouped.setdefault(reason, []).append(target)
    for reason, targets in grouped.items():
        logger.warning(
            "hcu hook guard: skipped %d hook target(s) absent in this SGLang "
            "build (%s): %s",
            len(targets),
            reason,
            ", ".join(targets),
        )
    _skipped.clear()


class _KnownPairFilter(logging.Filter):
    """Drop the "Multiple AROUND hooks" notice for audited-safe targets only.

    Filters on the exact message prefix plus the target name, so an unrelated
    warning from the same logger still gets through. Enabled by default because
    the pairs it hides are audited; ``HCU_HOOK_KNOWN_PAIRS=0`` restores them.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        prefix = "Multiple AROUND hooks on '"
        if not message.startswith(prefix):
            return True
        target, sep, detail = message[len(prefix):].partition("' (")
        if not sep or target not in SAFE_AROUND_PAIRS:
            return True
        plugin = "hcu_minimax_m31" if target in (_M31_MOE, _M31_DECODE) else "hcu"
        source = f"plugin={plugin}, dist=hcu-sglang-plugin"
        counts = (2, 3) if target in (_LM_HEAD, _M31_MOE) else (2,)
        return not any(
            detail == f"{count} hooks, from: {', '.join([source] * count)}). "
            "If any AROUND hook skips calling original_fn, inner hooks will be bypassed."
            for count in counts
        )


def _install_known_pair_filter(registry_module) -> None:
    """Attach the filter to the SGLang hook_registry logger once."""
    if os.environ.get("HCU_HOOK_KNOWN_PAIRS", "1") == "0":
        logger.debug("hcu hook guard: known-pair silencing disabled")
        return
    hook_logger = logging.getLogger(registry_module.__name__)
    if any(isinstance(f, _KnownPairFilter) for f in hook_logger.filters):
        return
    hook_logger.addFilter(_KnownPairFilter())


def install() -> None:
    """Install the guard once per process; no-op when disabled."""
    global _installed
    if _installed:
        return
    if os.environ.get("HCU_HOOK_GUARD", "1") == "0":
        logger.warning("hcu hook guard disabled by HCU_HOOK_GUARD=0")
        return

    from sglang.srt.plugins import hook_registry

    _install_known_pair_filter(hook_registry)

    registry = hook_registry.HookRegistry
    # Both members are classmethods in SGLang, so attribute access yields a
    # *bound* method. Reach through __func__ for the raw callable, otherwise
    # re-invoking with cls would bind it twice.
    raw_apply_target = registry.__dict__["_apply_target"].__func__
    raw_apply_hooks = registry.__dict__["apply_hooks"].__func__
    if getattr(raw_apply_target, "_hcu_guarded", False):
        return

    def guarded_apply_target(cls, target, hooks):
        try:
            return raw_apply_target(cls, target, hooks)
        except Exception as exc:
            _skipped[target] = type(exc).__name__
            logger.debug("hcu hook guard: skip %s (%s)", target, exc)
            return None

    def guarded_apply_hooks(cls):
        try:
            return raw_apply_hooks(cls)
        finally:
            _report()

    guarded_apply_target._hcu_guarded = True
    registry._apply_target = classmethod(guarded_apply_target)
    registry.apply_hooks = classmethod(guarded_apply_hooks)
    _installed = True
    logger.debug("hcu hook guard installed")
