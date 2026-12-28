# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from hcu_sglang.utils.detection import is_hcu


def around_kpool_head_gate(original, *args, **kwargs):
    from sglang.srt.environ import envs

    if envs.SGLANG_HCU_KPOOL_EAGER_HEAD_GATE.get():
        original = getattr(original, "_torchdynamo_orig_callable", original)
    return original(*args, **kwargs)


def after_init_draft_attention_backend(result, worker):
    from sglang.srt.runtime_context import get_spec

    from hcu_sglang.glm5_next_policy import (
        get_glm5_next_runtime_args,
        is_glm5_flash_channel_fp8,
    )
    from hcu_sglang.layers.attention.current_dsa.backend import DeepseekSparseAttnBackend
    from hcu_sglang.speculative_vp.config import vp_size

    backend = worker.draft_extend_attn_backend
    if not isinstance(backend, DeepseekSparseAttnBackend):
        return result
    target = worker.target_worker.model_runner
    if not is_glm5_flash_channel_fp8(
        target.model_config.hf_config, getattr(target.model, "quant_config", None)
    ):
        return result
    args = get_glm5_next_runtime_args()
    if (
        args.disaggregation_mode == "null"
        and args.nnodes == args.pp_size == args.attn_cp_size == 1
        and args.attn_dp_size == args.ep_size == args.tp_size > 1
        and args.speculative_algorithm == "EAGLE"
        and worker.topk == 1
        and getattr(worker, "draft_lm_head_vp", None) is None
        and vp_size() == 1
        and not get_spec().speculative_use_rejection_sampling
    ):
        backend.align_flash_draft_extend = True
    return result


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.layers.attention.current_dsa import backend, dcp, rotation, indexer

    from hcu_sglang import glm54

    glm54.register()
    eager_runner = "sglang.srt.model_executor.runner.eager_runner.EagerRunner"
    HookRegistry.register(
        f"{eager_runner}._resolve_decode_pdmux",
        dcp.around_eager_decode_backend,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{eager_runner}._execute_decode",
        dcp.around_eager_decode,
        HookType.AROUND,
    )

    for name in ("DeepseekSparseAttnBackend", "DeepseekSparseAttnMultiStepBackend"):
        HookRegistry.register("sglang.srt.layers.attention.dsa_backend." + name, getattr(backend, name), HookType.REPLACE)

    HookRegistry.register("sglang.srt.layers.attention.dsa.dsa_indexer.rotate_activation", rotation.rotate_activation, HookType.REPLACE)

    for target in ("sglang.srt.layers.attention.dsa.dsa_indexer.Indexer", "sglang.srt.models.deepseek_v2.Indexer"):
        HookRegistry.register(target, indexer.Indexer, HookType.REPLACE)
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.init_attention_backend",
        after_init_draft_attention_backend,
        HookType.AFTER,
    )
    for name in ("_get_logits_head_gate", "_project_and_scale_head_gates", "_apply_q_scale_and_softmax_scale"):
        HookRegistry.register(
            f"sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool.{name}",
            around_kpool_head_gate,
            HookType.AROUND,
        )

    from hcu_sglang.layers.attention.current_dsa import kpool_indexer
    for target in (
        "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool",
        "sglang.srt.models.deepseek_v2.IndexerKPool",
    ):
        HookRegistry.register(target, kpool_indexer.IndexerKPool, HookType.REPLACE)
    for name in (
        "gather_index_k_scale_prefix_into",
        "kpool_softmax_rotate_write_cache",
        "kpool_decode_update_and_maybe_write_cache",
        "kpool_assemble_softmax_rotate_write_cache",
        "kpool_write_tail_and_maybe_compress",
    ):
        def dispatch(original, *args, _name=name, **kwargs):
            pool = kwargs.get("pool", args[0] if args else None)
            if kpool_indexer.uses_int8_index_k_cache(pool):
                from hcu_sglang.layers.attention.current_dsa import kpool_int8_kernels

                return getattr(kpool_int8_kernels, _name)(*args, **kwargs)
            return original(*args, **kwargs)
        HookRegistry.register(
            "sglang.srt.layers.attention.dsa.kpool_fp8_index." + name,
            dispatch, HookType.AROUND)
