from sglang.srt.speculative.spec_info import CustomSpecAlgo, SpeculativeAlgorithm

_registered = False


def upstream_owns_dfly() -> bool:
    """SGLang 0.5.22+ ships a builtin ``SpeculativeAlgorithm.DFLY``.

    ``spec_registry`` rejects re-registering any name that already belongs to
    the enum, so the plugin can no longer own the name.  The HCU worker has not
    been rebased onto the upstream implementation yet.
    """
    return "DFLY" in SpeculativeAlgorithm.__members__


def check_dfly_support(cfg, label: str) -> None:
    if getattr(cfg, "speculative_algorithm", None) == "DFLY" and upstream_owns_dfly():
        raise ValueError(
            f"{label} HCU DFLY is unavailable: this sglang ships a builtin DFLY "
            "algorithm, so the HCU plugin no longer registers its own worker "
            "(reserved-name collision), and the upstream worker has not been "
            "validated on HCU"
        )


class DFlyAlgorithm(CustomSpecAlgo):
    def need_topk(self):
        return False

    def is_dflash_family(self):
        return True

    def supports_target_verify_for_draft(self):
        return True

    def supports_prefill_shared_read_done(self):
        return True

    def carries_draft_hidden_states(self):
        return False

    def create_future_map(self, *args, **kwargs):
        return SpeculativeAlgorithm.create_future_map(self, *args, **kwargs)

    def handle_server_args(self, server_args):
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.utils.hf_transformers_utils import get_config

        cfg = resolving_view(server_args)
        if not cfg.disable_cuda_graph:
            if cfg.attn_dp_size != 8:
                raise ValueError("DFLY graph requires HY4 formal attention DP8")
        if cfg.pp_size != 1 or cfg.attn_cp_size != 1 or cfg.dcp_size != 1:
            raise ValueError("DFLY requires PP=CP=DCP=1")
        hf = None
        if cfg.enable_dp_attention or cfg.attn_dp_size != 1:
            from hcu_sglang.models.hyv4_dp import validate_profile
            hf = get_config(cfg.model_path, trust_remote_code=cfg.trust_remote_code, revision=cfg.revision)
            architectures = getattr(hf, "architectures", None) or []
            if not any(arch in architectures for arch in ("HYV4VLForConditionalGeneration", "HYV4FlashForConditionalGeneration")):
                raise ValueError("DFLY attention DP requires HY4 or HY4-Flash")
            validate_profile(cfg, flash="HYV4FlashForConditionalGeneration" in architectures)
        if cfg.disaggregation_mode not in ("null", "decode") or cfg.enable_lora:
            raise ValueError("DFLY supports only non-PD or PD decode, and no LoRA")
        if cfg.disaggregation_mode == "decode":
            if cfg.kv_cache_dtype not in ("auto", "bfloat16", "fp8_e4m3") or cfg.dtype not in (
                "auto",
                "bfloat16",
            ):
                raise ValueError("DFLY PD decode requires BF16/E4M3 target KV and BF16 dtype")
            if not cfg.disable_prefill_cuda_graph:
                raise ValueError("DFLY PD decode requires prefill graph disabled")
        if cfg.speculative_draft_model_path not in (None, cfg.model_path):
            raise ValueError("DFLY requires the draft bundled with the target checkpoint")
        if cfg.speculative_draft_attention_backend is not None:
            raise ValueError("DFLY uses the target attention backend")
        for name in ("speculative_num_steps", "speculative_eagle_topk"):
            if getattr(cfg, name) not in (None, 1):
                raise ValueError(f"DFLY requires {name}=1")
        width = cfg.speculative_num_draft_tokens
        if width is None:
            if hf is None:
                hf = get_config(cfg.model_path, trust_remote_code=cfg.trust_remote_code, revision=cfg.revision)
            width = getattr(hf, "dfly_block_size", None)
            if width is None:
                spec_cfg = getattr(hf, "speculative_config", None)
                if isinstance(spec_cfg, dict) and spec_cfg.get("num_speculative_tokens"):
                    width = int(spec_cfg["num_speculative_tokens"]) + 1
                else:
                    width = 6
        if not 2 <= int(width) <= 17:
            raise ValueError("DFLY block width must be between 2 and 17")
        if cfg.enable_hisparse and not 2 <= int(width) <= 8:
            raise ValueError("DFLY with HiSparse requires block width between 2 and 8")
        server_args.speculative_num_steps = 1
        server_args.speculative_eagle_topk = 1
        server_args.speculative_num_draft_tokens = int(width)
        server_args.enable_mixed_chunk = False


def validate_request(original, req, enable_overlap, *args, **kwargs):
    from sglang.srt.runtime_context import get_spec
    if get_spec().speculative_algorithm == "DFLY":
        if req.return_logprob or req.grammar is not None:
            return "DFLY does not support grammar or logprobs"
        from sglang.srt.speculative.dflash_utils import is_dflash_sampling_verify_available
        if req.sampling_params.top_k > 1 and not is_dflash_sampling_verify_available():
            return "DFLY non-greedy verification is unavailable on this build/device"
    return original(req, enable_overlap, *args, **kwargs)


def resolve_aux_hidden_state(original, **kwargs):
    if getattr(kwargs["spec_algorithm"], "name", None) == "DFLY":
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import SpecAuxHiddenStateConfig
        return SpecAuxHiddenStateConfig()
    return original(**kwargs)


def local_decode_graph_vote(original, *, local_batch, disable_cuda_graph):
    if not disable_cuda_graph:
        from sglang.srt.runtime_context import get_disagg, get_spec
        if (
            get_spec().speculative_algorithm == "DFLY"
            and get_disagg().disaggregation_mode == "decode"
            and local_batch is not None
            and not local_batch.forward_mode.is_idle()
        ):
            from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
            if not isinstance(local_batch.spec_info, DFlashDraftInputV2):
                return False
    return original(local_batch=local_batch, disable_cuda_graph=disable_cuda_graph)


def next_pd_decode_batch(original, scheduler, running_batch):
    from sglang.srt.runtime_context import get_spec

    if get_spec().speculative_algorithm != "DFLY":
        return original(scheduler, running_batch=running_batch)
    if getattr(scheduler.tp_worker.model_runner, "dfly_seed_phase_enabled", False):
        from .seed_scheduler import next_seed_graph_batch
        return next_seed_graph_batch(scheduler, running_batch)
    from sglang.srt.disaggregation.decode import NextBatchPlan, set_schedule_time_batch

    seed_batch = getattr(scheduler, "_hy4_dfly_seed_batch", None)
    if seed_batch is not None and seed_batch.spec_info is not None:
        if running_batch.is_empty():
            running_batch = seed_batch
        else:
            running_batch.merge_batch(seed_batch)
        seed_batch = None
        scheduler._hy4_dfly_seed_batch = None
    if seed_batch is None:
        new_batch = scheduler.get_new_prebuilt_batch(running_batch)
        if new_batch is not None:
            assert scheduler.chunked_req is None
            scheduler.batch_result_processor.process_batch_result_prebuilt(new_batch)
            new_batch.filter_batch()
            if not new_batch.is_empty():
                # Keep the existing seed path for a batch with any missing seed,
                # or while the running batch itself has not been seeded yet.
                metadata = getattr(scheduler, "disagg_metadata_buffers", None)
                if getattr(metadata, "dfly_pd_seed", None) is not None and (
                    running_batch.is_empty() or running_batch.spec_info is not None
                ):
                    from .pd_seed import initialize_decode_batch

                    initialize_decode_batch(scheduler, new_batch)
                if running_batch.is_empty():
                    running_batch = new_batch
                    if scheduler.enable_hisparse:
                        running_batch.hisparse_coordinator = scheduler.hisparse_coordinator
                elif running_batch.spec_info is not None and new_batch.spec_info is None:
                    seed_batch = new_batch
                    scheduler._hy4_dfly_seed_batch = seed_batch
                else:
                    running_batch.merge_batch(new_batch)
    candidate = seed_batch if seed_batch is not None else running_batch
    if candidate.is_empty():
        ret = None
        if seed_batch is not None:
            scheduler._hy4_dfly_seed_batch = None
    else:
        updated = scheduler.update_running_batch(candidate)
        ret = updated if updated is not None and not updated.is_empty() else None
        if seed_batch is None:
            if updated is not None:
                running_batch = updated
        elif updated is not None:
            scheduler._hy4_dfly_seed_batch = ret
    ret = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(ret)
    if ret is not None:
        set_schedule_time_batch(ret)
    return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)


def select_seed_graph_runner(original, model_runner, forward_batch):
    from .seed_graph import select_graph_runner
    return select_graph_runner(original, model_runner, forward_batch)


def finalize_seed_graphs(original, model_runner):
    from .seed_graph import finalize_graphs
    return finalize_graphs(original, model_runner)


def register_hooks():
    global _registered
    if _registered:
        return
    if upstream_owns_dfly():
        # 上游 #51938 把 DFLY 变成内建算法，spec_registry 的保留名守卫会在这里的
        # @SpeculativeAlgorithm.register("DFLY") 抛 ValueError；异常会打断 hcu
        # plugin 整个 register()，连 --quantization 等选项都注册不上。HCU worker
        # 尚未移植到上游实现上，故整体跳过，并在型号默认值里显式拒绝 DFLY。
        _registered = True
        return
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from .sampling import build_target_probs

    if envs.SGLANG_HY4_DFLY_PD_SEED.get():
        from .pd_seed import send_aux, send_aux_tcp

        manager = "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager."
        HookRegistry.register(manager + "send_aux", send_aux, HookType.AROUND)
        HookRegistry.register(manager + "send_aux_tcp", send_aux_tcp, HookType.AROUND)

    @SpeculativeAlgorithm.register("DFLY", supports_overlap=True, spec_class=DFlyAlgorithm)
    def worker_factory(server_args):
        from .worker import DFlyWorkerV2
        return DFlyWorkerV2

    HookRegistry.register("sglang.srt.speculative.dflash_utils.validate_dflash_request", validate_request, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.dflash_utils.build_speculative_verify_target_probs", build_target_probs, HookType.AROUND)
    HookRegistry.register("sglang.srt.managers.scheduler_components.dp_attn._local_decode_cuda_graph_vote", local_decode_graph_vote, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state.resolve_spec_aux_hidden_state_config", resolve_aux_hidden_state, HookType.AROUND)
    HookRegistry.register("sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run", next_pd_decode_batch, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.select_decode_graph_runner", select_seed_graph_runner, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.finalize_additional_cuda_graphs", finalize_seed_graphs, HookType.AROUND)
    _registered = True
