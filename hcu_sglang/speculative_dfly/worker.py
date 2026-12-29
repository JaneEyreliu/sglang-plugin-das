import logging
import os
from typing import Optional

from hcu_sglang.speculative_dfly.utils import commit_accept
from hcu_sglang.speculative_dfly.simulated_acceptance import (
    resolve_simulation,
    simulated_accept,
)

import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from hcu_sglang.layers.attention.current_dsa.backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_schedule, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_verify_logits_adjustments,
    compute_dflash_correct_drafts_and_bonus,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from hcu_sglang.speculative_dfly.utils import DFlyRequestState
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite


logger = logging.getLogger(__name__)


def resolve_dfly_fallbacks(*, eligible):
    from sglang.srt.environ import envs

    if not eligible:
        return False, False, False
    ngram = envs.SGLANG_HY4_DFLY_NGRAM_FALLBACK
    ar = envs.SGLANG_HY4_DFLY_AR_FALLBACK
    if ngram.is_set() or ar.is_set():
        return ngram.get(), ar.get(), False
    if envs.SGLANG_HY4_DFLY_ADAPTIVE.get():
        return True, True, False
    return False, False, envs.SGLANG_HY4_DFLY_REPEAT_FALLBACK.get()


class DFlyWorkerV2(BaseSpecWorker):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()
        self.server_args = server_args
        self._simulate_acceptance = resolve_simulation(server_args)
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.device = self.model_runner.device
        self.dfly = self.model_runner.model.dfly
        if self.dfly is None:
            raise ValueError("DFLY requires a target model with a bundled DFly draft")
        self.dfly_config = self.dfly.dfly_config
        self.block_size = int(get_spec().speculative_num_draft_tokens)
        if self.block_size != self.dfly_config.block_size:
            raise ValueError("DFly draft and verify block sizes disagree")
        if self._simulate_acceptance is not None:
            logger.warning(
                "DFLY fake-prefill simulated acceptance: commit length=%s "
                "(includes bonus), method=%s, token_mode=%s; benchmark output only",
                *self._simulate_acceptance,
            )
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._block_offsets = torch.arange(
            self.block_size, dtype=torch.int64, device=self.device
        )
        self._max_rows = self._max_verify_rows()
        self._topk_capture = self._bind_topk_capture()
        self.state: Optional[DFlyRequestState] = None
        self.seed_graph = None
        self._seed_state_done = None
        from .phase_plan import SeedStateOwnership
        self._seed_owners = SeedStateOwnership()

    def _max_verify_rows(self) -> int:
        graph = get_exec().graph.cuda_graph_config
        graph_bs = graph.decode.max_bs if graph is not None else None
        max_bs = max(graph_bs or 0, get_schedule().max_running_requests or 0, 1)
        return max_bs * self.block_size

    def _bind_topk_capture(self) -> torch.Tensor:
        config = self.dfly_config
        capture = torch.full(
            (config.num_layers, self._max_rows, config.target_index_topk),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        target = self.model_runner.model
        model = getattr(target, "language_model", target).model
        for i, layer_id in enumerate(config.target_index_layers):
            indexer = model.layers[layer_id].self_attn.indexer
            if hasattr(indexer, "dfly_topk_capture"):
                indexer.dfly_topk_capture = capture[i]
            else:
                from .utils import DFlyLogicalTopkCapture
                model.layers[layer_id].self_attn.dfly_topk_capture = DFlyLogicalTopkCapture(capture[i])
        hasher = getattr(model, "engram_hasher", None)
        if hasher is not None:
            hasher.verify_recent = torch.zeros(
                (self._max_rows, hasher.max_ngram_size - 1),
                dtype=torch.int64,
                device=self.device,
            )
        return capture

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        config = self.dfly_config
        ngram, ar, repeat = resolve_dfly_fallbacks(
            eligible=self._simulate_acceptance is None and not getattr(self.dfly, "is_formal", False)
        )
        from sglang.srt.environ import envs
        from .utils import DFlyVerification

        av_enabled = envs.SGLANG_HY4_DFLY_ADAPTIVE_VERIFY.get()
        options = (envs.SGLANG_HY4_DFLY_AV_BUDGET.get(), envs.SGLANG_HY4_DFLY_AV_TRACE.get(),
                   envs.SGLANG_HY4_DFLY_AV_COSTS.get()) if av_enabled else ()
        if torch.distributed.is_initialized():
            group = get_parallel().tp_group.cpu_group
            flags = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(flags, (ngram, ar, repeat, av_enabled, options), group=group)
            if len(set(flags)) != 1:
                raise ValueError("DFLY fallback settings must match across TP/DP ranks")
        logger.info("DFLY fallback: ngram=%s ar=%s repeat=%s", ngram, ar, repeat)
        self.state = DFlyRequestState(
            adaptive_width=self.block_size if ngram or ar else 0,
            ngram_enabled=ngram,
            ar_enabled=ar,
            pool_size=req_to_token_pool.req_to_token.shape[0],
            repeat_fallback=repeat,
            hidden_size=self.model_runner.model_config.hidden_size,
            num_layers=config.num_layers,
            target_topk=config.target_index_topk,
            dtype=self.model_runner.dtype,
            device=self.device,
        )
        if av_enabled:
            if (not self.server_args.disable_cuda_graph or self.server_args.enable_hisparse
                    or self._simulate_acceptance is not None or getattr(self.dfly, "is_formal", False)
                    or get_disagg().disaggregation_mode != "null" or repeat):
                raise ValueError("DFLY adaptive verify requires eager standalone Flash without HiSparse, simulation or legacy repeat")
            self.state.verification = DFlyVerification(
                req_to_token_pool.req_to_token.shape[0], self.block_size, self.device
            )
            self.state.verification.configure(*options, rows=self._max_rows // self.block_size)
            logger.info("DFLY AV full target reference, budget=%d calibrated=%s", options[0], bool(options[2]))
        draft_rows_topk = (
            ((config.draft_index_topk + 63) // 64) * 64
            if os.getenv("SGLANG_HY4_DFLY_FLASHMLA_KV", "1") == "1"
            else config.draft_index_topk
        )
        self.dfly.bind_buffers(
            state=self.state,
            draft_rows=torch.full(
                (config.num_layers, self._max_rows, draft_rows_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            draft_counts=torch.zeros(
                self._max_rows, dtype=torch.int32, device=self.device
            ),
            candidates_out=torch.zeros(
                self._max_rows, dtype=torch.int64, device=self.device
            ),
        )

    def init_attention_backends(self):
        if not isinstance(self.model_runner.attn_backend, DeepseekSparseAttnBackend):
            raise ValueError("DFLY requires the DSA attention backend")

    def init_cuda_graphs(self):
        from .seed_graph import init_seed_graph
        init_seed_graph(self)
        self._warmup_allocator_triton_kernels()

    def _warmup_allocator_triton_kernels(self) -> None:
        """Pre-compile bs_upper power-of-2 Triton specializations for allocator/spec kernels.

        ``alloc_extend_kernel``, ``assign_req_to_token_pool``, and
        ``assign_extend_cache_locs`` specialize on ``bs_upper = next_power_of_2(bs)``.
        Warming those specializations on tiny dummy GPU buffers at startup avoids
        first-transition JIT/load stalls on individual DP ranks during online decode.
        """
        if os.getenv("SGLANG_HCU_DFLY_WARMUP_ALLOCATOR_TRITON", "1") != "1":
            return
        try:
            device = torch.device(self.device)
        except Exception:
            return
        if device.type != "cuda" or not torch.cuda.is_available():
            return

        req_pool = getattr(self.model_runner, "req_to_token_pool", None)
        req_to_token = getattr(req_pool, "req_to_token", None)
        if (
            not isinstance(req_to_token, torch.Tensor)
            or not req_to_token.is_cuda
            or req_to_token.ndim != 2
        ):
            return

        pool_len = int(req_to_token.shape[1])
        width = max(int(self.block_size), 1)
        if pool_len < width:
            return

        allocator = getattr(self.model_runner, "token_to_kv_pool_allocator", None)
        page_size = int(getattr(allocator, "page_size", 0) or 0)
        max_bs = max(1, int(self._max_rows) // width)
        cap_bs = min(max_bs, 64)
        bs_list = []
        bs = 1
        while True:
            bs_list.append(bs)
            if bs >= cap_bs:
                break
            bs *= 2

        try:
            from sglang.srt.mem_cache.allocation import assign_req_to_token_pool_func

            alloc_extend_fn = None
            if page_size > 1:
                if getattr(allocator, "sglang_kvalloc_kernel", False):
                    try:
                        from sgl_kernel import kvcacheio

                        alloc_extend_fn = kvcacheio.hcu_alloc_extend_kernel
                    except Exception:
                        alloc_extend_fn = None
                if alloc_extend_fn is None:
                    from sglang.kernels.ops.memory.allocator import alloc_extend_kernel

                    def _call_triton_alloc_extend(
                        pre_lens_ptr,
                        seq_lens_ptr,
                        last_loc_ptr,
                        free_page_ptr,
                        out_indices,
                        bs,
                        page_size,
                    ):
                        alloc_extend_kernel[(bs,)](
                            pre_lens_ptr,
                            seq_lens_ptr,
                            last_loc_ptr,
                            free_page_ptr,
                            out_indices,
                            1 << (bs - 1).bit_length(),
                            page_size,
                        )

                    alloc_extend_fn = _call_triton_alloc_extend

            dummy_req_to_token = torch.zeros(
                (1, pool_len), dtype=req_to_token.dtype, device=device
            )
            for cur_bs in bs_list:
                if alloc_extend_fn is not None:
                    pre_lens = torch.zeros((cur_bs,), dtype=torch.int64, device=device)
                    seq_lens_pg = torch.full(
                        (cur_bs,), page_size, dtype=torch.int64, device=device
                    )
                    last_loc = torch.full(
                        (cur_bs,), -1, dtype=torch.int64, device=device
                    )
                    free_pages = torch.arange(cur_bs, dtype=torch.int64, device=device)
                    out_indices = torch.empty(
                        (cur_bs * page_size,), dtype=torch.int64, device=device
                    )
                    alloc_extend_fn(
                        pre_lens_ptr=pre_lens,
                        seq_lens_ptr=seq_lens_pg,
                        last_loc_ptr=last_loc,
                        free_page_ptr=free_pages,
                        out_indices=out_indices,
                        bs=cur_bs,
                        page_size=page_size,
                    )

                req_pool_indices = torch.zeros(
                    (cur_bs,), dtype=torch.int64, device=device
                )
                cur_kv_lens = torch.zeros((cur_bs,), dtype=torch.int32, device=device)
                nxt_kv_lens = torch.full(
                    (cur_bs,), width, dtype=torch.int32, device=device
                )
                out_cache_loc = torch.zeros(
                    (cur_bs * width,), dtype=torch.int64, device=device
                )
                assign_req_to_token_pool_func(
                    req_pool_indices,
                    dummy_req_to_token,
                    cur_kv_lens,
                    nxt_kv_lens,
                    out_cache_loc,
                    cur_bs,
                )

                seq_lens_start = torch.zeros(
                    (cur_bs,), dtype=torch.int64, device=device
                )
                seq_lens_end = torch.full(
                    (cur_bs,), width, dtype=torch.int64, device=device
                )
                assign_extend_cache_locs_func(
                    req_pool_indices=req_pool_indices,
                    req_to_token=dummy_req_to_token,
                    start_offset=seq_lens_start,
                    end_offset=seq_lens_end,
                    batch_size=cur_bs,
                    draft_token_num=width,
                    device=device,
                )

            torch.cuda.synchronize(device)
            logger.info(
                "DFLY warmed allocator/spec Triton kernels for bs_upper=%s (pool_len=%d, page_size=%d, width=%d)",
                bs_list,
                pool_len,
                page_size,
                width,
            )
        except Exception:
            logger.warning(
                "DFLY allocator/spec Triton kernel warmup skipped due to error",
                exc_info=True,
            )

    def _state_owners(self, batch):
        generations = self.model_runner.req_to_token_pool.req_generation
        return tuple((req.kv.req_pool_idx, (id(req), int(generations[req.kv.req_pool_idx])))
                     for req in batch.reqs)

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish)
        policy = getattr(getattr(self, "state", None), "adaptive", None)
        if policy is not None and policy.ar_enabled and self._adaptive_vote(batch):
            return self._forward_ar(batch, on_publish)
        if batch.forward_mode.is_idle():
            return self._forward_idle(batch, on_publish)
        if (
            get_disagg().disaggregation_mode == "decode"
            and not isinstance(batch.spec_info, DFlashDraftInputV2)
        ):
            return self._forward_pd_first_decode(batch, on_publish)
        return self._forward_decode(batch, on_publish)

    def _admit(self, av, req, force=False):
        parallel = get_parallel()
        return av.distribute(req, parallel.tp_group, parallel.attn_dp_rank,
                             parallel.attn_dp_size, force)

    def _adaptive_vote(self, batch):
        state = self.state.adaptive
        if batch.forward_mode.is_idle():
            vote = torch.full((), 2, dtype=torch.int32, device=self.device)
        elif (not isinstance(batch.spec_info, DFlashDraftInputV2)
              or batch.return_logprob or batch.has_grammar
              or self.model_runner.hisparse_coordinator is not None
              or (batch.sampling_info is not None and not batch.sampling_info.is_all_greedy)):
            vote = torch.zeros((), dtype=torch.int32, device=self.device)
        else:
            vote = (state.remaining[batch.req_pool_indices] > 0).all().int()
        group = get_parallel().tp_group
        if group.world_size > 1:
            torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group.device_group)
        return vote.item() == 1

    def _forward_ar(self, batch, on_publish):
        from copy import copy

        step = copy(batch)
        step.spec_info = None
        step.can_run_decode_cuda_graph = False
        idle = batch.forward_mode.is_idle()
        if not idle:
            batch.seq_lens.record_stream(torch.cuda.current_stream())
            step.input_ids = batch.spec_info.bonus_tokens.long()
            step.out_cache_loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens, end_offset=batch.seq_lens + 1,
                batch_size=len(batch.seq_lens), draft_token_num=1, device=self.device,
            )
            step.seq_lens = batch.seq_lens + 1
            step.seq_lens_cpu = step.seq_lens.cpu()
            step.seq_lens_sum = int(step.seq_lens_cpu.sum())
        with torch.profiler.record_function("DFLY_ADAPTIVE_AR"):
            result = self.target_worker.forward_batch_generation(
                step, capture_hidden_mode=CaptureHiddenMode.LAST, is_verify=True
            )
        if idle:
            bonus = torch.empty(0, dtype=torch.long, device=self.device)
            lengths = bonus
        else:
            lengths = step.seq_lens
            output = result.logits_output
            if batch.sampling_info is not None:
                apply_dflash_verify_logits_adjustments(
                    next_token_logits=output.next_token_logits,
                    sampling_info=batch.sampling_info, draft_token_num=1,
                )
            bonus = output.next_token_logits.argmax(-1)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, bonus)
            bs = len(lengths)
            self.state.write(
                req_pool_indices=batch.req_pool_indices, hidden=output.hidden_states[:bs],
                topk=self._topk_capture[:, :bs], preserve_adaptive=True,
            )
            output.hidden_states = None
            self.state.adaptive.advance(
                batch.req_pool_indices, step.input_ids[:, None], torch.zeros_like(bonus), bonus, ar=True
            )
        if on_publish is not None:
            on_publish(lengths)
        result.next_draft_input = make_draft_input_v2(bonus_tokens=bonus, new_seq_lens=lengths)
        result.next_token_ids = bonus
        result.accept_lens = torch.ones_like(bonus, dtype=torch.int32)
        result.speculative_num_draft_tokens = 1
        result.speculative_output_stride = 1
        result.num_non_draft_tokens_per_req = 1
        result.new_seq_lens = lengths
        return result

    def _forward_prefill(self, batch: ScheduleBatch, on_publish):
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.LAST
        )
        result.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        if batch.forward_mode.is_idle():
            result.next_draft_input = DFlashDraftInputV2.create_idle_input(
                device=self.device
            )
            return result
        logits_output = result.logits_output
        bs = batch.batch_size()
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=logits_output.hidden_states[:bs],
            topk=self._topk_capture[:, :bs],
        )
        logits_output.hidden_states = None
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=result.next_token_ids, new_seq_lens=batch.seq_lens
        )
        return result

    def _forward_pd_first_decode(self, batch: ScheduleBatch, on_publish):
        """Seed the draft state on the first decode after PD.

        PD decode starts from PREBUILT and has no prefill hidden/topk in this
        process. Run one plain target decode step for the bonus token, capture
        the target hidden and indexer top-k into the draft state, then let the
        next round use the regular DFLY loop.
        """
        from hcu_sglang.speculative_dfly.seed_graph import seed_graph_context
        plan = getattr(self.model_runner, "dfly_phase_plan", None)
        seed_enabled = getattr(self.model_runner, "dfly_seed_phase_enabled", False)
        use_graph = seed_enabled and plan is not None and plan.is_seed_graph
        batch.can_run_decode_cuda_graph = use_graph
        lease = self._seed_owners.claim(self._state_owners(batch)) if seed_enabled else None
        if batch.input_ids is None:
            # The PREBUILT transition relays the prefill bonus token; resolve it
            # here if the overlap relay did not already materialize it.
            batch.input_ids = torch.tensor(
                [req.output_ids[-1] for req in batch.reqs],
                dtype=torch.int64,
                device=self.device,
            )
        coordinator = (
            getattr(batch, "hisparse_coordinator", None)
            or self.model_runner.hisparse_coordinator
        )
        if coordinator is not None:
            batch.hisparse_coordinator = coordinator
        with seed_graph_context(self.seed_graph if use_graph else None):
            with torch.profiler.record_function("DFLY_PD_SEED_GRAPH" if use_graph else "DFLY_PD_SEED_EAGER"):
                result = self.target_worker.forward_batch_generation(
                    batch, capture_hidden_mode=CaptureHiddenMode.LAST
                )
        hidden = result.logits_output.hidden_states
        if hidden is None:
            raise RuntimeError(
                "DFLY PD first decode did not capture the target hidden state"
            )
        bs = batch.batch_size()
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=hidden[:bs],
            topk=self._topk_capture[:, :bs],
        )
        if lease is not None:
            if hidden.is_cuda:
                self._seed_state_done = torch.cuda.Event()
                self._seed_state_done.record()
            self._seed_owners.publish(lease)
        result.logits_output.hidden_states = None
        bonus_tokens = result.next_token_ids
        new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(new_seq_lens)
        # Draft-input tensors stay on the device: the overlap relay copies them
        # into GPU buffers. The result processor wants CPU token ids instead.
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens
        )
        result.next_token_ids = bonus_tokens.cpu()
        # One plain decode token per request: report a one-wide block so the
        # spec-v2 result path settles exactly one committed token.
        result.accept_lens = torch.ones(
            len(batch.reqs), dtype=torch.int32, device="cpu"
        )
        result.speculative_num_draft_tokens = 1
        result.speculative_output_stride = 1
        result.num_non_draft_tokens_per_req = 1
        result.new_seq_lens = new_seq_lens
        return result

    def _forward_idle(self, batch, on_publish):
        av = getattr(getattr(self, "state", None), "verification", None)
        width = av.width if av is not None else self.block_size
        plan = getattr(self.model_runner, "dfly_phase_plan", None)
        if plan is not None and plan.is_seed_graph:
            return self._forward_seed_idle(batch, on_publish)
        if get_parallel().attn_dp_enabled:
            coordinator = self.model_runner.hisparse_coordinator
            if coordinator is not None:
                coordinator.num_real_reqs.zero_()
            verify_input = DFlashVerifyInput(
                draft_token=torch.empty((0,), dtype=torch.int64, device=self.device),
                positions=torch.empty((0,), dtype=torch.int64, device=self.device),
                draft_token_num=width,
                custom_mask=None,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            if av is not None:
                verify_input.dfly_width = width
            forward_batch, _ = verify_input.prepare_for_verify(batch, self._target_worker)
            self._target_worker.forward_batch_generation(
                batch=None,
                forward_batch=forward_batch,
                is_verify=True,
                skip_attn_backend_init=True,
            )
        if av is not None:
            self._admit(av, None)
        next_draft_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), dtype=torch.int64, device=self.device),
            new_seq_lens=torch.empty((0,), dtype=torch.int64, device=self.device),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=width,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_seed_idle(self, batch, on_publish):
        from .seed_graph import seed_graph_context

        batch.spec_info = None
        forward_batch = ForwardBatch.init_new(
            batch, self.model_runner, capture_hidden_mode=CaptureHiddenMode.LAST,
            return_hidden_states_before_norm=False,
        )
        with seed_graph_context(self.seed_graph):
            with torch.profiler.record_function("DFLY_PD_SEED_IDLE"):
                target = self.target_worker.forward_batch_generation(
                    batch=None, forward_batch=forward_batch, is_verify=True
                )
        next_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), dtype=torch.int64, device=self.device),
            new_seq_lens=torch.empty((0,), dtype=torch.int64, device=self.device),
        )
        if on_publish is not None:
            on_publish(next_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None, next_token_ids=next_input.bonus_tokens,
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_input, new_seq_lens=next_input.new_seq_lens,
            speculative_num_draft_tokens=1, speculative_output_stride=1,
            num_non_draft_tokens_per_req=1, can_run_cuda_graph=target.can_run_cuda_graph,
        )

    def _forward_decode(self, batch: ScheduleBatch, on_publish):
        if getattr(self.model_runner, "dfly_seed_phase_enabled", False):
            self._seed_owners.require_ready(self._state_owners(batch))
            if self._seed_state_done is not None:
                self._seed_state_done.wait(torch.cuda.current_stream())
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError("DFLY expects DFlashDraftInputV2 on the running batch")
        batch.seq_lens.record_stream(torch.cuda.current_stream())
        bs = len(batch.seq_lens)
        av = getattr(getattr(self, "state", None), "verification", None)
        width = av.width if av is not None else self.block_size
        prefix_lens = batch.seq_lens
        use_repeat = getattr(getattr(self, "state", None), "repeat_streak", None) is not None
        if use_repeat:
            greedy = batch.sampling_info is None or batch.sampling_info.is_all_greedy
            if not greedy:
                self.state.repeat_streak[batch.req_pool_indices] = 0
        adaptive = getattr(getattr(self, "state", None), "adaptive", None)
        if adaptive is not None and batch.sampling_info is not None and not batch.sampling_info.is_all_greedy:
            adaptive.reset(batch.req_pool_indices)
            adaptive = None
        verify_forward_batch = self._prepare_verify(batch, draft_input)
        target_out = self.target_worker.forward_batch_generation(
            batch=None, forward_batch=verify_forward_batch, is_verify=True
        )
        logits_output = target_out.logits_output
        candidates = self.dfly.candidates_out[: bs * width].view(bs, width)
        num_correct_drafts, bonus = self._accept(
            batch, draft_input, candidates, logits_output.next_token_logits
        )
        if av is not None:
            force = (batch.return_logprob or batch.has_grammar or adaptive is not None or
                     (batch.sampling_info is not None and not batch.sampling_info.is_all_greedy))
            admitted = self._admit(av, batch.req_pool_indices, force)
            if av.trace:
                logger.info("DFLY_AV rank=%d rows=%s", get_parallel().attn_dp_rank,
                            torch.stack((batch.req_pool_indices, admitted, num_correct_drafts), 1).tolist())
            num_correct_drafts, bonus = av.limit(candidates, num_correct_drafts, bonus, admitted)
        out_tokens, commit_lens = commit_accept(candidates, num_correct_drafts, bonus)
        coordinator = (
            getattr(batch, "hisparse_coordinator", None)
            or self.model_runner.hisparse_coordinator
        )
        if coordinator is not None:
            steps = self._block_offsets[None, :]
            row_starts = (
                torch.arange(bs, dtype=torch.int64, device=self.device)[:, None]
                * width
            )
            accept_indices = torch.where(
                steps < commit_lens[:, None], row_starts + steps, -1
            )
            coordinator.commit_spec_accept_tokens(
                batch=batch, accept_indices=accept_indices
            )
        if self._simulate_acceptance is not None and self._simulate_acceptance[2] == "fixed":
            out_tokens.fill_(100)
        new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        if on_publish is not None:
            on_publish(new_seq_lens)
        if batch.return_logprob:
            compute_spec_logprobs(
                batch, logits_output, out_tokens.reshape(-1), chain_stride=width
            )
        source_rows = torch.arange(bs, device=self.device) * width + num_correct_drafts
        if use_repeat and greedy:
            streak = self.state.next_streak(batch.req_pool_indices, candidates, num_correct_drafts, bonus)
        if av is not None:
            if batch.sampling_info is None or batch.sampling_info.is_all_greedy:
                valid = torch.ones_like(num_correct_drafts, dtype=torch.bool)
                if adaptive is not None and adaptive.ngram_enabled:
                    valid = adaptive.prediction[batch.req_pool_indices, 0] < 0
                av.observe(batch.req_pool_indices, num_correct_drafts, valid, admitted)
            else:
                av.current = None
                av.reset(batch.req_pool_indices)
        if adaptive is not None:
            adaptive.advance(batch.req_pool_indices, candidates, num_correct_drafts, bonus)
        self._commit_state(batch, logits_output.hidden_states, source_rows)
        if use_repeat and greedy:
            self.state.repeat_streak[batch.req_pool_indices] = streak
        logits_output.hidden_states = None
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=bonus, new_seq_lens=new_seq_lens
            ),
            speculative_num_draft_tokens=width,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
        )

    def _prepare_verify(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2
    ) -> ForwardBatch:
        bs = len(batch.seq_lens)
        av = getattr(getattr(self, "state", None), "verification", None)
        width = av.width if av is not None else self.block_size
        block_ids = torch.full(
            (bs, width),
            self.dfly_config.mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block_ids[:, 0] = draft_input.bonus_tokens
        positions = batch.seq_lens.to(torch.int64)[:, None] + self._block_offsets[:width]
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        coordinator = (
            getattr(batch, "hisparse_coordinator", None)
            or self.model_runner.hisparse_coordinator
        )
        if coordinator is not None:
            batch.hisparse_coordinator = coordinator
            coordinator.prepare_spec_verify(batch)
            coordinator.num_real_reqs.fill_(bs)
        verify_input = DFlashVerifyInput(
            draft_token=block_ids.view(-1),
            positions=positions.view(-1),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        if av is not None:
            verify_input.dfly_width = width
        seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        if seq_lens_cpu is not None:
            batch.seq_lens_cpu = seq_lens_cpu + width
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
        try:
            from sglang.srt.model_executor.forward_batch_info import ForwardMode
            from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

            batch.input_ids = verify_input.draft_token
            batch.spec_info = verify_input
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            prepare_mamba_track_for_verify(batch)
            # The target runner owns graph load_batch and eager metadata init.
            # Preloading here stages the same graph inputs again at replay.
            verify_forward_batch = ForwardBatch.init_new(
                batch,
                self.target_worker.model_runner,
                capture_hidden_mode=verify_input.capture_hidden_mode,
                return_hidden_states_before_norm=False,
                kv_loc_plan=verify_input.kv_loc_plan,
                write_cols=verify_input.kv_loc_cols,
            )
        finally:
            batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum
        return verify_forward_batch

    def _accept(self, batch, draft_input, candidates, next_token_logits):
        if self._simulate_acceptance is not None:
            return simulated_accept(
                candidates, next_token_logits, self._simulate_acceptance,
                lambda value: self._tp_sync.sync(
                    SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, value
                ),
            )
        sampling_info = batch.sampling_info
        if sampling_info is not None:
            apply_dflash_verify_logits_adjustments(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=candidates.shape[1],
            )
        if (
            sampling_info is not None
            and not sampling_info.is_all_greedy
        ):
            if not is_dflash_sampling_verify_available():
                raise RuntimeError("DFLY non-greedy verification is unavailable on this build/device")
            num_correct_drafts, bonus = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)
            return num_correct_drafts, bonus
        target_predict = torch.argmax(next_token_logits, dim=-1).view(candidates.shape)
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
        if candidates.shape[1] == 1:
            return torch.zeros_like(target_predict[:, 0], dtype=torch.int32), target_predict[:, 0]
        return compute_dflash_correct_drafts_and_bonus(
            candidates=candidates, target_predict=target_predict
        )

    def _commit_state(self, batch, hidden_states, source_rows) -> None:
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=hidden_states[source_rows],
            topk=self._topk_capture[:, source_rows],
            preserve_adaptive=True,
        )
        target = self.model_runner.model
        hasher = getattr(getattr(target, "language_model", target).model, "engram_hasher", None)
        if hasher is not None:
            hasher.commit_verify(batch.req_pool_indices, source_rows)
