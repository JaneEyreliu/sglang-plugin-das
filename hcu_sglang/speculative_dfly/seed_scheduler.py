import logging

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel

from .phase_plan import PROTOCOL, plan_phase
from .seed_graph import ready_mask


logger = logging.getLogger(__name__)


def drain_results(scheduler):
    queue = getattr(scheduler, "result_queue", ())
    while queue:
        batch, result = queue.popleft()
        scheduler.process_batch_result(batch, result)
    scheduler.last_batch = None


class PhaseSelection:
    def __init__(self, scheduler, running, seed, running_runnable=True, seed_runnable=True):
        self.scheduler = scheduler
        self.running = running
        self.seed = seed
        self.model_runner = scheduler.tp_worker.model_runner
        self.plan = None
        self.running_runnable = running_runnable
        self.seed_runnable = seed_runnable

    @property
    def sync_fields(self):
        from sglang.srt.managers.scheduler_components.dp_attn import _local_decode_cuda_graph_vote

        verify_vote = _local_decode_cuda_graph_vote(
            local_batch=self.running if not self.running.is_empty() else None,
            disable_cuda_graph=self.scheduler.server_args.disable_cuda_graph,
        )
        mask = ready_mask(self.model_runner)
        if self.seed is not None:
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
            if (self.seed.return_logprob or self.seed.has_grammar
                    or self.seed.return_hidden_states_mode > CaptureHiddenMode.LAST):
                mask = 0
        return (
            self.seed.batch_size() if self.seed is not None and self.seed_runnable else 0,
            self.running.batch_size() if self.running_runnable else 0, mask,
            int(getattr(self.scheduler, "_dfly_last_seed_phase", False)),
            getattr(self.scheduler, "_dfly_phase_epoch", 0), PROTOCOL,
            int(verify_vote),
        )

    def select(self, info, get_idle_batch):
        if info.tp0_info_cpu is None:
            raise RuntimeError("DFLY seed phases require scheduler metadata exchange")
        rows = info.tp0_info_cpu[:, 12:19].tolist()
        rank = get_parallel().attn_dp_rank
        self.plan = plan_phase(rows, rank)
        plan = self.plan
        scheduler = self.scheduler
        previous = getattr(scheduler, "_dfly_last_seed_phase", False)
        if plan.is_seed_graph or previous:
            drain_results(scheduler)
        selected = (self.seed if plan.role == "SEED" else
                    self.running if plan.role == "VERIFY" else None)
        if selected is not None:
            if selected.batch_size() != plan.counts[rank]:
                raise RuntimeError("DFLY phase changed request ownership after agreement")
            selected.prepare_for_decode()
        elif any(plan.counts):
            selected = get_idle_batch()
        info.global_num_tokens = list(plan.counts)
        info.global_num_tokens_for_logprob = list(plan.counts)
        info.global_cp_num_tokens = [0] * len(rows)
        info.num_tokens = plan.counts[rank]
        info.num_tokens_for_logprob = info.num_tokens
        info.is_extend_in_batch = False
        info.can_run_decode_cuda_graph = (
            plan.is_seed_graph or (plan.phase == "NORMAL" and all(row[6] for row in rows))
        )
        info.can_run_draft_cuda_graph = plan.phase == "NORMAL"
        for i, count in enumerate(plan.counts):
            info.tp0_info_cpu[i, 0:2] = count
            info.tp0_info_cpu[i, 2] = int(info.can_run_decode_cuda_graph)
            info.tp0_info_cpu[i, 3] = 0
            info.tp0_info_cpu[i, 5] = (ForwardMode.DECODE if count else ForwardMode.IDLE).value
        self.model_runner.dfly_phase_plan = plan
        scheduler._dfly_phase_epoch = plan.epoch + 1
        scheduler._dfly_last_seed_phase = plan.is_seed_graph
        if plan.phase != "NORMAL" or previous:
            logger.info("DFLY_PD_PHASE epoch=%d phase=%s role=%s counts=%s bucket=%s reason=%s",
                        plan.epoch, plan.phase, plan.role, plan.counts, plan.bucket, plan.reason)
        return selected


def next_seed_graph_batch(scheduler, running):
    from sglang.srt.disaggregation.decode import NextBatchPlan, set_schedule_time_batch

    if getattr(scheduler, "_dfly_last_seed_phase", False):
        drain_results(scheduler)
    seed = getattr(scheduler, "_hy4_dfly_seed_batch", None)
    if seed is not None and seed.spec_info is not None:
        if running.is_empty():
            running = seed
        else:
            running.merge_batch(seed)
        seed = None
        scheduler._hy4_dfly_seed_batch = None
    if seed is None:
        new = scheduler.get_new_prebuilt_batch(running)
        if new is not None:
            assert scheduler.chunked_req is None
            scheduler.batch_result_processor.process_batch_result_prebuilt(new)
            new.filter_batch()
            if not new.is_empty():
                seed = new
                scheduler._hy4_dfly_seed_batch = seed
    runnable = []
    for batch in (running, seed):
        valid = False
        if batch is not None and not batch.is_empty():
            batch.forward_mode = ForwardMode.DECODE
            valid = scheduler.update_running_batch(batch, prepare_decode_inputs=False) is not None
        runnable.append(valid)
    if seed is not None and seed.is_empty():
        seed = None
        scheduler._hy4_dfly_seed_batch = None
    selection = PhaseSelection(scheduler, running, seed, *runnable)
    selection.model_runner.dfly_phase_selection = selection
    candidate = seed if seed is not None else running if not running.is_empty() else None
    try:
        batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(candidate)
    finally:
        selection.model_runner.dfly_phase_selection = None
    if batch is not None:
        set_schedule_time_batch(batch)
    return NextBatchPlan(batch_to_run=batch, running_batch=running)
