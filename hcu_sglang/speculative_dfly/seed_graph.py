import contextlib
import inspect
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_spec

from .phase_plan import BUCKETS, PROTOCOL, bucket_mask


logger = logging.getLogger(__name__)
_active_seed_runner = ContextVar("dfly_seed_runner", default=None)


@dataclass(frozen=True)
class SeedCaptureContract:
    capture_bs: tuple[int, ...]
    forward_mode: ForwardMode = ForwardMode.DECODE
    tokens_per_req: int = 1
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.LAST


@contextlib.contextmanager
def seed_graph_context(runner):
    token = _active_seed_runner.set(runner)
    try:
        yield
    finally:
        _active_seed_runner.reset(token)


def select_graph_runner(original, model_runner, forward_batch):
    runner = _active_seed_runner.get()
    if runner is None:
        return original(model_runner, forward_batch)
    if runner.model_runner is not model_runner:
        raise RuntimeError("DFLY seed graph belongs to a different model runner")
    if not runner.can_run_graph(forward_batch):
        raise RuntimeError("DFLY seed graph admission changed after DP phase selection")
    return runner


def finalize_graphs(original, model_runner):
    result = original(model_runner)
    seed = getattr(model_runner, "dfly_seed_graph_runner", None)
    if seed is not None:
        seed.finalize_capture()
    return result


def _tensor_signature(value, depth=0):
    if torch.is_tensor(value):
        return (value.data_ptr(), tuple(value.shape), str(value.dtype))
    if depth < 3 and isinstance(value, (tuple, list)):
        return tuple(_tensor_signature(item, depth + 1) for item in value)
    if depth < 3 and isinstance(value, dict):
        return tuple((str(k), _tensor_signature(v, depth + 1))
                     for k, v in sorted(value.items(), key=lambda x: str(x[0]))
                     if torch.is_tensor(v) or isinstance(v, (tuple, list, dict)))
    return None


def resource_signature(model_runner):
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer

    return (
        _tensor_signature(vars(model_runner.token_to_kv_pool)),
        _tensor_signature(model_runner.req_to_token_pool.req_to_token),
        tuple((name, tensor.data_ptr(), tuple(tensor.shape))
              for name, tensor in model_runner.model.named_parameters()),
        id(DeepEPBuffer._state().buffer),
    )


class DFlySeedGraphRunner(DecodeCudaGraphRunner):
    def __init__(self, model_runner, buckets):
        from hcu_sglang.layers.attention.current_dsa.backend import DeepseekSparseAttnBackend

        self.ready = False
        self.invalid_reason = None
        self._verify_backend = model_runner.attn_backend
        self._verify_arena = self._verify_backend.decode_cuda_graph_metadata
        backend = DeepseekSparseAttnBackend(model_runner)
        backend.speculative_num_draft_tokens = None
        self._before_signature = resource_signature(model_runner)
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state()
        try:
            super().__init__(model_runner, attn_backend=backend,
                             capture_contract=SeedCaptureContract(tuple(buckets)))
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
        if self._verify_backend.decode_cuda_graph_metadata is not self._verify_arena:
            raise RuntimeError("DFLY seed capture replaced VERIFY metadata")
        if resource_signature(model_runner) != self._before_signature:
            raise RuntimeError("DFLY seed capture rebound shared model/KV/DeepEP resources")

    def finalize_capture(self):
        self.ready = resource_signature(self.model_runner) == self._before_signature
        if self._verify_backend.decode_cuda_graph_metadata is not self._verify_arena:
            self.ready = False
        self.invalid_reason = None if self.ready else "startup_resources_changed"
        logger.info("DFLY seed graph finalized: ready=%s buckets=%s reason=%s",
                    self.ready, self.capture_bs, self.invalid_reason)

    def can_run_graph(self, forward_batch):
        return (self.ready and forward_batch.forward_mode.is_decode_or_idle()
                and forward_batch.spec_info is None
                and forward_batch.capture_hidden_mode <= CaptureHiddenMode.LAST
                and super().can_run_graph(forward_batch))

    def replay_batch_size(self, forward_batch):
        plan = self.model_runner.dfly_phase_plan
        if not plan.is_seed_graph or plan.bucket not in self.capture_bs:
            raise RuntimeError("DFLY seed replay has no agreed bucket")
        return plan.bucket


def missing_core_apis(model_runner):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    required = (
        ("DecodeCudaGraphRunner.capture_contract",
         "capture_contract" in inspect.signature(DecodeCudaGraphRunner.__init__).parameters),
        ("DecodeCudaGraphRunner.replay_batch_size",
         callable(getattr(DecodeCudaGraphRunner, "replay_batch_size", None))),
        ("ModelRunner.select_decode_graph_runner",
         callable(getattr(model_runner, "select_decode_graph_runner", None))),
        ("ModelRunner.finalize_additional_cuda_graphs",
         callable(getattr(model_runner, "finalize_additional_cuda_graphs", None))),
        ("ModelRunnerOutput.graph_batch_size",
         "graph_batch_size" in ModelRunnerOutput.__dataclass_fields__),
        ("Scheduler.update_running_batch(prepare_decode_inputs=...)",
         "prepare_decode_inputs" in inspect.signature(Scheduler.update_running_batch).parameters),
    )
    return tuple(name for name, available in required if not available)


def init_seed_graph(worker):
    parallel = get_parallel()
    model_runner = worker.model_runner
    model_runner.dfly_seed_phase_enabled = False
    if get_disagg().disaggregation_mode != "decode":
        return
    transfer_seed = envs.SGLANG_HY4_DFLY_PD_SEED.get()
    verify = model_runner.decode_cuda_graph_runner
    buckets = tuple(b for b in BUCKETS if b in getattr(verify, "capture_bs", ()))
    supported = (
        not transfer_seed
        and model_runner.model_config.hf_config.architectures == ["HYV4VLForConditionalGeneration"]
        and parallel.attn_dp_size == 8 and parallel.ep_size == 8
        and parallel.pp_size == parallel.attn_cp_size == parallel.dcp_size == 1
        and worker.block_size in (4, 7) and bool(buckets)
        and model_runner.dtype == torch.bfloat16
        and worker.server_args.kv_cache_dtype in ("auto", "bfloat16", "fp8_e4m3")
        and torch.cuda.get_device_properties(model_runner.device).gcnArchName.split(":")[0] == "gfx938"
        and not get_exec().overlap.enable_two_batch_overlap
        and not get_exec().graph.disable_cuda_graph_padding
        and not envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
        and model_runner.hisparse_coordinator is None
    )
    contract = (PROTOCOL, buckets, worker.block_size, supported, transfer_seed)
    missing = missing_core_apis(model_runner) if supported else ()
    contracts = [None] * torch.distributed.get_world_size(parallel.tp_group.cpu_group)
    torch.distributed.all_gather_object(
        contracts, (*contract, missing), group=parallel.tp_group.cpu_group
    )
    if any(item[-2] != transfer_seed for item in contracts):
        raise ValueError("SGLANG_HY4_DFLY_PD_SEED must match across DFLY decode TP/DP ranks")
    if any(item[:-1] != contract for item in contracts):
        raise ValueError("DFLY seed graph protocol/buckets/width/capability disagree across TP/DP ranks")
    if transfer_seed:
        # The legacy admission branch consumes the transferred prompt state
        # and runs one eager seed step for batches without a usable seed.
        logger.info("DFLY PD seed mode: P-to-D transfer; eager fallback for missing seeds")
        return
    if not supported:
        logger.warning("DFLY seed graph unsupported configuration; retaining legacy path")
        return
    missing = sorted({api for item in contracts for api in item[-1]})
    if missing:
        logger.warning(
            "DFLY seed graph unavailable; using legacy PD seed path. "
            "Missing SGLang core APIs: %s",
            ", ".join(missing),
        )
        return
    model_runner.dfly_seed_phase_enabled = True
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    worker.seed_graph = DFlySeedGraphRunner(model_runner, buckets)
    model_runner.dfly_seed_graph_runner = worker.seed_graph
    torch.cuda.synchronize()
    worker._additional_graph_memory_usage["dfly_pd_seed"] = (torch.cuda.memory_allocated() - before) / 2**30
    worker._additional_graph_time_usage["dfly_pd_seed"] = time.perf_counter() - start
    logger.info("DFLY seed graph captured: buckets=%s memory_GiB=%.3f time_s=%.3f",
                buckets, worker._additional_graph_memory_usage["dfly_pd_seed"],
                worker._additional_graph_time_usage["dfly_pd_seed"])


def ready_mask(model_runner):
    seed = getattr(model_runner, "dfly_seed_graph_runner", None)
    return bucket_mask(seed.capture_bs) if seed is not None and seed.ready else 0
