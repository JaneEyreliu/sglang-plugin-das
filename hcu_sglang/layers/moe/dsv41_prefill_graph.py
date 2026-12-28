# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from functools import lru_cache
import inspect
import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderNoop,
    get_global_expert_distribution_recorder,
)
from sglang.srt.runtime_context import get_exec, get_parallel

from hcu_sglang.models.deepseek.current_v4.hcu_backend.compat import is_capturing
from hcu_sglang.multimodal.dsv41.vl_routing import batch_uses_vl_routing


H, I, WORLD, TOPK = 5120, 2304, 8, 6
FULL_ROWS, TAIL_ROWS, ALIGN = 4096, 16, 64
MULTI_TAIL_ROWS = WORLD * TAIL_ROWS
logger = logging.getLogger(__name__)
_arenas = {}
_tail_pools = {}


def _dispatcher(expert):
    inners = getattr(expert.dispatcher, "_inners", (expert.dispatcher,))
    if len(inners) == 1 and getattr(inners[0], "_dsv41_prefill_graphs", False):
        return inners[0]
    return None


@lru_cache(None)
def _prefill_graph_mode(device):
    props = torch.cuda.get_device_properties(device)
    architecture = props.gcnArchName.split(":")[0]
    layout = (architecture, props.multi_processor_count)
    if layout == ("gfx936", 80):
        return "full"
    if layout == ("gfx938", 64):
        return "compute"
    return None


@triton.jit
def _compact_live_rows(MI, COUNT, BANDS: tl.constexpr, BLOCK: tl.constexpr):
    band = tl.arange(0, BLOCK)
    valid = tl.load(MI + band * 64, band < BANDS, -1) >= 0
    end = tl.max(tl.where(valid, band + 1, 0), 0)
    tl.store(COUNT, end * 64)


class _NormalArena:
    def __init__(self, device, num_local_experts, *, compute_only=False, fixed_dispatch=False, rows=FULL_ROWS):
        self.num_local_experts = num_local_experts
        self.compute_only = compute_only
        self.fixed_dispatch = fixed_dispatch
        self.rows = rows
        self.alignment = 256 if fixed_dispatch else ALIGN
        max_rows = WORLD * rows * TOPK + num_local_experts * (self.alignment - 1)
        self.cap = triton.cdiv(max_rows, self.alignment) * self.alignment
        self.a = torch.empty((self.cap, H), device=device, dtype=torch.int8)
        self.scale = torch.empty((self.cap, 1), device=device, dtype=torch.float32)
        self.down = torch.empty((self.cap, H), device=device, dtype=torch.bfloat16)
        self.mi = torch.full((self.cap,), -1, device=device, dtype=torch.int32)
        self.oi = torch.empty((WORLD * rows, TOPK), device=device, dtype=torch.int32)
        self.live = torch.empty((1,), device=device, dtype=torch.int32)
        self.q = self.a.view(-1)[: self.cap * I].view(self.cap, I)
        self.gate = self.down.view(-1)[: self.cap * 2 * I].view(self.cap, 2 * I)
        self.fixed = torch.empty((rows, H), device=device, dtype=torch.bfloat16)
        self.result = torch.empty_like(self.fixed)
        self.count = None
        self.pool = None
        self.recv_ids = self.recv_weights = None
        self.active = False
        self.event = torch.cuda.Event()
        self.stream = None
        if compute_only:
            self.gemm_rows = FULL_ROWS * (TOPK + 1) + num_local_experts * 256
            self.gemm_quant = torch.empty((self.gemm_rows, I), device=device, dtype=torch.int8)
            self.gemm_scales = torch.empty((self.gemm_rows, 1), device=device, dtype=torch.float32)
        if fixed_dispatch:
            self.gathered = torch.empty((WORLD * rows, H), device=device, dtype=torch.bfloat16)
        if not compute_only or fixed_dispatch:
            self._compact()

    def _compact(self):
        bands = self.cap // ALIGN
        _compact_live_rows[(1,)](
            self.mi, self.live, bands, triton.next_power_of_2(bands), num_warps=1
        )

    def dispatch(self, normal, x, ids, weights, previous):
        from hcu_sglang.layers.moe.deepep_current import DeepEPConfig

        if not (
            isinstance(x, tuple)
            and x[0].shape == (self.rows, H)
            and x[0].dtype == torch.int8
            and x[1].dtype == torch.float32
            and ids.shape == (self.rows, TOPK)
            and ids.dtype == torch.int64
        ):
            raise RuntimeError("Unexpected Unified Prefill fixed dispatch input")
        buffer = normal._get_buffer()
        plain_tail = self.fixed_dispatch and self.rows < FULL_ROWS
        if self.fixed_dispatch and not plain_tail:
            self.oi.fill_(-1)
            self.mi.fill_(-1)
            if previous is not None:
                # dispatch_a captured the compute stream before the index reset.
                previous = buffer.capture()
        pr, pd, pe, mask, previous = buffer.get_dispatch_layout(
            ids, self.num_local_experts * WORLD,
            previous_event=previous, async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None,
        )
        options = dict(
            topk_idx=ids, topk_weights=weights,
            num_tokens_per_rank=pr, num_tokens_per_rdma_rank=pd,
            num_tokens_per_expert=pe, is_token_in_rank=mask,
            expert_alignment=self.alignment, config=DeepEPConfig.get_instance().normal_dispatch_config,
            previous_event=previous, async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None and normal.async_finish,
            num_worst_tokens=WORLD * self.rows,
        )
        if plain_tail:
            recv, self.recv_ids, self.recv_weights, counts, handle, event = buffer.dispatch(
                x, num_recv_tokens_per_expert_as_cuda=True, **options,
            )
            if not isinstance(counts, torch.Tensor) or counts.device != ids.device or counts.shape != (self.num_local_experts,):
                raise RuntimeError("Fixed tail dispatch requires device-side aligned expert counts")
            self.recv = recv
            self.counts = counts
        else:
            recv, self.recv_ids, self.recv_weights, counts, handle, event = buffer.dispatch_scatter(
                x, self.a, self.oi, self.scale, self.mi, **options,
            )
            if counts is not None and not (isinstance(counts, list) and not counts):
                raise RuntimeError("Fixed-capacity dispatch returned host expert counts")
        normal.handle = handle
        return recv, self.recv_ids, self.recv_weights, counts, event

    def experts(self, expert):
        from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc as gemm
        from lightop import fuse_silu_mul_clamp_quant

        if self.fixed_dispatch and self.rows < FULL_ROWS:
            from hcu_sglang.layers.moe.deepep_fp8 import (
                _ep_gather_with_optional_lightop, _ep_scatter_with_optional_lightop,
            )
            from hcu_sglang.layers.moe.deepep_w4a8 import _contiguous_expert_gemms

            indices, output_index = _ep_scatter_with_optional_lightop(
                *self.recv, self.recv_ids, self.counts.to(dtype=torch.int32),
                self.a, self.scale, self.cap,
                counts_are_aligned=True,
            )
            down = _contiguous_expert_gemms(
                expert, self.a, self.scale, self.gate, self.down, indices,
                quant_buffers=(self.q, self.scale),
            )
            _ep_gather_with_optional_lightop(
                down, self.recv_ids, self.recv_weights, output_index, self.gathered,
            )
            return self.gathered

        launch_config = {} if self.fixed_dispatch else {"config": {"MODE": 1002}}
        gemm(
            (self.a, self.scale), (expert.w13_weight, expert.w13_weight_scale),
            self.gate, self.mi, **launch_config,
        )
        self._compact()
        fuse_silu_mul_clamp_quant(
            self.gate, 10.0, output=self.q, scales=self.scale, num_local_tokens_tensor=self.live,
        )
        gemm(
            (self.q, self.scale), (expert.w2_weight, expert.w2_weight_scale),
            self.down, self.mi, **launch_config,
        )
        if self.fixed_dispatch:
            from hcu_sglang.layers.moe.deepep_fp8 import _ep_gather_with_optional_lightop

            ids = self.recv_ids.masked_fill(self.oi < 0, -1)
            _ep_gather_with_optional_lightop(
                self.down, ids, self.recv_weights, self.oi, self.gathered
            )
            return self.gathered
        return self.down

    def combine(self, normal, x, previous):
        from hcu_sglang.layers.moe.deepep_current import DeepEPConfig

        if self.fixed_dispatch:
            result, _, event = normal._get_buffer().combine(
                x, normal.handle,
                config=DeepEPConfig.get_instance().normal_combine_config,
                previous_event=previous, async_finish=normal.async_finish,
                allocate_on_comm_stream=previous is not None,
            )
            return result, event
        if x.data_ptr() != self.down.data_ptr() or x.shape != self.down.shape:
            raise RuntimeError("Fixed-capacity combine received an unexpected workspace")
        result, _, event = normal._get_buffer().combine_gather(
            x, normal.handle, self.oi, self.recv_ids, self.recv_weights,
            config=DeepEPConfig.get_instance().normal_combine_config,
            previous_event=previous, async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None,
        )
        return result, event


def _supports_fixed_tail_dispatch(buffer_type):
    from hcu_sglang.layers.moe.deepep_fp8 import (
        _has_lightop_ep_moe_align,
        _has_lightop_ep_scatter,
    )

    if not (_has_lightop_ep_scatter() or _has_lightop_ep_moe_align()):
        return False
    try:
        parameters = inspect.signature(buffer_type.dispatch).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    return {"num_worst_tokens", "num_recv_tokens_per_expert_as_cuda"} <= parameters.keys()


def reserve_for_model(model):
    from hcu_sglang.layers.moe.deepep_current import Buffer, Config, DeepEPConfig

    if getattr(model.config, "model_type", None) != "deepseek_v41":
        return
    for module in model.modules():
        if getattr(module, "is_nextn", True) or not hasattr(module, "experts"):
            continue
        expert = module.experts
        dispatcher = _dispatcher(expert)
        if dispatcher is None or not getattr(expert, "_hcu_slimquant_w4a8_contiguous_hipc", False):
            continue
        device = expert.w13_weight.device
        mode = _prefill_graph_mode(device.index)
        if mode is None:
            return
        if mode == "full":
            cfg = DeepEPConfig.get_instance().normal_combine_config or Buffer.get_combine_config(WORLD)
            required = Config(24, 4, 512, 6, 128).get_nvl_buffer_size_hint(H * 2, WORLD)
            if cfg.get_nvl_buffer_size_hint(H * 2, WORLD) < required:
                raise RuntimeError("Unified Prefill M4096 requires the DAS enlarged DeepEP NVL buffer")
        if device.index not in _arenas:
            from deepgemm import (
                m_grouped_w4a8_gemm_nt_contiguous_hipc,
                m_grouped_w4a8_gemm_nt_masked_hipc,
            )

            if not all("config" in inspect.signature(op).parameters for op in (
                m_grouped_w4a8_gemm_nt_contiguous_hipc, m_grouped_w4a8_gemm_nt_masked_hipc,
            )):
                raise RuntimeError("Unified Prefill requires configurable DeepGEMM HIPC kernels")
            num_local_experts = dispatcher._normal_dispatcher.num_local_experts
            fixed_dispatch = mode == "compute" and hasattr(Buffer, "dispatch_scatter")
            arena = _NormalArena(
                device, num_local_experts, compute_only=mode == "compute",
                fixed_dispatch=fixed_dispatch,
            )
            arena.tail = None
            arena.multi_tail = None
            if mode == "full":
                arena.multi_tail = _NormalArena(device, num_local_experts, rows=MULTI_TAIL_ROWS)
            elif fixed_dispatch and _supports_fixed_tail_dispatch(Buffer):
                arena.tail = _NormalArena(
                    device, num_local_experts, fixed_dispatch=True, rows=TAIL_ROWS,
                )
                arena.multi_tail = _NormalArena(
                    device, num_local_experts, fixed_dispatch=True, rows=MULTI_TAIL_ROWS,
                )
            _arenas[device.index] = arena
            logger.info(
                "DSV41 Unified Prefill reserved %s Graph arena before KV planning (local experts=%d)",
                "fixed Normal and compute" if fixed_dispatch else mode,
                num_local_experts,
            )
        return


@contextmanager
def _borrow_workspace(x, rows, width, dtype):
    arena = _arenas.get(x.device.index) if x.is_cuda else None
    if (
        arena is None
        or arena.active
        or x.ndim not in (2, 3)
        or x.shape[-1] != width
        or x.dtype != dtype
        or not x.is_contiguous()
        or x.requires_grad
        or arena.down.device != x.device
        or not 0 < rows <= arena.down.shape[0]
        or x.untyped_storage().data_ptr() in (
            arena.a.untyped_storage().data_ptr(),
            arena.down.untyped_storage().data_ptr(),
        )
        or is_capturing()
        or torch.cuda.is_current_stream_capturing()
    ):
        yield None
        return
    stream = torch.cuda.current_stream(x.device)
    if arena.stream is not None and arena.stream != stream.cuda_stream:
        stream.wait_event(arena.event)
    arena.active = True
    try:
        yield arena
    finally:
        try:
            stream = torch.cuda.current_stream(x.device)
            arena.event.record(stream)
            arena.stream = stream.cuda_stream
        finally:
            arena.active = False


@contextmanager
def reusable_contiguous_workspace(x, scales, rows, gate_width, down_width):
    if (
        not x.is_cuda
        or x.ndim != 2
        or (gate_width, down_width) != (2 * I, H)
        or (arena := _arenas.get(x.device.index)) is None
        or scales.untyped_storage().data_ptr() == arena.scale.untyped_storage().data_ptr()
    ):
        yield None
        return
    with _borrow_workspace(x, rows, H, torch.int8) as workspace:
        if workspace is None:
            yield None
        else:
            yield workspace.a[:rows], workspace.scale[:rows], workspace.gate[:rows], workspace.down[:rows]


@contextmanager
def reusable_masked_gate_workspace(layer, x):
    if (
        x.ndim != 3
        or x.shape[0] not in (48, 56)
        or getattr(layer, "_dsv41_tail_graph", False)
        or tuple(layer.w13_weight_scale.shape) != (x.shape[0], 2 * I, 1)
        or tuple(layer.w2_weight_scale.shape) != (x.shape[0], H, 1)
    ):
        yield None
        return
    rows = x.shape[0] * x.shape[1]
    with _borrow_workspace(x, rows, H, torch.int8) as workspace:
        yield None if workspace is None else workspace.gate[:rows].view(*x.shape[:2], 2 * I)


def replay_contiguous_gemms(layer, m_indices, run, down):
    arena = getattr(layer, "_dsv41_compute_graph", None)
    if arena is None:
        return False
    rows = m_indices.numel()
    entry = getattr(layer, "_dsv41_compute_graph_entry", None)
    if entry is False or rows > (arena.gemm_rows if entry is None else entry[0]):
        return False
    if entry is None:
        graph_rows = min(arena.gemm_rows, triton.cdiv(rows, FULL_ROWS) * FULL_ROWS + FULL_ROWS)
    else:
        graph_rows, graph = entry
    arena.mi[:rows].copy_(m_indices)
    arena.mi[rows:graph_rows].fill_(-1)
    if entry is None:
        valid = m_indices >= 0
        reference = run(rows, m_indices)[valid]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(
                graph_rows, arena.mi[:graph_rows],
                quant_buffers=(arena.gemm_quant[:graph_rows], arena.gemm_scales[:graph_rows]),
            )
        graph.replay()
        if not torch.equal(reference, down[valid]):
            layer._dsv41_compute_graph_entry = False
            logger.warning("DSV41 W4A8 compute Graph output differs from eager for layer=%d", layer.layer_id)
            return False
        layer._dsv41_compute_graph_entry = graph_rows, graph
        logger.info("DSV41 W4A8 compute Graph captured layer=%d M=%d", layer.layer_id, graph_rows)
    else:
        graph.replay()
    return True


@contextmanager
def reusable_cp_workspace(x, cp_size):
    if not x.is_cuda or x.ndim != 2 or x.shape[1] not in (H, 3 * H) or cp_size != WORLD:
        yield None
        return
    from sglang.srt.distributed.device_communicators.pynccl_allocator import is_symmetric_memory_enabled
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe import is_tbo_enabled

    parallel = get_parallel()
    if (
        is_tbo_enabled()
        or (is_allocation_symmetric() and is_symmetric_memory_enabled())
        or parallel.attn_cp_size != WORLD
        or parallel.moe_ep_size != WORLD
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.ranks != parallel.moe_ep_group.ranks
    ):
        yield None
        return
    rows, width = x.shape[0] * cp_size, x.shape[1]
    capacity = rows * (width // H)
    with _borrow_workspace(x, capacity, width, torch.bfloat16) as workspace:
        yield None if workspace is None else workspace.down[:capacity].view(rows, width)


def _warmup_capture(run, pool, result=None, *, eager_reference=None):
    run()
    reference = run().clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        value = run()
        if result is None:
            result = value
        else:
            result.copy_(value)
        del value
    graph.replay()
    equal = torch.equal(result, reference)
    if eager_reference is not None:
        live_rows = eager_reference.shape[0]
        live_result = result[:live_rows]
        matches_eager = torch.equal(live_result, eager_reference)
        if not (equal and matches_eager):
            logger.warning(
                "DSV41 MoE Graph M=%d replay_vs_fixed=%s fixed_vs_eager=%s "
                "replay_vs_eager_different_elements=%d",
                live_rows, equal, torch.equal(reference[:live_rows], eager_reference),
                torch.count_nonzero(live_result != eager_reference).item(),
            )
        equal = equal and matches_eager
    if not _all_ranks_match(equal):
        if eager_reference is not None:
            return False, eager_reference
        raise RuntimeError("DSV41 Unified Prefill Graph does not match eager output")
    return graph, result


def _all_ranks_match(equal):
    matches = torch.tensor(int(equal), dtype=torch.int32, device="cpu")
    dist.all_reduce(matches, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    return bool(matches.item())


def _static_batch(forward_batch, count):
    return SimpleNamespace(
        forward_mode=forward_batch.forward_mode,
        moe_num_token_non_padded=lambda: count,
        contains_image_inputs=lambda: False,
        hcu_moe_valid_token_mask=None,
    )


@contextmanager
def _normal_context(module, normal, arena):
    if arena.active:
        raise RuntimeError("Concurrent use of the DSV41 Normal Graph arena")
    arena.active = True
    module._dsv41_graph_active = True
    normal._dsv41_fixed_graph = module.experts._dsv41_fixed_graph = arena
    try:
        buffer = normal._get_buffer()
        if buffer.runtime.get_num_rdma_ranks() != 1:
            raise RuntimeError("DSV41 fixed Normal Graph requires intranode EP8")
        yield buffer
    finally:
        normal._dsv41_fixed_graph = module.experts._dsv41_fixed_graph = None
        arena.recv_ids = arena.recv_weights = None
        arena.recv = arena.counts = None
        module._dsv41_graph_active = arena.active = False


def _normal_forward(module, x, batch, count, dispatcher, arena):
    expert = module.experts
    normal = dispatcher._normal_dispatcher
    num_local_experts = arena.num_local_experts
    if (
        dispatcher._get_impl() is not normal
        or normal.num_local_experts != num_local_experts
        or not getattr(expert, "_hcu_slimquant_w4a8_contiguous_hipc", False)
        or expert.moe_runner_config.swiglu_limit != 10.0
        or expert.w4a8_padded_intermediate_size != I
        or tuple(expert.w13_weight_scale.shape) != (num_local_experts, 2 * I, 1)
        or tuple(expert.w2_weight_scale.shape) != (num_local_experts, H, 1)
        or not normal.quant_config.get("hcu_w4a8_int8_dispatch", False)
    ):
        return None
    rows = x.shape[0]
    if rows != arena.rows and (rows > arena.rows or count is None):
        return None
    graphs = getattr(module, "_dsv41_normal_graphs", None)
    if graphs is None:
        graphs = module._dsv41_normal_graphs = {}
    entry = graphs.get(arena.rows)
    cached_graph = entry[0] if entry is not None else None
    if cached_graph is False:
        return None
    count_dtype = None if count is None else count.dtype
    if cached_graph is not None and entry[1] != count_dtype:
        if not arena.fixed_dispatch:
            return None
        raise RuntimeError("DSV41 Normal Graph live-count contract changed")
    multi_request = batch.batch_size > 1
    full_multi = multi_request and not arena.fixed_dispatch
    shape = (rows, multi_request)
    checked_shapes = {} if entry is None else entry[2]
    if checked_shapes.get(shape) is False:
        return None
    eager_reference = None
    if (arena.fixed_dispatch or full_multi) and shape not in checked_shapes:
        module._dsv41_graph_active = True
        try:
            eager_reference = module.forward_deepep(x, batch).clone()
        finally:
            module._dsv41_graph_active = False
    stream = torch.cuda.current_stream(x.device)
    if arena.stream is not None and arena.stream != stream.cuda_stream:
        stream.wait_event(arena.event)
    if count is not None:
        if arena.count is None:
            arena.count = count.clone()
        else:
            arena.count.copy_(count)
    graph = cached_graph
    with _normal_context(module, normal, arena) as buffer:
        if getattr(buffer, "_hcu_fixed_dispatch_pending", False) and graph is None:
            buffer._hcu_fixed_dispatch_event.synchronize()
            buffer._hcu_fixed_dispatch_pending = False
        if rows == arena.rows:
            arena.fixed.copy_(x)
        else:
            arena.fixed[:rows].copy_(x)
            arena.fixed[rows:].zero_()
        if graph is None:
            if arena.pool is None:
                arena.pool = torch.cuda.graph_pool_handle()
            static_batch = _static_batch(batch, arena.count if count is not None else None)
            graph, result = _warmup_capture(
                lambda: module.forward_deepep(arena.fixed, static_batch),
                arena.pool, arena.result,
                eager_reference=eager_reference,
            )
            if graph is False:
                logger.warning("DSV41 Normal Graph fell back after eager comparison layer=%d", module.layer_id)
            else:
                logger.info("DSV41 Normal Graph captured layer=%d M=%d", module.layer_id, x.shape[0])
        else:
            graph.replay()
            result = arena.result
            if eager_reference is not None:
                if _all_ranks_match(torch.equal(result[:rows], eager_reference)):
                    logger.info(
                        "DSV41 Normal Graph replay matches eager layer=%d M=%d bs=%d",
                        module.layer_id, rows, batch.batch_size,
                    )
                else:
                    graph, result = False, eager_reference
                    logger.warning(
                        "DSV41 Normal Graph replay differs from eager layer=%d M=%d bs=%d",
                        module.layer_id, rows, batch.batch_size,
                    )
        if eager_reference is not None:
            checked_shapes[shape] = graph is not False
        if full_multi and graph is False:
            graph = cached_graph
        if entry is None or graph is not cached_graph:
            graphs[arena.rows] = graph, count_dtype, checked_shapes
        arena.event.record(stream)
        arena.stream = stream.cuda_stream
        buffer._hcu_fixed_dispatch_event = arena.event
        buffer._hcu_fixed_dispatch_pending = True
    return result if rows == arena.rows else result[:rows]


@contextmanager
def _tail_context(module, dispatcher):
    ll = dispatcher._low_latency_dispatcher
    module._dsv41_graph_active = module.experts._dsv41_tail_graph = True
    dispatcher._dsv41_tail_active = True
    capacity = ll.num_max_dispatch_tokens_per_rank
    try:
        ll.num_max_dispatch_tokens_per_rank = TAIL_ROWS
        ll._get_buffer()
        yield
    finally:
        ll.num_max_dispatch_tokens_per_rank = capacity
        dispatcher._dsv41_tail_active = False
        module._dsv41_graph_active = module.experts._dsv41_tail_graph = False


def _tail_forward(module, x, batch, count, dispatcher, *, compare_normal=False):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    tail = getattr(get_attn_backend().forward_metadata, "late_layer_tail", None)
    meta = getattr(tail, "cp_metadata", None)
    ll = getattr(dispatcher, "_low_latency_dispatcher", None)
    if (
        ll is None
        or meta is None
        or max(meta.per_rank_actual_token) != TAIL_ROWS
        or ll.num_max_dispatch_tokens_per_rank != TAIL_ROWS
        or not getattr(module.experts, "_hcu_slimquant_w4a8_hipc", False)
        or not ll.quant_config.get("hcu_w4a8_int8_dispatch", False)
    ):
        return None

    entry = getattr(module, "_dsv41_tail_entry", None)
    if entry is False:
        return None
    eager_reference = None
    if entry is None:
        mem = torch.tensor(torch.cuda.mem_get_info(x.device)[0], dtype=torch.int64, device="cpu")
        dist.all_reduce(mem, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
        if mem.item() < 256 << 20:
            module._dsv41_tail_entry = False
            return None
        if compare_normal:
            module._dsv41_graph_active = True
            try:
                eager_reference = module.forward_deepep(x, batch).clone()
            finally:
                module._dsv41_graph_active = False
    if x.device not in _tail_pools:
        _tail_pools[x.device] = (torch.empty_like(x), torch.cuda.graph_pool_handle())
    fixed, pool = _tail_pools[x.device]
    fixed.copy_(x)
    with _tail_context(module, dispatcher):
        if entry is None:
            static_count = count.clone() if count is not None else None
            static_batch = _static_batch(batch, static_count)
            graph, result = _warmup_capture(
                lambda: module.forward_deepep(fixed, static_batch), pool,
                eager_reference=eager_reference,
            )
            if graph is False:
                module._dsv41_tail_entry = False
                logger.warning("DSV41 Low Latency Graph fell back after eager comparison layer=%d", module.layer_id)
                return None
            entry = module._dsv41_tail_entry = (graph, result, static_count)
            logger.info("DSV41 Low Latency Graph captured layer=%d M=%d", module.layer_id, TAIL_ROWS)
        else:
            graph, _, static_count = entry
            if (count is None) != (static_count is None) or (
                count is not None and count.dtype != static_count.dtype
            ):
                raise RuntimeError("DSV41 Low Latency Graph live-count contract changed")
            if count is not None:
                static_count.copy_(count)
            graph.replay()
    return entry[1]


def maybe_forward(module, x, batch):
    if (
        getattr(module, "_dsv41_graph_active", False)
        or batch is None
        or not batch.forward_mode.is_context_parallel_extend()
        or not batch.extend_seq_lens_cpu
        or len(batch.extend_seq_lens_cpu) != batch.batch_size
        or sum(batch.extend_seq_lens_cpu) != WORLD * FULL_ROWS
        or getattr(batch, "hcu_moe_valid_token_mask", None) is not None
        or module.is_hash
        or batch_uses_vl_routing(module.gate, batch)
        or getattr(module, "_shared_expert_input_quant_args", None) is not None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or is_capturing()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    parallel = get_parallel()
    if (
        parallel.attn_cp_size != WORLD
        or parallel.moe_ep_size != WORLD
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.ranks != parallel.moe_ep_group.ranks
        or get_exec().moe.enable_eplb
        or not isinstance(get_global_expert_distribution_recorder(), _ExpertDistributionRecorderNoop)
    ):
        return None
    inner = _dispatcher(module.experts)
    arena = _arenas.get(x.device.index)
    if inner is None or arena is None or x.shape[1:] != (H,):
        return None
    multi_request = batch.batch_size > 1
    rows = x.shape[0]
    tail_layer = 21 <= module.layer_id < 40
    head = 0 <= module.layer_id < (40 if multi_request else 21) and rows == FULL_ROWS
    tail = tail_layer and rows == TAIL_ROWS
    multi_tail = multi_request and tail_layer and 0 < rows <= MULTI_TAIL_ROWS
    if arena.compute_only:
        if rows not in (FULL_ROWS, TAIL_ROWS) and not multi_tail:
            return None
        if arena.fixed_dispatch and (head or tail or multi_tail):
            count = batch.moe_num_token_non_padded()
            if count is not None and (count.device != x.device or count.numel() != 1):
                raise RuntimeError("DSV41 Prefill Graph requires a device scalar live count")
            if tail and not multi_request:
                result = _tail_forward(module, x, batch, count, inner, compare_normal=True)
                if result is not None:
                    return result
            normal_arena = arena if head else arena.tail if tail else arena.multi_tail
            if normal_arena is not None:
                result = _normal_forward(module, x, batch, count, inner, normal_arena)
                if result is not None:
                    return result
        module._dsv41_graph_active = True
        module.experts._dsv41_compute_graph = arena
        try:
            return module.forward_deepep(x, batch)
        finally:
            module.experts._dsv41_compute_graph = None
            module._dsv41_graph_active = False
    normal_arena = arena if head else arena.multi_tail if multi_tail else None
    if normal_arena is None and (multi_request or not tail):
        return None
    count = batch.moe_num_token_non_padded()
    if count is not None and (count.device != x.device or count.numel() != 1):
        raise RuntimeError("DSV41 Prefill Graph requires a device scalar live count")
    if normal_arena is not None:
        return _normal_forward(module, x, batch, count, inner, normal_arena)
    return _tail_forward(module, x, batch, count, inner)
