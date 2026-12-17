"""Optional HY4 formal DFLY seed exchange for Mooncake PD."""

from contextvars import ContextVar
from dataclasses import dataclass
import logging

import torch

logger = logging.getLogger(__name__)
SEED_VERSION = 1
HEADER_WORDS = 5  # version, room lo, room hi, prompt length, boundary token
HEADER_BYTES = HEADER_WORDS * 8
_capture = ContextVar("hy4_dfly_pd_seed_capture", default=None)


def seed_shape(model_config, mode, transport, spec_algorithm):
    from sglang.srt.environ import envs

    if (
        not envs.SGLANG_HY4_DFLY_PD_SEED.get()
        or transport != "mooncake"
        or mode not in ("prefill", "decode")
        or (mode == "decode" and spec_algorithm != "DFLY")
        or (mode == "prefill" and spec_algorithm is not None)
        or model_config.dtype != torch.bfloat16
    ):
        return None
    config = model_config.hf_config
    # _HCU_HY4_FLASH_PD_SEED: Support both HY4 formal and HY4-Flash (all 5 DFLY target layers are DSA)
    archs = getattr(config, "architectures", None) or []
    if not any(a in archs for a in ("HYV4VLForConditionalGeneration", "HYV4FlashForConditionalGeneration")):
        return None
    layers = getattr(config, "dfly_target_index_layer", ())
    topk = getattr(config, "dfly_target_index_topk", 0)
    text = config.text_config
    if not layers or topk <= 0 or getattr(text, "index_kpool", None):
        return None
    shape = (text.hidden_size, len(layers), topk)
    # Every row, including the last, starts with an int64 header.
    return shape if seed_row_bytes(shape) % 8 == 0 else None


def seed_row_bytes(shape):
    hidden, layers, topk = shape
    return HEADER_BYTES + hidden * 2 + layers * topk * 4


def wire_descriptor(kv_args):
    shape = getattr(kv_args, "dfly_pd_seed_shape", None)
    if shape is None:
        return ()
    return (kv_args.aux_data_ptrs[-1], kv_args.aux_item_lens[-1], SEED_VERSION, *shape)


def destination_aux_ptrs(kv_args, base_ptrs, peer):
    local = wire_descriptor(kv_args)
    if local and peer and peer[0] > 0 and peer[1:] == local[1:]:
        return [*base_ptrs, peer[0]]
    return base_ptrs


def send_aux(original, self, req, prefill_aux_index, dst_aux_ptrs):
    if getattr(self.kv_args, "dfly_pd_seed_shape", None) is not None:
        peer = self.decode_kv_args_table.get(req.mooncake_session_id)
        if peer is not None and len(dst_aux_ptrs) == len(self.kv_args.aux_data_ptrs) - 1:
            dst_aux_ptrs = destination_aux_ptrs(
                self.kv_args, dst_aux_ptrs, getattr(peer, "dfly_pd_seed", ())
            )
    return original(self, req, prefill_aux_index, dst_aux_ptrs)


def send_aux_tcp(original, self, req, prefill_aux_index, dst_aux_ptrs):
    if (
        getattr(self.kv_args, "dfly_pd_seed_shape", None) is None
        or len(dst_aux_ptrs) != len(self.kv_args.aux_data_ptrs) - 1
    ):
        return original(self, req, prefill_aux_index, dst_aux_ptrs)

    # The native TCP path iterates source pointers, including our optional
    # tail. A legacy receiver only owns the base buffers.
    from hcu_sglang.disagg.common_utils import AuxDataCodec

    for i, (ptr, length) in enumerate(zip(
        self.kv_args.aux_data_ptrs[:-1], self.kv_args.aux_item_lens[:-1], strict=True
    )):
        self.send_aux_data_to_endpoint(
            remote=req.endpoint, dst_port=req.dst_port, room=req.room,
            buffer_index=i, aux_index=req.dst_aux_index,
            data=AuxDataCodec.serialize_data_from_buffer(
                ptr + length * prefill_aux_index, length
            ),
        )
    return 0


def room_words(room):
    return (room & 0xFFFFFFFF, room >> 32)


def seed_views(row, shape):
    hidden, layers, topk = shape
    return (
        row[:HEADER_BYTES].view(torch.int64),
        row[HEADER_BYTES : HEADER_BYTES + hidden * 2].view(torch.bfloat16),
        row[HEADER_BYTES + hidden * 2 :].view(torch.int32).view(layers, topk),
    )


def write_seed(row, shape, req):
    header, hidden, topk = seed_views(row, shape)
    header.zero_()
    payload = getattr(req, "_hy4_dfly_pd_seed", None)
    if payload is None or req.bootstrap_room is None or not req.output_ids:
        return
    req._hy4_dfly_pd_seed = None
    hidden.copy_(payload[0])
    topk.copy_(payload[1])
    header.copy_(torch.tensor(
        [SEED_VERSION, *room_words(req.bootstrap_room), len(req.origin_input_ids),
         req.output_ids[-1]],
        dtype=torch.int64,
    ))


def read_seed(row, shape, req):
    if req.bootstrap_room is None or len(req.output_ids) != 1:
        return None
    header, hidden, topk = seed_views(row, shape)
    prompt_len = len(req.origin_input_ids)
    expected = [SEED_VERSION, *room_words(req.bootstrap_room), prompt_len,
                req.output_ids[-1]]
    if prompt_len == 0 or header.tolist() != expected:
        return None
    if (
        not ((topk >= -1) & (topk < prompt_len)).all().item()
        or not (
            ((topk >= 0).sum(dim=1) >= min(prompt_len, max(1, topk.shape[1] - 3)))
            & ((topk >= 0).sum(dim=1) <= min(prompt_len, topk.shape[1]))
        ).all().item()
        or not torch.isfinite(hidden).all().item()
    ):
        return None
    return hidden.clone(), topk.clone()


def last_query_rows(lengths, final_rows, rank, size):
    end = 0
    req_ids, rows = [], []
    for i, (length, is_final) in enumerate(zip(lengths, final_rows, strict=True)):
        end += length
        if is_final and length > 0 and (end - 1) % size == rank:
            req_ids.append(i)
            rows.append((end - 1) // size)
    return req_ids, rows


@dataclass
class PrefillCapture:
    layer_ids: tuple
    rows: torch.Tensor
    group: object
    lengths: tuple
    final_rows: tuple
    pickers: dict

    def record(self, layer_id, indices, forward_batch):
        if (
            layer_id not in self.layer_ids
            or indices is None
            or indices.ndim != 2
            or indices.shape[1] != self.rows.shape[2]
            or not forward_batch.forward_mode.is_extend()
        ):
            return
        from sglang.srt.layers.cp.base import is_interleave
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from hcu_sglang.dsa_utils import can_dsa_prefill_cp_round_robin_split
        from hcu_sglang.layers.attention.current_dsa.dsa_topk_backend import (
            TopkTransformMethod,
        )

        rank = self.group.rank_in_group
        lengths = forward_batch.extend_seq_lens_cpu
        if (
            not lengths
            or tuple(lengths[:-1]) != self.lengths[:-1]
            or lengths[-1] < self.lengths[-1]
        ):
            return
        # _HCU_HY4_FLASH_PD_SEED_CP: HY4-Flash CP8 uses cp_strategy='interleave'
        # (InterleaveContextParallelMetadata) rather than dsa_prefill_cp_mode='round-robin-split'.
        cp_active = self.group.world_size > 1 and (
            can_dsa_prefill_cp_round_robin_split(forward_batch)
            or (is_interleave() and forward_batch.attn_cp_metadata is not None)
        )
        if cp_active and not is_interleave():
            return
        if not cp_active and (rank != 0 or forward_batch.attn_cp_metadata is not None):
            return
        size = self.group.world_size if cp_active else 1
        key = (rank, size)
        if key not in self.pickers:
            req_ids, rows = last_query_rows(self.lengths, self.final_rows, rank, size)
            if not rows:
                self.pickers[key] = None
                return
            self.pickers[key] = (
                torch.tensor(req_ids, device=indices.device, dtype=torch.long),
                torch.tensor(rows, device=indices.device, dtype=torch.long),
                rows[-1],
            )
        picker = self.pickers[key]
        if picker is None:
            return
        req_ids, rows, last_row = picker
        if last_row >= indices.shape[0]:
            return
        backend = get_attn_backend()
        if not hasattr(backend, "get_indexer_metadata"):
            return
        metadata = backend.get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return
        selected = indices.index_select(0, rows).to(torch.int32)
        if envs.SGLANG_DSA_FUSE_TOPK.get() and not metadata.force_unfused_topk:
            if metadata.topk_transform_method != TopkTransformMethod.RAGGED:
                # PAGED fused indices are physical and cannot cross the PD wire.
                return
            offsets = metadata.attn_metadata.topk_indices_offset
            if offsets is None or offsets.ndim != 1 or last_row >= offsets.shape[0]:
                return
            row_offsets = offsets.index_select(0, rows).to(torch.int32)
            selected = torch.where(selected >= 0, selected - row_offsets[:, None], -1)
        self.rows[self.layer_ids.index(layer_id)].index_copy_(0, req_ids, selected)


def capture_prefill_topk(layer_id, indices, forward_batch):
    capture = _capture.get()
    if capture is not None:
        capture.record(layer_id, indices, forward_batch)


def capture_prefill_seed(
    original, self, batch, forward_batch=None, pp_proxy_tensors=None,
    is_verify=False, skip_attn_backend_init=None, *, capture_hidden_mode=None,
    return_hidden_states_before_norm=False, return_kv_loc_plan=False,
):
    from sglang.srt.distributed.parallel_state import get_attn_cp_group
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.runtime_context import get_disagg, get_spec

    kwargs = dict(
        forward_batch=forward_batch, pp_proxy_tensors=pp_proxy_tensors,
        is_verify=is_verify, skip_attn_backend_init=skip_attn_backend_init,
        capture_hidden_mode=capture_hidden_mode,
        return_hidden_states_before_norm=return_hidden_states_before_norm,
        return_kv_loc_plan=return_kv_loc_plan,
    )
    shape = None
    if (
        batch is not None
        and batch.forward_mode.is_extend()
        and not is_verify
        and capture_hidden_mode is None
        and not return_hidden_states_before_norm
        and not batch.return_hidden_states
        and not batch.is_prefill_only
        and batch.seq_lens_cpu is not None
        and self.pp_group.world_size == 1
    ):
        disagg = get_disagg()
        if disagg.disaggregation_mode == "prefill":
            shape = seed_shape(
                self.model_runner.model_config, "prefill",
                disagg.disaggregation_transfer_backend, get_spec().speculative_algorithm,
            )
    if shape is None or not batch.extend_lens:
        return original(self, batch, **kwargs)
    # The schedule lengths exclude CP padding. Skip middle chunks and select
    # only request rows that reached the prompt boundary in this forward.
    final_rows = tuple(
        length > 0 and seq_len == len(req.origin_input_ids)
        for req, seq_len, length in zip(
            batch.reqs, batch.seq_lens_cpu.tolist(), batch.extend_lens, strict=True
        )
    )
    if not any(final_rows):
        return original(self, batch, **kwargs)

    config = self.model_runner.model_config.hf_config
    group = get_attn_cp_group()
    rows = torch.full(
        (shape[1], batch.batch_size(), shape[2]), -1,
        dtype=torch.int32, device=self.model_runner.device,
    )
    capture = PrefillCapture(
        tuple(config.dfly_target_index_layer), rows, group, tuple(batch.extend_lens),
        final_rows, {},
    )
    token = _capture.set(capture)
    kwargs["capture_hidden_mode"] = CaptureHiddenMode.LAST
    try:
        result = original(self, batch, **kwargs)
    finally:
        _capture.reset(token)

    # Only the owner of each last query row contributes. Every CP rank enters
    # this collective, including ranks owning no final query in this forward.
    if group.world_size > 1:
        torch.distributed.all_reduce(
            rows, op=torch.distributed.ReduceOp.MAX, group=group.device_group,
        )
    hidden = result.logits_output.hidden_states if result.logits_output is not None else None
    if result.logits_output is not None:
        result.logits_output.hidden_states = None
    if hidden is not None and hidden.shape == (batch.batch_size(), shape[0]):
        hidden_cpu = torch.empty(hidden.shape, dtype=torch.bfloat16, pin_memory=True)
        topk = rows.transpose(0, 1).contiguous()
        topk_cpu = torch.empty(topk.shape, dtype=torch.int32, pin_memory=True)
        hidden_cpu.copy_(hidden, non_blocking=True)
        topk_cpu.copy_(topk, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        result._hy4_dfly_pd_seed = (hidden_cpu, topk_cpu, done)
        if group.rank_in_group == 0 and not getattr(self, "_hy4_dfly_pd_capture_logged", False):
            logger.info("HY4 DFLY captured prefill seed candidates for PD transfer")
            self._hy4_dfly_pd_capture_logged = True
    return result


_PINNED_STAGING_SLOTS = 8


class _PinnedSeedStagingRing:
    """Small ring of pinned host staging buffers for truly async H2D seed copies."""

    def __init__(self, num_slots: int = _PINNED_STAGING_SLOTS):
        self._slots = [None] * num_slots
        self._cursor = 0

    def stage_and_copy(self, hidden_list, topk_list, bonus_ids, device):
        if device.type != "cuda" or not torch.cuda.is_available():
            return (
                torch.stack(hidden_list).to(device, non_blocking=True),
                torch.stack(topk_list).to(device, non_blocking=True),
                torch.tensor(bonus_ids, dtype=torch.int64).to(device, non_blocking=True),
            )
        bs = len(hidden_list)
        h_dtype = hidden_list[0].dtype
        t_dtype = topk_list[0].dtype
        idx = self._cursor
        self._cursor = (self._cursor + 1) % len(self._slots)
        slot = self._slots[idx]
        if slot is not None:
            h_buf, t_buf, b_buf, ev = slot
            if not ev.query():
                ev.synchronize()
            if (
                h_buf.shape[0] < bs
                or h_buf.shape[1:] != hidden_list[0].shape
                or h_buf.dtype != h_dtype
                or t_buf.shape[0] < bs
                or t_buf.shape[1:] != topk_list[0].shape
                or t_buf.dtype != t_dtype
            ):
                slot = None
        if slot is None:
            cap = max(bs, 8)
            h_buf = torch.empty(
                (cap, *hidden_list[0].shape), dtype=h_dtype, pin_memory=True
            )
            t_buf = torch.empty(
                (cap, *topk_list[0].shape), dtype=t_dtype, pin_memory=True
            )
            b_buf = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
            ev = torch.cuda.Event()
            self._slots[idx] = (h_buf, t_buf, b_buf, ev)
        else:
            h_buf, t_buf, b_buf, ev = slot

        h_view = h_buf[:bs]
        t_view = t_buf[:bs]
        b_view = b_buf[:bs]
        torch.stack(hidden_list, out=h_view)
        torch.stack(topk_list, out=t_view)
        for i, tok_id in enumerate(bonus_ids):
            b_view[i] = tok_id

        hidden_dev = h_view.to(device, non_blocking=True)
        topk_dev = t_view.to(device, non_blocking=True)
        bonus_dev = b_view.to(device, non_blocking=True)
        ev.record(torch.cuda.current_stream(device))
        return hidden_dev, topk_dev, bonus_dev


def initialize_decode_batch(scheduler, batch):
    payloads = [getattr(req, "_hy4_dfly_pd_seed", None) for req in batch.reqs]
    for req, payload in zip(batch.reqs, payloads, strict=True):
        if payload is not None:
            req._hy4_dfly_pd_seed = None
    if not payloads or any(payload is None for payload in payloads):
        return False
    for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist(), strict=True):
        if (
            len(req.output_ids) != 1
            or req.retracted_stain
            or seq_len != len(req.origin_input_ids)
            or req.kv.kv_committed_len != seq_len
        ):
            return False

    from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

    worker = scheduler.draft_worker
    device = batch.req_pool_indices.device
    ring = getattr(worker, "_hy4_pd_seed_staging_ring", None)
    if ring is None:
        ring = _PinnedSeedStagingRing()
        worker._hy4_pd_seed_staging_ring = ring
    hidden, logical, bonus = ring.stage_and_copy(
        [p[0] for p in payloads],
        [p[1] for p in payloads],
        [r.output_ids[-1] for r in batch.reqs],
        device,
    )
    physical = scheduler.req_to_token_pool.req_to_token[
        batch.req_pool_indices[:, None, None], logical.clamp_min(0).long()
    ]
    worker.state.write(
        req_pool_indices=batch.req_pool_indices,
        hidden=hidden,
        topk=physical.masked_fill(logical < 0, -1).transpose(0, 1),
    )
    batch.spec_info = make_draft_input_v2(
        bonus_tokens=bonus, new_seq_lens=batch.seq_lens
    )
    # process_prebuilt stashes the bonus only. The first overlap decode also
    # gathers the sequence length from FutureMap, including for reused slots.
    if batch.enable_overlap:
        scheduler.future_map.publish(batch.req_pool_indices, batch.seq_lens)
        batch.spec_info.future_indices = batch.req_pool_indices
    if not getattr(scheduler, "_hy4_dfly_pd_seed_logged", False):
        logger.info("HY4 DFLY initialized draft state from transferred PD seed")
        scheduler._hy4_dfly_pd_seed_logged = True
    return True
