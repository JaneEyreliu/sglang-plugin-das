# SPDX-License-Identifier: Apache-2.0
"""Eager GLM Loop PD draft. Keep all KV, EP and seed exchange layouts intact."""

from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from itertools import accumulate

ENABLED = os.environ.get("SGLANG_HCU_GLM54_DRAFT_PREFILL_TAIL_ROWS", "0") == "1"


@dataclass(frozen=True)
class TailRows:
    local: tuple[int, ...]
    requests: tuple[int, ...]

    @classmethod
    def build(cls, lengths, complete, size, rank):
        if not 0 <= rank < size or len(lengths) != len(complete) or min(lengths) < 1:
            raise ValueError("Invalid interleave draft batch")
        rows, requests = [], []
        for i, end in enumerate(accumulate(lengths)):
            row, owner = divmod(end - 1, size)
            if complete[i] and owner == rank:
                rows.append(row)
                requests.append(i)
        return cls(tuple(rows), tuple(requests))

    def windows(self, chunks):
        # Preserve the original K span, mask, tie order policy and row offsets.
        # In particular do not re-plan groups using one-query request lengths.
        if not self.local:
            return
        pos = 0
        for lo, hi, *fields in chunks:
            while pos < len(self.local) and self.local[pos] < hi:
                row = self.local[pos]
                if row < lo:
                    raise RuntimeError("Draft tail outside MQA window")
                yield (row, row + 1, *fields)
                pos += 1
        if pos != len(self.local):
            raise RuntimeError("Incomplete draft MQA windows")


@dataclass
class _Execution:
    rows: TailRows
    index: object
    full_rows: int = 0


# Forward-scoped, including exceptions and nested calls. No state on reused
# DSA metadata, CP metadata, the model, or the next scheduler batch.
_active = ContextVar("glm54_draft_prefill", default=None)


def active():
    return _active.get() if ENABLED else None


def plan_for(worker, batch, **kwargs):
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

    runner = worker.draft_runner
    args = runner.server_args
    backend = runner.attn_backend
    p = get_parallel()
    if not (
        args.disaggregation_mode == "prefill"
        and type(runner.model).__name__ == "GlmLoopForConditionalGenerationNextN"
        and batch.forward_mode == ForwardMode.EXTEND
        and not batch.decoding_reqs
        and not batch.is_prefill_only
        and not getattr(batch, "return_hidden_states", False)
        and getattr(runner, "forward_observer", None) is None
        and getattr(runner, "sampling_observer", None) is None
        and getattr(runner, "canary_manager", None) is None
        and not runner.model.logits_processor.return_full_logits
        and get_exec().features.aux_hidden_state_capture is None
        and batch.tbo_split_seq_index is None
        and kwargs.get("write_cols") is None
        and not args.enable_lora
        and args.disable_prefill_cuda_graph
        and not get_spec().enable_multi_layer_eagle
        and not get_spec().speculative_use_rejection_sampling
        and not get_exec().features.enable_return_indexer_topk
        and not get_exec().features.enable_return_routed_experts
        and worker.topk == 1
        and worker.seed_dsa_topk_from_draft_extend
        and getattr(backend, "_glm54_g128", False)
        and not backend.use_fused_topk
        and backend.hisparse_coordinator is None
        and p.enable_prefill_cp
        and p.cp_strategy == "interleave"
        and 1 < p.attn_cp_size == p.tp_size == p.moe_ep_size
        and p.attn_tp_size == p.attn_dp_size == p.pp_size == 1
        and not p.dcp_enabled
        and batch.extend_lens
        and min(batch.extend_lens) > 0
        and sum(batch.extend_lens) >= p.attn_cp_size
    ):
        return None

    attn = runner.model.model.decoder.self_attn
    # Per-tensor FP8 V absorption would change its scale with the row set.
    # Restrict O to the packed GLM W8A8 path with one scale per token.
    if (
        attn.w_vc.element_size() != 2
        or getattr(attn.o_proj, "_glm_w8_plan", None) is None
        or hasattr(attn, "prepare_attention_output_gate")
    ):
        return None

    # Match process_batch_result_disagg_prefill's exact consumer mask. The
    # scheduler can advance Req.extend_end while an older step is in flight.
    done = tuple(req is not batch.chunked_req for req in batch.reqs)
    return TailRows.build(batch.extend_lens, done, p.attn_cp_size, p.attn_cp_rank)


def draft_scope(original, worker, batch, **kwargs):
    rows = plan_for(worker, batch, **kwargs)
    state = None
    if rows is not None:
        import torch
        from sglang.srt.utils.device import async_h2d

        index = async_h2d(
            list(rows.local), dtype=torch.long, device=batch.input_ids.device
        )
        state = _Execution(rows, index)
    token = _active.set(state)
    try:
        return original(worker, batch, **kwargs)
    finally:
        _active.reset(token)


def tail_windows(iterator):
    # Install at import time only. Off returns the original callable, as do
    # the two projection decorators below.
    if not ENABLED:
        return iterator

    @wraps(iterator)
    def windows(*args, **kwargs):
        chunks = iterator(*args, **kwargs)
        state = _active.get()
        return chunks if state is None else state.rows.windows(chunks)

    return windows


def tail_pmla(prefill):
    if not ENABLED:
        return prefill

    @wraps(prefill)
    def selected(nope, rotary, a, b, i, j, scale):
        state = _active.get()
        if state is None:
            return prefill(nope, rotary, a, b, i, j, scale)
        state.full_rows = nope.size(0)
        ids = state.index
        return prefill(
            nope.index_select(0, ids),
            rotary.index_select(0, ids),
            a,
            b,
            i.index_select(0, ids),
            j.index_select(0, ids),
            scale,
        )

    return selected


def restore_before_ep(core):
    if not ENABLED:
        return core

    @wraps(core)
    def restored(*args, **kwargs):
        result = core(*args, **kwargs)
        state = _active.get()
        if state is None:
            return result
        compact, logical = result
        if not state.full_rows or compact.size(0) != max(1, len(state.rows.local)):
            raise RuntimeError(
                "GLM Loop draft did not run the expected PMLA / O projection"
            )
        full = compact.new_zeros((state.full_rows, compact.size(1)))
        if state.rows.local:
            full.index_copy_(0, state.index, compact)
        # Keep the indexer's original full-size, -1-initialized logical IDs.
        return full, logical

    return restored
