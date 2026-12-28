"""QSA fused token selection for the paged decode modes.

Upstream ``QSAIndexer.select_decode_tokens`` builds the sparse selection with
separate operations: the paged
MQA score kernel, the top-k block selector and the Triton index expander.

HCU FlashAttention exposes ``qsa_paged_select_tokens_func``, which scores the
paged compressed keys, takes the top-k compressed groups, expands them to
request-relative token positions and appends the visible unfinished group inside
one API. The FA score stage uses FP32 logits workspace. The result has int32
``[rows, token_topk + compress_ratio - 1]``, request-relative positions, ``-1``
in unused slots. The default mode emits ascending positions inside a block.

Two consequences shape this hook:

1. The fused result only promises ``-1`` in *unused* slots, not that every valid
   entry precedes the padding. ``qwen_sparse_kv_extraction_compact_triton``
   packs each row into ``[cu_k[b], cu_k[b+1])`` from a valid count, so it needs
   prefix-packed rows and would mis-gather a holed result. The HCU FA paged
   sparse attention masks negative entries wherever they sit and keeps
   duplicates, so it consumes the fused result unchanged. The Triton fallback
   compacts the indices before gathering KV.
2. Deferred block expansion exists purely to postpone the third launch until
   the attention backend. The fused selector already returns expanded token
   positions, so it supersedes ``defer_expansion`` instead of honoring it.

"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from inspect import Parameter, signature
import logging

logger = logging.getLogger(__name__)

_activated = False
_prefill_activated = False


def _qsa_arch(tensor) -> str:
    from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

    if not is_hcu():
        return ""
    device_index = getattr(getattr(tensor, "device", None), "index", None)
    return get_gcn_arch(device_index or 0).split(":", 1)[0]


def _supports_paged_qsa(tensor) -> bool:
    return _qsa_arch(tensor) in ("gfx936", "gfx938")


def eligible(indexer, q, compressed_cache, compressed_page_table,
             compressed_lengths, query_positions, sequence_lengths,
             max_model_len: int) -> bool:
    """Whether the fused selector reproduces this call's contract.

    Every rejection keeps the caller on the upstream chain, so an unsupported
    pool, dtype or shape costs the fast path only, never correctness.
    """
    import torch
    if not getattr(q, "is_cuda", False) or q.dim() != 3 or q.shape[0] == 0:
        return False
    if q.dtype != torch.bfloat16 or compressed_cache.dtype != torch.bfloat16:
        return False
    if indexer.compress_ratio < 2 or indexer.token_topk % indexer.compress_ratio:
        return False
    if indexer.index_kv_heads != 1:
        return False
    if q.shape[1] < indexer.index_n_heads or q.shape[2] != indexer.index_head_dim:
        return False
    if compressed_cache.dim() != 4 or compressed_cache.shape[2] != 1:
        return False
    if compressed_cache.shape[3] != indexer.index_head_dim:
        return False
    rows = q.shape[0]
    if compressed_page_table.dim() != 2 or compressed_page_table.shape[0] != rows:
        return False
    if compressed_lengths.numel() != rows:
        return False
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        return False
    if max_model_len < indexer.token_topk // indexer.compress_ratio:
        return False
    return _supports_paged_qsa(q)


def select(selector, indexer, q, compressed_cache, compressed_page_table,
           query_positions, sequence_lengths):
    """Run the fused selector and validate the returned contract."""
    import torch

    rows = q.shape[0]
    ratio = indexer.compress_ratio
    width = indexer.token_topk + ratio - 1
    token_to_req = torch.arange(rows, dtype=torch.int32, device=q.device)
    selected = selector(
        q[:, :indexer.index_n_heads].contiguous(),
        compressed_cache,
        compressed_page_table,
        token_to_req,
        query_positions.to(device=q.device, dtype=torch.int64).contiguous(),
        sequence_lengths.to(device=q.device, dtype=torch.int32).contiguous(),
        indexer.token_topk,
        ratio,
    )
    if (selected.dtype != torch.int32 or selected.dim() != 2
            or tuple(selected.shape) != (rows, width)):
        raise RuntimeError(
            "QSA fused select returned an unexpected contract: "
            f"dtype={selected.dtype} shape={tuple(selected.shape)}, "
            f"expected int32 {(rows, width)}"
        )
    global _activated
    if not _activated:
        logger.info(
            "Qwen4 QSA fused paged selection active: Q=%s, KV=%s, topk=%s, ratio=%s",
            tuple(q.shape), tuple(compressed_cache.shape),
            indexer.token_topk, ratio)
        _activated = True
    return selected


def around_select_decode_tokens(
    original,
    indexer,
    q,
    compressed_cache,
    compressed_page_table,
    compressed_lengths,
    max_model_len,
    query_positions,
    sequence_lengths,
    defer_expansion: bool = False,
):
    def delegate():
        return original(
            indexer, q, compressed_cache, compressed_page_table,
            compressed_lengths, max_model_len, query_positions,
            sequence_lengths, defer_expansion=defer_expansion,
        )

    if not eligible(
        indexer, q, compressed_cache, compressed_page_table,
        compressed_lengths, query_positions, sequence_lengths, max_model_len,
    ):
        return delegate()
    selector = resolve_selector()
    if selector is None:
        return delegate()
    return select(selector, indexer, q, compressed_cache, compressed_page_table,
                  query_positions, sequence_lengths)


def resolve_selector():
    try:
        from flash_attn import flash_attn_interface
    except ImportError:
        return None
    from sglang.srt.environ import envs

    selector = getattr(flash_attn_interface, 'qsa_paged_select_tokens_func', None)
    if selector is None or not envs.SGLANG_HCU_QSA_DETERMINISTIC.get():
        return selector
    return _deterministic_selector(selector)


@lru_cache(maxsize=4)
def _deterministic_selector(selector):
    try:
        parameter = signature(selector).parameters.get('deterministic')
    except (TypeError, ValueError):
        parameter = None
    if parameter is None or parameter.kind not in (
        Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD,
    ):
        logger.warning(
            "HCU FA QSA selector lacks deterministic support, using the original QSA selector"
        )
        return None
    logger.info("HCU FA QSA deterministic paged selection enabled")
    return partial(selector, deterministic=True)


@dataclass(frozen=True)
class PagedPrefillPlan:
    page_table: object
    token_to_req: object
    sequence_lengths: object
    max_seq_len: int
    workspace_mib: int


@dataclass(frozen=True)
class PagedPrefillInputs:
    plan: PagedPrefillPlan
    metadata: object
    layer_id: int
    positions: object
    original: object


def prefill_plan(meta, attention_meta, positions, lengths):
    import torch
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    sparse = getattr(attention_meta, 'hcu_sparse_prefill', None)
    if sparse is None or sparse.page_table is None:
        return None
    pool = meta.token_to_kv_pool
    if (not lengths or meta.is_cuda_graph or get_parallel().attn_tp_size != 1
            or meta.compress_ratio != 4 or meta.block_topk != 512
            or getattr(pool, 'qsa_compressed_dtype', None) != torch.bfloat16
            or pool.qsa_compressed_page_size != 16 or pool.qsa_index_kv_heads != 1
            or pool.qsa_index_head_dim != 128 or not _supports_paged_qsa(positions)
            or resolve_selector() is None):
        return None
    if (_qsa_arch(positions) == "gfx938" and max(lengths) // meta.compress_ratio >= 8192
            and envs.SGLANG_HCU_QSA_PREFILL_KEY_SPAN.get()
            and not envs.SGLANG_HCU_QSA_DETERMINISTIC.get()):
        return None
    return PagedPrefillPlan(sparse.page_table, meta.token_to_batch_idx.to(torch.int32).contiguous(),
                           meta.get_seqlens_int32().contiguous(), max(lengths),
                           envs.SGLANG_HCU_QSA_PREFILL_LOGITS_MIB.get() or 128)


def select_prefill(original, indexer, q, inputs, positions, row_lengths):
    import torch

    plan = inputs.plan
    if (q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[1:] != (4, 128)
            or q.shape[0] != plan.token_to_req.numel() or q.shape[0] == 0):
        keys, starts, ends, _ = inputs.original(inputs.metadata, inputs.layer_id, inputs.positions)
        return original(indexer, q, keys, starts, ends, positions, row_lengths)
    pool = inputs.metadata.token_to_kv_pool
    cache = pool.get_qsa_compressed_k_buffer(inputs.layer_id).reshape(-1, 16, 1, 128)
    result = resolve_selector()(
        q.contiguous(), cache, plan.page_table, plan.token_to_req,
        positions.to(torch.int64).contiguous(), plan.sequence_lengths,
        indexer.token_topk, indexer.compress_ratio,
        max_seq_len=plan.max_seq_len, workspace_mib=plan.workspace_mib,
    )
    width = indexer.token_topk + indexer.compress_ratio - 1
    if result.dtype != torch.int32 or result.shape != (q.shape[0], width):
        raise RuntimeError(f'Unexpected QSA prefill selection {result.shape}, {result.dtype}')
    global _prefill_activated
    if not _prefill_activated:
        logger.info('Qwen4 QSA fused paged prefill selection active: Q=%s, pages=%s, workspace=%s MiB',
                    tuple(q.shape), tuple(plan.page_table.shape), plan.workspace_mib)
        _prefill_activated = True
    return result
