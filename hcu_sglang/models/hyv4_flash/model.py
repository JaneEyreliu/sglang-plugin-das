"""Hunyuan-4-Flash.

Hy4-Flash keeps Hy4's iHC residual streams, gated MLA and learnable sinks, and
adds:

* hybrid attention: sliding-window layers (64 heads, window 512) between DSA
  layers; both run sparse MLA, the window layers over their causal window;
* the coarse-only IndexPool indexer on the DSA layers: one pooled FP8 key per
  group of ``compress_ratio`` tokens, top groups plus the query's own group;
* Engram n-gram embeddings added to the residual streams of a few layers;
* latent routed experts and sandwich norms after every attention and FFN block.
"""

import logging
import os
from copy import copy
from typing import Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
from torch import nn

from hcu_adapter.hy4_flash_ops import hy4_flash_indexpool as indexpool_kernels
from hcu_adapter.hy4_flash_ops.hy4_flash_engram import (
    hy4_flash_engram_combine,
    hy4_flash_engram_lookup,
)
from hcu_adapter.hy4_flash_ops.hy4_ihc import (
    fused_hy4_ihc_post,
    hy4_ihc_post_pre_norm,
    ihc_fuses_out_norm,
)
from .config import (
    SLIDING_ATTENTION,
    HYV4FlashConfig,
    HYV4FlashTextConfig,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.engram import EngramHasher
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layer_boundary.adapters.attention import AttentionInputs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import RoutingMethodType, get_moe_a2a_backend
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    prepare_mm_inputs,
)
from sglang.srt.managers.schedule_batch import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, MoEGate
from sglang.srt.models.hunyuan_v4 import (
    HYV4Attention,
    HYV4HCHeadLayer,
    HYV4HCLayer,
)
from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import BumpAllocator

from . import cp as cp_runtime
from hcu_sglang.models import hyv4_dp as dp_runtime

logger = logging.getLogger(__name__)

INDEX_DIM = 128
_DIRECT_WEIGHT_UPDATE_ERROR = (
    "load_format='direct' does not refresh the Hy4-Flash fused IndexPool and "
    "Engram weights; update weights with the default load format."
)


def _maybe_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if get_parallel().tp_size > 1:
        return tensor_model_parallel_all_reduce(x)
    return x


class _FlashMRotaryEmbedding(nn.Module):
    def __init__(self, rope, mrope):
        super().__init__()
        self.rope = rope
        self.mrope = mrope

    @property
    def cos_sin_cache(self):
        return self.rope.cos_sin_cache

    @property
    def is_neox_style(self):
        return self.rope.is_neox_style

    def forward(self, positions, query, key):
        if positions.ndim == 1:
            return self.rope(positions, query, key)
        query_out, key_out = self.mrope(positions, query.flatten(1), key.flatten(1))
        return query_out.view_as(query), key_out.view_as(key)


def _build_mrope(rope_dim, max_position, theta, section, interleaved, neox_style):
    return get_rope(
        rope_dim,
        rotary_dim=rope_dim,
        max_position=max_position,
        base=theta,
        is_neox_style=neox_style,
        rope_scaling={
            "rope_type": "default",
            "mrope_section": list(section),
            "mrope_interleaved": interleaved,
        },
    )


def _logical_kv_pool_capacity(pool) -> int:
    return max(pool.size, getattr(pool, "index_buf_size", pool.size)) + 2 * pool.page_size + 1


def _hisparse_active(forward_batch: ForwardBatch) -> bool:
    if getattr(forward_batch, "hisparse_coordinator", None) is not None:
        return True
    try:
        return getattr(get_attn_backend(), "hisparse_coordinator", None) is not None
    except Exception:
        return False


class _MRopePositionStore:
    def __init__(self, section):
        self.section = tuple(section)
        self.buffer: Optional[torch.Tensor] = None

    def write(self, positions: torch.Tensor, out_cache_loc: torch.Tensor):
        if self.buffer is None:
            pool = get_token_to_kv_pool()
            slots = _logical_kv_pool_capacity(pool)
            self.buffer = torch.zeros(
                (slots, 3), dtype=torch.int32, device=positions.device
            )
        rows = min(out_cache_loc.shape[0], positions.shape[-1])
        if positions.ndim == 2:
            xyz = positions[:, :rows].t()
        else:
            xyz = positions[:rows, None].expand(-1, 3)
        slots = layout_clamp(out_cache_loc[:rows].to(torch.int64), self.buffer.shape[0])
        self.buffer[slots] = xyz.to(torch.int32)


# ---------------------------------------------------------------------------
# Sparse index selection shared by the window and IndexPool indexers.
# ---------------------------------------------------------------------------


class _RowLayout:
    """Per query row: owning batch entry and logical position."""

    def __init__(self, forward_batch: ForwardBatch, metadata, num_rows: int):
        mode = forward_batch.forward_mode
        device = forward_batch.seq_lens.device
        if mode.is_decode_or_idle():
            lengths = metadata.get_seqlens_int32()[:num_rows].to(torch.int64)
            row_to_batch = torch.arange(num_rows, device=device)
        else:
            lengths = metadata.get_seqlens_expanded()[:num_rows].to(torch.int64)
            if mode.is_target_verify():
                row_to_batch = torch.arange(num_rows, device=device)
            else:
                row_to_batch = torch.repeat_interleave(
                    torch.arange(forward_batch.batch_size, device=device),
                    forward_batch.extend_seq_lens.to(torch.int64),
                    output_size=num_rows,
                )
        self.lengths = lengths
        self.positions = (lengths - 1).contiguous()
        self.seq_lens_cpu = forward_batch.seq_lens_cpu
        self.row_to_batch = row_to_batch
        self.metadata = metadata
        self.num_rows = num_rows
        self._zero_ragged_offsets: Optional[torch.Tensor] = None

    def zero_ragged_offsets(self) -> torch.Tensor:
        if self._zero_ragged_offsets is None:
            self._zero_ragged_offsets = torch.zeros(
                self.num_rows, dtype=torch.int64, device=self.positions.device
            )
        return self._zero_ragged_offsets

    @property
    def max_tokens(self) -> int:
        """Token columns the page tables can address for every row."""
        table = self.metadata.get_page_table_1()
        if table is not None:
            return table.shape[1]
        return self.metadata.get_page_table_64().shape[1] * 64

    def slots(self, logical: torch.Tensor, rows: Optional[torch.Tensor] = None):
        """Physical KV slots of logical token positions (int64, clamped in range).

        Decode CUDA graphs drop the page_size=1 table, so fall back to the
        64-token page table."""
        if rows is None:
            rows = self.row_to_batch
        rows = rows.reshape(rows.shape + (1,) * (logical.ndim - rows.ndim))
        safe = logical.clamp_min(0)
        table = self.metadata.get_page_table_1()
        if table is not None:
            return table[rows, safe.clamp_max(table.shape[1] - 1)].to(torch.int64)
        pages = self.metadata.get_page_table_64()
        page = (safe // 64).clamp_max(pages.shape[1] - 1)
        return pages[rows, page].to(torch.int64) * 64 + safe % 64


def _row_layout(forward_batch: ForwardBatch, metadata, num_rows: int) -> _RowLayout:
    """The row layout is the same for every layer of a forward pass; the model
    resets `forward_batch.hy4f_layouts` at the start of each pass."""
    if getattr(forward_batch, "hy4f_cp_full_indexer", False):
        metadata = cp_runtime.full_indexer_metadata(forward_batch, metadata)
    cache = forward_batch.hy4f_layouts
    key = (id(metadata.attn_metadata), num_rows)
    layout = cache.get(key)
    if layout is None:
        layout = cache[key] = _RowLayout(forward_batch, metadata, num_rows)
    return layout


def _ragged_offsets(layout: "_RowLayout") -> Optional[torch.Tensor]:
    if layout.metadata.topk_transform_method != TopkTransformMethod.RAGGED:
        return None
    offsets = layout.metadata.attn_metadata.topk_indices_offset[: layout.num_rows]
    return offsets.to(torch.int64).contiguous()


def _indexer_ragged_offsets(
    layout: "_RowLayout", forward_batch: ForwardBatch
) -> Optional[torch.Tensor]:
    offsets = _ragged_offsets(layout)
    if offsets is not None:
        return offsets
    mode = forward_batch.forward_mode
    if (
        getattr(layout.metadata, "force_unfused_topk", False)
        or _hisparse_active(forward_batch)
    ) and (mode.is_decode() or mode.is_target_verify()):
        return layout.zero_ragged_offsets()
    return None


class FlashWindowIndexer(nn.Module):
    """Selects the causal window of a sliding-window layer."""

    def __init__(self, window: int, index_topk: int):
        super().__init__()
        self.window = window
        self.index_topk = index_topk

    def _select_width(self, forward_batch) -> int:
        # _HCU_SWA_DECODE_NARROW_AND_CACHE: Both Prefill and Decode/Verify FlashMLA
        # accept narrow width=window (512), saving 75% padded -1 scans across all 30 SWA layers.
        mode = forward_batch.forward_mode
        is_prefill_only = (
            mode.is_extend()
            and not mode.is_target_verify()
            and not getattr(mode, "is_draft_extend", lambda: False)()
            and not getattr(mode, "is_draft_extend_v2", lambda: False)()
        )
        if is_prefill_only:
            if os.environ.get("HCU_HY4_FLASH_SWA_NARROW_WIDTH", "1") != "0":
                return self.window
            return self.index_topk
        if (
            self.window < self.index_topk
            and os.environ.get("HCU_HY4_FLASH_SWA_DECODE_NARROW_WIDTH", "1") != "0"
        ):
            return self.window
        return self.index_topk

    def forward(self, x, q_lora, positions, forward_batch, layer_id, return_indices=True):
        width = self._select_width(forward_batch)
        if cp_runtime.active(forward_batch):
            if cp_runtime.cp_local_enabled(forward_batch):
                local_padded = q_lora.shape[0]
                if forward_batch.forward_mode.is_idle() or local_padded == 0:
                    return q_lora.new_full((local_padded, width), -1, dtype=torch.int32)
                cache = getattr(forward_batch, "hy4f_layouts", None)
                cache_key = ("swa_cp_local", self.window, width, local_padded)
                if cache is not None and cache_key in cache:
                    return cache[cache_key]
                metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
                ctx = cp_runtime.local_indexer_context(forward_batch, metadata, local_padded)
                out_local = indexpool_kernels.window_indices(
                    ctx.positions_local,
                    ctx.pages_64,
                    ctx.row_to_batch_local,
                    ctx.offsets_local,
                    self.window,
                    width,
                    full_to_swa_mapping=getattr(
                        get_token_to_kv_pool(), "full_to_swa_index_mapping", None
                    ),
                )
                if ctx.local_padded > ctx.local_logical:
                    pad_rows = ctx.local_padded - ctx.local_logical
                    out_local = torch.cat(
                        [out_local, out_local.new_full((pad_rows, width), -1)], dim=0
                    )
                if cache is not None:
                    cache[cache_key] = out_local
                return out_local
            return cp_runtime.run_indexer(self._forward_full, x, q_lora, positions, forward_batch, layer_id, return_indices)
        return self._forward_full(x, q_lora, positions, forward_batch, layer_id, return_indices)

    def _forward_full(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        num_rows = q_lora.shape[0]
        width = self._select_width(forward_batch)
        if forward_batch.forward_mode.is_idle() or num_rows == 0:
            return q_lora.new_full((num_rows, width), -1, dtype=torch.int32)
        # hy4f_layouts is reset to {} at the start of every forward pass (including
        # HIP Graph capture), so caching across the 30 SWA layers within one pass is
        # graph-safe and avoids 29 redundant _window_kernel launches per Decode/Verify step.
        use_cache = os.environ.get("HCU_HY4_FLASH_SWA_DECODE_WINDOW_CACHE", "1") != "0"
        cache = getattr(forward_batch, "hy4f_layouts", None) if use_cache else None
        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        cache_key = ("swa_full", id(metadata.attn_metadata), num_rows, self.window, width)
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        layout = _row_layout(forward_batch, metadata, num_rows)
        # _HCU_SWA_FULL_WINDOW_MAP
        res = indexpool_kernels.window_indices(
            layout.positions.contiguous(),
            layout.metadata.get_page_table_64(),
            layout.row_to_batch.contiguous(),
            _indexer_ragged_offsets(layout, forward_batch),
            self.window,
            width,
            full_to_swa_mapping=getattr(
                get_token_to_kv_pool(), "full_to_swa_index_mapping", None
            ),
        )
        if cache is not None:
            cache[cache_key] = res
        return res


class FlashIndexPool(nn.Module):
    """Coarse-only gated IndexPool.

    Per DSA layer it keeps a raw per-token key (bf16) and stores each completed
    group's pooled FP8 key in the DSA index-key cache at the slot of the group's
    first token.
    """

    # Bytes of fp32 logits one scoring chunk may hold.
    _LOGITS_BUDGET = 512 << 20

    def __init__(
        self,
        config: HYV4FlashTextConfig,
        layer_id: int,
        prefix: str,
        rope_store: Optional[_MRopePositionStore] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.rope_store = rope_store
        self.mrope_section = rope_store.section if rope_store is not None else None
        self.dfly_topk_capture = None
        self.ratio = config.compressed_indexer_compress_ratio
        if self.ratio != 4:
            raise ValueError("The Hy4-Flash IndexPool kernels assume 4-token groups")
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.index_topk = config.index_topk
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.eps = config.rms_norm_eps
        theta = config.rope_for_layer_type("deepseek_sparse_attention")["rope_theta"]
        rope_dim = config.qk_rope_head_dim
        self.register_buffer(
            "inv_freq",
            theta ** (-torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim),
            persistent=False,
        )
        self.query_projection = ReplicatedLinear(
            config.q_lora_rank,
            self.num_heads * INDEX_DIM,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.query_projection",
        )
        self.head_weight_projection = ReplicatedLinear(
            config.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.head_weight_projection",
        )
        self.token_key_projection = ReplicatedLinear(
            config.hidden_size,
            INDEX_DIM,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.token_key_projection",
        )
        # A plain bf16 nn.RMSNorm, as in the reference, so the raw keys round the
        # same way.
        self.token_key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps, dtype=torch.bfloat16)
        self.key_value_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_gating = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_norm = nn.Parameter(torch.ones(INDEX_DIM, dtype=torch.float32))
        self.key_norm.weight_loader = self._copy_loader
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, INDEX_DIM, dtype=torch.float32)
        )
        self.intra_group_ape.weight_loader = self._copy_loader
        for linear in (self.key_value_projection, self.key_gating):
            linear.weight.weight_loader = self._copy_loader
        self._raw_keys: Optional[torch.Tensor] = None
        self._weights_t = None
        self._key_head_weight = None
        self._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERROR

    @staticmethod
    def _copy_loader(param, loaded_weight):
        param.data.copy_(loaded_weight.to(param.dtype))

    def _raw_key_buffer(self, device) -> torch.Tensor:
        if self._raw_keys is None:
            pool = get_token_to_kv_pool()
            slots = _logical_kv_pool_capacity(pool)
            self._raw_keys = torch.zeros(
                (slots, INDEX_DIM), dtype=torch.bfloat16, device=device
            )
        return self._raw_keys

    def refresh_derived_weights(self):
        if self._weights_t is not None:
            self._weights_t[0].copy_(self.key_value_projection.weight.t())
            self._weights_t[1].copy_(self.key_gating.weight.t())
        if self._key_head_weight is not None:
            torch.cat(
                [self.token_key_projection.weight, self.head_weight_projection.weight],
                out=self._key_head_weight,
            )

    def _transposed_weights(self):
        if self._weights_t is None:
            self._weights_t = (
                self.key_value_projection.weight.t().contiguous(),
                self.key_gating.weight.t().contiguous(),
            )
        return self._weights_t

    def _project_key_and_head_weights(self, x):
        """Raw key projection [R, 128] and head weights [R, H] from one GEMM."""
        if self._key_head_weight is None:
            self._key_head_weight = torch.cat(
                [
                    self.token_key_projection.weight,
                    self.head_weight_projection.weight,
                ]
            ).contiguous()
        out = F.linear(x, self._key_head_weight)
        return out[:, :INDEX_DIM], out[:, INDEX_DIM:]

    def _index_buffer(self):
        pool = get_token_to_kv_pool()
        return pool.get_index_k_with_scale_buffer(
            layer_id=self.layer_id
        ), pool.index_page_size

    def _pool_groups(self, members, first_positions, write_slots):
        raw_buf = self._raw_keys
        buf, page_size = self._index_buffer()
        indexpool_kernels.indexpool_pool_write(
            raw_buf,
            layout_clamp(members, raw_buf.shape[0]),
            first_positions,
            write_slots,
            *self._transposed_weights(),
            self.intra_group_ape,
            self.key_norm,
            self.eps,
            self.inv_freq,
            buf,
            page_size,
            mrope_section=self.mrope_section,
        )

    def _decode_update_cache(self, raw_key_proj, forward_batch, layout: "_RowLayout"):
        """Decode: one kernel normalizes and stores the raw keys and pools the
        groups this step completes."""
        raw_buf = self._raw_key_buffer(raw_key_proj.device)
        buf, page_size = self._index_buffer()
        rows = raw_key_proj.shape[0]
        indexpool_kernels.indexpool_decode_update(
            raw_key_proj,
            self.token_key_norm.weight,
            self.token_key_norm.eps,
            forward_batch.out_cache_loc[:rows],
            layout.metadata.get_seqlens_int32()[:rows],
            layout.metadata.get_page_table_64(),
            raw_buf,
            *self._transposed_weights(),
            self.intra_group_ape,
            self.key_norm,
            self.eps,
            self.inv_freq,
            buf,
            page_size,
            rope_xyz=self.rope_store.buffer if self.rope_store is not None else None,
            mrope_section=self.mrope_section,
        )

    def _verify_update_cache(self, raw_key_proj, forward_batch, layout: "_RowLayout"):
        """Target-verify: one fused Triton kernel replaces token_key_norm +
        raw_buf index_put + _verify_pool_groups (~26 micro-kernels) + _pool_write."""
        raw_buf = self._raw_key_buffer(raw_key_proj.device)
        buf, page_size = self._index_buffer()
        rows = raw_key_proj.shape[0]
        bs = forward_batch.batch_size
        indexpool_kernels.indexpool_verify_update(
            raw_key_proj,
            self.token_key_norm.weight,
            self.token_key_norm.eps,
            forward_batch.out_cache_loc[:rows],
            forward_batch.seq_lens[:bs],
            layout.metadata.get_page_table_64(),
            raw_buf,
            *self._transposed_weights(),
            self.intra_group_ape,
            self.key_norm,
            self.eps,
            self.inv_freq,
            buf,
            page_size,
            batch_size=bs,
            rope_xyz=self.rope_store.buffer if self.rope_store is not None else None,
            mrope_section=self.mrope_section,
        )

    def _update_cache(self, keys, forward_batch, layout: "_RowLayout"):
        raw_buf = self._raw_key_buffer(keys.device)
        out_loc = forward_batch.out_cache_loc[: keys.shape[0]].to(torch.int64)
        raw_buf[layout_clamp(out_loc, raw_buf.shape[0])] = keys
        if forward_batch.forward_mode.is_target_verify():
            self._verify_pool_groups(forward_batch, layout, keys.shape[0])
            return
        ratio = self.ratio
        device = keys.device
        ends = forward_batch.seq_lens.to(torch.int64)
        starts = ends - forward_batch.extend_seq_lens.to(torch.int64)
        first_group = starts // ratio
        counts = (ends // ratio - first_group).clamp_min(0)
        seq_cpu, ext_cpu = forward_batch.seq_lens_cpu, forward_batch.extend_seq_lens_cpu
        if seq_cpu is not None and ext_cpu is not None:
            # Size the work from host copies: a device sync here would stall the
            # launch queue once per DSA layer.
            total = sum(
                max(e // ratio - (e - n) // ratio, 0)
                for e, n in zip(seq_cpu.tolist(), list(ext_cpu))
            )
        else:
            total = int(counts.sum().item())
        if total == 0:
            return
        batch = torch.repeat_interleave(
            torch.arange(counts.shape[0], device=device), counts, output_size=total
        )
        prefix = torch.cumsum(counts, 0) - counts
        group = first_group[batch] + torch.arange(total, device=device) - prefix[batch]
        members = group[:, None] * ratio + torch.arange(ratio, device=device)
        member_slots = layout.slots(members, batch)
        first_positions = members[:, 0]
        if self.rope_store is not None:
            first_positions = self.rope_store.buffer[member_slots[:, 0]]
        self._pool_groups(member_slots, first_positions, member_slots[:, 0])

    def _verify_pool_groups(self, forward_batch, layout: "_RowLayout", rows: int):
        ratio = self.ratio
        bs = forward_batch.batch_size
        width = rows // bs
        device = layout.positions.device
        starts = forward_batch.seq_lens[:bs].to(torch.int64)
        groups = starts[:, None] // ratio + torch.arange(
            width // ratio + 1, device=device
        )
        live = (groups + 1) * ratio <= starts[:, None] + width
        members = groups[..., None] * ratio + torch.arange(ratio, device=device)
        first_rows = torch.arange(bs, device=device) * width
        live &= (forward_batch.out_cache_loc[first_rows] != 0)[:, None]
        member_slots = layout.slots(members, first_rows[:, None]).view(-1, ratio)
        # Slot 0 is the pool's padding slot: no request reads it.
        write_slots = torch.where(live.view(-1), member_slots[:, 0], 0)
        first_positions = members[..., 0].reshape(-1)
        if self.rope_store is not None:
            first_positions = self.rope_store.buffer[member_slots[:, 0]]
        self._pool_groups(member_slots, first_positions, write_slots)

    def _capture_dfly_topk(
        self,
        indices,
        forward_batch,
        layout: "_RowLayout",
        logical_extend_last: Optional[torch.Tensor] = None,
    ):
        mode = forward_batch.forward_mode
        capture = self.dfly_topk_capture
        if _hisparse_active(forward_batch):
            if mode.is_target_verify() or mode.is_decode():
                capture[: indices.shape[0]].copy_(indices)
            elif mode.is_extend():
                if logical_extend_last is not None:
                    capture[: logical_extend_last.shape[0]].copy_(logical_extend_last)
                else:
                    lens = forward_batch.extend_seq_lens.to(torch.int64)
                    last = torch.cumsum(lens, 0) - 1
                    raw = indices[last]
                    offsets = _ragged_offsets(layout)
                    if offsets is not None:
                        off = offsets[last].unsqueeze(1)
                        raw = torch.where(raw >= 0, raw - off, -1).to(torch.int32)
                    capture[: last.shape[0]].copy_(raw)
            return
        if mode.is_target_verify():
            capture[: indices.shape[0]].copy_(indices)
        elif mode.is_extend():
            lens = forward_batch.extend_seq_lens.to(torch.int64)
            last = torch.cumsum(lens, 0) - 1
            seeds = get_attn_backend().prepare_mtp_seed_indices(indices[last], mode)
            capture[: last.shape[0]].copy_(seeds)
        elif mode.is_decode():
            seeds = get_attn_backend().prepare_mtp_seed_indices(indices, mode)
            capture[: indices.shape[0]].copy_(seeds)

    def _select(
        self,
        layout: "_RowLayout",
        q_fp8,
        weights,
        decode: bool,
        forward_batch: ForwardBatch,
    ):
        """Top groups strictly before each query's group, expanded to tokens, plus
        the query's own group up to the query, packed at the front."""
        positions = layout.positions
        if decode:
            num_groups = layout.max_tokens // self.ratio
        else:
            seq_cpu = layout.seq_lens_cpu
            if seq_cpu is not None and len(seq_cpu):
                num_groups = max((int(seq_cpu.max()) - 1) // self.ratio, 1)
            else:
                num_groups = max(int(positions.max().item()) // self.ratio, 1)
        # flashinfer's top-k needs aligned rows; padded columns score -inf.
        num_groups = triton.cdiv(num_groups, 128) * 128
        pages = layout.metadata.get_page_table_64()
        row_to_batch = layout.row_to_batch.contiguous()
        buf, page_size = self._index_buffer()
        count = min(self.group_budget, num_groups)
        rows = positions.shape[0]
        use_fast_prefill = (
            not decode
            and rows >= 64
            and os.environ.get("HCU_HY4_FLASH_FAST_PREFILL_INDEXER", "1") != "0"
            and hasattr(indexpool_kernels, "indexpool_gather_k_bf16")
            and hasattr(indexpool_kernels, "indexpool_topk_511")
        )
        ext_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None) if use_fast_prefill else None
        seq_cpu = layout.seq_lens_cpu if use_fast_prefill else None
        if (
            use_fast_prefill
            and ext_cpu is not None
            and seq_cpu is not None
            and len(ext_cpu) == len(seq_cpu)
            and sum(ext_cpu) == rows
        ):
            # Per-request K gather once + lightop.mqa_logits (BF16) + ragged topk-511
            import lightop

            device = positions.device
            picked = torch.empty((rows, count), dtype=torch.int64, device=device)
            values = torch.empty((rows, count), dtype=torch.float32, device=device)
            max_page_groups = pages.shape[1] * 64 // self.ratio
            r_beg = 0
            for b_idx, (n_b_raw, s_b_raw) in enumerate(zip(ext_cpu, seq_cpu.tolist())):
                n_b = int(n_b_raw)
                if n_b <= 0:
                    continue
                r_end = r_beg + n_b
                g_b = min(max((int(s_b_raw) - 1) // self.ratio, 0), max_page_groups)
                if g_b == 0:
                    picked[r_beg:r_end].zero_()
                    values[r_beg:r_end].fill_(float("-inf"))
                elif g_b <= count:
                    picked[r_beg:r_end, :g_b] = torch.arange(g_b, dtype=torch.int64, device=device)
                    values[r_beg:r_end, :g_b].zero_()
                    if g_b < count:
                        picked[r_beg:r_end, g_b:].zero_()
                        values[r_beg:r_end, g_b:].fill_(float("-inf"))
                else:
                    k_bf16 = indexpool_kernels.indexpool_gather_k_bf16(
                        pages[b_idx], buf, page_size, g_b
                    )
                    chunk_b = max(1, self._LOGITS_BUDGET // (4 * g_b))
                    buf_rows = min(n_b, chunk_b)
                    d_out = torch.empty((buf_rows, g_b), dtype=torch.float32, device=device)
                    zeros_off = torch.zeros((buf_rows,), dtype=torch.int32, device=device)
                    use_fast_511 = (count == 511 and g_b >= 512)
                    idx512_buf = (
                        torch.empty((buf_rows, 512), dtype=torch.int32, device=device)
                        if use_fast_511
                        else None
                    )
                    for c_beg in range(r_beg, r_end, chunk_b):
                        c_end = min(r_end, c_beg + chunk_b)
                        m = c_end - c_beg
                        q_c = q_fp8[c_beg:c_end].to(torch.bfloat16).contiguous()
                        w_c = weights[c_beg:c_end].contiguous()
                        pos_c = positions[c_beg:c_end]
                        ke_c = (
                            torch.where(pos_c >= 0, pos_c // self.ratio, 0)
                            .clamp(0, g_b)
                            .to(torch.int32)
                            .contiguous()
                        )
                        logits_c = lightop.mqa_logits(
                            q_c,
                            k_bf16,
                            w_c,
                            zeros_off[:m],
                            ke_c,
                            clean_logit=True,
                            D_out=d_out[:m],
                        )
                        if use_fast_511:
                            indexpool_kernels.indexpool_topk_511(
                                logits_c,
                                ke_c,
                                zeros_off[:m],
                                idx512_buf[:m],
                                values[c_beg:c_end],
                                picked[c_beg:c_end],
                            )
                        else:
                            values[c_beg:c_end], picked[c_beg:c_end] = _topk(logits_c, count)
                r_beg = r_end
        else:
            chunk = max(1, self._LOGITS_BUDGET // (4 * num_groups)) if not decode else rows

            _verify_gw = (
                rows // forward_batch.batch_size
                if forward_batch.forward_mode.is_target_verify()
                and forward_batch.batch_size > 0
                and rows % forward_batch.batch_size == 0
                else 1
            )

            use_fast_topk511 = (
                count == 511
                and num_groups >= 512
                and os.environ.get("HCU_HY4_FLASH_FAST_DECODE_TOPK", "1") != "0"
                and hasattr(indexpool_kernels, "indexpool_topk_511")
            )

            def _get_topk511_args(begin, end, device):
                cache = getattr(layout, "_hcu_topk511_args", None)
                if cache is None:
                    cache = {}
                    layout._hcu_topk511_args = cache
                ckey = (begin, end, num_groups, self.ratio)
                cached = cache.get(ckey)
                if cached is not None:
                    return cached
                pos_c = positions[begin:end]
                ke_c = (
                    torch.where(pos_c >= 0, pos_c // self.ratio, 0)
                    .clamp(0, num_groups)
                    .to(torch.int32)
                    .contiguous()
                )
                zeros_c = torch.zeros((end - begin,), dtype=torch.int32, device=device)
                cached = (ke_c, zeros_c)
                cache[ckey] = cached
                return cached

            offsets = _indexer_ragged_offsets(layout, forward_batch)
            use_fused_topk_expand = (
                use_fast_topk511
                and chunk >= rows
                and decode
                and os.environ.get("SGLANG_HCU_INDEXPOOL_FUSED_TOPK_EXPAND", "1") != "0"
                and hasattr(indexpool_kernels, "indexpool_topk_511_expand")
            )
            if use_fused_topk_expand:
                logits = indexpool_kernels.indexpool_logits(
                    q_fp8,
                    weights,
                    pages,
                    row_to_batch,
                    positions,
                    buf,
                    page_size,
                    num_groups,
                    verify_group_width=_verify_gw,
                )
                ke_c, zeros_c = _get_topk511_args(0, rows, logits.device)
                idx512_c = torch.empty((rows, 512), dtype=torch.int32, device=logits.device)
                indices = indexpool_kernels.indexpool_topk_511_expand(
                    logits,
                    ke_c,
                    zeros_c,
                    idx512_c,
                    positions,
                    pages,
                    row_to_batch,
                    offsets,
                    self.index_topk,
                )
                return indices, None

            def score(begin, end):
                logits = indexpool_kernels.indexpool_logits(
                    q_fp8[begin:end],
                    weights[begin:end],
                    pages,
                    row_to_batch[begin:end],
                    positions[begin:end],
                    buf,
                    page_size,
                    num_groups,
                    verify_group_width=_verify_gw if (end - begin) == rows else 1,
                )
                if use_fast_topk511:
                    ke_c, zeros_c = _get_topk511_args(begin, end, logits.device)
                    m = end - begin
                    idx512_c = torch.empty((m, 512), dtype=torch.int32, device=logits.device)
                    val_c = torch.empty((m, count), dtype=torch.float32, device=logits.device)
                    idx_c = torch.empty((m, count), dtype=torch.int64, device=logits.device)
                    return indexpool_kernels.indexpool_topk_511(
                        logits, ke_c, zeros_c, idx512_c, val_c, idx_c
                    )
                return _topk(logits, count)

            if chunk >= rows:
                values, picked = score(0, rows)
            else:
                picked = torch.empty(
                    (rows, count), dtype=torch.int64, device=positions.device
                )
                values = torch.empty(
                    (rows, count), dtype=torch.float32, device=positions.device
                )
                for begin in range(0, rows, chunk):
                    end = min(rows, begin + chunk)
                    values[begin:end], picked[begin:end] = score(begin, end)
        offsets = _indexer_ragged_offsets(layout, forward_batch)
        indices = indexpool_kernels.indexpool_expand(
            picked,
            values,
            positions,
            pages,
            row_to_batch,
            offsets,
            self.index_topk,
        )
        logical_extend_last = None
        if (
            self.dfly_topk_capture is not None
            and not decode
            and _hisparse_active(forward_batch)
            and offsets is None
            and forward_batch.forward_mode.is_extend()
        ):
            lens = forward_batch.extend_seq_lens.to(torch.int64)
            last = torch.cumsum(lens, 0) - 1
            zero_off = torch.zeros(
                last.shape[0], dtype=torch.int64, device=positions.device
            )
            logical_extend_last = indexpool_kernels.indexpool_expand(
                picked[last].contiguous(),
                values[last].contiguous(),
                positions[last].contiguous(),
                pages,
                row_to_batch[last].contiguous(),
                zero_off,
                self.index_topk,
            )
        return indices, logical_extend_last

    def _query_rope_positions(self, positions, layout: "_RowLayout"):
        if self.rope_store is None:
            return layout.positions
        rows = layout.num_rows
        if positions.ndim == 2:
            return positions[:, :rows].t()
        return positions[:rows]

    def forward(self, x, q_lora, positions, forward_batch, layer_id, return_indices=True):
        if cp_runtime.active(forward_batch):
            if (
                cp_runtime.cp_local_enabled(forward_batch)
                and self.dfly_topk_capture is None
                and self.rope_store is None
            ):
                return self._forward_cp_local(x, q_lora, positions, forward_batch, layer_id)
            return cp_runtime.run_indexer(self._forward_full, x, q_lora, positions, forward_batch, layer_id, return_indices)
        return self._forward_full(x, q_lora, positions, forward_batch, layer_id, return_indices)

    def _forward_cp_local(self, x, q_lora, positions, forward_batch, layer_id):
        """CP-local FlashIndexPool:
        1. Local GEMM on x[L_pad, 3072] -> raw_key[L_pad, 128] & head_weights[L_pad, 16] (8x less FLOPs).
        2. AllGather ONLY raw_key[L_pad, 128] -> [T, 128] (24x smaller than gather(x), zero gather(q_lora)!).
        3. Global Key Cache update (100% identical across all CP ranks).
        4. Local query_proj + RoPE + mqa_logits + topk_511 + expand on L_logical rows ONLY (8x less compute!).
        """
        local_padded = q_lora.shape[0]
        if forward_batch.forward_mode.is_idle() or local_padded == 0:
            return q_lora.new_full((local_padded, self.index_topk), -1, dtype=torch.int32)
        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        ctx = cp_runtime.local_indexer_context(forward_batch, metadata, local_padded)

        # 1. Local key & head_weight projection (1 GEMM on L_padded rows)
        raw_key_local, head_weights_local = self._project_key_and_head_weights(x)

        # 2. AllGather ONLY 128-dim raw keys (24x smaller than hidden=3072) -> global cache update
        raw_key_full = cp_runtime.gather(raw_key_local, forward_batch)
        prev_flag = getattr(forward_batch, "hy4f_cp_full_indexer", False)
        forward_batch.hy4f_cp_full_indexer = True
        try:
            full_layout = _row_layout(forward_batch, metadata, raw_key_full.shape[0])
            keys_full = self.token_key_norm(raw_key_full)
            self._update_cache(keys_full, forward_batch, full_layout)
        finally:
            forward_batch.hy4f_cp_full_indexer = prev_flag

        # 3. Local query projection, RoPE, scoring, topk, and expand ONLY on local_logical rows
        local_logical = ctx.local_logical
        if local_logical == 0:
            return q_lora.new_full((local_padded, self.index_topk), -1, dtype=torch.int32)

        q_fp8_local, weights_local = indexpool_kernels.indexpool_query(
            self.query_projection(q_lora[:local_logical])[0],
            ctx.positions_local,
            head_weights_local[:local_logical].contiguous(),
            self.inv_freq,
            self.num_heads,
            mrope_section=self.mrope_section,
        )

        seq_cpu = ctx.seq_lens_cpu
        if seq_cpu is not None and len(seq_cpu):
            num_groups = max((int(seq_cpu.max()) - 1) // self.ratio, 1)
        else:
            num_groups = max(int(ctx.positions_local.max().item()) // self.ratio, 1)
        num_groups = triton.cdiv(num_groups, 128) * 128
        pages = ctx.pages_64
        buf, page_size = self._index_buffer()
        count = min(self.group_budget, num_groups)
        device = ctx.positions_local.device

        use_fast = (
            os.environ.get("HCU_HY4_FLASH_FAST_PREFILL_INDEXER", "1") != "0"
            and seq_cpu is not None
            and len(ctx.ext_local_cpu) == len(seq_cpu)
            and sum(ctx.ext_local_cpu) == local_logical
            and hasattr(indexpool_kernels, "indexpool_gather_k_bf16")
            and hasattr(indexpool_kernels, "indexpool_topk_511")
        )
        if use_fast:
            import lightop

            picked = torch.empty((local_logical, count), dtype=torch.int64, device=device)
            values = torch.empty((local_logical, count), dtype=torch.float32, device=device)
            max_page_groups = pages.shape[1] * 64 // self.ratio
            r_beg = 0
            for b_idx, (n_b_raw, s_b_raw) in enumerate(zip(ctx.ext_local_cpu, seq_cpu.tolist())):
                n_b = int(n_b_raw)
                if n_b <= 0:
                    continue
                r_end = r_beg + n_b
                g_b = min(max((int(s_b_raw) - 1) // self.ratio, 0), max_page_groups)
                if g_b == 0:
                    picked[r_beg:r_end].zero_()
                    values[r_beg:r_end].fill_(float("-inf"))
                elif g_b <= count:
                    picked[r_beg:r_end, :g_b] = torch.arange(g_b, dtype=torch.int64, device=device)
                    values[r_beg:r_end, :g_b].zero_()
                    if g_b < count:
                        picked[r_beg:r_end, g_b:].zero_()
                        values[r_beg:r_end, g_b:].fill_(float("-inf"))
                else:
                    k_bf16 = indexpool_kernels.indexpool_gather_k_bf16(
                        pages[b_idx], buf, page_size, g_b
                    )
                    chunk_b = max(1, self._LOGITS_BUDGET // (4 * g_b))
                    buf_rows = min(n_b, chunk_b)
                    d_out = torch.empty((buf_rows, g_b), dtype=torch.float32, device=device)
                    zeros_off = torch.zeros((buf_rows,), dtype=torch.int32, device=device)
                    use_fast_511 = (count == 511 and g_b >= 512)
                    idx512_buf = (
                        torch.empty((buf_rows, 512), dtype=torch.int32, device=device)
                        if use_fast_511
                        else None
                    )
                    for c_beg in range(r_beg, r_end, chunk_b):
                        c_end = min(r_end, c_beg + chunk_b)
                        m = c_end - c_beg
                        q_c = q_fp8_local[c_beg:c_end].to(torch.bfloat16).contiguous()
                        w_c = weights_local[c_beg:c_end].contiguous()
                        pos_c = ctx.positions_local[c_beg:c_end]
                        ke_c = (
                            torch.where(pos_c >= 0, pos_c // self.ratio, 0)
                            .clamp(0, g_b)
                            .to(torch.int32)
                            .contiguous()
                        )
                        logits_c = lightop.mqa_logits(
                            q_c,
                            k_bf16,
                            w_c,
                            zeros_off[:m],
                            ke_c,
                            clean_logit=True,
                            D_out=d_out[:m],
                        )
                        if use_fast_511:
                            indexpool_kernels.indexpool_topk_511(
                                logits_c,
                                ke_c,
                                zeros_off[:m],
                                idx512_buf[:m],
                                values[c_beg:c_end],
                                picked[c_beg:c_end],
                            )
                        else:
                            values[c_beg:c_end], picked[c_beg:c_end] = _topk(logits_c, count)
                r_beg = r_end
        else:
            logits = indexpool_kernels.indexpool_logits(
                q_fp8_local,
                weights_local,
                pages,
                ctx.row_to_batch_local,
                ctx.positions_local,
                buf,
                page_size,
                num_groups,
            )
            values, picked = _topk(logits, count)

        indices = indexpool_kernels.indexpool_expand(
            picked,
            values,
            ctx.positions_local,
            pages,
            ctx.row_to_batch_local,
            ctx.offsets_local,
            self.index_topk,
        )
        if local_padded > local_logical:
            pad_rows = local_padded - local_logical
            indices = torch.cat(
                [indices, indices.new_full((pad_rows, self.index_topk), -1)], dim=0
            )
        return indices

    def _forward_full(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        num_rows = q_lora.shape[0]
        if forward_batch.forward_mode.is_idle() or num_rows == 0:
            return q_lora.new_full((num_rows, self.index_topk), -1, dtype=torch.int32)
        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        layout = _row_layout(forward_batch, metadata, num_rows)
        raw_key_proj, head_weights = self._project_key_and_head_weights(x)
        if forward_batch.forward_mode.is_decode():
            self._decode_update_cache(raw_key_proj, forward_batch, layout)
        elif (
            forward_batch.forward_mode.is_target_verify()
            and self.ratio == 4
            and forward_batch.batch_size > 0
            and raw_key_proj.shape[0] % forward_batch.batch_size == 0
            and raw_key_proj.stride(1) == 1
            and os.environ.get("SGLANG_HCU_INDEXPOOL_FUSED_VERIFY_UPDATE", "1") != "0"
            and hasattr(indexpool_kernels, "indexpool_verify_update")
        ):
            self._verify_update_cache(raw_key_proj, forward_batch, layout)
        else:
            keys = self.token_key_norm(raw_key_proj)
            self._update_cache(keys, forward_batch, layout)
        q_fp8, weights = indexpool_kernels.indexpool_query(
            self.query_projection(q_lora)[0],
            self._query_rope_positions(positions, layout),
            head_weights,
            self.inv_freq,
            self.num_heads,
            mrope_section=self.mrope_section,
        )
        indices, logical_extend_last = self._select(
            layout,
            q_fp8,
            weights,
            decode=forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify(),
            forward_batch=forward_batch,
        )
        if self.dfly_topk_capture is not None:
            self._capture_dfly_topk(
                indices, forward_batch, layout, logical_extend_last=logical_extend_last
            )
        return indices


def _topk(logits: torch.Tensor, k: int):
    """Unordered top-k (values, indices); -inf values mark non-candidates."""
    if logits.shape[1] <= k:
        idx = torch.arange(logits.shape[1], device=logits.device)
        return logits, idx.expand(logits.shape[0], -1).contiguous()
    return torch.topk(logits, k, dim=-1, sorted=True)


def layout_clamp(slots: torch.Tensor, size: int) -> torch.Tensor:
    """Page-table entries past a row's length can be stale or unset."""
    return slots.clamp(0, size - 1)


# ---------------------------------------------------------------------------
# Engram
# ---------------------------------------------------------------------------


def _engram_head_range(sizes, tp, rank):
    """Contiguous hash heads per TP rank, balanced by table rows."""
    if not 1 <= tp <= len(sizes):
        raise ValueError("Engram needs at least one hash head per TP rank")
    prefix = np.cumsum([0, *sizes]).tolist()
    boundaries = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        candidates = range(boundaries[-1] + 1, len(sizes) - (tp - r) + 1)
        boundaries.append(min(candidates, key=lambda i: abs(prefix[i] - target)))
    boundaries.append(len(sizes))
    return boundaries[rank], boundaries[rank + 1]


class FlashEngramHasher(EngramHasher):
    """N-gram hash ids [T, n_engram_layers, n_hash_cols] for a forward batch.

    Subclasses EngramHasher so the runner sizes its per-request history and the
    scheduler stages the predecessors of each extend (prefix hits, slot reuse).
    The token map comes from the checkpoint's ``lookup_table`` instead of the
    tokenizer, and the primes from ``engram_layer_head_vocab_sizes``.
    """

    def __init__(self, config: HYV4FlashTextConfig):
        nn.Module.__init__(self)
        self.layer_ids = tuple(config.engram_layer_ids)
        self.max_ngram_size = config.engram_max_ngram_size
        self.vocab_size = config.vocab_size
        self.seed = config.engram_seed
        self.pad_token_id = config.engram_pad_id
        groups = config.engram_layer_head_vocab_sizes
        primes = [groups.get(str(layer), groups.get(layer)) for layer in self.layer_ids]
        flat = [[p for order in group for p in order] for group in primes]
        offsets = np.array(
            [np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64
        )
        self.register_buffer(
            "primes", torch.tensor(primes, dtype=torch.int64), persistent=False
        )
        self.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        self.register_buffer(
            "token_map",
            torch.arange(self.vocab_size, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "multipliers",
            torch.ones(len(self.layer_ids), self.max_ngram_size, dtype=torch.int64),
            persistent=False,
        )
        self.pad_id = 0
        self.history: Optional[torch.Tensor] = None
        self.pad_row = 0
        self.visual_token_ids: tuple[int, ...] = ()
        self._cpu_hash_params = None
        self._loaded = False

    def load_lookup(self, value: torch.Tensor) -> None:
        if self._loaded:
            return
        lookup = value.detach().cpu().to(torch.int64).numpy()
        compressed_vocab = int(lookup.max()) + 1
        token_map = lookup.tolist()
        token_map.extend(range(len(token_map), self.vocab_size))
        bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
        multipliers = np.stack(
            [
                np.random.default_rng(self.seed + 10007 * layer).integers(
                    0, bound, size=self.max_ngram_size, dtype=np.int64
                )
                * 2
                + 1
                for layer in self.layer_ids
            ]
        )
        self.token_map.copy_(torch.tensor(token_map, dtype=torch.int64))
        self.multipliers.copy_(torch.tensor(multipliers))
        self.pad_id = token_map[self.pad_token_id]
        self._loaded = True

    def _ensure_history(self, device):
        if self.history is None:
            from sglang.srt.model_executor.forward_context import get_req_to_token_pool

            self.init_history(get_req_to_token_pool().size + 1, device)
        return self.history

    def _restore_visual_ids(self, tokens, mm_pad_ids):
        pads = tokens >= MM_PAD_SHIFT_VALUE
        restored = torch.full_like(tokens, self.visual_token_ids[0])
        if mm_pad_ids is not None:
            pad_values, token_ids = mm_pad_ids
            match = tokens[..., None] == pad_values
            first = match.int().argmax(-1)
            restored = torch.where(match.any(-1), token_ids[first], restored)
        return torch.where(pads, restored, tokens)

    def commit_verify(self, req_pool_indices: torch.Tensor, rows: torch.Tensor):
        recent = self.verify_recent[rows]
        self.history[req_pool_indices] = recent.flip(-1).to(self.history.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        mm_pad_ids: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        n = self.max_ngram_size
        device = input_ids.device
        history = self._ensure_history(device)
        num_tokens = input_ids.shape[0]
        mode = forward_batch.forward_mode
        req = forward_batch.req_pool_indices.to(torch.int64)
        ids = input_ids.to(torch.int64)
        if mode.is_decode_or_idle():
            # history row holds the n - 1 previous tokens, oldest first.
            past = history[req[:num_tokens]].to(torch.int64)
            tokens = torch.cat([ids[:, None], past.flip(-1)], -1)
            positions = forward_batch.positions[:num_tokens].to(torch.int64)
            row = torch.arange(num_tokens, device=device)
            commit_rows, commit_last = req[:num_tokens], row
        else:
            token_index = torch.arange(num_tokens, device=device)
            if mode.is_target_verify():
                width = num_tokens // req.shape[0]
                row = token_index // width
                offset = token_index % width
                past = history[req]
            else:
                lens = forward_batch.extend_seq_lens.to(torch.int64)
                starts = torch.cumsum(lens, 0) - lens
                row = torch.repeat_interleave(
                    torch.arange(lens.shape[0], device=device),
                    lens,
                    output_size=num_tokens,
                )
                offset = token_index - starts[row]
                staged = forward_batch.engram_history
                past = staged if staged is not None else history[req]
            shifts = torch.arange(n, device=device)
            in_batch = shifts[None] <= offset[:, None]
            from_batch = ids[(token_index[:, None] - shifts).clamp_min(0)]
            hist_col = (n - 1 - (shifts[None] - offset[:, None])).clamp(0, n - 2)
            from_hist = past.to(torch.int64)[row].gather(1, hist_col)
            tokens = torch.where(in_batch, from_batch, from_hist)
            positions = forward_batch.positions[:num_tokens].to(torch.int64)
            if mode.is_target_verify():
                commit_rows = None
                if self.verify_recent is not None:
                    self.verify_recent[:num_tokens].copy_(tokens[:, : n - 1])
            else:
                commit_rows = req
                commit_last = (starts + lens - 1).clamp_min(0)
        if self.visual_token_ids and not mode.is_decode_or_idle():
            tokens = self._restore_visual_ids(tokens, mm_pad_ids)
        shifts = torch.arange(n, device=device)
        blocked = positions[:, None] < shifts
        compressed = torch.where(blocked, self.pad_id, self.token_map[tokens])
        products = compressed[:, None, :] * self.multipliers[None]
        rolling, hashes = products[..., 0], []
        for i in range(1, n):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling[..., None] % self.primes[None, :, i - 1])
        hash_ids = torch.cat(hashes, -1) + self.offsets[None]
        no_hash = input_ids == self.pad_token_id
        if self.visual_token_ids:
            for token_id in self.visual_token_ids:
                no_hash |= input_ids == token_id
        hash_ids = hash_ids.masked_fill(no_hash[:, None, None], -1)
        if commit_rows is not None and num_tokens:
            last = tokens[commit_last]
            # out_cache_loc 0 marks padded rows that must not commit.
            out_loc = forward_batch.out_cache_loc
            if out_loc is not None:
                commit_rows = torch.where(
                    out_loc[commit_last] == 0, self.pad_row, commit_rows
                )
            history[commit_rows] = last[:, : n - 1].flip(-1).to(history.dtype)
        return hash_ids


class FlashEngramEmbedding(nn.Module):
    def __init__(self, sizes, dim: int, fp8: bool):
        super().__init__()
        tp, rank = get_parallel().tp_size, get_parallel().tp_rank
        self.head_start, self.head_end = _engram_head_range(sizes, tp, rank)
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        self.num_embeddings = sum(sizes)
        self.dim = dim
        self.rows = self.vocab_end - self.vocab_start
        # The table dtype (bf16, or fp8 with per-row bf16 scales) is taken from
        # the checkpoint when it loads.
        self.weight = nn.Parameter(
            torch.empty(0, dim, dtype=torch.bfloat16), requires_grad=False
        )
        self.weight_scale_inv = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16), requires_grad=False
        )

    def load(self, leaf: str, value: torch.Tensor) -> None:
        if value.shape[0] != self.num_embeddings:
            raise ValueError(f"Invalid Engram table rows: {tuple(value.shape)}")
        param = getattr(self, leaf)
        param.data = torch.empty(
            (self.rows, *value.shape[1:]), dtype=value.dtype, device=param.device
        )
        param.data.copy_(value[self.vocab_start : self.vocab_end])

    def forward(self, hashes: torch.Tensor) -> torch.Tensor:
        local = hashes[:, self.head_start : self.head_end].to(torch.int64)
        if self.weight.numel() == 0:
            # Dummy weights never materialize the table.
            return hashes.new_zeros((*local.shape, self.dim), dtype=torch.float32)
        rows = (local - self.vocab_start).clamp(0, self.rows - 1)
        out = self.weight[rows].float()
        if self.weight_scale_inv.numel():
            out = out * self.weight_scale_inv[rows].float()[..., None]
        return out


class FlashEngram(nn.Module):
    def __init__(self, config: HYV4FlashTextConfig, layer_number: int, prefix: str):
        super().__init__()
        groups = config.engram_layer_head_vocab_sizes
        group = groups.get(str(layer_number), groups.get(layer_number))
        sizes = [p for order in group for p in order]
        heads = config.engram_n_head_per_ngram
        self.head_dim = config.engram_n_embed_per_ngram // heads
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        self.multi_head_embedding = FlashEngramEmbedding(
            sizes, self.head_dim, config.engram_fp8_embedding
        )
        local = (
            self.multi_head_embedding.head_end - self.multi_head_embedding.head_start
        )
        self.local_heads = local
        self.total_width = len(sizes) * self.head_dim
        self.start = self.multi_head_embedding.head_start * self.head_dim
        self.stop = self.multi_head_embedding.head_end * self.head_dim
        self.rank = get_parallel().tp_rank
        self.lookup_gamma = nn.Parameter(
            torch.ones(local, self.head_dim, dtype=torch.bfloat16)
        )
        self.value_proj = nn.Linear(
            local * self.head_dim, self.hidden_size, dtype=torch.bfloat16
        )
        self.key_projs = nn.ModuleList(
            nn.Linear(local * self.head_dim, self.hidden_size, dtype=torch.bfloat16)
            for _ in range(self.hc_mult)
        )
        self.norm_key = nn.Parameter(
            torch.ones(self.hc_mult, self.hidden_size, dtype=torch.bfloat16)
        )
        self.norm_query = nn.Parameter(
            torch.ones(self.hc_mult, self.hidden_size, dtype=torch.bfloat16)
        )
        self.unified_pre_gamma = nn.Parameter(
            torch.ones(self.hidden_size, dtype=torch.bfloat16)
        )
        self.unified_per_hc_scales = nn.Parameter(
            torch.zeros(self.hc_mult, self.hidden_size, dtype=torch.bfloat16)
        )
        for projection in [self.value_proj, *self.key_projs]:
            projection.weight.weight_loader = self._load_projection
            projection.bias.weight_loader = self._load_bias
        self._fused_kv = None
        self._fused_kv_full = None
        self._engram_slot = -1
        self._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERROR

    def refresh_derived_weights(self):
        self._fused_kv_full = None
        if self._fused_kv is not None:
            weight, bias = self._fused_kv
            torch.cat(
                [p.weight for p in self.key_projs] + [self.value_proj.weight],
                out=weight,
            )
            torch.cat(
                [p.bias for p in self.key_projs] + [self.value_proj.bias], out=bias
            )

    def _load_projection(self, param, value):
        if value.shape != (self.hidden_size, self.total_width):
            raise ValueError("Engram projection weight shape mismatch")
        param.data.copy_(value[:, self.start : self.stop])

    def _load_bias(self, param, value):
        param.data.copy_(value if self.rank == 0 else torch.zeros_like(value))

    def load_leaf(self, leaf: str, value: torch.Tensor) -> bool:
        """Checkpoint leaves stored per head or per hc channel."""
        parts = leaf.split(".")
        if parts[0] == "lookup_per_head_norms":
            head = int(parts[1]) - self.multi_head_embedding.head_start
            if 0 <= head < self.local_heads:
                self.lookup_gamma.data[head].copy_(value)
            return True
        if parts[0] in ("norm_key", "norm_query"):
            getattr(self, parts[0]).data[int(parts[1])].copy_(value)
            return True
        if parts[0] == "unified_per_hc_scales":
            self.unified_per_hc_scales.data[int(parts[1])].copy_(value)
            return True
        if parts[0] == "unified_pre_gamma":
            self.unified_pre_gamma.data.copy_(value)
            return True
        return False

    def forward(self, hidden, hashes, forward_batch=None):
        if dp_runtime.active():
            fast_dp = self._try_forward_dp_alltoall(hidden, hashes, forward_batch)
            if fast_dp is not None:
                return fast_dp
            layouts = getattr(forward_batch, "hy4f_layouts", None)
            all_dp_h = layouts.get("engram_dp_full_hashes") if layouts is not None else None
            if all_dp_h is not None and self._engram_slot >= 0:
                full_hashes = all_dp_h[:, self._engram_slot].contiguous()
            else:
                full_hashes = dp_runtime.gather(hashes, forward_batch)
            full_kv = self._project(full_hashes, hidden.dtype, hidden.is_cuda)
            kv = dp_runtime.shard(full_kv, hidden.shape[0], forward_batch)
            return self._combine(kv, hidden, hashes)
        if cp_runtime.active(forward_batch):
            # _HCU_HY4_FLASH_CP_ENGRAM_ALLTOALL: Replace gather(hidden) + 1GB all_reduce
            # with 12MB all_to_all of looked-up embeddings + local linear + local combine.
            fast_out = self._try_forward_cp_alltoall(hidden, forward_batch)
            if fast_out is not None:
                return fast_out
            hidden = cp_runtime.gather(hidden, forward_batch)
            hashes = cp_runtime.gather(hashes, forward_batch)
            return cp_runtime.shard(self._forward_full(hidden, hashes), forward_batch)
        return self._forward_full(hidden, hashes)

    def _lookup(self, hashes, dtype, use_native):
        table = self.multi_head_embedding
        if table.weight.numel() and use_native:
            return hy4_flash_engram_lookup(
                hashes,
                table.head_start,
                self.local_heads,
                table.vocab_start,
                table.weight,
                table.weight_scale_inv,
                self.lookup_gamma,
            )
        return self._lookup_eager(hashes, dtype)

    def _get_fused_kv(self):
        if self._fused_kv is None:
            self._fused_kv = (
                torch.cat([p.weight for p in self.key_projs] + [self.value_proj.weight]),
                torch.cat([p.bias for p in self.key_projs] + [self.value_proj.bias]),
            )
        return self._fused_kv

    def _get_fused_kv_full(self, tp_group):
        if self._fused_kv_full is None:
            w_local, b_local = self._get_fused_kv()
            w_t_local = w_local.t().contiguous()
            w_t_full = w_t_local.new_empty(
                (tp_group.world_size * w_t_local.shape[0], w_t_local.shape[1])
            )
            torch.distributed.all_gather_into_tensor(
                w_t_full, w_t_local, group=tp_group.device_group
            )
            w_full = w_t_full.t().contiguous()
            b_full = b_local.clone()
            torch.distributed.all_reduce(b_full, group=tp_group.device_group)
            self._fused_kv_full = (w_full, b_full)
        return self._fused_kv_full

    def _try_forward_dp_alltoall(
        self, hidden: torch.Tensor, hashes: torch.Tensor, forward_batch
    ) -> Optional[torch.Tensor]:
        if os.environ.get("HCU_HY4_FLASH_DP_ENGRAM_ALLTOALL", "1") == "0":
            return None
        if self._engram_slot < 0 or not hidden.is_cuda or self._fused_kv_full is None:
            return None
        tp_group = get_parallel().tp_group
        if tp_group is None or tp_group.world_size <= 1:
            return None
        world_size = int(tp_group.world_size)
        local_width = self.local_heads * self.head_dim
        if local_width * world_size != self.total_width:
            return None
        layouts = getattr(forward_batch, "hy4f_layouts", None)
        entry = layouts.get("engram_dp_full_hashes_padded") if layouts is not None else None
        if entry is None:
            return None
        full_hashes_padded, width = entry
        if width <= 0:
            return hidden
        layer_hashes = full_hashes_padded[:, self._engram_slot].contiguous()
        x_send = self._lookup(layer_hashes, hidden.dtype, True).contiguous()
        x_recv = torch.empty_like(x_send)
        torch.distributed.all_to_all_single(x_recv, x_send, group=tp_group.device_group)
        local_rows = int(hidden.shape[0])
        if local_rows == 0:
            return hidden
        x_local_full = (
            x_recv.view(world_size, width, local_width)
            .transpose(0, 1)
            .reshape(width, self.total_width)[:local_rows]
            .contiguous()
        )
        w_full, b_full = self._get_fused_kv_full(tp_group)
        kv_local = F.linear(x_local_full, w_full, b_full)
        return self._combine(kv_local, hidden, hashes)

    def _try_forward_cp_alltoall(self, hidden: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
        if os.environ.get("HCU_HY4_FLASH_CP_ENGRAM_ALLTOALL", "1") == "0":
            return None
        if self._engram_slot < 0 or not hidden.is_cuda:
            return None
        layouts = getattr(forward_batch, "hy4f_layouts", None)
        if layouts is None:
            return None
        global_hashes = layouts.get("engram_global_hashes")
        if global_hashes is None:
            return None
        from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
        from sglang.srt.layers.cp.utils import get_cp_strategy

        cp_meta = getattr(forward_batch, "attn_cp_metadata", None)
        if not isinstance(cp_meta, InterleaveContextParallelMetadata):
            return None
        strategy = get_cp_strategy()
        cp_size = int(strategy.cp_size)
        cp_rank = int(strategy.cp_rank)
        tp_group = get_parallel().tp_group
        if (
            tp_group is None
            or tp_group.world_size != cp_size
            or cp_size <= 1
            or tp_group.rank_in_group != cp_rank
        ):
            return None
        local_width = self.local_heads * self.head_dim
        if local_width * cp_size != self.total_width:
            return None
        local_padded = int(hidden.shape[0])
        if local_padded == 0:
            return hidden
        total_tokens = int(cp_meta.total_seq_lens)
        if cp_size * local_padded < total_tokens:
            return None
        logical_lens = cp_meta.per_rank_logical_token or cp_meta.per_rank_actual_token
        local_logical = int(logical_lens[cp_rank])

        # Reorder global hashes into [cp_size, local_padded, n_engram_layers, n_cols] once per step
        by_rank_key = ("engram_hashes_by_rank", local_padded)
        hashes_by_rank = layouts.get(by_rank_key)
        if hashes_by_rank is None:
            target_len = cp_size * local_padded
            g = global_hashes[:total_tokens]
            if g.shape[0] < target_len:
                pad = g.new_full((target_len - g.shape[0], *g.shape[1:]), -1)
                g = torch.cat([g, pad], dim=0)
            hashes_by_rank = (
                g.view(local_padded, cp_size, *g.shape[1:]).transpose(0, 1).contiguous()
            )
            layouts[by_rank_key] = hashes_by_rank

        layer_hashes_by_rank = (
            hashes_by_rank[:, :, self._engram_slot, :]
            .reshape(cp_size * local_padded, -1)
            .contiguous()
        )
        x_send = self._lookup(layer_hashes_by_rank, hidden.dtype, True).contiguous()
        x_recv = torch.empty_like(x_send)
        torch.distributed.all_to_all_single(x_recv, x_send, group=tp_group.device_group)
        x_local_full = (
            x_recv.view(cp_size, local_padded, local_width)
            .transpose(0, 1)
            .reshape(local_padded, self.total_width)
            .contiguous()
        )
        w_full, b_full = self._get_fused_kv_full(tp_group)
        kv_local = F.linear(x_local_full, w_full, b_full)
        hashes_local = hashes_by_rank[cp_rank, :, self._engram_slot, :].contiguous()
        out = self._combine(kv_local, hidden, hashes_local)
        if local_padded > local_logical:
            out[local_logical:].zero_()
        return out

    def _forward_full(self, hidden: torch.Tensor, hashes: torch.Tensor) -> torch.Tensor:
        """hidden [T, hc_mult, dim]; hashes [T, n_hash_cols] of this layer."""
        if hidden.shape[0] == 0:
            return hidden
        return self._combine(self._project(hashes, hidden.dtype, hidden.is_cuda), hidden, hashes)

    def _project(self, hashes, dtype, use_native):
        x = self._lookup(hashes, dtype, use_native)
        # The 4 key projections and the value projection share their input: one
        # GEMM and one all-reduce for all of them.
        return _maybe_all_reduce(F.linear(x, *self._get_fused_kv()))

    def _combine(self, kv, hidden, hashes):
        if hidden.shape[0] == 0:
            return hidden
        if hidden.is_cuda:
            return hy4_flash_engram_combine(
                kv,
                hidden,
                hashes,
                self.norm_key,
                self.norm_query,
                self.unified_pre_gamma,
                self.unified_per_hc_scales,
            )
        return self._combine_eager(kv, hidden, hashes)

    def _lookup_eager(self, hashes, dtype):
        rows = self.multi_head_embedding(hashes)
        eps = torch.finfo(torch.float32).eps
        table = self.multi_head_embedding
        local = hashes[:, table.head_start : table.head_end]
        x = rows.masked_fill(local.unsqueeze(-1) < 0, 0)
        x = (
            x
            * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
            * self.lookup_gamma.float()
        ).to(dtype)
        return x.flatten(1)

    def _combine_eager(self, kv, hidden, hashes):
        eps = torch.finfo(torch.float32).eps
        bf16_eps = torch.finfo(torch.bfloat16).eps
        keys = kv.view(-1, self.hc_mult + 1, self.hidden_size)
        gates = []
        for channel in range(self.hc_mult):
            key = keys[:, channel]
            gate = (
                F.rms_norm(key, (self.hidden_size,), self.norm_key[channel], bf16_eps)
                * F.rms_norm(
                    hidden[:, channel],
                    (self.hidden_size,),
                    self.norm_query[channel],
                    bf16_eps,
                )
            ).sum(-1)
            gate = gate * self.hidden_size**-0.5
            gates.append((gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid())
        gate = torch.stack(gates, dim=1)
        value = keys[:, self.hc_mult].float()
        signal = (
            self.unified_pre_gamma.float()
            * value
            * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
        )
        result = (
            (gate.float().unsqueeze(-1) + self.unified_per_hc_scales.float())
            * signal.unsqueeze(1)
        ).to(hidden.dtype)
        return hidden + result.masked_fill((hashes < 0).all(-1)[:, None, None], 0)


# ---------------------------------------------------------------------------
# Attention, FFN and the decoder layer
# ---------------------------------------------------------------------------


class HYV4FlashAttention(HYV4Attention):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        layer_id,
        quant_config,
        prefix,
        alt_stream,
        rope_store: Optional[_MRopePositionStore] = None,
        external_indexer=None,
    ):
        self.is_window_layer = config.layer_types[layer_id] == SLIDING_ATTENTION
        layer_config = copy(config)
        layer_config.rope_parameters = dict(
            config.rope_for_layer_type(config.layer_types[layer_id])
        )
        if self.is_window_layer:
            layer_config.num_attention_heads = config.swa_num_attention_heads
            layer_config.qk_nope_head_dim = config.swa_qk_nope_head_dim
            layer_config.qk_rope_head_dim = config.swa_qk_rope_head_dim
            layer_config.v_head_dim = config.swa_v_head_dim
        super().__init__(layer_config, layer_id, quant_config, prefix, alt_stream)
        if rope_store is not None:
            self.rotary_emb = _FlashMRotaryEmbedding(
                self.rotary_emb,
                _build_mrope(
                    rope_dim=layer_config.qk_rope_head_dim,
                    max_position=config.max_position_embeddings,
                    theta=layer_config.rope_parameters["rope_theta"],
                    section=rope_store.section,
                    interleaved=config.mrope_interleaved,
                    neox_style=self.rotary_emb.is_neox_style,
                ),
            )
        # The sandwich norm needs the full sum before the post-projection norm.
        self.o_proj.reduce_results = get_parallel().attn_tp_size > 1
        if external_indexer is not None:
            self.indexer = external_indexer
        elif self.is_window_layer:
            # The window holds at most `sliding_window` keys; a selection that
            # narrow lets the sparse kernel stop scanning there.
            width = config.index_topk
            self.indexer = FlashWindowIndexer(config.sliding_window, width)
        else:
            self.indexer = FlashIndexPool(
                config, layer_id, f"{prefix}.indexer", rope_store=rope_store
            )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )
        # _HCU_HY4_FLASH_PD_SEED: HYV4FlashAttention subclasses upstream
        # sglang.srt.models.hunyuan_v4.HYV4Attention, which does not wire
        # DFLY PD seed top-k capture.
        from sglang.srt.environ import envs

        self.capture_pd_seed = envs.SGLANG_HY4_DFLY_PD_SEED.get()

    def should_run_indexer(self, prev_topk_indices=None) -> bool:
        return True

    def forward_absorb_core(
        self,
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        *args,
        **kwargs,
    ):
        if (
            self.capture_pd_seed
            and not self.is_window_layer
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            from hcu_sglang.speculative_dfly.pd_seed import capture_prefill_topk

            capture_prefill_topk(self.layer_id, topk_indices, forward_batch)
        return super().forward_absorb_core(
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            forward_batch,
            zero_allocator,
            positions,
            topk_indices,
            *args,
            **kwargs,
        )

    @property
    def out_norm(self):
        return self.post_proj_norm

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        apply_out_norm=True,
        **kwargs,
    ):
        out = super().forward(positions, hidden_states, forward_batch, zero_allocator)
        if isinstance(out, tuple):
            out = out[0]
        if apply_out_norm and self.post_proj_norm is not None and out.shape[0] > 0:
            out = self.post_proj_norm(out)
        return out


def _dense_replicated() -> bool:
    return dp_runtime.active() or get_parallel().moe_dense_tp_size == 1


class HYV4FlashDenseMLP(DeepseekV2MLP):
    def __init__(self, config, quant_config, prefix):
        self._replicated = _dense_replicated()
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=prefix,
            reduce_results=True,
            parallel_group="replicated" if self._replicated else "tp",
        )
        self.post_fc2_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    @property
    def out_norm(self):
        return self.post_fc2_norm

    def forward(
        self,
        x,
        forward_batch=None,
        apply_out_norm=True,
        input_quant_args=None,
    ):
        if cp_runtime.active(forward_batch) and not self._replicated:
            full = cp_runtime.gather(x, forward_batch)
            return cp_runtime.shard(self._forward_full(full, forward_batch, apply_out_norm), forward_batch)
        return self._forward_full(
            x, forward_batch, apply_out_norm, input_quant_args=input_quant_args
        )

    def _forward_full(
        self, x, forward_batch=None, apply_out_norm=True, input_quant_args=None
    ):
        if x.shape[0] == 0:
            return x
        out = (
            super().forward(x, input_quant_args=input_quant_args)
            if input_quant_args is not None
            else super().forward(x)
        )
        if apply_out_norm and self.post_fc2_norm is not None and out.shape[0] > 0:
            out = self.post_fc2_norm(out)
        return out


class HYV4FlashMoE(nn.Module):
    """Router and shared expert on the full hidden; routed experts on a latent."""

    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.layer_id = layer_id
        self.routed_scaling_factor = config.routed_scaling_factor
        latent = config.routed_expert_hidden_size or config.hidden_size
        self.latent = latent
        # The checkpoint router is bf16: a bf16 x bf16 -> fp32 GEMM gives the
        # reference's fp32 logits up to summation order, without upcasting x.
        gate_config = copy(config)
        gate_config.router_fp32 = False
        self.gate = MoEGate(
            config=gate_config, quant_config=None, prefix=f"{prefix}.gate"
        )
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            num_fused_shared_experts=0,
            top_k=config.num_experts_per_tok,
            hidden_size=latent,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            swiglu_limit=config.swiglu_limit,
            prefix=f"{prefix}.experts",
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            output_format=TopKOutputFormat.STANDARD,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            scoring_func="sigmoid",
            correction_bias=self.gate.e_score_correction_bias,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=self.experts.should_fuse_routed_scaling_factor_in_topk,
        )
        self.routed_latent_down = None
        self.routed_latent_up = None
        if latent != config.hidden_size:
            self.routed_latent_down = ReplicatedLinear(
                config.hidden_size,
                latent,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.routed_latent_down",
            )
            self.routed_latent_up = ReplicatedLinear(
                latent,
                config.hidden_size,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.routed_latent_up",
            )
        self._shared_replicated = _dense_replicated()
        self.shared_experts = DeepseekV2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.shared_experts",
            parallel_group="replicated" if self._shared_replicated else "tp",
        )
        self.combine_output_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    @property
    def out_norm(self):
        return self.combine_output_norm

    def forward(
        self,
        hidden_states,
        forward_batch=None,
        apply_out_norm=True,
        input_quant_args=None,
    ):
        return self._forward_full(
            hidden_states,
            forward_batch,
            apply_out_norm,
            input_quant_args=input_quant_args,
        )

    def _try_fused_router_topk(self, hidden_states):
        from hcu_sglang.layers.moe.hcu_router_gemm import (
            can_use_hcu_fused_router_sigmoid_topk,
            hcu_fused_router_sigmoid_topk,
            resolve_bf16_router_weight,
        )
        from sglang.srt.environ import envs as _envs
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        cfg = getattr(self.topk, "topk_config", None)
        if cfg is None:
            return None
        if (
            getattr(self.gate, "bias", None) is not None
            or getattr(cfg, "custom_routing_function", None) is not None
            or getattr(cfg, "output_format", None) not in (None, TopKOutputFormat.STANDARD)
            or getattr(self.topk, "enable_waterfill", False)
            or getattr(self.topk, "enable_eplb", False)
            or getattr(self.topk, "expert_location_dispatch_info", None) is not None
            or _envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
            or _envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
            or _envs.SGLANG_SIMULATED_EXPERT_BALANCE.get()
        ):
            return None
        weight_bf16 = resolve_bf16_router_weight(self.gate)
        if weight_bf16 is None:
            return None
        if not can_use_hcu_fused_router_sigmoid_topk(
            hidden_states,
            weight_bf16,
            cfg.correction_bias,
            topk=cfg.top_k,
            scoring_func=cfg.scoring_func,
            num_expert_group=cfg.num_expert_group,
            topk_group=cfg.topk_group,
            num_fused_shared_experts=cfg.num_fused_shared_experts,
        ):
            return None
        use_int64_ids = (
            os.environ.get("SGLANG_HCU_ROUTER_INT64_IDS", "1") != "0"
            and get_moe_a2a_backend().is_deepep()
        )
        weights, ids, logits = hcu_fused_router_sigmoid_topk(
            hidden_states,
            weight_bf16,
            cfg.correction_bias,
            topk=cfg.top_k,
            renormalize=cfg.renormalize,
            routed_scaling_factor=cfg.routed_scaling_factor or 1.0,
            apply_routed_scaling_factor_on_output=cfg.apply_routed_scaling_factor_on_output,
            renormalize_epsilon=getattr(cfg, "renormalize_epsilon", 0.0) or 0.0,
            ids_dtype=torch.int64 if use_int64_ids else torch.int32,
        )
        return StandardTopKOutput(topk_weights=weights, topk_ids=ids, router_logits=logits)

    def _configure_post_combine_scale(self, scale: Optional[float]) -> bool:
        disp = getattr(self.experts, "dispatcher", None)
        if disp is None:
            return False
        targets = getattr(disp, "_inners", None) or [disp]
        applied = False
        for d in targets:
            impl = getattr(d, "_low_latency_dispatcher", None) or getattr(d, "_deepep_dispatcher", None)
            if impl is not None and hasattr(impl, "combine_b"):
                impl._hcu_post_combine_scale = scale
                applied = True
        return applied

    def _configure_between_dispatch_fn(self, fn) -> bool:
        disp = getattr(self.experts, "dispatcher", None)
        if disp is None:
            return False
        targets = getattr(disp, "_inners", None) or [disp]
        applied = False
        for d in targets:
            impl = getattr(d, "_low_latency_dispatcher", None)
            if impl is not None and hasattr(impl, "dispatch_b"):
                impl._hcu_between_dispatch_fn = fn
                applied = True
        return applied

    def _forward_full(
        self,
        hidden_states,
        forward_batch=None,
        apply_out_norm=True,
        input_quant_args=None,
    ):
        if hidden_states.shape[0] == 0:
            if not dp_runtime.active():
                return hidden_states
            topk_output = self.topk.empty_topk_output(hidden_states.device, layer_id=self.layer_id)
        else:
            topk_output = self._try_fused_router_topk(hidden_states)
            if topk_output is None:
                router_logits = self.gate(hidden_states)
                topk_output = self.topk(hidden_states, router_logits)
        routed_input = hidden_states
        if self.routed_latent_down is not None:
            routed_input = self.routed_latent_down(hidden_states)[0]
        need_post_scale = (
            get_moe_a2a_backend().is_deepep()
            and getattr(getattr(self.experts, "quant_method", None), "hcu_w4a8_hipc", False)
            and not self.experts.should_fuse_routed_scaling_factor_in_topk
        )
        fused_post_scale = False
        if (
            need_post_scale
            and (
                os.environ.get("SGLANG_HCU_DEEPEP_LL_FUSED_PAD_UNPAD", "1") != "0"
                or os.environ.get("SGLANG_HCU_IPC_LL_ALL2ALL", "0") == "1"
            )
        ):
            fused_post_scale = self._configure_post_combine_scale(self.routed_scaling_factor)
        shared_kwargs = (
            {"input_quant_args": input_quant_args}
            if input_quant_args is not None
            else {}
        )
        overlap_shared = (
            get_moe_a2a_backend().is_deepep()
            and not cp_runtime.active(forward_batch)
            and self._shared_replicated
            and hidden_states.is_cuda
            and hidden_states.shape[0] > 0
            and os.environ.get("SGLANG_HCU_IPC_LL_ALL2ALL", "0") == "1"
            and os.environ.get("SGLANG_HCU_IPC_LL_SHARED_OVERLAP", "0") == "1"
        )
        shared_async = None
        shared_done_event = None
        if overlap_shared:
            sec_stream = getattr(HYV4FlashMoE, "_hcu_shared_stream", None)
            if sec_stream is None or sec_stream.device != hidden_states.device:
                sec_stream = torch.cuda.Stream(device=hidden_states.device)
                HYV4FlashMoE._hcu_shared_stream = sec_stream
            main_stream = torch.cuda.current_stream(hidden_states.device)
            ev_fork = torch.cuda.Event()
            ev_fork.record(main_stream)
            sec_stream.wait_event(ev_fork)
            hidden_states.record_stream(sec_stream)
            if input_quant_args is not None:
                for _t in (input_quant_args if isinstance(input_quant_args, (tuple, list)) else (input_quant_args,)):
                    if isinstance(_t, torch.Tensor):
                        _t.record_stream(sec_stream)
            with torch.cuda.stream(sec_stream):
                shared_async = self.shared_experts(hidden_states, **shared_kwargs)
                shared_done_event = torch.cuda.Event()
                shared_done_event.record(sec_stream)
        split_shared_box = [None]
        use_split_shared = (
            not overlap_shared
            and get_moe_a2a_backend().is_deepep()
            and not cp_runtime.active(forward_batch)
            and self._shared_replicated
            and hidden_states.is_cuda
            and hidden_states.shape[0] > 0
            and os.environ.get("SGLANG_HCU_IPC_LL_ALL2ALL", "0") == "1"
            and os.environ.get("SGLANG_HCU_IPC_LL_SPLIT_PHASE", "0") == "1"
        )
        split_hook_set = False
        if use_split_shared:
            def _run_shared_between_dispatch():
                split_shared_box[0] = self.shared_experts(hidden_states, **shared_kwargs)
            split_hook_set = self._configure_between_dispatch_fn(_run_shared_between_dispatch)
        try:
            routed = self.experts(routed_input, topk_output)
        finally:
            if split_hook_set:
                self._configure_between_dispatch_fn(None)
            if fused_post_scale:
                self._configure_post_combine_scale(None)
        if need_post_scale and not fused_post_scale:
            routed = routed * self.routed_scaling_factor
        # The replicated up projection is linear, so project each rank's partial
        # latent sum and reduce it together with the shared expert's partial
        # output: one all-reduce instead of two.
        if self.routed_latent_up is not None:
            routed = self.routed_latent_up(routed)[0]
        if cp_runtime.active(forward_batch):
            if self._shared_replicated:
                out = routed + self.shared_experts(hidden_states, **shared_kwargs)
            else:
                full = cp_runtime.gather(hidden_states, forward_batch)
                shared = _maybe_all_reduce(self.shared_experts(full))
                out = routed + cp_runtime.shard(shared, forward_batch)
        elif get_moe_a2a_backend().is_deepep():
            if shared_async is not None:
                main_stream = torch.cuda.current_stream(hidden_states.device)
                main_stream.wait_event(shared_done_event)
                shared_async.record_stream(main_stream)
                shared = shared_async
            elif split_shared_box[0] is not None:
                shared = split_shared_box[0]
            else:
                shared = self.shared_experts(hidden_states, **shared_kwargs)
            if not self._shared_replicated:
                shared = _maybe_all_reduce(shared)
            if (
                not apply_out_norm
                and os.environ.get("SGLANG_HCU_IHC_FUSED_RESIDUAL_ADD", "1") != "0"
                and routed.is_cuda
                and routed.dtype == torch.bfloat16
                and 1 <= routed.shape[0] <= 64
            ):
                return (routed, shared)
            out = routed + shared
        else:
            out = _maybe_all_reduce(routed + self.shared_experts(hidden_states))
        if apply_out_norm and self.combine_output_norm is not None:
            out = self.combine_output_norm(out)
        return out


class HYV4FlashDecoderLayer(nn.Module):
    def __init__(
        self, config, layer_id, quant_config, prefix, alt_stream, rope_store=None
    ):
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = HYV4FlashAttention(
            config,
            layer_id,
            quant_config,
            f"{prefix}.self_attn",
            alt_stream,
            rope_store=rope_store,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if config.mlp_layer_types[layer_id] == "dense":
            self.mlp = HYV4FlashDenseMLP(config, quant_config, f"{prefix}.mlp")
        else:
            self.mlp = HYV4FlashMoE(config, layer_id, quant_config, f"{prefix}.mlp")
        self.hc_attn_layer = HYV4HCLayer(config, f"{prefix}.hc_attn_layer")
        self.hc_mlp_layer = HYV4HCLayer(config, f"{prefix}.hc_mlp_layer")
        self.engram_layer: Optional[FlashEngram] = None

    @staticmethod
    def _ihc_pre(
        hc_layer,
        norm,
        residual,
        output=None,
        post=None,
        out_norm=None,
        emit_int8: bool = False,
    ):
        """iHC pre and the block's input RMSNorm, with the previous block's
        output RMSNorm (`out_norm`) and iHC post folded in when given."""
        p = hc_layer.hc_pre
        return hy4_ihc_post_pre_norm(
            output,
            residual,
            post,
            p.hc_fn.weight,
            p.hc_scale,
            p.hc_base,
            p.magnitude,
            p.rms_norm_eps,
            p.hc_eps,
            norm.weight,
            norm.variance_epsilon,
            out_norm.weight if out_norm is not None else None,
            out_norm.variance_epsilon if out_norm is not None else 0.0,
            emit_int8=emit_int8,
        )

    @staticmethod
    def _finish_post(residual, pending):
        output, post, out_norm = pending
        if isinstance(output, tuple):
            output = output[0] + output[1]
        if out_norm is not None:
            output = out_norm(output)
        return fused_hy4_ihc_post(output, residual, post)

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        engram_hashes=None,
        pending=None,
    ):
        """`pending` is the previous layer's (mlp output, post gates, deferred out
        norm); its iHC post is fused into this layer's iHC pre when possible."""
        defer_norm = ihc_fuses_out_norm(hidden_states.shape[0])
        _fused_ihc_i8 = (
            os.environ.get("SGLANG_HCU_IHC_FUSED_INT8_QUANT", "1") != "0"
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] > 0
        )
        _attn_can_i8 = (
            _fused_ihc_i8
            and hasattr(self.self_attn, "linear_gate")
            and hasattr(self.self_attn, "fused_qkv_a_proj_with_mqa")
            and getattr(self.self_attn, "_gate_backend", None) != "hpc"
            and not getattr(self.self_attn, "gate_cp_shard_enabled", False)
            and getattr(
                getattr(self.self_attn.fused_qkv_a_proj_with_mqa, "quant_method", None),
                "supports_prequantized_input",
                False,
            )
        )
        if pending is not None and self.engram_layer is not None:
            hidden_states = self._finish_post(hidden_states, pending)
            pending = None
        attn_qargs = None
        if pending is None:
            residual = self.hc_attn_layer.prepare_input(hidden_states)
            if self.engram_layer is not None:
                residual = self.engram_layer(residual, engram_hashes, forward_batch)
            if _attn_can_i8:
                residual, x, post, attn_qargs = self._ihc_pre(
                    self.hc_attn_layer,
                    self.input_layernorm,
                    residual,
                    emit_int8=True,
                )
            else:
                residual, x, post = self._ihc_pre(
                    self.hc_attn_layer, self.input_layernorm, residual
                )
        else:
            if _attn_can_i8:
                residual, x, post, attn_qargs = self._ihc_pre(
                    self.hc_attn_layer,
                    self.input_layernorm,
                    hidden_states,
                    *pending,
                    emit_int8=True,
                )
            else:
                residual, x, post = self._ihc_pre(
                    self.hc_attn_layer, self.input_layernorm, hidden_states, *pending
                )
        if attn_qargs is not None:
            self.self_attn._prequantized_input = (x, attn_qargs)
        context = get_attn_tp_context()
        context.set_attn_inputs(
            AttentionInputs(x, forward_batch, self.self_attn.prepare_qkv_latent)
        )
        try:
            x = self.self_attn(
                positions,
                x,
                forward_batch,
                zero_allocator,
                apply_out_norm=not defer_norm,
            )
        finally:
            self.self_attn._prequantized_input = None
            context.clear_attn_inputs()
        _mlp_proj = (
            getattr(getattr(self.mlp, "shared_experts", None), "gate_up_proj", None)
            if hasattr(self.mlp, "shared_experts")
            else getattr(self.mlp, "gate_up_proj", None)
        )
        _mlp_can_i8 = (
            _fused_ihc_i8
            and _mlp_proj is not None
            and getattr(
                getattr(_mlp_proj, "quant_method", None),
                "supports_prequantized_input",
                False,
            )
        )
        mlp_qargs = None
        if _mlp_can_i8:
            residual, x, post, mlp_qargs = self._ihc_pre(
                self.hc_mlp_layer,
                self.post_attention_layernorm,
                residual,
                x,
                post,
                self.self_attn.out_norm if defer_norm else None,
                emit_int8=True,
            )
        else:
            residual, x, post = self._ihc_pre(
                self.hc_mlp_layer,
                self.post_attention_layernorm,
                residual,
                x,
                post,
                self.self_attn.out_norm if defer_norm else None,
            )
        x = self.mlp(
            x,
            forward_batch,
            apply_out_norm=not defer_norm,
            input_quant_args=mlp_qargs,
        )
        return residual, (x, post, self.mlp.out_norm if defer_norm else None)


class HYV4FlashModel(nn.Module):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        quant_config=None,
        prefix="",
        visual_token_ids: Optional[tuple[int, int]] = None,
    ):
        super().__init__()
        if get_parallel().pp_group.world_size != 1:
            raise ValueError("Hy4-Flash pipeline parallelism is not supported")
        self.config = config
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
            **get_embedding_tp_kwargs(),
        )
        self.alt_stream = None
        self.rope_store = (
            _MRopePositionStore(config.mrope_section)
            if visual_token_ids is not None
            else None
        )
        self.layers = nn.ModuleList(
            HYV4FlashDecoderLayer(
                config,
                i,
                quant_config,
                f"{prefix}.layers.{i}",
                self.alt_stream,
                rope_store=self.rope_store,
            )
            for i in range(config.num_hidden_layers)
        )
        self.engram_hasher = None
        self.engram_index = {}
        if config.engram_layer_ids:
            self.engram_hasher = FlashEngramHasher(config)
            if visual_token_ids is not None:
                self.engram_hasher.visual_token_ids = visual_token_ids
            for index, layer_number in enumerate(config.engram_layer_ids):
                layer = self.layers[layer_number - 1]
                layer.engram_layer = FlashEngram(
                    config,
                    layer_number,
                    f"{prefix}.layers.{layer_number - 1}.engram_layer",
                )
                layer.engram_layer._engram_slot = index
                self.engram_index[layer_number - 1] = index
        self.hc_head = HYV4HCHeadLayer(config, f"{prefix}.hc_head")
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None, mm_pad_ids=None
    ):
        if dp_runtime.active():
            dp_runtime.prepare(forward_batch, input_ids.shape[0])
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if self.rope_store is not None and not forward_batch.forward_mode.is_idle():
            self.rope_store.write(positions, forward_batch.out_cache_loc)
        forward_batch.hy4f_layouts = {}
        hashes = None
        if self.engram_hasher is not None:
            hash_ids = forward_batch.input_ids if cp_runtime.active(forward_batch) else input_ids
            hashes = self.engram_hasher(hash_ids, forward_batch, mm_pad_ids)
            if cp_runtime.active(forward_batch):
                forward_batch.hy4f_layouts["engram_global_hashes"] = hashes
                hashes = cp_runtime.shard(hashes, forward_batch)
            elif dp_runtime.active() and os.environ.get("HCU_HY4_FLASH_DP_ENGRAM_ALLTOALL", "1") != "0":
                _counts = getattr(forward_batch, "hy4_dp_token_counts", None)
                _tp_group = get_parallel().tp_group
                _ws = int(_tp_group.world_size) if _tp_group is not None else 1
                _width = max(_counts) if _counts else int(hashes.shape[0])
                if _ws > 1 and _width > 0:
                    _loc = hashes.new_full((_width, *hashes.shape[1:]), -1)
                    if hashes.shape[0] > 0:
                        _loc[: hashes.shape[0]].copy_(hashes)
                    _out = hashes.new_empty((_ws * _width, *hashes.shape[1:]))
                    torch.distributed.all_gather_into_tensor(
                        _out, _loc, group=_tp_group.device_group
                    )
                    forward_batch.hy4f_layouts["engram_dp_full_hashes_padded"] = (_out, _width)
        zero_allocator = BumpAllocator(
            buffer_size=2 * len(self.layers),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        pending = None
        for i, layer in enumerate(self.layers):
            layer_hashes = None
            if i in self.engram_index:
                layer_hashes = hashes[:, self.engram_index[i]]
            hidden_states, pending = layer(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                layer_hashes,
                pending,
            )
        hidden_states = HYV4FlashDecoderLayer._finish_post(hidden_states, pending)
        return self.hc_head(hidden_states, self.norm)


_RENAMED_WEIGHTS = (
    (".mlp.routed_expert_down_proj.", ".mlp.routed_latent_down."),
    (".mlp.routed_expert_up_proj.", ".mlp.routed_latent_up."),
    (".indexer.key_gate_projection.", ".indexer.key_gating."),
)


class HYV4FlashForConditionalGeneration(nn.Module, DeepseekV2WeightLoaderMixin):
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        return "Hy4-Flash shared experts run on the full hidden, routed on a latent."

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        text_config = getattr(config, "text_config", config)
        self.config = text_config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        self.num_fused_shared_experts = 0
        self.visual = None
        self.visual_token_ids = None
        if (
            isinstance(config, HYV4FlashConfig)
            and config.vision_config is not None
            and not config.language_model_only
        ):
            if text_config.mrope_section is None:
                raise ValueError("Hy4-Flash vision serving requires mrope_section")
            from .vision import HYV4VisionTransformer

            self.visual = HYV4VisionTransformer(
                config.vision_config, quant_config=None, prefix="visual"
            )
            self.visual_token_ids = (config.image_token_id, config.video_token_id)
        self.is_mrope_enabled = self.visual is not None
        self.model = HYV4FlashModel(
            text_config,
            quant_config,
            "model",
            visual_token_ids=self.visual_token_ids,
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=None,
            prefix="lm_head",
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(text_config)
        self.dfly = None
        from sglang.srt.runtime_context import get_spec
        if get_spec().speculative_algorithm == "DFLY":
            from .config import parse_dfly_config
            from hcu_sglang.speculative_dfly.model import HYV4FlashDFly
            draft_config = copy(text_config)
            for key, value in vars(config).items():
                if key.startswith("dfly_"):
                    setattr(draft_config, key, value)
            self.dfly = HYV4FlashDFly(
                draft_config,
                parse_dfly_config(draft_config, get_spec().speculative_num_draft_tokens),
                quant_config=quant_config,
            )
            self.dfly.bind_target(self.model.embed_tokens, self.lm_head)


    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if self.dfly is not None and forward_batch.forward_mode.is_target_verify():
            self.dfly.draft_into_verify(input_ids, positions, forward_batch)
        mm_pad_ids = None
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions
            if forward_batch.forward_mode.is_decode():
                positions = positions[0]
        if self.is_mrope_enabled and input_embeds is None:
            mm_pad_ids = self._mm_pad_ids(forward_batch, input_ids.device)
            input_embeds = prepare_mm_inputs(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self,
                kwargs={},
                multimodal_model=self,
            )
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds, mm_pad_ids=mm_pad_ids
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _mm_pad_ids(self, forward_batch, device):
        if forward_batch.forward_mode.is_decode() or not (
            forward_batch.contains_mm_inputs()
        ):
            return None
        image_id, video_id = self.visual_token_ids
        token_of_pad = {}
        for mm_input in forward_batch.mm_inputs:
            if mm_input is None:
                continue
            for item in mm_input.mm_items:
                token_id = video_id if item.modality == Modality.VIDEO else image_id
                for pad in item.padding_values():
                    token_of_pad.setdefault(pad, token_id)
        return (
            torch.tensor(list(token_of_pad), dtype=torch.int64, device=device),
            torch.tensor(list(token_of_pad.values()), dtype=torch.int64, device=device),
        )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def pad_input_ids(self, input_ids, mm_inputs: MultimodalInputs):
        if mm_inputs and mm_inputs.mm_items and self.visual is None:
            raise RuntimeError(
                "Hy4-Flash was loaded language_model_only; multimodal inputs are "
                "not supported."
            )
        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
        return pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self._get_visual_feature(items, "image_grid_thw")

    def get_video_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self._get_visual_feature(items, "video_grid_thw")

    def _get_visual_feature(self, items, grid_key: str) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        grid_thw = torch.cat([getattr(item, grid_key) for item in items], dim=0)
        return torch.cat(self.visual(pixel_values, grid_thw.tolist()), dim=0)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        model = self.model
        dfly_weights = []
        vision_weights = []

        def mapped_weights():
            for name, loaded_weight in weights:
                if name.startswith("vit."):
                    if self.visual is not None:
                        vision_weights.append(
                            (name.removeprefix("vit."), loaded_weight)
                        )
                    continue
                if name.startswith("model.dfly_layers."):
                    if self.dfly is not None:
                        dfly_weights.append((name.removeprefix("model.dfly_layers."), loaded_weight))
                    continue
                if name.startswith("model.mtp_layers."):
                    continue
                if ".engram_layer." in name:
                    self._load_engram(name, loaded_weight)
                    continue
                from hcu_sglang.models.hunyuan_v4 import adapt_hyv4_packed_weight

                if not getattr(self.quant_config, "uses_hyv4_deepep", lambda: False)():
                    name, loaded_weight = adapt_hyv4_packed_weight(name, loaded_weight, self.quant_config)
                if name is None:
                    continue
                name = name.replace(".compressed_indexer.", ".indexer.")
                # The DeepSeek loader rewrites any "gate_proj"/"up_proj" substring
                # as a stacked gate_up_proj shard; keep these names clear of it.
                for old, new in _RENAMED_WEIGHTS:
                    name = name.replace(old, new)
                if name.endswith(".indexer.key_norm.weight"):
                    name = name.removesuffix(".weight")
                if name.endswith((".hc_fn", ".hc_head_fn")):
                    name += ".weight"
                if name.endswith(
                    (".experts.gate_up_proj_scale_inv", ".experts.down_proj_scale_inv")
                ):
                    name = name.removesuffix("_inv")
                elif name.endswith(".weight_scale") and getattr(self.quant_config, "checkpoint_format", None) != "hy4_compressed_tensors_w4a8":
                    name += "_inv"
                yield name, loaded_weight

        self.do_load_weights(mapped_weights())
        if self.dfly is not None:
            self.dfly.load_weights(dfly_weights)
        for module in model.modules():
            if isinstance(module, (FlashIndexPool, FlashEngram)):
                module.refresh_derived_weights()
        if self.visual is not None:
            self.visual.load_weights(vision_weights)
        if model.engram_hasher is not None and not model.engram_hasher._loaded:
            raise ValueError("Hy4-Flash checkpoint is missing the Engram lookup_table")
        # dp_engram_prewarm: Pre-replicate 4x FlashEngram projections (188 MB total) once at weight load
        # so every DP8 rank has _fused_kv_full ready before CUDA Graph capture & warmup.
        if dp_runtime.active() and os.environ.get("HCU_HY4_FLASH_DP_ENGRAM_ALLTOALL", "1") != "0":
            tp_group = get_parallel().tp_group
            if tp_group is not None and tp_group.world_size > 1:
                for i in getattr(model, "engram_index", ()):
                    el = getattr(model.layers[i], "engram_layer", None)
                    if el is not None:
                        el._get_fused_kv_full(tp_group)

    def _load_engram(self, name: str, value: torch.Tensor):
        prefix, leaf = name.split(".engram_layer.", 1)
        layer_id = int(prefix.rsplit(".", 1)[1])
        engram = self.model.layers[layer_id].engram_layer
        if engram is None:
            raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
        if leaf == "lookup_table":
            self.model.engram_hasher.load_lookup(value)
            return
        if leaf.startswith("multi_head_embedding.embedding."):
            engram.multi_head_embedding.load(leaf.rsplit(".", 1)[1], value)
            return
        if engram.load_leaf(leaf, value):
            return
        param = dict(engram.named_parameters())[leaf]
        loader = getattr(param, "weight_loader", None)
        if loader is None:
            param.data.copy_(value)
        else:
            loader(param, value)


EntryClass = [HYV4FlashForConditionalGeneration]

