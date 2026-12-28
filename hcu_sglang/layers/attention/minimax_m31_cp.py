import logging
from functools import cache, partial
from types import MethodType

import torch

from hcu_sglang.config import minimax_cp_pack_prefill_segments_enabled

from .minimax_m31_cp_kv import try_store_cp_kv
from .minimax_m31_flashmla import flash_mla_gfx938_available
from .minimax_m31_sparse import cp_prefill_metadata

LOG = logging.getLogger(__name__)


def _prepare_multimodal_cp_inputs(model, forward_batch, **kwargs):
    input_embeds = kwargs.get("input_embeds")
    model_kwargs = {}
    pp_proxy_tensors = kwargs.get("pp_proxy_tensors")
    if pp_proxy_tensors is not None:
        model_kwargs["pp_proxy_tensors"] = pp_proxy_tensors

    if forward_batch.contains_mm_inputs():
        from sglang.srt.managers.mm_utils import prepare_mm_inputs

        input_embeds = prepare_mm_inputs(
            forward_batch.input_ids,
            forward_batch,
            model.model,
            model_kwargs,
            multimodal_model=model,
        )
    elif input_embeds is None:
        input_embeds = model.get_input_embeddings()(forward_batch.input_ids)

    positions = forward_batch.mrope_positions if model.is_mrope_enabled else forward_batch.positions
    return input_embeds, positions, model_kwargs


def _install_multimodal_cp_inputs(_result, model, *_args, **_kwargs):
    if getattr(model, "prepare_cp_inputs", None) is None:
        model.prepare_cp_inputs = MethodType(_prepare_multimodal_cp_inputs, model)


@cache
def _announce():
    LOG.info("MiniMax M3.1 query-sharded Zigzag sparse prefill active")


def _gather_kv(forward_batch, strategy, k, v, idx_k, idx_v):
    tensors = (k, v, idx_k) if idx_v is None else (k, v, idx_k, idx_v)
    if any(t.dtype != k.dtype or t.shape[0] != k.shape[0] for t in tensors):
        raise ValueError("MiniMax CP needs equal row counts and dtypes in the KV payload")
    flat = [t.flatten(1) for t in tensors]
    gathered = strategy.gather_kv_cache(torch.cat(flat, dim=1), forward_batch)
    restored = [
        part.reshape(gathered.shape[0], *t.shape[1:])
        for part, t in zip(gathered.split([x.shape[1] for x in flat], dim=1), tensors)
    ]
    if idx_v is None:
        restored.append(None)
    return restored



@cache
def _announce_packed_prefill():
    LOG.info("MiniMax CP FlashMLA uses packed Zigzag prefill segments")


def _packed_slots(meta, slot_ids):
    cache_by_stream = getattr(meta, "_minimax_packed_prefill_slots", None)
    if cache_by_stream is None:
        cache_by_stream = meta._minimax_packed_prefill_slots = {}
    stream = torch.cuda.current_stream(slot_ids.device).cuda_stream if slot_ids.is_cuda else None
    key = (slot_ids.device, stream, slot_ids.data_ptr())
    if key not in cache_by_stream:
        cache_by_stream[key] = slot_ids.repeat(2)
    return cache_by_stream[key]


def _pack_prefill_pieces(meta, pieces):
    q_lens = pieces[0][-2] + pieces[1][-2]
    kv_lens = pieces[0][-1] + pieces[1][-1]
    if not q_lens or min(q_lens) <= 0:
        return None
    q_rows = pieces[1][1]
    score_bytes = 4 * 4 * q_rows * ((max(kv_lens) + 127) // 128)
    if score_bytes > 256 * 1024 * 1024:
        return None
    return (
        (0, q_rows, meta.cu_seqlens_q_combined_tensor, meta.kv_len_combined_tensor,
         meta.actual_seq_q_combined_tensor, q_lens, kv_lens),
    )


def _prefill_cp(original, self, q, k, v, layer, forward_batch, save_kv_cache=True,
                *, idx_q, idx_k, idx_v, pack_prefill_segments=False):
    from sglang.srt.layers.cp.utils import get_cp_strategy, is_cp_active

    if not is_cp_active(forward_batch):
        return original(
            self, q, k, v, layer, forward_batch, save_kv_cache,
            idx_q=idx_q, idx_k=idx_k, idx_v=idx_v,
        )
    strategy = get_cp_strategy()
    if strategy.name != "zigzag" or self.is_npu or self._loc_mapping is not None:
        raise ValueError("MiniMax HCU sparse prefill CP requires Zigzag and a local KV pool")
    _announce()
    from sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse import minimax_sparse_prefill

    disable_value = layer.layer_id in self.disable_value_layer_ids
    caches = None
    if disable_value:
        caches = try_store_cp_kv(self.kv_pool, layer, forward_batch, strategy, k, v, idx_k)
    index_v = None
    if caches is not None:
        k_cache, v_cache, index_k = caches
    else:
        k, v, idx_k, idx_v = _gather_kv(
            forward_batch, strategy, k, v, idx_k, None if disable_value else idx_v
        )
        loc = forward_batch.out_cache_loc
        if loc.numel() != k.shape[0]:
            raise ValueError(f"MiniMax CP gathered {k.shape[0]} KV rows for {loc.numel()} slots")
        self.kv_pool.set_fused_kv_index_buffer(
            layer, loc, k, v, idx_k, idx_v, layer.k_scale_float, layer.v_scale_float,
            layer.idx_k_scale_float, layer.idx_v_scale_float,
        )
        k_cache, v_cache = self.kv_pool.get_kv_buffer(layer.layer_id)
        if disable_value:
            index_k = self.kv_pool.get_index_k_buffer(layer.layer_id)
        else:
            index_k, index_v = self.kv_pool.get_index_kv_buffer(layer.layer_id)
    meta = forward_batch.attn_cp_metadata
    pieces = (
        (0, meta.total_q_prev_tokens, meta.cu_seqlens_q_prev_tensor,
         meta.kv_len_prev_tensor, meta.actual_seq_q_prev_tensor,
         meta.actual_seq_q_prev_list, meta.kv_len_prev_list),
        (meta.total_q_prev_tokens, meta.total_q_prev_tokens + meta.total_q_next_tokens,
         meta.cu_seqlens_q_next_tensor, meta.kv_len_next_tensor,
         meta.actual_seq_q_next_tensor, meta.actual_seq_q_next_list, meta.kv_len_next_list),
    )
    slot_ids = forward_batch.req_pool_indices
    if (
        caches is not None
        and pack_prefill_segments
        and self.score_type == "max"
        and self.block_size_k == self.page_size == 128
        and self.topk_blocks == 16
        and q.shape[1:] == (64, 128)
        and idx_q.shape[1:] == (4, 128)
        and not torch.cuda.is_current_stream_capturing()
        and flash_mla_gfx938_available()
    ):
        packed = _pack_prefill_pieces(meta, pieces)
        if packed is not None:
            pieces = packed
            slot_ids = _packed_slots(meta, slot_ids)
            _announce_packed_prefill()
    outputs = []
    index_outputs = []
    for segment, piece in enumerate(pieces, start=2 if len(pieces) == 1 else 0):
        start, end, cu, lengths, q_lengths, q_lengths_cpu, kv_lengths_cpu = piece
        if start == end:
            continue
        with cp_prefill_metadata(meta, segment, lengths, q_lengths) as prefix:
            idx_o, o = minimax_sparse_prefill(
                q=q[start:end],
                k_cache=k_cache,
                v_cache=v_cache,
                sink=None,
                idx_q=idx_q[start:end],
                idx_k_cache=index_k,
                idx_v_cache=index_v,
                idx_sink=None,
                req_to_token=self.req_to_token,
                slot_ids=slot_ids,
                cu_seqlens=cu,
                seq_lens=lengths,
                prefix_lens=prefix,
                max_seqlen_q=max(q_lengths_cpu),
                max_seqlen_k=max(kv_lengths_cpu),
                block_size_q=min(self.block_size_q, max(1, 128 // (q.shape[1] // k_cache.shape[-2]))),
                block_size_k=self.block_size_k,
                topk=self.topk_blocks,
                init_blocks=self.init_blocks,
                local_blocks=self.local_blocks,
                score_type=self.score_type,
                disable_index_value=disable_value,
                seqlens_cpu=q_lengths_cpu,
                q_scale=layer.q_scale_float,
                k_scale=layer.k_scale_float,
                v_scale=layer.v_scale_float,
                idx_q_scale=layer.idx_q_scale_float,
                idx_k_scale=layer.idx_k_scale_float,
                idx_v_scale=layer.idx_v_scale_float,
                page_size=self.page_size,
            )
        outputs.append(o.flatten(1))
        if idx_o is not None:
            index_outputs.append(idx_o.flatten(1))
    padding = q.shape[0] - pieces[-1][1]
    if padding:
        outputs.append(q.new_zeros((padding, q.shape[1] * v_cache.shape[-1])))
        if not disable_value:
            index_outputs.append(idx_q.new_zeros((padding, idx_q.shape[1] * index_v.shape[-1])))
    if len(pieces) == len(outputs) == 1:
        return None, outputs[0]
    return (
        None if disable_value else torch.cat(index_outputs, dim=0),
        torch.cat(outputs, dim=0) if outputs else q.flatten(1),
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration.__init__",
        _install_multimodal_cp_inputs,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxSparseAttnBackend.forward_extend",
        partial(_prefill_cp, pack_prefill_segments=minimax_cp_pack_prefill_segments_enabled()),
        HookType.AROUND,
    )
