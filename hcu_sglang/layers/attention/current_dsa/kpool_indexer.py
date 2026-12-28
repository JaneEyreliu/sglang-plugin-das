from __future__ import annotations
import torch
from sglang.srt.layers.attention.dsa import dsa_indexer_kpool as N


def quantize_query(query, block_size, scale_fmt):
    from lightop.quant import per_token_quant_int8

    return per_token_quant_int8(query)


def retain_bf16_query(query, block_size, scale_fmt):
    return query, torch.ones(
        (*query.shape[:-1], 1), device=query.device, dtype=torch.float32
    )


def uses_int8_index_k_cache(pool):
    index_pool = getattr(pool, "full_kv_pool", pool)
    return getattr(index_pool, "use_int8_index_k_cache", False)


class IndexerKPool(N.IndexerKPool):
    def _get_q_k_bf16(
        self,
        q_lora,
        x,
        positions,
        enable_dual_stream,
        forward_batch,
        precompute_compress_gate=False,
        precompute_head_gate=False,
    ):
        if not uses_int8_index_k_cache(N.get_token_to_kv_pool()):
            return super()._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch,
                precompute_compress_gate,
                precompute_head_gate,
            )
        return super()._get_q_k_bf16(
            q_lora, x, positions, False, forward_batch, False, False
        )

    def _get_topk_paged(self, forward_batch, layer_id, q_fp8, weights, metadata):
        pool = N.get_token_to_kv_pool()
        if not uses_int8_index_k_cache(pool):
            return super()._get_topk_paged(
                forward_batch, layer_id, q_fp8, weights, metadata
            )
        from lightop import attention as lightop_attention

        assert pool.index_page_size == 64
        block_tables = metadata.get_page_table_64()
        mode = forward_batch.forward_mode
        seqlens = (
            metadata.get_seqlens_expanded()
            if (mode.is_target_verify() or mode.is_draft_extend_v2())
            else metadata.get_seqlens_int32()
        )
        total_rows = q_fp8.shape[0]
        n_real = seqlens.shape[0]
        pooled_lens, _, pooled_tables, _, topk_plan = self._get_kpool_decode_metadata(
            metadata, block_tables, seqlens, 64, build_schedule_metadata=False
        )
        buf = self._get_index_k_read_buffer(pool, layer_id)
        logits = lightop_attention.paged_mqa_logits(
            q_fp8[:n_real].contiguous().unsqueeze(1),
            buf.view(torch.int8).view(buf.shape[0], 64, 1, 132),
            weights[:n_real].squeeze(-1).float().contiguous(),
            pooled_lens,
            pooled_tables,
            None,
            pooled_tables.shape[1] * 64,
            clean_logits=True,
        )
        pages, offsets, row_index = self._kpool_fused_topk_mapping(metadata)
        return self._topk_from_kpool_logits(
            logits,
            pooled_lens,
            seq_lens=seqlens,
            page_table=pages,
            topk_offsets=offsets,
            page_table_row_index=row_index,
            topk_v2_plan=topk_plan,
            out_rows=total_rows if total_rows != n_real else None,
        )

    def _fp8_mqa_logits(
        self, q_fp8, k_fp8, k_scale, weights, starts, ends, *, clean_logits
    ):
        if not uses_int8_index_k_cache(N.get_token_to_kv_pool()):
            return super()._fp8_mqa_logits(
                q_fp8, k_fp8, k_scale, weights, starts, ends, clean_logits=clean_logits
            )
        from .indexer import _hcu_mqa_logits

        key = k_fp8.view(torch.int8)
        if q_fp8.dtype == torch.bfloat16:
            key = (key.float() * k_scale.reshape(-1, 1)).bfloat16().unsqueeze(1)
            scale = None
        else:
            key = key.unsqueeze(1)
            scale = k_scale
        return _hcu_mqa_logits(
            q_fp8,
            key.contiguous(),
            weights.float().contiguous(),
            starts,
            ends,
            kv_scale=scale,
            clean_logit=clean_logits,
        )

    def _forward_cuda_impl(
        self,
        x: N.torch.Tensor,
        q_lora: N.torch.Tensor,
        positions: N.torch.Tensor,
        forward_batch: N.ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> N.Optional[N.torch.Tensor]:
        if not uses_int8_index_k_cache(N.get_token_to_kv_pool()):
            return super()._forward_cuda_impl(
                x, q_lora, positions, forward_batch, layer_id, return_indices
            )
        act_quant = quantize_query
        if forward_batch.forward_mode.is_extend_without_speculative():
            setting = getattr(N.envs, "SGLANG_DSA_HCU_USE_INT8_MQA_LOGITS", None)
            if setting is None or not setting.get():
                act_quant = retain_bf16_query
        if N.TYPE_CHECKING:
            assert isinstance(N.get_token_to_kv_pool(), N.DSATokenToKVPool)
        metadata = N.get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        enable_dual_stream = (
            self.alt_stream is not None
            and N.get_is_capture_mode()
            and (q_lora.shape[0] > 0)
            and (q_lora.shape[0] <= N.DUAL_STREAM_TOKEN_THRESHOLD)
            and (
                not (
                    N.is_in_breakable_cuda_graph()
                    and forward_batch.forward_mode.is_extend_without_speculative()
                )
            )
        )
        if metadata is None:
            return None
        mode = forward_batch.forward_mode
        if mode.is_idle() or forward_batch.seq_lens.shape[0] == 0:
            return N.torch.full(
                (x.shape[0], self.index_topk + self.index_kpool - 1),
                -1,
                dtype=N.torch.int,
                device=x.device,
            )
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return self._forward_cuda_target_verify(
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                act_quant=act_quant,
                metadata=metadata,
                enable_dual_stream=enable_dual_stream,
                return_indices=return_indices,
            )
        skip_logits_computation = False
        if forward_batch.forward_mode.is_extend_without_speculative():
            if forward_batch.seq_lens_cpu is not None:
                max_kv_len = forward_batch.seq_lens_cpu.max().item()
                skip_logits_computation = max_kv_len <= self.index_topk
        if skip_logits_computation:
            return self._forward_cuda_skip_logits(
                x,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                metadata,
                return_indices,
            )
        precompute_compress_gate = (
            self.index_kpool > 1
            and self.index_kpool_compress
            and enable_dual_stream
            and forward_batch.forward_mode.is_decode_or_idle()
            and (self.compress_gate_stream is not None)
        )
        (query, key, gate_score, head_weights) = self._get_q_k_bf16(
            q_lora,
            x,
            positions,
            enable_dual_stream,
            forward_batch=forward_batch,
            precompute_compress_gate=precompute_compress_gate,
            precompute_head_gate=enable_dual_stream and return_indices,
        )
        has_kpool_extend_plan = metadata.attn_metadata.kpool_extend_plan is not None
        is_prefill = forward_batch.forward_mode.is_extend_without_speculative()
        defer_kpool_cache_write = (
            is_prefill and return_indices and (not has_kpool_extend_plan)
        )

        def compress_write():
            return self._compress_write(
                x=x,
                key=key,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
                gate_score=gate_score,
                return_compressed=is_prefill and return_indices,
                write_cache=not defer_kpool_cache_write,
            )

        overlap_decode = (
            enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle()
        )
        if overlap_decode or self._can_overlap_prefill(forward_batch, return_indices):
            current_stream = N.torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if gate_score is not None:
                self.alt_stream.wait_stream(self.compress_gate_stream)
            with N.torch.cuda.stream(self.alt_stream):
                kpool_extend_cache = compress_write()
            if return_indices:
                (q_fp8, q_scale) = act_quant(query, self.block_size, self.scale_fmt)
                weights = self._resolve_head_gate_weights(x, q_scale, head_weights)
            current_stream.wait_stream(self.alt_stream)
        else:
            if return_indices:
                (q_fp8, q_scale) = act_quant(query, self.block_size, self.scale_fmt)
            kpool_extend_cache = compress_write()
            if return_indices:
                weights = self._resolve_head_gate_weights(x, q_scale, head_weights)
        if not return_indices:
            return None
        if N.is_cuda() or N.is_hip():
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            elif has_kpool_extend_plan:
                topk_result = self._get_topk_ragged_kpool_plan(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                topk_result = self._get_topk_ragged(
                    forward_batch,
                    layer_id,
                    q_fp8,
                    weights,
                    metadata,
                    kpool_extend_cache=kpool_extend_cache,
                )
        else:
            raise NotImplementedError(
                "kpool indexer is only supported on CUDA and ROCm"
            )
        return topk_result
