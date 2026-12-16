from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat
bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from hcu_sglang.layers.attention.current_dsa import backend as B, indexer as I
from lightop import attention as A
from hcu_sglang.layers.attention.current_dsa import mqa_schedule as M


class MQAScheduleTests(unittest.TestCase):
    def test_backend_and_indexer_select_lightop_schedule_provider(self):
        lens = torch.tensor([[7], [65]], dtype=torch.int64)
        expected = torch.tensor([1, 2], dtype=torch.int32)
        with patch("hcu_sglang.utils.detection.is_hcu", return_value=True), patch.object(
            A, "get_paged_mqa_logits_metadata", return_value=expected
        ) as planner:
            out_b = B.resolve_paged_mqa_logits_metadata_fn()(lens, 64, 4)
            out_i = I.resolve_paged_mqa_logits_metadata_fn()(lens, 64, 4)
        self.assertIs(out_b, expected)
        self.assertIs(out_i, expected)
        self.assertEqual(planner.call_count, 2)
        for call in planner.call_args_list:
            arg0 = call.args[0]
            self.assertEqual(arg0.ndim, 1)
            self.assertEqual(arg0.dtype, torch.int32)
            self.assertTrue(arg0.is_contiguous())
            self.assertTrue(torch.equal(arg0, torch.tensor([7, 65], dtype=torch.int32)))
            self.assertEqual(call.args[1:], (64, 4))

    def test_refresh_preserves_captured_storage_and_passes_new_lengths(self):
        lens = torch.tensor([[7], [65]], dtype=torch.int32)
        new = torch.arange(10, dtype=torch.int32).reshape(5, 2)
        old = torch.zeros_like(new)
        metadata = SimpleNamespace(paged_mqa_schedule_metadata=old)
        owner = object.__new__(B.DeepseekSparseAttnBackend)
        with patch("hcu_sglang.utils.detection.is_hcu", return_value=True), patch.object(B, "resolve_num_sms", return_value=4), patch.object(A, "get_paged_mqa_logits_metadata", return_value=new) as planner:
            B.DeepseekSparseAttnBackend._refresh_paged_mqa_schedule_metadata(owner, metadata, lens)
        self.assertIs(metadata.paged_mqa_schedule_metadata, old)
        self.assertTrue(torch.equal(old, new))
        arg0 = planner.call_args.args[0]
        self.assertEqual(arg0.ndim, 1)
        self.assertEqual(arg0.dtype, torch.int32)
        self.assertTrue(arg0.is_contiguous())
        self.assertTrue(torch.equal(arg0, lens.reshape(-1)))
        self.assertEqual(planner.call_args.args[1:], (64, 4))

    def test_non_hcu_preserves_native_resolver(self):
        marker = object()
        with patch.object(M.detection, 'is_hcu', return_value=False), patch.object(M, 'native_resolver', return_value=marker):
            self.assertIs(M.resolve_paged_mqa_logits_metadata_fn(), marker)

    def test_refresh_initializes_empty_schedule(self):
        lens = torch.tensor([[13]], dtype=torch.int32)
        new = torch.ones(5, 2, dtype=torch.int32)
        metadata = SimpleNamespace(paged_mqa_schedule_metadata=None)
        owner = object.__new__(B.DeepseekSparseAttnBackend)
        with patch("hcu_sglang.utils.detection.is_hcu", return_value=True), patch.object(B, "resolve_num_sms", return_value=4), patch.object(A, "get_paged_mqa_logits_metadata", return_value=new):
            B.DeepseekSparseAttnBackend._refresh_paged_mqa_schedule_metadata(owner, metadata, lens)
        self.assertIs(metadata.paged_mqa_schedule_metadata, new)


    def test_ragged_chunks_release_logits_before_next_allocation(self):
        from contextlib import nullcontext
        import weakref

        q = torch.zeros(6, 1, 128)
        q[:, 0, 0] = torch.arange(6)

        class Queries:
            shape = q.shape
            device = torch.device("cuda:0")
            dtype = q.dtype

            def __getitem__(self, item):
                return q[item]

        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_scale_buffer=lambda *args: (
                torch.zeros(16, 1, 128, dtype=torch.uint8), torch.ones(16)
            ),
        )
        lengths = torch.tensor([16], dtype=torch.int32)
        metadata = SimpleNamespace(
            get_page_table_64=lambda: torch.zeros(1, 1, dtype=torch.int32),
            get_indexer_kvcache_range=lambda: (
                torch.zeros(6, dtype=torch.int32), torch.arange(11, 17, dtype=torch.int32)
            ),
            get_indexer_seq_len_cpu=lambda: lengths,
            get_indexer_seq_len=lambda: lengths,
            get_seqlens_expanded=lambda: torch.arange(11, 17, dtype=torch.int32),
            get_token_to_batch_idx=lambda: torch.zeros(6, dtype=torch.int32),
            attn_metadata=SimpleNamespace(topk_indices_offset=torch.zeros(6, dtype=torch.int32)),
            topk_transform=lambda logits, k, **kwargs: logits.topk(k, dim=-1).indices,
        )
        owner = SimpleNamespace(
            index_topk=1,
            _get_index_k_read_page_table=lambda pool, layer, table: table,
            _use_hcu_bf16_indexer_compute=lambda pool: False,
            _use_hcu_int8_index_cache=lambda pool: False,
            _legacy_mqa_logits_chunk_decision=lambda *args: (True, 2 * 16 * 4),
            _with_real_sm_count=nullcontext,
            _mask_init_and_local_tokens=lambda *args: None,
        )
        batch = SimpleNamespace(seq_lens_cpu=lengths, extend_seq_lens_cpu=torch.tensor([6]))
        allocations = []
        rows = []

        def score(query, *args, **kwargs):
            self.assertTrue(all(ref() is None for ref in allocations),
                            "previous logits chunk remains live at the next allocation")
            logits = -(query[:, 0, :1] - torch.arange(16)).abs()
            allocations.append(weakref.ref(logits))
            rows.append(query.shape[0])
            return logits

        envs = SimpleNamespace(SGLANG_DSA_MQA_SPLIT_BY_SEQ=SimpleNamespace(get=lambda: False))
        mode = SimpleNamespace(is_extend_without_speculative=lambda: True)
        with patch.object(I, "get_token_to_kv_pool", return_value=pool), \
             patch.object(I, "effective_forward_mode", return_value=mode), \
             patch.object(I, "_is_hcu", True), patch.object(I, "_is_hip", True), \
             patch.object(I, "_is_fp8_fnuz", False), patch.object(I, "envs", envs), \
             patch.object(I, "_hcu_mqa_logits", side_effect=score):
            actual = I.Indexer._get_topk_ragged(
                owner, False, batch, 0, Queries(), torch.ones(6, 1, 1), metadata,
                topk_result=torch.full((6, 1), -1, dtype=torch.int32),
            )
        self.assertEqual(rows, [2, 2, 2])
        torch.testing.assert_close(actual[:, 0], torch.arange(6, dtype=torch.int32))
        self.assertTrue(all(ref() is None for ref in allocations))


if __name__ == "__main__":
    unittest.main()
