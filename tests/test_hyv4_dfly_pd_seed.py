import ast
import runpy
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SEED = NS(**runpy.run_path(str(ROOT / "hcu_sglang/speculative_dfly/pd_seed.py")))
SHAPE = (4, 2, 4)


def module_stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


class DFlyPDSeedTests(unittest.TestCase):
    def setUp(self):
        self.hidden = torch.arange(4, dtype=torch.bfloat16)
        self.topk = torch.tensor([[2, 0, 1, -1], [0, 1, 2, -1]], dtype=torch.int32)
        self.req = NS(
            bootstrap_room=2**63 + 9, origin_input_ids=[4, 3, 5], output_ids=[7],
            retracted_stain=False, kv=NS(kv_committed_len=3),
            _hy4_dfly_pd_seed=(self.hidden, self.topk),
        )

    def test_wire_round_trip_and_stale_slot(self):
        row = torch.zeros(SEED.seed_row_bytes(SHAPE), dtype=torch.uint8)
        SEED.write_seed(row, SHAPE, self.req)
        hidden, topk = SEED.read_seed(row, SHAPE, self.req)
        torch.testing.assert_close(hidden, self.hidden)
        torch.testing.assert_close(topk, self.topk)
        with patch.object(self.req, "bootstrap_room", 8):
            self.assertIsNone(SEED.read_seed(row, SHAPE, self.req))
        with patch.object(self.req, "output_ids", [8]):
            self.assertIsNone(SEED.read_seed(row, SHAPE, self.req))
        SEED.seed_views(row, SHAPE)[2][0, 0] = 3
        self.assertIsNone(SEED.read_seed(row, SHAPE, self.req))
        SEED.write_seed(row, SHAPE, self.req)
        self.assertIsNone(SEED.read_seed(row, SHAPE, self.req))

    def test_negotiates_the_tail_with_matching_peers_only(self):
        args = NS(
            dfly_pd_seed_shape=SHAPE, aux_data_ptrs=[1, 2, 11],
            aux_item_lens=[8, 8, SEED.seed_row_bytes(SHAPE)],
        )
        descriptor = SEED.wire_descriptor(args)
        base_ptrs = [5, 6]
        self.assertIs(SEED.destination_aux_ptrs(args, base_ptrs, ()), base_ptrs)
        bad_version = (7, descriptor[1], descriptor[2] + 1, *descriptor[3:])
        self.assertIs(SEED.destination_aux_ptrs(args, base_ptrs, bad_version), base_ptrs)
        self.assertEqual(
            SEED.destination_aux_ptrs(args, base_ptrs, (7, *descriptor[1:])),
            [5, 6, 7],
        )

    def test_interleave_records_only_final_rows_and_removes_ragged_offsets(self):
        lengths = (6, 3, 4)
        final_rows = (True, False, True)
        merged = torch.full((2, 3, 4), -1, dtype=torch.int32)
        fwd = NS(
            forward_mode=NS(is_extend=lambda: True),
            attn_cp_metadata=object(), extend_seq_lens_cpu=[6, 3, 6],
        )
        for rank in range(4):
            q_global = torch.arange(rank, 15, 4, dtype=torch.int32)
            offsets = q_global * 16
            indices = (q_global + offsets)[:, None].expand(-1, 4).clone()
            indices[:, -1] = -1
            meta = NS(
                force_unfused_topk=False, topk_transform_method=1,
                attn_metadata=NS(topk_indices_offset=offsets),
            )
            attrs = {
                "sglang.srt.layers.cp.base": dict(is_interleave=lambda: True),
                "sglang.srt.model_executor.forward_context": dict(
                    get_attn_backend=lambda: NS(get_indexer_metadata=lambda *_: meta)
                ),
                "hcu_sglang.dsa_utils": dict(can_dsa_prefill_cp_round_robin_split=lambda _: True),
                "sglang.srt.environ": dict(envs=NS(SGLANG_DSA_FUSE_TOPK=NS(get=lambda: True))),
                "hcu_sglang.layers.attention.current_dsa.dsa_topk_backend": dict(
                    TopkTransformMethod=NS(RAGGED=1)
                ),
            }
            rows = torch.full_like(merged, -1)
            capture = SEED.PrefillCapture(
                (61, 65), rows, NS(world_size=4, rank_in_group=rank),
                lengths, final_rows, {},
            )
            with patch.dict(sys.modules, {n: module_stub(n, **a) for n, a in attrs.items()}):
                for layer in (61, 65):
                    capture.record(layer, indices, fwd)
            merged = torch.maximum(merged, rows)
        expected = [[5, 5, 5, -1], [-1, -1, -1, -1], [12, 12, 12, -1]]
        self.assertEqual(merged.tolist(), [expected, expected])

    def test_initializes_decode_local_slots_and_publishes_overlap_lengths(self):
        slots = torch.tensor([[0, 0, 0], [100, 200, 300]], dtype=torch.int32)
        batch = NS(
            reqs=[self.req], req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([3]), seq_lens_cpu=torch.tensor([3]),
            spec_info=None, enable_overlap=True,
        )
        state = NS(write=Mock())
        scheduler = NS(
            draft_worker=NS(state=state), req_to_token_pool=NS(req_to_token=slots),
            future_map=NS(publish=Mock()),
        )
        with patch.dict(sys.modules, {
            "sglang.srt.speculative.draft_worker_common": module_stub(
                "sglang.srt.speculative.draft_worker_common", make_draft_input_v2=NS
            )
        }):
            self.assertTrue(SEED.initialize_decode_batch(scheduler, batch))
        self.assertIsNone(self.req._hy4_dfly_pd_seed)
        write = state.write.call_args.kwargs
        torch.testing.assert_close(write["hidden"][0], self.hidden)
        self.assertEqual(write["topk"].tolist(), [[[300, 100, 200, -1]], [[100, 200, 300, -1]]])
        self.assertEqual(batch.spec_info.bonus_tokens.tolist(), [7])
        self.assertIs(batch.spec_info.future_indices, batch.req_pool_indices)
        scheduler.future_map.publish.assert_called_once_with(batch.req_pool_indices, batch.seq_lens)

    def test_missing_seed_keeps_the_batch_on_the_existing_path(self):
        batch = NS(reqs=[self.req, NS()], spec_info=None)
        self.assertFalse(SEED.initialize_decode_batch(NS(), batch))
        self.assertIsNone(self.req._hy4_dfly_pd_seed)
        self.assertIsNone(batch.spec_info)

    def test_hcu_worker_forward_captures_seed_without_native_forward(self):
        path = ROOT / "hcu_sglang/encoder_swa_worker.py"
        hook = next(
            node for node in ast.parse(path.read_bytes()).body
            if isinstance(node, ast.FunctionDef) and node.name == "around_generation"
        )
        envs = NS(SGLANG_HY4_DFLY_PD_SEED=NS(get=lambda: True))
        last = object()
        worker = NS(pp_group=NS(world_size=1), model_runner=NS(
            device="cpu",
            model_config=NS(dtype=torch.bfloat16, hf_config=NS(
                architectures=["HYV4VLForConditionalGeneration"],
                dfly_target_index_layer=[61, 65], dfly_target_index_topk=4,
                text_config=NS(hidden_size=4),
            )),
        ))
        batch = NS(
            forward_mode=NS(is_extend=lambda: True), return_hidden_states=False,
            is_prefill_only=False, seq_lens_cpu=torch.tensor([3]), extend_lens=[3],
            batch_size=lambda: 1, reqs=[self.req],
        )

        def hcu_forward(worker, batch, *, capture_hidden_mode, **kwargs):
            self.assertIs(capture_hidden_mode, last)
            SEED._capture.get().rows[:, 0].copy_(self.topk)
            return NS(logits_output=NS(hidden_states=self.hidden[None, :]))

        scope = dict(N=NS(envs=envs), is_hcu=lambda: True,
                     forward_batch_generation=Mock(side_effect=hcu_forward))
        exec(compile(ast.Module(body=[hook], type_ignores=[]), str(path), "exec"), scope)
        modules = {
            "hcu_sglang.speculative_dfly.pd_seed": dict(capture_prefill_seed=SEED.capture_prefill_seed),
            "sglang.srt.environ": dict(envs=envs),
            "sglang.srt.distributed.parallel_state": dict(
                get_attn_cp_group=lambda: NS(world_size=1, rank_in_group=0)
            ),
            "sglang.srt.model_executor.forward_batch_info": dict(CaptureHiddenMode=NS(LAST=last)),
            "sglang.srt.runtime_context": dict(
                get_spec=lambda: NS(speculative_algorithm=None),
                get_disagg=lambda: NS(disaggregation_mode="prefill",
                                      disaggregation_transfer_backend="mooncake"),
            ),
        }
        native_forward = Mock()
        cuda_event = Mock()
        empty = torch.empty
        with patch.dict(sys.modules, {n: module_stub(n, **a) for n, a in modules.items()}), \
             patch.object(torch.cuda, "Event", return_value=cuda_event), \
             patch.object(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs)):
            output = scope["around_generation"](native_forward, worker, batch)
            hidden, topk, event = output._hy4_dfly_pd_seed
            torch.testing.assert_close(hidden[0], self.hidden)
            torch.testing.assert_close(topk[0], self.topk)
            self.assertIs(event, cuda_event)
            self.assertIsNone(output.logits_output.hidden_states)

            hcu = scope["forward_batch_generation"] = Mock()
            output = scope["around_generation"](
                native_forward, worker, batch, return_hidden_states_before_norm=True,
            )
            self.assertIs(output, hcu.return_value)
            self.assertTrue(hcu.call_args.kwargs["return_hidden_states_before_norm"])
            self.assertIsNone(hcu.call_args.kwargs["capture_hidden_mode"])
        native_forward.assert_not_called()
        cuda_event.record.assert_called_once()


if __name__ == "__main__":
    unittest.main()
