import unittest
from contextlib import ExitStack
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.speculative_dfly.phase_plan import (
    PROTOCOL, SeedStateOwnership, bucket_mask, plan_phase,
)


def rows(seeds, verify, masks=None, after_seed=False):
    return [(s, v, (15 if masks is None else masks[i]), int(after_seed), 17, PROTOCOL, 1)
            for i, (s, v) in enumerate(zip(seeds, verify))]


class SeedPhaseTests(unittest.TestCase):
    def test_startup_automatically_captures_only_supported_pd_graphs(self):
        from hcu_sglang.speculative_dfly import seed_graph as module

        for mode, arch, buckets, missing, peer_missing, expected in (
            ('decode', 'HYV4VLForConditionalGeneration', (1, 2, 4), (), (), True),
            ('decode', 'HYV4VLForConditionalGeneration', (1, 2, 4),
             ('DecodeCudaGraphRunner.capture_contract',), (), False),
            ('decode', 'HYV4VLForConditionalGeneration', (1, 2, 4),
             (), ('ModelRunner.select_decode_graph_runner',), False),
            ('decode', 'HYV4VLForConditionalGeneration', (), (), (), False),
            ('decode', 'HYV4FlashForConditionalGeneration', (1, 2, 4), (), (), False),
            ('null', 'HYV4VLForConditionalGeneration', (1, 2, 4), (), (), False),
        ):
            with self.subTest(mode=mode, arch=arch, buckets=buckets,
                              missing=missing, peer_missing=peer_missing):
                runner = SimpleNamespace(
                    decode_cuda_graph_runner=SimpleNamespace(capture_bs=buckets),
                    model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[arch])),
                    dtype=torch.bfloat16, device='cpu', hisparse_coordinator=None,
                )
                worker = SimpleNamespace(model_runner=runner, block_size=7,
                    server_args=SimpleNamespace(kv_cache_dtype='fp8_e4m3'),
                    _additional_graph_memory_usage={}, _additional_graph_time_usage={})
                parallel = SimpleNamespace(attn_dp_size=8, ep_size=8, pp_size=1,
                    attn_cp_size=1, dcp_size=1, tp_group=SimpleNamespace(cpu_group=object()))
                def gather(output, contract, group):
                    output[:] = [contract] * len(output)
                    if peer_missing:
                        output[-1] = (*contract[:-1], peer_missing)
                with ExitStack() as stack:
                    for name, value in (
                        ('get_parallel', lambda: parallel),
                        ('get_disagg', lambda: SimpleNamespace(disaggregation_mode=mode)),
                        ('get_exec', lambda: SimpleNamespace(overlap=SimpleNamespace(enable_two_batch_overlap=False), graph=SimpleNamespace(disable_cuda_graph_padding=False))),
                        ('envs', SimpleNamespace(
                            SGLANG_SCHEDULER_SKIP_ALL_GATHER=SimpleNamespace(get=lambda: False),
                            SGLANG_HY4_DFLY_PD_SEED=SimpleNamespace(get=lambda: False),
                        )),
                    ):
                        stack.enter_context(patch.object(module, name, value))
                    stack.enter_context(patch.object(module, 'missing_core_apis', return_value=missing))
                    stack.enter_context(patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(gcnArchName='gfx938')))
                    stack.enter_context(patch.object(torch.cuda, 'synchronize'))
                    stack.enter_context(patch.object(torch.cuda, 'memory_allocated', return_value=0))
                    stack.enter_context(patch.object(torch.distributed, 'get_world_size', return_value=8))
                    stack.enter_context(patch.object(torch.distributed, 'all_gather_object', side_effect=gather))
                    capture = stack.enter_context(patch.object(module, 'DFlySeedGraphRunner'))
                    module.init_seed_graph(worker)
                self.assertEqual(runner.dfly_seed_phase_enabled, expected)
                if expected:
                    capture.assert_called_once_with(runner, buckets)
                    self.assertIs(runner.dfly_seed_graph_runner, capture.return_value)
                else:
                    capture.assert_not_called()

    def test_transfer_mode_skips_seed_graph_and_requires_rank_agreement(self):
        from hcu_sglang.speculative_dfly import seed_graph as module

        runner = SimpleNamespace(decode_cuda_graph_runner=SimpleNamespace(capture_bs=(1, 2, 4)))
        worker = SimpleNamespace(model_runner=runner, block_size=7)
        envs = SimpleNamespace(SGLANG_HY4_DFLY_PD_SEED=SimpleNamespace(get=lambda: True))
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=object()))

        for peer_transfer_seed in (True, False):
            with self.subTest(peer_transfer_seed=peer_transfer_seed), ExitStack() as stack:
                def gather(output, contract, group):
                    output[:] = [contract, (*contract[:-2], peer_transfer_seed, contract[-1])]

                stack.enter_context(patch.object(module, 'envs', envs))
                stack.enter_context(patch.object(module, 'get_parallel', return_value=parallel))
                stack.enter_context(patch.object(
                    module, 'get_disagg', return_value=SimpleNamespace(disaggregation_mode='decode')
                ))
                stack.enter_context(patch.object(torch.distributed, 'get_world_size', return_value=2))
                stack.enter_context(patch.object(torch.distributed, 'all_gather_object', side_effect=gather))
                capture = stack.enter_context(patch.object(module, 'DFlySeedGraphRunner'))
                core_check = stack.enter_context(patch.object(module, 'missing_core_apis'))
                if peer_transfer_seed:
                    module.init_seed_graph(worker)
                else:
                    with self.assertRaisesRegex(ValueError, 'SGLANG_HY4_DFLY_PD_SEED'):
                        module.init_seed_graph(worker)
                self.assertFalse(runner.dfly_seed_phase_enabled)
                capture.assert_not_called()
                core_check.assert_not_called()

    def test_single_seed_holds_other_verify_ranks(self):
        data = rows([0, 0, 1, 0, 0, 0, 0, 0], [4] * 8)
        plans = [plan_phase(data, i) for i in range(8)]
        self.assertEqual({(p.phase, p.epoch, p.bucket, p.counts) for p in plans},
                         {("SEED", 17, 1, (0, 0, 1, 0, 0, 0, 0, 0))})
        self.assertEqual([p.role for p in plans].count("SEED_IDLE"), 7)

    def test_common_bucket_and_whole_group_fallback(self):
        data = rows([1, 3, 0, 0], [2, 1, 4, 0], [15, 12, 4, 15])
        self.assertTrue(all(plan_phase(data, i).bucket == 4 for i in range(4)))
        for mask in (0, bucket_mask([1, 2])):
            data[2] = (*data[2][:2], mask, *data[2][3:])
            for i in range(4):
                plan = plan_phase(data, i)
                self.assertEqual(plan.phase, "LEGACY")
                self.assertEqual(plan.counts, (1, 3, 4, 0))
                self.assertEqual(plan.reason, "seed_graph_unavailable")

    def test_fairness_gives_verify_one_turn_then_retries_seed(self):
        data = rows([1, 0], [2, 3], after_seed=True)
        for i in range(2):
            plan = plan_phase(data, i)
            self.assertEqual(plan.phase, "NORMAL")
            self.assertEqual(plan.counts, (2, 3))
        self.assertEqual(plan_phase(rows([1, 0], [2, 3]), 0).phase, "SEED")
        self.assertEqual(plan_phase(rows([1, 0], [0, 0], after_seed=True), 0).phase, "SEED")

    def test_epoch_and_protocol_mismatch_fail_before_launch(self):
        for column in (4, 5):
            data = [list(row) for row in rows([0, 1], [2, 0])]
            data[1][column] += 1
            with self.assertRaisesRegex(RuntimeError, "protocol/epoch"):
                plan_phase(data, 0)

    def test_empty_phase_does_not_fabricate_work(self):
        for i in range(8):
            plan = plan_phase(rows([0]*8, [0]*8), i)
            self.assertEqual((plan.phase, plan.role, sum(plan.counts)), ("NORMAL", "IDLE", 0))

    def test_slot_reuse_rejects_late_publish_and_stale_ready(self):
        state = SeedStateOwnership()
        lease = state.claim([(3, "request-a")])
        state.publish(lease)
        state.require_ready([(3, "request-a")])
        next_lease = state.claim([(3, "request-b")])
        with self.assertRaises(RuntimeError):
            state.require_ready([(3, "request-a")])
        with self.assertRaises(RuntimeError):
            state.require_ready([(3, "request-b")])
        with self.assertRaises(RuntimeError):
            state.publish(lease)
        state.publish(next_lease)
        state.require_ready([(3, "request-b")])

    def test_collective_selection_preserves_held_batch_and_drains_once(self):
        from hcu_sglang.speculative_dfly.seed_scheduler import PhaseSelection
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        class Batch:
            def __init__(self, count):
                self.count = count
                self.prepares = 0
            def batch_size(self):
                return self.count
            def prepare_for_decode(self):
                self.prepares += 1

        for rank in (0, 2):
            held, seed = Batch(4), Batch(1)
            processed = []
            model = SimpleNamespace()
            sched = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=model),
                result_queue=deque([("previous-batch", "previous-result")]),
                process_batch_result=lambda b, r: processed.append((b, r)), last_batch=object())
            info_tensor = torch.zeros((8, 19), dtype=torch.int64)
            info_tensor[:, 12:19] = torch.tensor(rows([0,0,1,0,0,0,0,0], [4]*8))
            info = SimpleNamespace(tp0_info_cpu=info_tensor)
            selection = PhaseSelection(sched, held, seed if rank == 2 else None)
            idle = SimpleNamespace(forward_mode=ForwardMode.IDLE)
            with patch("hcu_sglang.speculative_dfly.seed_scheduler.get_parallel",
                       return_value=SimpleNamespace(attn_dp_rank=rank)):
                selected = selection.select(info, lambda: idle)
            self.assertEqual(held.prepares, 0)
            self.assertEqual(seed.prepares, int(rank == 2))
            self.assertIs(selected, seed if rank == 2 else idle)
            self.assertEqual(processed, [("previous-batch", "previous-result")])
            self.assertIsNone(sched.last_batch)
            self.assertFalse(sched.result_queue)
            self.assertTrue(info.can_run_decode_cuda_graph)
            self.assertEqual(info.global_num_tokens, [0,0,1,0,0,0,0,0])

    def test_decode_contract_captures_no_verify_input(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode, CaptureHiddenMode
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
        from hcu_sglang.speculative_dfly.seed_graph import SeedCaptureContract

        contract = SeedCaptureContract((1,2,4,8))
        self.assertEqual((contract.forward_mode, contract.tokens_per_req, contract.capture_hidden_mode),
                         (ForwardMode.DECODE, 1, CaptureHiddenMode.LAST))
        runner = object.__new__(DecodeCudaGraphRunner)
        runner.capture_forward_mode = contract.forward_mode
        self.assertIsNone(runner.get_spec_info(8))

    def test_seed_idle_and_active_share_the_agreed_bucket(self):
        from hcu_sglang.speculative_dfly.seed_graph import DFlySeedGraphRunner
        runner = object.__new__(DFlySeedGraphRunner)
        runner.model_runner = SimpleNamespace(dfly_phase_plan=plan_phase(rows([3,0], [1,2]), 1))
        runner.capture_bs = [1,2,4,8]
        for count in (0,1,3):
            self.assertEqual(runner.replay_batch_size(SimpleNamespace(batch_size=count)), 4)

    def test_seed_state_and_one_token_publish_contract(self):
        from hcu_sglang.speculative_dfly.worker import DFlyWorkerV2
        from hcu_sglang.speculative_dfly.utils import DFlyRequestState
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

        for graph in (False, True):
            worker = object.__new__(DFlyWorkerV2)
            worker.model_runner = SimpleNamespace(
                dfly_seed_phase_enabled=True,
                dfly_phase_plan=plan_phase(rows([2], [0], masks=[15 if graph else 0]), 0),
                req_to_token_pool=SimpleNamespace(req_generation=torch.tensor([0,3,0,2])),
            )
            worker.device = 'cpu'
            worker.seed_graph = object() if graph else None
            worker._seed_owners = SeedStateOwnership()
            worker._seed_state_done = None
            worker.state = DFlyRequestState(pool_size=4, hidden_size=3, num_layers=1,
                target_topk=2, dtype=torch.bfloat16, device='cpu')
            worker._topk_capture = torch.tensor([[[11,12],[21,22]]], dtype=torch.int32)
            hidden = torch.tensor([[1,2,3],[4,5,6]], dtype=torch.bfloat16)
            published = []
            def target(batch, capture_hidden_mode):
                self.assertEqual(capture_hidden_mode, CaptureHiddenMode.LAST)
                self.assertEqual(batch.can_run_decode_cuda_graph, graph)
                self.assertEqual(batch.input_ids.tolist(), [31,41])
                return SimpleNamespace(logits_output=SimpleNamespace(hidden_states=hidden),
                                       next_token_ids=torch.tensor([32,42]), can_run_cuda_graph=graph)
            worker._target_worker = SimpleNamespace(forward_batch_generation=target)
            batch = SimpleNamespace(input_ids=None, reqs=[
                SimpleNamespace(kv=SimpleNamespace(req_pool_idx=3), output_ids=[31]),
                SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1), output_ids=[41])],
                seq_lens=torch.tensor([65,127]), req_pool_indices=torch.tensor([3,1]),
                batch_size=lambda: 2)
            result = worker._forward_pd_first_decode(batch, published.append)
            self.assertEqual(worker.state.hidden[[3,1]].tolist(), hidden.tolist())
            self.assertEqual(worker.state.topk[:,[3,1]].tolist(), worker._topk_capture.tolist())
            worker._seed_owners.require_ready(worker._state_owners(batch))
            self.assertEqual(result.next_draft_input.bonus_tokens.tolist(), [32,42])
            self.assertEqual(result.next_token_ids.tolist(), [32,42])
            self.assertEqual(result.accept_lens.tolist(), [1,1])
            self.assertEqual((result.speculative_num_draft_tokens, result.speculative_output_stride,
                              result.num_non_draft_tokens_per_req), (1,1,1))
            self.assertIs(published[0], batch.seq_lens)
            self.assertIs(result.new_seq_lens, batch.seq_lens)
            self.assertIsNone(result.logits_output.hidden_states)

    def test_seed_idle_uses_current_forward_batch_abi_without_sampling(self):
        import inspect
        from hcu_sglang.speculative_dfly.worker import DFlyWorkerV2
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, CaptureHiddenMode

        signature = inspect.signature(ForwardBatch.init_new)
        worker = object.__new__(DFlyWorkerV2)
        worker.model_runner = SimpleNamespace()
        worker.seed_graph = object()
        worker.device = 'cpu'
        calls = []
        forward = object()
        def init_new(*args, **kwargs):
            signature.bind(*args, **kwargs)
            self.assertEqual(kwargs['capture_hidden_mode'], CaptureHiddenMode.LAST)
            self.assertFalse(kwargs['return_hidden_states_before_norm'])
            return forward
        def target(**kwargs):
            self.assertIs(kwargs['forward_batch'], forward)
            self.assertTrue(kwargs['is_verify'])
            calls.append('forward_without_sampling')
            return SimpleNamespace(can_run_cuda_graph=True)
        worker._target_worker = SimpleNamespace(forward_batch_generation=target)
        published = []
        with patch.object(ForwardBatch, 'init_new', side_effect=init_new):
            result = worker._forward_seed_idle(SimpleNamespace(spec_info=object()), published.append)
        self.assertEqual(calls, ['forward_without_sampling'])
        self.assertEqual(result.next_token_ids.numel(), 0)
        self.assertEqual(result.accept_lens.numel(), 0)
        self.assertEqual(published[0].numel(), 0)
        self.assertTrue(result.can_run_cuda_graph)

    def test_seed_eos_is_settled_before_next_dp_count_exchange(self):
        from hcu_sglang.speculative_dfly.seed_scheduler import next_seed_graph_batch
        req = SimpleNamespace(finished=False, kv=SimpleNamespace(req_pool_idx=3))
        class Batch:
            spec_info = object()
            def __init__(self, reqs):
                self.reqs = reqs
            def is_empty(self):
                return not self.reqs
            def batch_size(self):
                return len(self.reqs)
            def prepare_for_decode(self):
                self.fail('finished seed must not prepare VERIFY')
        seed, running = Batch([req]), Batch([])
        processed = []
        def process(batch, result):
            processed.append((batch, result))
            req.finished = True
            req.kv.req_pool_idx = None
        def ingest(batch):
            self.assertTrue(req.finished)
            return None
        def update(batch, *, prepare_decode_inputs):
            self.assertFalse(prepare_decode_inputs)
            batch.reqs = [r for r in batch.reqs if not r.finished]
            return batch
        def exchange(candidate):
            self.assertIsNone(candidate)
            self.assertEqual(scheduler.tp_worker.model_runner.dfly_phase_selection.running.batch_size(), 0)
            return None
        scheduler = SimpleNamespace(_dfly_last_seed_phase=True, _hy4_dfly_seed_batch=seed,
            result_queue=deque([(seed, 'eos-result')]), last_batch=seed,
            process_batch_result=process, get_new_prebuilt_batch=ingest,
            update_running_batch=update, tp_worker=SimpleNamespace(model_runner=SimpleNamespace()),
            dp_attn_adapter=SimpleNamespace(maybe_prepare_mlp_sync_batch=exchange))
        plan = next_seed_graph_batch(scheduler, running)
        self.assertIsNone(plan.batch_to_run)
        self.assertTrue(plan.running_batch.is_empty())
        self.assertEqual(processed, [(seed, 'eos-result')])


if __name__ == "__main__":
    unittest.main()
