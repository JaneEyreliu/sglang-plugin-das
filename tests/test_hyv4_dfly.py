import unittest
from pathlib import Path

import torch

from hcu_sglang.speculative_dfly import register_hooks
from hcu_sglang.speculative_dfly.utils import DFlyRequestState, build_draft_topk, commit_accept
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


MODEL_ROOT = Path("/llm-models3")
if not MODEL_ROOT.is_dir():
    MODEL_ROOT = Path("/workspace/models")


class DFlyAV(unittest.TestCase):
    def test_current_confidence_after_zero(self):
        from types import SimpleNamespace
        from hcu_sglang.speculative_dfly.utils import DFlyVerification

        av = DFlyVerification(4, 4, "cpu")
        av.configure(0, False, "", 3)
        group = SimpleNamespace(world_size=1)
        req = torch.tensor([3, 0])
        av.current = torch.tensor([[.99, .99, .99], [.01, .01, .01]])
        cap = av.distribute(req, group, 0, 1)
        self.assertEqual(cap.tolist(), [0, 0])
        av.observe(req, torch.zeros_like(req), torch.ones_like(req, dtype=torch.bool), cap)
        self.assertFalse(av.stats.any())
        self.assertGreater(av.prob[3, 0].item(), av.prob[0, 0].item())
        av.budget = 3
        av.current = torch.tensor([[.01, .01, .01], [.99, .99, .99]])
        self.assertEqual(av.distribute(req, group, 0, 1).tolist(), [0, 3])
        av.current = torch.full((2, 3), .5)
        self.assertEqual(av.distribute(req, group, 0, 1, True).tolist(), [3, 3])
        av.configure(-1, False, '{"draft":[0,1],"verify":[0,1]}', 3)
        av.current = torch.full((2, 3), .5)
        self.assertEqual(av.distribute(req, group, 0, 1).tolist(), [3, 3])

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_greedy_limit_matches_target(self):
        from types import SimpleNamespace
        from hcu_sglang.speculative_dfly.worker import DFlyWorkerV2
        from hcu_sglang.speculative_dfly.utils import DFlyVerification

        owner = SimpleNamespace(_simulate_acceptance=None, _tp_sync=SimpleNamespace(sync=lambda *args: None))
        batch = SimpleNamespace(sampling_info=None)
        reference = torch.arange(32, device="cuda").reshape(4, 8)
        logits = torch.nn.functional.one_hot(reference[:, 1:], 32).float()
        candidates = reference[:, :7].contiguous()
        candidates[2, 2] = 0
        correct, bonus = DFlyWorkerV2._accept(owner, batch, None, candidates, logits.view(-1, 32))
        admitted = torch.tensor([0, 3, 4, 6], device="cuda")
        accepted, boundary = DFlyVerification.limit(candidates, correct, bonus, admitted)
        out, lengths = commit_accept(candidates, accepted, boundary)
        self.assertEqual(lengths.tolist(), [1, 4, 2, 7])
        for i, n in enumerate(lengths.tolist()):
            self.assertTrue(torch.equal(out[i, :n], reference[i, 1:n+1]))

    def test_budget_prefix(self):
        from hcu_sglang.speculative_dfly.utils import DFlyVerification
        p = torch.tensor([[.99,.98,.97,.96,.95,.94],[.95,.90,.85,.80,.75,.70],
                          [.6,.4,.3,.2,.1,.05],[.05,.03,.02,.01,.01,.01]])
        caps = torch.full((4,), 6)
        allocate = DFlyVerification.allocate
        self.assertEqual(allocate(p, caps, 12).tolist(), [6,5,1,0])
        self.assertEqual(allocate(p, caps, 0).sum().item(), 0)
        self.assertEqual(allocate(p, caps, 24).tolist(), caps.tolist())
        self.assertEqual(allocate(torch.ones_like(p), torch.tensor([0,2,3,4]), 4).tolist(), [0,2,2,0])
        for budget in range(25):
            counts = allocate(p, caps, budget)
            self.assertEqual(counts.sum().item(), budget)
            scores = p.cumprod(1)
            actual = scores[torch.arange(6)[None, :] < counts[:,None]].sum()
            torch.testing.assert_close(actual, scores.flatten().topk(budget).values.sum())

    def test_cost_and_dp_vote(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from hcu_sglang.speculative_dfly.utils import DFlyVerification
        av = DFlyVerification(4, 3, "cpu")
        av.configure(-1, False, '{"draft":[0,1,1],"verify":[0,1,1,1,1,10,10]}', 2)
        group = SimpleNamespace(world_size=2, device_group=None)
        def collect(dst, src, group):
            dst[:2].copy_(src)
            dst[2] = torch.tensor([2.,0,1,1,.1,.1])
            dst[3].zero_()
        with patch.object(torch.distributed, "all_gather_into_tensor", side_effect=collect):
            av.current = torch.tensor([[.95,.95]])
            self.assertEqual(av.distribute(torch.tensor([2]),group,0,2).tolist(), [2])
            av.current = torch.tensor([[.95,.95]])
            self.assertEqual(av.distribute(torch.tensor([2]),group,0,2,True).tolist(), [2])
            self.assertEqual(av.distribute(None,group,0,2).numel(), 0)
        self.assertEqual(av.choose(torch.ones(2,2),torch.tensor([2,2])).item(), 2)

    def test_conditional_feedback(self):
        from hcu_sglang.speculative_dfly.utils import DFlyVerification
        av = DFlyVerification(5, 7, "cpu")
        req = torch.tensor([3,1,4])
        av.current = torch.full((3,6), .5)
        av.predict(req)
        av.observe(req, torch.tensor([0,2,0]), torch.ones(3,dtype=torch.bool), torch.tensor([6,2,0]))
        self.assertEqual(av.stats[5].sum().item(), 3)
        torch.testing.assert_close(av.prob[4], torch.sigmoid(av.bias))
        av.reset(req)
        self.assertTrue((av.prob[req] == 1).all())

    def test_refit_and_zero_budget(self):
        from hcu_sglang.speculative_dfly.utils import DFlyVerification
        av = DFlyVerification(4, 7, "cpu")
        req = torch.tensor([2])
        for _ in range(100):
            av.current = torch.full((1,6), .5)
            av.predict(req)
            av.observe(req, torch.tensor([0]),torch.tensor([True]),torch.tensor([6]))
        self.assertLess(av.bias[0].item(), -.2)
        torch.testing.assert_close(av.bias[1:],torch.full((5,),-.2))
        self.assertFalse(av.stats.any())

    def test_full_partial_zero_against_target(self):
        from hcu_sglang.speculative_dfly.utils import DFlyVerification
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            ids = torch.arange(49, device=device).reshape(7,7)
            correct = torch.arange(7, device=device, dtype=torch.int32)
            bonus = torch.full((7,), 99, device=device)
            for cap in range(7):
                accepted, boundary = DFlyVerification.limit(ids, correct, bonus, torch.full_like(correct,cap))
                out, lengths = commit_accept(ids, accepted, boundary)
                for i in range(7):
                    ref = ids[i,1:i+1].tolist() + [99]
                    n = min(i,cap)+1
                    self.assertEqual(lengths[i].item(), n)
                    self.assertEqual(out[i,:n].tolist(), ref[:n])

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_confidence_global_vocab(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from hcu_sglang.speculative_dfly.model import HYV4FlashDFly

        hidden = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) / 10
        logits = torch.mm(hidden, weight.T, out_dtype=torch.float32)
        other = logits[:, 64:]
        values, indices = other.max(-1)
        pieces = iter([values, indices + 64, torch.logsumexp(other, -1)])
        def gather(dst, src):
            dst.copy_(torch.cat((src, next(pieces))))
        group = SimpleNamespace(world_size=2, all_gather_into_tensor=gather)
        head = SimpleNamespace(weight=weight[:64], shard_indices=SimpleNamespace(
            num_org_elements=64, org_vocab_start_index=0), tp_group=group)
        confidence = []
        with patch("hcu_sglang.speculative_dfly.model.get_parallel", return_value=SimpleNamespace(tp_group=group)):
            actual = HYV4FlashDFly._greedy(SimpleNamespace(lm_head=head), hidden, confidence)
        self.assertTrue(torch.equal(actual, logits.argmax(-1)))
        torch.testing.assert_close(confidence[0], logits.softmax(-1).amax(-1))


class DFlyAdaptive(unittest.TestCase):
    def test_fallback_flags(self):
        import os
        from unittest.mock import patch
        from hcu_sglang.environ import register_envs
        from hcu_sglang.speculative_dfly.worker import resolve_dfly_fallbacks

        register_envs()
        prefix = "SGLANG_HY4_DFLY_"
        keys = ["NGRAM_FALLBACK", "AR_FALLBACK", "ADAPTIVE", "REPEAT_FALLBACK"]
        for values, expected in [
            ("----", (False, False, False)),
            ("--1-", (True, True, False)),
            ("---1", (False, False, True)),
            ("0011", (False, False, False)),
            ("1-11", (True, False, False)),
            ("-111", (False, True, False)),
            ("11--", (True, True, False)),
        ]:
            with self.subTest(values=values), patch.dict(os.environ):
                for key, value in zip(keys, values):
                    if value == "-":
                        os.environ.pop(prefix + key, None)
                    else:
                        os.environ[prefix + key] = value
                self.assertEqual(resolve_dfly_fallbacks(eligible=True), expected)
                self.assertEqual(resolve_dfly_fallbacks(eligible=False), (False, False, False))

    def test_fallback_isolation(self):
        from hcu_sglang.speculative_dfly.utils import AdaptiveDraft

        req = torch.tensor([1])
        drafts = torch.full((1, 6), 7)
        inputs = torch.tensor([[3, 7, 7, 7, 7, 7, 7]])
        for ngram, ar in [(True, False), (False, True), (True, True)]:
            policy = AdaptiveDraft(2, 7, "cpu", ngram_enabled=ngram, ar_enabled=ar)
            for _ in range(3):
                policy.advance(req, inputs, torch.tensor([0]), torch.tensor([3]))
            self.assertEqual(policy.propose(req, drafts).tolist(), [[3 if ngram else 7] * 6])
            if ar:
                self.assertEqual(policy.remaining[1].item(), 0 if ngram else 8)
            if not ngram:
                for _ in range(8):
                    policy.advance(req, inputs[:, :1], torch.tensor([0]), torch.tensor([3]), ar=True)
                self.assertEqual(policy.remaining[1].item(), 0)
            if not ar:
                with self.assertRaisesRegex(RuntimeError, "disabled"):
                    policy.advance(req, inputs[:, :1], torch.tensor([0]), torch.tensor([3]), ar=True)
            policy.reset(req)
            self.assertTrue(torch.equal(policy.propose(req, drafts), drafts))

    def test_first_rejection_prefers_ngram(self):
        from hcu_sglang.speculative_dfly.utils import AdaptiveDraft

        policy = AdaptiveDraft(2, 7, "cpu")
        req = torch.tensor([1])
        drafts = torch.tensor([[2, 3, 2, 3, 2, 3]])
        policy.advance(req, torch.tensor([[1, 2, 3, 2, 3, 2, 3]]), torch.tensor([2]), torch.tensor([2]))
        self.assertTrue(torch.equal(policy.propose(req, drafts), drafts))
        policy.advance(req, torch.tensor([[2, 8, 9, 9, 9, 9, 9]]), torch.tensor([0]), torch.tensor([3]))
        self.assertEqual(policy.prediction[1].tolist(), [2, 3] * 3)
        self.assertEqual(policy.remaining[1].item(), 0)
        policy.advance(req, torch.tensor([[3, 2, 3, 2, 3, 2, 3]]), torch.tensor([0]), torch.tensor([7]))
        self.assertEqual(policy.remaining[1].item(), 0)
        self.assertEqual(policy.prediction[1].tolist(), [-1] * 6)
        policy.advance(req, torch.tensor([[7, 1, 2, 3, 4, 5, 6]]), torch.tensor([0]), torch.tensor([8]))
        self.assertEqual(policy.remaining[1].item(), 8)

    def test_vote(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from hcu_sglang.speculative_dfly import worker

        state = DFlyRequestState(
            pool_size=3, hidden_size=2, num_layers=1, target_topk=2,
            dtype=torch.float32, device="cpu", adaptive_width=7,
        )
        owner = SimpleNamespace(state=state, device="cpu", model_runner=SimpleNamespace(hisparse_coordinator=None))
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            spec_info=worker.DFlashDraftInputV2.create_idle_input("cpu"),
            return_logprob=False, has_grammar=False, sampling_info=None,
            req_pool_indices=torch.tensor([0, 1]),
        )
        group = SimpleNamespace(world_size=2, device_group=object())
        peer = 2

        def reduce(vote, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            vote.clamp_max_(peer)

        def vote():
            return worker.DFlyWorkerV2._adaptive_vote(owner, batch)

        with patch.object(worker, "get_parallel", return_value=SimpleNamespace(tp_group=group)), \
                patch.object(torch.distributed, "all_reduce", side_effect=reduce):
            state.adaptive.remaining[0] = 8
            self.assertFalse(vote())
            state.adaptive.remaining[1] = 1
            self.assertTrue(vote())
            peer = 0
            self.assertFalse(vote())
            peer = 1
            batch.has_grammar = True
            self.assertFalse(vote())
            batch.forward_mode.is_idle = lambda: True
            self.assertTrue(vote())
            peer = 2
            self.assertFalse(vote())

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_ar_dispatch(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from hcu_sglang.speculative_dfly import worker
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        owner = worker.DFlyWorkerV2.__new__(worker.DFlyWorkerV2)
        owner.device = "cuda"
        owner.state = DFlyRequestState(
            pool_size=3, hidden_size=2, num_layers=1, target_topk=2,
            dtype=torch.float32, device="cuda", adaptive_width=7,
        )
        owner.state.adaptive.remaining[1] = 1
        owner._topk_capture = torch.tensor([[[5, 8]]], dtype=torch.int32, device="cuda")
        owner._tp_sync = Mock()
        table = torch.arange(96, device="cuda", dtype=torch.int32).view(3, 32)
        owner.model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=table), hisparse_coordinator=None,
        )
        lengths = torch.tensor([7], device="cuda", dtype=torch.int32)
        seed = torch.tensor([42], device="cuda")
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, is_extend_in_batch=False,
            spec_info=worker.make_draft_input_v2(bonus_tokens=seed, new_seq_lens=lengths),
            return_logprob=False, has_grammar=False, sampling_info=None,
            req_pool_indices=torch.tensor([1], device="cuda"), seq_lens=lengths,
        )
        output = SimpleNamespace(
            hidden_states=torch.tensor([[3., 4.]], device="cuda"),
            next_token_logits=torch.tensor([[1., 7., 3.]], device="cuda"),
        )
        owner._target_worker = Mock()
        target = owner._target_worker.forward_batch_generation
        target.return_value = SimpleNamespace(logits_output=output)
        publish = Mock()
        parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))
        with patch.object(worker, "get_parallel", return_value=parallel):
            result = owner.forward_batch_generation(batch, publish)
            self.assertFalse(owner._adaptive_vote(batch))
        target.assert_called_once()
        step = target.call_args.args[0]
        self.assertTrue(step.forward_mode.is_decode())
        self.assertIsNone(step.spec_info)
        self.assertEqual(step.input_ids.tolist(), [42])
        self.assertEqual(step.out_cache_loc.tolist(), [39])
        self.assertEqual(batch.seq_lens.tolist(), [7])
        self.assertEqual(publish.call_args.args[0].tolist(), [8])
        self.assertEqual(result.speculative_output_stride, 1)
        self.assertEqual(result.next_draft_input.bonus_tokens.tolist(), [1])
        self.assertEqual(owner.state.hidden[1].tolist(), [3., 4.])
        self.assertEqual(owner.state.topk[:, 1].tolist(), [[5, 8]])

    def test_policy(self):
        self.check_policy("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_policy_graph(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.check_policy("cuda")

    def check_policy(self, device):
        state = DFlyRequestState(
            pool_size=5, hidden_size=2, num_layers=1, target_topk=2,
            dtype=torch.float32, device=device, adaptive_width=7,
        )
        policy = state.adaptive
        req = torch.tensor([3, 0, 2, 1], device=device)
        drafts = torch.full((4, 6), 99, device=device)
        zero = torch.zeros_like(req)
        graph = None
        if device == "cuda":
            policy.propose(req, drafts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = policy.propose(req, drafts)

        def propose():
            if graph is None:
                return policy.propose(req, drafts)
            graph.replay()
            return replay

        for i in range(3):
            self.assertTrue(torch.equal(propose(), drafts))
            seed = torch.tensor([4, i % 2, 10 + i, 21 + i], device=device)
            bonus = torch.tensor([4, (i + 1) % 2, 11 + i, 21 + (i + 1) % 3], device=device)
            policy.advance(req, torch.cat((seed[:, None], drafts), 1), zero, bonus)
        proposed = propose().clone()
        self.assertEqual(proposed.tolist(), [[4]*6, [0, 1]*3, [99]*6, [99]*6])
        self.assertEqual(policy.remaining[req].tolist(), [0, 0, 8, 8])
        self.assertFalse(bool(policy.remaining[req].all()))
        self.assertNotIn(99, policy.history[req].flatten().tolist())
        policy.advance(req[:2], torch.cat((bonus[:2, None], proposed[:2]), 1),
                       torch.tensor([0, 6], device=device), torch.tensor([8, 0], device=device))
        self.assertEqual(policy.remaining[req[:2]].tolist(), [8, 0])
        self.assertEqual(propose()[1].tolist(), [1, 0]*3)
        for i in range(8):
            policy.advance(req[2:], torch.tensor([[13 + i], [21 + (i + 3) % 3]], device=device),
                           zero[:2], torch.tensor([14 + i, 21 + (i + 4) % 3], device=device), ar=True)
            if i == 1:
                self.assertEqual(propose()[3].tolist(), [21, 22, 23]*2)
            self.assertEqual(policy.remaining[req[2]].item(), 7 - i)
        state.write(req_pool_indices=req, hidden=state.hidden[req], topk=state.topk[:, req])
        self.assertTrue(torch.equal(propose(), drafts))
        self.assertFalse(bool(policy.remaining.any()))
        self.assertTrue(bool((policy.history == -1).all()))


class DFlyRepeatFallback(unittest.TestCase):
    def make_state(self, device, enabled=True):
        return DFlyRequestState(
            pool_size=4, hidden_size=2, num_layers=1, target_topk=2,
            dtype=torch.float32, device=device, repeat_fallback=enabled,
        )

    def test_repeat_transition(self):
        self.assertIsNone(self.make_state("cpu", False).repeat_streak)
        self.check_transitions("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_repeat_graph(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.check_transitions("cuda")

    def check_transitions(self, device):
        from sglang.srt.speculative.dflash_utils import compute_dflash_correct_drafts_and_bonus

        state = self.make_state(device)
        req = torch.tensor([3, 1], device=device)
        seed = torch.tensor([[8], [4]], device=device)
        drafts = torch.tensor([[2, 3, 5], [9, 7, 6]], device=device)
        target = torch.tensor([[8, 8, 8, 8], [5, 6, 7, 8]], device=device)
        graph = None
        if device == "cuda":
            state.repeat_candidates(req, seed, drafts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = state.repeat_candidates(req, seed, drafts)

        def step():
            if graph is None:
                proposal = state.repeat_candidates(req, seed, drafts)
            else:
                graph.replay()
                proposal = captured
            candidates = torch.cat((seed, proposal), dim=1)
            correct, bonus = compute_dflash_correct_drafts_and_bonus(
                candidates=candidates, target_predict=target
            )
            result, lengths = commit_accept(candidates, correct, bonus)
            state.repeat_streak[req] = state.next_streak(req, candidates, correct, bonus)
            self.assertEqual(proposal[1].tolist(), [9, 7, 6])
            self.assertEqual(state.repeat_streak[1].item(), 0)
            return result[0, :lengths[0].item()].tolist()

        for _ in range(3):
            self.assertEqual(step(), [8])
        self.assertEqual(step(), [8, 8, 8, 8])
        target[0, 1] = 11
        self.assertEqual(step(), [8, 11])
        self.assertEqual(step(), [8])
        state.repeat_streak[3] = 3
        target[0, 0] = 12
        self.assertEqual(step(), [12])
        self.assertEqual(state.repeat_streak[3].item(), 0)
        state.repeat_streak[3] = 3
        state.write(req_pool_indices=req, hidden=state.hidden[req], topk=state.topk[:, req])
        self.assertEqual(state.repeat_streak.tolist(), [0, 0, 0, 0])


class DFlyContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hcu_sglang.compat.aiter import bootstrap_aiter_compat
        bootstrap_aiter_compat()
        from sglang.srt.plugins import load_plugins
        load_plugins()

    def test_resolution_and_aux_capture(self):
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import resolve_spec_aux_hidden_state_config
        args = prepare_server_args(["--model-path", str(MODEL_ROOT / "Hy4-flash-Channel-INT4-w4a8"), "--disable-cuda-graph", "--trust-remote-code", "--tp", "8", "--quantization", "slimquant_w4a8_marlin", "--attention-backend", "dsa", "--dsa-prefill-backend", "flashmla_sparse", "--dsa-decode-backend", "flashmla_kv", "--language-model-only", "--disable-prefill-cuda-graph", "--context-length", "8192", "--speculative-algorithm", "DFLY"])
        args.resolve_once()
        cfg = resolving_view(args)
        self.assertEqual(cfg.speculative_num_draft_tokens, 6)
        self.assertEqual(cfg.speculative_num_steps, 1)
        self.assertEqual(cfg.speculative_eagle_topk, 1)
        aux = resolve_spec_aux_hidden_state_config(server_args=args, model_config=None, spec_algorithm=SpeculativeAlgorithm.from_string("DFLY"), is_draft_worker=False)
        self.assertFalse(aux.dflash_use_aux_hidden_state)
        self.assertIsNone(aux.draft_kv_num_layers)
        ordinary = resolve_spec_aux_hidden_state_config(server_args=args, model_config=None, spec_algorithm=SpeculativeAlgorithm.NONE, is_draft_worker=False)
        self.assertFalse(ordinary.dflash_use_aux_hidden_state)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_logical_capture_request_order(self):
        import types
        from unittest.mock import patch
        from hcu_sglang.speculative_dfly.utils import DFlyLogicalTopkCapture
        output = torch.full((8, 3), -1, dtype=torch.int32, device="cuda")
        capture = DFlyLogicalTopkCapture(output)
        indices = torch.tensor([[0, -1, -1], [1, 0, -1], [0, -1, -1], [1, 0, -1], [2, 0, -1]], dtype=torch.int32, device="cuda")
        table = torch.tensor([[50, 51, 52], [70, 71, 72]], dtype=torch.int32, device="cuda")
        batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_target_verify=lambda: False, is_extend=lambda: True), extend_seq_lens=torch.tensor([2, 3], device="cuda"))
        backend = types.SimpleNamespace(forward_metadata=types.SimpleNamespace(page_table_1=table))
        with patch("sglang.srt.model_executor.forward_context.get_attn_backend", return_value=backend):
            capture.record(61, indices, batch)
        self.assertEqual(output[:2].tolist(), [[51, 50, -1], [72, 70, -1]])

    def test_normalized_greedy_request(self):
        import types
        from unittest.mock import patch
        from sglang.srt.sampling.sampling_params import SamplingParams
        from hcu_sglang.speculative_dfly import validate_request
        sampling = SamplingParams(temperature=0)
        self.assertEqual(sampling.top_k, 1)
        self.assertEqual(sampling.temperature, 1.0)
        req = types.SimpleNamespace(sampling_params=sampling, return_logprob=False, grammar=None)
        seen = []
        def original(request, overlap):
            seen.append(request)
            return None
        with patch("sglang.srt.runtime_context.get_spec", return_value=types.SimpleNamespace(speculative_algorithm="DFLY")):
            self.assertIsNone(validate_request(original, req, True))
            req.sampling_params = SamplingParams(temperature=0.9)
            with patch("sglang.srt.speculative.dflash_utils.is_dflash_sampling_verify_available", return_value=True):
                self.assertIsNone(validate_request(original, req, True))
            with patch("sglang.srt.speculative.dflash_utils.is_dflash_sampling_verify_available", return_value=False):
                self.assertIn("unavailable", validate_request(original, req, True))
            req.grammar = object()
            self.assertIn("grammar", validate_request(original, req, True))
        self.assertEqual(seen, [req, req])

    def test_public_dispatch(self):
        register_hooks()
        algo = SpeculativeAlgorithm.from_string("DFLY")
        self.assertTrue(algo.is_dflash_family())
        self.assertFalse(algo.need_topk())
        self.assertFalse(algo.carries_draft_hidden_states())
        self.assertEqual(algo.get_num_tokens_per_req_for_target_verify(7, False), 7)

    def test_checkpoint_declared_quantization(self):
        import json
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from hcu_sglang.layers.quantization.slimquant_w4a8 import SlimQuantW4A8Int8LinearMethod
        from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import SlimQuantW4A8Int8MarlinConfig
        layer = LinearBase.__new__(LinearBase)
        torch.nn.Module.__init__(layer)
        for model, formal in (("Hy4-flash-Channel-INT4-w4a8", False), ("Hy4-Channel-INT4-w4a8", True)):
            raw = json.loads((MODEL_ROOT / model / "config.json").read_text())
            quant = dict(raw.get("quantization_config") or raw["text_config"]["quantization_config"])
            quant["hf_config"] = {"architectures": ["HYV4ForCausalLM"]}
            config = SlimQuantW4A8Int8MarlinConfig.from_config(quant)
            for suffix, quantized in (("0.self_attn.q_b_proj", True), ("0.self_attn.kv_b_proj", formal), ("0.self_attn.fused_qkv_a_proj_with_mqa", formal), ("0.mlp.gate_up_proj", True), ("hidden_correction.gate_up_proj", formal), ("mtp_fusion.eh_proj", False)):
                with self.subTest(model=model, suffix=suffix):
                    method = config.get_quant_method(layer, "model.dfly_layers." + suffix)
                    self.assertIsInstance(method, SlimQuantW4A8Int8LinearMethod if quantized else UnquantizedLinearMethod)

    def test_native_int8_loader_retains_codes_and_scales(self):
        from types import SimpleNamespace
        from hcu_sglang.speculative_dfly.model import HYV4FlashDFly
        from hcu_sglang.layers.quantization.slimquant_w4a8 import SlimQuantW4A8Int8LinearMethod
        from sglang.srt.model_loader.weight_utils import default_weight_loader
        model = HYV4FlashDFly.__new__(HYV4FlashDFly)
        torch.nn.Module.__init__(model)
        model.quant_config = SimpleNamespace(checkpoint_format="hy4_compressed_tensors_w4a8")
        model.is_formal = False
        model.layers = torch.nn.ModuleList()
        model.norm = torch.nn.LayerNorm(2, bias=False, dtype=torch.bfloat16)
        model.x = torch.nn.Module()
        method = SlimQuantW4A8Int8LinearMethod(None)
        method.create_weights(model.x, 256, [128], 256, 128, torch.bfloat16, weight_loader=default_weight_loader)
        codes = torch.randint(-127, 128, (128, 256), dtype=torch.int8)
        scales = torch.linspace(.0001, .0077, 128).view(-1, 1)
        model.load_weights([("norm.weight", torch.ones(2, dtype=torch.bfloat16)), ("x.weight_scale", scales), ("x.weight", codes)])
        self.assertEqual(model.x.weight.dtype, torch.int8)
        self.assertEqual(model.x.weight_scale.dtype, torch.float32)
        torch.testing.assert_close(model.x.weight, codes, rtol=0, atol=0)
        torch.testing.assert_close(model.x.weight_scale, scales, rtol=0, atol=0)

    def test_formal_absorbed_kv_keeps_int8_parameter(self):
        from types import SimpleNamespace
        from hcu_sglang.speculative_dfly.model import _split_kv_b_proj
        codes = torch.tensor([[1, -2], [3, -4], [5, 6], [-7, 8]], dtype=torch.int8)
        scales = torch.tensor([[.0031], [.0073], [.0117], [.0179]], dtype=torch.float32)
        attn = SimpleNamespace(kv_b_proj=SimpleNamespace(weight=codes, weight_scale=scales), qk_nope_head_dim=1, v_head_dim=1)
        with self.assertRaisesRegex(ValueError, "must be bf16"):
            _split_kv_b_proj(attn)
        _split_kv_b_proj(attn, True)
        expected = (codes.to(torch.bfloat16) * scales.to(torch.bfloat16)).view(2, 2, 2)
        torch.testing.assert_close(attn.w_kc, expected[:, :1], rtol=0, atol=0)
        torch.testing.assert_close(attn.w_vc, expected[:, 1:].transpose(1, 2), rtol=0, atol=0)
        self.assertIs(attn.kv_b_proj.weight, codes)
        self.assertIs(attn.kv_b_proj.weight_scale, scales)

    @unittest.skipUnless(torch.cuda.is_available(), "requires HCU")
    def test_community_greedy_mm_and_graph(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from hcu_sglang.speculative_dfly.model import HYV4FlashDFly
        weight = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        hidden = torch.randn(6, 256, device="cuda", dtype=torch.bfloat16)
        model = SimpleNamespace(lm_head=SimpleNamespace(weight=weight, shard_indices=SimpleNamespace(num_org_elements=128, org_vocab_start_index=0)))
        parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))
        with patch("hcu_sglang.speculative_dfly.model.get_parallel", return_value=parallel):
            HYV4FlashDFly._greedy(model, hidden)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = HYV4FlashDFly._greedy(model, hidden)
            for _ in range(2):
                hidden.copy_(torch.randn_like(hidden))
                graph.replay()
                torch.testing.assert_close(actual, (hidden.float() @ weight.float().T).argmax(-1))

    def test_accept_boundary(self):
        candidates = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])
        out, lengths = commit_accept(candidates, torch.tensor([0, 2, 3]), torch.tensor([99, 98, 97]))
        self.assertEqual(lengths.tolist(), [1, 3, 4])
        self.assertEqual([row[:n].tolist() for row, n in zip(out, lengths)], [[99], [21, 22, 98], [31, 32, 33, 97]])

    @unittest.skipUnless(torch.cuda.is_available(), "requires HCU")
    def test_sparse_history_and_request_reuse(self):
        device = "cuda"
        state = DFlyRequestState(pool_size=4, hidden_size=2, num_layers=2, target_topk=8, dtype=torch.bfloat16, device=device)
        topk = torch.tensor([[[5, -1, 7, -1, -1, -1, -1, -1]], [[9, -1, 11, -1, -1, -1, -1, -1]]], dtype=torch.int32, device=device)
        req = torch.tensor([2], device=device)
        state.write(req_pool_indices=req, hidden=torch.ones((1, 2), device=device, dtype=torch.bfloat16), topk=topk)
        out = torch.full((2, 3, 128), 666, dtype=torch.int32, device=device)
        counts = torch.zeros(3, dtype=torch.int32, device=device)
        slots = torch.tensor([[40, 41, 42]], device=device)
        build_draft_topk(state_topk=state.topk, req_pool_indices=req, verify_slots=slots, out_rows=out, out_counts=counts)
        self.assertEqual(counts.tolist(), [3, 4, 5])
        for layer, history in enumerate(([5, 7], [9, 11])):
            for step in range(3):
                self.assertEqual(out[layer, step, :step+3].tolist(), history + [40, 41, 42][:step+1])
                self.assertTrue(bool((out[layer, step, step+3:] == -1).all()))
        state.write(req_pool_indices=req, hidden=torch.zeros((1, 2), device=device, dtype=torch.bfloat16), topk=torch.full_like(topk, -1))
        build_draft_topk(state_topk=state.topk, req_pool_indices=req, verify_slots=slots, out_rows=out, out_counts=counts)
        self.assertEqual(counts.tolist(), [1, 2, 3])
        self.assertEqual(out[0, 0, :3].tolist(), [40, -1, -1])


if __name__ == "__main__":
    unittest.main()
