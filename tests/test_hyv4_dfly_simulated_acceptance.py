import ast
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from test_hyv4_dp_dfly import extract

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "dfly_simulation_test_target",
    ROOT / "hcu_sglang/speculative_dfly/simulated_acceptance.py",
)
TARGET = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TARGET)


def actual_sampler():
    root = os.environ.get("SGLANG_TEST_UPSTREAM_ROOT")
    source = Path(root) / "sglang/srt/speculative/spec_utils.py" if root else None
    if source is None or not source.exists():
        import sglang.srt.speculative.spec_utils as native
        return native.sample_simulated_acc_len
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "sample_simulated_acc_len")
    scope = dict(torch=torch)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    return scope["sample_simulated_acc_len"]


class SimulationTests(unittest.TestCase):
    def configure(self, mode="decode", backend="fake", length=3.3,
                  method="match-expected", token="fixed"):
        module = types.ModuleType("sglang.srt.environ")
        module.envs = NS(
            SGLANG_SIMULATE_ACC_LEN=NS(get=lambda: length),
            SGLANG_SIMULATE_ACC_METHOD=NS(get=lambda: method),
            SGLANG_SIMULATE_ACC_TOKEN_MODE=NS(get=lambda: token),
        )
        with patch.dict(sys.modules, {module.__name__: module}):
            return TARGET.resolve_simulation(NS(
                disaggregation_mode=mode, disaggregation_transfer_backend=backend))

    def invoke(self, length, token="real-draft-token", sync=None):
        module = types.ModuleType("sglang.srt.speculative.spec_utils")
        module.sample_simulated_acc_len = actual_sampler()
        candidates = torch.arange(28).view(4, 7)
        target = torch.arange(28).view(4, 7) + 50
        logits = torch.full((28, 100), -1.)
        logits.scatter_(1, target.reshape(-1, 1), 1.)
        with patch.dict(sys.modules, {module.__name__: module}):
            correct, bonus = TARGET.simulated_accept(
                candidates, logits, (length, "match-expected", token),
                sync or (lambda value: None))
        return candidates, target, correct, bonus

    def test_fake_only_and_disabled_modes(self):
        self.assertEqual(self.configure(), (3.3, "match-expected", "fixed"))
        for kwargs in (dict(mode="null"), dict(backend="mooncake"),
                       dict(mode="prefill"), dict(length=-1), dict(length=0)):
            self.assertIsNone(self.configure(**kwargs))

    def test_invalid_settings(self):
        for kwargs in (dict(length=float("nan")), dict(length=float("inf")),
                       dict(method="unknown"), dict(token="unknown")):
            with self.assertRaises(ValueError):
                self.configure(**kwargs)

    def test_bounds_bonus_and_commit(self):
        for length, expected in ((0.5, 1), (1., 1), (4., 4), (7., 7), (20., 7)):
            candidates, target, correct, bonus = self.invoke(length)
            self.assertEqual(correct.tolist(), [expected - 1] * 4)
            self.assertEqual(bonus.tolist(), target[:, expected - 1].tolist())
            tree = ast.parse((ROOT / "hcu_sglang/speculative_dfly/utils.py").read_text())
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "commit_accept")
            scope = dict(torch=torch)
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<commit>", "exec"), scope)
            tokens, commits = scope["commit_accept"](candidates, correct, bonus)
            self.assertEqual(commits.tolist(), [expected] * 4)
            self.assertEqual(tokens[:, expected - 1].tolist(), bonus.tolist())
            if expected > 1:
                torch.testing.assert_close(tokens[:, :expected - 1],
                                           candidates[:, 1:expected])

    def test_tp_sync_precedes_bonus_selection(self):
        calls = []
        def sync(value):
            calls.append(value.dtype)
            if value.dtype == torch.int32:
                value.fill_(5)
        _, target, correct, bonus = self.invoke(2., sync=sync)
        self.assertEqual(correct.tolist(), [5] * 4)
        self.assertEqual(bonus.tolist(), target[:, 5].tolist())
        self.assertEqual(calls, [torch.int32, torch.int64])

    def test_fixed_tokens(self):
        _, _, correct, bonus = self.invoke(4., "fixed")
        self.assertEqual(correct.tolist(), [3] * 4)
        self.assertEqual(bonus.tolist(), [100] * 4)

    def test_fractional_expected_length(self):
        torch.manual_seed(123)
        sample = actual_sampler()
        lengths = [sample(3.3, "match-expected", 7) for _ in range(3000)]
        self.assertEqual(set(lengths), {3, 4})
        self.assertAlmostEqual(sum(lengths) / len(lengths), 3.3, delta=0.04)
        lengths = [sample(4.6, "match-expected", 7) for _ in range(3000)]
        self.assertEqual(set(lengths), {4, 5})
        acceptance = (sum(lengths) / len(lengths) - 1) / 6
        self.assertAlmostEqual(acceptance, 0.60, delta=0.01)
        for length, rate in ((5.5, 0.75), (5.6, (3.3 - 1) / 3)):
            lengths = [sample(length, "match-expected", 7) for _ in range(3000)]
            self.assertEqual(set(lengths), {5, 6})
            self.assertAlmostEqual(
                (sum(lengths) / len(lengths) - 1) / 6, rate, delta=0.01
            )

    def test_worker_uses_simulated_boundary_for_state_and_next_length(self):
        for mode in ("fixed", "real-draft-token"):
            captured = []
            candidates = torch.arange(14).view(2, 7)
            hidden = torch.zeros(14, 3)
            batch = NS(
                spec_info=object(), seq_lens=NS(record_stream=lambda _: None),
                return_logprob=False, seqs=2)
            class Lenses:
                def __len__(self): return 2
                def record_stream(self, stream): pass
                @property
                def dtype(self): return torch.int64
                def __add__(self, value): return torch.tensor([10, 20]) + value
            batch.seq_lens = Lenses()
            obj = NS(
                model_runner=NS(hisparse_coordinator=None, dfly_seed_phase_enabled=False),
                block_size=7, device="cpu", _simulate_acceptance=(4., "match-expected", mode),
                _prepare_verify=lambda *args: object(),
                target_worker=NS(forward_batch_generation=lambda **kwargs: NS(
                    logits_output=NS(next_token_logits=None, hidden_states=hidden),
                    can_run_cuda_graph=True, routed_experts_output=None, indexer_topk_output=None)),
                dfly=NS(candidates_out=candidates),
                _accept=lambda *args: (torch.tensor([3, 3], dtype=torch.int32), torch.tensor([90, 91])),
                _commit_state=lambda batch, states, rows: captured.append(rows.clone()))
            tree = ast.parse((ROOT / "hcu_sglang/speculative_dfly/utils.py").read_text())
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "commit_accept")
            scope = dict(torch=torch)
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<commit>", "exec"), scope)
            fn = extract("hcu_sglang/speculative_dfly/worker.py", "DFlyWorkerV2",
                         "_forward_decode", dict(
                             torch=torch, DFlashDraftInputV2=object,
                             commit_accept=scope["commit_accept"],
                             make_draft_input_v2=lambda **kw: NS(**kw),
                             GenerationBatchResult=lambda **kw: NS(**kw)))
            with patch.object(torch.cuda, "current_stream", return_value=None):
                result = fn(obj, batch, None)
            self.assertEqual(captured[0].tolist(), [3, 10])
            self.assertEqual(result.new_seq_lens.tolist(), [14, 24])
            self.assertEqual(result.accept_lens.tolist(), [4, 4])
            if mode == "fixed":
                self.assertEqual(result.next_token_ids.tolist(), [100] * 14)
            else:
                self.assertEqual(result.next_token_ids.view(2, 7)[:, 3].tolist(), [90, 91])


if __name__ == "__main__":
    unittest.main()
