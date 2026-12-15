import ast
import runpy
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from test_hyv4_dp_dfly import extract

ROOT = Path(__file__).resolve().parents[1]


def load_function(name, scope):
    path = ROOT / "hcu_sglang/speculative_dfly/__init__.py"
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


class GraphPhaseTests(unittest.TestCase):
    def vote(self, *, algorithm="DFLY", disagg="decode",
             ready=True, idle=False, absent=False, disabled=False):
        class Draft:
            pass
        state = NS(speculative_algorithm=algorithm, disaggregation_mode=disagg)
        modules = {}
        for name, attrs in {
            "sglang.srt.runtime_context": dict(get_spec=lambda: state, get_disagg=lambda: state),
            "sglang.srt.speculative.dflash_info_v2": dict(DFlashDraftInputV2=Draft),
        }.items():
            mod = types.ModuleType(name)
            mod.__dict__.update(attrs)
            modules[name] = mod
        batch = None if absent else NS(
            spec_info=Draft() if ready else None,
            forward_mode=NS(is_idle=lambda: idle),
        )
        calls = []
        def original(**kwargs):
            calls.append(kwargs)
            return not kwargs["disable_cuda_graph"]
        with patch.dict(sys.modules, modules):
            result = load_function("local_decode_graph_vote", {})(
                original, local_batch=batch, disable_cuda_graph=disabled)
        return result, calls

    def test_pd_seed_vetoes_global_graph_vote(self):
        votes = [self.vote(ready=False)[0], self.vote()[0], self.vote(idle=True)[0]]
        self.assertFalse(min(votes))
        self.assertEqual(self.vote(ready=False)[1], [])

    def test_ready_idle_and_absent_preserve_native_vote(self):
        for kwargs in ({}, {"idle": True, "ready": False}, {"absent": True}):
            with self.subTest(kwargs=kwargs):
                self.assertTrue(self.vote(**kwargs)[0])
                result, calls = self.vote(disabled=True, **kwargs)
                self.assertFalse(result)
                self.assertEqual(len(calls), 1)

    def test_disabled_graph_and_other_algorithms_delegate(self):
        for kwargs in ({"disabled": True}, {"algorithm": "EAGLE"}, {"disagg": "null"}):
            result, calls = self.vote(ready=False, **kwargs)
            self.assertEqual(result, not kwargs.get("disabled", False))
            self.assertEqual(len(calls), 1)


class GlobalGraphVoteTests(unittest.TestCase):
    def run_vote(self, remote, **overrides):
        tree = ast.parse((ROOT / "hcu_sglang/prefill_graph_sync.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "synchronize_dfly_graph_votes")
        calls = []
        def reduce(votes, op, group):
            calls.append((op, group))
            votes.copy_(torch.minimum(votes, torch.tensor(remote, dtype=torch.int32)))
        native = NS(torch=NS(tensor=torch.tensor, int32=torch.int32,
                            distributed=NS(all_reduce=reduce, ReduceOp=NS(MIN="min"))))
        scope = {"N": native}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<votes>", "exec"), scope)
        runtime = types.ModuleType("sglang.srt.runtime_context")
        algorithm = overrides.pop("algorithm", "DFLY")
        runtime.get_spec = lambda: NS(speculative_algorithm=algorithm)
        args = dict(skip_all_gather=True, num_dp_ranks=8, disable_cuda_graph=False,
                    can_run_decode_cuda_graph=True, can_run_draft_cuda_graph=True,
                    cpu_group="cpu")
        args.update(overrides)
        with patch.dict(sys.modules, {runtime.__name__: runtime}):
            return scope["synchronize_dfly_graph_votes"](**args), calls

    def test_any_remote_seed_vetoes_graph(self):
        for remote in ((0, 1), (1, 0), (0, 0), (1, 1)):
            result, calls = self.run_vote(remote)
            self.assertEqual(result, tuple(map(bool, remote)))
            self.assertEqual(calls, [("min", "cpu")])

    def test_local_veto_is_preserved(self):
        result, _ = self.run_vote((1, 1), can_run_decode_cuda_graph=False)
        self.assertEqual(result, (False, True))

    def test_unaffected_modes_do_not_collect(self):
        for overrides in (dict(skip_all_gather=False), dict(num_dp_ranks=1),
                          dict(disable_cuda_graph=True), dict(algorithm="EAGLE")):
            result, calls = self.run_vote((0, 0), **overrides)
            self.assertEqual(result, (True, True))
            self.assertEqual(calls, [])


class VerifyMetadataTests(unittest.TestCase):
    def test_pd_first_decode_is_eager_before_target_dispatch(self):
        batch = NS(input_ids=torch.tensor([11]), can_run_decode_cuda_graph=True,
                   seq_lens=torch.tensor([10]), req_pool_indices=torch.tensor([2]),
                   reqs=[object()], batch_size=lambda: 1)
        seen = []
        def target(incoming, **kwargs):
            self.assertFalse(incoming.can_run_decode_cuda_graph)
            return NS(logits_output=NS(hidden_states=torch.ones(1, 3)),
                      next_token_ids=torch.tensor([12]))
        obj = NS(device="cpu", target_worker=NS(forward_batch_generation=target),
                 model_runner=NS(hisparse_coordinator=None), seed_graph=None,
                 state=NS(write=lambda **kwargs: seen.append(kwargs)),
                 _topk_capture=torch.ones(1, 1, 2))
        scope = dict(torch=torch, CaptureHiddenMode=NS(LAST="last"),
                     make_draft_input_v2=lambda **kwargs: NS(**kwargs))
        result = extract("hcu_sglang/speculative_dfly/worker.py", "DFlyWorkerV2", "_forward_pd_first_decode", scope)(obj, batch, None)
        self.assertEqual(len(seen), 1)
        self.assertEqual(result.speculative_output_stride, 1)
        self.assertEqual(result.accept_lens.tolist(), [1])
        self.assertEqual(result.new_seq_lens.tolist(), [10])

    def test_verify_defers_graph_loading_and_restores_cpu_lengths(self):
        for fail in (False, True):
            for cpu_lengths in (None, torch.tensor([10, 20])):
                with self.subTest(fail=fail, cpu_lengths=cpu_lengths):
                    original_sum = 30
                    batch = NS(seq_lens=torch.tensor([10, 20]), seq_lens_cpu=cpu_lengths,
                               seq_lens_sum=original_sum, req_pool_indices=torch.tensor([4, 9]))
                    draft = NS(bonus_tokens=torch.tensor([11, 22]),
                               nxt_kv_lens_cpu=torch.tensor([17, 27]), nxt_kv_lens_sum=44)
                    seen = []
                    output = object()
                    class Verify:
                        def __init__(self, **kwargs):
                            seen.append(kwargs)
                            self.__dict__.update(kwargs, kv_loc_plan=None, kv_loc_cols=None)
                        def prepare_for_verify(self, incoming, target):
                            raise AssertionError("graph inputs were loaded before replay")
                    def init_new(incoming, runner, **kwargs):
                        self.assertEqual(incoming.seq_lens_cpu.tolist(), [17, 27])
                        self.assertEqual(incoming.seq_lens_sum, 44)
                        if fail:
                            raise RuntimeError("initialization failed")
                        return output
                    obj = NS(block_size=7, device="cpu", dfly_config=NS(mask_token_id=0),
                             _block_offsets=torch.arange(7), target_worker=NS(model_runner=NS(decode_cuda_graph_runner=object())),
                             model_runner=NS(hisparse_coordinator=None, req_to_token_pool=NS(req_to_token=None)))
                    scope = dict(torch=torch, DFlashVerifyInput=Verify,
                                 CaptureHiddenMode=NS(FULL="full"),
                                 ForwardBatch=NS(init_new=init_new),
                                 assign_extend_cache_locs_func=lambda **kw: torch.arange(14))
                    fn = extract("hcu_sglang/speculative_dfly/worker.py", "DFlyWorkerV2", "_prepare_verify", scope)
                    modules = {}
                    for name, attrs in {
                        "sglang.srt.model_executor.forward_batch_info": dict(ForwardMode=NS(TARGET_VERIFY="verify")),
                        "sglang.srt.speculative.spec_utils": dict(prepare_mamba_track_for_verify=lambda _: None),
                    }.items():
                        module = types.ModuleType(name)
                        module.__dict__.update(attrs)
                        modules[name] = module
                    with patch.dict(sys.modules, modules):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                                fn(obj, batch, draft)
                        else:
                            self.assertIs(fn(obj, batch, draft), output)
                    self.assertIs(batch.seq_lens_cpu, cpu_lengths)
                    self.assertEqual(batch.seq_lens_sum, original_sum)
                    self.assertEqual(seen[0]["draft_token"].view(2, 7)[:, 0].tolist(), [11, 22])
                    self.assertEqual(seen[0]["positions"].tolist(), list(range(10, 17)) + list(range(20, 27)))

    def test_eager_defers_metadata_and_restores_cpu_lengths(self):
        for fail in (False, True):
            lengths = torch.tensor([10, 20])
            batch = NS(seq_lens=lengths, seq_lens_cpu=lengths, seq_lens_sum=30,
                       req_pool_indices=torch.tensor([4, 9]))
            calls = []
            output = object()
            def init_new(incoming, runner, **kwargs):
                calls.append("init_new")
                self.assertEqual(incoming.seq_lens_cpu.tolist(), [17, 27])
                if fail:
                    raise RuntimeError("init failed")
                return output
            modules = {}
            for name, attrs in {
                "sglang.srt.model_executor.forward_batch_info": dict(ForwardMode=NS(TARGET_VERIFY="verify")),
                "sglang.srt.speculative.spec_utils": dict(prepare_mamba_track_for_verify=lambda batch: calls.append("mamba")),
            }.items():
                mod = types.ModuleType(name)
                mod.__dict__.update(attrs)
                modules[name] = mod
            runner = NS(hisparse_coordinator=None, decode_cuda_graph_runner=None, req_to_token_pool=NS(req_to_token=None))
            obj = NS(block_size=7, device="cpu", dfly_config=NS(mask_token_id=0),
                     _block_offsets=torch.arange(7), model_runner=runner,
                     target_worker=NS(model_runner=runner))
            def verify(**kwargs):
                return NS(**kwargs, kv_loc_plan=None, kv_loc_cols=None)
            scope = dict(torch=torch, DFlashVerifyInput=verify,
                         CaptureHiddenMode=NS(FULL="full"),
                         ForwardBatch=NS(init_new=init_new),
                         assign_extend_cache_locs_func=lambda **kwargs: torch.arange(14))
            fn = extract("hcu_sglang/speculative_dfly/worker.py", "DFlyWorkerV2", "_prepare_verify", scope)
            with patch.dict(sys.modules, modules):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "init failed"):
                        fn(obj, batch, NS(bonus_tokens=torch.tensor([11, 22])))
                else:
                    self.assertIs(fn(obj, batch, NS(bonus_tokens=torch.tensor([11, 22]))), output)
            self.assertEqual(calls, ["mamba", "init_new"])
            self.assertIs(batch.seq_lens_cpu, lengths)
            self.assertEqual(batch.seq_lens_sum, 30)

    def test_idle_preserves_global_graph_decision(self):
        for allowed in (False, True):
            calls = []
            class Verify:
                def __init__(self, **kwargs):
                    self.forward = NS(can_run_decode_cuda_graph=allowed)
                def prepare_for_verify(self, batch, target):
                    return self.forward, allowed
            obj = NS(device="cpu", block_size=7,
                     model_runner=NS(hisparse_coordinator=None),
                     _target_worker=NS(forward_batch_generation=lambda **kw: calls.append(kw)))
            scope = dict(torch=torch,
                         get_parallel=lambda: NS(attn_dp_enabled=True), DFlashVerifyInput=Verify,
                         CaptureHiddenMode=NS(FULL="full"), GenerationBatchResult=lambda **kw: NS(**kw),
                         make_draft_input_v2=lambda **kw: NS(**kw))
            result = extract("hcu_sglang/speculative_dfly/worker.py", "DFlyWorkerV2", "_forward_idle", scope)(obj, object(), None)
            self.assertEqual(calls[0]["forward_batch"].can_run_decode_cuda_graph, allowed)
            self.assertEqual(result.accept_lens.numel(), 0)


class GraphConfigTests(unittest.TestCase):
    def test_graph_requires_dp8_but_allows_skip_all_gather(self):
        for dp, skip in ((1, False), (8, False), (8, True)):
            cfg = NS(
                disable_cuda_graph=False, enable_hisparse=False, enable_dp_attention=True, attn_dp_size=dp,
                pp_size=1, attn_cp_size=1, dcp_size=1, model_path="test",
                trust_remote_code=False, revision=None, disaggregation_mode="decode",
                enable_lora=False, kv_cache_dtype="fp8_e4m3", dtype="bfloat16",
                disable_prefill_cuda_graph=True, speculative_draft_model_path=None,
                speculative_draft_attention_backend=None, speculative_num_steps=1,
                speculative_eagle_topk=1, speculative_num_draft_tokens=7,
            )
            modules = {}
            for name, attrs in {
                "sglang.srt.arg_groups.overrides": dict(resolving_view=lambda args: args),
                "sglang.srt.utils.hf_transformers_utils": dict(
                    get_config=lambda *args, **kw: NS(architectures=["HYV4VLForConditionalGeneration"])),
                "hcu_sglang.models.hyv4_dp": dict(validate_profile=lambda *args, **kw: None),
                "sglang.srt.environ": dict(envs=NS(
                    SGLANG_SCHEDULER_SKIP_ALL_GATHER=NS(get=lambda: skip))),
            }.items():
                mod = types.ModuleType(name)
                mod.__dict__.update(attrs)
                modules[name] = mod
            fn = extract("hcu_sglang/speculative_dfly/__init__.py",
                         "DFlyAlgorithm", "handle_server_args", {})
            with patch.dict(sys.modules, modules):
                if dp == 1:
                    with self.assertRaisesRegex(ValueError, "attention DP8"):
                        fn(object(), cfg)
                else:
                    fn(object(), cfg)
                    self.assertFalse(cfg.enable_mixed_chunk)

    def test_native_switch_controls_formal_and_flash_graph(self):
        cfg = NS(max_running_requests=16, attn_dp_size=8, tp_size=8, ep_size=8,
                 dp_size=1, moe_dense_tp_size=1, moe_a2a_backend="deepep",
                 attn_cp_size=1, dcp_size=1, pp_size=1, enable_prefill_cp=False,
                 speculative_algorithm="DFLY", disaggregation_mode="decode",
                 language_model_only=True, enable_dsa_cache_layer_split=False,
                 deepep_mode="normal", enable_dp_lm_head=True, kv_cache_dtype="bfloat16",
                 dtype="bfloat16", disable_cuda_graph=False, disable_prefill_cuda_graph=True)
        validate = runpy.run_path(str(ROOT / "hcu_sglang/models/hyv4_dp.py"))["validate_profile"]
        validate(cfg)
        validate(cfg, flash=True)
        cfg.disable_cuda_graph = True
        validate(cfg)
        validate(cfg, flash=True)
        cfg.disable_prefill_cuda_graph = False
        with self.assertRaises(ValueError):
            validate(cfg)



if __name__ == "__main__":
    unittest.main()
