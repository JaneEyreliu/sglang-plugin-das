import __future__
import ast
import importlib.util
import logging
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SGLANG = Path(os.environ.get("SGLANG_SOURCE_ROOT", ROOT.parent / "sglang/python"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_functions(path, names, scope):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
    return scope


class Hy4MegaMoECompatTests(unittest.TestCase):
    def setUp(self):
        if not (SGLANG / "sglang/srt/arg_groups/mega_moe_hook.py").is_file():
            self.skipTest("Set SGLANG_SOURCE_ROOT to the pinned SGLang python directory")
        modules = {name: ModuleType(name) for name in (
            "sglang", "sglang.srt", "sglang.srt.arg_groups", "sglang.srt.layers",
            "sglang.srt.layers.cp", "hcu_sglang", "hcu_sglang.utils",
            "hcu_sglang.models", "hcu_sglang.models.hyv4_formal", "lightop", "megamoe",
        )}
        self.modules = patch.dict(sys.modules, modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.environment = patch.dict(os.environ, {
            "SGLANG_HCU_MEGA_MOE_RUNTIME": "megamoe",
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK": "32768",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.hcu = True
        detection = ModuleType("hcu_sglang.utils.detection")
        detection.is_hcu = lambda: self.hcu
        sys.modules[detection.__name__] = detection
        self.env_module = load_module("sglang.srt.environ", SGLANG / "sglang/srt/environ.py")
        load_module("hcu_sglang.environ", ROOT / "hcu_sglang/environ.py").register_envs()
        self.envs = self.env_module.envs
        self.hooks = load_module("sglang.srt.arg_groups.resolution_hooks",
                                 SGLANG / "sglang/srt/arg_groups/resolution_hooks.py")
        self.upstream = ModuleType("sglang.srt.arg_groups.mega_moe_hook")
        self.upstream.__dict__.update(
            logger=logging.getLogger(__name__),
            resolving_view=lambda args: args._resolved(),
            get_platform=lambda: SimpleNamespace(is_cuda=True, is_sm90=False,
                                                 is_sm100=False, is_hip=False),
            declare_resolution=lambda args, source, **values: vars(args.cfg).update(values),
        )
        load_functions(SGLANG / "sglang/srt/arg_groups/mega_moe_hook.py",
                       {"handle_mega_moe", "check_mega_moe_compat", "handle_moe_runner_backend_alias"},
                       self.upstream.__dict__)
        sys.modules[self.upstream.__name__] = self.upstream
        self.wrapper_scope = load_functions(ROOT / "hcu_sglang/server_args_hooks.py",
            {"_resolving_view", "_mega_moe_resolution"},
            {"is_hcu": detection.is_hcu, "logger": logging.getLogger(__name__)})
        self.wrapper = self.wrapper_scope.get("_mega_moe_resolution")
        if self.wrapper is not None:
            self.hooks.register_resolution_hook("handle_mega_moe")(self.wrapper)

    def args(self, **changes):
        values = dict(moe_a2a_backend="megamoe", moe_runner_backend="auto",
                      enable_two_batch_overlap=False, enable_single_batch_overlap=False)
        values.update(changes)
        cfg = SimpleNamespace(**values)
        return SimpleNamespace(cfg=cfg, _resolved=lambda: cfg)

    def profile(self, **changes):
        values = dict(cp_strategy="interleave", tp_size=8, attn_cp_size=8, ep_size=8,
                      moe_dense_tp_size=1, moe_a2a_backend="megamoe", attn_dp_size=1,
                      dp_size=1, pp_size=1, dcp_size=1, speculative_algorithm=None,
                      disaggregation_mode="prefill", quantization="slimquant_w4a8_marlin")
        values.update(changes)
        return SimpleNamespace(**values)

    def cp_policy(self):
        module = ModuleType("sglang.srt.layers.cp.interleave")
        module.pad_local_rows = lambda value, metadata, dim: value
        sys.modules[module.__name__] = module
        return load_module("hcu_sglang.models.hyv4_formal.cp",
                           ROOT / "hcu_sglang/models/hyv4_formal/cp.py")

    def test_unpatched_platform_guard_reproduces_reported_error(self):
        with self.assertRaisesRegex(ValueError, "needs a CUDA SM90"):
            self.upstream.handle_mega_moe(self.args())

    def test_named_hook_accepts_explicit_backend_and_runner_alias(self):
        for changes in ({}, {"moe_a2a_backend": "none", "moe_runner_backend": "megamoe"}):
            with self.subTest(changes=changes):
                args = self.args(**changes)
                self.hooks.run_hook(self.upstream.handle_mega_moe, args)
                self.assertEqual(args.cfg.moe_a2a_backend, "megamoe")
                self.assertEqual(args.cfg.moe_runner_backend, "auto")

    def test_registration_contains_named_resolution_hook(self):
        tree = ast.parse((ROOT / "hcu_sglang/server_args_hooks.py").read_text(encoding="utf-8"))
        register = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "register")
        pairs = [node for node in ast.walk(register) if isinstance(node, ast.Tuple)
                 and len(node.elts) == 2 and isinstance(node.elts[0], ast.Constant)
                 and node.elts[0].value == "handle_mega_moe"]
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].elts[1].id, "_mega_moe_resolution")

    def test_overlap_rejections_remain(self):
        for option in ("enable_two_batch_overlap", "enable_single_batch_overlap"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "no two-batch"):
                self.hooks.run_hook(self.upstream.handle_mega_moe, self.args(**{option: True}))

    def test_fallback_preserves_previous_wrapper_and_result(self):
        self.assertIsNotNone(self.wrapper)
        for hcu, runtime, backend in ((False, "megamoe", "megamoe"),
                                      (True, "deep_gemm", "megamoe"),
                                      (True, "megamoe", "deepep")):
            with self.subTest(hcu=hcu, runtime=runtime, backend=backend):
                self.hcu = hcu
                os.environ["SGLANG_HCU_MEGA_MOE_RUNTIME"] = runtime
                args = self.args(moe_a2a_backend=backend)
                marker = object()
                previous = Mock(return_value=marker)
                self.assertIs(self.wrapper(args, previous), marker)
                previous.assert_called_once_with(args)

    def test_formal_cp_accepts_megamoe_and_preserves_deepep(self):
        policy = self.cp_policy()
        policy.validate_profile(self.profile())
        os.environ["SGLANG_HCU_MEGA_MOE_RUNTIME"] = "deep_gemm"
        policy.validate_profile(self.profile(moe_a2a_backend="deepep"))

    def test_formal_cp_rejects_unsupported_megamoe_combinations(self):
        policy = self.cp_policy()
        for changes in ({"speculative_algorithm": "DFLY"}, {"ep_size": 4},
                        {"disaggregation_mode": "decode"}, {"quantization": "fp8"},
                        {"attn_dp_size": 8}, {"moe_dense_tp_size": 8}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                policy.validate_profile(self.profile(**changes))
        os.environ["SGLANG_HCU_MEGA_MOE_RUNTIME"] = "deep_gemm"
        with self.assertRaises(ValueError):
            policy.validate_profile(self.profile())
        os.environ["SGLANG_HCU_MEGA_MOE_RUNTIME"] = "megamoe"
        self.hcu = False
        with self.assertRaises(ValueError):
            policy.validate_profile(self.profile())

    def routed_forward(self, tokens, counts, cp):
        group = object()
        runtime = ModuleType("sglang.srt.runtime_context")
        runtime.get_parallel = lambda: SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=group))
        sys.modules[runtime.__name__] = runtime
        quant = ModuleType("lightop.quant")
        scale = Mock()
        scale.reshape.return_value = scale
        quant.per_token_quant_int8 = Mock(return_value=(object(), scale))
        sys.modules[quant.__name__] = quant
        w4a8 = ModuleType("megamoe.w4a8")
        w4a8.w4a8_mega_moe = Mock()
        sys.modules[w4a8.__name__] = w4a8
        buffer = SimpleNamespace(**{name: Mock() for name in ("x", "x_sf", "topk_idx", "topk_weights")})
        for name in ("x", "x_sf", "topk_idx", "topk_weights"):
            getattr(buffer, name).__getitem__ = Mock(return_value=Mock())
        factory = Mock(return_value=buffer)
        output = object()
        scope = dict(
            torch=SimpleNamespace(empty=Mock(return_value=output), bfloat16=object()),
            envs=self.envs, _is_hcu=True, get_hcu_mega_moe_runtime=lambda: "megamoe",
            get_dp_global_num_tokens=lambda: counts, is_dsa_enable_prefill_cp=lambda: cp,
            _HCU_MEGA_MOE_RUNTIME_MEGAMOE="megamoe", get_is_capture_mode=lambda: False,
            _mega_moe_mma_type=lambda experts: "s8xs4", _get_mega_moe_symm_buffer=factory,
        )
        load_functions(ROOT / "hcu_sglang/layers/moe/mega_moe.py",
                       {"run_mega_routed_experts", "_run_standalone_hcu_w4a8_mega_moe"}, scope)
        groups = object()
        experts = SimpleNamespace(num_experts=256, _mega_moe_hcu_w4a8_weights=True,
                                  mega_l1_weights=object(), mega_l2_weights=object(),
                                  mega_w4a8_combine_groups=groups)
        result = scope["run_mega_routed_experts"](
            experts, SimpleNamespace(shape=(tokens, 6144), device="mock-hcu"),
            object(), object(), hidden_size=6144, intermediate_size=2048,
            top_k=8, num_tokens=tokens, activation_clamp=7.0,
        )
        self.assertIs(result, output)
        self.assertIs(w4a8.w4a8_mega_moe.call_args.kwargs["combine_group_map"], groups)
        self.assertEqual(w4a8.w4a8_mega_moe.call_args.kwargs["activation_clamp"], 7.0)
        self.assertEqual(factory.call_args.kwargs["quant_mode"], "w4a8")
        self.assertEqual(quant.per_token_quant_int8.call_count, int(tokens > 0))
        return w4a8.w4a8_mega_moe.call_args.kwargs

    def test_w4a8_capacity_flows_from_dispatch_to_kernel(self):
        for tokens, counts, cp, expected in (
            (4096, [32768] * 8, True, 4096),
            (128, [128, 512], False, 512),
            (0, [0, 512], False, 512),
            (0, [0] * 8, True, 1),
        ):
            with self.subTest(tokens=tokens, counts=counts, cp=cp):
                kwargs = self.routed_forward(tokens, counts, cp)
                self.assertEqual(kwargs.get("capacity_num_tokens"), expected)

    def test_w4a8_dispatch_capacity_guard_remains(self):
        with self.assertRaisesRegex(AssertionError, "exceeds cap"):
            self.routed_forward(128, [128, 32769], False)


if __name__ == "__main__":
    unittest.main()
