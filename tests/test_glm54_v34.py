import ast
import sys
import unittest
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import FunctionType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang"


class IndexerGateTest(unittest.TestCase):
    def test_default_and_fallback(self):
        tree = ast.parse((ROOT / "environ.py").read_text())
        specs = next(
            n.value
            for n in tree.body
            if isinstance(n, ast.AnnAssign) and n.target.id == "_ENV_SPECS"
        )
        flag = "SGLANG_HCU_FUSE_INDEXER_GATE_PROJ"
        self.assertEqual(
            dict(zip([k.value for k in specs.keys], map(ast.unparse, specs.values)))[
                flag
            ],
            "(EnvBool, False)",
        )
        tree = ast.parse((ROOT / "layers/attention/current_dsa/indexer.py").read_text())
        branch = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.If) and flag in ast.unparse(n.test)
        )
        spec = spec_from_file_location(
            "glm54.indexer_gate", ROOT / "glm54/indexer_gate.py"
        )
        ops = Mock()
        torch = Mock(bfloat16="bf16", float32="fp32")
        torch.compiler.is_compiling.return_value = False
        props = NS(gcnArchName="gfx938:xnack-", multi_processor_count=80)
        torch.cuda.get_device_properties.return_value = props
        module = module_from_spec(spec)
        envs = Mock()
        scope = {
            "_is_cuda": True,
            "envs": envs,
            "forward_mode": NS(is_extend_without_speculative=lambda: False),
            "self": Mock(),
            "x_for_gate": None,
            "q_scale": None,
        }
        parent = next(
            n for n in ast.walk(tree) if isinstance(n, ast.If) and branch in n.orelse
        )
        code = compile(ast.Module(body=parent.orelse, type_ignores=[]), "gate", "exec")
        evaluate = FunctionType(code, scope)
        with patch.dict(
            sys.modules,
            {"torch": torch, "glm54.ops": ops, "hcu_sglang.glm54.indexer_gate": module},
        ):
            spec.loader.exec_module(module)
            getattr(envs, flag).get.return_value = False
            evaluate()
            original = scope["self"]._get_logits_head_gate
            self.assertIs(scope["weights"], original.return_value)

            def tensor(shape, dtype):
                return NS(
                    shape=shape,
                    ndim=len(shape),
                    dtype=dtype,
                    is_cuda=True,
                    device="cuda",
                    is_contiguous=lambda: True,
                    data_ptr=lambda: 4096,
                )

            x = tensor((64, 6144), "bf16")
            w = tensor((32, 6144), "bf16")
            q = tensor((64, 32, 1), "fp32")
            proj = NS(weight=w, bias=None, quant_config=None, set_lora=False)
            model = NS(
                weights_proj=proj,
                _hcu_glm_loop_indexer=True,
                n_heads=32,
                softmax_scale=128**-0.5,
                glm5_next_fp32_head_gates=False,
                hcu_glm_dsa_bf16_head_gates=False,
                use_dsa_indexer_fusion=False,
                _get_logits_head_gate=original,
            )
            scope.update(self=model, x_for_gate=x, q_scale=q)
            getattr(envs, flag).get.return_value = True
            for obj, key, value in [
                (scope["forward_mode"], "is_extend_without_speculative", lambda: True),
                (model, "_hcu_glm_loop_indexer", False),
                (model, "hcu_glm_dsa_bf16_head_gates", True),
                (model, "glm5_next_fp32_head_gates", True),
                (model, "softmax_scale", 1.0),
                (proj, "set_lora", True),
                (proj, "quant_config", object()),
                (proj, "bias", object()),
                (x, "dtype", "fp32"),
                (w, "shape", (6144, 32)),
                (w, "data_ptr", lambda: 2),
                (q, "shape", (64, 32, 2)),
                (q, "is_contiguous", lambda: False),
                (q, "device", "cpu"),
                (props, "gcnArchName", "gfx950"),
            ]:
                with self.subTest(key=key), patch.object(obj, key, value):
                    evaluate()
                    self.assertIs(scope["weights"], original.return_value)
            for rows in (65, 128, 2048, 4097):
                with (
                    self.subTest(rows=rows),
                    patch.object(x, "shape", (rows, 6144)),
                    patch.object(q, "shape", (rows, 32, 1)),
                ):
                    evaluate()
                    self.assertIs(scope["weights"], original.return_value)
            torch.cuda.device.return_value = nullcontext()
            torch.cuda.is_current_stream_capturing.return_value = True
            evaluate()
            self.assertIs(scope["weights"], original.return_value)
            ops.lib.assert_not_called()
            torch.cuda.is_current_stream_capturing.return_value = False
            ops.lib.side_effect = OSError
            evaluate()
            self.assertIs(scope["weights"], original.return_value)
            ops.launch.assert_not_called()
            ops.lib.side_effect = None
            evaluate()
            self.assertIs(scope["weights"], torch.empty_like.return_value)
            ops.launch.assert_called_once()
            args = ops.launch.call_args.args
            self.assertEqual(
                args[:3],
                ("indexer_gate", "indexer_gate_proj", (x, w, q, scope["weights"])),
            )
            self.assertEqual((args[3].value, args[4]), (64, 64))
            torch.cuda.is_current_stream_capturing.return_value = True
            evaluate()
            self.assertEqual(ops.launch.call_count, 2)
