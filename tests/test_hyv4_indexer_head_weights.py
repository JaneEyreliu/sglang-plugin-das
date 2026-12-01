import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "hcu_sglang/layers/attention/current_dsa/indexer.py"


def projection_scope(enabled, *, is_hcu=True):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_hy4_bf16_head_weights_enabled")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Indexer")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_weights_proj_bf16_in_fp32_out")
    scope = dict(torch=torch, _is_hcu=is_hcu, _is_cuda=True, _is_hip=False,
        _use_aiter=False, _is_gfx95_supported=False,
        envs=NS(SGLANG_HY4_INDEXER_BF16_HEAD_WEIGHTS=NS(get=lambda: enabled)))
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), helper, method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), scope)
    return scope


class IndexerHeadWeightTests(unittest.TestCase):
    def test_hy4_opt_in_is_scoped_to_hcu(self):
        for enabled in (False, True):
            for hcu in (False, True):
                scope = projection_scope(enabled, is_hcu=hcu)
                for model in ("hy_v4", "hy_v4_vl", "glm5", "deepseek_v3", ""):
                    expected = enabled and hcu and model in ("hy_v4", "hy_v4_vl")
                    self.assertEqual(scope["_hy4_bf16_head_weights_enabled"](NS(model_type=model)), expected)
                self.assertFalse(scope["_hy4_bf16_head_weights_enabled"](None))

    def test_default_fp32_and_legacy_bf16_projection(self):
        x = torch.tensor([[1., 2., 3.]], dtype=torch.bfloat16)
        weight = torch.tensor([[.25, -.5, 2.]], dtype=torch.bfloat16)
        for enabled in (False, True):
            scope = projection_scope(enabled)
            native_mm = torch.mm
            calls = []
            def mm(a, b, *, out_dtype):
                calls.append(out_dtype)
                return native_mm(a.float(), b.float()).to(out_dtype)
            projector = Mock(side_effect=lambda a: (F.linear(a, weight), None))
            projector.weight = weight
            owner = NS(glm5_next_fp32_head_gates=False, hcu_glm_dsa_bf16_head_gates=False,
                hcu_hy4_bf16_head_gates=enabled, weights_proj=projector)
            scope["torch"] = NS(mm=mm, float32=torch.float32)
            result = scope["_weights_proj_bf16_in_fp32_out"](owner, x)
            self.assertEqual(result.dtype, torch.bfloat16 if enabled else torch.float32)
            self.assertEqual(projector.call_count, int(enabled))
            self.assertEqual(calls, [] if enabled else [torch.float32])
            torch.testing.assert_close(result.float(), F.linear(x, weight).float())

    def test_explicit_glm_fp32_branch_keeps_precedence(self):
        scope = projection_scope(True)
        projector = Mock(side_effect=lambda a: (a, None))
        owner = NS(glm5_next_fp32_head_gates=True, hcu_glm_dsa_bf16_head_gates=False,
            hcu_hy4_bf16_head_gates=True, weights_proj=projector)
        result = scope["_weights_proj_bf16_in_fp32_out"](owner, torch.ones(1, 2, dtype=torch.bfloat16))
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(projector.call_args.args[0].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
