import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch
import torch.nn.functional as F

from hcu_sglang.layers.attention.current_dsa.gate_scale import fused_get_logits_head_gate_triton


ROOT = Path(__file__).resolve().parents[2]


class IndexerHeadWeightGPUTests(unittest.TestCase):
    def test_projection_switch_and_graph_use_legacy_bf16(self):
        source = ROOT / "hcu_sglang/layers/attention/current_dsa/indexer.py"
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Indexer")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_weights_proj_bf16_in_fp32_out")
        namespace = dict(torch=torch, _is_cuda=True, _is_hip=False, _use_aiter=False,
            _is_gfx95_supported=False)
        module = ast.Module(body=[ast.ImportFrom(module="__future__",
            names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        project = namespace[method.name]
        torch.manual_seed(42)
        weight = torch.randn((32, 6144), device="cuda", dtype=torch.bfloat16)
        class Linear:
            def __init__(self):
                self.weight = weight
            def __call__(self, x):
                return F.linear(x, self.weight), None
        for enabled in (False, True):
            owner = NS(glm5_next_fp32_head_gates=False, hcu_glm_dsa_bf16_head_gates=False,
                hcu_hy4_bf16_head_gates=enabled, weights_proj=Linear())
            for rows in (1, 4, 16, 28):
                x = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
                q_scale = torch.full((rows, 32, 1), .01, device="cuda")
                def run():
                    raw = project(owner, x)
                    return raw, fused_get_logits_head_gate_triton(raw, q_scale, 32, 128**-.5)
                for _ in range(3):
                    run()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    raw, scaled = run()
                for _ in range(3):
                    x.normal_()
                    q_scale.uniform_(.002, .05)
                    graph.replay()
                    expected_raw = F.linear(x, weight) if enabled else torch.mm(x, weight.t(), out_dtype=torch.float32)
                    expected_scaled = fused_get_logits_head_gate_triton(expected_raw, q_scale, 32, 128**-.5)
                    self.assertEqual(raw.dtype, torch.bfloat16 if enabled else torch.float32)
                    self.assertEqual(scaled.dtype, torch.float32)
                    self.assertTrue(torch.equal(raw, expected_raw))
                    self.assertTrue(torch.equal(scaled, expected_scaled))


if __name__ == "__main__":
    unittest.main()
