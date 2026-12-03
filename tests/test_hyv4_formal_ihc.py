from __future__ import annotations

import ast
import logging
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn


SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/models/hyv4_formal/text.py"


class Linear(nn.Module):
    def __init__(self, input_size, output_size, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_size, input_size) * 0.01)

    def forward(self, value):
        return torch.nn.functional.linear(value, self.weight), None


class Norm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.8, 1.2, hidden))
        self.variance_epsilon = 1e-5
        self.calls = 0

    def forward(self, value):
        self.calls += 1
        result = value.float()
        return (
            result * torch.rsqrt(result.square().mean(-1, keepdim=True) + self.variance_epsilon)
            * self.weight.float()
        ).to(value.dtype)


class CudaControlTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def pre_reference(x, weight, scale, base, rms_eps, hc_eps, magnitude):
    flat = x.flatten(1).float()
    inverse = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    gates = torch.nn.functional.linear(flat, weight) * inverse
    hc = x.shape[1]
    pre = torch.sigmoid(gates[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = magnitude * torch.sigmoid(gates[:, hc:] * scale[1] + base[hc:]) + hc_eps
    return (pre.unsqueeze(-1) * x).sum(1).to(x.dtype), post


class FormalIHCTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.flag = SimpleNamespace(get=Mock(return_value=True))
        self.ns = {
            "torch": torch, "nn": nn, "ReplicatedLinear": Linear,
            "logger": logging.getLogger(__name__),
            "envs": SimpleNamespace(SGLANG_OPT_HY4_IHC_TILELANG=self.flag),
            "_hpc_ihc_available": Mock(return_value=False),
            "try_fused_boundary": Mock(return_value=None),
            "try_tilelang_ihc_pre": Mock(return_value=None),
            "try_tilelang_ihc_post": Mock(return_value=None),
            "try_tilelang_ihc_head": Mock(return_value=None),
        }
        tree = ast.parse(SOURCE.read_text())
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in {
            "HYV4HCPreLayer", "HYV4HCLayer", "HYV4HCHeadLayer",
        }]
        future = ast.parse("from __future__ import annotations").body
        exec(compile(ast.Module(body=future + classes, type_ignores=[]), str(SOURCE), "exec"), self.ns)
        self.cfg = SimpleNamespace(hidden_size=64, hc_mult=4, hc_magnitude=2.0, hc_eps=1e-6, rms_norm_eps=1e-5)
        self.layer = self.ns["HYV4HCLayer"](self.cfg, "layer")
        self.head = self.ns["HYV4HCHeadLayer"](self.cfg, "head")
        with torch.no_grad():
            self.layer.hc_pre.hc_scale.fill_(0.4)
            self.layer.hc_pre.hc_base.fill_(0.2)
            self.head.hc_head_scale.fill_(0.4)
            self.head.hc_head_base.fill_(0.2)
        self.x = torch.randn(3, 4, 64).to(torch.bfloat16)
        self.output = torch.randn(3, 64).to(torch.bfloat16)
        self.post = torch.rand(3, 4)

    def expected_pre(self, x=None):
        p = self.layer.hc_pre
        return pre_reference(self.x if x is None else x, p.hc_fn.weight, p.hc_scale, p.hc_base,
                             p.rms_norm_eps, p.hc_eps, p.magnitude)

    def test_pre_selects_tilelang_before_adapter_and_preserves_coefficients(self):
        self.ns["try_tilelang_ihc_pre"].side_effect = pre_reference
        actual, gates = self.layer.hc_pre(self.x)
        expected, expected_gates = self.expected_pre()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(gates, expected_gates, rtol=0, atol=0)
        self.ns["try_tilelang_ihc_pre"].assert_called_once()
        args = self.ns["try_tilelang_ihc_pre"].call_args.args
        self.assertIs(args[0], self.x)
        self.assertIs(args[1], self.layer.hc_pre.hc_fn.weight)
        self.assertEqual(args[4:], (self.cfg.rms_norm_eps, self.cfg.hc_eps, self.cfg.hc_magnitude))

    def test_pre_applies_optional_norm_exactly_once(self):
        self.ns["try_tilelang_ihc_pre"].side_effect = pre_reference
        self.ns["_hpc_ihc_available"].return_value = True
        norm = Norm(64)
        expected = norm(self.expected_pre()[0])
        norm.calls = 0
        x = self.x.as_subclass(CudaControlTensor)
        actual, _, _ = self.layer.pre(x, norm)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(norm.calls, 0)

    def test_disabled_or_unsupported_pre_preserves_eager_baseline(self):
        self.flag.get.return_value = False
        actual, gates = self.layer.hc_pre(self.x)
        expected, expected_gates = self.expected_pre()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(gates, expected_gates, rtol=0, atol=0)

    def test_unsupported_pre_retains_adapter_fallback(self):
        adapter = ModuleType("hcu_adapter.hy4_flash_ops.hy4_ihc")
        expected = (torch.full((3, 64), 7.0), torch.full((3, 4), 0.3))
        adapter.fused_hy4_ihc_pre = Mock(return_value=expected)
        with patch.dict(sys.modules, {adapter.__name__: adapter}):
            actual = self.layer.hc_pre(self.x.as_subclass(CudaControlTensor))
        self.assertIs(actual, expected)
        adapter.fused_hy4_ihc_pre.assert_called_once()

    def test_post_uses_tilelang_result(self):
        expected = torch.full_like(self.x, 4)
        self.ns["try_tilelang_ihc_post"].return_value = expected
        self.assertIs(self.layer.post(self.output, self.x, self.post), expected)

    def test_post_pre_respects_tilelang_even_when_hpc_available(self):
        self.ns["_hpc_ihc_available"].return_value = True
        self.ns["try_tilelang_ihc_post"].side_effect = lambda out, res, gates: (
            res.float() + gates.unsqueeze(-1) * out.float().unsqueeze(1)
        ).to(res.dtype)
        self.ns["try_tilelang_ihc_pre"].side_effect = pre_reference
        norm = Norm(64)
        output = self.output.as_subclass(CudaControlTensor)
        reduced, gates, residual = self.layer.post_pre(output, self.x, self.post, self.layer, norm)
        expected_residual = (self.x.float() + self.post.unsqueeze(-1) * self.output.float().unsqueeze(1)).to(self.x.dtype)
        expected_reduced, expected_gates = self.expected_pre(expected_residual)
        expected_reduced = norm(expected_reduced)
        torch.testing.assert_close(residual, expected_residual, rtol=0, atol=0)
        torch.testing.assert_close(reduced, expected_reduced, rtol=0, atol=0)
        torch.testing.assert_close(gates, expected_gates, rtol=0, atol=0)
        self.ns["try_tilelang_ihc_post"].assert_called_once()
        self.ns["try_tilelang_ihc_pre"].assert_called_once()

    def test_head_preserves_norm_and_empty_contract(self):
        result = torch.randn(3, 64).to(torch.bfloat16)
        self.ns["try_tilelang_ihc_head"].return_value = result
        norm = Norm(64)
        actual = self.head(self.x, norm)
        self.assertEqual(norm.calls, 1)
        torch.testing.assert_close(actual, norm(result), rtol=0, atol=0)
        self.ns["try_tilelang_ihc_head"].reset_mock()
        empty = self.head(self.x[:0], norm)
        self.assertEqual(tuple(empty.shape), (0, 64))
        self.ns["try_tilelang_ihc_head"].assert_not_called()

    def test_tilelang_execution_errors_propagate(self):
        self.ns["try_tilelang_ihc_pre"].side_effect = RuntimeError("vendor failed")
        with self.assertRaisesRegex(RuntimeError, "vendor failed"):
            self.layer.hc_pre(self.x)
        self.assertFalse(self.layer.hc_pre._fused_ihc_pre_disabled)


if __name__ == "__main__":
    unittest.main()
