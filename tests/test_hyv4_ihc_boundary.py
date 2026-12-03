import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream


register_envs()
SOURCE = Path(os.environ.get(
    'HY4_BOUNDARY_TEST_SOURCE',
    str(Path(__file__).resolve().parents[1] / 'hcu_sglang/models/hyv4_formal/ihc_boundary.py'),
))
SPEC = importlib.util.spec_from_file_location('boundary_under_test', SOURCE)
boundary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(boundary)


class FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class BoundaryStateTests(unittest.TestCase):
    def make_state(self, defer, decline=False):
        calls = []

        def pre(residual, norm):
            gate = residual.float().mean(-1).sigmoid()
            y = (residual.float() * gate[..., None]).sum(1).to(residual.dtype)
            return norm(y), gate, residual

        def post(output, residual, gate):
            calls.append('post')
            return (residual.float() + output[:, None].float() * gate[..., None]).to(residual.dtype)

        def fused(output, residual, gate, norm):
            calls.append('fused')
            r = post(output, residual, gate)
            return pre(r, norm)

        state = boundary.BoundaryIHCState(
            expand=lambda value: value, attn_pre=pre, ffn_pre=pre,
            attn_post=post, ffn_post=post, post_pre=fused,
            attn_post_pre=(lambda *args: None) if decline else fused,
            defer_ffn_post=defer,
        )
        return state, pre, post, calls

    def run_chain(self, t, decline=False):
        norm = lambda value: value / 3
        states = [self.make_state(True), self.make_state(False, decline)]
        for repeat in range(2):
            torch.manual_seed(70 + repeat)
            x = torch.randn((t, 4, 16), dtype=torch.bfloat16)
            expected = x
            for state, pre, post, calls in states:
                y, gate, r = pre(expected, norm)
                expected = post(y * 0.25, r, gate)
                y, gate, r = pre(expected, norm)
                expected = post(y + 0.125, r, gate)
            stream = ResidualStream()
            hidden = x
            for i, (state, pre, post, calls) in enumerate(states):
                ops = state.residual_ops()
                value, residual = stream.input(hidden)
                if stream.pending is None:
                    value, residual = ops.attn_readout.read(value, norm)
                else:
                    previous = stream.pending.update
                    value, residual = ops.attn_readout.update_and_read(previous, value, residual, norm)
                    self.assertIsNone(states[i - 1][0].post_gate)
                stream.write(residual)
                output = value * 0.25
                hidden = stream.record(output, ops.attn_update)
                value, residual = stream.input(hidden)
                value, residual = ops.ffn_readout.update_and_read(stream.pending.update, value, residual, norm)
                stream.write(residual)
                output = value + 0.125
                if ops.ffn_update.applied_at_exit:
                    hidden = stream.write(ops.ffn_update.update(output, residual))
                else:
                    hidden = stream.record(output, ops.ffn_update)
                    self.assertIsNotNone(state.post_gate)
                    self.assertTrue(ops.ffn_update.outlives_layer)
            self.assertIsNone(stream.pending)
            torch.testing.assert_close(hidden, expected, atol=0, rtol=0)
            for state, *_ in states:
                self.assertIsNone(state.post_gate)

    def test_cross_layer_consumes_gate_once_across_forwards(self):
        for t in (0, 1, 4, 7, 32):
            with self.subTest(tokens=t):
                self.run_chain(t)

    def test_declining_fusion_keeps_deferred_update_correct(self):
        self.run_chain(7, decline=True)

    def test_terminal_update_stays_materialized(self):
        state, *_ = self.make_state(False)
        update = state.residual_ops().ffn_update
        self.assertTrue(update.applied_at_exit)
        self.assertFalse(update.outlives_layer)

    def test_missing_producer_gate_is_rejected(self):
        state, *_ = self.make_state(False)
        previous, *_ = self.make_state(True)
        with self.assertRaisesRegex(RuntimeError, 'producer gate'):
            state.update_and_read_attn_input(previous.residual_ops().ffn_update, None, None, None)


class FusionDispatchTests(unittest.TestCase):
    def test_mode_disabled_and_unsupported_shapes_preserve_fallback(self):
        norm = SimpleNamespace(weight=torch.ones(6144), variance_epsilon=1e-5)
        with patch.object(boundary, 'fusion_mode', return_value=1), patch.object(boundary, '_boundary_op') as op:
            for t, h, dtype, cuda in ((7, 6144, torch.bfloat16, False),
                                      (65, 6144, torch.bfloat16, True),
                                      (7, 4096, torch.bfloat16, True),
                                      (7, 6144, torch.float32, True)):
                r = torch.zeros((t, 4, h), dtype=dtype)
                if cuda:
                    r = r.as_subclass(FakeCudaTensor)
                self.assertIsNone(boundary.try_fused_boundary(None, r, None, None, norm))
            op.assert_not_called()
        with patch.object(boundary, 'fusion_mode', return_value=0):
            self.assertIsNone(boundary.try_fused_boundary(None, None, None, None, None))

    def test_hcu_op_return_order_matches_formal_contract(self):
        r = torch.zeros((7, 4, 6144), dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
        p = SimpleNamespace(hc_fn=SimpleNamespace(weight=torch.empty((8, 24576))),
                            hc_scale=torch.ones(2), hc_base=torch.zeros(8),
                            magnitude=2.0, rms_norm_eps=1e-5, hc_eps=1e-6)
        layer = SimpleNamespace(hc_pre=p)
        norm = SimpleNamespace(weight=torch.ones(6144), variance_epsilon=1e-5)
        updated, reduced, gate = object(), object(), object()
        op = Mock(return_value=(updated, reduced, gate))
        with patch.object(boundary, 'fusion_mode', return_value=1), patch.object(boundary, '_boundary_op', return_value=op):
            result = boundary.try_fused_boundary(None, r, None, layer, norm)
        self.assertEqual(result, (reduced, gate, updated))
        self.assertIs(op.call_args.args[3], p.hc_fn.weight)

    def test_medium_verify_tokens_dispatch_through_adapter_capability(self):
        p = SimpleNamespace(hc_fn=SimpleNamespace(weight=torch.empty((8, 24576))),
                            hc_scale=torch.ones(2), hc_base=torch.zeros(8),
                            magnitude=2.0, rms_norm_eps=1e-5, hc_eps=1e-6)
        layer = SimpleNamespace(hc_pre=p)
        norm = SimpleNamespace(weight=torch.ones(6144), variance_epsilon=1e-5)
        for t in (17, 21, 28, 32, 56, 64):
            with self.subTest(tokens=t):
                r = torch.zeros((t, 4, 6144), dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
                updated, reduced, gate = object(), object(), object()
                op = Mock(return_value=(updated, reduced, gate))
                with patch.object(boundary, 'fusion_mode', return_value=2), patch.object(boundary, '_medium_boundary_supported', return_value=True) as supported, patch.object(boundary, '_boundary_op', return_value=op):
                    result = boundary.try_fused_boundary(None, r, None, layer, norm)
                self.assertEqual(result, (reduced, gate, updated))
                supported.assert_called_once_with(t, r.device)
                op.assert_called_once()

    def test_medium_tokens_keep_fallback_without_adapter_capability(self):
        r = torch.zeros((28, 4, 6144), dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
        norm = SimpleNamespace(weight=torch.ones(6144), variance_epsilon=1e-5)
        with patch.object(boundary, 'fusion_mode', return_value=2), patch.object(boundary, '_medium_boundary_supported', return_value=False), patch.object(boundary, '_boundary_op') as op:
            self.assertIsNone(boundary.try_fused_boundary(None, r, None, None, norm))
            op.assert_not_called()

    def test_cross_layer_layout_scope(self):
        base = dict(pp_size=1, attn_tp_size=1, attn_cp_size=1, enable_prefill_cp=False)
        with patch.object(boundary, 'fusion_mode', return_value=2):
            for key, value in ((None, None), ('pp_size', 2), ('attn_tp_size', 2),
                               ('attn_cp_size', 8), ('enable_prefill_cp', True)):
                cfg = dict(base)
                if key:
                    cfg[key] = value
                with patch.object(boundary, 'get_parallel', return_value=SimpleNamespace(**cfg)):
                    self.assertEqual(boundary.cross_layer_enabled(), key is None)


if __name__ == '__main__':
    unittest.main()
