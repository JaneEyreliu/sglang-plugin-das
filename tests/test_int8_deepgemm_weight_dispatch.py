# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU-free contract tests of the INT8 DeepGEMM weight preparation on HCU.

``prepare_w8a8_int8_deepgemm_weights`` decides from the graphics arch, the
``SGLANG_INT8_DEEPGEMM_ASM`` switch and the DeepEP mode which DeepGEMM packing
each weight gets and which runtime buffers the layer ends up with;
``run_w8a8_int8_contiguous_gemm`` is the matching GEMM entry. DeepGEMM and the
sglang DeepEP mode lookup are replaced by recording stubs, so the dispatch
itself is under test, not the kernels. The real-stack versions are the opt-in
``tests/test_fix_layers_moe.py`` and ``tests/runtime/int8_deepgemm_gpu.py``.
"""

from __future__ import annotations

import os
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.layers.quantization import hcu_deepgemm_w8a8_utils as W

# DeepEP modes as sglang defines them: (is_normal, enable_normal, enable_low_latency).
NORMAL = (True, True, False)
LOW_LATENCY = (False, False, True)
AUTO = (False, True, True)

MARLIN = "marlin_i8_contiguous_weight"
PAIR32 = "pack_i8_weight_pair32"
W6 = "pack_int8_weight_enk_to_w6_low_latency"


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


class _PackingStub:
    """One DeepGEMM packing entry: records every call, returns a tagged tensor."""

    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def __call__(self, weight, **kwargs):
        self.calls.append((self.name, tuple(weight.shape), kwargs))
        return torch.full(tuple(weight.shape), len(self.calls), dtype=torch.int8)


def _layer(experts=2, n=128, k=256):
    """w13 is [E, 2N, K] and w2 is [E, K, N] as in a real MoE layer."""
    layer = torch.nn.Module()
    layer.w13_weight = torch.zeros(experts, 2 * n, k, dtype=torch.int8)
    layer.w2_weight = torch.zeros(experts, k, n, dtype=torch.int8)
    return layer


W13, W2 = (2, 256, 256), (2, 256, 128)
REAL_GET_ARCH = W.get_hcu_gfx_arch  # the arch lookup before setUp patches it


class Int8DeepgemmWeightDispatchTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        stubs = {name: _PackingStub(name, self.calls) for name in (MARLIN, PAIR32, W6)}
        self.gemm_calls = []

        def m_grouped_i8_gemm_nt_contiguous(a, b, output, m_indices, **kwargs):
            self.gemm_calls.append((a, b, output, m_indices, kwargs))
            return output

        weight_pack = _module("deepgemm.group_gemm_weight_pack", **{PAIR32: stubs[PAIR32]})
        m_group_gemm = _module("deepgemm.m_group_gemm", **{W6: stubs[W6]})
        deepgemm = _module(
            "deepgemm",
            marlin_i8_contiguous_weight=stubs[MARLIN],
            m_grouped_i8_gemm_nt_contiguous=m_grouped_i8_gemm_nt_contiguous,
            group_gemm_weight_pack=weight_pack,
            m_group_gemm=m_group_gemm,
        )
        self.mode = SimpleNamespace(
            is_normal=lambda: NORMAL[0],
            enable_normal=lambda: NORMAL[1],
            enable_low_latency=lambda: NORMAL[2],
        )
        moe_utils = _module("sglang.srt.layers.moe.utils", get_deepep_mode=lambda: self.mode)
        for target in (
            patch.dict("sys.modules", {
                "deepgemm": deepgemm,
                "deepgemm.group_gemm_weight_pack": weight_pack,
                "deepgemm.m_group_gemm": m_group_gemm,
                "sglang.srt.layers.moe.utils": moe_utils,
            }),
            patch.object(W, "get_hcu_gfx_arch", return_value="gfx938"),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.dict(os.environ),
        ):
            target.start()
            self.addCleanup(target.stop)
        os.environ.pop("SGLANG_INT8_DEEPGEMM_ASM", None)

    def set_mode(self, mode):
        self.mode.is_normal = lambda: mode[0]
        self.mode.enable_normal = lambda: mode[1]
        self.mode.enable_low_latency = lambda: mode[2]

    def packed(self):
        return [(name, shape, kwargs) for name, shape, kwargs in self.calls]

    def assertTags(self, layer, name, expected):
        """The buffer ``name`` holds the tensor returned by packing call ``expected``."""
        self.assertEqual(layer._buffers[name].flatten()[0].item(), expected)
        self.assertIn(name, layer._non_persistent_buffers_set)
        self.assertNotIn(name, layer.state_dict())

    def test_hcu_normal_mode_packs_both_weights_with_the_marlin_entry(self):
        layer = _layer()
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual(self.packed(), [
            (MARLIN, W13, {"shuffle_unique": 0, "low_memory": True}),
            (MARLIN, W2, {"shuffle_unique": 0, "low_memory": True}),
        ])
        self.assertTags(layer, "w13_weight_deepgemm", 1)
        self.assertTags(layer, "w2_weight_deepgemm", 2)
        self.assertNotIn("w13_weight_deepgemm_masked", layer._buffers)
        self.assertNotIn("w2_weight_deepgemm_masked", layer._buffers)
        self.assertTrue(layer._w8a8_int8_deepgemm_repacked)
        self.assertEqual(layer._w8a8_int8_deepgemm_arch, "gfx938")
        self.assertFalse(layer._w8a8_int8_deepgemm_asm)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertFalse(layer._w8a8_int8_deepgemm_has_masked)
        self.assertEqual(layer._w8a8_int8_w13_weight_shape, W13)
        self.assertEqual(layer._w8a8_int8_w2_weight_shape, W2)
        self.assertFalse(hasattr(layer, "w13_weight"))
        self.assertFalse(hasattr(layer, "w2_weight"))

    def test_hcu_low_latency_mode_without_asm_packs_the_pair32_masked_layout(self):
        self.set_mode(LOW_LATENCY)
        layer = _layer()
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual([name for name, _, _ in self.packed()], [PAIR32, PAIR32])
        self.assertEqual([shape for _, shape, _ in self.packed()], [W13, W2])
        self.assertTags(layer, "w13_weight_deepgemm_masked", 1)
        self.assertTags(layer, "w2_weight_deepgemm_masked", 2)
        self.assertNotIn("w13_weight_deepgemm", layer._buffers)
        self.assertNotIn("w2_weight_deepgemm", layer._buffers)
        self.assertFalse(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_masked)

    def test_hcu_auto_mode_prepares_the_marlin_contiguous_and_pair32_masked_buffers(self):
        self.set_mode(AUTO)
        layer = _layer()
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual([(name, shape) for name, shape, _ in self.packed()], [
            (PAIR32, W13), (PAIR32, W2), (MARLIN, W13), (MARLIN, W2),
        ])
        self.assertTags(layer, "w13_weight_deepgemm_masked", 1)
        self.assertTags(layer, "w2_weight_deepgemm_masked", 2)
        self.assertTags(layer, "w13_weight_deepgemm", 3)
        self.assertTags(layer, "w2_weight_deepgemm", 4)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_masked)

    def test_asm_switch_packs_the_masked_layout_with_the_plugin_permutation(self):
        os.environ["SGLANG_INT8_DEEPGEMM_ASM"] = "1"
        self.set_mode(LOW_LATENCY)
        layer = _layer()
        w13, w2 = layer.w13_weight.clone(), layer.w2_weight.clone()
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual(self.packed(), [])
        self.assertTrue(layer._w8a8_int8_deepgemm_asm)
        self.assertFalse(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_masked)
        for packed, original in ((layer.w13_weight_deepgemm_masked, w13),
                                 (layer.w2_weight_deepgemm_masked, w2)):
            experts, n, k = original.shape
            self.assertEqual(tuple(packed.shape), (experts, n // 16, k * 16))
            # [E, N/16, K*16] is a pure permutation of [E, N, K]: undoing it
            # restores the weight bit for bit.
            restored = (
                packed.reshape(experts, k // 64, n // 16, 4, 16, 16)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(experts, n, k)
            )
            self.assertTrue(torch.equal(restored, original))

    def test_asm_switch_with_auto_mode_keeps_the_marlin_contiguous_packing(self):
        os.environ["SGLANG_INT8_DEEPGEMM_ASM"] = "true"
        self.set_mode(AUTO)
        layer = _layer()
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual([(name, shape) for name, shape, _ in self.packed()], [
            (MARLIN, W13), (MARLIN, W2),
        ])
        self.assertEqual(tuple(layer.w13_weight_deepgemm_masked.shape), (2, 16, 256 * 16))
        self.assertTrue(layer._w8a8_int8_deepgemm_asm)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_masked)

    def test_other_architectures_use_the_w6_low_latency_packing(self):
        with patch.object(W, "get_hcu_gfx_arch", return_value="gfx90a"):
            self.set_mode(AUTO)
            layer = _layer()
            W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual([name for name, _, _ in self.packed()], [W6, W6])
        self.assertTags(layer, "w13_weight_deepgemm", 1)
        self.assertTags(layer, "w2_weight_deepgemm", 2)
        self.assertEqual(layer._w8a8_int8_deepgemm_arch, "gfx90a")
        self.assertTrue(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertFalse(layer._w8a8_int8_deepgemm_has_masked)

    def test_repacked_or_incomplete_layers_are_left_alone(self):
        layer = _layer()
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual(len(self.packed()), 2)

        self.calls.clear()
        incomplete = _layer()
        del incomplete.w2_weight
        W.prepare_w8a8_int8_deepgemm_weights(incomplete)
        self.assertEqual(self.packed(), [])
        self.assertTrue(hasattr(incomplete, "w13_weight"))
        self.assertFalse(hasattr(incomplete, "_w8a8_int8_deepgemm_repacked"))

    def test_arch_detection_needs_a_device_and_strips_the_feature_suffix(self):
        with patch.object(W, "get_hcu_gfx_arch", REAL_GET_ARCH):
            self.assertEqual(W.get_hcu_gfx_arch(), "")
            self.assertFalse(W.is_hcu_pair32_int8())
            for arch in ("gfx938", "gfx936"):
                with patch.object(torch.cuda, "is_available", return_value=True), \
                        patch.object(torch.cuda, "current_device", return_value=0), \
                        patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(
                            name="device", gcnArchName=f"{arch}:sramecc+:xnack-")):
                    self.assertEqual(W.get_hcu_gfx_arch(), arch)
                    self.assertTrue(W.is_hcu_pair32_int8())
            with patch.object(torch.cuda, "is_available", return_value=True), \
                    patch.object(torch.cuda, "current_device", return_value=0), \
                    patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(
                        name="gfx950")):
                self.assertEqual(W.get_hcu_gfx_arch(), "gfx950")
                self.assertFalse(W.is_hcu_pair32_int8())

    def test_asm_switch_accepts_one_and_true_only(self):
        for value, expected in (("1", True), ("true", True), ("TRUE", True), ("0", False), ("", False)):
            with self.subTest(value=value):
                os.environ["SGLANG_INT8_DEEPGEMM_ASM"] = value
                self.assertEqual(W.use_int8_deepgemm_asm(), expected)
        del os.environ["SGLANG_INT8_DEEPGEMM_ASM"]
        self.assertFalse(W.use_int8_deepgemm_asm())

    def test_contiguous_gemm_entry_forwards_to_deepgemm_with_shuffle_unique_zero(self):
        a, b, output, m_indices = object(), object(), object(), object()
        result = W.run_w8a8_int8_contiguous_gemm(_layer(), a, b, output, m_indices)
        self.assertIs(result, output)
        self.assertEqual(self.gemm_calls, [(a, b, output, m_indices, {"shuffle_unique": 0})])

    def test_runtime_buffers_are_non_persistent_and_replaced_in_place(self):
        layer = _layer()
        layer.w13_weight_deepgemm = torch.zeros(1)
        first = torch.zeros(1)
        W._register_runtime_buffer(layer, "w13_weight_deepgemm", first)
        self.assertIs(layer._buffers["w13_weight_deepgemm"], first)
        self.assertIn("w13_weight_deepgemm", layer._non_persistent_buffers_set)
        self.assertNotIn("w13_weight_deepgemm", layer.state_dict())
        replacement = torch.ones(1)
        W._register_runtime_buffer(layer, "w13_weight_deepgemm", replacement)
        self.assertIs(layer._buffers["w13_weight_deepgemm"], replacement)
        self.assertEqual(layer.state_dict(), {})


if __name__ == "__main__":
    unittest.main()
