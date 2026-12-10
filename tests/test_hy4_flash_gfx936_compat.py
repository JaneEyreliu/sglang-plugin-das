# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for HY4-Flash gfx936 / SGLang 0.5.22+ compatibility commits."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch


class FlashMlaRoutingTests(unittest.TestCase):
    def test_hcu_routes_all_ops_to_native_flash_mla(self):
        from hcu_sglang.layers.attention.current_dsa import flashmla_backend

        calls = []

        def fake_import(mod_name):
            calls.append(mod_name)
            return SimpleNamespace(
                flash_mla_sparse_fwd="op_sparse",
                get_mla_metadata="op_meta",
                flash_mla_with_kvcache="op_decode",
                other_op="op_other",
            )

        with patch.object(flashmla_backend, "import_module", side_effect=fake_import):
            self.assertEqual(flashmla_backend.get_flashmla_op("flash_mla_sparse_fwd", is_hcu=True), "op_sparse")
            self.assertEqual(flashmla_backend.get_flashmla_op("get_mla_metadata", is_hcu=True), "op_meta")
            self.assertEqual(flashmla_backend.get_flashmla_op("flash_mla_with_kvcache", is_hcu=True), "op_decode")
            self.assertEqual(flashmla_backend.get_flashmla_op("other_op", is_hcu=True), "op_other")
            self.assertEqual(flashmla_backend.get_flashmla_op("flash_mla_sparse_fwd", is_hcu=False), "op_sparse")

        self.assertEqual(
            calls,
            [
                "flash_mla.flash_mla_interface",
                "flash_mla.flash_mla_interface",
                "flash_mla.flash_mla_interface",
                "flash_mla.flash_mla_interface",
                "sgl_kernel.flash_mla",
            ],
        )


class PrefillCpGateBypassTests(unittest.TestCase):
    def test_hip_arch_guard_bypass_neutralizes_only_hip_arch_gate(self):
        from hcu_sglang.models.hyv4_prefill_cp import _hip_arch_guard_bypass

        def is_hip():
            return True

        def fake_hook(arch, other_bad=False):
            if other_bad:
                raise ValueError("other error must survive")
            if is_hip() and arch != "DeepseekV4ForCausalLM":
                raise ValueError("Prefill CP on HIP is only supported for DeepseekV4ForCausalLM")
            return f"ok:{arch}"

        _hip_arch_guard_bypass.cache_clear()
        patched = _hip_arch_guard_bypass(fake_hook)
        self.assertEqual(patched("HYV4FlashForCausalLM"), "ok:HYV4FlashForCausalLM")
        with self.assertRaisesRegex(ValueError, "other error must survive"):
            patched("HYV4FlashForCausalLM", other_bad=True)


class DflyCompatTests(unittest.TestCase):
    def test_check_dfly_support_rejects_only_when_upstream_owns_dfly(self):
        from hcu_sglang import speculative_dfly

        cfg_dfly = SimpleNamespace(speculative_algorithm="DFLY")
        cfg_none = SimpleNamespace(speculative_algorithm=None)

        with patch.object(speculative_dfly, "upstream_owns_dfly", return_value=True):
            with self.assertRaisesRegex(ValueError, "HY4-Flash HCU DFLY is unavailable"):
                speculative_dfly.check_dfly_support(cfg_dfly, "HY4-Flash")
            speculative_dfly.check_dfly_support(cfg_none, "HY4-Flash")

        with patch.object(speculative_dfly, "upstream_owns_dfly", return_value=False):
            speculative_dfly.check_dfly_support(cfg_dfly, "HY4-Flash")

    def test_register_hooks_skips_cleanly_when_upstream_owns_dfly(self):
        from hcu_sglang import speculative_dfly

        prev = speculative_dfly._registered
        try:
            speculative_dfly._registered = False
            with patch.object(speculative_dfly, "upstream_owns_dfly", return_value=True):
                speculative_dfly.register_hooks()
            self.assertTrue(speculative_dfly._registered)
        finally:
            speculative_dfly._registered = prev


if __name__ == "__main__":
    unittest.main()
