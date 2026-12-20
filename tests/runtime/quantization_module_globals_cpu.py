from __future__ import annotations

import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang.layers.quantization import quark_w8a8_fp8_moe as quark
from hcu_sglang.layers.quantization import registry


class QuantizationModuleTests(unittest.TestCase):
    def test_hcu_quark_disables_shuffle_without_changing_other_platforms(self):
        from hcu_sglang.compat.aiter import bootstrap_aiter_compat

        bootstrap_aiter_compat()
        native = importlib.import_module(
            "sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8_moe"
        )
        original = getattr(native, "_is_hcu", None), native._use_aiter
        self.addCleanup(setattr, native, "_is_hcu", original[0])
        self.addCleanup(setattr, native, "_use_aiter", original[1])
        with patch.object(quark, "is_hcu", return_value=True):
            quark.register_hooks()
            self.assertTrue(native._is_hcu)
            self.assertFalse(native._use_aiter)
        native._use_aiter = True
        with patch.object(quark, "is_hcu", return_value=False):
            quark.register_hooks()
            self.assertFalse(native._is_hcu)
            self.assertTrue(native._use_aiter)

    def test_quantization_registry_adds_source_names_without_overriding_existing(self):
        existing = object()
        quark_config = type("QuarkConfig", (), {})
        quantization = SimpleNamespace(
            QuarkConfig=quark_config,
            BASE_QUANTIZATION_METHODS={"quark": existing},
            QUANTIZATION_METHODS={},
        )
        model_config = SimpleNamespace(QUANTIZATION_METHODS={})
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.layers.quantization": quantization,
                "sglang.srt.configs.model_config": model_config,
            },
        ):
            self.assertTrue(registry.install_quantization_method())
        self.assertIs(quantization.BASE_QUANTIZATION_METHODS["quark"], existing)
        self.assertIs(
            quantization.BASE_QUANTIZATION_METHODS["quark_mxfp4"], quark_config
        )
        self.assertIs(quantization.QUANTIZATION_METHODS["quark"], quark_config)
        self.assertIn("slimquant_w4a8", quantization.BASE_QUANTIZATION_METHODS)
        self.assertIn("slimquant_w4a8_marlin", model_config.QUANTIZATION_METHODS)

    @staticmethod
    def _foreign_slimquant():
        # what the hcu-adapter slimquant bridge leaves behind (HCU_SLIMQUANT=1, its default)
        foreign = type("HcuSlimquantW4A8Config", (), {})
        quantization = SimpleNamespace(
            QuarkConfig=None,
            BASE_QUANTIZATION_METHODS={"slimquant_w4a8": foreign},
            QUANTIZATION_METHODS={"slimquant_w4a8": foreign},
        )
        model_config = SimpleNamespace(QUANTIZATION_METHODS={})
        modules = {
            "sglang.srt.layers.quantization": quantization,
            "sglang.srt.configs.model_config": model_config,
        }
        return foreign, quantization, model_config, modules

    def test_quantization_registry_leaves_a_foreign_name_to_its_provider_unless_asked_for(self):
        # Raising on any foreign registration failed every launch of an image that carries
        # both packages (release 1.0.0, 2026-12-16: bf16 Qwen2.5-0.5B included).
        foreign, quantization, model_config, modules = self._foreign_slimquant()
        with patch.dict(sys.modules, modules):
            self.assertTrue(registry.install_quantization_method())
            self.assertTrue(registry.install_quantization_method(requested=None))
            self.assertTrue(registry.install_quantization_method(requested="fp8"))
            self.assertTrue(registry.install_quantization_method(requested="slimquant_w4a8_marlin"))
            with self.assertRaisesRegex(RuntimeError, "HCU_SLIMQUANT=0"):
                registry.install_quantization_method(requested="slimquant_w4a8")
            with self.assertRaisesRegex(RuntimeError, "HCU_SLIMQUANT=0"):
                registry.install_quantization_method(requested="SLIMQUANT_W4A8")
            self.assertEqual(
                registry.around_get_quantization_config(lambda name: name, "fp8"), "fp8"
            )
            with self.assertRaisesRegex(RuntimeError, "HCU_SLIMQUANT=0"):
                registry.around_get_quantization_config(lambda name: name, "slimquant_marlin")
        for registry_dict in (
            quantization.BASE_QUANTIZATION_METHODS,
            quantization.QUANTIZATION_METHODS,
        ):
            self.assertIs(registry_dict["slimquant_w4a8"], foreign)
            self.assertIs(registry_dict["slimquant_w4a8_marlin"], registry.LazySlimQuantW4A8Int8MarlinConfig)
            self.assertIs(registry_dict["w4a8_int8"], registry.LazySlimQuantW4A8Int8MarlinConfig)
        self.assertIs(model_config.QUANTIZATION_METHODS["slimquant_w4a8"], registry.LazySlimQuantW4A8Int8Config)

    def test_verify_quantization_hook_raises_only_for_a_checkpoint_on_the_plugin_names(self):
        foreign, _, _, modules = self._foreign_slimquant()
        verified = []

        def original(model_config):
            verified.append(model_config)
            return "verified"

        for quant_method in (None, "fp8", "w8a8_int8", "slimquant_w4a8"):
            model_config = SimpleNamespace(quantization=None)
            model_config._parse_quant_hf_config = lambda: (
                {"quant_method": quant_method} if quant_method else None
            )
            with self.subTest(quant_method=quant_method), patch.dict(sys.modules, modules):
                if quant_method == "slimquant_w4a8":
                    # a slimquant checkpoint may not run on the other provider's implementation
                    with self.assertRaisesRegex(RuntimeError, "HCU_SLIMQUANT=0"):
                        registry.around_verify_quantization(original, model_config)
                else:
                    self.assertEqual(
                        registry.around_verify_quantization(original, model_config), "verified"
                    )
        self.assertEqual(len(verified), 3)
        self.assertIsNotNone(foreign)


if __name__ == "__main__":
    unittest.main()
