# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for HY4-Flash + DFLY + HiSparse adaptation."""

import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class HisparseSpecOverlayContractTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("HCU_TEST_HISPARSE_VICTIM") == "1", "requires gfx936")
    def test_commit_victim_rotation(self):
        for hot in (2048, 4096):
            with self.subTest(hot=hot):
                self._check_rotation(hot)
        self._check_rotation(4096, offset=2)
        self._check_rotation(4096, reuse=True)

    def _check_rotation(self, hot, offset=0, reuse=False):
        import torch
        from hcu_sglang.layers.attention.hisparse import _spec_module

        self.assertTrue(torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"))
        device = "cuda"
        k, page, steps = 2048, 64, 7
        cap = steps * k - hot
        end = hot + k * steps
        host = torch.arange(end * 164 + offset, dtype=torch.int32).pin_memory()[offset:].view(end, 164)
        kv = torch.empty((hot + page + cap, 164), dtype=torch.int32, device=device)
        src = torch.arange(end, device=device).view(1, -1)
        extra = torch.arange(hot + page, device=device, dtype=torch.int32)
        tokens = extra.clone().view(1, -1)
        tokens[:, hot:] = -1
        locs = extra.clone().view(1, -1)
        kv[:hot].copy_(host[:hot])
        cache = torch.full((1, 2, 2 * hot), -1, device=device, dtype=torch.int64)
        policy = torch.zeros((2, hot), device=device, dtype=torch.int32)
        scratch = torch.arange(hot + page, hot + page + cap, device=device, dtype=torch.int32).view(1, -1)
        state = torch.zeros((2, (8 if reuse else 5) * steps * k), device=device, dtype=torch.int32)
        rid = torch.zeros(1, device=device, dtype=torch.int64)
        lens = torch.full((steps,), end, device=device, dtype=torch.int32)
        real = torch.ones(1, device=device, dtype=torch.int32)
        empty = torch.empty(0)
        out = torch.empty((1, steps, k), device=device, dtype=torch.int32)
        module = _spec_module((656, 64, k, hot, steps, False), reuse=reuse)
        for start, width in [(0, 0), (7, 0), (9, 0), (hot, 512), (0, 0), (hot, k)]:
            top = (torch.arange(steps)[:, None] * width + torch.arange(k) + start).int()
            top = top.unsqueeze(0).to(device)
            module.load_cache_to_device_buffer_spec(
                top, tokens, src, locs, host, kv, out, rid, lens, cache, policy,
                scratch, state, real, page, empty, empty, empty,
            )
            self.assertTrue(((out >= 0) & (out < kv.size(0))).all().item())
            self.assertTrue(torch.equal(kv[out.long()], host[top.cpu().long()].to(device)))
            hot_data = host[tokens[:, :hot].cpu().long()].to(device)
            self.assertTrue(torch.equal(kv[locs[:, :hot].long()], hot_data))
            pool = torch.cat((locs, scratch), dim=1).flatten()
            self.assertTrue(torch.equal(pool.sort().values, torch.arange(kv.size(0), device=device)))
            if width == 512 and hot == 4096:
                self.assertTrue(torch.isin(top[:, -2:], tokens[:, :hot]).all().item())
            if width == k:
                self.assertGreater(state[0, 0].item(), cap)

    def test_hisparse_spec_overlay_uses_device_accessible_ptr_and_rocm_shfl(self):
        src = (
            ROOT / "hcu_sglang/jit_overlay/csrc/kvcacheio/hisparse_spec.cuh"
        ).read_text(encoding="utf-8")

        self.assertIn("#include <sgl_kernel/runtime.cuh>", src)
        self.assertIn("runtime::get_device_accessible_ptr(host_cache_k)", src)
        self.assertNotIn("host_cache_k.data_ptr()", src)
        self.assertIn("COMPACT_HASH_BITS = 14", src)
        self.assertIn("NUM_STEPS >= 1 && NUM_STEPS <= 8", src)
        self.assertIn("NUM_STEPS * NUM_TOP_K <= 16384", src)
        self.assertIn("hcu_hisparse_spec_shfl_i64", src)
        self.assertIn("__launch_bounds__(512) void load_cache_to_device_buffer_spec_commit_kernel", src)

        body_after_helpers = src.split("constexpr int64_t HASH_DELETED", 1)[1]
        self.assertIsNone(re.search(r"__shfl_sync\s*\(", body_after_helpers))
        self.assertIsNone(re.search(r"__ballot_sync\s*\(", body_after_helpers))


class Hy4FlashHisparseGateTests(unittest.TestCase):
    def _make_view(self, **overrides):
        base = dict(
            enable_hisparse=True,
            kv_cache_dtype="fp8_e4m3",
            dcp_size=1,
            pp_size=1,
            page_size=64,
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            enable_two_batch_overlap=False,
            enable_pdmux=False,
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            speculative_algorithm="DFLY",
            speculative_num_draft_tokens=6,
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_adaptive=False,
            enable_multi_layer_eagle=False,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_backend_resolution_allows_flashmla_kv_and_sparse_prefill(self):
        from hcu_sglang.layers.attention import hisparse

        view_default = self._make_view()
        with (
            patch.object(hisparse, "_glm_fp8_enabled", return_value=False),
            patch.object(hisparse, "hy4_flash_enabled", return_value=True),
        ):
            self.assertEqual(
                hisparse.around_backend_resolution(lambda v: {}, view_default),
                {
                    "dsa_prefill_backend": "flashmla_kv",
                    "dsa_decode_backend": "flashmla_kv",
                },
            )
            view_sparse_prefill = self._make_view(
                dsa_prefill_backend="flashmla_sparse",
                dsa_decode_backend="flashmla_kv",
            )
            self.assertEqual(
                hisparse.around_backend_resolution(lambda v: {}, view_sparse_prefill),
                {},
            )
            with self.assertRaisesRegex(ValueError, "does not support DCP"):
                hisparse.around_backend_resolution(
                    lambda v: {}, self._make_view(dcp_size=2)
                )
            with self.assertRaisesRegex(ValueError, "dsa_decode_backend"):
                hisparse.around_backend_resolution(
                    lambda v: {}, self._make_view(dsa_decode_backend="flashmla_sparse")
                )

    def test_scratch_capacity_default_and_override(self):
        from hcu_sglang.layers.attention import hisparse

        with patch.dict("os.environ", {}, clear=False):
            cap = hisparse._hy4_flash_scratch_capacity(
                workspace_capacity=6 * 2048,
                device_buffer_size=4096,
                page_size=64,
                min_scratch_capacity=1024,
            )
            self.assertEqual(cap, 8192)

        with patch.dict(
            "os.environ", {"SGLANG_HISPARSE_SPEC_SCRATCH_CAPACITY": "2048"}
        ):
            cap = hisparse._hy4_flash_scratch_capacity(
                workspace_capacity=6 * 2048,
                device_buffer_size=4096,
                page_size=64,
                min_scratch_capacity=1024,
            )
            self.assertEqual(cap, 2048)

        with patch.dict(
            "os.environ", {"SGLANG_HISPARSE_SPEC_SCRATCH_CAPACITY": "100"}
        ):
            with self.assertRaisesRegex(ValueError, "positive multiple of 64"):
                hisparse._hy4_flash_scratch_capacity(
                    workspace_capacity=6 * 2048,
                    device_buffer_size=4096,
                    page_size=64,
                    min_scratch_capacity=1024,
                )

    def test_extra_bank_start_alternates_within_extra_page(self):
        from hcu_sglang.layers.attention import hisparse

        spec_swap = SimpleNamespace(_double_buffer_extra=True, num_draft_tokens=6)
        coordinator = SimpleNamespace(device_buffer_size=4096)
        self.assertEqual(hisparse._extra_bank_start(spec_swap, coordinator, 0), 4097)
        self.assertEqual(hisparse._extra_bank_start(spec_swap, coordinator, 1), 4103)
        self.assertLessEqual(
            hisparse._extra_bank_start(spec_swap, coordinator, 1) + 6,
            4096 + 64,
        )

    def test_spec_module_overlay_path_exists(self):
        from hcu_sglang.layers.attention import hisparse

        self.assertTrue(hisparse._spec_source().is_file())
        self.assertEqual(hisparse._spec_source().name, "hisparse_spec.cuh")

    def test_validate_feature_combos_accepts_hy4_flash_dfly_and_rejects_bad_width(self):
        from hcu_sglang.layers.attention import hisparse

        fake_model_cfg = SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=2048)
        )
        ok_view = self._make_view(speculative_algorithm="DFLY", speculative_num_draft_tokens=6)
        bad_width_view = self._make_view(speculative_algorithm="DFLY", speculative_num_draft_tokens=9)
        bad_algo_view = self._make_view(speculative_algorithm="EAGLE", speculative_num_draft_tokens=4)

        with (
            patch.object(hisparse, "_glm_fp8_enabled", return_value=False),
            patch.object(hisparse, "hy4_flash_enabled", return_value=True),
            patch("sglang.srt.arg_groups.model_override_base.model_config_of", return_value=fake_model_cfg),
            patch("sglang.srt.arg_groups.model_override_base.resolving_view", return_value=ok_view),
        ):
            self.assertEqual(
                hisparse.around_validate_feature_combos(lambda sa: "ok", object()),
                "ok",
            )

        with (
            patch.object(hisparse, "_glm_fp8_enabled", return_value=False),
            patch.object(hisparse, "hy4_flash_enabled", return_value=True),
            patch("sglang.srt.arg_groups.model_override_base.model_config_of", return_value=fake_model_cfg),
            patch("sglang.srt.arg_groups.model_override_base.resolving_view", return_value=bad_width_view),
        ):
            with self.assertRaisesRegex(ValueError, "2..8"):
                hisparse.around_validate_feature_combos(lambda sa: "ok", object())

        with (
            patch.object(hisparse, "_glm_fp8_enabled", return_value=False),
            patch.object(hisparse, "hy4_flash_enabled", return_value=True),
            patch("sglang.srt.arg_groups.model_override_base.model_config_of", return_value=fake_model_cfg),
            patch("sglang.srt.arg_groups.model_override_base.resolving_view", return_value=bad_algo_view),
        ):
            with self.assertRaisesRegex(ValueError, "only DFLY"):
                hisparse.around_validate_feature_combos(lambda sa: "ok", object())

    def test_logical_kv_pool_capacity_widens_under_hisparse(self):
        from hcu_sglang.models.hyv4_flash.model import _logical_kv_pool_capacity

        plain_pool = SimpleNamespace(size=1024, page_size=64)
        hisparse_pool = SimpleNamespace(size=1024, index_buf_size=4096, page_size=64)
        self.assertEqual(_logical_kv_pool_capacity(plain_pool), 1024 + 128 + 1)
        self.assertEqual(_logical_kv_pool_capacity(hisparse_pool), 4096 + 128 + 1)

    def test_translate_loc_cache_invalidates_on_mapping_mutation(self):
        import torch
        from hcu_sglang.layers.attention import hisparse

        mapping = torch.tensor([0, 10, 20, 30, -1], dtype=torch.int64)
        pool = SimpleNamespace(full_to_hisparse_device_index_mapping=mapping)

        class FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        loc = torch.tensor([1, 2, 3], dtype=torch.int64).as_subclass(FakeCudaTensor)
        calls = []

        def fake_orig(self_pool, idx):
            calls.append(idx.tolist())
            return self_pool.full_to_hisparse_device_index_mapping[idx]

        with (
            patch.object(hisparse, "hy4_flash_enabled", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            r1 = hisparse.around_translate_loc_to_hisparse_device(fake_orig, pool, loc)
            r2 = hisparse.around_translate_loc_to_hisparse_device(fake_orig, pool, loc)
            self.assertEqual(len(calls), 1)
            self.assertEqual(r1.tolist(), [10, 20, 30])
            self.assertIs(r1, r2)

            mapping[2] = 99
            r3 = hisparse.around_translate_loc_to_hisparse_device(fake_orig, pool, loc)
            self.assertEqual(len(calls), 2)
            self.assertEqual(r3.tolist(), [10, 99, 30])

    def test_make_staged_spec_input_supports_dfly(self):
        import torch
        from hcu_sglang.layers.attention import hisparse

        fake_future_map = SimpleNamespace(
            spec_algo=SimpleNamespace(is_dflash_family=lambda: True),
            output_tokens_buf=torch.tensor([11, 22, 33, 44], dtype=torch.int64),
        )
        future_indices = torch.tensor([1, 3], dtype=torch.int64)
        with patch.object(hisparse, "hy4_flash_enabled", return_value=True):
            staged = hisparse.around_make_staged_spec_input(
                lambda self_fm, idx: (_ for _ in ()).throw(AssertionError("should not fall through")),
                fake_future_map,
                future_indices,
            )
        self.assertEqual(staged.future_indices.tolist(), [1, 3])
        self.assertEqual(staged.bonus_tokens.tolist(), [22, 44])

    def test_flashmla_op_routes_adapter_only_on_gfx936(self):
        from hcu_sglang.layers.attention.current_dsa import flashmla_backend

        requested_modules = []

        def fake_import(name):
            requested_modules.append(name)
            return SimpleNamespace(
                flash_mla_with_kvcache=lambda *a, **kw: name,
                get_mla_metadata=lambda *a, **kw: name,
            )

        flashmla_backend._use_hcu_adapter_flashmla.cache_clear()
        with (
            patch.object(flashmla_backend, "import_module", side_effect=fake_import),
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx936:sramecc+:xnack-"),
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("HCU_FLASHMLA_USE_ADAPTER", None)
            flashmla_backend.get_flashmla_op("flash_mla_with_kvcache", is_hcu=True)
        flashmla_backend._use_hcu_adapter_flashmla.cache_clear()
        with (
            patch.object(flashmla_backend, "import_module", side_effect=fake_import),
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx938:sramecc+:xnack-"),
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("HCU_FLASHMLA_USE_ADAPTER", None)
            flashmla_backend.get_flashmla_op("flash_mla_with_kvcache", is_hcu=True)
        flashmla_backend._use_hcu_adapter_flashmla.cache_clear()
        self.assertEqual(
            requested_modules,
            ["sgl_kernel.flash_mla", "flash_mla.flash_mla_interface"],
        )


if __name__ == "__main__":
    unittest.main()
