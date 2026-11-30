import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dfly_kv_test", ROOT / "hcu_sglang/speculative_dfly/kv_cache.py")
kv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kv)


def fixture(dim, device="cpu"):
    values = ((torch.arange(73 * 512).reshape(73, 512) % 29 - 14).float() / 4).to(torch.float8_e4m3fn)
    scales = (torch.arange(73 * 4).reshape(73, 4).float() % 11 + 1) / 64
    rope = (torch.arange(73 * (dim - 512)).reshape(73, dim - 512).float() % 17 / 16).to(torch.bfloat16)
    raw = torch.cat((values.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)), dim=-1)
    reference = (values.float().reshape(73, 4, 128) * scales.unsqueeze(-1)).reshape(73, 512).to(torch.bfloat16)
    return raw.unsqueeze(1).to(device), torch.cat((reference, rope), dim=-1).to(device)


class DFlyFP8Tests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "HCU opt-in")
    def test_lightop_request_local_dedup_preserves_causal_rows(self):
        for dim in (512, 576):
            raw, reference = fixture(dim, "cuda")
            indices = torch.full((14, 2176), -1, dtype=torch.int32, device="cuda")
            counts = torch.empty(14, dtype=torch.int32, device="cuda")
            for row in range(14):
                req, position = divmod(row, 7)
                values = [65, 1, 65] + list(range(20 + req * 7, 21 + req * 7 + position))
                indices[row, :len(values)] = torch.tensor(values, device="cuda")
                counts[row] = len(values)
            before = raw.clone()
            original = indices.clone()
            original_counts = counts.clone()
            compact, mapped = kv.gather_draft_kv(raw, indices, dim, tokens_per_request=7, valid_lengths=counts)
            for row in range(14):
                valid = indices[row] >= 0
                torch.testing.assert_close(compact[mapped[row, valid].long(), 0],
                                           reference[indices[row, valid].long()], rtol=0, atol=0)
                self.assertTrue(bool((mapped[row, ~valid] == -1).all()))
            if dim == 576:
                self.assertEqual(int(mapped[0, 0]), int(mapped[1, 0]))
                self.assertNotEqual(int(mapped[0, 0]), int(mapped[7, 0]))
            torch.testing.assert_close(raw, before)
            torch.testing.assert_close(indices, original)
            torch.testing.assert_close(counts, original_counts)

    def test_packed_scales_rope_and_physical_indices(self):
        indices = torch.tensor([[65, 1, -1, 65], [0, 72, 1, -1]], dtype=torch.int32)
        for dim in (512, 576):
            for dtype in (torch.uint8, torch.float8_e4m3fn):
                with self.subTest(dim=dim, dtype=dtype):
                    raw, reference = fixture(dim)
                    before = raw.clone()
                    compact, remapped = kv.gather_draft_kv(raw.view(dtype), indices, dim)
                    for row in range(2):
                        for col in range(4):
                            slot = int(indices[row, col])
                            if slot < 0:
                                self.assertEqual(int(remapped[row, col]), -1)
                            else:
                                torch.testing.assert_close(compact[remapped[row, col], 0], reference[slot], rtol=0, atol=0)
                    self.assertEqual(compact.shape, (4, 1, dim))
                    torch.testing.assert_close(raw, before)
                    self.assertEqual(indices.tolist(), [[65, 1, -1, 65], [0, 72, 1, -1]])

    def test_empty_and_invalid_layout(self):
        raw, _ = fixture(512)
        compact, remapped = kv.gather_draft_kv(raw, torch.empty(0, 9, dtype=torch.int32), 512)
        self.assertEqual(compact.shape, (0, 1, 512))
        self.assertEqual(remapped.shape, (0, 9))
        for cache, dim in ((raw.to(torch.bfloat16), 512), (raw, 576)):
            with self.assertRaises(ValueError):
                kv.gather_draft_kv(cache, torch.zeros(1, 2, dtype=torch.int32), dim)

    @unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "HCU opt-in")
    def test_native_sparse_consumes_fp8_compact_with_original_order(self):
        from hcu_sglang.compat.aiter import bootstrap_aiter_compat
        bootstrap_aiter_compat()
        from hcu_sglang.layers.attention.current_dsa.backend import DeepseekSparseAttnBackend
        for dim in (512, 576):
            raw, reference = fixture(dim, "cuda")
            indices = torch.full((2, 2176), -1, dtype=torch.int32, device="cuda")
            indices[0, :3] = torch.tensor([65, 1, 65], device="cuda")
            indices[1, :3] = torch.tensor([0, 72, 1], device="cuda")
            query = torch.randn(2, 8, dim, device="cuda", dtype=torch.bfloat16) * 0.1
            obj = SimpleNamespace(dfly_fp8_draft=True)
            actual = DeepseekSparseAttnBackend._forward_flashmla_sparse(
                obj, query, raw, 512, indices, dim ** -0.5,
                topk_length=torch.full((2,), 3, dtype=torch.int32, device="cuda"))
            expected = []
            for row in range(2):
                selected = reference[indices[row, :3].long()].float()
                probabilities = torch.softmax(query[row].float() @ selected.T * dim ** -0.5, dim=-1)
                expected.append(probabilities @ selected[:, :512])
            torch.testing.assert_close(actual.float(), torch.stack(expected), rtol=0.025, atol=0.005)


if __name__ == "__main__":
    unittest.main()
