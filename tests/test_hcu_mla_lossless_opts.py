"""Unit tests for bit-exact HCU MLA lossless optimizations."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.mem_cache.mla_strided_fp8_store import (
    can_use_strided_mla_fp8_store,
    strided_mla_fp8_store,
)
from hcu_sglang.layers.attention.current_dsa.concat_mla_hcu import (
    try_concat_mla_hcu,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/HCU required")
class TestHcuMlaLosslessOpts(unittest.TestCase):
    def test_strided_mla_fp8_store_bit_exact_and_graph(self):
        from lightop import kvcache

        torch.manual_seed(42)
        device = "cuda:0"
        for num_tokens in (1, 5, 20, 35):
            latent = torch.randn((num_tokens, 576), dtype=torch.bfloat16, device=device)
            k_nope = latent[:, :512].unsqueeze(1)
            k_rope = latent[:, 512:].unsqueeze(1)
            loc = torch.arange(num_tokens, dtype=torch.int64, device=device)
            if num_tokens > 2:
                loc[-1] = -1  # verify negative loc is skipped safely

            dst_ref = torch.full((num_tokens + 4, 1, 656), 0x5A, dtype=torch.uint8, device=device)
            dst_opt = dst_ref.clone()

            self.assertTrue(can_use_strided_mla_fp8_store(k_nope, k_rope, dst_opt, loc))
            kvcache.fused_quantize_and_store_mla_kv_cache(
                k_nope, k_rope, dst_ref, loc, "fp8_e4m3", 1e-6
            )
            strided_mla_fp8_store(k_nope, k_rope, dst_opt, loc, 1e-6)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(dst_ref, dst_opt),
                f"Byte mismatch for num_tokens={num_tokens}: "
                f"{(dst_ref != dst_opt).sum().item()} bytes differ",
            )

        # Verify HIP Graph capture + replay
        latent = torch.randn((25, 576), dtype=torch.bfloat16, device=device)
        k_nope = latent[:, :512].unsqueeze(1)
        k_rope = latent[:, 512:].unsqueeze(1)
        loc = torch.arange(25, dtype=torch.int64, device=device)
        dst_ref = torch.zeros((32, 1, 656), dtype=torch.uint8, device=device)
        dst_opt = torch.zeros_like(dst_ref)
        kvcache.fused_quantize_and_store_mla_kv_cache(
            k_nope, k_rope, dst_ref, loc, "fp8_e4m3", 1e-6
        )
        strided_mla_fp8_store(k_nope, k_rope, dst_opt, loc, 1e-6)
        torch.cuda.synchronize()
        dst_opt.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            strided_mla_fp8_store(k_nope, k_rope, dst_opt, loc, 1e-6)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(dst_ref, dst_opt))

    def test_strided_mla_fp8_store_env_toggle(self):
        device = "cuda:0"
        latent = torch.randn((4, 576), dtype=torch.bfloat16, device=device)
        dst = torch.zeros((8, 1, 656), dtype=torch.uint8, device=device)
        loc = torch.arange(4, dtype=torch.int64, device=device)
        with patch.dict(os.environ, {"SGLANG_HCU_MLA_STRIDED_FP8_KV_STORE": "0"}):
            self.assertFalse(
                can_use_strided_mla_fp8_store(
                    latent[:, :512].unsqueeze(1), latent[:, 512:].unsqueeze(1), dst, loc
                )
            )

    def test_strided_mla_fp8_store_large_pool_fallback(self):
        from hcu_sglang.mem_cache.mla import _write_lightop
        from lightop import kvcache

        torch.manual_seed(123)
        device = "cuda:0"
        # 5,710,528 * 656 ~= 3.75 GiB (matches layer-split Prefill pool > 2^31 bytes)
        num_slots = 5_710_528
        dst_ref = torch.zeros((num_slots, 1, 656), dtype=torch.uint8, device=device)
        dst_opt = torch.zeros_like(dst_ref)
        indices = torch.tensor(
            [0, 3_273_602, 3_273_603, 3_273_604, 3_500_000, 5_700_000],
            dtype=torch.int64,
            device=device,
        )
        latent = torch.randn((indices.numel(), 576), dtype=torch.bfloat16, device=device)
        k_nope = latent[:, :512].unsqueeze(1)
        k_rope = latent[:, 512:].unsqueeze(1)

        self.assertFalse(can_use_strided_mla_fp8_store(k_nope, k_rope, dst_opt, indices))
        kvcache.fused_quantize_and_store_mla_kv_cache(
            k_nope, k_rope, dst_ref, indices, "fp8_e4m3", 1e-6
        )
        _write_lightop(k_nope, k_rope, dst_opt, indices)
        torch.cuda.synchronize()
        for idx in indices.tolist():
            self.assertTrue(
                torch.equal(dst_ref[idx], dst_opt[idx]),
                f"Mismatch at large-pool slot {idx} (byte offset {idx * 656})",
            )

    def test_try_concat_mla_hcu_bit_exact(self):
        torch.manual_seed(7)
        device = "cuda:0"
        for rows in (1, 5, 20, 25, 35, 64):
            # Strided layout from bmm(64, T, 512).transpose(0, 1) and split of (T, 64, 256)
            q_nope = torch.randn((64, rows, 512), dtype=torch.bfloat16, device=device).transpose(0, 1)
            q_full = torch.randn((rows, 64, 256), dtype=torch.bfloat16, device=device)
            q_rope = q_full[:, :, 192:]
            out = try_concat_mla_hcu(q_nope, q_rope)
            self.assertIsNotNone(out)
            ref = torch.cat([q_nope, q_rope], dim=-1)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, ref), f"Bit mismatch at rows={rows}")

        # Out-of-range rows > 64 or env disabled -> returns None cleanly
        q_big_n = torch.randn((65, 64, 512), dtype=torch.bfloat16, device=device)
        q_big_r = torch.randn((65, 64, 64), dtype=torch.bfloat16, device=device)
        self.assertIsNone(try_concat_mla_hcu(q_big_n, q_big_r))
        with patch.dict(os.environ, {"SGLANG_HCU_CONCAT_MLA_Q_TRITON": "0"}):
            self.assertIsNone(try_concat_mla_hcu(q_big_n[:4], q_big_r[:4]))


    def test_mlp_fuse_silu_mul_quant_bit_exact(self):
        from lightop.activation import fuse_silu_mul_quant, silu_and_mul_opt
        from lightop.quant import per_token_quant_int8

        torch.manual_seed(11)
        device = "cuda:0"
        for rows in (1, 16, 25, 35):
            for inter in (2048, 3072):
                gate_up = torch.randn((rows, inter * 2), dtype=torch.bfloat16, device=device)
                y_ref = torch.empty((rows, inter), dtype=torch.bfloat16, device=device)
                silu_and_mul_opt(y_ref, gate_up)
                q_ref, s_ref = per_token_quant_int8(y_ref)
                q_opt, s_opt = fuse_silu_mul_quant(gate_up)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(q_ref, q_opt), f"INT8 mismatch rows={rows} inter={inter}")
                self.assertTrue(torch.equal(s_ref, s_opt), f"Scale mismatch rows={rows} inter={inter}")

if __name__ == "__main__":
    unittest.main()
