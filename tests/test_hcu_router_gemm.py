"""Unit & HIP-Graph tests for HCU Split-K MFMA router GEMM and swiglu expect_m."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hcu_sglang.layers.moe.hcu_router_gemm import (
    can_use_hcu_router_gemm,
    hcu_router_gemm,
    resolve_bf16_router_weight,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU/CUDA GPU")
def test_resolve_bf16_router_weight_exact_vs_true_fp32():
    device = torch.device("cuda:0")
    w_bf16 = torch.randn((256, 6144), dtype=torch.bfloat16, device=device)

    # Exact BF16 upcast to FP32 (HY4 checkpoint behavior)
    gate_exact = SimpleNamespace(weight=w_bf16.float())
    resolved = resolve_bf16_router_weight(gate_exact)
    assert resolved is not None
    assert resolved.dtype == torch.bfloat16
    assert torch.equal(resolved, w_bf16)
    # Second call hits cache
    assert resolve_bf16_router_weight(gate_exact) is resolved

    # True FP32 weight (not representable in BF16) must return None
    w_true_fp32 = w_bf16.float() + 1e-6
    gate_fp32 = SimpleNamespace(weight=w_true_fp32)
    assert resolve_bf16_router_weight(gate_fp32) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU/CUDA GPU")
@pytest.mark.parametrize("m", [7, 14, 28, 35, 56, 64])
def test_hcu_router_gemm_accuracy_and_topk(m):
    device = torch.device("cuda:0")
    torch.manual_seed(42 + m)
    x = torch.randn((m, 6144), dtype=torch.bfloat16, device=device)
    w = torch.randn((256, 6144), dtype=torch.bfloat16, device=device) * 0.02
    ref = F.linear(x.float(), w.float())

    assert can_use_hcu_router_gemm(x, w)
    out = hcu_router_gemm(x, w)
    assert out.dtype == torch.float32
    assert out.shape == (m, 256)
    max_diff = (out - ref).abs().max().item()
    assert max_diff < 1e-4, f"max_diff={max_diff}"
    assert torch.equal(out.topk(8, dim=-1).indices, ref.topk(8, dim=-1).indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU/CUDA GPU")
def test_hcu_router_gemm_hip_graph_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(123)
    m, n, k = 35, 256, 6144
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.02
    x_buf = torch.randn((m, k), dtype=torch.bfloat16, device=device)

    # Warmup outside graph
    _ = hcu_router_gemm(x_buf, w)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_buf = hcu_router_gemm(x_buf, w)
    torch.cuda.synchronize()

    # Replay with brand-new inputs
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        x_new = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        x_buf.copy_(x_new)
        g.replay()
        torch.cuda.synchronize()
        ref = F.linear(x_new.float(), w.float())
        max_diff = (y_buf - ref).abs().max().item()
        assert max_diff < 1e-4, f"graph replay seed={seed} max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU/CUDA GPU")
def test_swiglu_clamp_quant_ep_expect_m_64_bit_exact():
    from lightop.activation import fuse_silu_mul_clamp_quant_ep

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    x = torch.randn((32, 256, 4096), dtype=torch.bfloat16, device=device)
    mask_m = torch.full((32,), 3, dtype=torch.int32, device=device)
    mask_m[0] = 120
    mask_m[5] = 85

    q_ref, s_ref = fuse_silu_mul_clamp_quant_ep(x, 10.0, mask_m, expect_m=4)
    q_opt, s_opt = fuse_silu_mul_clamp_quant_ep(x, 10.0, mask_m, expect_m=64)
    # Compare only valid rows [0 : mask_m[e]] for each expert
    for e in range(32):
        cnt = int(mask_m[e].item())
        assert torch.equal(q_opt[e, :cnt], q_ref[e, :cnt]), f"q mismatch at expert {e}"
        assert torch.equal(s_opt[e, :cnt], s_ref[e, :cnt]), f"scale mismatch at expert {e}"
