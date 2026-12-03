"""Optional HY4 DFLY local LM-head top1; BF16 input, FP32 accumulation.

Default off. Validated on gfx938 for M<=16, K=6144. Native path handles
unsupported layouts/shapes. Cross-rank score/id selection stays in model.py.
"""
import logging
import os
import torch
import triton
import triton.language as tl

_ENABLED = os.getenv("SGLANG_HY4_DFLY_FUSED_TOP1", "0") == "1"
_ANNOUNCED = False
_ARCH_OK = None
_LOG = logging.getLogger(__name__)

@triton.jit
def project_top1(H, W, PV, PI, LOGITS, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, SH: tl.constexpr, NT: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, DEBUG: tl.constexpr,
                 PROJECTION_ONLY: tl.constexpr = False):
    tile = tl.program_id(0)
    rm = tl.arange(0, 16)
    rn = tile * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for k0 in range(triton.cdiv(K, BK)):
        kk = k0 * BK + rk
        h = tl.load(H + rm[:, None] * SH + kk[None, :],
                    (rm[:, None] < M) & (kk[None, :] < K), other=0)
        w = tl.load(W + rn[:, None] * K + kk[None, :],
                    (rn[:, None] < N) & (kk[None, :] < K), other=0)
        acc = tl.dot(h, tl.trans(w), acc)
    if not PROJECTION_ONLY:
        score = tl.where(rn[None, :] < N, acc, float('-inf'))
        best = tl.max(score, axis=1)
        idx = tl.min(tl.where((score == best[:, None]) & (rn[None, :] < N),
                             rn[None, :], 2147483647), axis=1)
        tl.store(PV + rm * NT + tile, best, rm < M)
        tl.store(PI + rm * NT + tile, idx, rm < M)
    if DEBUG or PROJECTION_ONLY:
        tl.store(LOGITS + rm[:, None] * N + rn[None, :], acc,
                 (rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _top1_combine(PV, PI, OUT_VAL, OUT_ID, NT: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0)
    t = tl.arange(0, BT)
    vals = tl.load(PV + row * NT + t, t < NT, float('-inf'))
    ids = tl.load(PI + row * NT + t, t < NT, 2147483647)
    best = tl.max(vals, 0)
    winner = tl.min(tl.where(vals == best, ids, 2147483647), 0)
    tl.store(OUT_VAL + row, best)
    tl.store(OUT_ID + row, winner.to(tl.int64))


def local_greedy(hidden, weight):
    global _ANNOUNCED, _ARCH_OK
    if _ARCH_OK is None and _ENABLED and hidden.is_cuda:
        _ARCH_OK = getattr(torch.cuda.get_device_properties(hidden.device), "gcnArchName", "").startswith("gfx938")
    supported = (
        _ENABLED and _ARCH_OK and hidden.ndim == 2 and weight.ndim == 2
        and hidden.is_cuda and weight.device == hidden.device
        and hidden.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        and 1 <= hidden.shape[0] <= 16 and hidden.shape[1] == 6144
        and weight.shape[1] == 6144 and weight.shape[0] > 0
        and hidden.stride(1) == 1 and weight.is_contiguous()
    )
    if not supported:
        return torch.mm(hidden, weight.T, out_dtype=torch.float32).max(dim=-1)
    if not _ANNOUNCED:
        _LOG.warning("HY4 DFLY fused LM-head top1 enabled: BF16/FP32, tile=(16,256,128), Graph-compatible; unsupported shapes use native")
        _ANNOUNCED = True
    m, k = hidden.shape
    n = weight.shape[0]
    nt = triton.cdiv(n, 256)
    partial_val = torch.empty((m, nt), device=hidden.device, dtype=torch.float32)
    partial_id = torch.empty((m, nt), device=hidden.device, dtype=torch.int32)
    val = torch.empty((m,), device=hidden.device, dtype=torch.float32)
    ids = torch.empty((m,), device=hidden.device, dtype=torch.int64)
    project_top1[(nt,)](hidden, weight, partial_val, partial_id, val,
        m, n, k, hidden.stride(0), nt, 256, 128, False,
        num_warps=4, num_stages=1)
    _top1_combine[(m,)](partial_val, partial_id, val, ids, nt,
        triton.next_power_of_2(nt))
    return val, ids
