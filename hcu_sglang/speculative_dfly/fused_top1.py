"""Optional HY4 DFLY local LM-head top1; BF16 or per-row INT8 shadow weight, FP32 accumulation.

Validated on gfx938 (K=6144) and gfx936 (K=3072) for M<=16. Native path handles
unsupported layouts/shapes. Cross-rank score/id selection stays in model.py.
"""
import logging
import os
import torch
import triton
import triton.language as tl

_ENABLED = os.getenv("SGLANG_HY4_DFLY_FUSED_TOP1", "1") == "1"
_INT8_ENABLED = os.getenv("SGLANG_HY4_DFLY_FUSED_TOP1_INT8", "1") == "1"
_ANNOUNCED = False
_ARCH_NAME = None
_LOG = logging.getLogger(__name__)
# Cache per-row INT8 shadow of draft-only LM-head weight keyed by (data_ptr, shape, device, version)
_INT8_WEIGHT_CACHE = {}


@triton.jit
def _quant_rows_i8(H, H_Q, H_S, M: tl.constexpr, K: tl.constexpr,
                   SH: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    rk = tl.arange(0, BK)
    max_val = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        vals = tl.load(H + row * SH + kk, mask=kk < K, other=0.0).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(tl.abs(vals), axis=0))
    scale = tl.maximum(max_val, 1e-8) / 127.0
    inv_scale = 1.0 / scale
    tl.store(H_S + row, scale)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        vals = tl.load(H + row * SH + kk, mask=kk < K, other=0.0).to(tl.float32)
        q = tl.floor(vals * inv_scale + 0.5)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(H_Q + row * K + kk, q, mask=kk < K)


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
def project_top1_i8(H_Q, H_S, W_Q, W_S, PV, PI, M: tl.constexpr, N: tl.constexpr,
                    K: tl.constexpr, SH: tl.constexpr, NT: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    rm = tl.arange(0, 16)
    rn = tile * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.int32)
    m_mask = rm[:, None] < M
    n_mask = rn[:, None] < N
    h_ptrs = H_Q + rm[:, None] * SH + rk[None, :]
    w_ptrs = W_Q + rn[:, None] * K + rk[None, :]
    for _ in range(0, K, BK):
        h = tl.load(h_ptrs, mask=m_mask, other=0)
        w = tl.load(w_ptrs, mask=n_mask, other=0, eviction_policy="evict_first")
        acc = tl.dot(h, tl.trans(w), acc)
        h_ptrs += BK
        w_ptrs += BK
    ws = tl.load(W_S + rn, mask=rn < N, other=0.0)
    hs = tl.load(H_S + rm, mask=rm < M, other=0.0)
    facc = acc.to(tl.float32) * (hs[:, None] * ws[None, :])
    score = tl.where(rn[None, :] < N, facc, float('-inf'))
    best = tl.max(score, axis=1)
    idx = tl.min(tl.where((score == best[:, None]) & (rn[None, :] < N),
                         rn[None, :], 2147483647), axis=1)
    tl.store(PV + rm * NT + tile, best, mask=rm < M)
    tl.store(PI + rm * NT + tile, idx, mask=rm < M)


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


def _get_or_build_i8_weight(weight: torch.Tensor):
    key = (weight.data_ptr(), tuple(weight.shape), weight.device, weight._version)
    cached = _INT8_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    # Keep cache bounded (only 1 LM-head per device)
    _INT8_WEIGHT_CACHE.clear()
    n, k = weight.shape
    w_absmax = weight.abs().max(dim=1).values.float().clamp(min=1e-8)
    w_scale = (w_absmax / 127.0).contiguous()
    w_q = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    chunk = 16384
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        wf = weight[s:e].float()
        w_q[s:e] = (wf / w_scale[s:e, None]).round().clamp(-127, 127).to(torch.int8)
    cached = (w_q, w_scale)
    _INT8_WEIGHT_CACHE[key] = cached
    return cached


def local_greedy(hidden, weight):
    global _ANNOUNCED, _ARCH_NAME
    if _ARCH_NAME is None and _ENABLED and hidden.is_cuda:
        _ARCH_NAME = getattr(torch.cuda.get_device_properties(hidden.device), "gcnArchName", "") or ""
    arch_ok = bool(_ARCH_NAME) and (_ARCH_NAME.startswith("gfx938") or _ARCH_NAME.startswith("gfx936"))
    k = hidden.shape[1] if hidden.ndim == 2 else 0
    supported = (
        _ENABLED and arch_ok and hidden.ndim == 2 and weight.ndim == 2
        and hidden.is_cuda and weight.device == hidden.device
        and hidden.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        and 1 <= hidden.shape[0] <= 16 and k in (3072, 6144)
        and weight.shape[1] == k and weight.shape[0] > 0
        and hidden.stride(1) == 1 and weight.is_contiguous()
    )
    if not supported:
        return torch.mm(hidden, weight.T, out_dtype=torch.float32).max(dim=-1)

    m = hidden.shape[0]
    n = weight.shape[0]

    # Per-row INT8 shadow weight cuts draft-only LM-head HBM traffic 2x (742MB -> 371MB)
    # while target verification stays 100% lossless BF16.
    if _INT8_ENABLED and (k % 256 == 0):
        i8_pair = _get_or_build_i8_weight(weight)
        if i8_pair is not None:
            w_q, w_s = i8_pair
            if not _ANNOUNCED:
                _LOG.warning(
                    "HY4 DFLY fused LM-head top1 enabled (INT8 shadow): arch=%s K=%d N=%d, tile=(16,128,256), warps=8, stages=2, Graph-compatible",
                    _ARCH_NAME, k, n,
                )
                _ANNOUNCED = True
            h_q = torch.empty((m, k), device=hidden.device, dtype=torch.int8)
            h_s = torch.empty((m,), device=hidden.device, dtype=torch.float32)
            _quant_rows_i8[(m,)](hidden, h_q, h_s, m, k, hidden.stride(0), 1024, num_warps=4)
            # On gfx936 (64KB LDS), default (128, 256, stages=2) uses 73.7KB LDS > 64KB!
            bn = int(os.getenv("SGLANG_HY4_DFLY_TOP1_BN", "128"))
            bk = int(os.getenv("SGLANG_HY4_DFLY_TOP1_BK", "256"))
            nw = int(os.getenv("SGLANG_HY4_DFLY_TOP1_WARPS", "8"))
            ns = int(os.getenv("SGLANG_HY4_DFLY_TOP1_STAGES", "2"))
            nt = triton.cdiv(n, bn)
            partial_val = torch.empty((m, nt), device=hidden.device, dtype=torch.float32)
            partial_id = torch.empty((m, nt), device=hidden.device, dtype=torch.int32)
            val = torch.empty((m,), device=hidden.device, dtype=torch.float32)
            ids = torch.empty((m,), device=hidden.device, dtype=torch.int64)
            project_top1_i8[(nt,)](
                h_q, h_s, w_q, w_s, partial_val, partial_id,
                m, n, k, k, nt, bn, bk,
                num_warps=nw, num_stages=ns,
            )
            _top1_combine[(m,)](partial_val, partial_id, val, ids, nt, triton.next_power_of_2(nt))
            return val, ids

    num_warps = 8 if (_ARCH_NAME.startswith("gfx936") and k == 3072) else 4
    if not _ANNOUNCED:
        _LOG.warning(
            "HY4 DFLY fused LM-head top1 enabled: arch=%s K=%d BF16/FP32, tile=(16,256,128), warps=%d, Graph-compatible",
            _ARCH_NAME, k, num_warps,
        )
        _ANNOUNCED = True
    nt = triton.cdiv(n, 256)
    partial_val = torch.empty((m, nt), device=hidden.device, dtype=torch.float32)
    partial_id = torch.empty((m, nt), device=hidden.device, dtype=torch.int32)
    val = torch.empty((m,), device=hidden.device, dtype=torch.float32)
    ids = torch.empty((m,), device=hidden.device, dtype=torch.int64)
    project_top1[(nt,)](hidden, weight, partial_val, partial_id, val,
        m, n, k, hidden.stride(0), nt, 256, 128, False,
        num_warps=num_warps, num_stages=1)
    _top1_combine[(m,)](partial_val, partial_id, val, ids, nt,
        triton.next_power_of_2(nt))
    return val, ids
