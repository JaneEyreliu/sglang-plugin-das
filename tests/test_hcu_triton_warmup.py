"""Tests for HCU Triton HIPBackend.hash caching and DFLY allocator Triton warmup."""

from __future__ import annotations

import subprocess
import time
from types import SimpleNamespace

import pytest
import torch

from hcu_sglang.compat.triton_compiler import (
    clear_triton_clang_version_cache,
    install_triton_compiler_compat,
)


def test_triton_hip_backend_hash_caches_clang_version(monkeypatch):
    try:
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
    except Exception:
        pytest.skip("triton.backends.hcu.compiler not available")

    # Restore original hash if already installed so we can compare exact output.
    orig_hash = getattr(HIPBackend.hash, "_hcu_original_hash", HIPBackend.hash)
    HIPBackend.hash = orig_hash
    clear_triton_clang_version_cache()

    target = GPUTarget("hcu", "gfx938", 64)
    expected = HIPBackend(target).hash()

    installed = install_triton_compiler_compat()
    assert installed is True
    # Idempotent second install returns False.
    assert install_triton_compiler_compat() is False

    calls = []
    real_check_output = subprocess.check_output

    def _counting_check_output(cmd, *args, **kwargs):
        calls.append(tuple(cmd))
        return real_check_output(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", _counting_check_output)
    clear_triton_clang_version_cache()

    results = [HIPBackend(target).hash() for _ in range(10)]
    assert all(r == expected for r in results)
    assert len(calls) == 1, f"Expected 1 clang --version call across 10 HIPBackend instances, got {len(calls)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU/CUDA GPU")
def test_dfly_allocator_triton_warmup_eliminates_bs_transition_compiles(monkeypatch):
    import triton.compiler.compiler as triton_compiler
    from sgl_kernel import kvcacheio
    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
    from sglang.srt.mem_cache.allocation import assign_req_to_token_pool_func
    from hcu_sglang.speculative_dfly.worker import DFlyWorkerV2

    # Ensure Triton clang hash cache is active.
    install_triton_compiler_compat()

    # Force Triton path for assign_req_to_token_pool & assign_extend_cache_locs as in D_s3.sh
    monkeypatch.setenv("SGLANG_ASSIGN_REQ_TO_TOKEN_POOL", "0")
    monkeypatch.setenv("SGLANG_ASSIGN_EXTEND_CACHE_LOCS", "0")

    device = torch.device("cuda:0")
    pool_len = 65536
    page_size = 64
    width = 7
    max_bs = 8

    dummy_worker = SimpleNamespace(
        device=device,
        block_size=width,
        _max_rows=max_bs * width,
        model_runner=SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((2, pool_len), dtype=torch.int32, device=device)
            ),
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=page_size,
                sglang_kvalloc_kernel=True,
            ),
        ),
    )

    # Run startup warmup
    DFlyWorkerV2._warmup_allocator_triton_kernels(dummy_worker)

    # Now instrument both triton.compiler.compiler.compile and subprocess.check_output
    compile_calls = []
    real_compile = triton_compiler.compile

    def _spy_compile(*args, **kwargs):
        compile_calls.append(args[0] if args else None)
        return real_compile(*args, **kwargs)

    subproc_calls = []
    real_check_output = subprocess.check_output

    def _spy_check_output(cmd, *args, **kwargs):
        subproc_calls.append(tuple(cmd))
        return real_check_output(cmd, *args, **kwargs)

    monkeypatch.setattr(triton_compiler, "compile", _spy_compile)
    monkeypatch.setattr(subprocess, "check_output", _spy_check_output)

    req_to_token = dummy_worker.model_runner.req_to_token_pool.req_to_token
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    # Simulate live online bs transitions: 1 -> 2 -> 3 -> 4 -> 5 -> 8
    for bs in (1, 2, 3, 4, 5, 8):
        pre_lens = torch.zeros((bs,), dtype=torch.int64, device=device)
        seq_lens_pg = torch.full((bs,), page_size, dtype=torch.int64, device=device)
        last_loc = torch.full((bs,), -1, dtype=torch.int64, device=device)
        free_pages = torch.arange(bs, dtype=torch.int64, device=device)
        out_indices = torch.empty((bs * page_size,), dtype=torch.int64, device=device)
        kvcacheio.hcu_alloc_extend_kernel(
            pre_lens_ptr=pre_lens,
            seq_lens_ptr=seq_lens_pg,
            last_loc_ptr=last_loc,
            free_page_ptr=free_pages,
            out_indices=out_indices,
            bs=bs,
            page_size=page_size,
        )

        req_pool_indices = torch.zeros((bs,), dtype=torch.int64, device=device)
        cur_kv_lens = torch.zeros((bs,), dtype=torch.int32, device=device)
        nxt_kv_lens = torch.full((bs,), width, dtype=torch.int32, device=device)
        out_cache_loc = torch.arange(bs * width, dtype=torch.int64, device=device)
        assign_req_to_token_pool_func(
            req_pool_indices,
            req_to_token,
            cur_kv_lens,
            nxt_kv_lens,
            out_cache_loc,
            bs,
        )

        seq_lens = torch.zeros((bs,), dtype=torch.int64, device=device)
        gathered = assign_extend_cache_locs_func(
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            start_offset=seq_lens,
            end_offset=seq_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=device,
        )
        assert gathered.shape == (bs * width,)

    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[test_dfly_allocator_triton_warmup] bs=(1,2,3,4,5,8) x3 kernels elapsed={elapsed_ms:.2f} ms")

    assert len(compile_calls) == 0, f"Unexpected Triton compiles during bs transitions: {compile_calls}"
    assert len(subproc_calls) == 0, f"Unexpected subprocess calls during bs transitions: {subproc_calls}"
