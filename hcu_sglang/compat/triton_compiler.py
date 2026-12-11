"""Compatibility helpers to avoid redundant subprocess calls in HCU Triton compilation."""

from __future__ import annotations

import functools
import logging
import os
import subprocess

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=8)
def _cached_rocm_clang_version(clang_path: str) -> str:
    return subprocess.check_output([clang_path, "--version"], encoding="utf-8")


def clear_triton_clang_version_cache() -> None:
    _cached_rocm_clang_version.cache_clear()


def install_triton_compiler_compat() -> bool:
    """Cache ``rocm_clang --version`` across ``HIPBackend`` instances.

    Upstream ``triton.backends.hcu.compiler.HIPBackend.hash`` decorates an
    instance method with ``@functools.lru_cache()``, which includes ``self`` in
    the cache key. Because Triton constructs a fresh ``HIPBackend(target)`` on
    every cache lookup / compile, ``hash()`` misses every time and spawns
    ``rocm_clang --version`` (~10 ms per lookup), causing inter-rank launch
    skew during online batch-size transitions.
    """
    if os.getenv("SGLANG_HCU_TRITON_HASH_CACHE", "1") != "1":
        return False

    try:
        from triton.backends.hcu.compiler import HIPBackend
    except Exception:
        return False

    current_hash = getattr(HIPBackend, "hash", None)
    if current_hash is None or getattr(current_hash, "_hcu_cached_hash", False):
        return False

    def _cached_hip_backend_hash(self) -> str:
        clang_path = str(HIPBackend.path_to_rocm_clang())
        version = _cached_rocm_clang_version(clang_path)
        return f"{version}-{self.target}"

    _cached_hip_backend_hash._hcu_cached_hash = True  # type: ignore[attr-defined]
    _cached_hip_backend_hash._hcu_original_hash = current_hash  # type: ignore[attr-defined]
    HIPBackend.hash = _cached_hip_backend_hash
    return True
