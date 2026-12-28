"""HCU hardware detection (plugin-internal)."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch


logger = logging.getLogger(__name__)

_SUPPORTED_ARCHS = ("gfx936", "gfx938", "gfx928", "gfx92a")
_FP8_ARCHS = ("gfx938",)


# The adapter package, either of its two layouts of hcu_env, or the module itself: an adapter without the
# function falls back to the device properties below; anything else is a broken module and surfaces.
_HCU_ENV_MISSING = frozenset(
    {"hcu_adapter", "hcu_adapter.infra", "hcu_adapter.infra.hcu_env", "hcu_adapter.hcu_env"}
)


def _detection_arch(*, require_arch=False):
    if not getattr(torch.cuda, "is_initialized", lambda: True)():
        try:
            from hcu_sglang.utils.adapter_modules import adapter_module

            return adapter_module("hcu_adapter.infra.hcu_env", "hcu_adapter.hcu_env").arch_name()
        except ModuleNotFoundError as exc:
            if (exc.name or "") not in _HCU_ENV_MISSING:
                raise
    properties = torch.cuda.get_device_properties(0)
    return properties.gcnArchName if require_arch else getattr(properties, "gcnArchName", "")


def has_visible_device() -> bool:
    """Whether a card can be reached from this process.

    SGLang starts its detokenizer workers, its detokenizer router and a
    data-parallel controller with no kernel to run. Where the cards are hidden
    from such a process (the adapter's ``HCU_SGLANG_CPU_WORKER_ISOLATION=1``),
    the plugin's registrations have nothing to bind and their import-time
    device probes fail. What cannot be told counts as visible: the caller then
    registers as before and fails as before.
    """
    try:
        return torch.cuda.device_count() > 0
    except Exception:
        return True


@lru_cache(maxsize=1)
def is_hcu() -> bool:
    if getattr(torch.version, "hip", None) is None:
        return False
    try:
        gcn_arch = _detection_arch()
        if not gcn_arch:
            if getattr(torch.cuda, "is_available", lambda: False)():
                raise RuntimeError("HIP returned an empty gcnArchName for device 0")
            return False
        return any(gfx in gcn_arch for gfx in _SUPPORTED_ARCHS)
    except Exception as e:
        if getattr(torch.cuda, "is_available", lambda: False)():
            raise RuntimeError("Cannot determine the architecture of visible HIP device 0") from e
        logger.warning("HCU detection failed: %s", e)
        return False


@lru_cache(maxsize=1)
def is_hcu_native_fp8_supported() -> bool:
    if not is_hcu() or not torch.version.hip:
        return False
    gcn_arch = _detection_arch(require_arch=True)
    return any(gfx in gcn_arch for gfx in _FP8_ARCHS)


@lru_cache(maxsize=None)
def _supports_fp8(device: torch.device) -> bool:
    if not torch.version.hip or device.type != "cuda":
        return False

    with torch.cuda.device(device), torch.inference_mode():
        size = 128
        ones = torch.ones((size, size), dtype=torch.bfloat16, device=device)
        q = ones.to(torch.float8_e4m3fn)
        scale_a = torch.full((size, 1), 0.5, dtype=torch.float32, device=device)
        scale_b = torch.full((1, size), 0.25, dtype=torch.float32, device=device)
        try:
            output = torch._scaled_mm(
                q, q.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
            )
        except NotImplementedError:
            return False
        except RuntimeError as exc:
            if any(marker in str(exc) for marker in (
                "torch._scaled_mm is only supported on",
                "HIPBLAS_STATUS_NOT_SUPPORTED",
                "CUBLAS_STATUS_NOT_SUPPORTED",
                "could not find valid hipblaslt solution",
            )):
                return False
            raise
        if not torch.all(output == size * 0.5 * 0.25).item():
            raise RuntimeError("FP8 channelwise GEMM capability probe returned an incorrect result")
    return True


def get_gcn_arch(device_id: int = 0) -> str:
    try:
        props = torch.cuda.get_device_properties(device_id)
        return getattr(props, "gcnArchName", "")
    except Exception:
        return ""


@lru_cache(maxsize=1)
def sglang_has_kv_storage() -> bool:
    """Whether the SGLang release routes KV rows and state slots through KVStorage.

    sglang v1.0.0 does and v0.5.22/v0.5.23 do not; the module's presence is the
    release fingerprint (docs/governance.md §6), read without importing SGLang.
    """
    from importlib.util import find_spec

    return find_spec("sglang.srt.mem_cache.static_kv_storage") is not None


def use_qwen4_kv_storage():
    from sglang.srt.environ import envs

    w4a8 = getattr(envs, "SGLANG_HCU_QWEN4_W4A8", None)
    storage = getattr(envs, "SGLANG_HCU_QWEN4_KV_STORAGE", None)
    return (
        (w4a8 is not None and w4a8.get())
        or (storage is not None and storage.get())
    ) and sglang_has_kv_storage()
