import logging
import os
from typing import Optional

import torch

from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)


def _hcu_enabled() -> bool:
    from sglang.srt.environ import envs

    if not envs.SGLANG_HCU_AUTO_NUMA_BIND.get():
        return False
    try:
        return is_hcu()
    except Exception:
        return False


def _hcu_pci_bdf(device_id: int) -> Optional[str]:
    try:
        raw = torch.cuda.get_device_properties(device_id).pci_bus_id
    except Exception as e:
        logger.warning(
            "HCU: cannot read pci_bus_id for logical device %s (%s); "
            "pass --numa-node explicitly",
            device_id,
            e,
        )
        return None
    if raw is None:
        return None
    if isinstance(raw, str) and raw.count(":") == 2:
        return raw.lower()
    try:
        bus = int(str(raw), 0)
    except (TypeError, ValueError):
        logger.warning(
            "HCU: unusable pci_bus_id %r for logical device %s", raw, device_id
        )
        return None
    bdf = f"0000:{bus:02x}:00.0"
    if not os.path.isdir(f"/sys/bus/pci/devices/{bdf}"):
        logger.warning(
            "HCU: %s (from pci_bus_id=%s, logical %s) not found in sysfs; "
            "pass --numa-node explicitly",
            bdf,
            bus,
            device_id,
        )
        return None
    return bdf


def _query_numa_node_for_hcu(device_id: int):
    from sglang.srt.utils.numa_utils import _read_pci_numa_node

    bdf = _hcu_pci_bdf(device_id)
    if bdf is None:
        return []
    nodes = _read_pci_numa_node(bdf)
    if not nodes:
        logger.warning(
            "HCU: PCI device %s (logical %s) reports no NUMA affinity; "
            "check /sys/bus/pci/devices/%s/numa_node",
            bdf,
            device_id,
            bdf,
        )
    return nodes


def around_is_numa_available(original_fn, *args, **kwargs) -> bool:
    if is_hcu():
        if not _hcu_enabled():
            return False
        from sglang.srt.utils import numa_utils as upstream

        prev = upstream._is_cuda
        upstream._is_cuda = True
        try:
            return original_fn(*args, **kwargs)
        finally:
            upstream._is_cuda = prev
    return original_fn(*args, **kwargs)


def around_query_numa_node_for_gpu(original_fn, device_id: int):
    if is_hcu():
        if _hcu_enabled():
            return _query_numa_node_for_hcu(device_id)
        return []
    return original_fn(device_id)


def around_create_numactl_executable(original_fn, numactl_args: str, *args, **kwargs):
    if is_hcu() and _hcu_enabled():
        logger.info(
            "NUMA bind: args=[%s] allowed_cpus=%d",
            numactl_args,
            len(os.sched_getaffinity(0)),
        )
    return original_fn(numactl_args, *args, **kwargs)


def register_hooks() -> None:
    if not _hcu_enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.utils.numa_utils._is_numa_available",
        around_is_numa_available,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.utils.numa_utils._query_numa_node_for_gpu",
        around_query_numa_node_for_gpu,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.utils.numa_utils._create_numactl_executable",
        around_create_numactl_executable,
        HookType.AROUND,
    )
