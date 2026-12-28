from __future__ import annotations

import os
from pathlib import Path


def decode_rail_env(rails: str) -> dict[str, str]:
    names = [name.strip() for name in rails.split(",")]
    if len(names) != 8 or len(set(names)) != 8 or not all(names):
        raise ValueError("Expected eight distinct DeepEP RDMA devices per node")
    for name in names:
        if "/" in name or name in (".", ".."):
            raise ValueError(f"Invalid DeepEP RDMA device {name!r}")
        port = Path("/sys/class/infiniband") / name / "ports/1/state"
        if not port.is_file() or not port.read_text().startswith("4:"):
            raise ValueError(f"DeepEP RDMA device {name!r} needs an active port 1")
    if (
        os.getenv("ROCSHMEM_IPC_MNVL", "0") != "0"
        or os.getenv("DEEP_EP_NORMAL_MNVL", "0") != "0"
        or os.getenv("ROCSHMEM_DISABLE_IPC", "0") != "0"
        or os.getenv("ROCSHMEM_BACKEND", "gda") != "gda"
        or os.getenv("ROCSHMEM_GDA_RAIL_ONLY", "1") != "1"
        or os.getenv("ROCSHMEM_TOPO_FILE_FORCE")
    ):
        raise ValueError("DeepEP decode rails require GDA with local IPC and automatic topology")
    return {
        "ROCSHMEM_ALLOWED_IBV_DEVICES": ",".join(names),
        "ROCSHMEM_GDA_RAIL_ONLY": "1",
    }
