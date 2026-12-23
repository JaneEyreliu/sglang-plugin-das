# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Native intra-node 8-GPU HIP IPC Low-Latency All-to-All v2 for HCU W4A8 MoE.

Eliminates 1536<->2048 padding, masked_hidden_copy, return_recv_hook double-launch,
and internode_ll RDMA overhead when all EP ranks reside on one full-mesh HSW node.
v2 adds 3-slot ping-pong double-buffering (reducing barriers from 3->2 per layer),
single-pass register quantization, and 4-way pipelined PULL Combine.
100% HIP Graph capture & replay safe via static hipMalloc IPC buffers and GPU-resident
monotonically-incrementing epoch counters + GPU-resident last_slot guard.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import logging
import os
import socket
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_MODULE_NAME = "hcu_sglang_ipc_ll"
_SRC_FILE = Path(__file__).resolve().with_name("csrc") / "hcu_ipc_ll.cu"
_EXT_MODULE = None
_BUFFER_CACHE: Dict[Tuple, "HcuIpcLLBuffer"] = {}
_INTRA_NODE_OK_CACHE: Dict[int, bool] = {}


def _rocm_home() -> Path:
    return Path(
        os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or "/opt/dtk"
    ).resolve()


def _detect_arch() -> str:
    if torch.cuda.is_available():
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
        base = arch.split(":", 1)[0]
        if base.startswith("gfx"):
            return base
    return "gfx936"


def load_ipc_ll_extension():
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE

    arch = _detect_arch()
    rocm_home = _rocm_home()
    compiler = rocm_home / "bin" / "hipcc"
    if not compiler.is_file():
        compiler = rocm_home / "bin" / "aicc"
    if not compiler.is_file():
        raise RuntimeError(f"Neither hipcc nor aicc found under {rocm_home}/bin")

    src_hash = hashlib.sha256(_SRC_FILE.read_bytes()).hexdigest()[:16]
    meta = {
        "arch": arch,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "py": sysconfig.get_config_var("SOABI"),
        "src_hash": src_hash,
    }
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:20]
    cache_root = Path(
        os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    ).expanduser() / "hcu_sglang" / "ipc-ll"
    cache_root.mkdir(parents=True, exist_ok=True)
    out_dir = cache_root / key
    so_path = out_dir / f"{_MODULE_NAME}.so"

    if not so_path.is_file():
        lock_path = Path(tempfile.gettempdir()) / f"hcu_ipc_ll_{key}.lock"
        with lock_path.open("a") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            if not so_path.is_file():
                out_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="hcu-ipc-ll-", dir=str(cache_root)) as tmpdir:
                    env = os.environ.copy()
                    env.update(
                        ROCM_HOME=str(rocm_home),
                        PYTORCH_ROCM_ARCH=arch,
                        PYTORCH_NVCC=str(compiler),
                    )
                    tmp_so = str(so_path) + f".tmp.{os.getpid()}"
                    build_script = (
                        "import os, shutil\n"
                        "from torch.utils.cpp_extension import load\n"
                        "mod = load(\n"
                        f"    name={_MODULE_NAME!r},\n"
                        f"    sources=[{str(_SRC_FILE)!r}],\n"
                        f"    build_directory={tmpdir!r},\n"
                        "    extra_cflags=['-O3'],\n"
                        f"    extra_cuda_cflags=['-O3', '-std=c++17', '--offload-arch={arch}'],\n"
                        "    with_cuda=True,\n"
                        "    verbose=False,\n"
                        ")\n"
                        f"shutil.copyfile(mod.__file__, {tmp_so!r})\n"
                        f"os.replace({tmp_so!r}, {str(so_path)!r})\n"
                    )
                    subprocess.run([sys.executable, "-c", build_script], env=env, check=True)
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MODULE = mod
    return mod


def is_single_node_ipc_available(group: dist.ProcessGroup) -> bool:
    gid = id(group)
    cached = _INTRA_NODE_OK_CACHE.get(gid)
    if cached is not None:
        return cached
    world_size = dist.get_world_size(group)
    if world_size < 2 or world_size > 8:
        _INTRA_NODE_OK_CACHE[gid] = False
        return False
    hostnames = [None] * world_size
    dist.all_gather_object(hostnames, socket.gethostname(), group=group)
    if len(set(hostnames)) != 1:
        _INTRA_NODE_OK_CACHE[gid] = False
        return False
    try:
        ext = load_ipc_ll_extension()
        local_ok = bool(ext.enable_peer_access(world_size))
    except Exception as exc:
        logger.warning("HcuIpcLL init failed, falling back to DeepEP: %s", exc)
        local_ok = False
    ok_list = [None] * world_size
    dist.all_gather_object(ok_list, local_ok, group=group)
    all_ok = all(ok_list)
    _INTRA_NODE_OK_CACHE[gid] = all_ok
    if all_ok and dist.get_rank(group) == 0:
        num_slots = 3 if os.environ.get("SGLANG_HCU_IPC_LL_DOUBLE_BUF", "1") != "0" else 1
        logger.info(
            "HcuIpcLL v2 intra-node HIP IPC All-to-All enabled (world_size=%d, slots=%d)",
            world_size,
            num_slots,
        )
    return all_ok


class HcuIpcLLBuffer:
    """Static hipMalloc IPC workspace shared across all MoE layers on one node."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden_size: int,
        num_experts: int,
        num_max_dispatch_tokens_per_rank: int,
        router_topk: int,
        num_slots: int = 3,
    ):
        self.ext = load_ipc_ll_extension()
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        assert self.num_experts % self.world_size == 0
        self.num_local_experts = self.num_experts // self.world_size
        self.max_tokens = int(num_max_dispatch_tokens_per_rank)
        self.cap = self.max_tokens * self.world_size
        self.router_topk = int(router_topk)
        self.num_slots = max(1, int(num_slots))
        self.device = torch.device("cuda", torch.cuda.current_device())

        # Shared barrier flags & local sync scalars (uncached, monotonically increasing)
        self.barrier_flags, h_bf = self.ext.alloc_ipc_tensor(
            [self.world_size], 2, True
        )
        self.local_epoch, _ = self.ext.alloc_ipc_tensor([1], 2, True)
        self.local_cta_arrived, _ = self.ext.alloc_ipc_tensor([1], 2, True)
        self.last_slot, _ = self.ext.alloc_ipc_tensor([1], 2, True)
        self.last_slot.fill_(-1)

        # Allocate per-slot uncached IPC buffers
        # dtype codes: 0=int8, 1=int32, 2=int64, 3=fp32, 4=bf16
        self.recv_x_i8_slots: List[torch.Tensor] = []
        self.recv_scales_slots: List[torch.Tensor] = []
        self.recv_count_slots: List[torch.Tensor] = []
        self.combine_in_bf16_slots: List[torch.Tensor] = []
        self.dst_slots_list: List[torch.Tensor] = []
        slot_handles = []

        for _ in range(self.num_slots):
            rx, h_rx = self.ext.alloc_ipc_tensor(
                [self.num_local_experts, self.cap, self.hidden_size], 0, True
            )
            rs, h_rs = self.ext.alloc_ipc_tensor(
                [self.num_local_experts, self.cap, 1], 3, True
            )
            rc, h_rc = self.ext.alloc_ipc_tensor(
                [self.num_local_experts], 1, True
            )
            ci, h_ci = self.ext.alloc_ipc_tensor(
                [self.num_local_experts, self.cap, self.hidden_size], 4, True
            )
            ds = torch.empty(
                (self.max_tokens, self.router_topk), dtype=torch.int32, device=self.device
            )
            self.recv_x_i8_slots.append(rx)
            self.recv_scales_slots.append(rs)
            self.recv_count_slots.append(rc)
            self.combine_in_bf16_slots.append(ci)
            self.dst_slots_list.append(ds)
            slot_handles.append((h_rx, h_rs, h_rc, h_ci))

        my_handles = (h_bf, slot_handles)
        all_handles = [None] * self.world_size
        dist.all_gather_object(all_handles, my_handles, group=group)

        self._opened_ptrs = []
        p_bf = []
        for r in range(self.world_size):
            if r == self.rank:
                p_bf.append(self.barrier_flags.data_ptr())
            else:
                ptr = self.ext.open_ipc_handle(all_handles[r][0])
                p_bf.append(ptr)
                self._opened_ptrs.append(ptr)
        self.peer_barrier_ptrs = torch.tensor(p_bf, dtype=torch.int64, device=self.device)

        self.peer_recv_x_ptrs_slots: List[torch.Tensor] = []
        self.peer_recv_scale_ptrs_slots: List[torch.Tensor] = []
        self.peer_recv_count_ptrs_slots: List[torch.Tensor] = []
        self.peer_combine_in_ptrs_slots: List[torch.Tensor] = []

        for s in range(self.num_slots):
            p_rx, p_rs, p_rc, p_ci = [], [], [], []
            for r in range(self.world_size):
                if r == self.rank:
                    p_rx.append(self.recv_x_i8_slots[s].data_ptr())
                    p_rs.append(self.recv_scales_slots[s].data_ptr())
                    p_rc.append(self.recv_count_slots[s].data_ptr())
                    p_ci.append(self.combine_in_bf16_slots[s].data_ptr())
                else:
                    hrx, hrs, hrc, hci = all_handles[r][1][s]
                    for lst, h in ((p_rx, hrx), (p_rs, hrs), (p_rc, hrc), (p_ci, hci)):
                        ptr = self.ext.open_ipc_handle(h)
                        lst.append(ptr)
                        self._opened_ptrs.append(ptr)
            self.peer_recv_x_ptrs_slots.append(torch.tensor(p_rx, dtype=torch.int64, device=self.device))
            self.peer_recv_scale_ptrs_slots.append(torch.tensor(p_rs, dtype=torch.int64, device=self.device))
            self.peer_recv_count_ptrs_slots.append(torch.tensor(p_rc, dtype=torch.int64, device=self.device))
            self.peer_combine_in_ptrs_slots.append(torch.tensor(p_ci, dtype=torch.int64, device=self.device))

        self._next_slot = 0
        self._active_slot = 0
        dist.barrier(group=group)

    @property
    def combine_in_bf16(self) -> torch.Tensor:
        return self.combine_in_bf16_slots[self._active_slot]

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
    ):
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        if topk_ids.dtype != torch.int64:
            topk_ids = topk_ids.to(torch.int64)
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        T = hidden_states.shape[0]
        assert T <= self.max_tokens, f"T={T} exceeds max_tokens={self.max_tokens}"

        slot = self._next_slot
        self._active_slot = slot
        self._next_slot = (slot + 1) % self.num_slots

        self.ext.launch_dispatch(
            hidden_states,
            topk_ids,
            self.peer_recv_x_ptrs_slots[slot],
            self.peer_recv_scale_ptrs_slots[slot],
            self.peer_recv_count_ptrs_slots[slot],
            self.dst_slots_list[slot][:T],
            self.local_epoch,
            self.local_cta_arrived,
            self.peer_barrier_ptrs,
            self.last_slot,
            slot,
            self.num_local_experts,
            self.cap,
            self.rank,
            self.world_size,
        )
        return (
            self.recv_x_i8_slots[slot],
            self.recv_scales_slots[slot],
            self.recv_count_slots[slot],
        )

    def dispatch_push(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
    ):
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        if topk_ids.dtype != torch.int64:
            topk_ids = topk_ids.to(torch.int64)
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        T = hidden_states.shape[0]
        assert T <= self.max_tokens, f"T={T} exceeds max_tokens={self.max_tokens}"

        slot = self._next_slot
        self._active_slot = slot
        self._next_slot = (slot + 1) % self.num_slots

        self.ext.launch_dispatch_push(
            hidden_states,
            topk_ids,
            self.peer_recv_x_ptrs_slots[slot],
            self.peer_recv_scale_ptrs_slots[slot],
            self.peer_recv_count_ptrs_slots[slot],
            self.dst_slots_list[slot][:T],
            self.local_epoch,
            self.local_cta_arrived,
            self.peer_barrier_ptrs,
            self.last_slot,
            slot,
            self.num_local_experts,
            self.cap,
            self.rank,
            self.world_size,
        )
        return (
            self.recv_x_i8_slots[slot],
            self.recv_scales_slots[slot],
            self.recv_count_slots[slot],
        )

    def dispatch_wait(self) -> None:
        self.ext.launch_dispatch_wait(
            self.local_epoch,
            self.peer_barrier_ptrs,
            self.rank,
            self.world_size,
        )

    def combine(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        post_scale: float = 1.0,
    ) -> torch.Tensor:
        slot = self._active_slot
        ci_buf = self.combine_in_bf16_slots[slot]
        if hidden_states.data_ptr() != ci_buf.data_ptr():
            if not getattr(self, "_warned_copy_fallback", False):
                self._warned_copy_fallback = True
                logger.warning(
                    "HcuIpcLL combine fallback copy triggered! slot=%d src=%s dst=%s",
                    slot,
                    tuple(hidden_states.shape),
                    tuple(ci_buf.shape),
                )
            ci_buf.copy_(hidden_states)
        if topk_ids.dtype != torch.int64:
            topk_ids = topk_ids.to(torch.int64)
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        if topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.to(torch.float32)
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()
        T = topk_ids.shape[0]
        out = torch.empty((T, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.ext.launch_combine(
            self.peer_combine_in_ptrs_slots[slot],
            topk_ids,
            topk_weights,
            self.dst_slots_list[slot][:T],
            out,
            self.recv_count_slots[slot],
            self.local_epoch,
            self.local_cta_arrived,
            self.peer_barrier_ptrs,
            self.last_slot,
            slot,
            float(post_scale),
            self.num_local_experts,
            self.cap,
            self.rank,
            self.world_size,
        )
        return out


def get_ipc_ll_buffer(
    group: dist.ProcessGroup,
    hidden_size: int,
    num_experts: int,
    num_max_dispatch_tokens_per_rank: int,
    router_topk: int,
) -> Optional[HcuIpcLLBuffer]:
    if os.environ.get("SGLANG_HCU_IPC_LL_ALL2ALL", "0") != "1":
        return None
    if not is_single_node_ipc_available(group):
        return None
    num_slots = 3 if os.environ.get("SGLANG_HCU_IPC_LL_DOUBLE_BUF", "1") != "0" else 1
    key = (
        id(group),
        int(hidden_size),
        int(num_experts),
        int(num_max_dispatch_tokens_per_rank),
        int(router_topk),
        num_slots,
    )
    buf = _BUFFER_CACHE.get(key)
    if buf is None:
        buf = HcuIpcLLBuffer(
            group=group,
            hidden_size=hidden_size,
            num_experts=num_experts,
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
            router_topk=router_topk,
            num_slots=num_slots,
        )
        _BUFFER_CACHE[key] = buf
    return buf
