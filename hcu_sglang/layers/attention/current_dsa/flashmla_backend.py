# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Optional

import torch


# 厂商 flash_mla .so 只带 gfx93 的镜像：sparse prefill（phase1_hip.cuh:1701）、
# decode 的调度元数据（get_decoding_sched_meta.hip:161）、decode 主 kernel 在 gfx936
# 上全是 "no kernel image is available"。adapter-das 的 sgl_kernel 包提供了同名同签名
# 且支持 attn_sink 的实现（torch emu，V32 打包 FP8 也读得懂），HCU 上这三个入口都改走它。
_HCU_ADAPTER_OPS = {
    "flash_mla_sparse_fwd": "sgl_kernel.flash_mla_sparse",
    "get_mla_metadata": "sgl_kernel.flash_mla",
    "flash_mla_with_kvcache": "sgl_kernel.flash_mla",
}


def get_flashmla_op(name: str, *, is_hcu: bool) -> Callable[..., Any]:
    if is_hcu and name in _HCU_ADAPTER_OPS:
        module_name = _HCU_ADAPTER_OPS[name]
    else:
        module_name = "flash_mla.flash_mla_interface" if is_hcu else "sgl_kernel.flash_mla"
    return getattr(import_module(module_name), name)


@dataclass(frozen=True)
class DSAFlashMLAMetadata:
    """Metadata needed only by FlashMLA.

    CUDA FlashMLA stores scheduler metadata in tensors. HCU FlashMLA stores it
    in a mutable backend object and initializes the object's tensor fields on
    the first kernel invocation.
    """

    flashmla_metadata: Any
    num_splits: Optional[torch.Tensor]

    def slice(self, sli) -> DSAFlashMLAMetadata:
        return DSAFlashMLAMetadata(
            flashmla_metadata=self.flashmla_metadata,
            num_splits=(None if self.num_splits is None else self.num_splits[sli]),
        )

    def copy_(self, other: DSAFlashMLAMetadata) -> None:
        if isinstance(self.flashmla_metadata, torch.Tensor) and isinstance(
            other.flashmla_metadata, torch.Tensor
        ):
            self.flashmla_metadata.copy_(other.flashmla_metadata)
        else:
            object.__setattr__(self, "flashmla_metadata", other.flashmla_metadata)

        if isinstance(self.num_splits, torch.Tensor) and isinstance(
            other.num_splits, torch.Tensor
        ):
            self.num_splits.copy_(other.num_splits)
        else:
            object.__setattr__(self, "num_splits", other.num_splits)


def can_fuse_flashmla_metadata(
    *metadatas: Optional[DSAFlashMLAMetadata],
) -> bool:
    return all(
        metadata is not None
        and isinstance(metadata.flashmla_metadata, torch.Tensor)
        and isinstance(metadata.num_splits, torch.Tensor)
        for metadata in metadatas
    )


def refresh_flashmla_metadata(
    destination: DSAFlashMLAMetadata,
    source: DSAFlashMLAMetadata,
    sli,
    *,
    is_hcu: bool,
) -> DSAFlashMLAMetadata:
    """Return the metadata wrapper the next forward must retain.

    Tensor metadata is refreshed in-place so captured data pointers stay
    stable. HCU scheduler objects carry shape-bound mutable state, so callers
    must retain the fresh source object instead of mutating a sliced temporary
    wrapper that the forward never reads.
    """

    if is_hcu:
        return source
    destination_view = destination.slice(sli)
    destination_view.copy_(source)
    return destination_view


def wrap_flashmla_metadata_result(
    result: tuple[Any, Optional[torch.Tensor]], *, is_hcu: bool
) -> DSAFlashMLAMetadata:
    flashmla_metadata, num_splits = result
    if is_hcu:
        num_splits = getattr(flashmla_metadata, "num_splits", num_splits)
    return DSAFlashMLAMetadata(
        flashmla_metadata=flashmla_metadata,
        num_splits=num_splits,
    )
