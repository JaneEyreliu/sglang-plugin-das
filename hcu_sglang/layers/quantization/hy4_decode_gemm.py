# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HY4-Flash gfx936 (80 CU) Decode Small-M Triton GEMM, MLA BMM & Glue Fusions.

Ported from PR #295's pure-Triton Split-K decode GEMM design and empirically tuned
via HIP-Graph replay micro-benchmarks on 80-CU gfx936 (BW). Only strictly-winning
shapes (verified numerical parity) are dispatched; all other shapes fall back cleanly.

Environment controls:
  SGLANG_HCU_HY4_DECODE_GEMM=1          Master gate for INT8/BF16/LM-head/BMM kernels
  SGLANG_HCU_HY4_DECODE_BMM_CONCAT=1    Fuse w_kc BMM + q_pe concat into [M, H, 576]
  SGLANG_HCU_HY4_DFLY_DUAL_RMS_CAT=1    Fuse DFLY hidden_correction dual RMSNorm + cat
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl

_warmed: set = set()
_hooks_registered: bool = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def bmm_concat_enabled() -> bool:
    return _env_flag("SGLANG_HCU_HY4_DECODE_GEMM", "1") and _env_flag(
        "SGLANG_HCU_HY4_DECODE_BMM_CONCAT", "1"
    )


def dual_rms_cat_enabled() -> bool:
    return _env_flag("SGLANG_HCU_HY4_DFLY_DUAL_RMS_CAT", "1")


@lru_cache(maxsize=16)
def _supported(device: torch.device) -> bool:
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").partition(":")[0]
    return arch == "gfx936" and props.multi_processor_count == 80


def _enabled(x: torch.Tensor) -> bool:
    return (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and _env_flag("SGLANG_HCU_HY4_DECODE_GEMM", "1")
        and not torch.is_autocast_enabled()
        and torch.cuda.current_device() == x.device.index
        and _supported(x.device)
    )


def _valid(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and tensor.data_ptr() % 16 == 0
    )


def _can_launch(key) -> bool:
    return key in _warmed or not torch.cuda.is_current_stream_capturing()


# =============================================================================
# Strictly-winning gfx936 (80 CU) HIP-Graph tuned config tables
# Tuple format (2D): (BM, BN, BK, SK, warps, stages, order, mi, kpack, waves)
# Tuple format (BMM): (BM, BN, BK, SK, warps, stages, mi, kpack, waves)
# =============================================================================

INT8_CONFIGS = {
    # dsa/dfly o_proj (16x): 31.1 -> 28.5 us
    (48, 3072, 8192):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    # swa linear_gate (30x): 48.5 -> 44.6 us
    (24, 16384, 3072): (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    # dsa/dfly linear_gate (16x): 30.3->21.8, 30.7->21.9, 39.4->25.9 us
    (6, 8192, 3072):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    (12, 8192, 3072):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    (24, 8192, 3072):  (32, 64, 128, 1, 8, 2, 0, 16, 2, 0),
    # swa q_b_proj (30x): 17.8->16.1, 18.2->16.5, 21.3->17.1, 23.2->21.9 us
    (6, 16384, 1024):  (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    (12, 16384, 1024): (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    (24, 16384, 1024): (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (48, 16384, 1024): (32, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    # dsa/dfly q_b_proj (16x): 11.9->9.0, 12.0->9.1, 13.7->9.8, 12.7->11.2 us
    (6, 8192, 1024):   (16, 64, 128, 1, 4, 2, 0, 16, 2, 2),
    (12, 8192, 1024):  (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    (24, 8192, 1024):  (32, 64, 128, 1, 8, 2, 0, 16, 2, 0),
    (48, 8192, 1024):  (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    # shared_experts gate_up (41x): 13.4->12.6, 15.3->12.7 us
    (24, 3072, 3072):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    (48, 3072, 3072):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    # shared_experts down (41x): 8.4->7.8, 9.1->7.9, 10.8->7.9 us
    (12, 3072, 1536):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 2),
    (24, 3072, 1536):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    (48, 3072, 1536):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    # dfly mlp gate_up (5x): 54.1->48.3, 54.7->48.8, 52.9->50.0 us
    (6, 18432, 3072):  (16, 128, 256, 1, 4, 2, 0, 16, 2, 0),
    (12, 18432, 3072): (16, 128, 256, 1, 4, 2, 0, 16, 2, 0),
    (24, 18432, 3072): (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),
    # layer 0 mlp gate_up (1x): 78.9->72.4, 79.6->73.2, 88.2->74.9 us
    (6, 27648, 3072):  (16, 128, 256, 1, 4, 2, 0, 16, 2, 0),
    (12, 27648, 3072): (16, 128, 256, 1, 4, 2, 0, 16, 2, 2),
    (24, 27648, 3072): (32, 128, 256, 1, 4, 2, 0, 16, 2, 0),
    # Intermediate-M (bs=3,5,6,7 -> M=18,30,36,42) for real dynamic P+D
    (18, 3072, 1536):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 9.10->7.78 us
    (30, 3072, 1536):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 9.14->7.82 us
    (36, 3072, 1536):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 11.14->7.78 us
    (42, 3072, 1536):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 11.21->7.84 us
    (18, 3072, 3072):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 13.32->12.63 us
    (30, 3072, 3072):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 13.55->12.58 us
    (36, 3072, 3072):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 15.28->12.66 us
    (42, 3072, 3072):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 15.30->12.69 us
    (18, 3072, 8192):   (32, 64, 256, 2, 4, 2, 0, 16, 2, 0),  # 25.87->25.19 us
    (36, 3072, 8192):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 29.94->27.88 us
    (42, 3072, 8192):   (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 30.11->28.05 us
    (18, 3072, 16384):  (32, 128, 256, 2, 8, 2, 0, 16, 2, 0),  # 48.80->46.52 us
    (36, 3072, 16384):  (64, 128, 256, 2, 8, 2, 0, 16, 2, 0),  # 58.71->52.38 us
    (42, 3072, 16384):  (16, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 58.43->53.00 us
    (18, 8192, 1024):   (32, 64, 128, 1, 8, 2, 0, 16, 2, 0),  # 13.50->9.65 us
    (30, 8192, 1024):   (32, 64, 128, 1, 8, 2, 0, 16, 2, 0),  # 13.76->9.92 us
    (36, 8192, 1024):   (64, 64, 128, 1, 4, 2, 0, 16, 2, 2),  # 12.72->10.56 us
    (42, 8192, 1024):   (64, 64, 128, 1, 4, 2, 0, 16, 2, 2),  # 12.73->10.76 us
    (18, 8192, 3072):   (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 35.16->22.58 us
    (30, 8192, 3072):   (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 40.05->22.88 us
    (36, 8192, 3072):   (64, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 36.45->24.13 us
    (42, 8192, 3072):   (64, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 36.09->24.16 us
    (18, 16384, 1024):  (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),  # 21.09->16.79 us
    (30, 16384, 1024):  (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),  # 21.72->17.18 us
    (36, 16384, 1024):  (64, 128, 128, 1, 4, 2, 0, 16, 2, 2),  # 22.39->19.04 us
    (42, 16384, 1024):  (64, 128, 128, 1, 4, 2, 0, 16, 2, 0),  # 22.86->19.31 us
    (18, 16384, 3072):  (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 48.44->44.67 us
    (30, 16384, 3072):  (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 49.00->45.17 us
    (36, 16384, 3072):  (64, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 49.17->48.05 us
    (42, 16384, 3072):  (64, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 49.62->48.25 us
    (18, 18432, 3072):  (32, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 52.85->49.98 us
    (30, 18432, 3072):  (32, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 53.39->50.68 us
    (36, 18432, 3072):  (64, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 53.76->51.59 us
    (42, 18432, 3072):  (64, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 53.86->51.91 us
    (18, 27648, 3072):  (32, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 87.12->74.62 us
    (30, 27648, 3072):  (32, 128, 256, 1, 4, 2, 0, 16, 2, 0),  # 78.37->75.95 us
    (36, 27648, 3072):  (64, 64, 256, 1, 4, 2, 0, 16, 2, 0),  # 78.57->77.12 us
    (42, 27648, 3072):  (64, 64, 256, 1, 4, 2, 0, 16, 2, 2),  # 79.45->77.87 us
}

BF16_CONFIGS = {
    # fused_qkv_a_proj_with_mqa (47x): 18.6->13.3, 19.6->15.1 us
    (24, 1600, 3072):  (16, 64, 128, 4, 4, 2, 0, 16, 2, 0),
    (48, 1600, 3072):  (16, 64, 128, 2, 4, 2, 0, 16, 2, 0),
    # routed_latent_up (41x): 11.7->10.6, 11.9->10.7, 14.1->12.3, 15.4->12.4 us
    (6, 3072, 1536):   (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),
    (12, 3072, 1536):  (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),
    (24, 3072, 1536):  (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    (48, 3072, 1536):  (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    # routed_latent_down (41x): 17.2->13.1, 17.6->14.9 us
    (24, 1536, 3072):  (16, 64, 128, 4, 4, 2, 0, 16, 2, 0),
    (48, 1536, 3072):  (16, 64, 128, 2, 4, 2, 0, 16, 2, 0),
    # dsa indexer wq_b (12x): 10.7->8.5 us
    (48, 2048, 1024):  (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    # dfly hidden_correction gate_up (5x): M=1 126.2->63.3 us! M=8 66.6->63.7 us
    (1, 6144, 6144):   (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),
    (8, 6144, 6144):   (16, 128, 128, 1, 8, 2, 0, 16, 2, 0),
    # dfly hidden_correction down (5x): 18.7->17.8 us
    (4, 3072, 3072):   (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),
    (8, 3072, 3072):   (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),
    # Intermediate-M (bs=3,5,6,7 & DFLY bs=1..7) for real dynamic P+D
    (18, 1536, 3072):   (16, 64, 128, 4, 4, 2, 0, 16, 2, 0),  # 17.08->12.95 us
    (36, 1536, 3072):   (16, 64, 128, 2, 4, 2, 0, 16, 2, 0),  # 20.30->14.68 us
    (42, 1536, 3072):   (16, 64, 128, 2, 4, 2, 0, 16, 2, 0),  # 18.15->15.01 us
    (18, 1600, 3072):   (32, 32, 128, 4, 4, 2, 0, 16, 2, 0),  # 18.52->13.14 us
    (36, 1600, 3072):   (16, 64, 128, 2, 4, 2, 0, 16, 2, 0),  # 20.47->14.92 us
    (42, 1600, 3072):   (16, 64, 128, 2, 4, 2, 0, 16, 2, 0),  # 19.87->15.08 us
    (18, 2048, 1024):   (32, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 7.85->7.44 us
    (30, 2048, 1024):   (32, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 7.97->7.56 us
    (36, 2048, 1024):   (64, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 10.69->7.98 us
    (42, 2048, 1024):   (64, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 10.78->7.95 us
    (18, 3072, 1536):   (32, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 15.39->11.48 us
    (30, 3072, 1536):   (32, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 14.24->11.72 us
    (36, 3072, 1536):   (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),  # 15.29->12.30 us
    (42, 3072, 1536):   (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),  # 15.37->12.39 us
    (1, 3072, 3072):    (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 18.50->17.84 us
    (2, 3072, 3072):    (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 18.54->17.62 us
    (3, 3072, 3072):    (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 18.58->17.72 us
    (5, 3072, 3072):    (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 18.60->17.74 us
    (6, 3072, 3072):    (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 18.66->17.79 us
    (7, 3072, 3072):    (16, 32, 128, 1, 4, 2, 0, 16, 2, 0),  # 18.61->17.82 us
    (3, 6144, 6144):    (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),  # 112.05->63.84 us
    (5, 6144, 6144):    (16, 128, 128, 1, 8, 2, 0, 16, 2, 0),  # 117.84->63.93 us
    (6, 6144, 6144):    (16, 128, 128, 1, 8, 2, 0, 16, 2, 0),  # 118.26->64.04 us
    (7, 6144, 6144):    (16, 64, 128, 1, 4, 2, 0, 16, 2, 0),  # 67.16->64.13 us
}

FP32_LM_HEAD_CONFIGS = {
    # lm_head BF16->FP32 (1x): 1046 -> 667 us at M=48; ~639-647 us at M=6..24 (err=0.0000!)
    (6, 120832, 3072):  (16, 128, 128, 1, 4, 2, 0, 16, 2, 2),
    (12, 120832, 3072): (16, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (18, 120832, 3072): (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (24, 120832, 3072): (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (30, 120832, 3072): (32, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (36, 120832, 3072): (64, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (42, 120832, 3072): (64, 128, 128, 1, 4, 2, 0, 16, 2, 0),
    (48, 120832, 3072): (64, 128, 128, 1, 4, 2, 0, 16, 2, 0),
}

BMM_VC_CONFIGS = {
    # SWA w_vc (30x): 22.1->18.0, 29.5->21.9 us
    (64, 24, 512, 256): (16, 32, 128, 1, 2, 2, 16, 2, 0),
    (64, 48, 512, 256): (16, 64, 64, 1, 2, 2, 16, 2, 0),
    # DSA/DFLY w_vc (17x): 9.1->8.7, 9.5->9.1, 12.1->10.5, 23.4->12.1 us
    (32, 6, 512, 256):  (16, 32, 64, 1, 2, 2, 16, 2, 0),
    (32, 12, 512, 256): (16, 64, 64, 1, 4, 2, 16, 2, 0),
    (32, 24, 512, 256): (16, 64, 64, 1, 4, 2, 16, 2, 0),
    (32, 48, 512, 256): (16, 64, 64, 1, 2, 2, 16, 2, 0),
    # Intermediate-M (bs=3,5,6,7 -> M=18,30,36,42) for real dynamic P+D
    (64, 18, 512, 256):  (32, 32, 128, 1, 4, 2, 16, 2, 0),  # 25.46->17.08 us
    (64, 30, 512, 256):  (32, 32, 128, 1, 4, 2, 16, 2, 0),  # 23.89->18.39 us
    (64, 36, 512, 256):  (16, 64, 64, 1, 2, 2, 16, 2, 0),  # 28.23->21.01 us
    (64, 42, 512, 256):  (32, 64, 64, 1, 4, 2, 16, 2, 0),  # 29.06->21.68 us
    (32, 18, 512, 256):  (32, 64, 64, 1, 4, 2, 16, 2, 0),  # 14.41->9.81 us
    (32, 30, 512, 256):  (32, 64, 128, 1, 4, 2, 16, 2, 0),  # 16.13->10.75 us
    (32, 36, 512, 256):  (64, 64, 64, 1, 4, 2, 16, 2, 0),  # 22.90->11.22 us
    (32, 42, 512, 256):  (64, 64, 64, 1, 4, 2, 16, 2, 0),  # 23.12->11.72 us
}

BMM_KC_CONFIGS = {
    # SWA w_kc (30x): 14.5->13.2, 15.6->13.6, 20.8->15.6, 27.9->19.5 us (+ fused concat!)
    (64, 6, 192, 512):  (16, 128, 32, 1, 2, 2, 16, 2, 0),
    (64, 12, 192, 512): (16, 64, 64, 1, 4, 2, 16, 2, 0),
    (64, 18, 192, 512): (32, 64, 64, 1, 4, 2, 16, 2, 0),
    (64, 24, 192, 512): (32, 64, 64, 1, 4, 2, 16, 2, 0),
    (64, 30, 192, 512): (32, 64, 64, 1, 4, 2, 16, 2, 0),
    (64, 36, 192, 512): (64, 128, 32, 1, 4, 2, 16, 2, 0),
    (64, 42, 192, 512): (64, 128, 32, 1, 4, 2, 16, 2, 0),
    (64, 48, 192, 512): (64, 128, 32, 1, 4, 2, 16, 2, 0),
    # DSA/DFLY w_kc (17x): 10.9->7.7, 9.1->7.9, 12.0->8.9, 16.3->11.1 us (+ fused concat!)
    (32, 6, 192, 512):  (16, 128, 32, 1, 4, 2, 16, 2, 0),
    (32, 12, 192, 512): (16, 128, 32, 1, 4, 2, 16, 2, 0),
    (32, 18, 192, 512): (32, 64, 32, 1, 2, 2, 16, 2, 0),
    (32, 24, 192, 512): (32, 64, 32, 1, 2, 2, 16, 2, 0),
    (32, 30, 192, 512): (32, 64, 32, 1, 2, 2, 16, 2, 0),
    (32, 36, 192, 512): (32, 128, 32, 1, 4, 2, 16, 2, 0),
    (32, 42, 192, 512): (32, 128, 32, 1, 4, 2, 16, 2, 0),
    (32, 48, 192, 512): (32, 128, 32, 1, 4, 2, 16, 2, 0),
}


# =============================================================================
# Triton Kernels
# =============================================================================

@triton.jit
def _hy4_int8_scaled_gemm_kernel(
    A, B, S, T, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SK: tl.constexpr, ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    z = tl.program_id(1)
    if ORDER == 0:
        px = pid % tl.cdiv(M, BM)
        py = pid // tl.cdiv(M, BM)
    else:
        px = pid // (N // BN)
        py = pid % (N // BN)
    rm = px * BM + tl.arange(0, BM)
    rn = py * BN + tl.arange(0, BN)
    rk = z * BK + tl.arange(0, BK)
    a = A + tl.where(rm < M, rm, 0)[:, None] * K + rk[None, :]
    b = B + rn[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0, tl.int32)
    for _ in range(K // (BK * SK)):
        acc = tl.dot(tl.load(a), tl.load(b), acc, out_dtype=tl.int32)
        a += BK * SK
        b += BK * SK
    if SK == 1:
        sx = tl.load(S + rm, mask=rm < M, other=0.0)
        sw = tl.load(T + rn)
        tl.store(
            Y + rm[:, None] * N + rn[None, :],
            acc.to(tl.float32) * (sx[:, None] * sw[None, :]),
            mask=rm[:, None] < M,
        )
    else:
        tl.store(
            Y + (z * M + rm[:, None]) * N + rn[None, :],
            acc,
            mask=rm[:, None] < M,
        )


@triton.jit
def _hy4_int8_splitk_reduce_scale_kernel(
    X, S, T, Y,
    M, N: tl.constexpr, SK: tl.constexpr, B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.int32)
    for j in tl.static_range(SK):
        acc += tl.load(X + j * M * N + i, mask=i < M * N, other=0)
    sx = tl.load(S + i // N, mask=i < M * N, other=0.0)
    sw = tl.load(T + i % N)
    tl.store(Y + i, acc.to(tl.float32) * (sx * sw), mask=i < M * N)


@triton.jit
def _hy4_bf16_gemm_kernel(
    X, W, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SK: tl.constexpr, ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    z = tl.program_id(1)
    if ORDER == 0:
        px = pid % tl.cdiv(M, BM)
        py = pid // tl.cdiv(M, BM)
    else:
        px = pid // tl.cdiv(N, BN)
        py = pid % tl.cdiv(N, BN)
    rm = px * BM + tl.arange(0, BM)
    rn = py * BN + tl.arange(0, BN)
    rk = z * BK + tl.arange(0, BK)
    a = X + tl.where(rm < M, rm, 0)[:, None] * K + rk[None, :]
    b = W + tl.where(rn < N, rn, 0)[None, :] * K + rk[:, None]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for _ in range(K // (BK * SK)):
        acc = tl.dot(tl.load(a), tl.load(b), acc, input_precision="ieee")
        a += BK * SK
        b += BK * SK
    tl.store(
        Y + (z * M + rm[:, None]) * N + rn[None, :],
        acc,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


@triton.jit
def _hy4_fp32_splitk_reduce_kernel(
    X, Y,
    M, N: tl.constexpr, SK: tl.constexpr, B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(SK):
        acc += tl.load(X + j * M * N + i, mask=i < M * N, other=0.0)
    tl.store(Y + i, acc, mask=i < M * N)


@triton.jit
def _hy4_bf16_mla_bmm_kernel(
    A, W, Y, QPE,
    M,
    stride_ab, stride_am, stride_ak,
    stride_wb, stride_wk, stride_wn,
    stride_yb, stride_ym, stride_yn,
    stride_pb, stride_pm, stride_pd,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FUSE_QPE: tl.constexpr, ROPE_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b_idx = tl.program_id(1)
    n_tiles = N // BN
    px = pid // n_tiles
    py = pid % n_tiles
    rm = px * BM + tl.arange(0, BM)
    rn = py * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + b_idx * stride_ab + tl.where(rm < M, rm, 0)[:, None] * stride_am + rk[None, :] * stride_ak
    w_ptr = W + b_idx * stride_wb + rk[:, None] * stride_wk + rn[None, :] * stride_wn
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for _ in range(K // BK):
        acc = tl.dot(tl.load(a_ptr), tl.load(w_ptr), acc, input_precision="ieee")
        a_ptr += BK * stride_ak
        w_ptr += BK * stride_wk
    y_ptr = Y + b_idx * stride_yb + rm[:, None] * stride_ym + rn[None, :] * stride_yn
    tl.store(y_ptr, acc.to(tl.bfloat16), mask=rm[:, None] < M)
    if FUSE_QPE and py == 0:
        rp = tl.arange(0, ROPE_DIM)
        qpe_ptr = QPE + b_idx * stride_pb + rm[:, None] * stride_pm + rp[None, :] * stride_pd
        qpe_val = tl.load(qpe_ptr, mask=rm[:, None] < M, other=0.0)
        out_pe_ptr = Y + b_idx * stride_yb + rm[:, None] * stride_ym + (N + rp[None, :]) * stride_yn
        tl.store(out_pe_ptr, qpe_val, mask=rm[:, None] < M)


@triton.jit
def _hy4_dual_rms_cat_kernel(
    H, WH, E, WE, OUT,
    stride_h, stride_e, stride_o,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D

    h_val = tl.load(H + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
    wh_val = tl.load(WH + offs, mask=mask, other=0.0).to(tl.float32)
    h_rstd = tl.rsqrt(tl.sum(h_val * h_val, axis=0) / D + eps)
    tl.store(OUT + row * stride_o + offs, (h_val * h_rstd * wh_val).to(tl.bfloat16), mask=mask)

    e_val = tl.load(E + row * stride_e + offs, mask=mask, other=0.0).to(tl.float32)
    we_val = tl.load(WE + offs, mask=mask, other=0.0).to(tl.float32)
    e_rstd = tl.rsqrt(tl.sum(e_val * e_val, axis=0) / D + eps)
    tl.store(OUT + row * stride_o + D + offs, (e_val * e_rstd * we_val).to(tl.bfloat16), mask=mask)


def _triton_opts(mi: int, kpack: int, waves: int) -> dict:
    opts = {}
    if mi:
        opts["matrix_instr_nonkdim"] = mi
    if kpack:
        opts["kpack"] = kpack
    if waves:
        opts["waves_per_eu"] = waves
    return opts


# =============================================================================
# Public Dispatch Entrypoints
# =============================================================================

def try_scaled_mm(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> Optional[torch.Tensor]:
    if not _enabled(x) or x.ndim != 2 or w.ndim != 2 or w.shape[1] != x.shape[1]:
        return None
    m, k = x.shape
    n = w.shape[0]
    cfg = INT8_CONFIGS.get((m, n, k))
    if cfg is None:
        return None
    if not (_valid(x, x.device, torch.int8) and _valid(w, x.device, torch.int8)):
        return None
    if not (_valid(xs, x.device, torch.float32) and _valid(ws, x.device, torch.float32)):
        return None
    if xs.numel() != m or ws.numel() != n:
        return None
    key = (x.device, "int8", m, n, k)
    if not _can_launch(key):
        return None
    bm, bn, bk, sk, warps, stages, order, mi, kpack, waves = cfg
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    target = out if sk == 1 else torch.empty((sk, m, n), device=x.device, dtype=torch.int32)
    grid = (triton.cdiv(m, bm) * (n // bn), sk)
    _hy4_int8_scaled_gemm_kernel[grid](
        x, w, xs, ws, target, m, n, k, bm, bn, bk, sk, order,
        num_warps=warps, num_stages=stages, **_triton_opts(mi, kpack, waves),
    )
    if sk > 1:
        _hy4_int8_splitk_reduce_scale_kernel[(triton.cdiv(m * n, 256),)](
            target, xs, ws, out, m, n, sk, 256, num_warps=2,
        )
    _warmed.add(key)
    return out


def try_linear(
    x: torch.Tensor, w: torch.Tensor, *, fp32_output: bool = False
) -> Optional[torch.Tensor]:
    if not _enabled(x) or x.ndim < 2 or w.ndim != 2 or x.shape[-1] != w.shape[1]:
        return None
    if fp32_output and x.ndim != 2:
        return None
    n, k = w.shape
    if k == 0:
        return None
    m = x.numel() // k
    cfg = (FP32_LM_HEAD_CONFIGS if fp32_output else BF16_CONFIGS).get((m, n, k))
    if cfg is None:
        return None
    if not (_valid(x, x.device, torch.bfloat16) and _valid(w, x.device, torch.bfloat16)):
        return None
    key = (x.device, "fp32" if fp32_output else "bf16", m, n, k)
    if not _can_launch(key):
        return None
    bm, bn, bk, sk, warps, stages, order, mi, kpack, waves = cfg
    out_dtype = torch.float32 if fp32_output else torch.bfloat16
    out = torch.empty((m, n), device=x.device, dtype=out_dtype)
    target = out if sk == 1 else torch.empty((sk, m, n), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)
    _hy4_bf16_gemm_kernel[grid](
        x.view(m, k), w, target, m, n, k, bm, bn, bk, sk, order,
        num_warps=warps, num_stages=stages, **_triton_opts(mi, kpack, waves),
    )
    if sk > 1:
        _hy4_fp32_splitk_reduce_kernel[(triton.cdiv(m * n, 256),)](
            target, out, m, n, sk, 256, num_warps=2,
        )
    _warmed.add(key)
    return out.view(*x.shape[:-1], n)


def try_mla_bmm_kc(
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Compute q_nope[M, H, K] @ w_kc[H, K, N] -> [M, H, N] (or [M, H, N+64] if q_pe given)."""
    if not _enabled(q_nope) or q_nope.ndim != 3 or w_kc.ndim != 3:
        return None
    m, h, k = q_nope.shape
    if w_kc.shape[0] != h or w_kc.shape[1] != k:
        return None
    n = w_kc.shape[2]
    cfg = BMM_KC_CONFIGS.get((h, m, k, n))
    if cfg is None:
        return None
    if (
        q_nope.dtype != torch.bfloat16
        or w_kc.dtype != torch.bfloat16
        or q_nope.device != w_kc.device
        or q_nope.stride(2) != 1
        or q_nope.data_ptr() % 16 != 0
        or w_kc.data_ptr() % 16 != 0
    ):
        return None
    fuse_qpe = q_pe is not None
    rope_dim = 64
    if fuse_qpe:
        if (
            q_pe.ndim != 3
            or q_pe.shape != (m, h, rope_dim)
            or q_pe.dtype != torch.bfloat16
            or q_pe.device != q_nope.device
            or q_pe.stride(2) != 1
        ):
            return None
    key = (q_nope.device, "bmm_kc_cat" if fuse_qpe else "bmm_kc", h, m, k, n)
    if not _can_launch(key):
        return None
    bm, bn, bk, sk, warps, stages, mi, kpack, waves = cfg
    if sk != 1:
        return None
    out_dim = n + rope_dim if fuse_qpe else n
    out = torch.empty((m, h, out_dim), device=q_nope.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm) * (n // bn), h)
    qpe_arg = q_pe if fuse_qpe else out
    spb = q_pe.stride(1) if fuse_qpe else 0
    spm = q_pe.stride(0) if fuse_qpe else 0
    spd = q_pe.stride(2) if fuse_qpe else 0
    _hy4_bf16_mla_bmm_kernel[grid](
        q_nope, w_kc, out, qpe_arg,
        m,
        q_nope.stride(1), q_nope.stride(0), q_nope.stride(2),
        w_kc.stride(0), w_kc.stride(1), w_kc.stride(2),
        out.stride(1), out.stride(0), out.stride(2),
        spb, spm, spd,
        n, k, bm, bn, bk,
        fuse_qpe, rope_dim,
        num_warps=warps, num_stages=stages, **_triton_opts(mi, kpack, waves),
    )
    _warmed.add(key)
    return out


def try_mla_bmm_vc(
    attn_output: torch.Tensor,
    w_vc: torch.Tensor,
    out_mhn: torch.Tensor,
) -> bool:
    """Compute attn_output[M, H, 512] @ w_vc[H, 512, 256] directly into out_mhn[M, H, 256]."""
    if not _enabled(attn_output) or attn_output.ndim != 3 or w_vc.ndim != 3 or out_mhn.ndim != 3:
        return False
    m, h, k = attn_output.shape
    if w_vc.shape[0] != h or w_vc.shape[1] != k:
        return False
    n = w_vc.shape[2]
    if out_mhn.shape != (m, h, n):
        return False
    cfg = BMM_VC_CONFIGS.get((h, m, k, n))
    if cfg is None:
        return False
    if (
        attn_output.dtype != torch.bfloat16
        or w_vc.dtype != torch.bfloat16
        or out_mhn.dtype != torch.bfloat16
        or attn_output.device != w_vc.device
        or attn_output.stride(2) != 1
        or out_mhn.stride(2) != 1
        or attn_output.data_ptr() % 16 != 0
        or w_vc.data_ptr() % 16 != 0
    ):
        return False
    key = (attn_output.device, "bmm_vc", h, m, k, n)
    if not _can_launch(key):
        return False
    bm, bn, bk, sk, warps, stages, mi, kpack, waves = cfg
    if sk != 1:
        return False
    grid = (triton.cdiv(m, bm) * (n // bn), h)
    _hy4_bf16_mla_bmm_kernel[grid](
        attn_output, w_vc, out_mhn, out_mhn,
        m,
        attn_output.stride(1), attn_output.stride(0), attn_output.stride(2),
        w_vc.stride(0), w_vc.stride(1), w_vc.stride(2),
        out_mhn.stride(1), out_mhn.stride(0), out_mhn.stride(2),
        0, 0, 0,
        n, k, bm, bn, bk,
        False, 64,
        num_warps=warps, num_stages=stages, **_triton_opts(mi, kpack, waves),
    )
    _warmed.add(key)
    return True


def try_dual_rms_cat(
    h: torch.Tensor,
    w_h: torch.Tensor,
    e: torch.Tensor,
    w_e: torch.Tensor,
    eps: float,
) -> Optional[torch.Tensor]:
    """Fused torch.cat((RMSNorm(h, w_h), RMSNorm(e, w_e)), dim=-1) for DFLY hidden correction."""
    if (
        not dual_rms_cat_enabled()
        or not h.is_cuda
        or h.ndim != 2
        or e.ndim != 2
        or h.shape != e.shape
        or h.dtype != torch.bfloat16
        or e.dtype != torch.bfloat16
        or w_h.dtype != torch.bfloat16
        or w_e.dtype != torch.bfloat16
        or not h.is_contiguous()
        or not e.is_contiguous()
    ):
        return None
    m, d = h.shape
    if d > 4096:
        return None
    block = triton.next_power_of_2(d)
    key = (h.device, "dual_rms_cat", d)
    if not _can_launch(key):
        return None
    out = torch.empty((m, 2 * d), device=h.device, dtype=torch.bfloat16)
    _hy4_dual_rms_cat_kernel[(m,)](
        h, w_h, e, w_e, out,
        h.stride(0), e.stride(0), out.stride(0),
        float(eps),
        D=d, BLOCK=block,
        num_warps=8 if block >= 2048 else 4,
    )
    _warmed.add(key)
    return out


# =============================================================================
# Hook Registration (UnquantizedLinearMethod.apply + LogitsProcessor._compute_lm_head)
# =============================================================================

def _around_unquantized_linear(original, method, layer, x, bias=None):
    if bias is None and x.dtype == torch.bfloat16 and x.ndim >= 2:
        result = try_linear(x, layer.weight, fp32_output=False)
        if result is not None:
            return result
    return original(method, layer, x, bias)


def _around_compute_lm_head(original, self, hidden_states, lm_head, embedding_bias=None):
    if (
        embedding_bias is None
        and getattr(self, "use_fp32_lm_head", False)
        and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        and hasattr(lm_head, "weight")
        and hidden_states.dtype == torch.bfloat16
        and lm_head.weight.dtype == torch.bfloat16
    ):
        quant_method = getattr(lm_head, "quant_method", None)
        if quant_method is None or type(quant_method).__name__ == "UnquantizedEmbeddingMethod":
            result = try_linear(hidden_states, lm_head.weight, fp32_output=True)
            if result is not None:
                return result
    return original(self, hidden_states, lm_head, embedding_bias)


def register_hooks() -> None:
    global _hooks_registered
    if _hooks_registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
        _around_unquantized_linear,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
        _around_compute_lm_head,
        HookType.AROUND,
    )
    _hooks_registered = True
