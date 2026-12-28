# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import functools

import torch

from sglang.srt.layers.attention.dsa.utils import (
    resolve_paged_mqa_logits_metadata_fn as native_resolver,
)
from hcu_sglang.utils import detection


def lightop_planner(get_paged_mqa_logits_metadata):
    """Hand lightop the context lengths as the one-dimensional int32 vector its native op takes.

    The host passes a (batch, 1) column (backend.py builds it through _to_2d_context_lens); the
    lightop of the 1.0.0 image answers that with "paged MQA metadata requires a contiguous GPU
    int32 vector". Any other shape reaches lightop as it is.
    """
    @functools.wraps(get_paged_mqa_logits_metadata)
    def planner(context_lens: torch.Tensor, block_kv: int, num_sms: int) -> torch.Tensor:
        if context_lens.dim() == 2 and context_lens.shape[1] == 1:
            context_lens = context_lens.reshape(-1)
        return get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms)

    return planner


def resolve_paged_mqa_logits_metadata_fn():
    if detection.is_hcu():
        from lightop.attention import get_paged_mqa_logits_metadata

        return lightop_planner(get_paged_mqa_logits_metadata)
    return native_resolver()
