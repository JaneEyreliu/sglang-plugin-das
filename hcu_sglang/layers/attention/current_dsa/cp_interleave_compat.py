# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSA CP interleave q-split: one call shape across sglang versions.

sglang v0.5.22 exports only the Triton kernel
``dsa_cp_interleave_q_seqs_kernel``; v0.5.23 and v1.0.0 keep the kernel private
(``_dsa_cp_interleave_q_seqs_kernel``) and expose the allocating wrapper
``dsa_cp_interleave_q_seqs``. This leaf module depends on nothing else in the
plugin so both ``dsa_utils`` and the DSA backends can import it at module top.
"""

from __future__ import annotations

try:
    from sglang.kernels.ops.attention.dsa.cp_split import (
        dsa_cp_interleave_q_seqs as _wrapper,
    )
    _kernel = None
except ImportError:
    from sglang.kernels.ops.attention.dsa.cp_split import (
        dsa_cp_interleave_q_seqs_kernel as _kernel,
    )
    _wrapper = None


def dsa_cp_interleave_q_seqs_into(extend_seqs, q_lens, bs_idx, cp_size, cp_rank) -> None:
    """Write this rank's interleaved q split into caller-owned device tensors.

    Shapes follow the upstream kernel contract: ``q_lens`` is
    ``extend_seqs.dtype`` and ``bs_idx`` is ``int32``, one entry per request
    left non-empty. Writing into caller-owned tensors keeps the split
    graph-safe on every sglang version.
    """
    if _wrapper is not None:
        new_q_lens, new_bs_idx = _wrapper(
            extend_seqs, q_lens.numel(), cp_size, cp_rank
        )
        q_lens.copy_(new_q_lens)
        bs_idx.copy_(new_bs_idx)
    else:
        _kernel[(1,)](
            extend_seqs, q_lens, bs_idx, len(extend_seqs), cp_size, cp_rank
        )
