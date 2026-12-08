"""CP guard for MooncakeKVManager.send_aux (port of the 0.5.18 fix).

With attention CP > 1 every CP rank owns the same aux slot. Only cp_rank 0
pushes aux data; the remaining ranks report success without sending, so they
do not race on decode's metadata slot.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def around_send_aux(original_fn, self, req, prefill_aux_index, dst_aux_ptrs):
    from sglang.srt.environ import envs

    attn_cp_size = int(getattr(self, "attn_cp_size", 1) or 1)
    attn_cp_rank = int(getattr(self, "attn_cp_rank", 0) or 0)
    if (
        attn_cp_size > 1
        and attn_cp_rank != 0
        and not envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get()
    ):
        if not getattr(self, "_hcu_send_aux_cp_skip_logged", False):
            try:
                self._hcu_send_aux_cp_skip_logged = True
            except AttributeError:
                pass
            logger.info(
                "hcu: skip aux send on cp_rank=%d/%d (only cp_rank 0 sends aux)",
                attn_cp_rank,
                attn_cp_size,
            )
        return 0
    return original_fn(self, req, prefill_aux_index, dst_aux_ptrs)
