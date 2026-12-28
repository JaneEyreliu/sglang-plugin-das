"""PD aux single-sender: keep only the attn-CP rank 0 aux write.

Upstream ``MooncakeKVManager.send_aux`` lets every CP rank write the same aux
slot. Under CP>1 all ranks hold the same aux content (prefill CP materializes
global token order before the slot is filled), so the duplicate writes land on
one destination address and several DMA engines contend for the same
cacheline. On HCU that contention has been observed to surface as a PCIe SERR
followed by a platform reset.

Opt-in, default off: ``SGLANG_HCU_PD_AUX_SINGLE_SENDER=1``. The predicate is
``_should_skip_cp_replicated_state_transfer``, the same one upstream already
uses for CP-replicated state, so layer-split, cp-tp group sharing, page-sharded
KV and HCU sharded KDA state keep every owner sending.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _switch_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HCU_PD_AUX_SINGLE_SENDER.get()


def _tcp_aux_mode() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get()


def around_send_aux(original_fn, self, req, prefill_aux_index, dst_aux_ptrs):
    if not _switch_on() or _tcp_aux_mode():
        return original_fn(self, req, prefill_aux_index, dst_aux_ptrs)

    should_skip = getattr(self, "_should_skip_cp_replicated_state_transfer", None)
    if should_skip is not None and should_skip():
        return 0

    return original_fn(self, req, prefill_aux_index, dst_aux_ptrs)


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager.send_aux",
        around_send_aux,
        HookType.AROUND,
    )
