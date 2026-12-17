"""Prefill LPM scheduling fast-paths for long-context chunked prefill.

1. HCU_SKIP_LPM_ON_FULL_CHUNK (default=1):
   Skip redundant SchedulePolicy.calc_priority(waiting_queue) on continuation steps
   where self.chunked_req already fills chunked_prefill_size and zero waiting
   requests can be admitted.

2. HCU_FAST_LPM_PREFIX_MATCH (default=1):
   On admission steps where _compute_prefix_matches DOES run, avoid:
   (a) O(128K) Python list concatenation `r.origin_input_ids + r.output_ids` when
       `r.output_ids` is empty (100% of Prefill waiting requests);
   (b) inserting entire 128K-token lists into the ephemeral `waiting_queue_radix_tree`
       which only tests `device_prefix_len >= IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD`
       (bounding the simulated-tree probe key to `max(2048, 2 * threshold)` produces
       the exact same deprioritization set in ~1/60th the CPU time).
"""

from __future__ import annotations

import logging
import os
from typing import List, Set

logger = logging.getLogger(__name__)
_registered = False
_logged_skip_once = False
_logged_fast_once = False


def _should_skip_calc_priority(scheduler) -> bool:
    if os.environ.get("HCU_SKIP_LPM_ON_FULL_CHUNK", "1") == "0":
        return False
    req = getattr(scheduler, "chunked_req", None)
    if req is None:
        return False
    wq = getattr(scheduler, "waiting_queue", None)
    if not wq:
        return False
    chunk_size = getattr(scheduler, "chunked_prefill_size", None)
    if not chunk_size or chunk_size <= 0:
        return False
    if getattr(scheduler, "dynamic_chunk_sizer", None) is not None:
        return False
    policy = getattr(scheduler, "policy", None)
    if policy is None:
        return False
    p_enum = getattr(policy, "policy", None)
    if getattr(p_enum, "name", "") == "SHORTEST_PREFILL_FIRST":
        return False
    prefix_len = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
    full_len = len(req.origin_input_ids) + len(req.output_ids)
    rem_tokens = full_len - prefix_len
    return rem_tokens >= chunk_size


def around_get_new_batch_prefill_raw(orig, self, *args, **kwargs):
    global _logged_skip_once
    skip = _should_skip_calc_priority(self)
    if not skip:
        return orig(self, *args, **kwargs)
    policy = self.policy
    if not _logged_skip_once:
        logger.info(
            "HCU_SKIP_LPM_ON_FULL_CHUNK active: skipping redundant calc_priority on full chunked_req steps"
        )
        _logged_skip_once = True
    policy._hcu_skip_calc_priority_once = True
    try:
        return orig(self, *args, **kwargs)
    finally:
        policy._hcu_skip_calc_priority_once = False


def around_calc_priority(orig, self, *args, **kwargs):
    if getattr(self, "_hcu_skip_calc_priority_once", False):
        self._hcu_skip_calc_priority_once = False
        return None
    return orig(self, *args, **kwargs)


def around_compute_prefix_matches(orig, self, waiting_queue: List, policy) -> Set[int]:
    global _logged_fast_once
    if os.environ.get("HCU_FAST_LPM_PREFIX_MATCH", "1") == "0":
        return orig(self, waiting_queue, policy)
    if not waiting_queue:
        return set()
    try:
        from sglang.srt.environ import envs
        from sglang.srt.managers.schedule_policy import (
            IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD,
            IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
            match_kv_cache,
            zero_match_result,
        )
        from sglang.srt.mem_cache.base_prefix_cache import (
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey
    except Exception:
        return orig(self, waiting_queue, policy)

    if not _logged_fast_once:
        logger.info("HCU_FAST_LPM_PREFIX_MATCH active: zero-copy origin_input_ids + bounded simulated-tree probe")
        _logged_fast_once = True

    temporary_deprioritized: Set[int] = set()
    self.waiting_queue_radix_tree.reset()
    force_miss = envs.SGLANG_RADIX_FORCE_MISS.get()
    probe_cap = max(2048, int(IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD) * 2)

    for r in waiting_queue:
        prefix_ids = r.origin_input_ids if not r.output_ids else (r.origin_input_ids + r.output_ids)
        extra_key = r.extra_key
        cache_salt = r.cache_salt
        match_kv_cache(r, self.tree_cache, prefix_ids)

        if r.prefix_len <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
            probe_ids = prefix_ids if len(prefix_ids) <= probe_cap else prefix_ids[:probe_cap]
            probe_key = RadixKey(
                token_ids=probe_ids,
                extra_key=extra_key,
                cache_salt=cache_salt,
            )
            match_result = self.waiting_queue_radix_tree.match_prefix(
                MatchPrefixParams(key=probe_key)
            )
            if force_miss:
                match_result = zero_match_result(
                    self.waiting_queue_radix_tree, match_result, extra_key=extra_key
                )
            if match_result.device_prefix_len >= IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD:
                temporary_deprioritized.add(r.rid)
            else:
                self.waiting_queue_radix_tree.insert(InsertParams(key=probe_key))
    return temporary_deprioritized


def register_hooks() -> None:
    global _registered
    if _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
        around_get_new_batch_prefill_raw,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority",
        around_calc_priority,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.schedule_policy.SchedulePolicy._compute_prefix_matches",
        around_compute_prefix_matches,
        HookType.AROUND,
    )
    _registered = True
