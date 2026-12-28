from __future__ import annotations

import dataclasses
import types
from contextvars import ContextVar
from typing import Optional
import torch
from sglang.srt.mem_cache import base_prefix_cache as B
from sglang.srt.mem_cache import unified_radix_cache as U
from sglang.srt.mem_cache.unified_cache.components import swa as W
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from hcu_sglang.utils.detection import is_hcu

@dataclasses.dataclass
class _MatchPrefixParams:
    """Unified parameters for match_prefix across different cache types"""

    key: RadixKey

    # Mamba specific
    cow_mamba: bool = False
    req: Optional[Req] = None
    # Match only the full-attention component. Decode-side DSV4 prompt
    # donation intentionally leaves SWA tombstones while retaining reusable
    # full-attention pages.
    return_full_match: bool = False

@dataclasses.dataclass
class _InsertParams:
    """Unified parameters for insert across different cache types"""

    key: Optional[RadixKey] = None
    value: Optional[torch.Tensor] = None

    # Mamba specific
    mamba_value: Optional[torch.Tensor] = None
    # The ping-pong slot prepare picked; cleanup keeps that same slot.
    mamba_keep_idx: Optional[int] = None

    # DSV4 NPU C128 sidecar pages, one page id per physical C128 page group.
    c128_value: Optional[torch.Tensor] = None

    # SWA specific
    prev_prefix_len: int = 0
    swa_branching_seqlen: Optional[int] = None
    force_leaf_creation: bool = False

    # General
    component_evicted_seqlens: dict[ComponentType, int] = dataclasses.field(
        default_factory=dict, kw_only=True
    )
    # The inserting request already inserted [0, here) (req.kv.cache_inserted_len);
    # only the nodes past it count a hit, so a request counts each node once.
    inserted_len: int = 0
    priority: int = 0
    session_id: Optional[str] = None
    track_adopted_ranges: bool = False

    # Logical-page KV sharding: rotation base of the chain the inserted
    # values belong to (stamped onto new tree nodes; None when sharding is
    # off). See UnifiedTreeNode.rotation_base.
    rotation_base: Optional[int] = None

    def get_evicted_seqlen(self, component_type: ComponentType) -> int:
        return self.component_evicted_seqlens.get(component_type, 0)

    def set_evicted_seqlen(self, component_type: ComponentType, length: int) -> None:
        self.component_evicted_seqlens[component_type] = length

class _BaseMethods:
    def evict_sliding_windows(
        self, req: Req, pre_len: int, *, eviction_interval: int = 1
    ) -> None:
        """Slide request-owned windows at the scheduler's safe eviction frontier."""
        from sglang.srt.mem_cache.common import free_swa_out_of_window_slots

        free_swa_out_of_window_slots(
            req,
            pre_len,
            sliding_window_size=self.swa_retain_window,
            page_size=self.page_size,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            supports_prefix_sharing=self.supports_prefix_sharing(),
            retain_floor=self.swa_retain_floor(req),
            eviction_interval=eviction_interval,
        )

    def swa_reprefill_tail_tokens(self, req=None) -> int:
        # Caches whose matched SWA is not reusable as is override this.
        return 0


# SGLang v1.0.0 carries the eviction walk that stops at the first sufficient victim itself
# (evict_until(satisfied=...), _evict(demand=, satisfied=)); the copies of evict_for_alloc / _evict /
# _evict_components the plugin bound for it are not carried here any more: the host's entry points serve.
class _UnifiedMethods:
    def swa_reprefill_tail_tokens(self, req=None) -> int:
        """Tokens at the end of a matched prefix to re-prefill because their SWA
        cannot be reused as is.

        unified_kv keeps SWA in a per-request ring (state_slot/pos) the tree never
        stores, so a reused window would read another request's stale slots; a
        host pool restores exact contents instead. Decoder SWA bounded replay
        writes late-layer window KV only for an extend's tail rows, so a matched
        prefix may lack it; a streaming turn borrowing its own record has it.
        """
        try:
            from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
                is_unified_kv_triton,
            )
        except ImportError:
            from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
                is_unified_kv_triton,
            )

        swa = self.components.get(ComponentType.SWA)
        if swa is None or not swa.sliding_window_size:
            return 0
        if self.decoder_swa_bounded_replay and not self.session.will_lend_record(req):
            return swa.sliding_window_size
        if not is_unified_kv_triton():
            return 0
        if self.tree_core.has_swa_host_pool:
            return 0
        return swa.sliding_window_size



class _SwaMethods:
    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        # Unfinished requests can already have an SWA-evicted prefix; preserve
        # that boundary so insertion creates a tombstone instead of live SWA KV.
        insert_params.set_evicted_seqlen(
            self.component_type, req.kv.get_evicted_seqlen(self.component_type)
        )
        insert_params.force_leaf_creation = getattr(
            req, "force_radix_leaf_creation", False
        )

        # A recurrent checkpoint must stay attached to its exact token prefix.
        # Let MambaComponent select the insertion length for hybrid caches.
        if self.cache.is_mamba_enabled:
            return None

        branching_seqlen = req.swa_branching_seqlen
        if branching_seqlen is None or branching_seqlen <= req.kv.cache_protected_len:
            return None

        # An EAGLE key with N bigrams spans N + 1 raw tokens.
        effective_cache_len = branching_seqlen + int(self.tree_core.is_eagle)
        if effective_cache_len > token_ids_len:
            return None

        # Record the logical SWA branch boundary for insertion.
        insert_params.swa_branching_seqlen = branching_seqlen
        return effective_cache_len

_REGISTERED = False
_active_checkpoint = ContextVar("hcu_radix_checkpoint", default=None)


def around_checkpoint_into_tree(original, cache, req, *, up_to: int, **kwargs):
    if (
        not getattr(cache, "decoder_swa_bounded_replay", False)
        or cache.is_mamba_enabled
        or not req.kv.cache_protected_len
    ):
        return original(cache, req, up_to=up_to, **kwargs)

    token = _active_checkpoint.set((cache, req))
    try:
        return original(cache, req, up_to=up_to, **kwargs)
    finally:
        _active_checkpoint.reset(token)


def around_match_tree(original, cache, params):
    active = _active_checkpoint.get()
    if (
        active is not None
        and active[0] is cache
        and active[1] is params.req
        and len(params.key) == params.req.kv.cache_protected_len
        and not params.return_full_match
        and cache.swa_reprefill_tail_tokens(params.req)
    ):
        params = dataclasses.replace(params, return_full_match=True)
    return original(cache, params)


def _bind(source, module, owner, name):
    fn = types.FunctionType(source.__code__, vars(module), name,
                            source.__defaults__, source.__closure__)
    fn.__kwdefaults__ = source.__kwdefaults__
    fn.__annotations__ = source.__annotations__
    fn.__qualname__ = owner.__qualname__ + "." + name
    return fn


def _extend_schema(native, source):
    for field in dataclasses.fields(source):
        if field.name not in native.__dataclass_fields__ and field.default is not dataclasses.MISSING:
            setattr(native, field.name, field.default)
    for name in ("__init__", "__repr__", "__eq__"):
        setattr(native, name, source.__dict__[name])
    native.__dataclass_fields__ = source.__dataclass_fields__.copy()
    native.__annotations__ = source.__annotations__.copy()
    native.__match_args__ = source.__match_args__


def register_hooks():
    global _REGISTERED
    if not is_hcu():
        return
    from hcu_sglang.mem_cache import cache_index_views
    cache_index_views.register_hooks()
    if _REGISTERED:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache"
    HookRegistry.register(f"{target}.checkpoint_into_tree", around_checkpoint_into_tree, HookType.AROUND)
    HookRegistry.register(f"{target}._match_tree", around_match_tree, HookType.AROUND)
    _extend_schema(B.MatchPrefixParams, _MatchPrefixParams)
    _extend_schema(B.InsertParams, _InsertParams)
    for module, owner, source in (
        (B, B.BasePrefixCache, _BaseMethods),
        (U, U.UnifiedRadixCache, _UnifiedMethods),
        (W, W.SWAComponent, _SwaMethods),
    ):
        for name, raw in vars(source).items():
            if not isinstance(raw, types.FunctionType):
                continue
            setattr(owner, name, _bind(raw, module, owner, name))
    from hcu_sglang.mem_cache import tree_protocol
    tree_protocol.register_hooks()
    _REGISTERED = True
