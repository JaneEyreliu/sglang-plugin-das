"""HiCache DSA host-pool fix for the HCU indexer-local buffer list.

The upstream DSAIndexerPoolHost.init_kv_buffer indexes
``device_pool.index_k_with_scale_buffer`` with global layer ids, while the HCU
DSA pool keeps an indexer-local list (only layers that own an Index-K cache).
Expose a temporary global-length view for the duration of host-pool init.
"""

from __future__ import annotations


def _build_global_view(pool):
    indexer = getattr(pool, "indexer_layer_ids", None)
    if not indexer:
        return None
    try:
        raw = pool.index_k_with_scale_buffer
    except Exception:
        raw = None
    need = max(getattr(pool, "layer_num", 0) or 0, max(indexer) + 1)
    if isinstance(raw, (list, tuple)) and raw:
        if len(raw) >= need:
            return None
        view = [raw[0]] * need
        for local, layer_id in enumerate(indexer):
            if local < len(raw):
                view[layer_id] = raw[local]
        return view
    getter = getattr(pool, "get_index_k_with_scale_buffer", None)
    if getter is None:
        return None
    view = [None] * need
    for layer_id in indexer:
        view[layer_id] = getter(layer_id)
    return view


def _around_init_kv_buffer(original, self):
    pool = self.device_pool
    pools = [pool] + list(getattr(self, "mtp_draft_device_pools", []) or [])
    views = {}
    for each in pools:
        view = _build_global_view(each)
        if view is not None:
            views[id(each)] = view
    print(
        f"[hfc-hook] pool={type(pool).__name__} views={len(views)} "
        f"indexer={getattr(pool, 'indexer_layer_ids', None)}",
        flush=True,
    )
    if not views:
        return original(self)
    cls = type(pool)
    old = None
    for base in cls.__mro__:
        if "index_k_with_scale_buffer" in base.__dict__:
            old = base.__dict__["index_k_with_scale_buffer"]
            break
    cls.index_k_with_scale_buffer = property(lambda inst: views.get(id(inst), []))
    try:
        return original(self)
    finally:
        if old is not None:
            cls.index_k_with_scale_buffer = old
        else:
            delattr(cls, "index_k_with_scale_buffer")


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost.init_kv_buffer",
        _around_init_kv_buffer,
        HookType.AROUND,
    )
