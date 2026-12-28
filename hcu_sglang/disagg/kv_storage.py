# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from . import glm_loop


def _is_swa_dsa(pool):
    if not hasattr(pool, "swa_kv_pool") or not hasattr(
        getattr(pool, "full_kv_pool", None), "get_index_k_cache_transfer_abi"
    ):
        return False
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    return isinstance(pool, SWAKVPool) and pool.is_mla()


def is_mla_backend(original, target_kv_pool):
    return _is_swa_dsa(target_kv_pool) or original(target_kv_pool)


def _view(pool):
    if _is_swa_dsa(pool):
        return pool.full_kv_pool
    return pool.layer_router.wrapped_view() or pool


def _owned(pool, layer):
    return not pool.layer_shard_enabled or pool._is_layer_owned(layer)


def _checked(ids, ptrs, label):
    if len(ids) != len(ptrs):
        raise ValueError(f"{label} has {len(ptrs)} buffers for {len(ids)} layer IDs")
    return tuple(ids)


def after_owner_region(region, token_to_kv_pool):
    from msgspec.structs import replace

    pool = _view(token_to_kv_pool)
    if not hasattr(pool, "get_index_k_cache_transfer_abi"):
        return region
    ids = pool.get_kv_layer_ids()
    ids = _global_ids(token_to_kv_pool, pool, ids)
    glm_loop.check_owned(token_to_kv_pool, "full", ids)
    return replace(region, layer_ids=_checked(ids, region.ptrs, "MLA"))


def _global_ids(pool, view, ids):
    if _is_swa_dsa(pool):
        if getattr(view, "layer_owners", None) is not None:
            return ids
        window = view is pool.swa_kv_pool
        mapping = {
            gid: local
            for gid, (local, is_swa) in pool.layers_mapping.items()
            if is_swa == window
        }
    else:
        mapping = getattr(pool, "full_attention_layer_id_mapping", {})
        if not mapping:
            return ids
    global_ids = {view.start_layer + local: gid for gid, local in mapping.items()}
    return [global_ids[layer] for layer in ids]


def _index_region(pools, total, *, tail):
    from sglang.srt.mem_cache.kv.decl import Region

    ids, ptrs, lens, items = [], [], [], []
    for draft, pool in enumerate(pools):
        view = _view(pool)
        if tail and not view.kpool_use_compress:
            continue
        if draft and total is None:
            raise ValueError("Draft Index-K requires total_kv_layers")
        owned_ids = not tail and getattr(view, "layer_owners", None) is not None
        if tail:
            buffers = view.get_compress_tail_buf_infos()
            layers = (
                list(range(view.start_layer, view.start_layer + view.layer_num)) * 2
            )
        else:
            buffers = view.get_state_buf_infos()
            layers = view.get_state_layer_ids()
            if not owned_ids and len(layers) != len(buffers[0]):
                layers = [layer for layer in layers if _owned(view, layer)]
        local_ids = []
        for layer, ptr, size, stride in zip(layers, *buffers, strict=True):
            if not owned_ids and not _owned(view, layer):
                continue
            local_ids.append(layer)
            ptrs.append(ptr)
            lens.append(size)
            items.append(stride)
        if draft:
            ids.extend(total + layer - view.start_layer for layer in local_ids)
        else:
            ids.extend(_global_ids(pool, view, local_ids))
    return Region(
        ptrs=tuple(ptrs), lens=tuple(lens), item_lens=tuple(items), layer_ids=tuple(ids)
    )


def after_static_entries(
    result, token_to_kv_pool, *, draft_token_to_kv_pool, total_kv_layers, state_pool
):
    from msgspec.structs import replace
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.mem_cache.kv.plan import WireEntry

    dual = _is_swa_dsa(token_to_kv_pool)
    owner = token_to_kv_pool.full_kv_pool if dual else result.owner_view
    if not hasattr(owner, "get_index_k_cache_transfer_abi"):
        return result
    transfer = getattr(owner, "hcu_loop_transfer", None)
    if transfer is not None and draft_token_to_kv_pool is not None:
        glm_loop.check_draft(transfer, _view(draft_token_to_kv_pool), total_kv_layers)
    pools = [token_to_kv_pool]
    if draft_token_to_kv_pool is not None:
        draft = _view(draft_token_to_kv_pool)
        if hasattr(draft, "get_index_k_cache_transfer_abi"):
            if (
                owner.get_index_k_cache_transfer_abi()
                != draft.get_index_k_cache_transfer_abi()
            ):
                raise ValueError("Target and draft Index-K layouts differ")
            pools.append(draft_token_to_kv_pool)
    entries = list(result.wire_entries)
    regions = dict(result.regions)
    if dual:
        window = token_to_kv_pool.swa_kv_pool
        if getattr(window, "layer_owners", None) is not None:
            ids = window.get_kv_layer_ids()
        else:
            layers = range(window.start_layer, window.start_layer + window.layer_num)
            ids = _global_ids(token_to_kv_pool, window, layers)
        glm_loop.check_owned(token_to_kv_pool, "swa", ids)
        entry = next(e for e in entries if e.state_type == StateType.SWA)
        region = regions[entry.sub_pool]
        regions[entry.sub_pool] = replace(
            region, layer_ids=_checked(ids, region.ptrs, "SWA")
        )
    for state_type in (StateType.DSA, StateType.DSA_TAIL):
        tail = state_type == StateType.DSA_TAIL
        if tail and not any(_view(pool).kpool_use_compress for pool in pools):
            continue
        entry = next((e for e in entries if e.state_type == state_type), None)
        if entry is None:
            entry = WireEntry(
                sub_pool=f"state{len(entries)}", part="", state_type=state_type
            )
            entries.append(entry)
        region = _index_region(pools, total_kv_layers, tail=tail)
        if transfer is not None and not tail:
            region = glm_loop.index_region(token_to_kv_pool, region, has_draft=len(pools) > 1)
        regions[entry.sub_pool] = region
    return replace(result, owner_view=owner, regions=regions, wire_entries=tuple(entries))


def build_kv_layer_ids(
    original,
    *,
    token_to_kv_pool,
    draft_token_to_kv_pool,
    num_draft_entries,
    num_hidden_layers,
    storage,
):
    region = storage.regions(storage.owner)
    transfer = getattr(getattr(token_to_kv_pool, "full_kv_pool", None), "hcu_loop_transfer", None)
    if transfer is not None:
        draft = _view(draft_token_to_kv_pool) if draft_token_to_kv_pool is not None else None
        glm_loop.check_draft(transfer, draft, num_hidden_layers)
        if num_draft_entries != int(draft is not None):
            raise ValueError("GLM Loop NextN requires exactly one KV entry per draft")
    if region.layer_ids:
        _checked(region.layer_ids, region.ptrs, "KV owner")
    if (
        draft_token_to_kv_pool is not None
        and hasattr(_view(token_to_kv_pool), "get_index_k_cache_transfer_abi")
        and not region.ptrs
    ):
        from sglang.srt.disaggregation.utils import (
            _draft_entry_layer_ids,
            remap_draft_layer_ids,
        )

        if not num_draft_entries:
            return []
        draft_ids = _draft_entry_layer_ids(
            pool=draft_token_to_kv_pool, num_entries=num_draft_entries
        )
        return remap_draft_layer_ids(draft_ids, num_hidden_layers)
    ids = original(
        token_to_kv_pool=token_to_kv_pool,
        draft_token_to_kv_pool=draft_token_to_kv_pool,
        num_draft_entries=num_draft_entries,
        num_hidden_layers=num_hidden_layers,
        storage=storage,
    )
    if transfer is not None:
        expected = list(region.layer_ids) + [transfer.depth] * num_draft_entries
        if ids != expected:
            raise ValueError("GLM Loop target and NextN KV IDs must use separate bands")
    if ids and len(ids) != len(region.layer_ids) + num_draft_entries:
        raise ValueError("Missing target or draft layer IDs")
    return ids


def setup_state_kv_args(
    original,
    kv_args,
    storage,
    draft_token_to_kv_pool=None,
    total_kv_layers=None,
    window_tails=None,
    draft_kv_ring=None,
    empty_draft_kv_ring=False,
    **kwargs,
):
    owner = storage.view(storage.owner)
    transfer = getattr(owner, "hcu_loop_transfer", None)
    if transfer is not None:
        kv_args.hcu_loop_transfer = transfer
        kv_args.prefill_end_layer = transfer.end
    abi = getattr(owner, "get_index_k_cache_transfer_abi", None)
    if abi is not None:
        kv_args.hcu_glm_dsa = True
        kv_args.kv_layout = abi()
        if owner.index_kpool == 1:
            if not hasattr(owner, "use_fp4_indexer"):
                owner.use_fp4_indexer = False
            if not hasattr(owner, "index_bytes_per_token"):
                from hcu_sglang.mem_cache.dsa_index_cache_mode import (
                    index_k_cache_bytes_per_token,
                )

                owner.index_bytes_per_token = index_k_cache_bytes_per_token(
                    owner.index_k_cache_mode
                )
    result = original(
        kv_args,
        storage,
        draft_token_to_kv_pool,
        total_kv_layers,
        window_tails=window_tails,
        draft_kv_ring=draft_kv_ring,
        empty_draft_kv_ring=empty_draft_kv_ring,
        **kwargs,
    )
    if (
        abi is not None
        and owner.index_kpool == 1
        and not owner.use_scaled_index_k_cache
    ):
        from sglang.srt.disaggregation.base.conn import StateType

        token_bytes = owner.index_bytes_per_token
        if StateType.SWA in kv_args.state_types:
            token_bytes = owner.index_head_dim * owner.index_k_buffer_dtype.itemsize
        kv_args.dsa_index_k_token_bytes = (token_bytes, 0)
    for ids, ptrs in zip(kv_args.state_layer_ids, kv_args.state_data_ptrs, strict=True):
        if ids:
            _checked(ids, ptrs, "KV state")
    return result


def register_hooks():
    from importlib.util import find_spec

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import pp_nextn, storage_queues

    storage = "sglang.srt.mem_cache.static_kv_storage."
    utils = "sglang.srt.disaggregation.utils."
    HookRegistry.register(utils + "is_mla_backend", is_mla_backend, HookType.AROUND)
    HookRegistry.register(
        storage + "_static_owner_region", after_owner_region, HookType.AFTER
    )
    HookRegistry.register(
        storage + "_static_state_entries", after_static_entries, HookType.AFTER
    )
    HookRegistry.register(
        utils + "build_kv_layer_ids", build_kv_layer_ids, HookType.AROUND
    )
    HookRegistry.register(
        utils + "setup_state_kv_args", setup_state_kv_args, HookType.AROUND
    )
    if find_spec("sglang") and find_spec("sglang.srt.mem_cache.glm_loop_layer_split"):
        from sglang.srt.disaggregation import prefill

        if hasattr(prefill, "_set_stage_list_offsets"):
            HookRegistry.register(
                "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_mla_swa_kv_pool",
                glm_loop.after_build_pool, HookType.AFTER,
            )
            HookRegistry.register(
                "sglang.srt.disaggregation.prefill._set_stage_list_offsets",
                glm_loop.stage_offsets, HookType.AROUND,
            )
            HookRegistry.register(
                "sglang.srt.disaggregation.common.conn.CommonKVManager._is_aux_writer",
                glm_loop.aux_writer, HookType.AROUND,
            )
            HookRegistry.register(
                "sglang.srt.arg_groups.glm_loop_hook.validate_glm_loop_server_args",
                pp_nextn.validate_glm_loop, HookType.AROUND,
            )
            HookRegistry.register(
                "sglang.srt.disaggregation.prefill.PrefillBootstrapQueue._init_kv_manager",
                pp_nextn.before_prefill_manager, HookType.BEFORE,
            )
    storage_queues.register_hooks()
    pp_nextn.register_hooks()


def _pairs(args, info, i):
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    return build_transfer_entry_pairs(
        args.state_layer_ids[i],
        info.dst_state_layer_ids[i],
        len(args.state_data_ptrs[i]),
        len(info.dst_state_data_ptrs[i]),
    )


def _linear_shard(manager, info):
    src, dst = manager.state_tp_size, info.dst_attn_tp_size
    if min(src, dst) <= 0 or max(src, dst) % min(src, dst):
        raise ValueError("Incompatible GLM linear state TP sizes")
    rank = manager.kv_args.engine_rank % src
    peer = info.dst_tp_rank % dst
    return rank * dst // src == peer if src >= dst else peer * src // dst == rank


def validate_peer(original, manager, registration_info):
    from sglang.srt.disaggregation.base.conn import StateType

    args, info = manager.kv_args, registration_info
    if not getattr(args, "hcu_glm_dsa", False):
        return original(manager, info)
    try:
        if getattr(args, "hcu_loop_transfer", None) is not None:
            glm_loop.validate_peer(args, info)
        for i, kind in enumerate(args.state_types):
            if kind not in (StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL):
                continue
            if kind == StateType.MAMBA and not _linear_shard(manager, info):
                continue
            for a, b in _pairs(args, info, i):
                size, other = args.state_item_lens[i][a], info.dst_state_item_lens[i][b]
                if (
                    kind == StateType.MAMBA
                    and manager.state_tp_size != info.dst_attn_tp_size
                ):
                    x = args.state_dim_per_tensor[i][a]
                    y = info.dst_state_dim_per_tensor[i][b]
                    outer = args.state_slice_outer_counts[i]
                    rows = outer[a] if outer else 1
                    if (
                        x < 0
                        or y < 0
                        or rows <= 0
                        or (x and size % (rows * x))
                        or (y and other % (rows * y))
                        or x * manager.state_tp_size != y * info.dst_attn_tp_size
                        or size * y != other * x
                    ):
                        raise ValueError("Incompatible GLM linear state slice metadata")
                    if x or y:
                        continue
                if kind == StateType.DSA and (
                    not size or not other or info.requires_dcp_relayout
                ):
                    continue
                if size != other:
                    raise ValueError(
                        f"GLM {kind.value} strides differ: {size} vs {other}"
                    )
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        return False, f"Incompatible GLM state layout or missing slice metadata: {exc}"
    return original(manager, info)


def send_extra(
    original,
    manager,
    req,
    prefill_state_indices,
    executor,
    target_rank_registration_info=None,
):
    from copy import copy

    from sglang.srt.disaggregation.base.conn import StateType

    args, info = manager.kv_args, target_rank_registration_info
    if not getattr(args, "hcu_glm_dsa", False) or info is None:
        return original(manager, req, prefill_state_indices, executor, info)
    indices = list(prefill_state_indices) if prefill_state_indices is not None else []
    if getattr(args, "hcu_loop_transfer", None) is not None:
        from sglang.srt.disaggregation.utils import align_window_tails

        dst = req.dst_state_indices if req.dst_state_indices is not None else []
        indices = align_window_tails(args, indices, dst)
        for i, kind in enumerate(args.state_types):
            if kind not in (StateType.SWA, StateType.DSA) or not args.state_data_ptrs[i]:
                continue
            if (
                i >= len(indices) or indices[i] is None
                or i >= len(dst) or dst[i] is None
                or len(indices[i]) != len(dst[i])
            ):
                manager.conclude_failure(
                    bootstrap_room=req.room,
                    failure_reason=f"GLM Loop {kind.value} state page count mismatch",
                )
                return -1
    for i, kind in enumerate(args.state_types):
        if i >= len(indices) or indices[i] is None:
            continue
        if not args.state_data_ptrs[i]:
            indices[i] = None
            continue
        if kind == StateType.MAMBA:
            if not _linear_shard(manager, info):
                indices[i] = None
            continue
        if kind not in (StateType.DSA, StateType.DSA_TAIL):
            continue
        if (
            getattr(manager, "_hcu_glm_cp_state", False)
            and manager.attn_cp_rank != 0
            and not manager._hcu_glm_layer_split
        ):
            indices[i] = None
        elif kind == StateType.DSA_TAIL:
            pairs = _pairs(args, info, i)
            info = copy(info)
            for name in (
                "dst_state_data_ptrs",
                "dst_state_item_lens",
                "dst_state_layer_ids",
            ):
                components = list(getattr(info, name))
                components[i] = [components[i][j] for _, j in pairs]
                setattr(info, name, components)
    return original(manager, req, indices, executor, info)
