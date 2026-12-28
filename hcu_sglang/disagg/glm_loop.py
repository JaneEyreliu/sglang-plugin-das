# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoopTransfer:
    full: frozenset[int]
    swa: frozenset[int]
    index: frozenset[int]
    end: int
    draft_writer: bool

    @property
    def depth(self):
        return len(self.full) + len(self.swa)


def after_build_pool(pool, kvc, **kwargs):
    if getattr(pool, "layer_split_slots", None) is None:
        return pool
    from sglang.srt.configs.glm_loop import resolve_glm_loop_layout
    from sglang.srt.configs.model_config import dsa_layer_skips_topk

    hf = kvc.model_config.hf_config
    layout = resolve_glm_loop_layout(hf)
    aliases = dict(layout.alias_pairs)
    swa = frozenset(aliases)
    full = frozenset(range(layout.effective_layers)) - swa
    owners = {}
    slots = pool.layer_split_slots
    cp_size = pool.layer_shard_size if pool.layer_shard_enabled else 1
    for layer, slot in zip(range(pool.start_layer, pool.end_layer), slots, strict=True):
        paired = aliases.get(layer)
        if (
            slot.logical_layer_id != layer
            or slot.bank != ("swa" if paired is not None else "full")
            or slot.physical_weight_id != layout.effective_to_physical[layer]
            or pool.layers_mapping[layer] != (slot.pool_local_layer_id, layer in swa)
            or slot.paired_full_layer_id != paired
            or not 0 <= slot.cp_owner < cp_size
            or (paired is not None and owners.get(paired) != slot.cp_owner)
        ):
            raise ValueError(
                f"Invalid GLM Loop stage mapping for logical layer {layer}"
            )
        owners[layer] = slot.cp_owner
    pool.full_kv_pool.hcu_loop_transfer = LoopTransfer(
        full,
        swa,
        frozenset(i for i in full if not dsa_layer_skips_topk(hf, i)),
        pool.end_layer,
        pool.end_layer == layout.effective_layers
        and (
            not pool.layer_shard_enabled
            or pool.layer_shard_rank == pool.layer_shard_size - 1
        ),
    )
    return pool


def stage_offsets(original, kv_args, *, pool, model_config, layer_shard_enabled):
    if getattr(pool, "layer_split_slots", None) is not None:
        layer_shard_enabled = False
    return original(
        kv_args,
        pool=pool,
        model_config=model_config,
        layer_shard_enabled=layer_shard_enabled,
    )


def check_owned(pool, bank, ids):
    slots = getattr(pool, "layer_split_slots", None)
    if slots is None:
        return
    rank = getattr(pool, "layer_shard_rank", 0)
    expected = [
        s.logical_layer_id for s in slots if s.bank == bank and s.cp_owner == rank
    ]
    if list(ids) != expected:
        raise ValueError(f"GLM Loop {bank} layer IDs differ from stage CP owner {rank}")


def check_draft(transfer, draft, total):
    if total != transfer.depth:
        raise ValueError(
            f"GLM Loop requires {transfer.depth} logical layers, got {total}"
        )
    if draft is not None and (
        not transfer.draft_writer
        or draft.layer_num != 1
        or not hasattr(draft, "get_index_k_cache_transfer_abi")
    ):
        raise ValueError(
            "GLM Loop NextN requires one DSA layer on the last PP/CP writer"
        )


def index_region(pool, region, *, has_draft):
    from msgspec.structs import replace

    transfer = pool.full_kv_pool.hcu_loop_transfer
    rank = getattr(pool, "layer_shard_rank", 0)
    expected = [
        s.logical_layer_id
        for s in pool.layer_split_slots
        if s.cp_owner == rank and s.logical_layer_id in transfer.index
    ]
    if has_draft:
        expected.append(transfer.depth)
    keep = [
        i
        for i, layer in enumerate(region.layer_ids)
        if layer in transfer.index or layer == transfer.depth
    ]
    if [region.layer_ids[i] for i in keep] != expected:
        raise ValueError(
            "GLM Loop Index-K layer IDs differ from the active CP-owned indexers"
        )
    return replace(
        region,
        layer_ids=tuple(expected),
        ptrs=tuple(region.ptrs[i] for i in keep),
        lens=tuple(region.lens[i] for i in keep),
        item_lens=tuple(region.item_lens[i] for i in keep),
    )


def aux_writer(original, manager, *, dst_tp_rank, dst_attn_tp_size):
    if (
        getattr(manager.kv_args, "hcu_loop_transfer", None) is not None
        and manager.pp_rank != manager.pp_size - 1
    ):
        return False
    return original(manager, dst_tp_rank=dst_tp_rank, dst_attn_tp_size=dst_attn_tp_size)


def validate_peer(args, peer):
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    transfer = args.hcu_loop_transfer
    if peer.num_draft_entries not in (0, 1):
        raise ValueError("GLM Loop decode requires zero or one NextN entry")
    extra = {transfer.depth} if peer.num_draft_entries else set()
    destinations = set()

    def check(label, expected, ids, ptrs, strides, dst_ids, dst_ptrs, dst_strides):
        if len(dst_ids) != len(expected) or set(dst_ids) != expected:
            raise ValueError(f"GLM Loop {label} missing or duplicate decode layer IDs")
        if not len(dst_strides) == len(dst_ptrs) == len(dst_ids):
            raise ValueError(f"GLM Loop {label} inconsistent decode buffers")
        for ptr, stride in zip(dst_ptrs, dst_strides, strict=True):
            if ptr <= 0 or ptr in destinations or stride <= 0:
                raise ValueError(
                    f"GLM Loop {label} invalid or duplicate buffer or stride"
                )
            destinations.add(ptr)
        if not len(ids) == len(ptrs) == len(strides):
            raise ValueError(f"GLM Loop {label} inconsistent prefill buffers")
        for i, j in build_transfer_entry_pairs(ids, dst_ids, len(ptrs), len(dst_ptrs)):
            if ptrs[i] <= 0 or strides[i] != dst_strides[j]:
                raise ValueError(
                    f"GLM Loop {label} invalid buffer or stride for layer {ids[i]}"
                )

    check(
        "Full",
        transfer.full | extra,
        args.kv_layer_ids,
        args.kv_data_ptrs,
        args.kv_item_lens,
        peer.dst_kv_layer_ids,
        peer.dst_kv_ptrs,
        peer.dst_kv_item_lens,
    )
    for kind, expected in (
        (StateType.SWA, transfer.swa),
        (StateType.DSA, transfer.index | extra),
    ):
        i = args.state_types.index(kind)
        check(
            kind.value,
            expected,
            args.state_layer_ids[i],
            args.state_data_ptrs[i],
            args.state_item_lens[i],
            peer.dst_state_layer_ids[i],
            peer.dst_state_data_ptrs[i],
            peer.dst_state_item_lens[i],
        )
