import torch
from sglang.srt.environ import envs

from hcu_sglang import glm54

from . import ops


def reserve_graph(lengths, heads, max_rows=None):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Reserve R3 scratch before HIP Graph capture")
    from flash_mla.glm54_dual_bank import glm54_dual_bank_plan

    q = lengths.new_empty((lengths.numel(), heads, 576), dtype=torch.bfloat16)
    # Each graph owns its addresses. The no-width ABI takes the maximum
    # across legal single/dual banks. M*split need not be monotone in M.
    _, nbytes = glm54_dual_bank_plan(q)
    if max_rows and max_rows > q.size(0):
        largest = q.new_empty((max_rows, heads, 576))
        nbytes = max(nbytes, glm54_dual_bank_plan(largest)[1])
    storage = q.new_empty(nbytes + 255, dtype=torch.uint8)
    offset = (-storage.data_ptr()) % 256
    return {
        q.shape: (
            storage[offset : offset + nbytes],
            q.new_empty((*q.shape[:2], 512)),
            q.new_empty(q.shape[:2], dtype=torch.float32),
        )
    }


def decode(q, a, b, i, j, scale, layout, buffers):
    from flash_mla.glm54_dual_bank import (
        GLM54KVLayout,
        glm54_dual_bank_decode_out,
        glm54_dual_bank_plan,
    )

    splits, nbytes = glm54_dual_bank_plan(q, total_k=i.size(1) + j.size(1))
    slot = buffers.get(q.shape)
    if slot is None or slot[0].numel() < nbytes:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Missing graph-private R3 workspace ({nbytes} bytes)")
        storage = q.new_empty(nbytes + 255, dtype=torch.uint8)
        offset = (-storage.data_ptr()) % 256
        scratch = storage[offset : offset + nbytes]
        out = q.new_empty((*q.shape[:2], 512))
        lse = q.new_empty(q.shape[:2], dtype=torch.float32)
    else:
        scratch, out, lse = slot
    return glm54_dual_bank_decode_out(
        q,
        a,
        i,
        b,
        j,
        layout=getattr(GLM54KVLayout, layout),
        workspace=scratch,
        out=out,
        lse=lse,
        sm_scale=scale,
        num_splits=splits,
    )


def _rows(pool):
    if (
        pool.dtype != torch.float8_e4m3fn
        or pool.size(-1) != 656
        or not pool.is_contiguous()
    ):
        raise ValueError("Expected a contiguous G128 OCP E4M3FN pool")
    return pool.view(torch.uint8).view(-1, 656)


def _target(backend, layer, loc):
    entry = backend.kv_layers.layer(layer.layer_id)
    if (
        getattr(entry.view, "layer_owners", None) is not None
        or getattr(entry.view, "shares_layer_split_scratch", False)
        or getattr(entry.view, "layer_transfer_counter", None) is not None
    ):
        return None
    if not entry.plain:
        loc = entry._write_loc(layer, loc)
    elif getattr(loc, "full_loc", None) is not None:
        return None
    pool = entry.key()
    if backend._glm54_g128:
        return _rows(pool), loc.loc
    if pool.dtype == torch.bfloat16 and pool.size(-1) == 576 and pool.is_contiguous():
        return pool.view(-1, 576), loc.loc
    return None


def joined_uk(batch, x, weight, q, k):
    from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
        effective_forward_mode,
    )

    mode = effective_forward_mode(batch)
    rows, heads, width = x.shape
    if not (
        (mode.is_decode() or mode.is_target_verify() or mode.name in ("DRAFT_EXTEND", "DRAFT_EXTEND_V2"))
        and rows and heads and width in (128, 192)
        and q is not None and k is not None
        and q.shape == (rows, heads, 64) and k.shape == (rows, 1, 64)
        and weight.shape == (heads, width, 512)
        and x.dtype == weight.dtype == q.dtype == k.dtype == torch.bfloat16
        and x.device == q.device == k.device == weight.device
        and x.stride(-1) == q.stride(-1) == k.stride(-1) == 1
        and q.stride(1) >= 64 and q.stride(0) >= heads * q.stride(1)
        and k.stride(0) >= 64
        and x.is_cuda and glm54.gfx938(x.device) and not torch.compiler.is_compiling()
        and hasattr(ops.lib("mrope"), "run_rope_joined")
    ):
        return None
    joined = x.new_empty((rows, heads, 576))
    torch.bmm(x.transpose(0, 1), weight, out=joined[..., :512].transpose(0, 1))
    return joined


def rotate_store(attn, batch, positions, q_nope, q, k_nope, k, *, joined=None):
    from sglang.srt.layers.attention.dsa import dsa_loop
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_attn_backend

    from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
        effective_forward_mode,
    )
    from hcu_sglang.layers.attention.current_dsa.glm53_fp8_kv_producer import (
        PrefillQWithStoredKV,
    )

    layer, rot = attn.attn_mqa, attn.rotary_emb
    axes = getattr(rot, "axis_map", None)
    if (
        batch.attn_cp_metadata is not None
        or attn.dcp_size != 1
        or q_nope is None
        or k_nope is None
        or k is None
        or q is None
        or not q.numel()
        or not getattr(rot, "mrope_interleaved_glm", False)
        or axes is None
        or axes.device != q.device
        or rot.cos_sin_cache.device != q.device
        or q.dtype != torch.bfloat16
        or q.ndim != 3
        or q.size(2) != 64
        or q_nope.size(-1) != 512
        or k_nope.dtype != q.dtype
        or k.dtype != q.dtype
        or positions.shape not in ((q.size(0),), (3, q.size(0)))
    ):
        return None
    backend = get_attn_backend()
    if (
        not getattr(backend, "_glm54_g128", False)
        or not hasattr(backend, "kv_layers")
        or getattr(backend, "use_mha", False)
    ):
        return None
    loc = KVWriteLoc.for_layer(batch, layer)
    if layer.loop_prefix_layer_id is not None:
        loc = dsa_loop.kv_write_loc(backend, layer, loc)
    if (
        getattr(backend.kv_layers.layer(layer.layer_id).view, "layer_owners", None)
        is not None
    ):
        return None
    pair = _target(backend, layer, loc)
    if pair is None:
        return None
    pool, ids = pair
    if ids.numel() != q.size(0):
        return None
    rotated = ops.rope(
        ids,
        k_nope,
        k,
        pool,
        128,
        q=q,
        joined=joined,
        coords=positions,
        trig=rot.cos_sin_cache,
        axes=axes,
        neox=rot.is_neox_style,
        native=True,
        skip_zero=True,
    )
    if effective_forward_mode(batch).is_context_parallel_extend():
        return PrefillQWithStoredKV(q_nope, rotated)
    return PrefillQWithStoredKV(_joined_query(q_nope, rotated))


def store(backend, layer, loc, k, k_rope, *, prefill=False):
    if not backend._glm54_g128 and (
        layer.loop_prefix_layer_id is None or not glm54.gfx938(k.device)
    ):
        return False
    entry = backend.kv_layers.layer(layer.layer_id)
    if getattr(entry.view, "layer_owners", None) is not None or getattr(
        entry.view, "shares_layer_split_scratch", False
    ):
        entry.view._glm54_g128 = backend._glm54_g128
        # Let the split pool finish its broadcast and select the owning buffer.
        return False
    pair = _target(backend, layer, loc)
    if pair is None:
        if backend._glm54_g128:
            raise RuntimeError("Missing physical 656B write IDs")
        return False
    pool, ids = pair
    if not ids.numel():
        return True
    if k_rope is None:
        k, k_rope = k.split((512, 64), dim=-1)
    if backend._glm54_g128:
        ops.rope(ids, k, k_rope, pool, 128, skip_zero=True, strided=prefill)
    else:
        if (
            k.dtype != torch.bfloat16
            or k_rope.dtype != k.dtype
            or k.numel() != ids.numel() * 512
            or k_rope.numel() != ids.numel() * 64
        ):
            return False
        ops.launch(
            "loop",
            "run_append",
            (ids.long().contiguous(), k.contiguous(), k_rope.contiguous(), pool),
            len(pool),
            ids.numel(),
        )
    return True


def _joined_query(nope, rotary):
    # forward_absorb_core hands down two views of the stored Q. Independent
    # allocations (even adjacent addresses) must never be reinterpreted.
    width = nope.size(-1) + rotary.size(-1)
    if (
        nope.ndim == rotary.ndim == 3
        and nope.shape[:2] == rotary.shape[:2]
        and nope.dtype == rotary.dtype
        and nope.device == rotary.device
        and nope.stride() == rotary.stride() == (nope.size(1) * width, width, 1)
        and nope.untyped_storage().data_ptr() == rotary.untyped_storage().data_ptr()
        and rotary.storage_offset() == nope.storage_offset() + nope.size(-1)
        and nope.data_ptr() % 8 == 0
    ):
        return nope.as_strided((*nope.shape[:2], width), nope.stride())
    return torch.cat((nope, rotary), dim=-1).contiguous()


def _query_fields(loop, batch, rows, need_slots, cache):
    # A capture owns the results of these device ops. Replay refreshes them
    # from the current input buffers once, before any layer consumes them.
    # Page indices and translated KV slots are layer-specific.
    key = ("fields", rows, batch.out_cache_loc.data_ptr(),
           batch.req_pool_indices.data_ptr(), batch.positions.data_ptr()) if cache is not None else None
    fields = cache.get(key) if cache is not None else None
    if fields is None:
        fields = (loop._query_field(batch, batch.out_cache_loc, rows) > 0, None, None)
    if need_slots and fields[1] is None:
        fields = (fields[0], loop._query_field(batch, loop.request_rows(batch), rows),
                  loop._query_field(batch, batch.positions, rows))
    if cache is not None:
        cache[key] = fields
    return fields


def _swa_mapping(pool, table):
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    mapping = getattr(pool, "full_to_swa_index_mapping", None)
    if (
        type(pool) is SWAKVPool
        and getattr(pool.translate_loc_from_full_to_swa, "__func__", None)
        is SWAKVPool.translate_loc_from_full_to_swa
        and isinstance(mapping, torch.Tensor)
        and mapping.device == table.device
        and mapping.dtype in (torch.int32, torch.int64)
        and mapping.ndim == 1
        and mapping.is_contiguous()
        and 0 < mapping.numel() <= 2147483647
        and table.numel()
    ):
        return mapping
    return None


def forward(backend, layer, batch, nope, rotary, page_table):
    from sglang.srt.layers.attention.dsa import dsa_loop
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

    rows = nope.size(0)
    if not rows:
        return torch.empty_like(nope)
    source = layer.loop_prefix_layer_id
    width = layer.loop_window if source is not None else 0
    from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
        effective_forward_mode,
    )

    prefill = effective_forward_mode(batch).is_context_parallel_extend()
    if prefill and not (
        nope.ndim == 3
        and nope.size(1) == backend.num_q_heads
        and 0 < nope.size(1) <= 64
        and nope.size(2) == 512
        and nope.dtype == torch.bfloat16
        and page_table.shape == (rows, 2048)
        and width in (0, 128, 512)
    ):
        raise ValueError(
            f"PMLA R1 unsupported layout {nope.shape}, {page_table.shape}, window={width}"
        )
    use_slots = (
        source is not None
        and backend.req_to_token.is_contiguous()
        and backend.req_to_token.dtype == torch.int32
    )
    current = backend.kv_layers.read(layer.layer_id)
    # Single-layer NextN has a contiguous owner range but uses compact
    # broadcast slots just like the target's explicitly owned banks.
    split = getattr(current.view, "layer_owners", None) is not None or getattr(
        current.view, "shares_layer_split_scratch", False
    )
    full = current if source is None else backend.kv_layers.read(source)
    plans = getattr(backend, "_glm_pages", None) if prefill else None
    if split and source is not None and plans is None:
        full.view.invalidate_remote_kv_buffer_for_layer(full.view_layer_id)
    a = full.key()
    if prefill and source is None:
        state = ops.draft_prefill.active()
        if state is not None and not state.rows.local:
            state.full_rows = rows
            return nope.new_zeros((1, nope.size(1), 512))
    b = current.key() if source is not None else a
    cache = backend._glm54_slots if not prefill and torch.cuda.is_current_stream_capturing() else None
    valid, req, pos = _query_fields(dsa_loop, batch, rows, use_slots, cache)
    if use_slots:
        sliding = backend.kv_layers.plays(layer.layer_id, IdSpaceKind.SLIDING_WINDOW)
        mapping = None
        if not prefill and sliding and width and envs.SGLANG_HCU_FUSE_SWA_MASK.get():
            mapping = _swa_mapping(backend.token_to_kv_pool, backend.req_to_token)
        prefix, window = ops.slots(
            backend.req_to_token, req, pos, valid, page_table.int(), width, mapping
        )
        if sliding and mapping is None:
            sw = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                window.clamp_min(0)
            )
            window = sw.masked_fill((window <= 0) | (sw <= 0), -1).int()
    else:
        if not prefill and source is None and envs.SGLANG_HCU_FUSE_MLA_PREFIX.get():
            prefix = ops.mla_prefix(page_table, valid)
        else:
            prefix = page_table.masked_fill(~valid[:, None] | (page_table <= 0), -1)
        window = (
            dsa_loop.build_window_slots(backend, layer, batch, rows, valid)
            if source is not None
            else prefix[:, :0]
        )
    if plans is not None:
        prefix = plans[0].remap(prefix)
        if source is not None:
            window = plans[1].remap(window)
    elif split:
        prefix = full.view.translate_main_kv_loc_to_compact(prefix)
        if source is not None:
            window = current.view.translate_main_kv_loc_to_compact(window)
    prefix, window = prefix.int().contiguous(), window.int().contiguous()
    a = _rows(a)
    b = _rows(b) if source is not None else a[:0]
    if not prefill:
        q = _joined_query(nope, rotary)
        buffers = cache if cache is not None else {}
        return decode(
            q, a, b, prefix, window, layer.scaling, "E4M3_FP32_G128", buffers
        )[0]
    if plans is not None:
        a = plans[0].rows(a, split)
        if source is not None:
            b = plans[1].rows(b, split)
    elif split and source is None:
        from .pages import draft_rows

        a = draft_rows(full, batch, a)
    a, b = ops.unpack(a, b)
    if split and plans is not None:
        # Unpack is the last reader of encoded scratch. Both the default
        # current stream and the optional side stream must follow that read.
        from .pages import prefetch

        prefetch(backend.token_to_kv_pool, backend._glm_next.get(layer.layer_id))
    if ops.UK_AG_OVERLAP:
        ops.join_uk()  # before any pad, vector alignment copy or R1 read
    heads = nope.size(1)
    if heads < 64:
        nope = torch.nn.functional.pad(nope, (0, 0, 0, 64 - heads))
        rotary = torch.nn.functional.pad(rotary, (0, 0, 0, 64 - heads))
    output = ops.prefill_split(
        nope, rotary, a, b if source is not None else a, prefix, window, layer.scaling
    )[0]
    return output[:, :heads].contiguous() if heads < 64 else output
