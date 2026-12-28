from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def _exchange(group, value):
    import torch
    import torch.distributed as dist

    records = [None] * group.world_size
    with torch.inference_mode(False):
        dist.all_gather_object(records, value, group=group.cpu_group)
    return records


def _check_errors(group, stage, error):
    errors = _exchange(group, error)
    if any(errors):
        raise RuntimeError(f"VAE {stage} failed: {errors}")


def parallel_decode_tiles(
    z: Tensor,
    group,
    *,
    tile_size: tuple[int, int],
    stride: tuple[int, int],
    decode_tile: Callable[[Tensor], Tensor],
    merge_tiles: Callable[[list[list[Tensor]]], Tensor],
    local_context=nullcontext,
    decode_options: tuple = (),
) -> tuple[Tensor, int, int]:
    import torch
    import torch.distributed as dist

    height, width = z.shape[-2:]
    tile_h, tile_w = tile_size
    step_h, step_w = stride
    columns = range(0, width, step_w)
    positions = [(i, j) for i in range(0, height, step_h) for j in columns]
    rank = group.rank_in_group
    tiles = {}
    error = None
    try:
        with local_context():
            for index in range(rank, len(positions), group.world_size):
                i, j = positions[index]
                chunk = z[..., i:i + tile_h, j:j + tile_w]
                tiles[index] = decode_tile(chunk).contiguous()
        if z.is_cuda:
            torch.cuda.synchronize(z.device)
    except Exception as exc:
        error = repr(exc)

    signature = (tuple(z.shape), z.dtype, tile_size, stride, decode_options)
    owned = {index: (tuple(t.shape), t.dtype) for index, t in tiles.items()}
    metadata = _exchange(group, (error, signature, owned))
    for owner, (failure, geometry, outputs) in enumerate(metadata):
        if failure:
            raise RuntimeError(f"VAE tile compute failed on rank {owner}: {failure}")
        if geometry != signature:
            raise RuntimeError("VAE tile geometry differs between ranks")
        if sorted(outputs) != list(range(owner, len(positions), group.world_size)):
            raise RuntimeError("VAE tile ownership is incomplete or duplicated")

    root = group.ranks[0]
    if rank == 0:
        try:
            for _, _, outputs in metadata[1:]:
                for index, (shape, dtype) in outputs.items():
                    tiles[index] = torch.empty(shape, dtype=dtype, device=z.device)
        except Exception as exc:
            error = repr(exc)
    _check_errors(group, "gather allocation", error)
    for index in range(len(positions)):
        owner = index % group.world_size
        if owner == 0:
            continue
        if rank == 0:
            dist.recv(tiles[index], src=group.ranks[owner], group=group.device_group)
        elif owner == rank:
            dist.send(tiles[index], dst=root, group=group.device_group)

    decoded = None
    header = [None]
    if rank == 0:
        try:
            ncols = len(columns)
            rows = [[tiles[i + j] for j in range(ncols)]
                    for i in range(0, len(positions), ncols)]
            decoded = merge_tiles(rows).contiguous()
            del rows
            header[0] = (None, tuple(decoded.shape), decoded.dtype)
        except Exception as exc:
            header[0] = (repr(exc), None, None)
    del tiles
    with torch.inference_mode(False):
        dist.broadcast_object_list(header, src=root, group=group.cpu_group)
    failure, shape, dtype = header[0]
    if failure:
        raise RuntimeError(f"VAE tile merge failed: {failure}")
    if rank != 0:
        try:
            decoded = torch.empty(shape, dtype=dtype, device=z.device)
        except Exception as exc:
            error = repr(exc)
    _check_errors(group, "output allocation", error)
    dist.broadcast(decoded, src=root, group=group.device_group)
    if z.is_cuda:
        torch.cuda.synchronize(z.device)
    return decoded, len(owned), len(positions)
