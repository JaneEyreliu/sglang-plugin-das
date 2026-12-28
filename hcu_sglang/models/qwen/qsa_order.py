from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_ordered_blocks(
    blocks_ptr, positions_ptr, lengths_ptr, output_ptr,
    block_stride: tl.constexpr, position_stride: tl.constexpr,
    length_stride: tl.constexpr, output_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr, RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr, FINAL_TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, OUTPUT_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    block_cols = tl.arange(0, BLOCK_SIZE)
    blocks = tl.load(blocks_ptr + row * block_stride + block_cols,
                     block_cols < BLOCK_TOPK, other=-1)
    blocks = tl.sort(blocks, descending=True)
    length = tl.load(lengths_ptr + row * length_stride)
    visible = tl.load(positions_ptr + row * position_stride) + 1
    tail_start = (visible // RATIO) * RATIO
    tail_count = tl.maximum(0, tl.minimum(visible, length) - tail_start)
    cols = tl.arange(0, OUTPUT_SIZE)
    expanded_cols = tl.maximum(cols - tail_count, 0)
    source_cols = tl.minimum(expanded_cols // RATIO, BLOCK_SIZE - 1)
    selected = tl.gather(blocks, source_cols, axis=0)
    tokens = selected * RATIO + RATIO - 1 - expanded_cols % RATIO
    valid = ((expanded_cols < TOKEN_TOPK) & (selected >= 0)
             & (tokens < length) & (cols >= tail_count))
    result = tl.where(cols < tail_count, tail_start + tail_count - 1 - cols,
                      tl.where(valid, tokens, -1))
    tl.store(output_ptr + row * output_stride + cols, result, cols < FINAL_TOPK)


@triton.jit
def _expand_complete_ordered_history(
    starts_ptr, ends_ptr, positions_ptr, lengths_ptr, output_ptr,
    start_stride: tl.constexpr, end_stride: tl.constexpr,
    position_stride: tl.constexpr, length_stride: tl.constexpr,
    output_stride: tl.constexpr, RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr, FINAL_TOPK: tl.constexpr,
    OUTPUT_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    complete_blocks = (
        tl.load(ends_ptr + row * end_stride)
        - tl.load(starts_ptr + row * start_stride)
    )
    complete_tokens = tl.minimum(tl.maximum(complete_blocks, 0) * RATIO, TOKEN_TOPK)
    length = tl.load(lengths_ptr + row * length_stride)
    visible = tl.load(positions_ptr + row * position_stride) + 1
    tail_start = (visible // RATIO) * RATIO
    tail_count = tl.maximum(0, tl.minimum(visible, length) - tail_start)
    cols = tl.arange(0, OUTPUT_SIZE)
    expanded_cols = cols - tail_count
    tokens = complete_tokens - 1 - expanded_cols
    valid = ((cols >= tail_count) & (expanded_cols < complete_tokens)
             & (tokens >= 0) & (tokens < length))
    result = tl.where(cols < tail_count, tail_start + tail_count - 1 - cols,
                      tl.where(valid, tokens, -1))
    tl.store(output_ptr + row * output_stride + cols, result, cols < FINAL_TOPK)


def expand_complete_ordered_history(
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    rows = row_ends.numel()
    final_topk = token_topk + compress_ratio - 1
    if (row_starts.numel() != rows or query_positions.numel() != rows
            or sequence_lengths.numel() != rows):
        raise ValueError('QSA row ranges, positions and lengths must match row count')
    device = row_ends.device
    output = torch.empty((rows, final_topk), dtype=torch.int32, device=device)
    if rows == 0:
        return output
    row_starts = row_starts.to(device=device).contiguous()
    row_ends = row_ends.contiguous()
    query_positions = query_positions.to(device=device).contiguous()
    sequence_lengths = sequence_lengths.to(device=device).contiguous()
    if row_ends.is_cuda:
        _expand_complete_ordered_history[(rows,)](
            row_starts, row_ends, query_positions, sequence_lengths, output,
            row_starts.stride(0), row_ends.stride(0),
            query_positions.stride(0), sequence_lengths.stride(0),
            output.stride(0), RATIO=compress_ratio,
            TOKEN_TOPK=token_topk, FINAL_TOPK=final_topk,
            OUTPUT_SIZE=triton.next_power_of_2(final_topk), num_warps=8,
        )
        return output
    complete_blocks = (row_ends - row_starts).clamp_min(0).to(torch.int64)
    complete_tokens = (complete_blocks * compress_ratio).clamp_max(token_topk)
    lengths = sequence_lengths.to(torch.int64)
    visible = query_positions.to(torch.int64) + 1
    tail_start = (visible // compress_ratio) * compress_ratio
    tail_count = (torch.minimum(visible, lengths) - tail_start).clamp_min(0)
    cols = torch.arange(final_topk, dtype=torch.int64, device=device).unsqueeze(0)
    expanded_cols = cols - tail_count.unsqueeze(1)
    tokens = complete_tokens.unsqueeze(1) - 1 - expanded_cols
    valid = (
        (cols >= tail_count.unsqueeze(1))
        & (expanded_cols < complete_tokens.unsqueeze(1))
        & (tokens >= 0)
        & (tokens < lengths.unsqueeze(1))
    )
    tail_tokens = tail_start.unsqueeze(1) + tail_count.unsqueeze(1) - 1 - cols
    result = torch.where(
        cols < tail_count.unsqueeze(1),
        tail_tokens,
        torch.where(valid, tokens, -1),
    )
    output.copy_(result.to(torch.int32))
    return output


def around_expand_blocks(original, block_indices, query_positions,
                         sequence_lengths, compress_ratio, token_topk):
    if (not block_indices.is_cuda or token_topk % compress_ratio
            or block_indices.shape[1] * compress_ratio != token_topk):
        result = original(block_indices, query_positions, sequence_lengths,
                          compress_ratio, token_topk)
        return result.sort(dim=-1, descending=True).values
    block_indices = block_indices.contiguous()
    query_positions = query_positions.to(device=block_indices.device)
    sequence_lengths = sequence_lengths.to(device=block_indices.device)
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError('QSA positions and lengths must match selected block rows')
    output = torch.empty((rows, final_topk), dtype=torch.int32,
                         device=block_indices.device)
    if rows:
        _expand_ordered_blocks[(rows,)](
            block_indices, query_positions, sequence_lengths, output,
            block_indices.stride(0), query_positions.stride(0),
            sequence_lengths.stride(0), output.stride(0),
            BLOCK_TOPK=block_topk, RATIO=compress_ratio,
            TOKEN_TOPK=token_topk, FINAL_TOPK=final_topk,
            BLOCK_SIZE=triton.next_power_of_2(block_topk),
            OUTPUT_SIZE=triton.next_power_of_2(final_topk), num_warps=8,
        )
    return output
