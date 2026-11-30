import torch


def gather_draft_kv(cache, indices, head_dim, tokens_per_request=1, valid_lengths=None):
    if cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("DFLY FP8 KV requires packed E4M3 bytes")
    if head_dim not in (512, 576) or cache.shape[-1] != 528 + 2 * (head_dim - 512):
        raise ValueError("DFLY FP8 KV requires 512 FP8 values, four FP32 scales and optional BF16 RoPE")
    if not cache.is_contiguous() or indices.ndim != 2:
        raise ValueError("DFLY FP8 KV requires contiguous cache and two-dimensional indices")
    if cache.is_cuda:
        from lightop import op
        rows, width = indices.shape
        if rows == 0:
            return torch.empty((0, 1, head_dim), dtype=torch.bfloat16, device=cache.device), indices
        if indices.dtype != torch.int32 or not indices.is_contiguous():
            raise ValueError("LightOp DFLY gather requires contiguous INT32 indices")
        output = torch.empty((rows, width, head_dim), dtype=torch.bfloat16, device=cache.device)
        compact = torch.empty_like(indices)
        if valid_lengths is None:
            valid_lengths = torch.full((rows,), width, dtype=torch.int32, device=cache.device)
        op.decode_gather_and_up_convert_with_indices(
            cache.view(torch.uint8).reshape(-1, cache.shape[-1]), indices, output,
            valid_lengths, compact, tokens_per_request=tokens_per_request if head_dim == 576 else 1,
        )
        return output.view(-1, 1, head_dim), compact
    raw = cache.view(torch.uint8).reshape(-1, cache.shape[-1])
    valid = indices >= 0
    slots, inverse = torch.unique(indices.clamp_min(0).reshape(-1), return_inverse=True)
    selected = raw[slots.long()]
    values = selected[:, :512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
    scales = selected[:, 512:528].contiguous().view(torch.float32)
    unpacked = (values * scales.unsqueeze(-1)).reshape(-1, 512).to(torch.bfloat16)
    if head_dim > 512:
        rope = selected[:, 528:].contiguous().view(torch.bfloat16)
        unpacked = torch.cat((unpacked, rope), dim=-1)
    remapped = inverse.reshape_as(indices).to(torch.int32)
    remapped.masked_fill_(~valid, -1)
    return unpacked.unsqueeze(1), remapped
