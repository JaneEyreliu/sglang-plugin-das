import torch


def gather_draft_kv(cache, indices, head_dim):
    if cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("DFLY FP8 KV requires packed E4M3 bytes")
    if head_dim not in (512, 576) or cache.shape[-1] != 528 + 2 * (head_dim - 512):
        raise ValueError("DFLY FP8 KV requires 512 FP8 values, four FP32 scales and optional BF16 RoPE")
    if not cache.is_contiguous() or indices.ndim != 2:
        raise ValueError("DFLY FP8 KV requires contiguous cache and two-dimensional indices")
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
