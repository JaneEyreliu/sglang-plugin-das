import ctypes as c
from pathlib import Path
import torch

P = c.c_void_p

class PrepareArgs(c.Structure):
    _fields_ = [
        ("req_pool_indices", P),
        ("start_positions", P),
        ("verify_cache_locs", P),
        ("req_to_device_buffer", P),
        ("req_device_buffer_tokens", P),
        ("req_device_buffer_token_locs", P),
        ("mapping", P),
        ("devbuf_stride0", c.c_int64),
        ("tok_stride0", c.c_int64),
        ("tok_stride1", c.c_int64),
        ("loc_stride0", c.c_int64),
        ("loc_stride1", c.c_int64),
        ("bs", c.c_int32),
        ("width", c.c_int32),
        ("extra_start", c.c_int32),
        ("num_layers", c.c_int32),
        ("rid_i64", c.c_int32),
        ("pos_i64", c.c_int32),
        ("vcl_i64", c.c_int32),
        ("devbuf_i64", c.c_int32),
        ("map_i64", c.c_int32),
    ]

class CommitArgs(c.Structure):
    _fields_ = [
        ("req_pool_indices", P),
        ("seq_lens", P),
        ("accept_indices", P),
        ("verify_cache_locs", P),
        ("mapping", P),
        ("req_to_token", P),
        ("req_to_device_buffer", P),
        ("req_to_host_pool", P),
        ("req_device_buffer_tokens", P),
        ("req_device_buffer_token_locs", P),
        ("out_src_dev_locs", P),
        ("out_dst_dev_locs", P),
        ("out_host_locs", P),
        ("rtt_stride0", c.c_int64),
        ("devbuf_stride0", c.c_int64),
        ("host_stride0", c.c_int64),
        ("tok_stride0", c.c_int64),
        ("tok_stride1", c.c_int64),
        ("loc_stride0", c.c_int64),
        ("loc_stride1", c.c_int64),
        ("bs", c.c_int32),
        ("width", c.c_int32),
        ("verify_width", c.c_int32),
        ("device_buffer_size", c.c_int32),
        ("bank_start", c.c_int32),
        ("num_layers", c.c_int32),
        ("rid_i64", c.c_int32),
        ("seq_i64", c.c_int32),
        ("acc_i64", c.c_int32),
        ("vcl_i64", c.c_int32),
        ("map_i64", c.c_int32),
        ("rtt_i64", c.c_int32),
        ("devbuf_i64", c.c_int32),
        ("host_i64", c.c_int32),
    ]

_LIB = None

def _get_lib():
    global _LIB
    if _LIB is None:
        so = Path(__file__).resolve().with_name("libspec_fuse.so")
        lib = c.CDLL(str(so))
        lib.launch_spec_prepare_verify.argtypes = [c.POINTER(PrepareArgs), P]
        lib.launch_spec_prepare_verify.restype = c.c_int
        lib.launch_spec_commit_accept.argtypes = [c.POINTER(CommitArgs), P]
        lib.launch_spec_commit_accept.restype = c.c_int
        _LIB = lib
    return _LIB

def _is_i64(t: torch.Tensor) -> int:
    if t.dtype == torch.int64:
        return 1
    if t.dtype == torch.int32:
        return 0
    raise TypeError(f"Unsupported index dtype: {t.dtype}")

def prepare_verify_fused(
    req_pool_indices: torch.Tensor,
    start_positions: torch.Tensor,
    verify_cache_locs: torch.Tensor,
    req_to_device_buffer: torch.Tensor,
    req_device_buffer_tokens: torch.Tensor,
    req_device_buffer_token_locs: torch.Tensor,
    mapping: torch.Tensor,
    width: int,
    extra_start: int,
) -> bool:
    if not (
        req_pool_indices.is_contiguous()
        and start_positions.is_contiguous()
        and verify_cache_locs.is_contiguous()
        and req_to_device_buffer.stride(1) == 1
        and req_device_buffer_tokens.stride(2) == 1
        and req_device_buffer_token_locs.stride(2) == 1
        and mapping.is_contiguous()
        and req_device_buffer_tokens.dtype == torch.int32
        and req_device_buffer_token_locs.dtype == torch.int32
    ):
        return False
    bs = int(req_pool_indices.numel())
    if bs <= 0:
        return True
    args = PrepareArgs(
        req_pool_indices.data_ptr(),
        start_positions.data_ptr(),
        verify_cache_locs.data_ptr(),
        req_to_device_buffer.data_ptr(),
        req_device_buffer_tokens.data_ptr(),
        req_device_buffer_token_locs.data_ptr(),
        mapping.data_ptr(),
        int(req_to_device_buffer.stride(0)),
        int(req_device_buffer_tokens.stride(0)),
        int(req_device_buffer_tokens.stride(1)),
        int(req_device_buffer_token_locs.stride(0)),
        int(req_device_buffer_token_locs.stride(1)),
        bs,
        int(width),
        int(extra_start),
        int(req_device_buffer_tokens.shape[0]),
        _is_i64(req_pool_indices),
        _is_i64(start_positions),
        _is_i64(verify_cache_locs),
        _is_i64(req_to_device_buffer),
        _is_i64(mapping),
    )
    stream = torch.cuda.current_stream(req_pool_indices.device).cuda_stream
    rc = _get_lib().launch_spec_prepare_verify(c.byref(args), P(stream))
    if rc != 0:
        raise RuntimeError(f"launch_spec_prepare_verify failed with HIP error {rc}")
    return True

def commit_accept_fused(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    accept_indices: torch.Tensor,
    verify_cache_locs: torch.Tensor,
    mapping: torch.Tensor,
    req_to_token: torch.Tensor,
    req_to_device_buffer: torch.Tensor,
    req_to_host_pool: torch.Tensor,
    req_device_buffer_tokens: torch.Tensor,
    req_device_buffer_token_locs: torch.Tensor,
    out_src_dev_locs: torch.Tensor,
    out_dst_dev_locs: torch.Tensor,
    out_host_locs: torch.Tensor,
    verify_width: int,
    device_buffer_size: int,
    bank_start: int,
) -> bool:
    bs = int(req_pool_indices.numel())
    width = int(accept_indices.shape[1])
    if bs <= 0 or bs * width > 256:
        return False
    if not (
        req_pool_indices.is_contiguous()
        and seq_lens.is_contiguous()
        and accept_indices.is_contiguous()
        and verify_cache_locs.is_contiguous()
        and mapping.is_contiguous()
        and req_to_token.stride(1) == 1
        and req_to_device_buffer.stride(1) == 1
        and req_to_host_pool.stride(1) == 1
        and req_device_buffer_tokens.stride(2) == 1
        and req_device_buffer_token_locs.stride(2) == 1
        and req_device_buffer_tokens.dtype == torch.int32
        and req_device_buffer_token_locs.dtype == torch.int32
    ):
        return False
    args = CommitArgs(
        req_pool_indices.data_ptr(),
        seq_lens.data_ptr(),
        accept_indices.data_ptr(),
        verify_cache_locs.data_ptr(),
        mapping.data_ptr(),
        req_to_token.data_ptr(),
        req_to_device_buffer.data_ptr(),
        req_to_host_pool.data_ptr(),
        req_device_buffer_tokens.data_ptr(),
        req_device_buffer_token_locs.data_ptr(),
        out_src_dev_locs.data_ptr(),
        out_dst_dev_locs.data_ptr(),
        out_host_locs.data_ptr(),
        int(req_to_token.stride(0)),
        int(req_to_device_buffer.stride(0)),
        int(req_to_host_pool.stride(0)),
        int(req_device_buffer_tokens.stride(0)),
        int(req_device_buffer_tokens.stride(1)),
        int(req_device_buffer_token_locs.stride(0)),
        int(req_device_buffer_token_locs.stride(1)),
        bs,
        width,
        int(verify_width),
        int(device_buffer_size),
        int(bank_start),
        int(req_device_buffer_tokens.shape[0]),
        _is_i64(req_pool_indices),
        _is_i64(seq_lens),
        _is_i64(accept_indices),
        _is_i64(verify_cache_locs),
        _is_i64(mapping),
        _is_i64(req_to_token),
        _is_i64(req_to_device_buffer),
        _is_i64(req_to_host_pool),
    )
    stream = torch.cuda.current_stream(req_pool_indices.device).cuda_stream
    rc = _get_lib().launch_spec_commit_accept(c.byref(args), P(stream))
    if rc != 0:
        raise RuntimeError(f"launch_spec_commit_accept failed with HIP error {rc}")
    return True
