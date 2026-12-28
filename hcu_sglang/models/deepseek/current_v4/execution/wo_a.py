import torch
from sglang.srt.environ import envs
from hcu_sglang.utils.detection import is_hcu


def apply_wo_a_bf16_matmul(o, wo_a, is_decode, is_target_verify=False,
                           fuse_mxfp8_quant=False, is_prefill=False, fast_path=False,
                           fp8_grid=False, emit_fp8=False):
    if (
        is_hcu() and envs.SGLANG_HCU_OPT_WO_A_TOKEN_MAJOR.get()
        and o.is_cuda
        and o.device == wo_a.device
        and fast_path
        and (is_decode or is_target_verify)
        and not (fuse_mxfp8_quant or fp8_grid or emit_fp8)
        and 2 <= o.shape[0] <= 32
        and o.shape[1:] == (8, 4096)
        and wo_a.shape == (8, 1024, 4096)
        and o.dtype == wo_a.dtype == torch.bfloat16
        and o.is_contiguous()
        and wo_a.is_contiguous()
    ):
        # The G8 einsum otherwise produces group-major output and flattening
        # copies it before wo_b. Preserve the reduction and write its layout.
        result = torch.empty(
            (o.shape[0], 8, 1024), dtype=o.dtype, device=o.device
        )
        with torch.no_grad():
            torch.bmm(
                o.transpose(0, 1), wo_a.transpose(1, 2), out=result.transpose(0, 1)
            )
        return result
    from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul
    return _apply_wo_a_bf16_matmul(o, wo_a, is_decode=is_decode,
        is_target_verify=is_target_verify, fuse_mxfp8_quant=fuse_mxfp8_quant,
        is_prefill=is_prefill, fast_path=fast_path, fp8_grid=fp8_grid, emit_fp8=emit_fp8)
