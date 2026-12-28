# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe import fused_moe_triton_kernels as native

globals().update({name: value for name, value in vars(native).items()
                  if not name.startswith("__")})


@triton.jit
def fused_moe_kernel_gptq_awq(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    a_scale_ptr,
    b_zp_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bze,
    stride_bzk,
    stride_bzn,
    group_size: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr,
    use_int4_w4a8: tl.constexpr,
    use_mxfp4_w4a8: tl.constexpr,
    use_mxfp4_w4a16: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    even_Ks: tl.constexpr,
    filter_expert: tl.constexpr,
):
    """
    Implements the fused computation for a Mixture of Experts (MOE) using
    token and expert matrices.
    Key Parameters:
    - A: The input tensor representing tokens with shape (*, K), where '*' can
        be any shape representing batches and K is the feature dimension of
        each token.
    - B: The stacked MOE weight tensor with shape (E, N, K), where E is
        the number of experts, K is the input feature dimension, and N is
        the output feature dimension.
    - C: The output cache tensor with shape (M, topk, N), where M is the
        total number of tokens post padding, topk is the number of times
        each token is repeated, and N is the output feature dimension.
    - sorted_token_ids: A tensor containing the sorted indices of tokens,
        repeated topk times and arranged by the expert index they are
        assigned to.
    - expert_ids: A tensor containing the indices of the expert for each
        block. It determines which expert matrix from B should be used for
        each block in A.
    This kernel performs the multiplication of a token by its corresponding
    expert matrix as determined by `expert_ids`. The sorting of
    `sorted_token_ids` by expert index and padding ensures divisibility by
    BLOCK_SIZE_M, which is necessary to maintain consistency in block matrix
    multiplication across different blocks processed by the same expert.
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if filter_expert and off_experts == -1:
        # -----------------------------------------------------------
        # Write back zeros to the output when the expert is not
        # in the current expert parallel rank.
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    if use_int4_w4a16 or use_int4_w4a8 or use_mxfp4_w4a16 or use_mxfp4_w4a8:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] // 2) * stride_bk
            + offs_bn[None, :] * stride_bn
        )
        b_shifter = (offs_k[:, None] % 2) * 4
    elif use_int8_w8a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_k[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )

    if not has_zp and (use_int4_w4a16 or use_int4_w4a8):
        b_zp_num = 8
    if not has_zp and use_int8_w8a16:
        b_zp_num = 128
    elif has_zp and use_int4_w4a16:
        b_zp_shifter = (offs_bn[None, :] % 2) * 4

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to fp16 after the loop.
    if use_int4_w4a8:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        a_scale = tl.load(
            a_scale_ptr + (offs_token // top_k) * stride_asm,
            mask=token_mask,
            other=0.0,
        )[:, None]
        channel_scale = tl.load(
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
        )
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the
        # K dimension.

        if not even_Ks:
            k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
            k_other = 0.0
        else:
            k_mask = None
            k_other = None

        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        # Packed INT4 B is K/2 bytes wide. When K is not a multiple of
        # BLOCK_SIZE_K (e.g. TP4 down_proj K=160, BLOCK_SIZE_K=64) an
        # unmasked load overruns the last packed K tile.
        if not even_Ks:
            b = tl.load(b_ptrs, mask=k_mask, other=(0x88 if use_int4_w4a8 else 0))
        else:
            b = tl.load(b_ptrs)
        if use_int4_w4a16 or use_int4_w4a8 or use_mxfp4_w4a16 or use_mxfp4_w4a8:
            b = (b >> b_shifter) & 0xF
            if use_mxfp4_w4a16 or use_mxfp4_w4a8:
                # MXFP4 stores two E2M1 values per byte.  Its nibble is not a
                # signed/zero-point INT4 value:
                #   magnitude codes 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6
                #   bit 3                   -> sign
                # Decode only the current GEMM tile so packed weights remain
                # resident and no model-wide BF16 expansion is needed.  Every
                # magnitude is exactly representable in BF16 (and FP8), so the
                # lookup runs directly in BF16 without an FP32 intermediate.
                b_magnitude_code = b & 0x7
                b_magnitude = tl.where(
                    b_magnitude_code <= 4,
                    b_magnitude_code.to(tl.bfloat16)
                    * tl.full((), 0.5, tl.bfloat16),
                    tl.where(
                        b_magnitude_code == 5,
                        tl.full((), 3.0, tl.bfloat16),
                        tl.where(
                            b_magnitude_code == 6,
                            tl.full((), 4.0, tl.bfloat16),
                            tl.full((), 6.0, tl.bfloat16),
                        ),
                    ),
                )
                b = tl.where((b & 0x8) == 0, b_magnitude, -b_magnitude)

        if not use_int4_w4a8:
            b_scale_ptrs = (
                b_scale_ptr
                + off_experts * stride_bse
                + offs_bn[None, :] * stride_bsn
                + ((offs_k[:, None] + BLOCK_SIZE_K * k) // group_size) * stride_bsk
            )
            b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
            if use_mxfp4_w4a16 or use_mxfp4_w4a8:
                # The checkpoint scale byte is OCP UE8M0 with exponent bias 127.
                # 2^(E-127) is exactly the BF16 bit pattern E << 7 (sign 0,
                # exponent E, mantissa 0), so a single shift + bitcast replaces
                # exp2 without an FP32 intermediate.  Scale code 255 is reserved
                # and does not occur in valid weights.
                b_scale = (
                    (b_scale.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
                )
            else:
                b_scale = b_scale.to(tl.float32)

        if has_zp and use_int4_w4a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + (offs_bn[None, :] // 2) * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = (b_zp >> b_zp_shifter) & 0xF
            b_zp = b_zp.to(tl.float32)
        elif has_zp and use_int8_w8a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + offs_bn[None, :] * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = b_zp.to(tl.float32)

        # We accumulate along the K dimension.
        if use_int4_w4a8:
            b = (b.to(tl.int16) - 8).to(tl.int8)
            accumulator = tl.dot(
                a, b, acc=accumulator, out_dtype=tl.int32
            )
        elif has_zp:
            b = ((b.to(tl.float32) - b_zp) * b_scale).to(compute_type)
            accumulator = tl.dot(a, b, acc=accumulator)
        elif use_mxfp4_w4a16:
            # WFP4 A16: dequantize E2M1 x UE8M0 directly in BF16.
            b = b * b_scale
            accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
        elif use_mxfp4_w4a8:
            # WFP4 A8: quantize the BF16 activation tile per token to FP8
            # (E4M3) in BF16 arithmetic, cast the decoded E2M1 magnitude to
            # FP8 (exact), run FP8 x FP8 tensor core, then apply the per-token
            # activation scale and the UE8M0 weight group scale on the FP32
            # accumulator.  One FP8 MMAC covers exactly one MXFP4 scale group
            # (BLOCK_SIZE_K == group_size is enforced at launch).
            fp8_max: tl.constexpr = 448.0
            a_absmax = tl.maximum(
                tl.max(tl.abs(a), axis=1), 1.0e-10
            )
            a_qscale = a_absmax / fp8_max
            a_fp8 = tl.clamp(
                a / a_qscale[:, None], -fp8_max, fp8_max
            ).to(tl.float8e4nv)
            b_fp8 = b.to(tl.float8e4nv)
            # b_scale is repeated along the K rows within one MXFP4 group.
            # Reduce that repeated view to the per-output-column group scale.
            b_group_scale = tl.max(b_scale, axis=0)
            accumulator += (
                tl.dot(a_fp8, b_fp8)
                * a_qscale[:, None]
                * b_group_scale[None, :]
            )
        else:
            b = ((b.to(tl.float32) - b_zp_num) * b_scale).to(compute_type)
            accumulator = tl.dot(a, b, acc=accumulator)

        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        if use_int4_w4a16 or use_int4_w4a8 or use_mxfp4_w4a16 or use_mxfp4_w4a8:
            b_ptrs += (BLOCK_SIZE_K // 2) * stride_bk
        else:
            b_ptrs += BLOCK_SIZE_K * stride_bk

    if use_int4_w4a8:
        accumulator = accumulator.to(tl.float32) * a_scale * channel_scale

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    # -----------------------------------------------------------
    # Write back the block of the output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def invoke_w4a8(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor],
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: Dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    use_mxfp4_w4a16: bool,
    use_mxfp4_w4a8: bool,
    per_channel_quant: bool,
    block_shape: Optional[List[int]] = None,
    no_combine: bool = False,
    a_use_tma: bool = False,
    b_use_tma: bool = False,
    c_sorted: bool = False,
    filter_expert: bool = True,
    fuse_sum_all_reduce: bool = False,
    router_topk: int = 1,
    fuse_add_to_output: bool = False,
    add_output_mask: Optional[torch.Tensor] = None,
    mask_output: bool = False,
    lora_preserve_base: bool = False,
    fuse_swiglu: bool = False,
    use_int4_w4a8: bool = False,
) -> None:
    assert topk_weights.stride(1) == 1
    assert sorted_token_ids.stride(0) == 1

    if fuse_swiglu:
        # The epilogue assumes an interleaved-gate/up bf16 up-GEMM writing a
        # plain half-width output; every other output flavor is out of scope.
        # In particular the LoRA output paths (fuse_add_to_output / mask_output)
        # address C at full width N and would corrupt the half-width buffer.
        assert not (use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16 or use_int4_w4a8 or use_mxfp4_w4a16 or use_mxfp4_w4a8)
        assert bias is None
        assert not mul_routed_weight
        assert not (fuse_add_to_output or mask_output or fuse_sum_all_reduce)
        assert not lora_preserve_base
        assert compute_type == tl.bfloat16

    if use_fp8_w8a8:
        swap_ab = should_enable_swap_ab(config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"])
    else:
        swap_ab = False

    padded_size = 0
    if use_fp8_w8a8:
        assert B_scale is not None
        if block_shape is None:
            # activation tensor-wise fp8 quantization, dynamic or static
            padded_size = padding_size
            # activations apply per-token quantization when weights apply per-channel quantization by default
            A, A_scale = scaled_fp8_quant(
                A, A_scale, use_per_token_if_dynamic=per_channel_quant
            )
        else:
            # activation block-wise fp8 quantization
            assert len(block_shape) == 2
            block_n, block_k = block_shape[0], block_shape[1]
            if A.dtype == torch.float8_e4m3fn:
                # Pre-quantized activation (SGLANG_OPT_MOE_QUANT_ONCE): the
                # caller already ran the per-token-group quant; A_scale holds
                # the matching scales (row- or column-major, strides are
                # passed to the kernel below).
                assert A_scale is not None
            elif _is_cuda:
                A, A_scale = sglang_per_token_group_quant_fp8(A, block_k)
            else:
                A, A_scale = per_token_group_quant_fp8(A, block_k)
            assert triton.cdiv(A.shape[-1], block_k) == A_scale.shape[-1]
            assert triton.cdiv(B.shape[-2], block_n) == B_scale.shape[-2]
            assert triton.cdiv(B.shape[-1], block_k) == B_scale.shape[-1]
    elif use_int8_w8a8:
        assert B_scale is not None
        if block_shape is None:
            # activation channel-wise int8 quantization
            assert per_channel_quant, (
                "int8 quantization only supports channel-wise quantization except for block-wise quantization"
            )
            A, A_scale = per_token_quant_int8(A)
        else:
            # activation block-wise int8 quantization
            assert len(block_shape) == 2
            block_n, block_k = block_shape[0], block_shape[1]
            if _is_cuda:
                A, A_scale = sglang_per_token_group_quant_int8(A, block_k)
            else:
                A, A_scale = per_token_group_quant_int8(A, block_k)
            assert triton.cdiv(A.shape[-1], block_k) == A_scale.shape[-1]
            assert triton.cdiv(B.shape[-2], block_n) == B_scale.shape[-2]
            assert triton.cdiv(B.shape[-1], block_k) == B_scale.shape[-1]
    elif use_int8_w8a16 or use_int4_w4a16 or use_int4_w4a8 or use_mxfp4_w4a16 or use_mxfp4_w4a8:
        assert B_scale is not None
        assert block_shape is None or block_shape[0] == 0
        if use_int4_w4a16 and per_channel_quant:
            assert B_zp is None, "dynamic W4A8 requires symmetric INT4 weights"
            A, A_scale = per_token_quant_int8(A)
    else:
        assert A_scale is None
        assert B_scale is None

    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
    )

    K = B.shape[2] - padded_size
    if K % config["BLOCK_SIZE_K"] == 0:
        even_Ks = True
    else:
        even_Ks = False

    if fuse_sum_all_reduce:
        assert not c_sorted, "fuse_sum_all_reduce only supports c_sorted=False"
    if fuse_add_to_output:
        assert not fuse_sum_all_reduce, (
            "fuse_add_to_output and fuse_sum_all_reduce are mutually exclusive"
        )
        assert add_output_mask is not None, (
            "add_output_mask required when fuse_add_to_output=True"
        )
    # ===== TO BE REFACTORED ====
    if mask_output:
        assert not fuse_add_to_output, (
            "mask_output and fuse_add_to_output are mutually exclusive"
        )
        assert not fuse_sum_all_reduce, (
            "mask_output and fuse_sum_all_reduce are mutually exclusive"
        )
        assert add_output_mask is not None, (
            "add_output_mask required when mask_output=True"
        )
    # ===== END TO BE REFACTORED ====

    use_int4_w4a8 = use_int4_w4a16 and per_channel_quant
    if (
        use_int4_w4a8
        or (
            (use_int8_w8a16 or use_int4_w4a16 or use_int4_w4a8 or use_mxfp4_w4a16 or use_mxfp4_w4a8)
            and block_shape is not None
            and block_shape[1] > 0
        )
    ):
        # Kimi-K3 checkpoint weights use packed E2M1 values plus uint8 UE8M0
        # group scales.  On HCU, keep the packed tensors resident and select
        # native tile-wise decode instead of treating them as affine INT4.
        # Other platforms and ordinary INT4 checkpoints preserve the existing
        # GPTQ/AWQ behavior.
        if use_mxfp4_w4a16 or use_mxfp4_w4a8:
            assert _is_hcu, "MXFP4 Triton MoE is only supported on HCU"
            assert not use_int4_w4a16 and not use_int4_w4a8, (
                "MXFP4 and affine INT4 modes are exclusive"
            )
            assert B_scale is not None and B_scale.dtype == torch.uint8, (
                "MXFP4 requires uint8 UE8M0 scales"
            )
            assert B_zp is None, "MXFP4 E2M1 does not use an affine zero point"
        if use_int4_w4a8:
            assert B_zp is None, "INT4 W4A8 does not use an affine zero point"
        if use_mxfp4_w4a8:
            # One FP8 MMAC must cover exactly one MXFP4 scale group so that
            # its UE8M0 scale can be applied after the MMAC.  Copy the config
            # to keep the caller's cached/default config immutable.
            config = dict(config)
            config["BLOCK_SIZE_K"] = block_shape[1]
            even_Ks = K % config["BLOCK_SIZE_K"] == 0
        assert (
            not fuse_sum_all_reduce
        ), "fuse_sum_all_reduce is not supported for GPTQ/AWQ kernels"
        assert B_scale is not None and B_scale.ndim == 3
        assert B_zp is None or B_zp.ndim == 3
        assert bias is None
        if use_int4_w4a8:
            assert A_scale is not None and A_scale.ndim == 2
        fused_moe_kernel_gptq_awq[grid](
            A,
            B,
            C,
            B_scale,
            A_scale,
            B_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            B.shape[1],
            A.shape[1],
            sorted_token_ids.shape[0],
            topk_ids.numel(),
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(-2),
            C.stride(-1),
            A_scale.stride(0) if A_scale is not None else 0,
            B_scale.stride(0),
            B_scale.stride(2),
            B_scale.stride(1),
            B_zp.stride(0) if B_zp is not None else 0,
            B_zp.stride(2) if B_zp is not None else 0,
            B_zp.stride(1) if B_zp is not None else 0,
            group_size=A.shape[1] if use_int4_w4a8 else block_shape[1],
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            has_zp=B_zp is not None,
            use_int4_w4a16=use_int4_w4a16,
            use_int4_w4a8=use_int4_w4a8,
            use_mxfp4_w4a8=use_mxfp4_w4a8,
            use_mxfp4_w4a16=use_mxfp4_w4a16,
            use_int8_w8a16=use_int8_w8a16,
            even_Ks=even_Ks,
            filter_expert=filter_expert,
            **config,
        )

    else:
        if a_use_tma or b_use_tma:
            _set_triton_tma_allocator()

        if a_use_tma:
            a_desc = TensorDescriptor(
                A, A.shape, A.stride(), [config["BLOCK_SIZE_M"], config["BLOCK_SIZE_K"]]
            )
        else:
            a_desc = None
        if b_use_tma:
            # B is constant weights -> cache descriptor
            b_desc = _get_b_tma_desc_cached(
                B,
                config["BLOCK_SIZE_N"],
                config["BLOCK_SIZE_K"],
            )
        else:
            b_desc = None

        pdl_kwargs = (
            {"USE_GDC": True, "launch_pdl": True, "GDC_EARLY": A.shape[0] <= 512}
            if is_arch_support_pdl()
            else {}
        )
        fused_moe_kernel[grid](
            A,
            a_desc,
            B,
            b_desc,
            bias,
            C,
            A_scale,
            B_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            add_output_mask,
            B.shape[1],
            B.shape[2] - padded_size,
            sorted_token_ids.shape[0],
            topk_ids.numel(),
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            bias.stride(0) if bias is not None else 0,
            bias.stride(1) if bias is not None else 0,
            C.stride(-2),
            C.stride(-1),
            A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0,
            A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
            B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
            B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
            B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
            0 if block_shape is None else block_shape[0],
            0 if block_shape is None else block_shape[1],
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            per_channel_quant=per_channel_quant,
            even_Ks=even_Ks,
            c_sorted=c_sorted,
            filter_expert=filter_expert,
            swap_ab=swap_ab,
            FUSE_ADD_TO_OUTPUT=fuse_add_to_output,
            MASK_OUTPUT=mask_output,
            LORA_PRESERVE_BASE=lora_preserve_base,
            FUSE_SUM_ALL_REDUCE=fuse_sum_all_reduce,
            ROUTER_TOPK=router_topk,
            FUSE_SWIGLU=fuse_swiglu,
            **pdl_kwargs,
            **config,
        )


def run_w4a8(original, *args, **kwargs):
    import inspect
    bound = inspect.signature(original).bind(*args, **kwargs)
    bound.apply_defaults()
    values = dict(bound.arguments)
    values.setdefault("use_mxfp4_w4a16", False)
    values.setdefault("use_mxfp4_w4a8", False)
    from lightop.quant import per_token_quant_int8
    globals()["per_token_quant_int8"] = per_token_quant_int8
    return invoke_w4a8(**values)
