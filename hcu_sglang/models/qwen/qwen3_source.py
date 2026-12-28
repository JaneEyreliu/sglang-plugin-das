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

# Adapted from qwen2.py
from __future__ import annotations
import types
import torch
import sglang.srt.models.qwen3 as upstream
from sglang.srt.runtime_context import get_server_args
from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from hcu_sglang.utils.detection import is_hcu

globals().update({name: value for name, value in vars(upstream).items()
                  if not name.startswith("__")})
_is_hcu = is_hcu()
_use_fused_qwen_bailing_rotary = get_bool_env_var("SGLANG_USE_FUSED_RMS_ROTARY")
_has_fused_qk_norm_mrope = False
_has_fused_qk_norm_rope = False
if _use_aiter:
    try:
        from aiter import fused_qk_norm_mrope_3d_cache_pts_quant_shuffle

        _has_fused_qk_norm_mrope = True
        logger.info("aiter fused_qk_norm_mrope_3d kernel available")
    except ImportError:
        pass
    try:
        from aiter import fused_qk_norm_rope_cache_pts_quant_shuffle

        _has_fused_qk_norm_rope = True
        logger.info("aiter fused_qk_norm_rope kernel available")
    except ImportError:
        pass

if _is_hcu and _use_fused_qwen_bailing_rotary:
    from lightop import rms_rotary_embedding_fuse_with_kv_store


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        start_layer: int = 0,
        rope_theta: float = 1000000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        head_dim: Optional[int] = None,
        max_position_embeddings: int = 32768,
        quant_config: Optional[QuantizationConfig] = None,
        rms_norm_eps: float = None,
        attention_bias: bool = False,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        enable_prefill_qk_norm_rope: bool = False,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.hidden_size = hidden_size
        self.start_layer = start_layer
        self.total_num_heads = num_heads
        attn_tp_size = get_parallel().attn_tp_size

        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        norm_kwargs = (
            dict(
                weight_dtype=torch.float32,
                cast_x_before_out_mul=True,
            )
            if get_exec().deterministic.rl_on_policy_target is not None
            else {}
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps, **norm_kwargs)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps, **norm_kwargs)

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )
        if (
            _is_npu
            and quant_config is not None
            and quant_config.get_name() == "modelslim"
        ):
            quant_config.init_kv_cache(self.attn, prefix, qkv_proj=self.qkv_proj)
        self.alt_stream = alt_stream
        self.use_jit_qk_norm_rope = can_use_jit_qk_norm_rope(
            self.q_norm,
            self.k_norm,
            self.rotary_emb,
            self.head_dim,
            torch.get_default_dtype(),
        )

        # Qwen3 guarantees matching norm eps and full-head NeoX RoPE; these
        # CUDA head sizes also select the non-fallback RoPE implementation.
        self.use_table_qk_norm_rope = (
            _is_cuda
            and get_exec().kernel.enable_fused_qk_norm_rope
            and not get_exec().deterministic.enable_deterministic_inference
            and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            and get_exec().deterministic.rl_on_policy_target is None
            and get_exec().graph.cuda_graph_config.prefill.tc_compiler != "inductor"
            and (
                type(self.rotary_emb) is RotaryEmbedding
                or (
                    # At head_dim 256, triton_mrope_fused's BF16 rounding differs.
                    type(self.rotary_emb) is MRotaryEmbedding
                    and self.rotary_emb.mrope_section is not None
                    and self.head_dim in (64, 128)
                )
            )
            and self.head_dim in (64, 128, 256)
        )
        self.table_rope_positions_ndim = (
            2 if type(self.rotary_emb) is MRotaryEmbedding else 1
        )

        # Only the ordinary dense-Qwen3 caller opts in; inherited callers stay native.
        self.use_prefill_qk_norm_rope = (
            enable_prefill_qk_norm_rope
            and self.use_table_qk_norm_rope
            and type(self) is Qwen3Attention
            and type(self.rotary_emb) is RotaryEmbedding
            and quant_config is None
            and attn_tp_size == 1
            and self.head_dim == 128
            and torch.cuda.get_device_capability()[0] == 9
            and attention_backends()[0] in ("fa3", "flashinfer")
            and get_spec().speculative_algorithm is None
            and self.rotary_emb.is_neox_style
            and self.rotary_emb.rotary_dim == self.head_dim
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
        )
        self.page_size = 64
        self.layer_id = layer_id
        if get_server_args().kv_cache_dtype == "fp8_e4m3":
            self.kv_cache_dtype = torch.float8_e4m3fn
        elif get_server_args().kv_cache_dtype == "fp8_e5m2":
            self.kv_cache_dtype = torch.float8_e5m2
        elif get_server_args().kv_cache_dtype in ("bf16", "bfloat16"):
            self.kv_cache_dtype = torch.bfloat16

        self.use_fused_qk_norm_mrope = (
            _has_fused_qk_norm_mrope
            and isinstance(self.rotary_emb, MRotaryEmbedding)
            and getattr(self.rotary_emb, "mrope_section", None) is not None
        )
        # The 1D kernel is instantiated for these head sizes, indexes
        # cos_sin_cache as [pos, rotary_dim] and takes one eps for both norms;
        # scaled-RoPE subclasses stay on the unfused path.
        self.use_fused_qk_norm_rope = (
            _has_fused_qk_norm_rope
            and type(self.rotary_emb) is RotaryEmbedding
            and self.rotary_emb.rotary_dim == self.head_dim
            and self.head_dim in (64, 128, 256, 512)
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
        )
        # Built on first use: the KV scales are set after __init__, by
        # process_weights_after_loading or load_kv_cache_scales.
        self._fused_kv_scales: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def forward_prepare_native(self, positions, hidden_states, forward_batch):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if _is_hcu and _use_fused_qwen_bailing_rotary:
            # Fused RMSNorm + RoPE + kv_store path through custom op.
            cos_sin_cache = self.rotary_emb.cos_sin_cache
            if cos_sin_cache.device != q.device or cos_sin_cache.dtype != q.dtype:
                cos_sin_cache = cos_sin_cache.to(
                    q.device, dtype=q.dtype, non_blocking=True
                )
                # Persist the converted cache so we don't re-copy/re-allocate
                # on every forward when the original buffer starts on CPU.
                self.rotary_emb.cos_sin_cache = cos_sin_cache
            k_cache, v_cache = get_kv_layers().read(self.attn.layer_id).kv()

            q, k, v = rms_rotary_embedding_fuse_with_kv_store(
                positions,
                q,
                k,
                v,
                cos_sin_cache,
                self.head_dim,
                self.page_size,
                k_cache,
                v_cache,
                forward_batch.out_cache_loc,
                is_neox=True,
                weight_q=self.q_norm.weight,
                weight_k=self.k_norm.weight,
                output_dtype=self.kv_cache_dtype,
                residual_q=None,
                residual_k=None,
                k_scale=None,
                v_scale=None,
                epsilon=self.q_norm.variance_epsilon,
            )
        else:
            if (
                self.use_table_qk_norm_rope
                and forward_batch.forward_mode.is_decode()
                and qkv.dtype == torch.bfloat16
                and self.q_norm.weight.dtype == torch.bfloat16
                and self.k_norm.weight.dtype == torch.bfloat16
                and positions.ndim == self.table_rope_positions_ndim
            ):
                axis_map = None
                if positions.ndim == 2:
                    axis_map = self.rotary_emb.axis_map
                    self.rotary_emb._match_cos_sin_cache_dtype(qkv)
                table_qk_norm_rope_(
                    qkv,
                    positions,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.rotary_emb.cos_sin_cache,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.q_norm.variance_epsilon,
                    match_cuda=True,
                    axis_map=axis_map,
                )
            elif (
                self.use_prefill_qk_norm_rope
                and forward_batch.forward_mode == ForwardMode.EXTEND
                and not torch.compiler.is_compiling()
                and qkv.is_cuda
                and qkv.is_contiguous()
                and qkv.dtype in (torch.bfloat16, torch.float16)
                and self.q_norm.weight.dtype == qkv.dtype
                and self.k_norm.weight.dtype == qkv.dtype
                and self.rotary_emb.cos_sin_cache.dtype == torch.float32
                and positions.is_contiguous()
                and positions.dtype in (torch.int32, torch.int64)
            ):
                q = qk_norm_rope(
                    q=q,
                    k=k,
                    q_weight=self.q_norm.weight,
                    k_weight=self.k_norm.weight,
                    cos_sin_cache=self.rotary_emb.cos_sin_cache,
                    positions=positions,
                    head_dim=self.head_dim,
                    eps=self.q_norm.variance_epsilon,
                )
            else:
                q, k = apply_qk_norm_rope(
                    q=q,
                    k=k,
                    q_norm=self.q_norm,
                    k_norm=self.k_norm,
                    rotary_emb=self.rotary_emb,
                    positions=positions,
                    head_dim=self.head_dim,
                    alt_stream=self.alt_stream,
                    use_jit=self.use_jit_qk_norm_rope,
                )
        return q, k, v
