"""HCU deepseek_common fork methods (auto-extracted for plugin hooks)."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from hcu_sglang.models.deepseek.deepseek_common import constants as C
from hcu_sglang.models.deepseek.deepseek_common.methods._runtime import *  # noqa: F403

from sglang.srt.models.deepseek_common import deepseek_weight_loader as _upstream_loader


@lru_cache(maxsize=8)
def _glm53_fp8_config_matches(path, size, mtime_ns):
    del size, mtime_ns
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() == (
            "bc21bd68d92085465810c3da72c4b8a43b16c65c2c8f55f52547045f36c1abbf"
        )
    except OSError:
        return False


def _glm53_fp8_channel_kv_weight(owner, self_attn, weight, weight_scale, is_nextn):
    if (
        not _is_hcu
        or _is_fp8_fnuz
        or weight.dtype != torch.float8_e4m3fn
        or tuple(weight.shape) != (28672, 512)
        or not weight.is_contiguous()
        or weight_scale.dtype != torch.float32
        or tuple(weight_scale.shape) != (28672, 1)
        or not weight_scale.is_contiguous()
        or weight.device != weight_scale.device
        or self_attn.qk_nope_head_dim != 192
        or self_attn.v_head_dim != 256
    ):
        return False

    from compressed_tensors.quantization import QuantizationStrategy, QuantizationType
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (
        CompressedTensorsW8A8Fp8,
    )
    from sglang.srt.runtime_context import get_server_args

    config = owner.config
    quant = owner.quant_config
    scheme = getattr(self_attn.kv_b_proj, "scheme", None)
    if (
        tuple(getattr(config, "architectures", None) or ())
        not in (("GlmMoeDsaForCausalLM",), ("GlmMoeDsaForCausalLMNextN",))
        or getattr(config, "model_type", None) != "glm_moe_dsa"
        or getattr(config, "num_hidden_layers", None) != 78
        or getattr(config, "hidden_size", None) != 6144
        or getattr(config, "n_routed_experts", None) != 256
        or getattr(config, "num_experts_per_tok", None) != 8
        or getattr(config, "moe_intermediate_size", None) != 2048
        or getattr(config, "first_k_dense_replace", None) != 3
        or getattr(config, "num_attention_heads", None) != 64
        or getattr(config, "kv_lora_rank", None) != 512
        or type(quant) is not CompressedTensorsConfig
        or quant.linear_fp8_config is not None
        or type(scheme) is not CompressedTensorsW8A8Fp8
        or scheme.strategy != QuantizationStrategy.CHANNEL
        or scheme.weight_quant.type != QuantizationType.FLOAT
        or scheme.weight_quant.num_bits != 8
        or scheme.weight_block_size is not None
        or scheme.is_static_input_scheme
    ):
        return False

    raw = quant.config
    if not isinstance(raw, dict) or raw.get("format") != "float-quantized":
        return False
    groups = raw.get("config_groups")
    if not isinstance(groups, dict) or set(groups) != {"FP8_DYNAMIC"}:
        return False
    group = groups["FP8_DYNAMIC"]
    if not isinstance(group, dict) or group.get("targets") != ["Linear"]:
        return False
    weight_config = group.get("weights") or {}
    activation_config = group.get("input_activations") or {}
    if (
        weight_config.get("type") != "float"
        or weight_config.get("num_bits") != 8
        or weight_config.get("strategy") != "channel"
        or weight_config.get("dynamic") is not False
        or weight_config.get("block_structure") is not None
        or activation_config.get("type") != "float"
        or activation_config.get("num_bits") != 8
        or activation_config.get("strategy") != "token"
        or activation_config.get("dynamic") is not True
    ):
        return False
    try:
        args = get_server_args()
        path = (
            getattr(args, "speculative_draft_model_path", None) or args.model_path
            if is_nextn
            else args.model_path
        )
        config_path = Path(path) / "config.json"
        stat = config_path.stat()
    except (AttributeError, OSError, TypeError, ValueError):
        return False
    return _glm53_fp8_config_matches(str(config_path), stat.st_size, stat.st_mtime_ns)


def load_fused_indexer_wk(name, loaded_weight, params_dict, pending, quant_config):
    """Upstream's fused indexer loader, which dequantizes a block-scaled fp8 wk only.

    A channel-quantized checkpoint (the GLM-5.x Channel-FP8 ones) keeps wk with one scale per
    output row, ``[out, 1]``. That pair is dequantized row by row here and written into the top
    rows of the fused parameter, the way upstream writes a bf16 wk; every other tensor stays
    upstream's.
    """
    if ".indexer.wk." in name:
        fused_name = name.rsplit(".indexer.", 1)[0] + ".indexer.wk_weights_proj.weight"
        entry = pending.get(fused_name)
        is_scale = name.endswith((".weight_scale_inv", ".weight_scale"))
        if entry is not None and len(entry) == 1:
            weight, scale = (
                (entry.get("weight"), loaded_weight)
                if is_scale
                else (loaded_weight, entry.get("scale"))
            )
            if (
                isinstance(weight, torch.Tensor)
                and weight.dtype == torch.float8_e4m3fn
                and isinstance(scale, torch.Tensor)
                and scale.dim() == 2
                and tuple(scale.shape) == (weight.shape[0], 1)
            ):
                pending.pop(fused_name)
                wk_bf16 = (weight.to(torch.float32) * scale.to(torch.float32)).to(
                    params_dict[fused_name].dtype
                )
                params_dict[fused_name].data[: wk_bf16.shape[0]].copy_(wk_bf16)
                return True
    return _upstream_loader._load_fused_indexer_wk(
        name, loaded_weight, params_dict, pending, quant_config
    )


def do_load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        is_nextn: bool = False,
    ):
        """Load model weights from checkpoint.

        Args:
            weights: Iterable of (weight_name, weight_tensor) pairs
            is_nextn: Whether loading NextN speculative decoding weights
        """
        nextn_conf = self._initialize_nextn_conf(is_nextn)

        # weights = self._maybe_quant_weights_to_fp8_ue8m0(
        #     weights, NVFP4_CKPT_FP8_ATTN_QUANT_MODULES, nextn_conf
        # )

        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )
        # Params for special naming rules in mixed-precision models, for example:
        # model.layers.xx.mlp.experts.xx.w1.input_scale. For details,
        # see https://huggingface.co/Barrrrry/DeepSeek-R1-W4AFP8/blob/main.
        if is_wint4afp8_or_wint4a16_config(self.quant_config):
            expert_params_mapping += FusedMoE.make_expert_input_scale_params_mapping(
                num_experts=self.config.n_routed_experts
            )

        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        fuse_qkv_a_proj = hasattr(self.config, "q_lora_rank") and (
            self.config.q_lora_rank is not None
        )
        cached_a_proj = {} if fuse_qkv_a_proj else None

        pending_indexer_wk: Dict[str, Dict[str, torch.Tensor]] = {}

        if self.num_fused_shared_experts > 0:
            assert self.num_fused_shared_experts == 1
            log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            params_dict = dict(self.named_parameters())
            weight_names = []

            for name, loaded_weight in weights:
                use_async_loading = should_async_load(loaded_weight)
                layer_id = get_layer_id(name)
                if (
                    layer_id is not None
                    and hasattr(self.model, "start_layer")
                    and (
                        layer_id < self.model.start_layer
                        or layer_id >= self.model.end_layer
                    )
                ):
                    continue
                if self.num_fused_shared_experts > 0 and "mlp.shared_experts" in name:
                    name = name.replace(
                        "mlp.shared_experts",
                        f"mlp.experts.{self.config.n_routed_experts}",
                    )

                weight_names.append(name)

                match nextn_conf:
                    case NextNEnabledConfig(
                        nextn_layer_prefix=layer_prefix,
                        nextn_spec_weight_names=spec_weight_names,
                    ):
                        if not name.startswith(layer_prefix):
                            continue

                        # Use shared head and embed weights from target model
                        if "shared_head.head" in name or "embed_tokens" in name:
                            continue

                        # Transform name: NextN-specific → "model.*", decoder → "model.decoder.*"
                        if any(s in name for s in spec_weight_names):
                            name = name.replace(layer_prefix, "model")
                        else:
                            name = name.replace(layer_prefix, "model.decoder")
                    case NextNDisabledConfig():
                        if hasattr(self.config, "num_nextn_predict_layers"):
                            num_nextn_layers = self.config.num_nextn_predict_layers
                            if num_nextn_layers > 0 and name.startswith("model.layers"):
                                name_list = name.split(".")
                                if (
                                    len(name_list) >= 3
                                    and int(name_list[2])
                                    >= self.config.num_hidden_layers
                                ):
                                    continue

                if "rotary_emb.inv_freq" in name:
                    continue

                # CUDA fuses wk + weights_proj into one bf16 wk_weights_proj; the
                # helper returns True once it has consumed the shard.
                if (
                    ".indexer.wk." in name or ".indexer.weights_proj." in name
                ) and load_fused_indexer_wk(
                    name,
                    loaded_weight,
                    params_dict,
                    pending_indexer_wk,
                    self.quant_config,
                ):
                    continue

                for param_name, weight_name, shard_id in stacked_params_mapping:
                    # Skip non-stacked layers and experts (experts handled below).
                    if weight_name not in name:
                        continue
                    if _is_npu:
                        name = name.replace("weight_packed", "weight")
                    # We have mlp.experts[0].gate_proj in the checkpoint.
                    # Since we handle the experts below in expert_params_mapping,
                    # we need to skip here BEFORE we update the name, otherwise
                    # name will be updated to mlp.experts[0].gate_up_proj, which
                    # will then be updated below in expert_params_mapping
                    # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                    if ("mlp.experts." in name) and name not in params_dict:
                        continue
                    name = name.replace(weight_name, param_name)
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    maybe_executor_submit(
                        executor=executor,
                        futures=futures,
                        use_async=use_async_loading,
                        func=weight_loader,
                        func_args=(param, loaded_weight, shard_id),
                    )
                    break
                else:
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in name:
                            continue
                        if _is_npu:
                            name = name.replace("weight_packed", "weight")
                        name = name.replace(weight_name, param_name)
                        if name not in params_dict:
                            continue
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(
                                param,
                                loaded_weight,
                                name,
                            ),
                            func_kwargs={
                                "shard_id": shard_id,
                                "expert_id": expert_id,
                            },
                        )
                        break
                    else:
                        # Skip loading extra bias for GPTQ models.
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        # Skip loading embed_tokens if not first rank in pipeline parallelism
                        if ".embed_tokens." in name and not self.pp_group.is_first_rank:
                            continue
                        # Skip loading norm if not last rank in pipeline parallelism
                        if ".norm." in name and not self.pp_group.is_last_rank:
                            continue
                        if fuse_qkv_a_proj and (
                            "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                        ):
                            cached_a_proj[name] = _clone_if_runai_streamed_tensor(
                                loaded_weight
                            )
                            q_a_proj_name = (
                                name
                                if "q_a_proj" in name
                                else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                            )
                            kv_a_proj_name = (
                                name
                                if "kv_a_proj_with_mqa" in name
                                else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                            )

                            # When both q_a_proj and kv_a_proj_with_mqa has been cached, load the fused weight to parameter
                            if (
                                q_a_proj_name in cached_a_proj
                                and kv_a_proj_name in cached_a_proj
                            ):
                                q_a_proj_weight = cached_a_proj[q_a_proj_name]
                                kv_a_proj_weight = cached_a_proj[kv_a_proj_name]

                                if q_a_proj_weight.shape == torch.Size(
                                    []
                                ) and kv_a_proj_weight.shape == torch.Size([]):
                                    fused_weight = q_a_proj_weight
                                else:
                                    cat_dim = 0
                                    if self.quant_config is not None and (
                                        self.quant_config.get_name() == "awq"
                                        or self.quant_config.get_name() == "awq_marlin"
                                        or self.quant_config.get_name() == "moe_wna16"
                                    ):
                                        cat_dim = 1

                                    fused_weight = torch.cat(
                                        [q_a_proj_weight, kv_a_proj_weight], dim=cat_dim
                                    )

                                param_name = (
                                    name.replace(
                                        "q_a_proj", "fused_qkv_a_proj_with_mqa"
                                    )
                                    if "q_a_proj" in name
                                    else name.replace(
                                        "kv_a_proj_with_mqa",
                                        "fused_qkv_a_proj_with_mqa",
                                    )
                                )
                                param = params_dict[param_name]

                                weight_loader = getattr(
                                    param, "weight_loader", default_weight_loader
                                )
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, fused_weight),
                                )
                                cached_a_proj.pop(q_a_proj_name)
                                cached_a_proj.pop(kv_a_proj_name)
                        else:
                            if (
                                "k_scale" in name or "v_scale" in name
                            ) and name not in params_dict:
                                # modelopt attn kv scale is named differently
                                for scale in ["k_scale", "v_scale"]:
                                    if scale in name:
                                        name = name.replace(
                                            f"{scale[0]}_proj", "attn_mqa"
                                        )
                                        break
                            if name not in params_dict:
                                # modelopt ckpt contains not needed weights for MTP module:
                                # model.decoder.self_attn.attn_mqa.v_scale and
                                # model.decoder.self_attn.attn_mqa.k_scale
                                logger.warning(f"{name} not found in params_dict.")
                                continue
                            param = params_dict[name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader
                            )
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(param, loaded_weight),
                            )

            # Wait for all tasks to complete and raise any exceptions.
            for future in concurrent.futures.as_completed(futures):
                future.result()

        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)

def post_load_weights(
    self,
    is_nextn: bool = False,
    weight_names: Optional[Iterable[str]] = None,
) -> None:
    """Post-process weights after loading.

    Handles kv_b_proj weight processing including:
    - AWQ dequantization
    - FP8/INT8 requantization and block-wise to tensor-wise conversion
    - Splitting weights into w_kc and w_vc components for MLA

    Args:
        is_nextn: Whether processing NextN weights
        weight_names: Optional list of loaded weight names to determine which layers to process
    """
    if is_nextn:
        layer_ids = [self.config.num_hidden_layers]
    else:
        if weight_names is None:
            layer_ids = range(self.model.start_layer, self.model.end_layer)
        else:
            layer_ids = set()
            for name in weight_names:
                if "kv_b_proj" in name:
                    layer_id = int(name.split(".")[2])
                    if self.model.start_layer <= layer_id < self.model.end_layer:
                        layer_ids.add(layer_id)

    for layer_id in layer_ids:
        self_attn = (
            self.model.layers[layer_id].self_attn
            if not is_nextn
            else self.model.decoder.self_attn
        )

        if not hasattr(self_attn, "kv_b_proj"):
            continue

        if hasattr(self_attn.kv_b_proj, "qweight"):
            # awq compatible, dequantize the weight if supported
            awq_dequantize_f = awq_dequantize_func()
            if awq_dequantize_f is not None:
                w = awq_dequantize_f(
                    self_attn.kv_b_proj.qweight,
                    self_attn.kv_b_proj.scales,
                    self_attn.kv_b_proj.qzeros,
                ).T
            else:
                raise ValueError(
                    "AWQ dequantize function is not supported for the current device"
                )
        else:
            w = self_attn.kv_b_proj.weight

        # NOTE(HandH1998): Since `bmm_fp8` only supports per-tensor scale, we have to requantize `self_attn.kv_b_proj`.
        # This may affect the accuracy of fp8 model.
        # Fix deepseek v3 blockwise bmm by using deep_gemm
        use_deep_gemm_bmm = False

        if w.dtype in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        ):
            # For mixed quantization (experts int4, linear fp8), use linear_fp8_config
            selected_quant_config = getattr(
                self.quant_config, "linear_fp8_config", None
            )
            if selected_quant_config is None:
                selected_quant_config = self.quant_config
            weight_block_size = (
                selected_quant_config.weight_block_size
                if selected_quant_config is not None
                else None
            )
            if weight_block_size is not None:
                assert hasattr(self_attn.kv_b_proj, "weight_scale_inv") or hasattr(
                    self_attn.kv_b_proj, "weight_scale"
                )
                weight_scale = (
                    self_attn.kv_b_proj.weight_scale
                    if hasattr(self_attn.kv_b_proj, "weight_scale")
                    else self_attn.kv_b_proj.weight_scale_inv
                )
                is_ue8m0_uint8 = (
                    weight_scale.format_ue8m0 and weight_scale.dtype == torch.uint8
                )
                if _is_fp8_fnuz and not is_ue8m0_uint8:
                    weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                        weight=w,
                        weight_scale=weight_scale,
                        input_scale=None,
                    )
                else:
                    weight = w

                # In multiple weight loading scenarios (e.g. RL), we need to inverse the scale of the weights after the requantization happened at the first loading.
                if is_ue8m0_uint8:
                    weight_scale = (weight_scale.to(torch.int32) << 23).view(
                        torch.float32
                    )
                elif (
                    should_deepgemm_weight_requant_ue8m0(
                        weight_block_size=(
                            self.quant_config.weight_block_size
                            if self.quant_config is not None
                            else None
                        )
                    )
                    and weight_scale.format_ue8m0
                ):
                    weight_scale = inverse_transform_scale_ue8m0(
                        weight_scale, mn=weight.shape[-2]
                    )

                if (
                    (_is_cuda or _is_musa or _is_xpu)
                    and weight_block_size[0] == 128
                    and weight_block_size[1] == 128
                ):
                    if (
                        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                        and not deep_gemm_wrapper.DEEPGEMM_BLACKWELL
                        and envs.SGLANG_USE_DEEPGEMM_BMM.get()
                    ):
                        block_scale = weight_scale
                        use_deep_gemm_bmm = True
                    else:
                        w = block_quant_dequant(
                            weight,
                            weight_scale,
                            weight_block_size,
                            torch.bfloat16,
                        )
                else:
                    w, scale = block_quant_to_tensor_quant(
                        weight, weight_scale, weight_block_size
                    )
                    self_attn.w_scale = scale
            else:
                if _is_fp8_fnuz:
                    weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                        weight=w,
                        weight_scale=self_attn.kv_b_proj.weight_scale,
                        input_scale=None,
                    )
                else:
                    weight = w
                    weight_scale = self_attn.kv_b_proj.weight_scale
                    # Per-channel scale is 1D [out]; reshape to [out, 1] so it
                    # broadcasts correctly against weight [out, in].
                    if weight_scale.dim() == 1:
                        weight_scale = weight_scale.view(-1, 1)

                if _glm53_fp8_channel_kv_weight(
                    self, self_attn, weight, weight_scale, is_nextn
                ):
                    w, scale = input_to_float8(
                        weight.to(torch.float32) * weight_scale, dtype=weight.dtype
                    )
                else:
                    w, scale = channel_quant_to_tensor_quant(weight, weight_scale)
                self_attn.w_scale = scale

        if w.dtype == torch.int8:
            weight_block_size = (
                self.quant_config.weight_block_size
                if self.quant_config is not None
                else None
            )
            if weight_block_size is not None:
                # block-wise int8 need it
                assert hasattr(self_attn.kv_b_proj, "weight_scale_inv")
                weight = w
                weight_scale = self_attn.kv_b_proj.weight_scale_inv
                w = int8_block_dequant(weight, weight_scale, weight_block_size).to(
                    torch.bfloat16
                )
            else:
                # channel-wise int8 need it
                w = w.to(torch.bfloat16) * self_attn.kv_b_proj.weight_scale.to(
                    torch.bfloat16
                )

        # GLM ships kv_b_proj as bf16, which falls back to torch.bmm. Quantize to
        # per-tensor e4m3fn (not fnuz) to match forward_mla_rocm's dtype gate.
        if (
            _use_aiter_gfx95
            and self.config.architectures
            and self.config.architectures[0] == "GlmMoeDsaForCausalLM"
            and w.dtype == torch.bfloat16
        ):
            w, self_attn.w_scale = input_to_float8(w, dtype=torch.float8_e4m3fn)

        w_kc, w_vc = w.unflatten(
            0, (-1, self_attn.qk_nope_head_dim + self_attn.v_head_dim)
        ).split([self_attn.qk_nope_head_dim, self_attn.v_head_dim], dim=1)

        if (
            _use_aiter_gfx95
            and self.quant_config is not None
            and self.quant_config.get_name() == "quark"
            and self.config.architectures
            and self.config.architectures[0]
            == "DeepseekV3ForCausalLM"  # Avoid processing other models like GlmMoeDsaForCausalLM
            and w.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        ):
            w_kc, self_attn.w_scale_k, w_vc, self_attn.w_scale_v = (
                quark_post_load_weights(self_attn, w, "mxfp4")
            )

        if not use_deep_gemm_bmm:
            if (
                _is_hcu
                and w.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
                and not (
                    _use_aiter_gfx95
                    and self.quant_config is not None
                    and self.quant_config.get_name() == "quark"
                )
            ):
                # ROCm fallback paths repeatedly cast FP8 MLA BMM weights to BF16
                # during forward. Materialize them once at load time instead.
                w_scale = self_attn.w_scale
                if not torch.is_tensor(w_scale):
                    w_scale = torch.tensor(
                        w_scale, dtype=torch.float32, device=w_kc.device
                    )
                w_kc = (
                    (w_kc.to(torch.bfloat16) * w_scale)
                    .to(torch.bfloat16)
                    .contiguous()
                )
                w_vc = (
                    (w_vc.to(torch.bfloat16) * w_scale)
                    .to(torch.bfloat16)
                    .contiguous()
                )
                self_attn.w_scale = 1.0

            self_attn.w_kc = bind_or_assign(
                self_attn.w_kc, w_kc.transpose(1, 2).contiguous().transpose(1, 2)
            )
            w_vc = w_vc.contiguous().transpose(1, 2)
            if _is_npu:
                w_vc = w_vc.contiguous()
            self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc)
            if (
                hasattr(self_attn.kv_b_proj, "weight_scale")
                and self_attn.w_scale is None
            ):
                self_attn.w_scale = bind_or_assign(
                    self_attn.w_scale, self_attn.kv_b_proj.weight_scale
                )
                if _is_hip:
                    self_attn.w_scale *= 2.0
            # XXX (MUSA): Remove this after adding FP8 support in bmm kernel on MUSA
            if _is_musa and w.dtype == torch.float8_e4m3fn:
                self_attn.w_kc = (
                    self_attn.w_kc.to(torch.bfloat16) * self_attn.w_scale
                )
                self_attn.w_vc = (
                    self_attn.w_vc.to(torch.bfloat16) * self_attn.w_scale
                )
        else:
            num_tiles_k = self_attn.qk_nope_head_dim // weight_block_size[1]
            num_tiles_n = self_attn.v_head_dim // weight_block_size[0]
            ws_kc, ws_vc = block_scale.unflatten(
                0, (-1, (num_tiles_k + num_tiles_n))
            ).split([num_tiles_k, num_tiles_n], dim=1)
            self_attn.w_scale_k = bind_or_assign(
                self_attn.w_scale_k, ws_kc.transpose(1, 2).contiguous()
            )
            self_attn.w_scale_v = bind_or_assign(
                self_attn.w_scale_v, ws_vc.contiguous()
            )
            self_attn.w_kc = bind_or_assign(
                self_attn.w_kc, w_kc.transpose(1, 2).contiguous()
            )
            self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc.contiguous())
            self_attn.use_deep_gemm_bmm = True
