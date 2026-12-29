# Copyright 2023-2026 SGLang Team
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
import os
from pathlib import Path
import weakref

from hcu_sglang.utils.detection import is_hcu


def _is_hy4_flash(config) -> bool:
    from hcu_sglang.models.hyv4_flash import is_flash

    return is_flash(config)


def _resolve_view(view=None):
    from sglang.srt.arg_groups.model_override_base import resolved_view
    from sglang.srt.runtime_context import get_context

    if view is not None:
        return view
    try:
        server_args = get_context().server_args
    except ValueError:
        return None
    if server_args is None:
        return None
    return resolved_view(server_args)


def _glm_fp8_enabled(view=None) -> bool:
    if not is_hcu():
        return False
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from hcu_sglang.layers.glm53_decode import model_matches

    view = _resolve_view(view)
    if view is None:
        return False
    config = model_config_of(view).hf_config
    return (
        view.enable_hisparse
        and view.kv_cache_dtype == "fp8_e4m3"
        and model_matches(config)
        and _matches_channel_fp8(config)
    )


def hy4_flash_enabled(view=None) -> bool:
    if not is_hcu():
        return False
    from sglang.srt.arg_groups.model_override_base import model_config_of

    view = _resolve_view(view)
    if view is None:
        return False
    config = model_config_of(view).hf_config
    return (
        view.enable_hisparse
        and view.kv_cache_dtype == "fp8_e4m3"
        and _is_hy4_flash(config)
    )


def enabled(view=None) -> bool:
    return _glm_fp8_enabled(view) or hy4_flash_enabled(view)


_HY4_FLASH_NUM_LAYERS = 42
_HY4_FLASH_DSA_LAYERS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
_HY4_FLASH_SWA_LAYERS = tuple(i for i in range(_HY4_FLASH_NUM_LAYERS) if i not in _HY4_FLASH_DSA_LAYERS)
_HY4_FLASH_SWA_RING_SIZE = 576  # > 512 + 7 = 519, multiple of 64


def m1_swa_ring_enabled(view=None) -> bool:
    return os.getenv("HCU_HISPARSE_M1_SWA_RING", "0") == "1" and hy4_flash_enabled(view)


def m2_shared_scratch_enabled(view=None) -> bool:
    return os.getenv("HCU_HISPARSE_M2_SHARED_SCRATCH", "0") == "1" and hy4_flash_enabled(view)


def _hy4_flash_max_spec_steps() -> int:
    return 8


def _hy4_flash_max_spec_occurrences() -> int:
    return 16384


def _hy4_flash_scratch_capacity(
    workspace_capacity: int,
    device_buffer_size: int,
    page_size: int,
    min_scratch_capacity: int,
) -> int:
    override = os.environ.get("SGLANG_HISPARSE_SPEC_SCRATCH_CAPACITY")
    if override is not None:
        cap = int(override)
        if cap <= 0 or cap % page_size != 0:
            raise ValueError(
                f"SGLANG_HISPARSE_SPEC_SCRATCH_CAPACITY must be a positive multiple of {page_size}, got {cap}."
            )
        return min(workspace_capacity, cap)
    raw = max(
        min_scratch_capacity,
        workspace_capacity - device_buffer_size,
    )
    aligned = ((raw + page_size - 1) // page_size) * page_size
    return min(workspace_capacity, aligned)


def _matches_channel_fp8(config):
    dimensions = {
        "num_hidden_layers": 78,
        "hidden_size": 6144,
        "num_attention_heads": 64,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "index_topk": 2048,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
    }
    if any(getattr(config, key, None) != value for key, value in dimensions.items()):
        return False
    quantization = getattr(config, "quantization_config", None)
    if not isinstance(quantization, dict):
        return False
    groups = quantization.get("config_groups", {})
    if quantization.get("quant_method") != "compressed-tensors" or not groups:
        return False
    for group in groups.values():
        weights = group.get("weights") or {}
        activation = group.get("input_activations") or {}
        if not (
            weights.get("type") == activation.get("type") == "float"
            and weights.get("num_bits") == activation.get("num_bits") == 8
            and weights.get("strategy") == "channel"
            and weights.get("dynamic") is False
            and weights.get("block_structure") is None
            and weights.get("group_size") is None
            and weights.get("symmetric") is True
            and activation.get("strategy") == "token"
            and activation.get("dynamic") is True
            and activation.get("block_structure") is None
            and activation.get("group_size") is None
            and activation.get("symmetric") is True
        ):
            return False
    return True


def around_backend_resolution(original, view):
    if _glm_fp8_enabled(view):
        if view.dcp_size > 1:
            raise ValueError("HCU GLM FP8 HiSparse does not support DCP.")
        declared = {}
        for field in ("dsa_prefill_backend", "dsa_decode_backend"):
            backend = getattr(view, field)
            if backend is None:
                declared[field] = "flashmla_kv"
            elif backend != "flashmla_kv":
                raise ValueError(
                    "HCU GLM FP8 HiSparse requires both DSA backends to be flashmla_kv; "
                    "raw and scaled FP8 KV layouts cannot be mixed."
                )
        return declared
    if hy4_flash_enabled(view):
        if view.dcp_size > 1:
            raise ValueError("HCU HY4-Flash FP8 HiSparse does not support DCP.")
        declared = {}
        prefill_backend = getattr(view, "dsa_prefill_backend")
        if prefill_backend is None:
            declared["dsa_prefill_backend"] = "flashmla_kv"
        elif prefill_backend not in ("flashmla_kv", "flashmla_sparse"):
            raise ValueError(
                "HCU HY4-Flash FP8 HiSparse requires dsa_prefill_backend to be "
                "flashmla_kv or flashmla_sparse."
            )
        decode_backend = getattr(view, "dsa_decode_backend")
        if decode_backend is None:
            declared["dsa_decode_backend"] = "flashmla_kv"
        elif decode_backend != "flashmla_kv":
            raise ValueError(
                "HCU HY4-Flash FP8 HiSparse requires dsa_decode_backend to be flashmla_kv."
            )
        return declared
    return original(view)


def around_validate_backend(original, server_args, attr, label):
    from sglang.srt.arg_groups.model_override_base import resolved_view

    view = resolved_view(server_args)
    if _glm_fp8_enabled(view):
        if getattr(view, attr) not in (None, "flashmla_kv"):
            raise ValueError(
                f"HCU GLM FP8 HiSparse requires the flashmla_kv {label} backend."
            )
        return None
    if hy4_flash_enabled(view):
        allowed = (
            (None, "flashmla_kv", "flashmla_sparse")
            if attr == "dsa_prefill_backend"
            else (None, "flashmla_kv")
        )
        if getattr(view, attr) not in allowed:
            raise ValueError(
                f"HCU HY4-Flash FP8 HiSparse requires {allowed[1:]} for the {label} backend."
            )
        return None
    return original(server_args, attr, label)


def _source():
    return (
        Path(__file__).resolve().parents[2] / "jit_overlay/csrc/kvcacheio/hisparse.cuh"
    )


def _spec_source():
    return (
        Path(__file__).resolve().parents[2]
        / "jit_overlay/csrc/kvcacheio/hisparse_spec.cuh"
    )


@lru_cache(maxsize=None)
def _spec_module(cache_args, reuse=False, shared_scratch=False, l2_slots=0,trial="base"):
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

    item_size_bytes, block_size, num_top_k, hot_buffer_size, num_steps, record_miss_plan = cache_args
    template_args = make_cpp_args(
        block_size,
        num_top_k,
        hot_buffer_size,
        item_size_bytes,
        num_steps,
        record_miss_plan,
        is_arch_support_pdl(),
    )
    flags = []
    if os.getenv("HCU_HISPARSE_VECTOR_GATHER") == "1":
        flags.append("-DHCU_HISPARSE_VECTOR_GATHER")
    if reuse:
        flags.append("-DHCU_HISPARSE_REUSE")
    if shared_scratch:
        flags.append("-DHCU_HISPARSE_SHARED_SCRATCH")
    name = "hcu_hisparse_spec"
    # M2 shared scratch copies admitted KV from scratch->hot in commit_kernel,
    # so gather_kernel must complete H2D copies before commit_kernel launches.
    overlap = (not shared_scratch) and reuse and os.getenv("HCU_HISPARSE_IO_OVERLAP") == "1"
    if overlap:
        flags.append("-DHCU_HISPARSE_IO_OVERLAP")
        name += "_overlap_v3"
        if l2_slots:
            flags.append(f"-DHCU_L2_KV={l2_slots}")
            name += f"_l2_{l2_slots}_v3"
    elif shared_scratch:
        name += "_m2reuse_v2" if reuse else "_m2_v2"
    elif flags:
        name += "_reuse_v3" if reuse else "_vector_v3"
    if os.getenv("HCU_HISPARSE_KV_REPORT") == "1":
        flags.append("-DHCU_KV_REPORT")
        name += "_report1"
    if trial=="fixed":
        flags.append("-DHCU_L2_FIXED")
        name+="_fixed"
    if trial=="noreuse":
        flags.append("-DHCU_DISABLE_REUSE_POLICY")
        name+="_no_policy"
    if overlap and (item_size_bytes,block_size,num_top_k,hot_buffer_size,num_steps,record_miss_plan)==(656,64,2048,8192,7,False):
        variant=os.getenv("HCU_HS_VARIANT","original")
        if variant!="original":
            if not is_hcu() or "gfx936" not in __import__("torch").cuda.get_device_properties(0).gcnArchName:
                raise RuntimeError("HS variants require gfx936")
            for option in variant.split("_"):
                if option=="wave":flags.append("-DHCU_HS_WAVE")
                elif option=="pack" and not l2_slots:flags.append("-DHCU_HS_PACK")
                elif option=="safe":flags.append("-DHCU_HS_SAFE")
                elif option=="audit":flags.append("-DHCU_HS_AUDIT")
                elif option in ("map256","map512","map1024"):flags.append("-DHCU_HS_MAP="+option[3:])
                elif option in ("cta6","cta12","cta16","cta8","cta48","cta96","cta128","cta192","cta256"):flags.append("-DHCU_HS_CTA="+option[3:])
                elif option in ("budget32","budget64","budget128") and l2_slots and trial!="fixed":
                    flags.append("-DHCU_HS_BUDGET="+option[6:])
                else:raise ValueError(option)
            name+="_hs1917_"+variant
    return load_jit(
        name,
        *template_args,
        cuda_files=[str(_spec_source())],
        extra_cuda_cflags=flags,
        cuda_wrappers=[
            (
                "load_cache_to_device_buffer_spec",
                f"load_cache_to_device_buffer_spec<{template_args}>",
            )
        ],
        extra_include_paths=[str(_spec_source().parents[2] / "include")],
    )


def around_spec_module(
    original,
    item_size_bytes,
    block_size,
    num_top_k,
    hot_buffer_size,
    num_steps,
    record_miss_plan,
):
    values = (
        item_size_bytes,
        block_size,
        num_top_k,
        hot_buffer_size,
        num_steps,
        record_miss_plan,
    )
    if not enabled():
        return original(*values)
    return _spec_module(values)


def around_load_cache_to_device_buffer_spec_mla(
    original,
    *,
    top_k_tokens,
    device_buffer_tokens,
    host_cache_locs,
    device_buffer_locs,
    host_cache,
    device_buffer,
    top_k_device_locs,
    req_pool_indices,
    seq_lens,
    state,
    num_real_reqs,
    miss_src=None,
    miss_dst=None,
    miss_count=None,
):
    if not enabled():
        return original(
            top_k_tokens=top_k_tokens,
            device_buffer_tokens=device_buffer_tokens,
            host_cache_locs=host_cache_locs,
            device_buffer_locs=device_buffer_locs,
            host_cache=host_cache,
            device_buffer=device_buffer,
            top_k_device_locs=top_k_device_locs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            state=state,
            num_real_reqs=num_real_reqs,
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
        )
    from sglang.kernels.ops.kvcache.hisparse import _GATHER_BLOCK_SIZE, _jit_spec_module
    import torch

    _, num_steps, num_top_k = top_k_tokens.shape
    max_steps = _hy4_flash_max_spec_steps()
    max_occurrences = _hy4_flash_max_spec_occurrences()
    if not 1 <= num_steps <= max_steps:
        raise ValueError(
            f"HiSparse speculative swap requires 1-{max_steps} steps, got {num_steps}."
        )
    if num_steps * num_top_k > max_occurrences:
        raise ValueError(
            f"HiSparse speculative swap supports at most {max_occurrences} occurrences, "
            f"got {num_steps * num_top_k}."
        )
    hot_buffer_size = state.cache_policy.size(1)
    page_size = device_buffer_tokens.size(1) - hot_buffer_size
    item_size_bytes = host_cache.stride(0) * host_cache.element_size()
    record_miss_plan = miss_src is not None
    if record_miss_plan:
        if miss_dst is None or miss_count is None:
            raise ValueError(
                "miss_src, miss_dst, and miss_count must be provided together."
            )
        if miss_src.dtype != torch.int64 or miss_dst.dtype != torch.int32:
            raise ValueError("miss_src must be int64 and miss_dst must be int32.")
        if miss_count.dtype != torch.int32:
            raise ValueError("miss_count must be int32.")
        plan_capacity = num_steps * num_top_k
        batch_size = top_k_tokens.size(0)
        if (
            miss_src.ndim != 2
            or miss_dst.ndim != 2
            or miss_src.size(0) < batch_size
            or miss_dst.size(0) < batch_size
            or miss_src.size(1) < plan_capacity
            or miss_dst.size(1) < plan_capacity
        ):
            raise ValueError(
                "speculative miss_src/miss_dst must have shape "
                f"[batch, >= steps * top_k] (capacity {plan_capacity})."
            )
        if miss_count.ndim != 1 or miss_count.numel() < batch_size:
            raise ValueError("speculative miss_count must have shape [batch].")
        if miss_src.stride(0) != miss_dst.stride(0):
            raise ValueError("miss_src/miss_dst row strides must match.")
    else:
        if miss_dst is not None or miss_count is not None:
            raise ValueError(
                "miss_src, miss_dst, and miss_count must be provided together."
            )
        empty = torch.empty(0)
        miss_src = miss_dst = miss_count = empty

    args = (item_size_bytes, _GATHER_BLOCK_SIZE, num_top_k, hot_buffer_size, num_steps, record_miss_plan)
    arena41=getattr(state.cache_policy,"_arena41",None)
    if arena41 is not None:
        if record_miss_plan:raise RuntimeError("V4.1 has no miss-plan consumer")
        return arena41.send(state.cache_policy._hcu_layer_id,top_k_tokens,device_buffer_tokens,
                            host_cache_locs,device_buffer_locs,host_cache,device_buffer,
                            top_k_device_locs,req_pool_indices,seq_lens,state.scratch_locs,
                            num_real_reqs,"arena41")
    use_reuse = bool(getattr(state.cache_policy, "_hcu_reuse", False) and num_steps == 7)
    use_m2 = bool(getattr(state.cache_policy, "_hcu_m2_shared_scratch", False))
    extra = ()
    slots = 0
    if use_reuse and not record_miss_plan and num_top_k == 2048 and item_size_bytes == 656:
        pool = getattr(state.cache_policy, "_hcu_l2", None)
        if pool is not None:
            slots = (pool.shape[1] - 64) // 166
            extra = (pool, _HY4_FLASH_DSA_LAYERS.index(state.cache_policy._hcu_layer_id))
    if use_m2 or use_reuse:
        trial="repair" if (use_reuse and getattr(state.cache_policy,"_repair41",False)) else "base"
        module = _spec_module(args, reuse=use_reuse, shared_scratch=use_m2, l2_slots=slots, trial=trial)
    else:
        module = _jit_spec_module(*args)
    module.load_cache_to_device_buffer_spec(
        top_k_tokens,
        device_buffer_tokens,
        host_cache_locs,
        device_buffer_locs,
        host_cache,
        device_buffer,
        top_k_device_locs,
        req_pool_indices,
        seq_lens,
        state.cache_index,
        state.cache_policy,
        state.scratch_locs,
        state.scratch_state,
        num_real_reqs,
        page_size,
        miss_src,
        miss_dst,
        miss_count,
        *extra,
    )
    if os.getenv("HCU_HISPARSE_MISS_STATS") == "1" and not torch.cuda.is_current_stream_capturing():
        if torch.cuda.current_device() == 0:
            _cnt = getattr(around_load_cache_to_device_buffer_spec_mla, "_stat_cnt", 0)
            around_load_cache_to_device_buffer_spec_mla._stat_cnt = _cnt + 1
            _step_id = _cnt // 47
            if _step_id in (5, 15, 30, 50) or (_step_id > 50 and _step_id % 40 == 0):
                _lid = getattr(state.cache_policy, "_hcu_layer_id", -1)
                _nreal = int(num_real_reqs.item())
                if _nreal > 0:
                    _rids = req_pool_indices[:_nreal]
                    _mc = state.scratch_state[0, _rids].tolist()
                    _cap = int(state.scratch_locs.size(1))
                    _nslots = int(state.cache_index.size(0))
                    _deg = int((state.scratch_state[0, 3 * _nslots + _rids] < 0).sum().item())
                    _ovf = sum(1 for x in _mc if x > _cap)
                    _reuse_f = int(getattr(state.cache_policy, "_hcu_reuse", False) and num_steps == 7)
                    print(
                        f"[HISPARSE_STAT] step={_step_id} lid={_lid:2d} steps={num_steps} reuse={_reuse_f} "
                        f"nreal={_nreal} cap={_cap} miss_min={min(_mc)} miss_avg={sum(_mc)/len(_mc):.1f} "
                        f"miss_max={max(_mc)} ovf={_ovf} degraded={_deg}",
                        flush=True,
                    )


@lru_cache(maxsize=None)
def _sparse_module(cache_args):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    template_args = make_cpp_args(*cache_args[1:])
    return load_jit(
        "hcu_hisparse_cache",
        *make_cpp_args(*cache_args),
        cuda_files=[str(_source())],
        cuda_wrappers=[
            (
                "load_cache_to_device_buffer",
                f"load_cache_to_device_buffer<{template_args}>",
            )
        ],
        extra_include_paths=[str(_source().parents[2] / "include")],
    )


def around_sparse_module(
    original,
    item_size_bytes,
    block_size,
    num_top_k,
    hot_buffer_size,
    is_mla=False,
    is_dsv4_layout=False,
    top_k_block_size=1,
    top_k_is_blocks=False,
    record_miss_plan=False,
    skip_io=False,
):
    values = (
        item_size_bytes,
        block_size,
        num_top_k,
        hot_buffer_size,
        is_mla,
        is_dsv4_layout,
        top_k_block_size,
        top_k_is_blocks,
        record_miss_plan,
        skip_io,
    )
    if not enabled():
        return original(*values)
    return _sparse_module(values)


@lru_cache(maxsize=None)
def _copy_module(block_size, is_mla, is_dsv4_layout, skip_io):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = (block_size, is_mla, is_dsv4_layout, skip_io)
    template_args = make_cpp_args(*args)
    return load_jit(
        "hcu_hisparse_copy_planned",
        *make_cpp_args(*args),
        cuda_files=[str(_source())],
        cuda_wrappers=[("copy_cache_planned", f"copy_cache_planned<{template_args}>")],
        extra_include_paths=[str(_source().parents[2] / "include")],
    )


def around_copy_module(original, block_size, is_mla, is_dsv4_layout, skip_io):
    if not enabled():
        return original(block_size, is_mla, is_dsv4_layout, skip_io)
    return _copy_module(min(block_size, 256), is_mla, is_dsv4_layout, skip_io)


def around_validate_feature_combos(original, server_args):
    from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view

    result = original(server_args)
    view = resolving_view(server_args)
    if _glm_fp8_enabled(view):
        if view.disaggregation_mode not in ("null", "decode") or view.page_size != 64:
            raise ValueError(
                "HCU GLM FP8 HiSparse requires unified serving or PD decode, "
                "with page size 64."
            )
        if view.speculative_algorithm in (None, "NONE"):
            return result
        width = view.speculative_num_draft_tokens
        if (
            view.speculative_algorithm not in ("EAGLE", "NEXTN")
            or view.enable_multi_layer_eagle
            or view.speculative_eagle_topk != 1
            or view.speculative_adaptive
            or view.speculative_num_steps is None
            or width is None
            or not 2 <= width <= 6
            or width != view.speculative_num_steps + 1
        ):
            raise ValueError(
                "HCU GLM FP8 HiSparse requires fixed linear EAGLE/NextN with "
                "top-k 1, up to 6 draft tokens and draft tokens equal to steps + 1."
            )
        if view.pp_size != 1 or view.dcp_size != 1:
            raise ValueError("HCU GLM FP8 HiSparse MTP requires PP=1 and DCP=1.")
        if view.enable_two_batch_overlap or view.enable_pdmux:
            raise ValueError("HCU GLM FP8 HiSparse MTP requires one verify transaction.")
        if view.disaggregation_mode == "decode" and (
            view.disaggregation_transfer_backend not in ("mooncake", "fake")
        ):
            raise ValueError("HCU GLM FP8 HiSparse MTP requires Mooncake or fake transfer.")
        return result
    if hy4_flash_enabled(view):
        if view.disaggregation_mode not in ("null", "decode") or view.page_size != 64:
            raise ValueError(
                "HCU HY4-Flash FP8 HiSparse requires unified serving or PD decode, "
                "with page size 64."
            )
        if view.pp_size != 1 or view.dcp_size != 1:
            raise ValueError("HCU HY4-Flash FP8 HiSparse requires PP=1 and DCP=1.")
        if view.enable_two_batch_overlap or view.enable_pdmux:
            raise ValueError(
                "HCU HY4-Flash FP8 HiSparse requires a single verify transaction."
            )
        if view.disaggregation_mode == "decode" and (
            view.disaggregation_transfer_backend not in ("mooncake", "fake")
        ):
            raise ValueError(
                "HCU HY4-Flash FP8 HiSparse PD decode requires Mooncake or fake transfer."
            )
        if view.speculative_algorithm in (None, "NONE"):
            return result
        if view.speculative_algorithm != "DFLY":
            raise ValueError(
                f"HCU HY4-Flash FP8 HiSparse supports only DFLY speculation, got {view.speculative_algorithm!r}."
            )
        width = view.speculative_num_draft_tokens
        hf_text = model_config_of(view).hf_text_config
        top_k = getattr(hf_text, "index_topk", 2048)
        if (
            width is None
            or not 2 <= int(width) <= _hy4_flash_max_spec_steps()
            or int(width) * int(top_k) > _hy4_flash_max_spec_occurrences()
        ):
            raise ValueError(
                f"HCU HY4-Flash FP8 HiSparse DFLY requires 2..{_hy4_flash_max_spec_steps()} "
                f"draft tokens with width * top_k <= {_hy4_flash_max_spec_occurrences()}."
            )
        return result
    return result


def around_spec_swap_manager_init(original, self, coordinator, *, num_draft_tokens):
    if not hy4_flash_enabled():
        return original(self, coordinator, num_draft_tokens=num_draft_tokens)
    from sglang.kernels.ops.kvcache.hisparse import HiSparseSpecState
    import torch

    self._coordinator = weakref.proxy(coordinator)
    self.enabled = num_draft_tokens > 0
    self.num_draft_tokens = num_draft_tokens
    self.scratch_capacity = 0
    self._scratch_reqs = set()
    self._verify_slot_phase = 0
    self._active_verify_bank = 0
    self._double_buffer_extra = False
    self.single_step_device_locs = None

    layer_num = coordinator.mem_pool_device.layer_num
    max_num_req_slots = coordinator.req_to_token_pool.req_to_token.shape[0]
    self.req_to_scratch = torch.empty(
        (layer_num, max_num_req_slots, 0),
        dtype=torch.int32,
        device=coordinator.device,
    )
    self.states = ()
    self.top_k_device_locs = None
    if not self.enabled:
        return None

    if coordinator.is_dsv4_hisparse:
        raise ValueError("HiSparse spec swap currently supports DSA caches only.")
    max_steps = _hy4_flash_max_spec_steps()
    max_occurrences = _hy4_flash_max_spec_occurrences()
    if not 2 <= num_draft_tokens <= max_steps or coordinator.top_k < 1024:
        raise ValueError(
            f"HiSparse spec swap requires 2-{max_steps} draft tokens and top_k >= 1024."
        )
    workspace_capacity = num_draft_tokens * coordinator.top_k
    if workspace_capacity > max_occurrences:
        raise ValueError(
            f"HiSparse spec swap supports at most {max_occurrences} occurrences."
        )
    if max_num_req_slots > coordinator.device_buffer_size:
        raise ValueError(
            "HiSparse spec request capacity must not exceed device_buffer_size."
        )

    self.scratch_capacity = _hy4_flash_scratch_capacity(
        workspace_capacity,
        coordinator.device_buffer_size,
        coordinator.mem_pool_device.page_size,
        self.MIN_SCRATCH_CAPACITY,
    )
    hash_size = 1 << max(1, (2 * coordinator.device_buffer_size - 1).bit_length())
    self._cache_index = torch.full(
        (layer_num, max_num_req_slots, 2, hash_size),
        -1,
        dtype=torch.int64,
        device=coordinator.device,
    )
    self._cache_policy = torch.zeros(
        (layer_num, max_num_req_slots + 1, coordinator.device_buffer_size),
        dtype=torch.int32,
        device=coordinator.device,
    )
    metadata_width = max(
        self.NUM_COUNTERS_PER_REQUEST * max_num_req_slots,
        self.NUM_METADATA_VALUES_PER_OCCURRENCE * workspace_capacity,
    )
    if os.getenv("HCU_HISPARSE_IO_OVERLAP") == "1" and os.getenv("HCU_HISPARSE_REUSE") == "1" and not m2_shared_scratch_enabled():
        metadata_width = max(metadata_width, 8 * workspace_capacity)
    l2_slots = int(os.getenv("HCU_HISPARSE_L2_SLOTS", "0"))
    self._hcu_l2 = None
    if l2_slots:
        if (l2_slots not in (256,512,1024,2048,4096,8192,16384)
                or layer_num != 42 or num_draft_tokens != 7 or coordinator.top_k != 2048
                or coordinator.device_buffer_size not in (4096,8192,16384)
                or m2_shared_scratch_enabled() or os.getenv("HCU_HISPARSE_REUSE") != "1"
                or os.getenv("HCU_HISPARSE_IO_OVERLAP") != "1"):
            raise ValueError("L2 requires HY4 7x2048, per-layer scratch, reuse and IO overlap")
        metadata_width = max(metadata_width, 10 * workspace_capacity)
        self._hcu_l2 = torch.zeros((max_num_req_slots, 64 + l2_slots * 166),
                                   dtype=torch.int32, device=coordinator.device)
        print(f"[HiSparse L2] slots={l2_slots} rows={max_num_req_slots} bytes={self._hcu_l2.numel()*4}",flush=True)
    self._kv_report = os.getenv("HCU_HISPARSE_KV_REPORT") == "1"
    if self._kv_report:
        metadata_width = max(metadata_width,10*14336+16)
    self._scratch_state = torch.full(
        (max_num_req_slots + 1, metadata_width),
        -1,
        dtype=torch.int32,
        device=coordinator.device,
    )
    self._scratch_state[0].zero_()
    if getattr(coordinator.mem_pool_device, "_hcu_m1_swa_ring", False):
        _smax = coordinator.mem_pool_device._hcu_m1_swa_max_reqs
        if max_num_req_slots > _smax:
            raise RuntimeError(
                f"M1 SWA ring swa_max_reqs={_smax} < req_to_token_pool max_num_req_slots={max_num_req_slots}"
            )
    self._hcu_m1_swa_max_reqs_checked = True
    self._hcu_m2_shared_scratch = False
    if m2_shared_scratch_enabled():
        _max_running = int(getattr(coordinator.mem_pool_device, "max_running_requests", 0) or 16)
        _override_rows = int(os.getenv("HCU_M2_SHARED_SCRATCH_ROWS", "0") or 0)
        shared_rows = _override_rows if _override_rows > 0 else max(_max_running, 16)
        shared_rows = min(shared_rows, max_num_req_slots)
        total_shared_slots = shared_rows * self.scratch_capacity
        shared_flat = coordinator.token_to_kv_pool_allocator.hisparse_attn_allocator.alloc(
            total_shared_slots
        )
        if shared_flat is None:
            raise RuntimeError(
                f"HiSparse M2 failed to allocate {total_shared_slots} shared scratch slots "
                f"({shared_rows} rows x {self.scratch_capacity})."
            )
        self._hcu_shared_scratch_locs = shared_flat.to(torch.int32).view(
            shared_rows, self.scratch_capacity
        )
        self.req_to_scratch = self._hcu_shared_scratch_locs.unsqueeze(0).expand(
            layer_num, -1, -1
        )
        self._hcu_m2_shared_scratch = True
        self.states = tuple(
            HiSparseSpecState(
                cache_index=self._cache_index[layer_id],
                cache_policy=self._cache_policy[layer_id],
                scratch_locs=self._hcu_shared_scratch_locs,
                scratch_state=self._scratch_state,
            )
            for layer_id in range(layer_num)
        )
    else:
        self.req_to_scratch = torch.zeros(
            (layer_num, max_num_req_slots, self.scratch_capacity),
            dtype=torch.int32,
            device=coordinator.device,
        )
        self.states = tuple(
            HiSparseSpecState(
                cache_index=self._cache_index[layer_id],
                cache_policy=self._cache_policy[layer_id],
                scratch_locs=self.req_to_scratch[layer_id],
                scratch_state=self._scratch_state,
            )
            for layer_id in range(layer_num)
        )
    if os.getenv("HS41_LAYOUT"):
        if self._hcu_m2_shared_scratch or self._hcu_l2 is not None:
            raise ValueError("HS41 requires private layer scratch")
        if not (layer_num==42 and self.scratch_capacity==6144 and coordinator.device_buffer_size==8192
                and coordinator.top_k==2048 and num_draft_tokens==7 and os.getenv("HCU_HISPARSE_REUSE")=="1"
                and os.getenv("HCU_HS_VARIANT")=="map256_wave_pack_cta6_safe"
                and os.getenv("HCU_HISPARSE_IO_OVERLAP")=="1"):
            raise ValueError("Unsupported HS41 cache geometry or repair variant")
        from hcu_sglang.arena41 import attach
        attach(self,max_num_req_slots,coordinator.device,os.environ["HS41_LAYOUT"])
    for _lid, _st in enumerate(self.states):
        _st.cache_policy._hcu_layer_id = _lid
        _st.cache_policy._hcu_m2_shared_scratch = self._hcu_m2_shared_scratch
    if (
        os.getenv("HCU_HISPARSE_REUSE") == "1"
        and layer_num == 42
        and coordinator.device_buffer_size in (4096, 8192, 16384)
        and coordinator.top_k == 2048
        and num_draft_tokens == 7
    ):
        for layer_id in (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41):
            self.states[layer_id].cache_policy._hcu_reuse = True
            self.states[layer_id].cache_policy._hcu_l2 = self._hcu_l2
    tokens = torch.arange(
        coordinator.device_buffer_size,
        dtype=torch.int64,
        device=coordinator.device,
    )
    self._hash_slots = ((tokens * self.HASH_MULTIPLIER) & (hash_size - 1)).to(
        torch.long
    )
    self._hash_entries = (tokens << 32) | tokens
    self.top_k_device_locs = torch.full(
        (max_num_req_slots, num_draft_tokens, coordinator.top_k),
        -1,
        dtype=torch.int32,
        device=coordinator.device,
    )
    self.single_step_device_locs = torch.full(
        (max_num_req_slots, 1, coordinator.top_k),
        -1,
        dtype=torch.int32,
        device=coordinator.device,
    )
    self._history_rows = {}
    if os.getenv("HCU_HISPARSE_HISTORY") == "1":
        if self._hcu_m2_shared_scratch or coordinator.top_k != 2048 or num_draft_tokens != 7:
            raise ValueError("history requires HY4 7x2048 and dedicated scratch")
        self._history_stream = torch.cuda.Stream(device=coordinator.device)
        # The next layer may run while SWA consumes the demand workspace.
        # Keep union counters, hash epochs and output locations disjoint.
        self._history_workspace = self._scratch_state.clone()
        self._history_locs = torch.empty_like(self.single_step_device_locs)
        self._history_states = {}
        self._hcu_generation = torch.zeros(max_num_req_slots,dtype=torch.long,device=coordinator.device)
        for lid in (0,1,5,9,13,17,21):
            base = self.states[lid]
            self._history_states[lid] = HiSparseSpecState(
                cache_index=base.cache_index, cache_policy=base.cache_policy,
                scratch_locs=base.scratch_locs, scratch_state=self._history_workspace)
            self._history_rows[lid] = (
                torch.full((max_num_req_slots,2048),-1,dtype=torch.int32,device=coordinator.device),
                torch.full((max_num_req_slots,),-1,dtype=torch.long,device=coordinator.device),
                torch.full((max_num_req_slots,),-1,dtype=torch.long,device=coordinator.device),
                torch.cuda.Event(),torch.cuda.Event())
    self._hcu_one = torch.ones(1, dtype=torch.int32, device=coordinator.device)
    self._double_buffer_extra = (
        2 * num_draft_tokens <= coordinator.mem_pool_device.page_size - 1
    )
    return None


def _extra_bank_start(spec_swap, coordinator, bank: int) -> int:
    if getattr(spec_swap, "_double_buffer_extra", False):
        return coordinator.device_buffer_size + 1 + bank * spec_swap.num_draft_tokens
    return coordinator.device_buffer_size + 1


def around_spec_prepare_verify(original, self, batch):
    if not getattr(self, "_double_buffer_extra", False):
        return original(self, batch)
    import torch
    coordinator = self._coordinator
    req_pool_indices = batch.req_pool_indices
    verify_cache_locs = batch.out_cache_loc
    start_positions = batch.seq_lens

    if not self.enabled:
        raise RuntimeError("HiSparse spec is not initialized.")
    if 2 * self.num_draft_tokens > coordinator.page_size - 1:
        raise ValueError(
            f"HiSparse spec double-buffer needs {2 * self.num_draft_tokens} verify slots, "
            f"but the extra page has only {coordinator.page_size - 1} usable slots."
        )
    expected_slots = req_pool_indices.numel() * self.num_draft_tokens
    if verify_cache_locs.numel() != expected_slots:
        raise ValueError(
            f"HiSparse verify slot mismatch: expected {expected_slots}, "
            f"got {verify_cache_locs.numel()}."
        )

    for req in batch.reqs:
        req_pool_idx = req.kv.req_pool_idx
        allocated_len = int(coordinator.req_to_host_pool_allocated_len[req_pool_idx])
        if req.kv.kv_allocated_len > allocated_len:
            coordinator.mem_pool_host.alloc_paged_token_slots(
                coordinator.req_to_host_pool,
                coordinator.req_to_host_pool_allocated_len,
                req_pool_idx,
                allocated_len,
                req.kv.kv_allocated_len - allocated_len,
            )

    bank = self._verify_slot_phase & 1
    self._active_verify_bank = bank
    self._verify_slot_phase += 1
    extra_start = _extra_bank_start(self, coordinator, bank)
    _dev_pool = coordinator.mem_pool_device
    if (
        os.getenv("HCU_HISPARSE_SPEC_FUSE", "1") == "1"
        and not getattr(_dev_pool, "_hcu_m1_swa_ring", False)
    ):
        from hcu_sglang import spec_fuse as _sf
        if _sf.prepare_verify_fused(
            req_pool_indices,
            start_positions,
            verify_cache_locs,
            coordinator.req_to_device_buffer,
            coordinator.req_device_buffer_tokens,
            coordinator.req_device_buffer_token_locs,
            coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping,
            self.num_draft_tokens,
            extra_start,
        ):
            if not getattr(self, "_spec_fuse_prep_logged", False):
                self._spec_fuse_prep_logged = True
                print("[HiSparse P1] prepare_verify_fused active", flush=True)
            return None
    row_indices = torch.repeat_interleave(req_pool_indices, self.num_draft_tokens)
    offsets = (
        torch.arange(
            expected_slots, dtype=torch.int64, device=req_pool_indices.device
        )
        % self.num_draft_tokens
    )
    token_positions = (
        torch.repeat_interleave(
            start_positions.to(torch.int64), self.num_draft_tokens
        )
        + offsets
    )
    columns = extra_start + offsets
    device_locs = coordinator.req_to_device_buffer[row_indices, columns]
    coordinator.req_device_buffer_tokens[:, row_indices, columns] = (
        token_positions.to(torch.int32).unsqueeze(0)
    )
    coordinator.req_device_buffer_token_locs[:, row_indices, columns] = (
        device_locs.to(torch.int32).unsqueeze(0)
    )
    coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping[
        verify_cache_locs
    ] = device_locs
    _dev_pool = coordinator.mem_pool_device
    if getattr(_dev_pool, "_hcu_m1_swa_ring", False):
        _swa_map = _dev_pool.full_to_swa_ring_index_mapping
        _ring = _dev_pool._hcu_m1_swa_ring_size
        _base = _dev_pool._hcu_m1_swa_base
        _smax = _dev_pool._hcu_m1_swa_max_reqs
        _safe_r = row_indices.to(torch.int64).clamp(0, _smax - 1)
        _swa_locs = _base + _safe_r * _ring + (token_positions % _ring)
        _v_ok = (verify_cache_locs > 0) & (row_indices >= 0) & (row_indices < _smax)
        _swa_map[verify_cache_locs.clamp_min(0)] = torch.where(
            _v_ok, _swa_locs.to(_swa_map.dtype), torch.zeros_like(_swa_locs, dtype=_swa_map.dtype)
        )


def around_spec_backup_device_locs_to_host(original, self, host_locs, device_locs):
    if not getattr(self, "_double_buffer_extra", False):
        return original(self, host_locs, device_locs)
    if host_locs.numel() == 0:
        return None
    from sglang.srt.utils import get_device_module

    device_module = get_device_module()
    coordinator = self._coordinator
    coordinator.wait_for_pending_backup()
    schedule_stream = device_module.current_stream()
    device_locs = device_locs.contiguous()
    with device_module.stream(coordinator.decode_backup_stream):
        coordinator.decode_backup_stream.wait_stream(schedule_stream)
        if coordinator.decode_producer_stream is not None:
            coordinator.decode_backup_stream.wait_stream(
                coordinator.decode_producer_stream
            )
        coordinator.mem_pool_host.backup_from_device_all_layer(
            coordinator.mem_pool_device,
            host_locs,
            device_locs,
            io_backend="kernel",
        )
        if host_locs.is_cuda:
            host_locs.record_stream(coordinator.decode_backup_stream)
        if device_locs.is_cuda:
            device_locs.record_stream(coordinator.decode_backup_stream)
        coordinator._backup_done_event.record()
    coordinator._has_pending_backup = True
    return None


def around_spec_commit_accept_tokens(original, self, batch, accept_indices):
    if not getattr(self, "_double_buffer_extra", False):
        return original(self, batch, accept_indices)
    import torch
    if batch.forward_mode.is_idle():
        return None
    coordinator = self._coordinator
    req_pool_indices = batch.req_pool_indices[:, None]
    verify_cache_locs = batch.out_cache_loc

    if verify_cache_locs.numel() == 0:
        return None
    batch_size = req_pool_indices.numel()
    if batch_size == 0 or verify_cache_locs.numel() % batch_size != 0:
        raise ValueError("HiSparse verify cache locations are not request-aligned.")

    coordinator.wait_for_pending_backup()
    _dev_pool = coordinator.mem_pool_device
    if (
        os.getenv("HCU_HISPARSE_SPEC_FUSE", "1") == "1"
        and not getattr(_dev_pool, "_hcu_m1_swa_ring", False)
    ):
        from hcu_sglang import spec_fuse as _sf
        mapping = coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
        verify_width = verify_cache_locs.numel() // batch_size
        bank_start = _extra_bank_start(self, coordinator, self._active_verify_bank)
        width = int(accept_indices.shape[1])
        total_out = batch_size * width
        bufs = getattr(self, "_spec_fuse_commit_bufs", None)
        if bufs is None or bufs[0][0].numel() < total_out:
            cap = max(total_out, 256)
            bufs = [
                (
                    torch.empty(cap, dtype=mapping.dtype, device=mapping.device),
                    torch.empty(cap, dtype=mapping.dtype, device=mapping.device),
                    torch.empty(cap, dtype=coordinator.req_to_host_pool.dtype, device=mapping.device),
                )
                for _ in range(2)
            ]
            self._spec_fuse_commit_bufs = bufs
        b_src, b_dst, b_host = bufs[self._active_verify_bank & 1]
        out_src = b_src[:total_out]
        out_dst = b_dst[:total_out]
        out_host = b_host[:total_out]
        if _sf.commit_accept_fused(
            batch.req_pool_indices,
            batch.seq_lens,
            accept_indices,
            verify_cache_locs,
            mapping,
            coordinator.req_to_token_pool.req_to_token,
            coordinator.req_to_device_buffer,
            coordinator.req_to_host_pool,
            coordinator.req_device_buffer_tokens,
            coordinator.req_device_buffer_token_locs,
            out_src,
            out_dst,
            out_host,
            verify_width,
            coordinator.device_buffer_size,
            bank_start,
        ):
            if not getattr(self, "_spec_fuse_commit_logged", False):
                self._spec_fuse_commit_logged = True
                print("[HiSparse P1] commit_accept_fused active", flush=True)
            coordinator.mem_pool_device.transfer_values_on_device(
                dst_indices=out_dst,
                src_indices=out_src,
            )
            self._backup_device_locs_to_host(out_host, out_dst)
            for req in batch.reqs:
                coordinator._skip_first_backup[req.kv.req_pool_idx] = True
            return None
    valid = accept_indices >= 0
    counts = valid.sum(dim=1)
    steps = torch.arange(accept_indices.shape[1], device=accept_indices.device)
    positions = batch.seq_lens[:, None].to(torch.int64) + steps
    mapping = (
        coordinator.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping
    )
    verify_width = verify_cache_locs.numel() // batch_size
    row_offsets = (
        torch.arange(batch_size, device=accept_indices.device)[:, None] * verify_width
    )
    source_offsets = torch.where(valid, accept_indices, row_offsets + steps)
    source_device_locs = mapping[verify_cache_locs[source_offsets]].clone()
    canonical_locs = coordinator.req_to_token_pool.req_to_token[
        req_pool_indices, positions
    ]

    bank_start = _extra_bank_start(self, coordinator, self._active_verify_bank)
    cache_mask = valid & (
        (positions < coordinator.device_buffer_size) | (steps == counts[:, None] - 1)
    )
    cache_positions = torch.where(
        cache_mask,
        positions.clamp(max=coordinator.device_buffer_size),
        bank_start + steps,
    )
    cache_locs = coordinator.req_to_device_buffer[req_pool_indices, cache_positions]
    destination_locs = torch.where(cache_mask, cache_locs, source_device_locs)
    coordinator.mem_pool_device.transfer_values_on_device(
        dst_indices=destination_locs.flatten(),
        src_indices=source_device_locs.flatten(),
    )

    host_locs = coordinator.req_to_host_pool[req_pool_indices, positions]
    self._backup_device_locs_to_host(
        host_locs.flatten(), destination_locs.flatten()
    )

    mapping.index_fill_(0, verify_cache_locs, 0)
    mapping[canonical_locs] = torch.where(cache_mask, cache_locs, 0)
    _dev_pool = coordinator.mem_pool_device
    if getattr(_dev_pool, "_hcu_m1_swa_ring", False):
        _dev_pool.full_to_swa_ring_index_mapping.index_fill_(0, verify_cache_locs.clamp_min(0), 0)
    bank_cols = bank_start + steps
    coordinator.req_device_buffer_tokens[:, req_pool_indices, bank_cols] = (
        torch.where(
            valid & ~cache_mask,
            positions.to(torch.int32),
            torch.full_like(positions, -1, dtype=torch.int32),
        )
    )
    coordinator.req_device_buffer_tokens[:, req_pool_indices, cache_positions] = (
        torch.where(
            cache_mask,
            positions.to(torch.int32),
            coordinator.req_device_buffer_tokens[
                :, req_pool_indices, cache_positions
            ],
        )
    )
    coordinator.req_device_buffer_token_locs[
        :, req_pool_indices, cache_positions
    ] = torch.where(
        cache_mask,
        cache_locs.to(torch.int32),
        coordinator.req_device_buffer_token_locs[
            :, req_pool_indices, cache_positions
        ],
    )
    for req in batch.reqs:
        coordinator._skip_first_backup[req.kv.req_pool_idx] = True
    return None


def issue_history(coordinator, layer, batch):
    """Overlap a previous logical TopK hint with independent indexer work.

    A subsequent demand swap still resolves every true TopK, including misses.
    Never read recent accepted KV while its Host backup can still be pending.
    """
    import torch
    swap = coordinator.spec_swap
    rows = getattr(swap, "_history_rows", {}).get(layer)
    if rows is None:
        return None
    tokens, ids, generations, fork, done = rows
    reqs = batch.req_pool_indices
    bs = reqs.numel()
    if not bs or bs > ids.numel() or batch.seq_lens.numel() != bs:
        return None
    current = torch.cuda.current_stream(reqs.device)
    stream = swap._history_stream
    fork.record(current)
    stream.wait_event(fork)
    with torch.cuda.stream(stream):
        lens = batch.seq_lens.to(torch.int32)
        safe = reqs.clamp(0, ids.numel()-1)
        valid = (reqs == ids[:bs]) & (swap._hcu_generation[safe] == generations[:bs])
        old = tokens[:bs]
        hints = torch.where(valid[:,None] & (old < lens[:,None]-128), old, -1)
        swap.swap_in(reqs, lens, hints.unsqueeze(1), layer,
                     out_locs=swap._history_locs[:bs], _history_only=True)
        done.record(stream)
    return done


def around_spec_swap_in(
    original,
    self,
    req_pool_indices,
    compressed_seq_lens,
    top_k_result,
    layer_id,
    out_locs=None,
    **plan,
):
    if top_k_result.shape[1] == 7 and not plan:
        rows = getattr(self, "_history_rows", {}).get(layer_id)
        if rows is not None and top_k_result.shape[-1] == 2048:
            tokens, ids, generations, _, _ = rows
            bs = req_pool_indices.numel()
            tokens[:bs].copy_(top_k_result[:, -1])
            ids[:bs].copy_(req_pool_indices)
            generations[:bs].copy_(self._hcu_generation[req_pool_indices.clamp(0, ids.numel()-1)])
    if not enabled() or top_k_result.shape[1] != 1:
        return original(
            self,
            req_pool_indices,
            compressed_seq_lens,
            top_k_result,
            layer_id,
            **plan,
        )
    from sglang.kernels.ops.kvcache.hisparse import load_cache_to_device_buffer_spec_mla
    import torch

    if not self.enabled:
        raise RuntimeError("HiSparse spec swap is not initialized.")
    num_reqs = req_pool_indices.size(0)
    num_top_k = top_k_result.shape[2]
    coordinator = self._coordinator
    if out_locs is not None:
        top_k_indices = out_locs
    else:
        single_locs = getattr(self, "single_step_device_locs", None)
        if single_locs is None or single_locs.size(0) < num_reqs or single_locs.size(2) < num_top_k:
            single_locs = torch.full(
                (max(num_reqs, self.top_k_device_locs.size(0)), 1, max(num_top_k, coordinator.top_k)),
                -1,
                dtype=torch.int32,
                device=coordinator.device,
            )
            self.single_step_device_locs = single_locs
        top_k_indices = single_locs[:num_reqs, :1, :num_top_k]
    from_history = plan.pop("_history_only",False)
    load_cache_to_device_buffer_spec_mla(
        top_k_tokens=top_k_result,
        device_buffer_tokens=coordinator.req_device_buffer_tokens[layer_id],
        host_cache_locs=coordinator.req_to_host_pool,
        device_buffer_locs=coordinator.req_device_buffer_token_locs[layer_id],
        host_cache=coordinator.mem_pool_host.kv_buffer[layer_id],
        device_buffer=coordinator.mem_pool_device.kv_buffer[layer_id],
        top_k_device_locs=top_k_indices,
        req_pool_indices=req_pool_indices,
        seq_lens=compressed_seq_lens.to(torch.int32),
        state=self._history_states[layer_id] if from_history else self.states[layer_id],
        num_real_reqs=coordinator.num_real_reqs,
        **plan,
    )
    return top_k_indices


def around_run_swap_in_kernel(
    original,
    self,
    req_pool_indices,
    compressed_seq_lens,
    top_k_result,
    layer_id,
    record_plan=False,
):
    if (
        hy4_flash_enabled()
        and self.spec_swap.enabled
        and top_k_result.ndim == 2
        and not record_plan
    ):
        return self.spec_swap.swap_in(
            req_pool_indices,
            compressed_seq_lens,
            top_k_result.unsqueeze(1),
            layer_id,
        ).squeeze(1)
    return original(
        self,
        req_pool_indices,
        compressed_seq_lens,
        top_k_result,
        layer_id,
        record_plan=record_plan,
    )


def around_translate_loc_to_hisparse_device(original, self, compressed_indices):
    if not (
        hy4_flash_enabled()
        and compressed_indices.is_cuda
        and compressed_indices.ndim == 1
    ):
        return original(self, compressed_indices)
    mapping = getattr(self, "full_to_hisparse_device_index_mapping", None)
    if mapping is None:
        return original(self, compressed_indices)
    import torch

    capturing = torch.cuda.is_current_stream_capturing()
    cache = getattr(self, "_hcu_hisparse_loc_cache", None)
    if cache is not None:
        loc_ref, loc_ver, map_ver, cached_cap, cached_out = cache
        if (
            loc_ref() is compressed_indices
            and loc_ver == compressed_indices._version
            and map_ver == mapping._version
            and cached_cap == capturing
        ):
            return cached_out
    out = original(self, compressed_indices)
    self._hcu_hisparse_loc_cache = (
        weakref.ref(compressed_indices),
        compressed_indices._version,
        mapping._version,
        capturing,
        out,
    )
    return out


def around_make_staged_spec_input(original, self, future_indices):
    if hy4_flash_enabled() and self.spec_algo.is_dflash_family():
        import torch
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        bs = int(future_indices.numel())
        device = future_indices.device
        bonus_tokens = (
            self.output_tokens_buf[future_indices].to(dtype=torch.int64)
            if hasattr(self, "output_tokens_buf") and self.output_tokens_buf is not None
            else torch.empty((bs,), device=device, dtype=torch.int64)
        )
        return DFlashDraftInputV2(
            topk_p=torch.empty((bs, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((bs, 0), device=device, dtype=torch.int64),
            bonus_tokens=bonus_tokens,
            new_seq_lens=torch.empty((bs,), device=device, dtype=torch.int64),
            hidden_states=torch.empty((bs, 0), device=device, dtype=torch.float16),
            future_indices=future_indices,
        )
    return original(self, future_indices)


def after_capture_prepare(result, runner, *args, **kwargs):
    coordinator = result[0].hisparse_coordinator
    if coordinator is not None and enabled() and coordinator.spec_swap.enabled:
        coordinator.num_real_reqs.zero_()
    return result




def around_hisparse_register_mapping(original, self, full_to_hisparse_device_index_mapping):
    res = original(self, full_to_hisparse_device_index_mapping)
    if getattr(self, "_hcu_m1_swa_ring", False):
        import torch
        self.full_to_swa_ring_index_mapping = torch.zeros(
            tuple(full_to_hisparse_device_index_mapping.shape),
            dtype=full_to_hisparse_device_index_mapping.dtype,
            device=full_to_hisparse_device_index_mapping.device,
        )
    return res


def around_hisparse_set_mla_kv_buffer(original, self, layer, loc_info, cache_k_nope, cache_k_rope):
    if (
        getattr(self, "_hcu_m1_swa_ring", False)
        and layer.layer_id in self._hcu_m1_swa_layers
    ):
        import torch
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool, unwrap_write_loc

        loc, _, _ = unwrap_write_loc(loc_info)
        capturing = torch.cuda.is_current_stream_capturing()
        first_swa = self._hcu_m1_first_swa_layer
        cache = getattr(self, "_hcu_m1_swa_write_cache", None)
        swa_map = self.full_to_swa_ring_index_mapping
        if layer.layer_id != first_swa and cache is not None:
            loc_ref, loc_ver, map_ver, cached_cap, cached_out = cache
            if (
                loc_ref() is loc
                and loc_ver == loc._version
                and map_ver == swa_map._version
                and cached_cap == capturing
            ):
                swa_loc = cached_out
            else:
                safe_idx = loc.clamp(0, swa_map.shape[0] - 1)
                swa_loc = torch.where(loc > 0, swa_map[safe_idx], torch.zeros_like(loc, dtype=swa_map.dtype))
                self._hcu_m1_swa_write_cache = (weakref.ref(loc), loc._version, swa_map._version, capturing, swa_loc)
        else:
            safe_idx = loc.clamp(0, swa_map.shape[0] - 1)
            swa_loc = torch.where(loc > 0, swa_map[safe_idx], torch.zeros_like(loc, dtype=swa_map.dtype))
            self._hcu_m1_swa_write_cache = (weakref.ref(loc), loc._version, swa_map._version, capturing, swa_loc)
        return MLATokenToKVPool.set_mla_kv_buffer(
            self, layer, swa_loc, cache_k_nope, cache_k_rope
        )
    return original(self, layer, loc_info, cache_k_nope, cache_k_rope)


def around_map_last_loc_to_buffer(
    original, self, seq_lens, out_cache_loc, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
):
    res = original(
        self, seq_lens, out_cache_loc, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
    )
    dev_pool = self.mem_pool_device
    if getattr(dev_pool, "_hcu_m1_swa_ring", False) and not self.is_dsv4_hisparse:
        import torch
        compressed_locs = self.token_to_kv_pool_allocator.get_last_loc_compressed(
            out_cache_loc
        )
        swa_map = dev_pool.full_to_swa_ring_index_mapping
        ring = dev_pool._hcu_m1_swa_ring_size
        base = dev_pool._hcu_m1_swa_base
        smax = dev_pool._hcu_m1_swa_max_reqs
        pos = (seq_lens.to(torch.int64) - 1).clamp_min(0)
        safe_r = req_pool_indices.to(torch.int64).clamp(0, smax - 1)
        swa_locs = base + safe_r * ring + (pos % ring)
        ok = (compressed_locs > 0) & (req_pool_indices >= 0) & (req_pool_indices < smax)
        swa_map[compressed_locs.clamp_min(0)] = torch.where(
            ok, swa_locs.to(swa_map.dtype), torch.zeros_like(swa_locs, dtype=swa_map.dtype)
        )
    return res


def around_mla_create_buffers(original, self):
    from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool

    if not (
        isinstance(self, HiSparseDSATokenToKVPool)
        and m1_swa_ring_enabled()
        and self.layer_num == _HY4_FLASH_NUM_LAYERS
        and self.start_layer == 0
    ):
        return original(self)

    from contextlib import nullcontext
    import torch
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE

    max_running = int(getattr(self, "max_running_requests", 0) or 0)
    override_max_reqs = int(os.getenv("HCU_M1_SWA_MAX_REQS", "0") or 0)
    swa_max_reqs = (
        override_max_reqs
        if override_max_reqs > 0
        else max(max_running * 2 + 16, 128)
    )
    swa_total_slots = swa_max_reqs * _HY4_FLASH_SWA_RING_SIZE + self.page_size
    dsa_set = frozenset(_HY4_FLASH_DSA_LAYERS)
    with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
        with (
            torch.cuda.use_mem_pool(self.custom_mem_pool)
            if self.custom_mem_pool
            else nullcontext()
        ):
            self.kv_buffer = [
                torch.zeros(
                    (
                        (self.size + self.page_size)
                        if layer_id in dsa_set
                        else swa_total_slots,
                        1,
                        self.kv_cache_dim,
                    ),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                for layer_id in range(self.layer_num)
            ]
    self._hcu_m1_swa_ring = True
    self._hcu_m1_swa_ring_size = _HY4_FLASH_SWA_RING_SIZE
    self._hcu_m1_swa_base = self.page_size
    self._hcu_m1_swa_max_reqs = swa_max_reqs
    self._hcu_m1_dsa_layers = _HY4_FLASH_DSA_LAYERS
    self._hcu_m1_swa_layers = frozenset(_HY4_FLASH_SWA_LAYERS)
    self._hcu_m1_swa_layer_tuple = _HY4_FLASH_SWA_LAYERS
    self._hcu_m1_first_swa_layer = min(_HY4_FLASH_SWA_LAYERS)
    self._hcu_dsa_data_ptrs = torch.tensor(
        [self.kv_buffer[l].data_ptr() for l in _HY4_FLASH_DSA_LAYERS],
        dtype=torch.uint64,
        device=self.device,
    )
    self._hcu_dsa_data_strides = torch.full_like(
        self._hcu_dsa_data_ptrs, self.kv_cache_dim * self.store_dtype.itemsize
    )
    self._hcu_swa_data_ptrs = torch.tensor(
        [self.kv_buffer[l].data_ptr() for l in _HY4_FLASH_SWA_LAYERS],
        dtype=torch.uint64,
        device=self.device,
    )
    return None


def around_transfer_values_on_device(original, self, dst_indices, src_indices):
    if not getattr(self, "_hcu_m1_swa_ring", False):
        return original(self, dst_indices, src_indices)
    if src_indices.numel() == 0:
        return None
    from sglang.kernels.ops.kvcache.cache_move import copy_all_layer_kv_cache_func

    config = {
        "bytes_per_tile": 128,
        "byte_tiles": (self.bytes_per_token + 127) // 128,
        "num_warps": 4,
    }
    for start in range(0, src_indices.numel(), 256):
        src = src_indices[start : start + 256].contiguous()
        dst = dst_indices[start : start + 256].contiguous()
        copy_all_layer_kv_cache_func(
            self._hcu_dsa_data_ptrs,
            self._hcu_dsa_data_strides,
            dst,
            src,
            src.numel(),
            1 << (src.numel() - 1).bit_length(),
            config,
        )
    return None


def _ensure_host_m1_ptr_tables(host_pool, device_pool):
    import torch

    if getattr(host_pool, "_hcu_m1_ptrs_ready", False):
        return
    dsa_idx = torch.tensor(
        device_pool._hcu_m1_dsa_layers, dtype=torch.long, device=host_pool.data_ptrs.device
    )
    swa_idx = torch.tensor(
        device_pool._hcu_m1_swa_layer_tuple, dtype=torch.long, device=host_pool.data_ptrs.device
    )
    host_pool._hcu_dsa_host_ptrs = host_pool.data_ptrs.index_select(0, dsa_idx).contiguous()
    host_pool._hcu_swa_host_ptrs = host_pool.data_ptrs.index_select(0, swa_idx).contiguous()
    host_pool._hcu_dsa_dev_ptrs = device_pool._hcu_dsa_data_ptrs
    host_pool._hcu_swa_dev_ptrs = device_pool._hcu_swa_data_ptrs
    host_pool._hcu_m1_ptrs_ready = True


def _ordered_backup(host, device_pool, host_locs, device_locs, io_backend):
    """Issue contiguous batches of layer pointers on the existing backup stream.

    DFLY reads the five target layers first. Keep a single final release event
    for the request's pages, including the last SWA group.
    """
    if (io_backend != "kernel" or host.layout != "layer_first"
            or getattr(device_pool,"_hcu_m1_swa_ring",False)
            or getattr(host,"_is_dummy",False) or getattr(host,"dcp_size",1) != 1
            or getattr(device_pool,"layer_num",0) != 42
            or getattr(host,"mtp_draft_device_pools",None)
            or host._is_device_layer_sharded(device_pool)
            or host.data_ptrs.numel()!=42 or host.device_data_ptrs.numel()!=42
            or not host_locs.numel()):
        return False
    import torch
    from sglang.srt.mem_cache.pool_host.mla import (
        jit_transfer_hicache_all_layer_mla, transfer_kv_all_layer_mla,
    )
    # Retain the pointer tables across graph replays. Each layer occurs once.
    key = (host.data_ptrs.data_ptr(),host.device_data_ptrs.data_ptr())
    if getattr(host,"_hcu_ordered_key",None)!=key:
        groups = (_HY4_FLASH_DSA_LAYERS[7:], _HY4_FLASH_DSA_LAYERS[:7],
                  _HY4_FLASH_SWA_LAYERS)
        assert sorted(sum(groups,())) == list(range(42))
        tables = []
        for g in groups:
            idx = torch.tensor(g,dtype=torch.long,device=host.data_ptrs.device)
            tables.append((host.data_ptrs.index_select(0,idx),
                           host.device_data_ptrs.index_select(0,idx)))
        host._hcu_ordered_tables = tables
        host._hcu_ordered_key = key
        print("[HiSparse D2H] ordered 5/7/30 layer groups",flush=True)
    for dst,src in host._hcu_ordered_tables:
        if host.can_use_jit:
            jit_transfer_hicache_all_layer_mla(
                page_size=host.page_size,ptr_dst=dst,indices_dst=host_locs,
                ptr_src=src,indices_src=device_locs,
                cache_dst_stride_bytes=host.token_stride_size,
                cache_src_stride_bytes=host.device_row_stride_bytes,
                element_size=host.kv_cache_dim*host.dtype.itemsize)
        else:
            host._require_packed_device_rows("transfer_kv_all_layer_mla")
            transfer_kv_all_layer_mla(src_layers=src,dst_layers=dst,
                src_indices=device_locs,dst_indices=host_locs,
                item_size=host.token_stride_size,num_layers=src.numel(),num_warps_per_block=4)
    return True


def around_host_backup_all_layer(
    original, self, device_pool, host_indices, device_indices, io_backend
):
    if (os.getenv("HCU_HISPARSE_LAYERWISE")=="1"
            and _ordered_backup(self,device_pool,host_indices,device_indices,io_backend)):
        return None
    if not (
        getattr(device_pool, "_hcu_m1_swa_ring", False)
        and io_backend == "kernel"
        and self.layout == "layer_first"
    ):
        return original(self, device_pool, host_indices, device_indices, io_backend)
    if host_indices is None or device_indices is None or host_indices.numel() == 0:
        return None
    from sglang.srt.mem_cache.pool_host.mla import (
        jit_transfer_hicache_all_layer_mla,
        maybe_dcp_kernel_indices,
        transfer_kv_all_layer_mla,
    )

    _ensure_host_m1_ptr_tables(self, device_pool)
    host_indices = maybe_dcp_kernel_indices(host_indices, self.dcp_size, self.dcp_rank)
    device_indices = maybe_dcp_kernel_indices(device_indices, self.dcp_size, self.dcp_rank)
    if self.can_use_jit:
        jit_transfer_hicache_all_layer_mla(
            page_size=self.page_size,
            ptr_dst=self._hcu_dsa_host_ptrs,
            indices_dst=host_indices,
            ptr_src=self._hcu_dsa_dev_ptrs,
            indices_src=device_indices,
            cache_dst_stride_bytes=self.token_stride_size,
            cache_src_stride_bytes=self.device_row_stride_bytes,
            element_size=self.kv_cache_dim * self.dtype.itemsize,
        )
    else:
        transfer_kv_all_layer_mla(
            src_layers=self._hcu_dsa_dev_ptrs,
            dst_layers=self._hcu_dsa_host_ptrs,
            src_indices=device_indices,
            dst_indices=host_indices,
            item_size=self.token_stride_size,
            num_layers=len(device_pool._hcu_m1_dsa_layers),
            num_warps_per_block=4,
        )
    return None


def _m1_preload_swa_tail(coordinator, req):
    import torch
    from sglang.srt.mem_cache.pool_host.mla import (
        jit_transfer_hicache_all_layer_mla,
        transfer_kv_all_layer_mla,
    )

    device_pool = coordinator.mem_pool_device
    host_pool = coordinator.mem_pool_host
    if not getattr(device_pool, "_hcu_m1_swa_ring", False):
        return
    alloc_n = coordinator.host_token_len(req.kv.kv_allocated_len)
    orig_n = len(getattr(req, "origin_input_ids", ()) or ())
    n = min(alloc_n, orig_n) if orig_n > 0 else alloc_n
    if n <= 0:
        return
    rid = int(req.kv.req_pool_idx)
    if rid >= device_pool._hcu_m1_swa_max_reqs:
        raise RuntimeError(
            f"M1 SWA ring rid={rid} >= swa_max_reqs={device_pool._hcu_m1_swa_max_reqs}; "
            "raise HCU_M1_SWA_MAX_REQS."
        )
    tail = min(n, 512)
    start = n - tail
    ring_size = device_pool._hcu_m1_swa_ring_size
    swa_base = device_pool._hcu_m1_swa_base
    host_locs = coordinator.req_to_host_pool[rid, start:n].to(
        dtype=torch.int64, device=coordinator.device
    ).contiguous()
    pos = torch.arange(start, n, dtype=torch.int64, device=coordinator.device)
    dst_locs = (swa_base + rid * ring_size + (pos % ring_size)).contiguous()
    _ensure_host_m1_ptr_tables(host_pool, device_pool)
    quota = int(os.getenv("HCU_M1_PRELOAD_BLOCK_QUOTA", "32"))
    if getattr(host_pool, "can_use_jit", False) and host_pool.layout == "layer_first":
        jit_transfer_hicache_all_layer_mla(
            page_size=1,
            ptr_dst=host_pool._hcu_swa_dev_ptrs,
            indices_dst=dst_locs,
            ptr_src=host_pool._hcu_swa_host_ptrs,
            indices_src=host_locs,
            cache_dst_stride_bytes=host_pool.device_row_stride_bytes,
            cache_src_stride_bytes=host_pool.token_stride_size,
            element_size=host_pool.kv_cache_dim * host_pool.dtype.itemsize,
            block_quota=quota,
        )
    else:
        transfer_kv_all_layer_mla(
            src_layers=host_pool._hcu_swa_host_ptrs,
            dst_layers=host_pool._hcu_swa_dev_ptrs,
            src_indices=host_locs,
            dst_indices=dst_locs,
            item_size=host_pool.token_stride_size,
            num_layers=len(device_pool._hcu_m1_swa_layer_tuple),
            num_warps_per_block=4,
        )
    cnt = getattr(device_pool, "_hcu_m1_preload_log_cnt", 0)
    if cnt < 3:
        device_pool._hcu_m1_preload_log_cnt = cnt + 1
        print(
            f"[M1 SWA preload] rid={rid} orig_n={orig_n} alloc_n={alloc_n} n={n} "
            f"tail={tail} quota={quota} host_dtype={coordinator.req_to_host_pool.dtype}",
            flush=True,
        )


def around_preload_to_device_buffer(original, self, req):
    if not getattr(self.mem_pool_device, "_hcu_m1_swa_ring", False):
        return original(self, req)
    n = self.host_token_len(req.kv.kv_allocated_len)
    if n <= 0:
        return None
    host_indices = self.req_to_host_pool[req.kv.req_pool_idx, :n]
    device_locs = self.req_to_device_buffer[req.kv.req_pool_idx, :n]
    for layer_id in self.mem_pool_device._hcu_m1_dsa_layers:
        self.mem_pool_host.load_to_device_per_layer(
            self.mem_pool_device,
            host_indices,
            device_locs,
            layer_id,
            io_backend="kernel",
        )
    return None


def _warm_prefill_hints(coordinator, req):
    import torch
    from sglang.kernels.ops.kvcache.hisparse import load_cache_to_device_buffer_spec_mla
    hints = getattr(req, "_hcu_prefill_hints", None)
    if hints is None:
        return
    req._hcu_prefill_hints = None
    swap = coordinator.spec_swap
    n = len(req.origin_input_ids)
    if (not swap.enabled or n <= coordinator.device_buffer_size
            or n > coordinator.host_token_len(req.kv.kv_allocated_len)
            or hints.shape != (5,2048) or getattr(req,"retracted_stain",False)
            or getattr(swap,"_hcu_m2_shared_scratch",False)):
        return
    rid = torch.tensor([req.kv.req_pool_idx],device=coordinator.device,dtype=torch.int64)
    lens = torch.tensor([n],device=coordinator.device,dtype=torch.int32)
    hints = hints.to(coordinator.device,dtype=torch.int32,non_blocking=True)
    # Only access this request's RDMA-complete Host pages. No physical slot
    # indices cross the network. Serialize with admission and row reclamation.
    for i,lid in enumerate((25,29,33,37,41)):
        load_cache_to_device_buffer_spec_mla(
            top_k_tokens=hints[i].view(1,1,2048),
            device_buffer_tokens=coordinator.req_device_buffer_tokens[lid],
            host_cache_locs=coordinator.req_to_host_pool,
            device_buffer_locs=coordinator.req_device_buffer_token_locs[lid],
            host_cache=coordinator.mem_pool_host.kv_buffer[lid],
            device_buffer=coordinator.mem_pool_device.kv_buffer[lid],
            top_k_device_locs=swap.single_step_device_locs[:1],
            req_pool_indices=rid,seq_lens=lens,state=swap.states[lid],
            num_real_reqs=swap._hcu_one)
    if not getattr(swap,"_hcu_hint_logged",False):
        print("[HiSparse M4] preloaded five logical Prefill TopK rows",flush=True)
        swap._hcu_hint_logged=True


def around_admit_request_direct(original, self, req):
    res = original(self, req)
    if getattr(self.mem_pool_device, "_hcu_m1_swa_ring", False):
        _m1_preload_swa_tail(self, req)
    if os.getenv("HCU_HISPARSE_PREFILL_HINTS")=="1" and hy4_flash_enabled():
        _warm_prefill_hints(self, req)
    return res


def around_reset_victim(original, self, req_pool_idx):
    result = original(self, req_pool_idx)
    if hasattr(self,"_pool41"):
        self._pool41.reset(req_pool_idx)
    if getattr(self,"_history_rows",None):
        self._hcu_generation[req_pool_idx].add_(1)
        n = self._hcu_generation.numel()
        self._history_workspace[0,req_pool_idx:4*n:n].zero_()
        self._history_workspace[req_pool_idx+1].fill_(-1)
    if getattr(self,"_kv_report",False):
        self._scratch_state[req_pool_idx+1,10*14336:10*14336+6].zero_()
        if self._history_rows:
            self._history_workspace[req_pool_idx+1,10*14336:10*14336+6].zero_()
    pool = getattr(self, "_hcu_l2", None)
    if pool is not None:
        slots = (pool.shape[1]-64)//166
        pool[req_pool_idx, :64+2*slots].zero_()
    return result


def around_spec_allocate_scratch(original, self, req_pool_idx):
    if getattr(self, "_hcu_m2_shared_scratch", False):
        return None
    return original(self, req_pool_idx)


def around_spec_free_unrotated_scratch(original, self, req_pool_idx):
    if getattr(self, "_hcu_m2_shared_scratch", False):
        return None
    return original(self, req_pool_idx)


def around_spec_clear_scratch(original, self, req_pool_idx):
    if hasattr(self,"_pool41"):
        self._pool41.release(req_pool_idx)
    # Normal completion releases the rotated union then calls clear_scratch.
    # free_unrotated_scratch only handles aborts before buffer allocation.
    if getattr(self,"_kv_report",False):
        import torch
        tail = slice(10*14336,10*14336+6)
        ctr = self._scratch_state[req_pool_idx+1,tail]
        if self._history_rows:
            ctr = torch.cat((ctr,self._history_workspace[req_pool_idx+1,tail][:3]))
        print(f"[HiSparse KV] single_verify_history={ctr.tolist()}",flush=True)
    pool = getattr(self, "_hcu_l2", None)
    if pool is not None and os.getenv("HCU_HISPARSE_L2_REPORT")=="1":
        counts=pool[req_pool_idx,:64].tolist()
        if counts[0]:
            print(f"[HiSparse L2] calls={counts[0]} misses={counts[1]} hits={counts[2]} "
                  f"inserts={counts[3]} quotas={counts[16:28]} layer_misses={counts[40:52]} "
                  f"layer_hits={counts[52:]}",flush=True)
    if getattr(self, "_hcu_m2_shared_scratch", False):
        return None
    return original(self, req_pool_idx)


def around_spec_extend_owned_locs(original, self, req_pool_idx, owned_locs):
    if getattr(self, "_hcu_m2_shared_scratch", False):
        return owned_locs
    return original(self, req_pool_idx, owned_locs)


def _step_record(original, self, batch, result):
    ret = original(self, batch, result)
    if (batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify()) and batch.reqs:
        # Host data only. Keep the true completed lengths to remove EOS,
        # speculative rejections and request turnover from steady windows.
        trace = getattr(self,"_hcu_step_file",None)
        if trace is None:
            prefix = os.environ["HCU_HISPARSE_STEP_TRACE"]
            import torch
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else torch.cuda.current_device()
            trace = open(f"{prefix}.{rank}.{os.getpid()}.tsv","x",buffering=1)
            self._hcu_step_file = trace
        progress = ",".join(f"{id(q)}:{len(q.output_ids)}" for q in batch.reqs)
        trace.write(f"{batch.forward_iter}\t{batch.launch_ts:.8f}\t{int(bool(batch.after_idle_gap))}\t{int(bool(getattr(result,'can_run_cuda_graph',False)))}\t{progress}\n")
    return ret


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    if os.getenv("HCU_HISPARSE_STEP_TRACE"):
        HookRegistry.register("sglang.srt.managers.scheduler.Scheduler._record_step_counters",
                              _step_record,HookType.AROUND)

    for target, hook in (
        (
            "sglang.srt.arg_groups.model_hook._dsa_split_backend_resolution",
            around_backend_resolution,
        ),
        (
            "sglang.srt.arg_groups.hisparse_hook.validate_hisparse_dsa_backend",
            around_validate_backend,
        ),
        (
            "sglang.kernels.ops.kvcache.hisparse._jit_sparse_module",
            around_sparse_module,
        ),
        (
            "sglang.kernels.ops.kvcache.hisparse._jit_copy_planned_module",
            around_copy_module,
        ),
        (
            "sglang.kernels.ops.kvcache.hisparse._jit_spec_module",
            around_spec_module,
        ),
        (
            "sglang.kernels.ops.kvcache.hisparse.load_cache_to_device_buffer_spec_mla",
            around_load_cache_to_device_buffer_spec_mla,
        ),
        (
            "sglang.srt.arg_groups.hisparse_hook.validate_hisparse_feature_combos",
            around_validate_feature_combos,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.__init__",
            around_spec_swap_manager_init,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.prepare_verify",
            around_spec_prepare_verify,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager._backup_device_locs_to_host",
            around_spec_backup_device_locs_to_host,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.commit_accept_tokens",
            around_spec_commit_accept_tokens,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.swap_in",
            around_spec_swap_in,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseCoordinator._run_swap_in_kernel",
            around_run_swap_in_kernel,
        ),
        (
            "sglang.srt.mem_cache.hisparse_memory_pool.HiSparseDSATokenToKVPool.translate_loc_to_hisparse_device",
            around_translate_loc_to_hisparse_device,
        ),
        (
            "sglang.srt.managers.overlap_utils.FutureMap.make_staged_spec_input",
            around_make_staged_spec_input,
        ),
        (
            "sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._create_buffers",
            around_mla_create_buffers,
        ),
        (
            "sglang.srt.mem_cache.hisparse_memory_pool.HiSparseDSATokenToKVPool.register_mapping",
            around_hisparse_register_mapping,
        ),
        (
            "sglang.srt.mem_cache.hisparse_memory_pool.HiSparseDSATokenToKVPool.set_mla_kv_buffer",
            around_hisparse_set_mla_kv_buffer,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseCoordinator.map_last_loc_to_buffer",
            around_map_last_loc_to_buffer,
        ),
        (
            "sglang.srt.mem_cache.hisparse_memory_pool.HiSparseDSATokenToKVPool.transfer_values_on_device",
            around_transfer_values_on_device,
        ),
        (
            "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost.backup_from_device_all_layer",
            around_host_backup_all_layer,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseCoordinator._preload_to_device_buffer",
            around_preload_to_device_buffer,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseCoordinator.admit_request_direct",
            around_admit_request_direct,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.reset",
            around_reset_victim,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.invalidate_cache",
            around_reset_victim,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.allocate_scratch",
            around_spec_allocate_scratch,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.free_unrotated_scratch",
            around_spec_free_unrotated_scratch,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.clear_scratch",
            around_spec_clear_scratch,
        ),
        (
            "sglang.srt.managers.hisparse_coordinator.HiSparseSpecSwapManager.extend_owned_locs",
            around_spec_extend_owned_locs,
        ),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_prepare",
        after_capture_prepare,
        HookType.AFTER,
    )
