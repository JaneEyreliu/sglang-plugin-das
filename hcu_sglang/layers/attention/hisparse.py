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
def _spec_module(cache_args, reuse=False):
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
    name = "hcu_hisparse_spec"
    overlap = reuse and os.getenv("HCU_HISPARSE_IO_OVERLAP") == "1"
    if overlap:
        flags.append("-DHCU_HISPARSE_IO_OVERLAP")
        name += "_overlap_v2"
    elif flags:
        name += "_reuse" if reuse else "_vector"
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
    if getattr(state.cache_policy, "_hcu_reuse", False) and num_steps == 7:
        module = _spec_module(args, reuse=True)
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
    if os.getenv("HCU_HISPARSE_IO_OVERLAP") == "1" and os.getenv("HCU_HISPARSE_REUSE") == "1":
        metadata_width = max(metadata_width, 8 * workspace_capacity)
    self._scratch_state = torch.full(
        (max_num_req_slots + 1, metadata_width),
        -1,
        dtype=torch.int32,
        device=coordinator.device,
    )
    self._scratch_state[0].zero_()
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
    if (
        os.getenv("HCU_HISPARSE_REUSE") == "1"
        and layer_num == 42
        and coordinator.device_buffer_size == 4096
        and coordinator.top_k == 2048
        and num_draft_tokens == 7
    ):
        for layer_id in (17, 25, 29, 33):
            self.states[layer_id].cache_policy._hcu_reuse = True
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


def around_spec_swap_in(
    original,
    self,
    req_pool_indices,
    compressed_seq_lens,
    top_k_result,
    layer_id,
    **plan,
):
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
        state=self.states[layer_id],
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


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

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
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_prepare",
        after_capture_prepare,
        HookType.AFTER,
    )
