from __future__ import annotations

import os
from typing import Optional
import torch
from sglang.srt.runtime_context import get_parallel, get_exec, get_disagg


def initialize_vp(self):
    if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
        return
    from hcu_sglang.speculative_vp.config import vp_size as configured_size
    draft_size = configured_size()
    target_vp_size = int(os.environ.get("SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE", "1"))
    if target_vp_size not in (1, 4, 8, 16):
        raise ValueError("SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE must be 1, 4, 8 or 16")
    if (draft_size > 1 or target_vp_size > 1) and get_exec().features.enable_memory_saver:
        raise ValueError("DSPARK LM-head VP does not support memory saver")
    vp_size = draft_size
    # Allocate projection buffers once, after request-pool sizing and before
    # graph capture. A standalone VP keeps the other head's full weight.
    if vp_size == 1 and target_vp_size == 1:
        return
    if not self._draft_is_moe or not hasattr(self.draft_model, "enable_draft_lm_head_vp"):
        raise ValueError("DSPARK LM-head VP currently requires a DeepSeek-V4 draft.")
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from .dspark_projection import (
        DSparkLMHeadVocabParallel,
        channelwise_lm_head_scale,
    )

    parallel = get_parallel()
    target_model = self.target_worker.model_runner.model
    target_logits = target_model.logits_processor
    head = target_model.lm_head
    head_scale = channelwise_lm_head_scale(head)
    both_vp = vp_size > 1 and target_vp_size > 1
    if target_vp_size > 1:
        if (
            self._is_pd_prefill
            or get_disagg().disaggregation_mode not in ("decode", "null")
            or parallel.pp_size != 1
            or parallel.attn_cp_size != 1
            or not parallel.enable_dp_lm_head
            or (both_vp and target_vp_size != vp_size)
        ):
            raise ValueError(
                "Target VP requires PD decode or standalone, PP1/CP1, DP LM-head, and matching sizes when both heads use VP."
            )
        if (
            int(head.tp_size) != 1
            or target_logits.use_fp32_lm_head
            or hasattr(head, "set_lora")
            or (
                head_scale is None
                and should_apply_lm_head_quant_method(head, head.quant_method)
            )
        ):
            raise ValueError(
                "Target VP requires an unquantized, channelwise-FP8 or INT8 replicated "
                "LM-head without LoRA or FP32-head mode."
            )
    if both_vp:
        if self.draft_model.lm_head.weight is not head.weight:
            raise ValueError("Compact target+draft VP requires a shared LM-head weight.")
        storage = head.weight.untyped_storage().data_ptr()
        for embed in (
            getattr(target_model.model, "embed_tokens", None),
            getattr(self.draft_model, "embed_tokens", None),
        ):
            weight = getattr(embed, "weight", None)
            if (
                weight is not None
                and weight.device == head.weight.device
                and weight.untyped_storage().data_ptr() == storage
            ):
                raise ValueError("Full-head release cannot discard tied input embeddings.")
    if vp_size > 1 and getattr(self.draft_model, "draft_lm_head_vp", None) is None:
        max_bs = max(
            self.draft_model_runner.req_to_token_pool.size,
            max(get_exec().graph.cuda_graph_config.decode.bs or [1]),
        )
        self.draft_model.enable_draft_lm_head_vp(
            vp_size=vp_size,
            max_rows_per_rank=max_bs * self.gamma,
            local_world_size=parallel.tp_size // parallel.nnodes,
            activation_dtype=self.draft_model_runner.dtype,
        )
    if target_vp_size > 1 and getattr(target_logits, "target_lm_head_vp", None) is None:
        max_bs = max(
            self.target_worker.model_runner.req_to_token_pool.size,
            max(get_exec().graph.cuda_graph_config.decode.bs or [1]),
        )
        draft_vp = getattr(self.draft_model, "draft_lm_head_vp", None)
        target_logits.target_lm_head_vp = DSparkLMHeadVocabParallel(
            full_weight=head.weight,
            vocab_size=int(head.org_vocab_size),
            vp_size=target_vp_size,
            max_rows_per_rank=max_bs * self.verify_num_draft_tokens,
            local_world_size=parallel.tp_size // parallel.nnodes,
            weight_shard_t=draft_vp.weight_shard_t if both_vp else None,
            workspace=draft_vp if both_vp else None,
            weight_scale=head_scale,
            activation_dtype=self.target_worker.model_runner.dtype,
        )
        if both_vp:
            if getattr(draft_vp, "is_channelwise_int8", False):
                from hcu_sglang.layers.quantization.dsv41_int8_service import release_weight_cache

                release_weight_cache(head.weight)
            # Both paths now use the same GPU shard. Release the complete
            # weight without a CPU backup; keep only interface metadata.
            metadata_weight = torch.nn.Parameter(
                torch.empty(head.weight.shape, dtype=head.weight.dtype, device="meta"),
                requires_grad=head.weight.requires_grad,
            )
            head.weight = metadata_weight
            self.draft_model.lm_head.weight = metadata_weight
            if draft_vp.device.type == "cuda":
                with torch.cuda.device(draft_vp.device):
                    torch.cuda.empty_cache()
    DSparkLMHeadVocabParallel.guard_online_weight_updates(target_model, self.draft_model)


def enable_draft_lm_head_vp(
    self,
    *,
    vp_size: int,
    max_rows_per_rank: int,
    local_world_size: int,
    activation_dtype: Optional[torch.dtype] = None,
) -> None:
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from .dspark_projection import (
        DSparkLMHeadVocabParallel,
        channelwise_lm_head_scale,
    )

    if self._use_fp32_lm_head:
        raise ValueError(
            "DSPARK draft LM-head VP cannot be combined with "
            "SGLANG_DSPARK_FP32_LM_HEAD."
        )
    if self.lm_head is None or int(self.lm_head.tp_size) != 1:
        raise ValueError("DSPARK draft VP requires a replicated DP LM-head.")
    head_scale = channelwise_lm_head_scale(self.lm_head)
    if head_scale is None and should_apply_lm_head_quant_method(
        self.lm_head, self.lm_head.quant_method
    ):
        raise ValueError(
            "DSPARK draft VP supports unquantized, channelwise-FP8 or channelwise-INT8 LM-heads."
        )
    self.draft_lm_head_vp = DSparkLMHeadVocabParallel(
        full_weight=self.lm_head.weight,
        vocab_size=int(self.lm_head.org_vocab_size),
        vp_size=vp_size,
        max_rows_per_rank=max_rows_per_rank,
        local_world_size=local_world_size,
        weight_scale=head_scale,
        activation_dtype=activation_dtype,
    )
    self.draft_lm_head_vp.guard_online_weight_updates(self, self.lm_head)


def around_alloc(original, self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    initialize_vp(self)
    return result


def around_compute_base_logits(original, self, x, *, vp_padded_rows=None):
    helper = getattr(self, "draft_lm_head_vp", None)
    if helper is None:
        return original(self, x)
    projected_rows = getattr(helper, "graph_projected_rows", 0)
    if vp_padded_rows is None and projected_rows and projected_rows == x.shape[0]:
        # The graph hook already projected every VP owner. Reuse its full
        # logits for stochastic proposals; repeating the projection here
        # would add collectives only on the ranks with random requests and
        # deadlock peers.
        helper.graph_projected_rows = 0
        return helper.full_logits[:projected_rows], self.collapse_hc_head(x)
    x_post_hc = self.collapse_hc_head(x)
    return self._logits_from_x_post_hc(x_post_hc, vp_padded_rows=vp_padded_rows), x_post_hc


def around_compute_base_logits_post_hc(original, self, x_post_hc, *, vp_padded_rows=None):
    helper = getattr(self, "draft_lm_head_vp", None)
    if helper is None:
        return original(self, x_post_hc)
    return helper.project_logits(self.stages[-1].norm(x_post_hc), padded_rows=vp_padded_rows)


def around_compute_lm_head(original, self, hidden_states, lm_head, embedding_bias=None, *, out=None):
    helper = getattr(self, "target_lm_head_vp", None)
    if helper is None:
        if out is not None:
            return original(self, hidden_states, lm_head, embedding_bias, out=out)
        return original(self, hidden_states, lm_head, embedding_bias)
    if embedding_bias is not None:
        raise ValueError("DSPARK target VP does not support embedding bias")
    capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
    return helper.project_logits(hidden_states.to(helper.dtype),
        padded_rows=hidden_states.shape[0] if capturing else None)


def before_weight_update(runner, *args, **kwargs):
    reason = getattr(runner.model, "_dspark_vp_weight_update_error", None)
    if reason is not None:
        raise RuntimeError(reason)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
    DeepseekV4ForCausalLMDSpark.enable_draft_lm_head_vp = enable_draft_lm_head_vp
    owner = "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark"
    for name, fn in (("compute_base_logits", around_compute_base_logits),
                     ("_logits_from_x_post_hc", around_compute_base_logits_post_hc)):
        HookRegistry.register(owner + "." + name, fn, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2.alloc_memory_pool",
                          around_alloc, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
                          around_compute_lm_head, HookType.AROUND)
    from . import dspark_sampler
    HookRegistry.register("sglang.srt.speculative.dspark_components.dspark_draft_sampler.DsparkDraftSampler.__call__",
                          dspark_sampler.around_sampler_call, HookType.AROUND)
    from . import dspark_proposer
    proposer = "sglang.srt.speculative.dspark_components.dspark_draft.DraftBlockProposer"
    HookRegistry.register(proposer + "._run_forward",
                          dspark_proposer.after_run_forward, HookType.AFTER)
    HookRegistry.register(proposer + ".run_idle_participation",
                          dspark_proposer.around_run_idle_participation, HookType.AROUND)
    from sglang.srt.model_executor.model_runner import ModelRunner
    for name in ("update_weights_from_disk", "update_weights_from_tensor", "update_weights_from_distributed", "update_weights_from_ipc"):
        if hasattr(ModelRunner, name):
            HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner." + name,
                                  before_weight_update, HookType.BEFORE)
