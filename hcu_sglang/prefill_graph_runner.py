# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

from typing import Any, Dict, List, Optional, Union
from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as N
# The eligibility test lives in layers.cp.bcg on every supported release
# (v0.5.22 exposes it in the runner module as well, under the alias
# should_enable_cp_bcg_capture; v0.5.23 and v1.0.0 dropped that alias).
from sglang.srt.layers.cp.bcg import supports_prefill_cp_bcg
from sglang.srt.environ import envs
from hcu_sglang.utils.detection import is_hcu

_NATIVE = [N.PrefillCudaGraphRunner]


class PrefillCudaGraphRunner(_NATIVE[0]):
    _backend_vote_prefill_cuda_graph = None

    def __init__(self, model_runner: ModelRunner):
        if N.get_schedule().enable_mixed_chunk:
            backend = N.get_exec().graph.cuda_graph_config.prefill.backend
            assert backend in (N.Backend.BREAKABLE, N.Backend.FULL), (
                "Mixed chunk prefill requires a padded prefill CUDA graph "
                f"backend; got '{backend}'."
            )
        super(_NATIVE[0], self).__init__(model_runner)
        self.dllm_attention = model_runner.attn_backend.dllm_attention
        self._backend_can_run_prefill_cuda_graph = (
            self.dllm_attention.can_run_prefill_cuda_graph
            if self.dllm_attention is not None
            else getattr(model_runner.attn_backend, "can_run_prefill_cuda_graph", None)
        )
        self._backend_vote_prefill_cuda_graph = getattr(
            model_runner.attn_backend, "vote_prefill_cuda_graph", None
        )
        prefill_attn_backend = getattr(
            model_runner.attn_backend, "prefill_backend", model_runner.attn_backend
        )
        self._fa4_prefill = getattr(
            prefill_attn_backend, "fa_impl_ver", None
        ) == 4 or getattr(prefill_attn_backend, "fa3_upgrades_to_fa4", False)
        # --- model flags ----------------------------------------------
        self.quant_config = getattr(model_runner.model, "quant_config", None)
        self.is_multimodal = model_runner.model_config.is_multimodal
        self.is_dsv41_model = (
            model_runner.model_config.hf_config.model_type == "deepseek_v41"
        )
        self.enable_lora = model_runner.lora_manager is not None
        # Classification/reward forwards branch on return_pooled_hidden_states;
        # capture must use the same flag value as replay for those models.
        self.capture_return_pooled_hidden_states = not model_runner.is_generation

        # --- prefill graph config -------------------------------------
        prefill_config = N.get_exec().graph.cuda_graph_config.prefill
        self.prefill_backend_name = prefill_config.backend
        qwen_bcg = self.prefill_backend_name == N.Backend.BREAKABLE and N.is_qwen4_exp(
            model_runner.model_config.hf_config
        )
        self._qwen_bcg_hc_sidechannel = qwen_bcg and not model_runner.is_draft_worker
        self._qwen_bcg_mtp_draft = qwen_bcg and model_runner.is_draft_worker
        self.prefer_eager_mixed_prefill = (
            self.prefill_backend_name == N.Backend.BREAKABLE
            and N.get_parallel().attn_dp_enabled
            and getattr(
                model_runner.attn_backend,
                "prefer_eager_mixed_prefill_under_dp_attention",
                False,
            )
        )
        # bs in prefill carries the captured shape (token count for
        # tc_piecewise) — one shape knob per phase.
        capture_tokens = prefill_config.bs
        assert capture_tokens is not None, "cuda_graph_config[prefill].bs is not set"
        self.capture_num_tokens = N.get_prefill_num_tokens_to_capture(capture_tokens)
        assert self.capture_num_tokens, "cuda_graph_config[prefill].bs is empty"

        # --- runner bounds --------------------------------------------
        self.max_num_tokens = max(self.capture_num_tokens)
        self.max_bs = model_runner.req_to_token_pool.size
        self.max_context_size = prefill_config.max_context_size
        self.max_seq_len = prefill_config.max_seq_len
        if self.max_seq_len is None:
            self.max_seq_len = (
                getattr(model_runner.attn_backend, "prefill_cuda_graph_default_max_seq_len", None)
            )
            if self.max_seq_len is not None:
                N.logger.info(
                    "Prefill CUDA graph replays contexts up to %d tokens, the "
                    "attention backend's default; longer contexts run eager prefill.",
                    self.max_seq_len,
                )
        self._validate_max_context_capacity(
            max_context_size=self.max_context_size,
            table_width=model_runner.req_to_token_pool.req_to_token.shape[1],
        )
        if (
            self.prefill_backend_name == N.Backend.TC_PIECEWISE
            and self.max_context_size is not None
        ):
            # TODO(SYChen123): Plumb max_seq_len_override through TcPiecewise
            # metadata preparation before enabling the fixed context limit here.
            self._ignore_max_context_size("tc_piecewise prefill CUDA graph")

        # --- capture modes --------------------------------------------
        self.capture_forward_mode = N.ForwardMode.EXTEND
        # Hidden-state capture mode cases:
        # - Breakable EAGLE draft: LAST.
        # - EAGLE target: FULL.
        # - Return-hidden-states or DFLASH: FULL.
        # - Otherwise: NULL.
        is_eagle = model_runner.spec_algorithm.is_eagle()
        is_breakable_eagle_draft = (
            self.prefill_backend_name == N.Backend.BREAKABLE
            and is_eagle
            and model_runner.is_draft_worker
        )
        # A multimodal target prepares the EAGLE3 draft inputs as a merged
        # embedding sequence, so capture that path instead of baking
        # embed_tokens(input_ids). EAGLE(MTP) drafts are excluded since
        # they handle embeds in their own forward and reject an explicit
        # input_embeds argument.
        self._use_draft_input_embeds = (
            is_breakable_eagle_draft and model_runner.spec_algorithm.is_eagle3()
        )
        if is_breakable_eagle_draft:
            self.capture_hidden_mode = N.CaptureHiddenMode.LAST
        elif (is_eagle and not model_runner.is_draft_worker) or (
            model_runner.spec_algorithm.is_dflash_family()
        ):
            self.capture_hidden_mode = N.CaptureHiddenMode.FULL
        else:
            self.capture_hidden_mode = self.return_hidden_states_mode

        self.mamba_track_enabled = self._is_mamba_track_enabled()

        # --- buffers ---------------------------------------------------
        # `hidden_size` here sizes only the multimodal `input_embeds` buffer,
        # which `general_mm_embed_routine` copies the merged text+media
        # embeddings into. A model whose merge happens above the embedding width
        # (e.g. a residual-stream merge) writes a wider tensor than
        # `config.hidden_size`, so let it declare that width.
        input_embeds_hidden_size = self._input_embeds_hidden_size()
        self.buffers: N.PrefillInputBuffers = N.PrefillInputBuffers.create(
            device=self.device,
            max_bs=self.max_bs,
            max_num_tokens=self.max_num_tokens,
            cache_loc_dtype=self._cache_loc_dtype(),
            is_multimodal=self.is_multimodal,
            hidden_size=input_embeds_hidden_size,
            dtype=self.model_runner.dtype,
            enable_mamba_track=self.mamba_track_enabled,
            enable_input_embeds=(self.is_multimodal or self._use_draft_input_embeds),
            pp_size=self.pp_size,
            is_first_pp_rank=self.model_runner.pp_group.is_first_rank,
            hc_hidden_size=getattr(
                self.model_runner.model_config, "hc_hidden_size", None
            ),
            pp_proxy_topk_size=self.model_runner.get_pp_proxy_topk_size(),
            pp_proxy_residual_num_blocks=(
                self.model_runner.get_pp_proxy_residual_num_blocks()
            ),
            pp_proxy_dspark_hidden_size=(
                self.model_runner.get_pp_proxy_dspark_hidden_size()
            ),
        )
        self.buffers.share_buffers()
        # Token-axis FB-shared slot registry adopting PrefillInputBuffers
        # storage; same physical tensors, stable data_ptr for capture vs replay.
        self.buffer_registry: N.CudaGraphBufferRegistry = N.build_prefill_registry(
            device=self.device,
            max_bs=self.max_bs,
            max_num_token=self.max_num_tokens,
            cache_loc_dtype=self._cache_loc_dtype(),
            is_multimodal=self.is_multimodal,
            hidden_size=input_embeds_hidden_size,
            embed_dtype=self.model_runner.dtype,
            enable_mamba_track=self.mamba_track_enabled,
            # FullCG always pads to a capture bucket. Models that mask padded
            # hidden rows need the live boundary even without expert parallelism.
            enable_num_token_non_padded=(
                N.enable_num_token_non_padded()
                or self.prefill_backend_name == N.Backend.FULL
            ),
            require_gathered_buffer=N.require_gathered_buffer(),
            enable_prefill_cp=(N.is_dsa_enable_prefill_cp() or N.is_mla_cp_enabled()),
            attn_tp_sharded_fn=self.model_runner.attn_tp_sequence_sharded,
            register_input_embeds=(self.is_multimodal or self._use_draft_input_embeds),
            source=self.buffers,
        )

        self.attention_layers = self.model_runner.attention_layers
        self.mha_companion_layers = self.model_runner.mha_companion_layers
        self.has_mha_companion_layers = any(
            layer is not None for layer in self.mha_companion_layers
        )
        self.moe_layers = self.model_runner.moe_layers
        self.moe_fusions = self.model_runner.moe_fusions
        self.dsa_indexers = getattr(self.model_runner, "dsa_indexers", None)

        self.require_mlp_tp_gather = N.require_mlp_tp_gather()
        self.require_attn_tp_gather = N.require_attn_tp_gather()

        # --- backend ---------------------------------------------------
        # TcPiecewise resolves by running a compile pass that calls back into
        # capture_prepare / _run_forward, so these fields must exist first.
        self._prefill_static_buffers: Optional[Dict[str, N.torch.Tensor]] = None
        self.static_draft_hidden_states: Optional[N.torch.Tensor] = None
        self.layer_model = None
        self._capture_req_slots = 1
        # Same rationale: _run_compile_pass runs a dummy _run_forward before
        # resolve_prefill_backend returns, and that forward reads
        # self._is_full_backend. The compile-pass backend is never Full, so
        # default False; the assignment below sets the real value once the
        # backend type is known.
        self._is_full_backend = False
        # Same ordering requirement: capture_prepare reads this.
        self._capture_lora = False
        self.enable_cp_bcg_capture = False
        self.prefill_cp_bcg_input: Optional[N.PrefillCPBCGInput] = None
        # Auto mode may initialize AITER during the TC compile pass; prewarm
        # chip metadata before backend construction and capture.
        N.maybe_pre_warm_aiter_chip_info()
        try:
            self.backend = N.resolve_prefill_backend(self)
        except RuntimeError as e:
            if self.prefill_backend_name != N.Backend.TC_PIECEWISE:
                raise
            raise RuntimeError(
                f"Capture prefill CUDA graph failed: {e}\n"
                f"{N.prefill_failure_msg(self.prefill_backend_name)}"
            ) from e

        self._is_full_backend = N._is_full_graph_backend(self.backend)
        if self._is_full_backend:
            if not isinstance(
                self.backend, N.FullCudaGraphBackend
            ) and N._has_chunked_local_attn(model_runner):
                raise ValueError(
                    "Full prefill XPU graph does not support models with "
                    "attention_chunk_size or use_irope (chunked local attention / iRoPE)"
                )
            max_req = prefill_config.full_prefill_max_req
            assert max_req is not None, "full_prefill_max_req must be resolved"
            self._capture_req_slots = max_req
            if self.dllm_attention is not None:
                self.dllm_attention.init_prefill_graph_state(
                    max_req, self.capture_num_tokens
                )

        # BCG/Full record LoRA kernels, so the metadata they read must live in
        # static buffers refreshed in place per batch; unsupported LoRA
        # configs were already routed to the eager runner.
        self._capture_lora = self.enable_lora and N._is_full_or_bcg_backend(self.backend)
        if self._capture_lora:
            model_runner.lora_manager.init_prefill_cuda_graph_batch_info(
                max_num_tokens=self.max_num_tokens,
                max_num_requests=(
                    self._capture_req_slots
                    if self._is_full_backend
                    else min(self.max_num_tokens, self.max_bs)
                ),
            )
        self._full_cg_seq_lens_cpu = (
            N.torch.zeros((self._capture_req_slots,), dtype=N.torch.int64, device="cpu")
            if self._is_full_backend
            else None
        )
        # This flag controls whether the model dispatches through the distinct
        # chunked-prefix topology; backend capability is validated separately.
        self._capture_chunked_prefix = (
            self._is_full_backend
            and not N.get_schedule().disable_chunked_prefix_cache
            and self.dllm_attention is None
        )
        self._prefix_chunk_len = 0
        self._prefix_chunk_capacity = 0
        self._prefix_max_len = 0
        self._prefix_capture_variants: tuple[int, ...] = ()
        self._prefix_capture_batches: Dict[N.ShapeKey, N.ForwardBatch] = {}
        self._prefix_capture_buffers: Optional[N._ChunkedPrefixCaptureBuffers] = None
        if self._capture_chunked_prefix:
            attn_backend = model_runner.attn_backend
            assert attn_backend.supports_full_cuda_graph_chunked_prefix, (
                f"{type(attn_backend).__name__} does not support chunked-prefix "
                "Full prefill CUDA graphs"
            )
            prefix_config = N.get_exec().graph.cuda_graph_config.prefill
            (
                self._prefix_chunk_len,
                self._prefix_chunk_capacity,
            ) = self._resolve_prefix_chunk_shape(model_runner, self._capture_req_slots)
            self._prefix_max_len = self._max_addressable_prefix_len(model_runner)
            max_real_chunks = N._ceil_div(self._prefix_max_len, self._prefix_chunk_len)
            # Variants are geometric, so n // 2 is the next-smaller variant; keep
            # n only if the smaller variant does not already cover the max prefix.
            self._prefix_capture_variants = tuple(
                n for n in N._CHUNKED_PREFIX_VARIANTS if n // 2 < max_real_chunks
            )
            self._prefix_capture_buffers = self._create_chunked_prefix_buffers()
            N.logger.info(
                "Full prefill CUDA graph cached-prefix chunks: "
                "%d aggregate tokens/chunk (%d/request x %d slots), "
                "variants=%s (%s)",
                self._prefix_chunk_capacity,
                self._prefix_chunk_len,
                self._capture_req_slots,
                self._prefix_capture_variants,
                (
                    "configured"
                    if prefix_config.full_prefill_prefix_chunk_tokens is not None
                    else "auto from chunked_prefill_size"
                ),
            )
        if N._is_full_or_bcg_backend(self.backend):
            with N.torch.device(self.device):
                self._prefill_static_buffers = {
                    name: N.torch.zeros((self.max_bs,), dtype=N.torch.int64)
                    for name in N._PREFILL_STATIC_FIELDS
                }

        server_args = model_runner.server_args
        self._configure_cp_bcg_capture(server_args)
        if self.max_context_size is not None and not (
            model_runner.attn_backend.supports_prefill_cuda_graph_max_context_size
        ):
            raise ValueError(
                "--cuda-graph-prefill-max-context is only supported by attention "
                "backends that implement fixed-context prefill graph metadata; "
                f"got {type(model_runner.attn_backend).__name__}"
            )

        # Static hidden_states buffer giving the captured graph a stable
        # address; load_batch refreshes it from live spec_info at replay.
        # Draft consumes aux-concatenated hidden states from the target
        # (e.g. EAGLE3 stacks 3 target layers), so capture the pre-reduction
        # width when the draft model exposes it.
        if (
            isinstance(self.backend, N.BreakableCudaGraphBackend)
            and model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_eagle()
        ):
            hidden_dim = N.get_draft_input_from_target_hidden_dim(model_runner)
            with N.torch.device(self.device):
                self.static_draft_hidden_states = N.torch.zeros(
                    (self.max_num_tokens, hidden_dim),
                    dtype=model_runner.dtype,
                )

        # Some attention backends (e.g. DSV4) opt into a captured-metadata
        # contract under BCG: capture-time builds a per-bucket metadata
        # object the backend then refreshes in place at replay. We honor
        # the contract only when the backend is Breakable; FullCG and
        # TC_PIECEWISE use the eager init_forward_metadata path.
        if isinstance(self.backend, N.BreakableCudaGraphBackend):
            self.use_captured_attn_metadata = model_runner.attn_backend.use_captured_forward_metadata_for_breakable_cuda_graph
        else:
            self.use_captured_attn_metadata = False
        self._captured_attn_metadata_max_bs = (
            model_runner.attn_backend.prefill_cuda_graph_max_batch_size
            if self.use_captured_attn_metadata
            else None
        )
        self.attn_metadata_buffers: Optional[Dict[N.ShapeKey, object]] = (
            {} if self.use_captured_attn_metadata else None
        )

        # BCG and Full CG capture only the transformer body (layer_model.forward),
        # not the LM head + logits_processor — the eager tail keeps the captured
        # graph bs-invariant so req_slots is not bound by an (req_slots, vocab) buffer.
        if N._is_full_or_bcg_backend(self.backend):
            try:
                self.layer_model = N._resolve_transformer_layer_model(
                    self.model_runner.model
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{type(self.backend).__name__} {exc} This backend is "
                    f"unsupported for this model architecture."
                ) from exc
            params = list(N.inspect.signature(self.layer_model.forward).parameters)
            self._input_embeds_arg_idx = next(
                (
                    params.index(name)
                    for name in ("input_embeds", "inputs_embeds")
                    if name in params
                ),
                None,
            )

        # DCP extend attention reads KV through a gather buffer in attn_dcp_metadata.
        self._dcp_extend_active = N.get_parallel().attn_dcp_size > 1 and hasattr(
            model_runner.model, "prepare_context_parallel_metadata_for_dcp"
        )
        if N.is_gfx95_supported() and N.is_kimi_k31(model_runner.model_config.hf_config):
            self._kimi_k31_rocm_bcg = True
            # Kimi-K3.1's DSA layers never read that gather buffer.
            self._dcp_extend_active = False

        if self._is_full_backend:
            self.model_runner.attn_backend.init_prefill_cuda_graph_state(
                max_num_tokens=self.max_num_tokens,
                max_req_slots=self._capture_req_slots,
            )

        # --- capture --------------------------------------------------
        self.device_module.synchronize()
        N.get_parallel().tp_group.barrier()
        self.capture()

        self.raw_num_tokens = 0
        self.raw_bs = 0

    def _configure_cp_bcg_capture(self, server_args: Any) -> None:
        """Mirror of upstream's CP-breakable-prefill block, per release.

        v0.5.23 and v1.0.0 dropped the runner module's alias
        ``should_enable_cp_bcg_capture``; the eligibility test itself lives in
        ``layers.cp.bcg`` on every supported release. v1.0.0 also creates the
        CP input first and keeps the fixed context limit when that input type
        supports one (dsv4); v0.5.22/v0.5.23 drop the limit before the input
        exists.
        """
        self.enable_cp_bcg_capture = isinstance(
            self.backend, N.BreakableCudaGraphBackend
        ) and supports_prefill_cp_bcg(server_args)
        if not self.enable_cp_bcg_capture:
            return
        keeps_context_limit = hasattr(
            N.PrefillCPBCGInput, "supports_max_context_size"
        )
        if self.max_context_size is not None and not keeps_context_limit:
            # TODO(SYChen123): Preserve max_seq_len_override through CP's padded
            # metadata preparation before enabling the fixed context limit.
            self._ignore_max_context_size("CP breakable prefill CUDA graph")
        self.capture_num_tokens = N.filter_prefill_cp_bcg_capture_num_tokens(
            self.capture_num_tokens, server_args
        )
        self.prefill_cp_bcg_input = N.PrefillCPBCGInput.create(self)
        if (
            keeps_context_limit
            and self.max_context_size is not None
            and not self.prefill_cp_bcg_input.supports_max_context_size
        ):
            self._ignore_max_context_size("CP breakable prefill CUDA graph")
        N.logger.info(
            "Prefill CP breakable CUDA graph enabled: strategy=%s, cp_size=%d, "
            "capture_num_tokens=%s",
            N.get_parallel().cp_strategy,
            N.get_parallel().attn_cp_size,
            self.capture_num_tokens,
        )

    def _execute_body_capture(
        self,
        forward_batch: N.ForwardBatch,
        static_forward_batch: N.ForwardBatch,
        static_num_tokens: int,
        raw_num_tokens: int,
        shape_key: N.ShapeKey,
        **kwargs,
    ):
        # BCG / Full: replay the captured body, run the LM head +
        # logits_processor eagerly.
        full_path = self._is_full_backend

        def replay_layer_forward(*args, **layer_kwargs):
            prepared_ids = layer_kwargs.get("input_ids", args[0] if args else None)
            # TODO: Add general multimodal replay tests before enabling for other models.
            if self.is_dsv41_model and prepared_ids is not None:
                static_forward_batch.input_ids[: prepared_ids.shape[0]].copy_(
                    prepared_ids
                )
            # The captured body graph reads activations from the static
            # input_embeds slot. The outer model.forward (run eagerly)
            # passes the live embeddings into layer_model.forward as the
            # 4th positional arg (or input_embeds kwarg): for multimodal
            # batches these are the composed text+vision embeds, for
            # text-only batches they are get_input_embeddings()(input_ids).
            # Copy them into the slot before replay so the graph sees the
            # current request's embeddings (mirrors main's BCG closure).
            # The Qwen MTP draft passes its HC stream as inputs_embeds;
            # its slot is registered at hidden_size * hc_count width.
            if (
                self.model_runner.pp_group.is_first_rank
                and self.buffer_registry.has_slot("input_embeds")
            ):
                self._fill_input_embeds_slot(args, layer_kwargs, static_num_tokens)
            hs = self.backend.replay(shape_key, static_forward_batch, **kwargs)
            hs = self._restore_qwen_bcg_hc_output(hs)
            return N._slice_output_rows(hs, raw_num_tokens) if full_path else hs

        # Same MegaMoE valid-token refresh the decode graph runner performs.
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if get_moe_a2a_backend().is_megamoe():
            from hcu_sglang.mega_moe_graph import (
                set_mega_moe_cuda_graph_num_tokens,
            )

            set_mega_moe_cuda_graph_num_tokens(raw_num_tokens)

        original_layer_forward = self.layer_model.forward
        self.layer_model.forward = replay_layer_forward
        if full_path:
            # Run the eager tail against the raw user-facing batch so it uses
            # real request metadata instead of padded slots. Its SP verdict came
            # from the unpadded count, though, while the captured body froze one
            # at the padded bucket count; the two can differ, so carry the body's
            # on a private view rather than mutating the caller's batch.
            tail_batch = N.copy.copy(forward_batch)
            tail_batch.attn_tp_sequence_sharded = (
                static_forward_batch.attn_tp_sequence_sharded
            )
        else:
            # BCG has no request-slot padding, so static_forward_batch is
            # already the serving batch and already holds the body's verdict.
            tail_batch = static_forward_batch
        if not full_path:
            # MTP consumes the target model's live multimodal embeddings in its
            # eager wrapper before the captured transformer body is replayed.
            tail_batch.mm_input_embeds = forward_batch.mm_input_embeds
        model_kwargs = kwargs
        if self._use_draft_input_embeds:
            # Draft forwards that accept `input_embeds` (all current EAGLE
            # draft classes) route it into the draft transformer, selecting
            # the same explicit-embedding branch as capture instead of
            # replaying the captured token lookup.
            model_kwargs = {
                **kwargs,
                "input_embeds": static_forward_batch.input_embeds,
            }
        try:
            with self._prefill_forward_context(
                static_forward_batch,
                num_tokens=static_num_tokens,
                raw_num_tokens=raw_num_tokens,
            ):
                return self.model_runner.model.forward(
                    tail_batch.input_ids,
                    tail_batch.positions,
                    tail_batch,
                    **model_kwargs,
                )
        finally:
            self.layer_model.forward = original_layer_forward

    def _trim_logits_output(
        self, output: N.LogitsProcessorOutput
    ) -> N.LogitsProcessorOutput:
        # Preserve mm_input_embeds for speculative decoding.
        mm_input_embeds = None
        if (
            self.model_runner.spec_algorithm.is_speculative()
            and output.mm_input_embeds is not None
        ):
            mm_input_embeds = output.mm_input_embeds[: self.raw_num_tokens]
        logits_rows = self.raw_bs if self._is_full_backend else self.raw_num_tokens
        return N.LogitsProcessorOutput(
            next_token_logits=(
                output.next_token_logits[:logits_rows]
                if output.next_token_logits is not None
                else None
            ),
            hidden_states=(
                output.hidden_states[: self.raw_num_tokens]
                if output.hidden_states is not None
                else None
            ),
            last_hidden_states=(
                output.last_hidden_states[: self.raw_num_tokens]
                if output.last_hidden_states is not None
                else None
            ),
            draft_topk_index=(
                output.draft_topk_index[:logits_rows]
                if output.draft_topk_index is not None
                else None
            ),
            input_token_logprobs=output.input_token_logprobs,
            input_top_logprobs_val=output.input_top_logprobs_val,
            input_top_logprobs_idx=output.input_top_logprobs_idx,
            input_token_ids_logprobs_val=output.input_token_ids_logprobs_val,
            input_token_ids_logprobs_idx=output.input_token_ids_logprobs_idx,
            input_logprobs_copy_done=output.input_logprobs_copy_done,
            customized_info=output.customized_info,
            mm_input_embeds=mm_input_embeds,
            # Bounded SWA replay returns the late layers' tail rows plus the
            # extend indices they came from; the DSpark injector needs both.
            hidden_states_token_indices=output.hidden_states_token_indices,
        )

    def can_replay_locally(self, **kwargs) -> bool:
        # DeepSeek V4.1 multimodal prefill is not replayable in the prefill
        # graph (EPD brings the image embeddings in as inputs, #299). Every
        # other case is the host's own rule, which SGLang 1.0.0 ships.
        if kwargs.get("contains_mm_inputs") and self.is_dsv41_model:
            return False
        return _NATIVE[0].can_replay_locally(self, **kwargs)


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("sglang.srt.model_executor.runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner", PrefillCudaGraphRunner, HookType.REPLACE)
