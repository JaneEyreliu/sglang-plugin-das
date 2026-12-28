from __future__ import annotations

import types
from sglang.srt.speculative import spec_utils as N
from hcu_sglang.utils.detection import is_hcu, use_qwen4_kv_storage

def commit_mamba_states_after_verify(
    target_worker: TpModelWorker,
    batch: ScheduleBatch,
    accept_lens: torch.Tensor,
    accept_index: torch.Tensor,
    draft_token_num: int,
    prepared_step_indices: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    state_slots: Optional[ForwardStateSlots] = None,
) -> None:
    """Commit accepted per-step mamba states into the persistent caches.

    During TARGET_VERIFY, hybrid linear attention backends keep per-step
    states in intermediate caches instead of advancing the persistent
    conv/ssm caches. After acceptance, the state of each request's last
    accepted step is committed back, plus the interval-crossing state used
    for prefix-cache tracking (mamba extra_buffer mode).

    Writes ``state_slots``, the verify forward's resolved slots by default, and
    looks up no table: it may run after the scheduler reused a finished row.

    No-op for models without mamba-style state or backends without the
    commit hook.
    """
    model_runner = target_worker.model_runner
    if mambaish_config(model_runner.model_config) is None:
        return
    if batch.forward_mode.is_idle() or accept_index.numel() == 0:
        return

    mamba_pool = model_runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
    bs = accept_lens.shape[0]
    src_indices_raw = (
        batch.req_pool_indices[:bs] if pp_spec_stable_rows_enabled() else None
    )
    # `accept_lens` already includes the bonus token (drafts + 1 per req).
    if prepared_step_indices is None:
        last_correct_step_indices, mamba_steps_to_track = _verify_commit_step_indices(
            batch=batch,
            accept_index=accept_index,
            accept_lens=accept_lens,
            draft_token_num=draft_token_num,
        )
    else:
        last_correct_step_indices, mamba_steps_to_track = prepared_step_indices

    built = built_megakernel(model_runner.model)
    if isinstance(built, SupportsRecurrentCommit):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            commit_ple_states_after_verify,
        )

        if state_slots is None:
            state_slots = model_runner.attn_backend.forward_state_slots(
                bs, batch.mamba_track_indices
            )
        working = state_slots.working[:bs]
        track = None if batch.mamba_track_indices is None else state_slots.track[:bs]
        io = RecurrentCommitIO(
            state_slots=working,
            track_slots=track,
            request_rows=batch.req_pool_indices[:bs],
            accept_lens=accept_lens,
            last_step=last_correct_step_indices,
            track_steps=mamba_steps_to_track,
            draft_token_num=draft_token_num,
            src_indices_raw=src_indices_raw,
        )
        if built.commit_recurrent_state(io):
            commit_ple_states_after_verify(
                model_runner.token_to_kv_pool.layer_router,
                working,
                last_correct_step_indices,
                track,
                mamba_steps_to_track,
                src_indices_raw,
            )
            return

    replay_state_indices = replay_track_indices = None
    if mamba_pool is not None and (
        mamba_pool.replayssm_spec_fold or mamba_pool.replayssm_cache_base is not None
    ):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            commit_ple_states_after_verify,
        )

        # Persistent destinations are state slots; a request-scoped ring is
        # indexed by the rows the forward resolved (`ForwardStateSlots.ring`).
        if state_slots is None:
            state_slots = model_runner.attn_backend.forward_state_slots(
                bs, batch.mamba_track_indices
            )
        replay_state_indices = state_slots.working[:bs]
        if batch.mamba_track_indices is not None:
            replay_track_indices = state_slots.track[:bs]

    # Fold-every-commit: replay the accepted prefix from the ring into
    # `temporal`; the same fold stores the interval-crossing state to the
    # track slot, so no SSM scatter or force-flush is needed here.
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_spec_fold
        and not mamba_pool.replayssm_is_kda
    ):
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
            commit_gdn_replayssm_fold_after_verify,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        commit_gdn_replayssm_fold_after_verify(
            spec_state=spec_state,
            state_batch_indices=replay_state_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,
        )
        commit_ple_states_after_verify(
            model_runner.token_to_kv_pool.layer_router,
            replay_state_indices,
            last_correct_step_indices,
            replay_track_indices,
            mamba_steps_to_track,
            src_indices_raw,
        )
        return

    # Circular ReplaySSM (GDN, topk <= 1): the ring owns the SSM state.
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_cache_base is not None
        and not mamba_pool.replayssm_is_kda
    ):
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            commit_gdn_replayssm_after_verify,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        assert state_slots.ring is not None, "the GDN ring is indexed per request"
        replay_indices = state_slots.ring[:bs]
        # Advance the request cursors by the accepted count (incl. the bonus
        # token), fold capacity rows into `temporal`, and roll back conv.
        commit_gdn_replayssm_after_verify(
            spec_state=spec_state,
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            state_batch_indices=replay_state_indices,
            replay_indices=replay_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            max_spec_len=draft_token_num,
            fold_every_commit=spec_state.temporal.dtype != torch.float32,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,  # SGLang: valid slots >= 0, padding == -1
        )
        commit_ple_states_after_verify(
            model_runner.token_to_kv_pool.layer_router,
            replay_state_indices,
            last_correct_step_indices,
            replay_track_indices,
            mamba_steps_to_track,
            src_indices_raw,
        )
        return

    # KDA ReplaySSM (fold-every-commit): KDA keeps its own recurrent verify kernel
    # for the OUTPUT, so we replay the accepted window into the fp32 checkpoint
    # (`temporal`) here on commit -- `temporal` is always the current committed
    # state. The draft window's raw inputs were written to the ring during verify
    # by the KDA backend. Gate on the fold flag + is_kda (the cursor tensors are
    # never allocated under fold, so they cannot serve as the signal).
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_spec_fold
        and mamba_pool.replayssm_is_kda
    ):
        from hcu_sglang.layers.attention.linear.kda_replayssm import (
            commit_kda_replayssm_after_verify,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        ring_indices = None
        if mamba_pool.replayssm_request_ring:
            # The ring rows the forward resolved, never the live request table.
            assert state_slots.ring is not None, "request-scoped ring without rows"
            ring_indices = state_slots.ring[: replay_state_indices.shape[0]]
        commit_kda_replayssm_after_verify(
            spec_state=spec_state,
            use_hcu_kda=mamba_pool.use_hcu_kda,
            pending=getattr(mamba_pool, "replayssm_pending", None),
            state_batch_indices=replay_state_indices,
            accept_lens=accept_lens,  # incl. bonus token
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,  # SGLang: valid slots >= 0, padding == -1
            ring_indices=ring_indices,
        )
        return

    attn_backend = model_runner.attn_backend
    if hasattr(attn_backend, "update_mamba_state_after_mtp_verify"):
        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=model_runner.model,
            req_pool_indices=batch.req_pool_indices[:bs],
            state_slots=state_slots,
        )

_HOOK = None


def register_hooks():
    global _HOOK
    if not is_hcu() or use_qwen4_kv_storage():
        return
    if not hasattr(N, "relayed_commit_state_slots"):
        return
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase

    if not hasattr(MambaAttnBackendBase, "state_layer_cache"):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    target = "sglang.srt.speculative.spec_utils.commit_mamba_states_after_verify"
    if _HOOK is not None and any(hook is _HOOK for _, hook, _ in HookRegistry._hooks.get(target, ())):
        return
    fn = types.FunctionType(commit_mamba_states_after_verify.__code__, vars(N),
                            "commit_mamba_states_after_verify",
                            commit_mamba_states_after_verify.__defaults__)
    fn.__kwdefaults__ = commit_mamba_states_after_verify.__kwdefaults__
    fn.__annotations__ = commit_mamba_states_after_verify.__annotations__
    _HOOK = fn
    HookRegistry.register(target, fn, HookType.REPLACE)
