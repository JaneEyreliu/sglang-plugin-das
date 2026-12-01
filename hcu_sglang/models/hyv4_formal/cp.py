from sglang.srt.layers.cp.interleave import pad_local_rows

_registered = False


def validate_profile(cfg):
    moe_backend_ok = cfg.moe_a2a_backend == "deepep"
    if cfg.moe_a2a_backend == "megamoe":
        from hcu_sglang.utils.detection import is_hcu
        from sglang.srt.environ import envs

        moe_backend_ok = (
            is_hcu()
            and envs.SGLANG_HCU_MEGA_MOE_RUNTIME.get().strip().lower() == "megamoe"
            and cfg.quantization == "slimquant_w4a8_marlin"
        )
    if not (
        cfg.cp_strategy == "interleave"
        and cfg.tp_size == cfg.attn_cp_size == cfg.ep_size == 8
        and cfg.moe_dense_tp_size == 1
        and moe_backend_ok
        and cfg.attn_dp_size == cfg.dp_size == cfg.pp_size == cfg.dcp_size == 1
        and cfg.speculative_algorithm is None
        # A PD prefill keeps this same CP profile: every CP rank materializes
        # the full KV before writing the pool, so CP rank 0 alone transfers the
        # CP-replicated KV to the decode ranks. PD decode never enables CP.
        and cfg.disaggregation_mode in ("null", "prefill")
    ):
        raise ValueError(
            "HY4 formal prefill CP requires interleave TP8/CP8/EP8, DeepEP or "
            "HCU W4A8 MegaMoE (SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe), dense TP1, "
            "without MTP, DP, PP, DCP or cache sharding; PD is supported as prefill only"
        )


def shard_position_ids(original, self, positions, forward_batch):
    if positions.ndim != 2:
        return original(self, positions, forward_batch)
    metadata = forward_batch.attn_cp_metadata
    tokens_major = positions[:, :metadata.total_seq_lens].t()
    local_positions = self._interleave_shard(tokens_major).t().contiguous()
    return pad_local_rows(local_positions, metadata, dim=-1)


def register_hooks():
    global _registered
    if _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("sglang.srt.layers.cp.interleave.InterleaveCPStrategy.shard_position_ids", shard_position_ids, HookType.AROUND)
    _registered = True
