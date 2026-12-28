from types import SimpleNamespace

from hcu_sglang.mem_cache.gdn_ssm_replay import enabled


def around_forward(original, self, hidden_states, forward_batch):
    if not forward_batch.forward_mode.is_target_verify() or not enabled():
        return original(self, hidden_states, forward_batch)

    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    linear = getattr(backend, "linear_attn_backend", backend)
    req = getattr(linear, "req_to_token_pool", None)
    pool = getattr(req, "mamba_pool", None)
    assert getattr(pool, "gdn_ssm_replay", False), "GDN VERIFY scratch was not allocated"

    from hcu_sglang.layers.attention.linear.gdn_ssm_replay import front, verify
    from sglang.srt.models import qwen3_5 as native

    assert forward_batch.spec_info.draft_token_num == 4
    attn = self.attn
    assert attn.bias is None and attn.activation in ("silu", "swish")
    qkvz, ba = self._forward_input_proj(hidden_states)
    count = qkvz.shape[0]
    v_heads = attn.A_log.numel()
    v_width = v_heads * 128
    assert count % 4 == 0
    if count == 0:
        return self.out_proj(qkvz.new_empty((0, v_width)))[0]

    # The host routes a layer's recurrent state through its layer router; the
    # pool-side layer index is the one the routed view carries.
    index = linear.state_layer(attn.layer_id).view_layer_id
    cache = linear.state_layer_cache(attn.layer_id)
    slots = linear.forward_metadata.mamba_cache_indices[:count // 4]
    state = SimpleNamespace(
        temporal=cache.temporal, log4_decay=pool.log4_decay[index],
        log4_delta=pool.log4_delta[index],
    )
    inputs = front.launch(
        qkvz, ba, cache.conv[0], cache.intermediate_conv_window[0],
        attn.conv_weights, slots, pool.log4_k[index], state.log4_decay,
        attn.A_log, attn.dt_bias,
    )
    y = verify.launch(inputs, state, slots).reshape(-1, 128)
    z = inputs[3].reshape(-1, 128)
    if native._fp8_tuple_input(self.out_proj, count):
        out, _, _ = native._layer_norm_fwd(
            y, self.norm.weight, None, self.norm.eps, z=z,
            is_rms_norm=True, activation=self.norm.activation, quant_heads=v_heads,
        )
    else:
        out = self.norm(y, z).reshape(count, v_width)
    return self.out_proj(out)[0]
