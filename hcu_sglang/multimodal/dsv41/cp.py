from __future__ import annotations


def prepare_cp_inputs(model, forward_batch, **kwargs):
    try:
        from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
    except ImportError:
        from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE

    ids = forward_batch.input_ids
    embeddings = kwargs.get("input_embeds")
    has_images = (
        not forward_batch.forward_mode.is_target_verify()
        and forward_batch.mm_inputs is not None
        and any(item is not None and item.mm_items for item in forward_batch.mm_inputs)
    )
    if has_images:
        if embeddings is not None:
            raise ValueError("Cannot combine input_embeds and image inputs")
        embeddings = model._prepare_mm_embeddings(ids, forward_batch)
    if embeddings is None:
        embeddings = model.get_input_embeddings()(ids)
    model_kwargs = {}
    if kwargs.get("pp_proxy_tensors") is not None:
        model_kwargs["pp_proxy_tensors"] = kwargs["pp_proxy_tensors"]
    model_ids = ids.masked_fill(ids >= MM_PAD_SHIFT_VALUE, model.config.image_token_id) if has_images else ids
    return model_ids, embeddings, forward_batch.positions, model_kwargs


def around_execute_extend_cp(original, runner, forward_batch, kwargs):
    model = runner.model_runner.model
    if getattr(getattr(model, "config", None), "model_type", None) != "deepseek_v41" or not getattr(model, "supports_mm_embed", False):
        return original(runner, forward_batch, kwargs)
    from sglang.srt.model_executor.runner import eager_runner as native

    model_ids, embeddings, positions, model_kwargs = prepare_cp_inputs(model, forward_batch, **kwargs)
    scheduler_ids = forward_batch.input_ids
    try:
        with native.cp_shard_model_inputs(
            embeddings, positions, forward_batch, model_ids,
        ) as (local_embeddings, local_positions, local_ids):
            model_kwargs["input_embeds"] = local_embeddings
            output = model.model(local_ids, local_positions, forward_batch, **model_kwargs)
        stream = native.torch.cuda.current_stream()

        def gather(value):
            if isinstance(value, tuple):
                return tuple(gather(part) for part in value)
            if isinstance(value, list):
                return [gather(part) for part in value]
            if value is None:
                return None
            return native.cp_gather_after_forward(value, forward_batch, stream)

        if not model.pp_group.is_last_rank:
            return output
        return model.logits_from_body_output(model_ids, gather(output), forward_batch)
    finally:
        forward_batch.input_ids = scheduler_ids


def model_prepare_cp_inputs(self, forward_batch, **kwargs):
    _, embeddings, positions, model_kwargs = prepare_cp_inputs(self, forward_batch, **kwargs)
    return embeddings, positions, model_kwargs
