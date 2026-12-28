from __future__ import annotations


def after_run_forward(result, self, **kwargs):
    draft_vp = getattr(self.draft_model, "draft_lm_head_vp", None)
    if draft_vp is None:
        return result
    draft_vp.graph_projected_rows = (
        int(result.raw_hidden.shape[0])
        if self._draft_sampler is not None and result.can_run_graph
        else 0
    )
    return result


def around_run_idle_participation(original, self, batch):
    draft_vp = getattr(self.draft_model, "draft_lm_head_vp", None)
    if draft_vp is None or not self._dp_moe_sync or batch.global_num_tokens is None:
        return original(self, batch)
    runner = self.draft_model_runner
    shadowed = "forward" in vars(runner)
    previous = vars(runner).get("forward")
    forward = runner.forward
    outputs = []

    def record(*args, **kwargs):
        out = forward(*args, **kwargs)
        outputs.append(out)
        return out

    runner.forward = record
    try:
        result = original(self, batch)
    finally:
        if shadowed:
            runner.forward = previous
        else:
            del runner.forward
    # A folded graph already ran the head on its padded idle rows.
    # Otherwise join the active owners' eager projection collectives.
    if outputs and not (
        self._draft_sampler is not None and outputs[-1].can_run_graph
    ):
        draft_vp.project_logits(draft_vp.local_hidden[:0])
    return result
