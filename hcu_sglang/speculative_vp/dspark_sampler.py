import torch

from sglang.srt.speculative.dspark_components.dspark_draft import (
    draft_markov_block,
    select_draft_hidden_without_anchor,
)

def around_sampler_call(original, self, hidden_states, input_ids):
    if getattr(self.model, "draft_lm_head_vp", None) is None:
        return original(self, hidden_states, input_ids)
    bs = hidden_states.shape[0] // self.query_token_num
    if self.sample_from_anchor:
        model_hidden = hidden_states
        sample_hidden = hidden_states.view(bs, self.gamma, -1)
    else:
        model_hidden, sample_hidden = select_draft_hidden_without_anchor(
            hidden_states,
            bs=bs,
            gamma=self.gamma,
        )
    capturing = model_hidden.is_cuda and torch.cuda.is_current_stream_capturing()
    base_logits, confidence_features = self.model.compute_base_logits(
        model_hidden, vp_padded_rows=model_hidden.shape[0] if capturing else None
    )
    base_logits = base_logits.view(bs, self.gamma, -1)
    anchor = input_ids.view(bs, self.query_token_num)[:, 0]

    draft_tokens, _ = draft_markov_block(
        markov_head=self.markov_head,
        base_logits=base_logits,
        anchor_tokens=anchor,
        draft_hidden=sample_hidden,
        step_temperatures=self.params.step_temperatures[:bs],
        noise=self._noise,
        tp_sync=self._tp_sync,
        logits_out=None
        if self.greedy_draft
        else self._step_logits(base_logits)[:bs],
        greedy_draft=self.greedy_draft,
    )
    self.out[: draft_tokens.numel()].copy_(draft_tokens.reshape(-1))
    if self.confidence_out is not None:
        confidence, confidence_raw = self.model.compute_confidence(
            anchor_tokens=anchor,
            draft_tokens=draft_tokens,
            confidence_features=confidence_features,
        )
        self.confidence_out[:bs].copy_(confidence)
        self.confidence_raw_out[:bs].copy_(confidence_raw)
