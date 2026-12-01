import torch


def build_target_probs(
    original, *, next_token_logits, sampling_info, draft_token_num, bs,
    max_top_k=None, uniform_top_k_value=None, use_sparse_topk=True,
):
    from sglang.srt.runtime_context import get_spec

    if get_spec().speculative_algorithm != "DFLY":
        return original(
            next_token_logits=next_token_logits, sampling_info=sampling_info,
            draft_token_num=draft_token_num, bs=bs, max_top_k=max_top_k,
            uniform_top_k_value=uniform_top_k_value, use_sparse_topk=use_sparse_topk,
        )
    from sglang.srt.speculative.dflash_utils import (
        _dflash_top_k_renorm_prob, _dflash_top_p_renorm_prob,
    )

    temperatures = sampling_info.temperatures.repeat_interleave(draft_token_num, dim=0)
    logits = next_token_logits.float() / temperatures
    top_ks = sampling_info.top_ks.repeat_interleave(draft_token_num, dim=0)
    top_ps = sampling_info.top_ps.repeat_interleave(draft_token_num, dim=0)
    need_top_k = sampling_info.need_top_k_sampling
    need_top_p = sampling_info.need_top_p_sampling
    vocab = logits.shape[-1]
    sparse_k = min(max(int(max_top_k), 1), vocab) if max_top_k is not None else vocab
    if use_sparse_topk and need_top_k and sparse_k < vocab:
        values, indices = torch.topk(logits, sparse_k, dim=-1)
        ranks = torch.arange(sparse_k, device=logits.device)[None, :]
        values = values.masked_fill(ranks >= top_ks[:, None], float("-inf"))
        probs = values.softmax(dim=-1)
        if need_top_p:
            mass = (values.logsumexp(-1) - logits.logsumexp(-1)).exp()
            probs = _dflash_top_p_renorm_prob(probs, (top_ps / mass).clamp(max=1.0))
        probs = torch.zeros_like(logits).scatter_(1, indices, probs)
    else:
        probs = logits.softmax(dim=-1)
        if need_top_p:
            probs = _dflash_top_p_renorm_prob(probs, top_ps)
        if need_top_k:
            probs = _dflash_top_k_renorm_prob(probs, top_ks)
    if sampling_info.need_min_p_sampling:
        min_ps = sampling_info.min_ps.repeat_interleave(draft_token_num, dim=0)
        probs = probs.masked_fill(probs < probs.amax(-1, keepdim=True) * min_ps[:, None], 0)
        probs = probs / probs.sum(-1, keepdim=True)
    greedy = torch.zeros_like(probs).scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
    probs = torch.where((top_ks <= 1)[:, None], greedy, probs)
    return probs.view(bs, draft_token_num, -1).contiguous()
