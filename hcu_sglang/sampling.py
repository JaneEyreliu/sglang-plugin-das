from __future__ import annotations

import torch

from hcu_sglang.utils.detection import is_hcu


def is_all_greedy(info):
    facts = getattr(info, "facts", None)
    return facts.all_greedy if facts is not None else info.is_all_greedy


def needs_min_p(info):
    facts = getattr(info, "facts", None)
    return facts.need_min_p if facts is not None else info.need_min_p_sampling


def truncates(info):
    facts = getattr(info, "facts", None)
    if facts is not None:
        return facts.truncates
    return info.need_top_p_sampling or info.need_top_k_sampling or info.need_min_p_sampling


def verify_logits_adjustments_are_noop(info):
    if info is None:
        return True
    facts = getattr(info, "facts", None)
    if facts is not None:
        return not facts.edits_logits
    from sglang.srt.speculative.dspark_components import dspark_verify

    return dspark_verify.verify_logits_adjustments_are_noop(info)


def sampling_seeds(info):
    return info.sampling_seeds if hasattr(info, "sampling_seeds") else info.sampling_seed


def around_forward(
    original,
    self,
    logits_output,
    sampling_info,
    return_logprob,
    top_logprobs_nums,
    token_ids_logprobs,
    positions,
    *,
    logprob_logits=None,
):
    logits = logits_output.next_token_logits
    if logits.shape[0] == 0 and is_hcu():
        from sglang.srt.layers import sampler as native

        native._trace_e2e_sampler(
            "forward_enter",
            logits_shape=tuple(logits.shape),
            all_greedy=is_all_greedy(sampling_info),
        )
        return torch.empty((0,), dtype=torch.int64, device=logits.device)
    return original(
        self,
        logits_output,
        sampling_info,
        return_logprob,
        top_logprobs_nums,
        token_ids_logprobs,
        positions,
        logprob_logits=logprob_logits,
    )


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.sampler.Sampler.forward", around_forward, HookType.AROUND
    )
