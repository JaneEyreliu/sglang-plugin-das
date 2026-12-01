import math

import torch


def resolve_simulation(server_args):
    if (
        server_args.disaggregation_mode != "decode"
        or server_args.disaggregation_transfer_backend != "fake"
    ):
        return None
    from sglang.srt.environ import envs

    length = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
    if length <= 0:
        return None
    method = envs.SGLANG_SIMULATE_ACC_METHOD.get()
    token_mode = envs.SGLANG_SIMULATE_ACC_TOKEN_MODE.get()
    if not math.isfinite(length):
        raise ValueError("DFLY simulated acceptance length must be finite")
    if method not in ("match-expected", "multinomial"):
        raise ValueError(f"Invalid simulated acceptance method: {method}")
    if token_mode not in ("fixed", "real-draft-token"):
        raise ValueError(f"Invalid simulated acceptance token mode: {token_mode}")
    return length, method, token_mode


def simulated_accept(candidates, next_token_logits, config, sync):
    from sglang.srt.speculative.spec_utils import sample_simulated_acc_len

    length, method, token_mode = config
    batch, width = candidates.shape
    commit_length = sample_simulated_acc_len(length, method, width)
    correct = torch.full(
        (batch,), commit_length - 1, dtype=torch.int32, device=candidates.device,
    )
    sync(correct)
    if token_mode == "fixed":
        bonus = torch.full((batch,), 100, dtype=torch.int64, device=candidates.device)
    else:
        target = next_token_logits.argmax(-1).view(batch, width)
        bonus = target.gather(1, correct.long().unsqueeze(1)).squeeze(1)
    sync(bonus)
    return correct, bonus
