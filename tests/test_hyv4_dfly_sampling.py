import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


def top_p(probs, ps):
    values, indices = probs.sort(dim=-1, descending=True, stable=True)
    values = values.masked_fill(values.cumsum(-1) - values >= ps[:, None], 0)
    return torch.zeros_like(probs).scatter_(1, indices, values / values.sum(-1, keepdim=True))


def top_k(probs, ks):
    values = probs.sort(dim=-1, descending=True).values
    threshold = values.gather(1, (ks.clamp(1, probs.shape[-1]) - 1).long()[:, None])
    filtered = probs.masked_fill(probs < threshold, 0)
    return filtered / filtered.sum(-1, keepdim=True)


@pytest.fixture(params=["cpu", "cuda"])
def runtime(request, monkeypatch):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("HCU/CUDA device unavailable")
    if device == "cuda":
        from sglang.kernels.ops.sampling.renorm_triton import (
            top_k_renorm_probs_triton, top_p_renorm_probs_triton,
        )
        kernels = types.SimpleNamespace(
            _dflash_top_k_renorm_prob=top_k_renorm_probs_triton,
            _dflash_top_p_renorm_prob=top_p_renorm_probs_triton,
        )
    else:
        kernels = types.SimpleNamespace(_dflash_top_k_renorm_prob=top_k,
                                        _dflash_top_p_renorm_prob=top_p)
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.dflash_utils", kernels)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context",
                        types.SimpleNamespace(get_spec=lambda: types.SimpleNamespace(speculative_algorithm="DFLY")))
    path = Path(__file__).resolve().parents[1] / "hcu_sglang/speculative_dfly/sampling.py"
    spec = importlib.util.spec_from_file_location("hy4_sampling_test_subject", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return device, module.build_target_probs


def metadata(device, ks, ps, mins=None, temps=None):
    mins = mins or [0.0] * len(ks)
    return types.SimpleNamespace(
        temperatures=torch.tensor(temps or [1.0] * len(ks), device=device)[:, None],
        top_ks=torch.tensor(ks, dtype=torch.int32, device=device),
        top_ps=torch.tensor(ps, device=device), min_ps=torch.tensor(mins, device=device),
        need_top_k_sampling=any(k != 1 << 30 for k in ks),
        need_top_p_sampling=any(p != 1 for p in ps),
        need_min_p_sampling=any(p > 0 for p in mins),
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_joint_filter_retains_original_top_p_mass(runtime, sparse):
    device, build = runtime
    probs = torch.tensor([[.35, .25, .20, .05, .04, .035, .03, .025, .02]], device=device)
    info = metadata(device, [4], [.82])
    actual = build(None, next_token_logits=probs.log(), sampling_info=info,
                   bs=1, draft_token_num=1, max_top_k=4, use_sparse_topk=sparse)
    expected = torch.tensor([[[.35 / .85, .25 / .85, .20 / .85, .05 / .85, 0, 0, 0, 0, 0]]], device=device)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("sparse", [False, True])
def test_mixed_temperatures_full_vocab_min_p_and_greedy_ties(runtime, sparse):
    device, build = runtime
    generator = torch.Generator().manual_seed(347)
    logits_cpu = torch.randn(8, 37, generator=generator)
    logits_cpu[:2, :2] = 20
    info = metadata(device, [1, 5, 1 << 30, 9], [1, .81, .9, 1], [0, .2, .45, .3], [1, .7, 1.5, .4])
    args = dict(next_token_logits=logits_cpu.to(device), sampling_info=info, bs=4,
                draft_token_num=2, max_top_k=None, use_sparse_topk=sparse)
    actual = build(None, **args)
    reference = []
    for row, logits in enumerate(logits_cpu.double()):
        request = row // 2
        k = [1, 5, 1 << 30, 9][request]
        if k == 1:
            out = torch.zeros_like(logits)
            out[logits.argmax()] = 1
        else:
            out = (logits / [1, .7, 1.5, .4][request]).softmax(0)[None]
            out = top_k(top_p(out, torch.tensor([[1, .81, .9, 1][request]])), torch.tensor([k]))
            out[out < out.max() * [0, .2, .45, .3][request]] = 0
            out = (out / out.sum()).squeeze(0)
        reference.append(out)
    expected = torch.stack(reference).view(4, 2, -1).to(device=device, dtype=torch.float32)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    assert torch.equal(actual[0].count_nonzero(-1), torch.ones(2, device=device, dtype=torch.long))


def test_other_algorithm_delegates_unchanged(runtime, monkeypatch):
    _, build = runtime
    monkeypatch.setattr(sys.modules["sglang.srt.runtime_context"], "get_spec",
                        lambda: types.SimpleNamespace(speculative_algorithm="DFLASH"))
    expected = object()
    seen = []
    def original(**kwargs):
        seen.append(kwargs)
        return expected
    assert build(original, next_token_logits=None, sampling_info=None, bs=3,
                 draft_token_num=7, uniform_top_k_value=4) is expected
    assert seen[0]["uniform_top_k_value"] == 4


@pytest.mark.parametrize("sparse", [False, True])
def test_per_request_sparse_k_and_min_p(runtime, sparse):
    device, build = runtime
    probs = torch.tensor([[.35, .25, .20, .05, .04, .035, .03, .025, .02]], device=device).expand(2, -1)
    info = metadata(device, [4, 2], [.82, .95], [.15, 0])
    actual = build(None, next_token_logits=probs.log(), sampling_info=info,
                   bs=2, draft_token_num=1, max_top_k=4, use_sparse_topk=sparse)
    expected = torch.tensor([[[.35 / .8, .25 / .8, .20 / .8, 0, 0, 0, 0, 0, 0]],
                             [[.35 / .6, .25 / .6, 0, 0, 0, 0, 0, 0, 0]]], device=device)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_changed_input_graph_replay(runtime):
    device, build = runtime
    if device == "cpu":
        pytest.skip("device graph test")
    logits = torch.linspace(-2, 2, 64, device=device).view(2, 32)
    info = metadata(device, [5], [.9], [.3])
    args = dict(next_token_logits=logits, sampling_info=info, bs=1,
                draft_token_num=2, max_top_k=5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        build(None, **args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = build(None, **args)
    for shift in [3, 11]:
        logits.copy_(logits.roll(shift, -1))
        graph.replay()
        torch.testing.assert_close(output, build(None, **args), atol=2e-6, rtol=2e-6)
