from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

import torch
from torch import nn

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()

from hcu_sglang.environ import register_envs

register_envs()

from hcu_sglang.models.hyv4_formal import text as M
from hcu_sglang.models import hyv4_ihc_tilelang as TL
from sglang.srt.environ import envs
from types import SimpleNamespace


class Norm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.8, 1.2, hidden, device="cuda"))
        self.variance_epsilon = 1e-5

    def forward(self, value):
        x = value.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
                * self.weight.float()).to(value.dtype)


def timed(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 20)
    return {"median_ms": statistics.median(values), "samples_ms": values}


def profile(fn, path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as p:
        fn()
        torch.cuda.synchronize()
    temporary = path.with_suffix(".json")
    p.export_chrome_trace(str(temporary))
    data = json.loads(temporary.read_text())
    with gzip.open(path, "wt") as f:
        json.dump(data, f)
    temporary.unlink()
    names = sorted({e["name"] for e in data["traceEvents"] if e.get("cat") == "kernel"})
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", nargs="+", type=int, default=[2528, 4072])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(1.25 * 1024**3 / total)
    torch.manual_seed(20261201)
    cfg = SimpleNamespace(hidden_size=6144, hc_mult=4, hc_magnitude=2.0,
                          hc_eps=1e-6, rms_norm_eps=1e-5)
    layer = M.HYV4HCLayer(cfg, "ihc_probe").cuda()
    head = M.HYV4HCHeadLayer(cfg, "ihc_head_probe").cuda()
    with torch.no_grad():
        layer.hc_pre.hc_fn.weight.normal_(std=0.01)
        layer.hc_pre.hc_scale.fill_(0.4)
        layer.hc_pre.hc_base.fill_(0.2)
        head.hc_head_fn.weight.normal_(std=0.01)
        head.hc_head_scale.fill_(0.4)
        head.hc_head_base.fill_(0.2)
    kernels = TL._get_kernels()
    assert kernels is not None, "BoltOps pre/post/head APIs are required"
    result = {"torch": torch.__version__, "hip": torch.version.hip,
              "device": torch.cuda.get_device_name(0), "source": M.__file__,
              "source_sha256": hashlib.sha256(Path(M.__file__).read_bytes()).hexdigest(),
              "vram_limit_bytes": int(1.25 * 1024**3), "cases": []}
    with torch.inference_mode():
        for tokens in args.tokens:
            x = torch.randn(tokens, 4, 6144, device="cuda", dtype=torch.bfloat16)
            out = torch.randn(tokens, 6144, device="cuda", dtype=torch.bfloat16)
            gates = torch.rand(tokens, 4, device="cuda", dtype=torch.float32)
            pre = layer.hc_pre
            envs.SGLANG_OPT_HY4_IHC_TILELANG.set(True)
            actual = pre(x)
            direct = kernels["ihc_pre"](x, pre.hc_fn.weight, pre.hc_scale, pre.hc_base,
                                         cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude)
            for a, b in zip(actual, direct):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(layer.post(out, x, gates), kernels["ihc_post"](out, x, gates),
                                       rtol=0, atol=0)
            timings = {}
            for enabled in [False, True]:
                envs.SGLANG_OPT_HY4_IHC_TILELANG.set(enabled)
                timings["tilelang" if enabled else "baseline"] = {
                    "pre": timed(lambda: pre(x)),
                    "post": timed(lambda: layer.post(out, x, gates)),
                }
                if tokens == args.tokens[0]:
                    names = profile(lambda: (pre(x), layer.post(out, x, gates)),
                                    args.output / ("tilelang.trace.json.gz" if enabled else "baseline.trace.json.gz"))
                    timings["tilelang" if enabled else "baseline"]["kernels"] = names
                    if enabled:
                        assert any("ihc_gemm_sqrsum_splitk_stage_0_kernel" in n for n in names), names
                        assert any("ihc_pre_epilogue_kernel" in n for n in names), names
                        assert not any("_hy4_ihc_pre_stage" in n for n in names), names
                    else:
                        assert any("_hy4_ihc_pre_stage" in n for n in names), names
            case = {"tokens": tokens, "timings": timings, "matches_direct_boltops": True}
            case["pre_speedup"] = timings["baseline"]["pre"]["median_ms"] / timings["tilelang"]["pre"]["median_ms"]
            print(json.dumps(case), flush=True)
            result["cases"].append(case)
            del x, out, gates, actual, direct
            torch.cuda.empty_cache()
        envs.SGLANG_OPT_HY4_IHC_TILELANG.set(True)
        x = torch.randn(64, 4, 6144, device="cuda", dtype=torch.bfloat16)
        norm = Norm(6144)
        expected = kernels["ihc_head"](x, head.hc_head_fn.weight, head.hc_head_scale,
                                       head.hc_head_base, cfg.rms_norm_eps, cfg.hc_eps)
        torch.testing.assert_close(head(x, norm), norm(expected), rtol=0, atol=0)
        expected_pre, _ = kernels["ihc_pre"](x, layer.hc_pre.hc_fn.weight,
            layer.hc_pre.hc_scale, layer.hc_pre.hc_base, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude)
        actual_pre, _, _ = layer.pre(x, norm)
        torch.testing.assert_close(actual_pre, norm(expected_pre), rtol=0, atol=0)
        expected_residual = kernels["ihc_post"](expected_pre, x, torch.ones(64, 4, device="cuda"))
        expected_pre2, expected_gates = kernels["ihc_pre"](expected_residual,
            layer.hc_pre.hc_fn.weight, layer.hc_pre.hc_scale, layer.hc_pre.hc_base,
            cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude)
        actual_pre2, actual_gates, actual_residual = layer.post_pre(expected_pre, x,
            torch.ones(64, 4, device="cuda"), layer, norm)
        torch.testing.assert_close(actual_residual, expected_residual, rtol=0, atol=0)
        torch.testing.assert_close(actual_gates, expected_gates, rtol=0, atol=0)
        torch.testing.assert_close(actual_pre2, norm(expected_pre2), rtol=0, atol=0)
        result["head_norm_and_post_pre_match_direct_boltops"] = True
    result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print("RESULT", args.output / "result.json", flush=True)


if __name__ == "__main__":
    main()
