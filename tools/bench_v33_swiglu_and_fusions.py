from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
GLM = ROOT / "hcu_sglang/glm54"
SOURCES = {
    "swiglu": "wave3/csrc/fused_swiglu_quant.hip",
    "qlora": "wave3/csrc/qlora_rms_int8.hip",
    "swa": "fused/csrc/loop.hip",
}


def build(ops, arch):
    lib = GLM / "lib"
    lib.mkdir(exist_ok=True)
    sources = [SOURCES[name] for name in ops]
    if set(ops) == set(SOURCES):
        sources += ["wave3/csrc/pmla_r1.hip", "wave3/csrc/indexer_topk_v3.hip"]
    for path in sources:
        source = GLM / "kernels" / path
        output = lib / (source.stem + ".so")
        if source.name == "loop.hip":
            flags = [
                "hipcc", "-x", "hip", "-std=c++20", "-O3",
                "-fno-strict-aliasing", "-ffp-contract=off",
            ]
        else:
            flags = ["aicc", "-O3", "-std=c++20"]
        if not shutil.which(flags[0]):
            raise RuntimeError(f"{flags[0]} is required to build {source.name}")
        subprocess.run(
            [
                *flags, "--offload-arch=" + arch, "-fPIC", "-shared",
                str(source), "-o", str(output),
            ],
            check=True,
        )
        print(output, hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


def bits_equal(a, b, label):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{label} shape/dtype mismatch")
    diff = a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)
    if diff.any().item():
        raise AssertionError(f"{label} differs in {diff.sum().item()} bytes")


def capture(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def check_symbols(graph, required, *, single=True):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        graph.replay()
        torch.cuda.synchronize()
    kernels = [
        e.name for e in trace.events() if str(e.device_type).split(".")[-1] in ("CUDA", "HIP")
    ]
    if any(not any(symbol in k for k in kernels) for symbol in required):
        raise AssertionError(f"required {required}, observed {kernels}")
    if single and len(kernels) != 1:
        raise AssertionError(f"expected a single launch for {required}, got {kernels}")
    print(json.dumps({"required": required, "observed": kernels}), flush=True)


def abba(args, case, graphs, symbols, nbytes, flops):
    for index, (graph, required) in enumerate(zip(graphs, symbols, strict=True)):
        check_symbols(graph, required, single=index == 1)
    samples = [[], []]
    for graph in graphs:
        for _ in range(10):
            graph.replay()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for r in range(args.rounds):
        order = (0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)
        events[0].record()
        for i, which in enumerate(order):
            for _ in range(args.repeat):
                graphs[which].replay()
            events[i + 1].record()
        events[-1].synchronize()
        for i, which in enumerate(order):
            us = events[i].elapsed_time(events[i + 1]) * 1000 / args.repeat
            if not us > 0:
                raise AssertionError("invalid graph timing")
            samples[which].append(us)
    a, b = map(median, samples)
    print(
        json.dumps(
            {
                "case": case,
                "baseline_us": a,
                "fused_us": b,
                "speedup": a / b,
                "effective_GB_s": nbytes / b / 1e3,
                "estimated_TFLOPS": flops / b / 1e6,
                "samples_us": samples,
            }
        ),
        flush=True,
    )


def swiglu(args):
    for width, separate in ((2048, False), (2048, True), (2056, False)):
        swiglu_case(args, width, separate)


def swiglu_case(args, width, separate):
    e, cap, d = 16, 2048, 2048
    data = torch.randn((e, cap, 2 * width), device="cuda", dtype=torch.bfloat16)
    counts = torch.zeros(e, device="cuda", dtype=torch.int32)
    rows = torch.arange(cap, device="cuda")[None, :]
    flag = envs.SGLANG_HCU_COMPACT_SWIGLU_QUANT
    with flag.override(False):
        a, out_a = capture(lambda: ops.swiglu(data, counts, separate_quant=separate))
    with flag.override(True):
        b, out_b = capture(lambda: ops.swiglu(data, counts, separate_quant=separate))

    def replay(nums, label):
        counts.copy_(torch.tensor(nums, dtype=counts.dtype))
        active = rows < counts[:, None].clamp(0, cap)
        for out in (out_a, out_b):
            out[0].fill_(-99)
            out[1].fill_(-99)
        a.replay()
        b.replay()
        for i, (base, fused) in enumerate(zip(out_a, out_b)):
            bits_equal(base, fused, f"{label} output {i}")
            if (fused[~active] != -99).any().item():
                raise AssertionError(f"{label} touched padding")
        if (out_b[1][active] == -99).any().item():
            raise AssertionError(f"{label} skipped valid rows")

    data[0, 0].zero_()
    data[0, 1, :3] = torch.tensor(
        [float("nan"), float("inf"), -float("inf")], device="cuda", dtype=data.dtype
    )
    replay([cap, -1, cap + 1] + [0] * (e - 3), "cap/overflow/nonfinite")
    replay([0] * e, "all empty")
    data[0, :2].normal_()
    replay([cap] * e, "full")
    if separate or width != d:
        check_symbols(b, ("w3_swiglu_compact",))
        return
    for m in range(1, 49) if args.exhaustive else (1, 4, 6, 12, 18, 24):
        n = 8 * m
        for kind, nums in (
            ("balanced", [n // e + (i < n % e) for i in range(e)]),
            ("skewed", [0] * (e - 1) + [n]),
        ):
            label = f"swiglu/{m}/{kind}"
            data[-1, :n].normal_()
            replay(nums, label)
            abba(
                args,
                label,
                (a, b),
                (("w3_swiglu_int8",), ("w3_swiglu_compact",)),
                n * (5 * d + 4),
                5 * n * d,
            )


def qlora(args):
    from lightop import op
    from lightop.quant import per_token_quant_int8

    d = 2048
    for m in range(1, 49 if args.exhaustive else 25):
        packed = torch.randn((m, 2624), device="cuda", dtype=torch.bfloat16)
        x = packed[:, :d]
        w = torch.randn(d, device="cuda", dtype=x.dtype)

        def baseline(x=x, w=w):
            normalized = x.new_empty(x.shape)
            op.rms_norm_opt(normalized, x.contiguous(), w, args.eps)
            return normalized, *per_token_quant_int8(normalized)

        a, out_a = capture(baseline)
        b, out_b = capture(lambda x=x, w=w: ops.qlora_rms_int8(x, w, args.eps))
        label = f"qlora/{m}"
        for bad in (float("nan"), float("inf"), -float("inf")):
            for target in (x, w):
                packed.fill_(1)
                w.fill_(1)
                target[..., -1] = bad
                out_b[2].zero_()
                b.replay()
                if not torch.isnan(out_b[2]).all().item():
                    raise AssertionError(f"{label} swallowed {bad} in {'input' if target is x else 'weight'}")
        for kind in ("zero", "tiny", "ties", "random"):
            packed.normal_()
            w.normal_()
            if kind == "zero":
                x.zero_()
            elif kind == "tiny":
                x.mul_(1e-16)
            elif kind == "ties":
                x.fill_(1)
                w.fill_(0.5)
                w[0] = 127
                w[1] = 1.5
                w[2] = 2.5
            before = packed.clone()
            for outputs in (out_a, out_b):
                outputs[2].fill_(-1)
            a.replay()
            b.replay()
            if not (torch.isfinite(out_b[2]) & (out_b[2] > 0)).all().item():
                raise AssertionError(f"{label}/{kind} missing or non-positive scales")
            bits_equal(packed, before, "packed Q/KV")
            for key, base, fused in zip(("bf16", "int8", "scale"), out_a, out_b):
                bits_equal(base, fused, f"{label}/{kind}/{key}")
        abba(
            args,
            label,
            (a, b),
            (("fused_rms_kernel_opt_1pass", "_per_token_quant_int8"), ("glm_qlora_rms_int8",)),
            m * (5 * d + 4) + 2 * d,
            5 * m * d,
        )


def swa_reference(table, req, pos, valid, pages, width, mapping):
    prefix = torch.where(valid[:, None] & (pages > 0), pages, -1)
    cols = pos[:, None] + torch.arange(1 - width, 1, device=table.device)
    rows = req.long()[:, None]
    live = valid[:, None] & (rows >= 0) & (rows < table.size(0))
    inside = live & (cols >= 0) & (cols < table.size(1))
    slots = table[rows.clamp(0, table.size(0) - 1), cols.clamp(0, table.size(1) - 1)]
    mapped = mapping[slots.long().clamp(0, mapping.numel() - 1)]
    keep = inside & (slots > 0) & (slots < mapping.numel()) & (mapped > 0)
    return prefix, torch.where(keep, mapped, -1).int()


def swa(args):
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    from hcu_sglang.glm54.attention import _swa_mapping

    for m in range(1, 49) if args.exhaustive else (1, 4, 6, 12, 18, 24):

        def ints(*shape):
            return torch.randint(-2, 8192, shape, device="cuda", dtype=torch.int32)

        table = ints(m, 1024)
        req = torch.arange(m, device="cuda", dtype=torch.int32)
        pos = torch.full((m,), 1023, device="cuda", dtype=torch.int64)
        valid = torch.ones(m, device="cuda", dtype=torch.bool)
        pages = ints(m, 2048)
        pool = object.__new__(SWAKVPool)
        for dtype in (torch.int32, torch.int64):
            mapping = pool.full_to_swa_index_mapping = ints(8192).to(dtype)
            if _swa_mapping(pool, table) is not mapping:
                raise AssertionError("real SWA pool failed the fast-path gate")
            for width in (0, 128, 512):
                inputs = (table, req, pos, valid, pages, width)

                def baseline(inputs=inputs, pool=pool):
                    prefix, window = ops.slots(*inputs)
                    sw = pool.translate_loc_from_full_to_swa(window.clamp_min(0))
                    return prefix, sw.masked_fill((window <= 0) | (sw <= 0), -1).int()

                a, out_a = capture(baseline)
                b, out_b = capture(
                    lambda inputs=inputs, mapping=mapping: ops.slots(*inputs, mapping)
                )
                label = f"swa/{m}/{width}/{dtype}"
                for position in (-1, 0, 512, 1024, 1023):
                    pos.fill_(position)
                    req[0] = -1 if position == -1 else 0
                    valid.fill_(position != 512)
                    table.random_(-2, 8192)
                    mapping.random_(-2, 8192)
                    table[:, -6:] = table.new_tensor([-1, 0, 1, 2, 3, 3])
                    mapping[:4] = mapping.new_tensor([11, 0, -1, 23])
                    if dtype == torch.int64 and position == 1023:
                        mapping[3] = 2**31
                    if m > 1 and position == 1024:
                        req[1] = m
                    elif m > 1:
                        req[1] = 1
                    a.replay()
                    b.replay()
                    reference = swa_reference(*inputs, mapping)
                    for key, ref, base, fused in zip(
                        ("prefix", "window"), reference, out_a, out_b, strict=True
                    ):
                        bits_equal(ref, base, f"{label}/{position}/{key}/baseline")
                        bits_equal(ref, fused, f"{label}/{position}/{key}/fused")
                if width:
                    table[0, -1] = mapping.numel()
                    b.replay()
                    if out_b[1][0, -1].item() != -1:
                        raise AssertionError("out-of-bounds mapping")
                    table[0, -1] = 3
                    abba(
                        args,
                        label,
                        (a, b),
                        (("wave1_loop_slots",), ("glm_loop_slots_swa",)),
                        m * (2048 * 8 + width * (8 + mapping.element_size()) + 13),
                        0,
                    )


def main():
    parser = argparse.ArgumentParser(description="GLM54 HIP Graph bit checks and ABBA")
    parser.add_argument("--op", choices=["all", *SOURCES], default="all")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--exhaustive", action="store_true", help="sweep M=1..48")
    args = parser.parse_args()
    if args.rounds < 9 or args.repeat < 1:
        parser.error("need at least 9 rounds and 1 repeat")
    global torch, envs, ops
    sys.path.insert(0, str(ROOT))
    import torch
    from sglang.srt.environ import envs

    from hcu_sglang.environ import register_envs

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("HIP required")
    register_envs()
    from hcu_sglang.glm54 import ops
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = props.gcnArchName.split(":")[0]
    selected = list(SOURCES) if args.op == "all" else [args.op]
    if "qlora" in selected and arch != "gfx938":
        raise RuntimeError("QLoRA requires the GLM Loop gfx938 norm path")
    if args.build:
        build(selected, arch)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "hip": torch.version.hip,
                "arch": arch,
                "cu": props.multi_processor_count,
                "args": vars(args),
            }
        )
    )
    torch.manual_seed(33)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for name in selected:
            {"swiglu": swiglu, "qlora": qlora, "swa": swa}[name](args)
    print("PASS", selected, flush=True)


if __name__ == "__main__":
    main()
