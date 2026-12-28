# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import ctypes
import hashlib
import importlib.util
import inspect
import json
import os
import re
import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

K, CAP = 2048, 6144
CASES = ("normal", "tie", "skew17", "under", "over")
CURRENT = Path(__file__).resolve().parents[1] / "hcu_sglang/glm54/topk.py"


def load_version(label, path, pivot=False, sample_mode=0):
    path = path.resolve()
    os.environ["SGLANG_HCU_TOPK_FILTER_PIVOT"] = str(int(pivot))
    os.environ["SGLANG_HCU_TOPK_SAMPLE_MODE"] = str(sample_mode)
    spec = importlib.util.spec_from_file_location(f"bench_topk_{label}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    lib = path.parent / "lib/indexer_topk_v3.so"
    print(
        json.dumps(
            {
                "version": label,
                "source": path.name,
                "library": lib.name,
                "sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
            }
        )
    )
    return module


def reserve(module, scores):
    allocate = module.GlmTopKWorkspace.reserve
    options = (
        {"output_slots": 0} if "output_slots" in inspect.signature(allocate).parameters else {}
    )
    return allocate(scores.device, *scores.shape, **options)


def sample_columns(n, mode):
    if mode == 0:
        return (np.arange(16)[:, None] * n // 16 + np.arange(256)).ravel()
    strata = np.arange(64)[:, None]
    base = strata * n // 64 if mode == 1 else (2 * strata + 1) * n // 128 - 32
    return (base + np.arange(64)).ravel()


def make_case(case, rows, width, seed, sample_mode=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, width), dtype=np.float32)
    lengths = np.full(rows, width, np.int32)
    starts = np.zeros(rows, np.int32)
    mid = width // 2
    if case == "tie":
        x.fill(0)
    elif case == "skew17":
        cols = np.arange(width)
        x[:, (cols - mid) % 100 < 17] = 32
        high = cols[(cols - mid) % 100 >= 17]
        x[:, high[np.linspace(0, high.size - 1, 1023, dtype=int)]] = 64
    elif case == "under":
        sample = sample_columns(width, sample_mode)
        x[:, sample] = 10000 + np.arange(sample.size)
        x[:, mid] = 20000
    elif case == "over":
        x.fill(1)
        x[:, mid] = -1
    elif case == "mixed":
        for r in range(rows):
            shift = r % 4
            starts[r] = shift
            n = lengths[r] = (
                width - shift - 3,
                width - shift,
                K - 1,
                width - shift,
                0,
                CAP,
                K,
                width - shift - 1,
            )[r % 8]
            row = x[r, shift : shift + n]
            if r % 8 == 0:
                row.fill(-0.0)
                row[::41] = 0.0
                row[-1] = np.inf
            elif r % 8 == 1:
                row.fill(-np.inf)
            elif r % 8 in (2, 5, 6):
                row[::17] = -np.inf
                row[::33] = np.nan
            elif r % 8 == 3:
                row[::2] = np.nan
                row[n // 2] = np.nan
    elif case != "normal":
        raise ValueError(case)
    return x, lengths, starts


def expected(x, lengths, starts):
    raw = np.full((len(x), K), -1, np.int32)
    hits = np.zeros(len(x), bool)
    for r, (n, start) in enumerate(zip(lengths, starts, strict=True)):
        row = x[r, start : start + n]
        if n > CAP:
            pivot = row[n // 2]
            if not np.isnan(pivot) and pivot != -np.inf:
                gt = np.count_nonzero(row > pivot)
                hits[r] = gt < K <= gt + np.count_nonzero(row == pivot)
        ids = np.flatnonzero((row != -np.inf) & ~np.isnan(row))
        if len(ids) >= K:
            cut = np.partition(row[ids], -K)[-K]
            higher = np.flatnonzero(row > cut)
            equal = np.flatnonzero(row == cut)[: K - len(higher)]
            ids = np.sort(np.concatenate((higher, equal)))
        else:
            nan = np.flatnonzero(np.isnan(row))[: K - len(ids)]
            ids = np.sort(np.concatenate((ids, nan)))
        raw[r, : len(ids)] = ids
    return raw, hits


def mtp_layout(allocation_width, lengths, starts):
    n = np.asarray(lengths, dtype=np.int64)
    offset = np.asarray(starts, dtype=np.int64)
    if (
        n.ndim != 1 or not len(n) or len(n) % 6 or n.shape != offset.shape
        or not 0 < allocation_width <= 2**31 - 1
        or np.any(n < 1) or np.any(offset < 0)
        or np.any(n > allocation_width) or np.any(offset > allocation_width - n)
    ):
        raise ValueError("MTP needs six valid lengths and starts per request")
    req = np.repeat(np.arange(len(n) // 6, dtype=np.int32)[::-1], 6)
    return n.astype(np.int32), offset.astype(np.int32), req


def window_case(case, allocation_width, lengths, starts, seed, sample_mode):
    scores = np.full((len(lengths), allocation_width), np.inf, dtype=np.float32)
    for i, (n, start) in enumerate(zip(lengths.tolist(), starts.tolist(), strict=True)):
        row = scores[i, start : start + n]
        row[:] = make_case(case, 1, n, seed + i, sample_mode)[0][0]
        if case == "normal":
            row[::37] = -np.inf
    return scores


def capture(torch, module, scores, vectors, stream, diagnostic, trace=False):
    rows = len(scores)
    workspace = reserve(module, scores)
    out = torch.empty((rows, K), device=scores.device, dtype=torch.int32)
    raw = torch.empty_like(out) if diagnostic else None
    record = torch.empty_like(vectors["lengths"])
    args = dict(**vectors, workspace=workspace, out=out, raw=raw, record=record)
    if "trace" in inspect.signature(module.glm_top2048).parameters:
        args["trace"] = trace
    elif trace:
        raise RuntimeError("The candidate must expose explicit TopK tracing")
    for _ in range(3):
        module.glm_top2048(scores, **args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        module.glm_top2048(scores, **args)
    return SimpleNamespace(
        graph=graph, workspace=workspace, out=out, raw=raw, record=record, trace=trace
    )


def check_symbols(torch, run, label, pivot, mode):
    from torch.profiler import ProfilerActivity, profile

    if run.raw is not None or run.trace:
        raise AssertionError("Profile the uninstrumented ABBA graph")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run.graph.replay()
        torch.cuda.synchronize()
    observed = [
        match.group() for event in prof.events()
        if str(event.device_type).split(".")[-1] in ("CUDA", "HIP")
        for match in re.finditer(r"\bw3_topk_(?:filter|collect)\w*", event.name)
    ]
    suffix = ("", "_64x64", "_64x64_mid")[mode]
    filt = "w3_topk_filter" + ("_pivot" if pivot else "") + suffix
    collect = "w3_topk_collect" + ("_pivot" if pivot else "" if label == "v2" else "_histogram")
    if sorted(observed) != sorted([filt, collect]):
        raise AssertionError(f"{label} expected {filt}, {collect}, observed {observed}")
    return observed


def counters(torch, lib):
    torch.cuda.synchronize()
    values = []
    for read in (lib.topk_pivot_rows, lib.topk_histogram_rows, lib.topk_shortlist_rows):
        read.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
        read.restype = ctypes.c_int
        value = ctypes.c_ulonglong()
        if read(ctypes.byref(value)):
            raise RuntimeError("TopK counter read failed")
        values.append(value.value)
    slow = (ctypes.c_ulonglong * 2)()
    lib.topk_slow_counts.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    lib.topk_slow_counts.restype = ctypes.c_int
    if lib.topk_slow_counts(slow):
        raise RuntimeError("TopK underflow/overflow counter read failed")
    return np.array([*values, *slow], dtype=np.int64)


def check(torch, lib, graphs, case, raw, mapped, lengths, hits, pivot, mode):
    before = counters(torch, lib)
    records = {}
    for label, run in graphs.items():
        if label in ("v2", "v2_timed") and case == "mixed":
            continue
        run.out.fill_(-2)
        run.record.fill_(-2)
        if run.raw is not None:
            run.raw.fill_(-2)
        run.graph.replay()
        np.testing.assert_array_equal(run.out.cpu().numpy(), mapped, err_msg=label)
        if run.raw is not None:
            np.testing.assert_array_equal(run.raw.cpu().numpy(), raw, err_msg=label)
        current = run.record.cpu().numpy()
        key = mode if label.startswith("v33") else 0
        np.testing.assert_array_equal(current, records.setdefault(key, current), err_msg=label)
    counts = records[mode]
    delta = counters(torch, lib) - before
    if not pivot:
        hits = np.zeros_like(hits)
    under = (lengths > CAP) & (counts < K)
    over = (lengths > CAP) & (counts > CAP)
    radix = (under | over) & ~hits
    shortlist = (lengths > K) & ~hits & ~radix
    np.testing.assert_array_equal(
        delta,
        [hits.sum(), radix.sum(), shortlist.sum(), (under & radix).sum(), (over & radix).sum()],
        err_msg=case,
    )
    if pivot and case in ("tie", "skew17") and not hits[lengths > CAP].all():
        raise AssertionError(f"{case} must hit the bitmap branch on every row")
    if case == "under" and not (under & radix).all():
        raise AssertionError("Underflow case did not reach radix")
    if case == "over" and not (over & radix).all():
        raise AssertionError("Overflow case did not reach radix")
    return {
        "pivot": int(delta[0]),
        "radix": int(delta[1]),
        "shortlist": int(delta[2]),
        "under": int(delta[3]),
        "over": int(delta[4]),
    }


def abba(torch, a, b, args):
    def measure(run):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            run.graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / args.iters

    for _ in range(args.warmup):
        a.graph.replay()
        b.graph.replay()
    samples = [[measure(run) for run in (a, b, b, a)] for _ in range(args.rounds)]
    old = median(t for row in samples for t in (row[0], row[3]))
    new = median(t for row in samples for t in (row[1], row[2]))
    return {"abba_us": samples, "a_us": old, "b_us": new, "speedup": old / new}


def run_shape(torch, versions, lib, stream, rows, width, args, pivot, mode, layout=None):
    scores = torch.zeros((rows, width), device="cuda", dtype=torch.float32)
    page_size = 64
    cols = (width + page_size - 1) // page_size
    if layout is None:
        requests = np.roll(np.arange(rows, dtype=np.int32), 1)
        lengths = np.full(rows, width, np.int32)
        starts = np.zeros(rows, np.int32)
    else:
        lengths, starts, requests = layout
    page_rows = int(requests.max()) + 1
    pages = np.arange(page_rows * cols, 0, -1, dtype=np.int32).reshape(page_rows, cols)
    vectors = {
        "lengths": torch.as_tensor(lengths, device="cuda"),
        "starts": torch.as_tensor(starts, device="cuda"),
        "pages": torch.as_tensor(pages, device="cuda"),
        "page_size": page_size,
        "requests": torch.as_tensor(requests, device="cuda"),
    }
    timed = {k: capture(torch, m, scores, vectors, stream, False) for k, m in versions.items()}
    checks = {
        k: capture(torch, m, scores, vectors, stream, True, k == "v33") for k, m in versions.items()
    }
    checks.update({k + "_timed": v for k, v in timed.items()})
    symbols = {
        k: check_symbols(torch, run, k, k == "v33" and pivot, mode if k == "v33" else 0)
        for k, run in timed.items()
    }
    min_length = width if layout is None else int(lengths.min())
    for case in ("mixed", *args.cases):
        if case in ("under", "over", "skew17") and min_length <= 8192:
            continue
        if layout is None:
            x, lengths, starts = make_case(case, rows, width, args.seed, mode)
        else:
            lengths, starts, _ = layout
            if case == "mixed":
                starts = np.minimum(width - lengths, np.arange(rows, dtype=np.int32) % 4)
            x = window_case(
                "normal" if case == "mixed" else case, width, lengths, starts,
                args.seed + int(case == "mixed"), mode,
            )
        scores.copy_(torch.from_numpy(x))
        vectors["lengths"].copy_(torch.from_numpy(lengths))
        vectors["starts"].copy_(torch.from_numpy(starts))
        raw, hits = expected(x, lengths, starts)
        pg = pages[requests[:, None], raw // page_size]
        mapped = np.where(raw < 0, -1, pg * page_size + raw % page_size)
        paths = check(torch, lib, checks, case, raw, mapped, lengths, hits, pivot, mode)
        report = dict(
            rows=rows, allocation_width=width, case=case, sample_mode=mode, filter_pivot=pivot,
            lengths=lengths.tolist(), starts=starts.tolist(), timed_symbols=symbols, **paths,
        )
        if case != "mixed":
            for label, a in timed.items():
                if label != "v33":
                    metrics = abba(torch, a, timed["v33"], args)
                    for side in ("a", "b"):
                        metrics[side + "_input_GBps"] = int(lengths.sum()) * 4 / (
                            1000 * metrics[side + "_us"]
                        )
                    report[label + "_vs_v33"] = metrics
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description="PAGED GLM TopK HIP Graph parity and ABBA")
    parser.add_argument("--v2", type=Path, help="v2 glm54/topk.py with sibling lib directory")
    parser.add_argument(
        "--v32", type=Path, default=CURRENT, help="v3.2 topk.py (default current OFF)"
    )
    parser.add_argument("--v33", type=Path, default=CURRENT)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 4, 6, 12, 18, 24])
    parser.add_argument("--widths", nargs="+", type=int, default=[131072, 262144])
    parser.add_argument("--allocation-width", type=int, default=264320)
    parser.add_argument("--lengths", nargs="+", type=int, default=list(range(131073, 131079)))
    parser.add_argument("--starts", nargs="+", type=int)
    parser.add_argument("--sample-modes", nargs="+", type=int, choices=range(3), default=range(3))
    parser.add_argument("--filter-pivots", nargs="+", type=int, choices=(0, 1), default=(0, 1))
    parser.add_argument("--mtp-only", action="store_true")
    parser.add_argument("--mtp-requests", type=int, default=1, help="repeat six-row layout, 86 gives 516 rows")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seed", type=int, default=1954)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.widths) <= CAP or min(*args.rows, args.iters, args.rounds) <= 0:
        parser.error("Use widths > 6144 and positive batch sizes, iterations and rounds")
    if args.mtp_requests <= 0 or (args.mtp_requests != 1 and len(args.lengths) != 6):
        parser.error("--mtp-requests requires one six-row template and a positive count")
    starts = args.starts or [0] * len(args.lengths)
    layout = mtp_layout(
        args.allocation_width, args.lengths * args.mtp_requests, starts * args.mtp_requests
    )
    import torch

    if not torch.version.hip:
        raise RuntimeError("HIP PyTorch required")
    os.environ.update(RSI_TRACE_TOPK="0", SGLANG_HCU_PREFILL_COUNTS="0")
    versions = {"v32": load_version("v32", args.v32)}
    if args.v2:
        versions["v2"] = load_version("v2", args.v2)
    lib = ctypes.CDLL(str(args.v33.resolve().parent / "lib/indexer_topk_v3.so"))
    print("CU", torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in args.sample_modes:
            for pivot in args.filter_pivots:
                versions["v33"] = load_version("v33", args.v33, pivot, mode)
                run_shape(
                    torch, versions, lib, stream, len(layout[0]), args.allocation_width,
                    args, pivot, mode, layout,
                )
                if not args.mtp_only:
                    for width in args.widths:
                        for rows in args.rows:
                            run_shape(torch, versions, lib, stream, rows, width, args, pivot, mode)


if __name__ == "__main__":
    main()
