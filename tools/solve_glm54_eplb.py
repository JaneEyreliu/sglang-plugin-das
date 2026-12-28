# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcu_sglang.eplb import glm54 as g


def read_steps(directory):
    paths = sorted(directory.glob("step*-rank*.json"))
    if not paths:
        raise ValueError("No GLM-5.4 step dumps")
    for prefix, files in groupby(paths, key=lambda p: p.name.split("-")[0]):
        step = int(prefix[4:])
        batch = []
        for rank, path in enumerate(files):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["step"] != step or data["rank"] != rank:
                raise ValueError(f"Missing or inconsistent rank in {path}")
            batch.append(data)
        if len(batch) != g.RANKS:
            raise ValueError(f"Incomplete EP group at {prefix}")
        yield batch


def loads(directory, a, b, c):
    calls = [[] for _ in range(g.PHYSICAL)]
    totals = np.zeros((g.PHYSICAL, 2, g.EXPERTS), dtype=np.int64)
    pairs = np.zeros((g.PHYSICAL, g.EXPERTS, g.EXPERTS))
    left, right = np.triu_indices(g.TOP_K, 1)
    for batch in read_steps(directory):
        chunks = [0] * len(g.SLOTS)
        for records in zip(*(d["records"] for d in batch), strict=True):
            slot = records[0]["layer"]
            if type(slot) is not int or not g.DENSE <= slot < len(g.SLOTS):
                raise ValueError("Invalid MoE slot")
            physical = g.SLOTS[slot]
            for r in records:
                if (
                    (r["layer"], r["physical"], r["chunk"])
                    != (slot, physical, chunks[slot])
                    or r["epoch"] != records[0]["epoch"]
                    or r["launch_cap"] != records[0]["launch_cap"]
                    or len(r["rows"]) != g.LOCAL
                    or any(type(n) is not int or n < 0 for n in r["rows"])
                    or r["tiles"] != [(n + g.TILE - 1) // g.TILE for n in r["rows"]]
                ):
                    raise ValueError(
                        f"Invalid or misaligned rank counters at slot {slot}"
                    )
            chunks[slot] += 1
            rows = np.asarray([r["rows"] for r in records]).ravel()
            tiles = np.asarray([r["tiles"] for r in records]).ravel()
            totals[physical, 0] += rows
            totals[physical, 1] += tiles
            calls[physical].append(a * rows + b * tiles)
        if not all(chunks[g.DENSE :]):
            raise ValueError("Expected all 103 logical MoE slots in each step")
        if c:
            for slot in range(g.DENSE, len(g.SLOTS)):
                samples = [s for d in batch for s in d["samples"][str(slot)]]
                if not samples:
                    continue
                ids = np.asarray(samples)
                if (
                    ids.shape != (len(samples), g.TOP_K)
                    or ids.dtype.kind != "i"
                    or ids.min() < -1
                    or ids.max() >= g.EXPERTS
                ):
                    raise ValueError("Invalid Top8 samples")
                u, v = ids[:, left], ids[:, right]
                valid = (u >= 0) & (v >= 0) & (u != v)
                u, v = u[valid], v[valid]
                matrix = pairs[g.SLOTS[slot]]
                np.add.at(matrix, (u, v), c * g.SAMPLE_STRIDE)
                np.add.at(matrix, (v, u), c * g.SAMPLE_STRIDE)
    return calls, pairs, totals


def costs(groups, weights, pairs):
    return (
        weights[groups].sum(1)
        + pairs[groups[:, :, None], groups[:, None, :]].sum((1, 2)) / 2
    )


def lpt(weights, pairs):
    groups = np.empty((g.RANKS, g.LOCAL), dtype=int)
    sizes = np.zeros(g.RANKS, dtype=int)
    work = np.zeros(g.RANKS)
    affinity = np.zeros((g.RANKS, g.EXPERTS))
    for expert in np.argsort(-weights, kind="stable"):
        score = work + affinity[:, expert]
        score[sizes == g.LOCAL] = np.inf
        rank = score.argmin()
        groups[rank, sizes[rank]] = expert
        sizes[rank] += 1
        work[rank] = score[rank] + weights[expert]
        affinity[rank] += pairs[expert]
    return groups


def two_opt(groups, weights, pairs):
    groups = groups.copy()
    swaps = 0
    while True:
        work = costs(groups, weights, pairs)
        hot = work.argmax()
        affinity = pairs[groups].sum(1)
        x = groups[hot, :, None]
        y = groups.ravel()
        owner = np.arange(g.EXPERTS) // g.LOCAL
        shared = pairs[x, y]
        new_hot = (
            work[hot]
            + weights[y]
            - weights[x]
            + affinity[hot, y]
            - affinity[hot, x]
            - shared
        )
        new_other = (
            work[owner]
            + weights[x]
            - weights[y]
            + affinity[owner, x]
            - affinity[owner, y]
            - shared
        )
        peaks = np.maximum(new_hot, new_other)
        peaks[:, owner == hot] = np.inf
        i, j = np.unravel_index(peaks.argmin(), peaks.shape)
        if peaks[i, j] >= work[hot] - 1e-10 * max(1, work[hot]):
            return groups, swaps
        groups[hot, i], groups.flat[j] = groups.flat[j], groups[hot, i]
        swaps += 1


def solve(directory, a=1.0, b=16.0, c=0.01, barrier_ms=614.85):
    params = np.array([a, b, c, barrier_ms])
    if not np.isfinite(params).all() or min(params) < 0 or a + b == 0:
        raise ValueError(
            "Expected finite nonnegative costs and positive row or tile cost"
        )
    calls, pairs, totals = loads(directory, a, b, c)
    base = np.arange(g.EXPERTS).reshape(g.RANKS, g.LOCAL)
    mapping = [base.ravel().tolist() for _ in range(g.DENSE)]
    layers = []
    gaps = np.zeros(2)
    for physical in range(g.DENSE, g.PHYSICAL):
        matrix = pairs[physical]
        chunks = np.stack(calls[physical])
        weights = chunks.sum(0)
        initial = lpt(weights, matrix)
        candidate, swaps = two_opt(initial, weights, matrix)
        before, greedy, after = [
            costs(groups, weights, matrix).max()
            for groups in (base, initial, candidate)
        ]
        if after >= before:
            candidate, after = base, before
        mapping.append(candidate.ravel().tolist())
        for i, groups in enumerate((base, candidate)):
            work = chunks[:, groups].sum(2)
            gaps[i] += (work.max(1) - work.mean(1)).sum()
        layers.append(
            {
                "physical": physical,
                "rows": totals[physical, 0].tolist(),
                "tiles": totals[physical, 1].tolist(),
                "chunks": len(chunks),
                "before": before,
                "lpt": greedy,
                "after": after,
                "swaps": swaps,
                "reduction_pct": 100 * (1 - after / before) if before else 0,
            }
        )
    g.expand_map(mapping)
    before = sum(row["before"] for row in layers)
    after = sum(row["after"] for row in layers)
    report = {
        "a": a,
        "b": b,
        "c": c,
        "sum_peak_reduction_pct": 100 * (1 - after / before) if before else 0,
        "chunk_gap_before_after": gaps.tolist(),
        "baseline_barrier_ms": barrier_ms,
        "estimated_barrier_saved_ms": barrier_ms * (1 - gaps[1] / gaps[0])
        if gaps[0]
        else None,
        "layers": layers,
    }
    return {"physical_to_logical_map": mapping}, report


def main():
    parser = argparse.ArgumentParser(description="Solve static GLM-5.4 EP8 placement")
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eplb_map.json"))
    parser.add_argument("--report", type=Path, default=Path("eplb_report.json"))
    parser.add_argument("--a", type=float, default=1.0, help="row cost")
    parser.add_argument("--b", type=float, default=16.0, help="BM128 tile cost")
    parser.add_argument(
        "--c", type=float, default=0.01, help="same-owner Top8 pair cost"
    )
    parser.add_argument("--barrier-ms", type=float, default=614.85)
    args = parser.parse_args()
    if args.output.resolve() == args.report.resolve():
        parser.error("Use separate map and report files")
    mapping, report = solve(args.dump_dir, args.a, args.b, args.c, args.barrier_ms)
    for path, data in ((args.output, mapping), (args.report, report)):
        path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "layers"}))


if __name__ == "__main__":
    main()
