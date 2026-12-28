# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from tools.bench_v33_topk import (
        CAP, CASES, CURRENT, K, check_symbols, expected, make_case, mtp_layout, reserve, window_case,
    )


def keys(x):
    bits = x.view(np.uint32).copy()
    bits[x == 0] = 0
    result = np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))
    result[np.isnan(x)] = 1
    result[x == -np.inf] = 0
    return result


def sample_cut(k, mode=0):
    n = len(k)
    if mode == 0:
        sample = k[np.arange(16)[:, None] * n // 16 + np.arange(256)]
    else:
        offset = 0 if mode == 1 else 0.5
        base = ((np.arange(64) + offset) * n / 64).astype(int) - int(64 * offset)
        sample = k[base[:, None] + np.arange(64)]
    rank = (3584 * 4096 + n - 1) // n
    cut = 0
    for bit in range(31, 11, -1):
        probe = cut | (1 << bit)
        if np.count_nonzero(sample >= probe) >= rank:
            cut = probe
    return cut


def radix(k):
    pivot = k[len(k) // 2]
    higher = np.count_nonzero(k > pivot)
    if pivot and higher < K <= higher + np.count_nonzero(k == pivot):
        cut, need = pivot, K - higher
    else:
        cut, need, mask = 0, K, 0
        for shift in (24, 16, 8, 0):
            bins = (k[(k & mask) == cut] >> shift) & 255
            prefix = np.cumsum(np.bincount(bins, minlength=256)[::-1])
            index = int(np.searchsorted(prefix, need))
            previous = int(prefix[index - 1]) if index else 0
            cut |= (255 - index) << shift
            mask |= 255 << shift
            if prefix[index] == need:
                return np.flatnonzero((k != 0) & (k >= cut))
            need -= previous
    ties = np.flatnonzero((k != 0) & (k == cut))[:need]
    return np.sort(np.concatenate((np.flatnonzero(k > cut), ties)))


def pack(values):
    padded = np.zeros((len(values) + 63) // 64 * 64, dtype=bool)
    padded[: len(values)] = values
    return np.packbits(padded, bitorder="little").view("<u4")


def filter_parts(x, width, split, mode=0):
    n = len(x)
    span = ((n + 63) // 64 + split - 1) // split * 64
    maps = np.full((2, (width + 63) // 64 * 2), 0xFFFFFFFF, dtype="<u4")
    counts = np.zeros((split, 2), dtype=np.int64)
    cut = sample_cut(keys(x), mode)
    pivot = x[n // 2]
    valid = not np.isnan(pivot) and pivot != -np.inf
    candidates = []
    for part in reversed(range(split)):
        begin = span * part
        row = x[begin : begin + span]
        if not len(row):
            continue
        for channel, mask in enumerate(((row > pivot) & valid, (row == pivot) & valid)):
            words = pack(mask)
            maps[channel, begin // 32 : begin // 32 + len(words)] = words
            counts[part, channel] = np.count_nonzero(mask)
        local = keys(row)
        keep = np.flatnonzero((local >= cut) & (local != 0))
        wave, idx = np.divmod(keep, 256)
        j, lane = np.divmod(idx, 64)
        order = np.lexsort((j, lane, wave))
        candidates.append(begin + (wave * 256 + lane + j * 64)[order])
    return np.concatenate(candidates), counts, maps, span // 32


def collect(n, counts, maps, span):
    parts = (len(counts) + 7) // 8
    waves = np.zeros((8, 2), dtype=np.int64)
    for w in range(8):
        waves[w] = counts[w * parts : (w + 1) * parts].sum(axis=0)
    before = waves.cumsum(axis=0) - waves
    total_gt, total_eq = waves.sum(axis=0)
    if total_gt >= K or total_gt + total_eq < K:
        return None
    need = K - total_gt
    result = np.full(K, -1, dtype=np.int32)
    for w, (gt, eq) in enumerate(waves):
        base = before[w, 0] + min(before[w, 1], need)
        left = min(eq, max(0, need - before[w, 1]))
        limit = base + gt + left
        end = min((w + 1) * parts * span, (n + 31) // 32)
        for j in range(w * parts * span, end, 64):
            if base == limit:
                break
            words, ties = maps[:, j : min(j + 64, end)].copy()
            if left:
                lens = np.unpackbits(ties.view(np.uint8)).reshape(-1, 32).sum(1, dtype=np.int64)
                incl = lens.cumsum()
                ties[incl - lens >= left] = 0
                for i in np.flatnonzero((incl > left) & (incl - lens < left)):
                    rest = int(ties[i])
                    for _ in range(left - incl[i] + lens[i]):
                        rest &= rest - 1
                    ties[i] ^= rest
                words |= ties
                left -= min(left, incl[-1])
            bits = np.unpackbits(words.view(np.uint8), bitorder="little").reshape(-1, 32)
            lens = bits.sum(1, dtype=np.int64)
            positions = base + lens.cumsum() - lens
            lanes, cols = np.nonzero(bits)
            rank = np.arange(len(cols)) - (lens.cumsum() - lens)[lanes]
            result[positions[lanes] + rank] = (j + lanes) * 32 + cols
            base += len(cols)
        if base != limit:
            raise AssertionError("Bitmap and shard counts disagree")
    return result


def run_model(x, width, split, mode=0, pivot=True):
    k = keys(x)
    n = len(x)
    if n <= CAP:
        ids = np.flatnonzero(k)
        count, branch = (len(ids), "short") if n <= K else (n, "register")
    else:
        candidates, counts, maps, span = filter_parts(x, width, split, mode)
        reference = np.flatnonzero((k >= sample_cut(k, mode)) & (k != 0))
        np.testing.assert_array_equal(np.sort(candidates), reference)
        ids = collect(n, counts, maps, span) if pivot else None
        count = len(candidates)
        if ids is not None:
            return ids, count, "pivot"
        if K <= count <= CAP:
            ids, branch = candidates, "register"
        else:
            ids, branch = radix(k), "radix"
    if branch == "register":
        order = np.lexsort((ids, ~k[ids]))
        ids = np.sort(ids[order[:K]])
    result = np.full(K, -1, dtype=np.int32)
    result[: len(ids)] = ids
    return result, count, branch


def load_runtime(enabled, mode=0, diag=False):
    spec = importlib.util.spec_from_file_location("v33_topk", CURRENT)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module, "torch": Mock()}), patch.dict(os.environ):
        os.environ.pop("SGLANG_HCU_TOPK_FILTER_PIVOT", None)
        os.environ["SGLANG_HCU_TOPK_SAMPLE_MODE"] = str(mode)
        os.environ["SGLANG_HCU_PREFILL_COUNTS"] = str(int(diag))
        os.environ.pop("RSI_TRACE_TOPK", None)
        if enabled:
            os.environ["SGLANG_HCU_TOPK_FILTER_PIVOT"] = "1"
        spec.loader.exec_module(module)
    return module


@unittest.skipIf(np is None, "Offline TopK model requires NumPy")
class FilterPivotTest(unittest.TestCase):
    def compare(self, x, lengths, starts, cu):
        rows, width = x.shape
        split = 1
        while rows * split < cu and width // split >= 32768:
            split *= 2
        ref, hits = expected(x, lengths, starts)
        pages = np.arange(rows * ((width + 63) // 64), dtype=np.int32)[::-1].reshape(rows, -1)
        requests = np.roll(np.arange(rows), 1)
        results = []
        for r, (n, start) in enumerate(zip(lengths, starts, strict=True)):
            row = x[r, start : start + n]
            out, count, branch = run_model(row, width, split)
            original = keys(row)
            stable = np.argsort(~original, kind="stable")[:K]
            ids = np.sort(stable[original[stable] != 0])
            self.assertEqual(ids.tolist(), ref[r, ref[r] >= 0].tolist())
            self.assertEqual(branch == "pivot", hits[r])
            self.assertEqual(out.tobytes(), ref[r].tobytes())
            table = pages[requests[r]]
            actual = np.where(out < 0, -1, table[out // 64] * 64 + out % 64)
            slots = np.full(K, -1, dtype=np.int32)
            slots[: len(ids)] = [int(table[i >> 6]) * 64 + (i & 63) for i in ids]
            self.assertEqual(actual.tobytes(), slots.tobytes())
            results.append((branch, count))
        return results

    def test_abba_distributions_and_branch_counts(self):
        for width in (131072, 262144):
            for case in CASES:
                with self.subTest(width=width, case=case):
                    data = make_case(case, 1, width, 1954)
                    ((branch, count),) = self.compare(*data, cu=120)
                    want = {
                        "normal": "register",
                        "tie": "pivot",
                        "skew17": "pivot",
                        "under": "radix",
                        "over": "radix",
                    }
                    self.assertEqual(branch, want[case])
                    if case == "under":
                        self.assertLess(count, K)
                    if case in ("tie", "skew17", "over"):
                        self.assertGreater(count, CAP)

    def test_mixed_rows_and_unaligned_tails(self):
        for rows, width, cu in (
            (4, 131075, 5),
            (6, 262161, 37),
            (12, 65541, 96),
            (18, 8193, 3),
            (24, 32769, 24),
        ):
            with self.subTest(rows=rows, width=width, cu=cu):
                self.compare(*make_case("mixed", rows, width, 71), cu=cu)

    def test_cross_shard_ties_and_boundaries(self):
        rng = np.random.default_rng(731)
        for width in (6145, 32767, 65543, 131073, 262175, 524319):
            for gt in (0, K - 1, K):
                with self.subTest(width=width, gt=gt):
                    x = np.full(width, -2, np.float32)
                    mid = width // 2
                    pool = rng.permutation(np.delete(np.arange(width), mid))
                    x[pool[:gt]] = 1
                    x[pool[gt : gt + K + 67]] = x[mid] = 0
                    x[pool[-1]] = np.nan
                    x[pool[-2]] = -np.inf
                    ((branch, _),) = self.compare(x[None], [width], [0], cu=101)
                    self.assertEqual(branch == "pivot", gt < K)
        for length in (0, 1, K - 1, K, K + 1, CAP - 1, CAP, CAP + 1, 65541):
            x = np.full((3, 131081), -np.inf, np.float32)
            x[1, :length] = np.nan
            x[2, :length] = np.arange(length)
            self.compare(x, [length] * 3, [0] * 3, cu=135)

    def test_nan_pivot_padding_and_sparse_suffix(self):
        n = 131081
        x = np.full((6, n), -np.inf, np.float32)
        x[0, ::119] = 1
        x[1, : K - 13] = 2
        x[1, -33:] = np.nan
        x[2, ::31] = np.nan
        x[2, n // 2] = np.nan
        x[3, -K:] = np.inf
        x[4, -CAP:] = 1
        x[5, ::2] = 0
        x[5, n // 2] = -np.inf
        results = self.compare(x, [n] * 6, [0] * 6, cu=111)
        self.assertNotIn("pivot", [b for b, _ in results])
        self.assertEqual(results[3:5], [("register", K), ("register", CAP)])

    def test_inclusive_hit_and_miss_at_k(self):
        n = 131101
        x = np.full((4, n), -1, np.float32)
        x[:, n // 2] = 0
        x[:, -1000:] = 2
        x[0, : K - 1001] = 0
        x[1, : K - 1002] = 0
        x[2, ::3] = np.inf
        x[2, n // 2] = np.inf
        x[3, -K:] = 2
        routes = self.compare(x, [n] * 4, [0] * 4, cu=80)
        self.assertEqual([b == "pivot" for b, _ in routes], [True, False, True, False])

    def test_original_abi_without_new_kernel_library(self):
        for mode, pivot in ((0, False), (1, False), (0, True)):
            module = load_runtime(pivot, mode)
            old = SimpleNamespace(topk=Mock())
            with patch.object(module.ctypes, "CDLL", return_value=old):
                if pivot or mode:
                    with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                        module._entry()
                else:
                    self.assertIs(module._entry(), old.topk)
                    self.assertFalse(old.topk.extended)
                    self.assertEqual(len(old.topk.argtypes), 20)

    def test_independent_prefill_counters(self):
        module = load_runtime(False, diag=True)
        self.assertFalse(module._TRACE)
        cuda = module.torch.cuda
        cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "outside capture"):
            module.reset_slow_counts()
        cuda.synchronize.assert_not_called()
        cuda.is_current_stream_capturing.return_value = False

        def read(counts):
            counts[:] = 3, 5
            return 0

        with patch.object(module.ctypes, "CDLL") as load:
            lib = load.return_value
            lib.topk_reset_slow_counts.return_value = 0
            lib.topk_slow_counts.side_effect = read
            lib.topk_pivot_rows.return_value = lib.topk_shortlist_rows.return_value = 0
            module.reset_slow_counts()
            lib.topk_reset_slow_counts.assert_called_once_with()
            self.assertEqual(module.read_slow_counts(), (3, 5))
            self.assertEqual(
                module._trace_counts(),
                dict(under=3, over=5, histogram_rows=8, pivot_rows=0, shortlist_rows=0),
            )
            self.assertEqual(cuda.synchronize.call_count, 3)
            module._DIAG = False
            with self.assertRaisesRegex(RuntimeError, "Enable TopK"):
                module.read_slow_counts()

    def test_segmented_dispatch_and_workspace(self):
        top = load_runtime(False)
        flag = Mock()
        host = SimpleNamespace(envs=SimpleNamespace(SGLANG_HCU_TOPK_SEGMENTED=flag))
        with patch.dict(sys.modules, {"sglang.srt.environ": host}):
            for enabled in (False, True):
                flag.get.return_value = enabled
                for width, limit in ((131071, 0), (131072, 128), (262143, 128), (262144, 256)):
                    for rows in (6, 12, 18, 24, 64, 128, 129, 256):
                        with self.subTest(enabled=enabled, width=width, rows=rows):
                            plan = top.plan_top2048(rows, width)
                            segmented = enabled and rows <= limit
                            self.assertEqual(plan.selector, 2 if segmented else 0)
                            words = (width + 63) // 64
                            split = 16 if width == 262144 else 8
                            extra = 2 * words + split if segmented else 0
                            self.assertEqual(plan.native_bytes, rows * (CAP + extra) * 8)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required")
    def test_segmented_capture_below_reserved_rows(self):
        import torch

        top = load_runtime(False)
        top.torch = torch
        flag = Mock()
        flag.get.return_value = True
        host = SimpleNamespace(envs=SimpleNamespace(SGLANG_HCU_TOPK_SEGMENTED=flag))
        with (
            patch.dict(sys.modules, {"sglang.srt.environ": host}),
            patch.object(top, "_entry"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capture,
        ):
            workspace = top.GlmTopKWorkspace.reserve("cpu", 129, 131072)
            plan = top.plan_top2048(128, 131072)
            scores = torch.empty(128, 131072)
            capture.return_value = True
            with patch.object(torch, "empty", side_effect=AssertionError("unexpected allocation")):
                scratch = workspace.scratch(plan, scores)
                self.assertEqual(scratch.data_ptr(), workspace.storage.data_ptr())
                self.assertEqual(scratch.numel(), plan.nbytes)

    def test_workspace_and_cold_capture(self):
        off, on = load_runtime(False), load_runtime(True)
        for module, name in ((off, "topk_v3"), (on, "topk_v3")):
            with patch.object(module.ctypes, "CDLL") as load:
                self.assertIs(module._entry(), getattr(load.return_value, name))
        for rows in (0, 1, 6, 24):
            for width in (0, CAP, CAP + 1, 32767, 32768, 131072, 262144, 524289, 2**31 - 1):
                base = off.plan_top2048(rows, width)
                plan = on.plan_top2048(rows, width)
                words = (width + 63) // 64
                self.assertEqual(base.native_bytes, rows * max(CAP, words) * 8)
                split = 1
                while width // split >= 32768:
                    split *= 2
                extra = rows * (16 * words + 8 * split) if width > CAP else 0
                self.assertEqual(plan.native_bytes, base.native_bytes + extra)
                self.assertEqual(plan.nbytes, (plan.native_bytes + 4 * rows + 127) // 128 * 128)
        on.torch.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "before HIP Graph"):
            on.GlmTopKWorkspace.reserve("cpu", 6, 131072)
        device = SimpleNamespace(device="cpu")
        short = SimpleNamespace(storage=device, scratch_bytes=off.plan_top2048(6, 131072).nbytes)
        with self.assertRaisesRegex(RuntimeError, "Insufficient"):
            on.GlmTopKWorkspace.scratch(short, on.plan_top2048(6, 131072), device)
        on.torch.empty.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required")
    def test_capture_storage_and_native_arguments(self):
        import torch

        top = load_runtime(True)
        top.torch = torch
        rows, width = 6, 262147
        scores = torch.empty(rows, width, device="cpu")
        lengths = torch.full((rows,), width, device="cpu", dtype=torch.int32)
        plan = top.plan_top2048(rows, width)
        with (
            patch.object(top.ctypes, "CDLL") as load,
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=7)),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capture,
        ):
            launch = load.return_value.topk_v3
            launch.return_value = 0
            a, b = (top.GlmTopKWorkspace.reserve("cpu", rows, width, 2) for _ in range(2))
            short = top.GlmTopKWorkspace.reserve("cpu", rows, width // 2)
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                top.GlmTopKWorkspace(a.storage[128:], plan.nbytes)
            capture.return_value = True
            with (
                patch.object(torch, "empty", side_effect=AssertionError("capture allocation")),
                patch.object(torch.Tensor, "new_empty", side_effect=AssertionError("new output")),
            ):
                with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                    top.glm_top2048(scores, lengths, workspace=short)
                launch.assert_not_called()
                for ws in (a, b):
                    out = top.glm_top2048(scores, lengths, workspace=ws)
                    args = launch.call_args.args
                    base = ws.storage.data_ptr()
                    self.assertEqual(
                        args[8:11], (base + plan.native_bytes, base, plan.native_bytes)
                    )
                    self.assertLessEqual(args[8] + rows * 4, base + ws.scratch_bytes)
                    self.assertEqual(out.data_ptr(), base + ws._output_start)
                    self.assertEqual(args[6], out.data_ptr())
            self.assertNotEqual(a.storage.data_ptr(), b.storage.data_ptr())

    def test_mtp_windows_and_six_filters(self):
        width = 264320
        lengths, starts, req = mtp_layout(width, range(131073, 131079), [0, 1, 3, 11, 64, 257])
        np.testing.assert_array_equal(req, [0] * 6)
        expanded, offsets, requests = mtp_layout(width, list(lengths) * 86, list(starts) * 86)
        np.testing.assert_array_equal(requests.reshape(86, 6), np.repeat(np.arange(85, -1, -1)[:, None], 6, 1))
        np.testing.assert_array_equal(expanded, np.tile(lengths, 86))
        np.testing.assert_array_equal(offsets, np.tile(starts, 86))
        with self.assertRaises(ValueError):
            mtp_layout(width, lengths, [width] * 6)
        with self.assertRaises(ValueError):
            load_runtime(False, 3)
        for mode in range(3):
            for case in ("normal", "tie", "under", "over"):
                x = window_case(case, width, lengths, starts, 33, mode)
                reference, hits = expected(x, lengths, starts)
                for i, (n, start) in enumerate(zip(lengths, starts, strict=True)):
                    row = x[i, start : start + n]
                    for pivot in (False, True):
                        result, count, branch = run_model(row, width, 16, mode, pivot)
                        np.testing.assert_array_equal(result, reference[i])
                        self.assertEqual(branch == "pivot", pivot and hits[i])
                        if case == "under":
                            self.assertLess(count, K)
                        if case == "over":
                            self.assertGreater(count, CAP)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required")
    def test_six_native_protocols(self):
        import torch

        for pivot in (False, True):
            for mode in range(3):
                top = load_runtime(pivot, mode, diag=True)
                top.torch = torch
                scores = torch.empty((6, 264320))
                lengths = torch.arange(131073, 131079, dtype=torch.int32)
                with (
                    patch.object(top.ctypes, "CDLL") as load,
                    patch.object(torch.cuda, "device", nullcontext),
                    patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=9)),
                    patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capturing,
                ):
                    launch = load.return_value.topk_v3
                    launch.return_value = 0
                    ws = top.GlmTopKWorkspace.reserve("cpu", *scores.shape)
                    capturing.return_value = True
                    out = top.glm_top2048(scores, lengths, workspace=ws)
                    self.assertEqual(launch.call_args.args[-4:], (9, int(pivot), mode, 1))
                    self.assertEqual(len(launch.argtypes), 23)
                    top.glm_top2048(scores, lengths, workspace=ws, trace=False, out=out.clone())
                    self.assertEqual(launch.call_args.args[-4:], (9, int(pivot), mode, 0))
                    self.assertEqual(launch.call_args.args[10], top.plan_top2048(*scores.shape).native_bytes)
                    self.assertIsNone(launch.call_args.args[7])

    def test_abba_rejects_wrong_timed_symbols(self):
        trace = Mock()
        activity = SimpleNamespace(CPU=1, CUDA=2)
        profiler = SimpleNamespace(ProfilerActivity=activity, profile=lambda **kwargs: nullcontext(trace))
        run = SimpleNamespace(graph=Mock(), trace=False, raw=None)
        kernels = [SimpleNamespace(device_type="HIP", name="w3_topk_" + suffix)
                   for suffix in ("filter", "collect_histogram")]
        trace.events.return_value = kernels
        with patch.dict(sys.modules, {"torch.profiler": profiler}):
            check_symbols(Mock(), run, "v32", False, 0)
            with self.assertRaises(AssertionError):
                check_symbols(Mock(), run, "v33", True, 2)
            kernels[0].name = "w3_topk_filter_pivot_64x64_mid"
            with self.assertRaises(AssertionError):
                check_symbols(Mock(), run, "v33", True, 2)
            kernels[1].name = "w3_topk_collect_pivot"
            check_symbols(Mock(), run, "v33", True, 2)
            self.assertEqual(run.graph.replay.call_count, 4)
            run.trace = True
            with self.assertRaises(AssertionError):
                check_symbols(Mock(), run, "v33", True, 2)

    def test_v2_reserve_signature(self):
        scores = SimpleNamespace(device="cpu", shape=(6, 131072))
        for fn, want in (
            (lambda device, rows, width: rows, 6),
            (lambda device, rows, width, *, output_slots: output_slots, 0),
        ):
            module = SimpleNamespace(GlmTopKWorkspace=SimpleNamespace(reserve=fn))
            self.assertEqual(reserve(module, scores), want)


if __name__ == "__main__":
    unittest.main()
