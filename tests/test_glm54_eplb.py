# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import json
import os
import random
import sys
import unittest
from contextlib import nullcontext
from contextvars import ContextVar
from importlib.util import module_from_spec, spec_from_file_location
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from hcu_sglang.eplb import glm54 as g

try:
    import numpy as np

    from tools import solve_glm54_eplb as solver
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang"
MEGA = ROOT / "layers/quantization/glm_loop_humming_mega.py"


def functions(path, *names, **bindings):
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    bindings["torch"] = torch
    FunctionType(compile(tree, str(path), "exec"), bindings)()
    return NS(**bindings)


def baseline():
    return NS(
        load_format="auto",
        ep_size=8,
        pp_size=1,
        moe_a2a_backend="deepep",
        ep_num_redundant_experts=0,
        enable_eplb=False,
        init_expert_location="trivial",
        ep_dispatch_algorithm=None,
        elastic_ep_initial_size=None,
        moe_runner_backend="humming",
    )


def placement(rows, path, **changes):
    path.write_text(json.dumps({"physical_to_logical_map": rows}))
    view = baseline()
    vars(view).update(changes)
    config = NS(first_k_dense_replace=3, n_routed_experts=256, num_experts_per_tok=8)
    return g.resolve(view, config, NS(effective_to_physical=g.SLOTS), path, "")


def permutation():
    return [
        [(i + (0 if p < 3 else p * 17)) % 256 for i in range(256)] for p in range(78)
    ]


class PlacementTests(unittest.TestCase):
    def test_resolution_opt_in_and_conflicting_modes(self):
        config = NS(
            first_k_dense_replace=3, n_routed_experts=256, num_experts_per_tok=8
        )
        view = baseline()
        raw = NS(moe_a2a_backend="megamoe")
        view.quantization = "compressed-tensors"
        envs = Mock()
        envs.SGLANG_HCU_GLM54_EPLB_MAP.get.return_value = ""
        envs.SGLANG_HCU_GLM54_EPLB_DUMP.get.return_value = ""
        declare = Mock()
        resolve = functions(
            ROOT / "server_args_hooks.py",
            "_moe_resolution",
            _resolving_view=lambda _: view,
            is_hcu=lambda: True,
            _model_arch=lambda _: "GlmLoopForConditionalGeneration",
            handle_a2a_moe=lambda result, _: result,
            _declare_values=declare,
            logger=Mock(),
        )._moe_resolution
        modules = {
            "sglang.srt.environ": NS(envs=envs),
            "sglang.srt.arg_groups.model_override_base": NS(
                model_config_of=lambda _: NS(hf_config=config)
            ),
            "sglang.srt.configs.glm_loop": NS(
                resolve_glm_loop_layout=lambda _: NS(effective_to_physical=g.SLOTS)
            ),
        }
        with patch.dict(sys.modules, modules), TemporaryDirectory() as tmp:
            previous = Mock(return_value=42)
            self.assertEqual(resolve(raw, previous), 42)
            envs.SGLANG_HCU_GLM54_EPLB_DUMP.get.return_value = tmp
            self.assertEqual(resolve(raw, previous), 42)
            declare.assert_not_called()
            path = Path(tmp) / "map.json"
            expected = placement(permutation(), path)
            envs.SGLANG_HCU_GLM54_EPLB_MAP.get.return_value = str(path)
            with self.assertRaises(ValueError):
                resolve(raw, previous)
            envs.SGLANG_HCU_GLM54_EPLB_DUMP.get.return_value = ""
            self.assertEqual(resolve(raw, previous), 42)
            declare.assert_called_once_with(raw, "hcu_sglang:glm54_eplb", **expected)

    def test_all_slots_and_invalid_maps(self):
        rows = permutation()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.json"
            cfg = placement(rows, path)
            self.assertEqual(cfg["ep_dispatch_algorithm"], "static")
            expanded = json.loads(cfg["init_expert_location"])[
                "physical_to_logical_map"
            ]
            self.assertEqual(expanded, rows[:26] + rows[26:54] * 2 + rows[54:])
            self.assertEqual(len(expanded[3:]), 103)
            for field, value in (
                ("ep_size", 4),
                ("enable_eplb", True),
                ("ep_num_redundant_experts", 8),
                ("init_expert_location", "old.json"),
                ("load_format", "sharded_state"),
            ):
                with self.assertRaises(ValueError):
                    placement(rows, path, **{field: value})
        for wrong in (rows[:-1], expanded, [rows[3], *rows[1:]]):
            with self.assertRaises(ValueError):
                g.expand_map(wrong)
        for value in (rows[77][1], True, -1, 256, float(rows[77][0])):
            rows[77][0] = value
            with self.assertRaises(ValueError):
                g.expand_map(rows)

    @unittest.skipIf(np is None, "needs NumPy")
    def test_dump_solve_loop_joint_and_missing_rank(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                records, counters, samples = [], [], {}
                for slot in range(3, 106):
                    samples[slot] = [list(range(8))]
                    for chunk in range(2 if slot == 26 else 1):
                        counts = [129 if rank == (slot % 8) else 1] * 32
                        header = [0] * 14
                        header[2] = sum(counts)
                        header[6] = sum((n + 127) // 128 for n in counts)
                        counters.append(header + counts)
                        records.append(
                            {
                                "layer": slot,
                                "physical": g.SLOTS[slot],
                                "chunk": chunk,
                                "epoch": len(records),
                                "launch_cap": 1024,
                            }
                        )
                g.write_dump(root, 0, rank, records, counters, samples)
            calls, pairs, totals = solver.loads(root, 1, 16, 0.01)
            self.assertEqual(totals[26, :, 64].tolist(), [259, 5])
            self.assertEqual(len(calls[26]), 3)
            self.assertEqual(sum(calls[26])[64], 161 * 2 + 17)
            self.assertEqual(sum(calls[26])[192], 161 + 17 * 2)
            self.assertAlmostEqual(pairs[26, 0, 1], 0.01 * 32 * 8 * 2)
            result, report = solver.solve(root)
            self.assertGreater(report["sum_peak_reduction_pct"], 0)
            self.assertGreater(report["estimated_barrier_saved_ms"], 0)
            for row in result["physical_to_logical_map"]:
                self.assertEqual(sorted(row), list(range(256)))
            self.assertEqual(len(report["layers"]), 75)
            (root / "step000000-rank7.json").unlink()
            with self.assertRaises(ValueError):
                solver.solve(root)

    @unittest.skipIf(np is None, "needs NumPy")
    def test_two_opt_converges_with_pairs(self):
        rng = np.random.default_rng(145)
        weights = rng.integers(1, 900, 256)
        pairs = rng.integers(0, 10, (256, 256))
        pairs = pairs + pairs.T
        np.fill_diagonal(pairs, 0)
        start = solver.lpt(weights, pairs)
        end, swaps = solver.two_opt(start, weights, pairs)
        self.assertGreater(swaps, 0)
        self.assertEqual(end.shape, (8, 32))
        self.assertEqual(sorted(end.ravel()), list(range(256)))
        self.assertLess(
            solver.costs(end, weights, pairs).max(),
            solver.costs(start, weights, pairs).max(),
        )
        self.assertEqual(solver.two_opt(end, weights, pairs)[1], 0)


@unittest.skipIf(torch is None, "needs CPU torch")
class NumericTests(unittest.TestCase):
    def test_w8_channel_reload_retains_loader_and_scales(self):
        methods = functions(
            MEGA.with_name("compressed_w8a8_int8_moe.py"),
            "_normalize_weight_scales",
            "process_weights_after_loading",
            "restore_weights_before_loading",
            _is_hcu=True,
        )
        scheme = type("Scheme", (), vars(methods))()
        scheme._qwen4_moe_c = False
        scheme._should_use_hcu_aiter_int8_noshuffle = lambda _: False
        envs = Mock()
        envs.SGLANG_HCU_GLM54_EPLB_MAP.get.return_value = "map.json"
        order = torch.tensor(permutation()[26][:32])
        layer = torch.nn.Module()
        shapes = {
            "w13_weight": (32, 16),
            "w2_weight": (16, 16),
            "w13_weight_scale": (32, 1),
            "w2_weight_scale": (16, 1),
        }
        loader = Mock()
        for name, shape in shapes.items():
            dtype = torch.float32 if name.endswith("scale") else torch.int8
            param = torch.nn.Parameter(
                torch.empty((32, *shape), dtype=dtype), requires_grad=False
            )
            param.weight_loader = loader
            layer.register_parameter(name, param)
        addresses = {n: p.data_ptr() for n, p in layer.named_parameters()}
        with patch.dict(sys.modules, {"sglang.srt.environ": NS(envs=envs)}):
            for seed in (1, 2):
                scheme.restore_weights_before_loading(layer)
                gen = torch.Generator().manual_seed(seed)
                expected = {}
                for name, shape in shapes.items():
                    param = getattr(layer, name)
                    value = (
                        torch.rand((256, *shape), generator=gen)
                        if name.endswith("scale")
                        else torch.randint(
                            -128, 128, (256, *shape), dtype=torch.int8, generator=gen
                        )
                    )
                    expected[name] = value[order]
                    param.copy_(expected[name])
                for _ in range(2):
                    scheme.process_weights_after_loading(layer)
                    for name, param in layer.named_parameters():
                        self.assertIs(param.weight_loader, loader)
                        self.assertEqual(param.data_ptr(), addresses[name])
                        self.assertTrue(torch.equal(param, expected[name]))
            layer._w8a8_int8_deepgemm_repacked = True
            with self.assertRaisesRegex(RuntimeError, "restart"):
                scheme.restore_weights_before_loading(layer)

    def test_humming_snapshot_multichunk_and_draft(self):
        current = ContextVar("test_step")
        classes = functions(
            MEGA,
            "_SkewStep",
            "_SkewSink",
            glm54=g,
            os=os,
            _step_ids=count(),
            _step=current,
        )
        header = torch.zeros(14, dtype=torch.int32)
        header[2], header[6] = 129, 2
        arena = NS(
            p_multi_counter=header,
            p_real_counts=torch.tensor([129] + [0] * 31),
            _epoch=1,
        )
        plan = NS(spec=NS(local_experts=32), device="cpu", rank=3, arena=arena)
        stream = NS(cuda_stream=1)
        with (
            TemporaryDirectory() as tmp,
            patch.object(g, "dump_directory", return_value=tmp),
            patch.object(torch.cuda, "current_stream", return_value=stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.Tensor, "record_stream", return_value=None),
        ):
            step = classes._SkewStep()
            current.set(step)
            ids = torch.arange(8).repeat(33, 1)
            step.begin_routes(NS(layer_id=54, is_draft=False), ids)
            classes._SkewSink.snapshot(plan, 32, 32)
            ids.fill_(-1)
            header[2], header[6], arena.p_real_counts[0] = 1, 1, 1
            classes._SkewSink.snapshot(plan, 1, 1)
            step.begin_routes(NS(is_draft=True), ids)
            classes._SkewSink.snapshot(plan, 33, 33)
            step.flush()
            data = json.loads(next(Path(tmp).glob("*.json")).read_text())
            self.assertEqual(data["samples"], {"54": [list(range(8))] * 2})
            self.assertEqual(
                [(r["physical"], r["chunk"], r["tiles"][0]) for r in data["records"]],
                [(26, 0, 2), (26, 1, 1)],
            )

    def test_quantized_experts_and_owner_rounding(self):
        remap = functions(ROOT / "glm54/router.py", "_physical_ids")._physical_ids
        gen = torch.Generator().manual_seed(1234)
        order = torch.randperm(256, generator=gen)
        inverse = order.argsort()
        ids = torch.rand((32, 256), generator=gen).topk(8).indices
        routes = remap(ids, inverse)
        self.assertTrue(torch.equal(order[routes], ids))
        for dtype in (torch.int32, torch.int64):
            empty = ids[:0].to(dtype)
            self.assertEqual(remap(empty, inverse).shape, empty.shape)
            mask = torch.full((1, 8), -1, dtype=dtype)
            self.assertTrue(torch.equal(remap(mask, inverse), mask))
        gate = torch.rand((32, 8, 1), generator=gen).softmax(1)
        x = torch.randint(-127, 128, (32, 1, 1, 16), generator=gen).float()
        for bits in (4, 8):
            limit = 1 << (bits - 1)

            def weight(n, limit=limit):
                return torch.randint(
                    -limit, limit, (256, 16, n), generator=gen, dtype=torch.int8
                )

            w13, w2 = weight(32), weight(16)
            s13, s2 = [
                (torch.rand((256, 1, n), generator=gen) + 0.1) / (limit * 128)
                for n in (32, 16)
            ]

            def compute(index, a, sa, b, sb):
                up, value = ((x @ a[index].float()) * sa[index]).chunk(2, -1)
                hidden = torch.nn.functional.silu(up) * value
                scale = hidden.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 127
                quant = (hidden / scale).round().clamp(-127, 127)
                return ((quant @ b[index].float()) * sb[index] * scale).squeeze(2)

            base = compute(ids, w13, s13, w2, s2)
            moved = compute(routes, *(t[order] for t in (w13, s13, w2, s2)))
            self.assertTrue(torch.equal(base, moved))
            self.assertTrue(torch.equal((base * gate).sum(1), (moved * gate).sum(1)))

            def combine(index, result):
                products = result.bfloat16().float() * gate
                total = torch.zeros_like(products[:, 0])
                for rank in range(8):
                    partial = products.masked_fill(
                        (index // 32 != rank).unsqueeze(-1), 0
                    ).sum(1)
                    total += partial.bfloat16().float()
                return total.bfloat16().float()

            ref, actual = combine(ids, base), combine(routes, moved)
            error = (ref - actual).abs()
            max_abs = error.max().item()
            max_rel = (error / ref.abs().clamp_min(1e-3)).max().item()
            self.assertGreater(max_abs, 0)
            self.assertLess(max_abs, 0.00025)
            self.assertLess(max_rel, 0.05)
            envelope = (base.bfloat16().float().abs() * gate).sum(1)
            self.assertTrue((error <= 0.016 * envelope).all())

    @unittest.skipUnless(os.getenv("HUMMING_SOURCE_ROOT"), "needs Humming source")
    def test_n32_restore_reload_in_place(self):
        pack = functions(
            Path(os.environ["HUMMING_SOURCE_ROOT"]) / "humming/ops/hip_w4a8.py",
            "_validate_n32_shape",
            "pack_w4a8_n32",
            ceil_div=lambda x, y: -(-x // y),
        ).pack_w4a8_n32
        mega = functions(MEGA, "_convert", "_restore", "_unpack_ct")
        gen = torch.Generator().manual_seed(314)
        layer = NS(_hcu_w4a8_converted=False)
        plan = NS(
            device=torch.device("cpu"), spec=NS(local_experts=32, hidden=512, inter=512)
        )
        for name, n in (("w13", 1024), ("w2", 512)):
            setattr(
                layer,
                name + "_weight_packed",
                torch.empty((32, 64, n), dtype=torch.int32),
            )
            setattr(layer, name + "_weight_scale", torch.empty((32, 1, n)))
        for p in (26, 77):
            order = torch.tensor(permutation()[p][:32])
            originals = {}
            for name, n in (("w13", 1024), ("w2", 512)):
                words = torch.randint(
                    -(2**31), 2**31, (256, n, 64), dtype=torch.int32, generator=gen
                )
                scale = torch.rand((256, 1, n), generator=gen)
                weight = getattr(layer, name + "_weight_packed")
                weight.copy_(words[order].transpose(1, 2))
                getattr(layer, name + "_weight_scale").copy_(scale[order])
                setattr(plan.spec, name + "_n32_shape", pack(words[order]).shape)
                originals[name] = (weight.data_ptr(), weight.clone(), scale[order])
            mega._convert(layer, plan, pack)
            mega._convert(layer, plan, lambda _: self.fail("double pack"))
            for name, (ptr, words, scales) in originals.items():
                weight = getattr(layer, name + "_weight_packed")
                self.assertEqual(weight.data_ptr(), ptr)
                self.assertTrue(torch.equal(mega._unpack_ct(weight), words))
                self.assertTrue(
                    torch.equal(getattr(layer, name + "_weight_scale"), scales)
                )
            mega._restore(layer)
            mega._restore(layer)
            self.assertTrue(torch.equal(layer.w2_weight_packed, originals["w2"][1]))

    @unittest.skipUnless(os.getenv("SGLANG_SOURCE_ROOT"), "needs SGLang source")
    def test_native_static_loader_and_dispatch(self):
        source = Path(os.environ["SGLANG_SOURCE_ROOT"]) / "sglang/srt"
        with TemporaryDirectory() as tmp:
            cfg = placement(permutation(), Path(tmp) / "map.json")
        moe = NS(**cfg, ep_num_redundant_experts=0, moe_a2a_backend="deepep")
        runtime = NS(
            get_device=lambda: NS(device="cpu"),
            get_parallel=lambda: NS(ep_size=8, elastic_ep_initial_size=None),
            get_exec=lambda: NS(moe=moe),
            get_resources=lambda: None,
        )
        spec = spec_from_file_location(
            "cpu_location", source / "eplb/expert_location.py"
        )
        native = module_from_spec(spec)
        with patch.dict(
            sys.modules, {"cpu_location": native, "sglang.srt.runtime_context": runtime}
        ):
            spec.loader.exec_module(native)
        native._prefer_same_node_experts = lambda: False
        hooks = functions(
            ROOT / "eplb/placement.py",
            "_compute_logical_to_all_physical_map",
            "compute_logical_to_rank_dispatch_physical_map",
            N=native,
            static_dispatch_policy=lambda: "nearest",
            random=random,
        )
        native._compute_logical_to_all_physical_map = (
            hooks._compute_logical_to_all_physical_map
        )
        native.compute_logical_to_rank_dispatch_physical_map = (
            hooks.compute_logical_to_rank_dispatch_physical_map
        )
        native.ModelConfigForExpertLocation.from_model_config = lambda _: NS(
            num_logical_experts=256, shared_layers=[(i + 28, i) for i in range(26, 54)]
        )
        meta = native.compute_initial_expert_location_metadata(None, 0)
        loader = functions(
            source / "layers/moe/fused_moe_triton/layer.py",
            "_weight_loader_expert_ids",
            "_local_routed_expert_ids",
            "_map_global_expert_id_to_local_expert_id",
            get_global_expert_location_metadata=lambda: meta,
            KTEPWrapperMethod=type("KT", (), {}),
        )
        layer = type("Layer", (), vars(loader))()
        layer.uses_expert_location = True
        layer._has_fused_shared = False
        layer.quant_method = None
        layer.num_local_experts = layer._num_local_routed = 32
        for slot in (26, 54, 82, 105):
            layer.layer_id = slot
            table = meta.logical_to_rank_dispatch_physical_map[slot]
            storage = torch.full((8, 32), -1)
            for rank in range(8):
                layer._expert_storage_rank = rank
                for expert in range(256):
                    for local in layer._weight_loader_expert_ids(None, expert):
                        storage[rank, local] = expert
            self.assertTrue(torch.equal(storage.flatten()[table], torch.arange(256)))
            self.assertEqual(storage.flatten().tolist(), permutation()[g.SLOTS[slot]])
