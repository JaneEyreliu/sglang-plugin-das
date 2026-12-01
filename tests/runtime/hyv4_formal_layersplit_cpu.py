from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
import importlib
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt import utils as runtime_utils

with (
    patch.object(runtime_utils, "get_device_capability", return_value=(9, 0)),
    patch.object(runtime_utils, "get_device_sm", return_value=90),
):
    from hcu_sglang.compat.aiter import bootstrap_aiter_compat

    bootstrap_aiter_compat()
    from hcu_sglang.environ import register_envs

    register_envs()
    from hcu_sglang.utils import detection
    from hcu_sglang.mem_cache import dsa, dsa_cache_layer_split as P
    from sglang.srt.plugins.hook_registry import HookRegistry

    HookRegistry.reset()
    with patch.object(detection, "is_hcu", return_value=True), patch.object(dsa, "is_hcu", return_value=True):
        dsa.register_hooks()
        HookRegistry.apply_hooks()
    from sglang.srt.layers.attention.dsa import utils as dsa_utils
    from sglang.srt.mem_cache import memory_pool as N
    from sglang.srt.model_executor import forward_context as F
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.runtime_context import get_parallel


ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "hcu_sglang/models/hyv4_formal/layersplit.py"
H = importlib.import_module("hcu_sglang.models.hyv4_formal.layersplit") if HELPER.exists() else None


def forward_method(class_name, namespace):
    path = ROOT / "hcu_sglang/models/hyv4_formal/text.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["forward"]


def batch(prefix_lens=(65, 64), current_locs=(321, 322, 448, 449)):
    locs = torch.tensor(current_locs, dtype=torch.int64)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(prefix_lens),
        input_ids=torch.zeros(len(locs), dtype=torch.int64),
        req_pool_indices=torch.arange(1, len(prefix_lens) + 1),
        seq_lens=torch.tensor(prefix_lens) + 2,
        out_cache_loc=locs,
        seq_lens_sum=sum(prefix_lens) + len(locs),
        extend_prefix_lens_cpu=list(prefix_lens),
        attn_cp_metadata=S(total_seq_lens=len(locs)),
    )


@contextmanager
def pool_scope(rank=0, group=None, layer_num=2):
    cp = S(world_size=2, pynccl_comm=None, ranks=[0, 1], device_group=group)
    with (
        get_parallel().override(attn_dcp_size=1),
        patch.object(P, "get_parallel", return_value=S(attn_cp_group=cp)),
        patch.object(dsa, "is_hcu", return_value=True),
        patch.object(dsa_utils, "is_dsa_enable_prefill_cp", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        pool = P.LayerSplitDSATokenToKVPool(
            size=512, page_size=64, kv_lora_rank=2, dtype=torch.bfloat16,
            qk_rope_head_dim=2, layer_num=layer_num, device="cpu",
            index_head_dim=128, enable_memory_saver=False, kv_cache_dim=4,
            layer_shard_rank=rank, layer_shard_size=2,
        )
        reqs = N.ReqToTokenPool(3, 192, "cpu", False)
        reqs.req_to_token[1, :64] = torch.arange(192, 256)
        reqs.req_to_token[1, 64:128] = torch.arange(320, 384)
        reqs.req_to_token[2, :64] = torch.arange(192, 256)
        backend = S(token_to_kv_pool=pool, req_to_token_pool=reqs)
        with F.forward_context(F.ForwardContext(attn_backend=backend)):
            if H is None:
                yield pool, reqs
            else:
                with (
                    patch.object(H, "is_hcu", return_value=True),
                    patch.object(H, "get_parallel", return_value=S(enable_dsa_cache_layer_split=True)),
                ):
                    yield pool, reqs


def scatter(buffer, loc, nope, rope):
    buffer[loc] = torch.cat((nope, rope), dim=-1)


def gather(buffer, loc, nope, rope):
    nope.copy_(buffer[loc, :, :2])
    rope.copy_(buffer[loc, :, 2:])


def seed(pool):
    values = torch.arange(576 * 4, dtype=torch.float32).view(576, 1, 4).to(torch.bfloat16)
    for layer_id, buffer in enumerate(pool.kv_buffer):
        if buffer.numel():
            buffer.copy_(values + layer_id * 16)
    for layer_id in pool.indexer_layer_ids:
        if pool._is_layer_owned(layer_id):
            pool.index_key_cache.buffer[pool._get_indexer_cache_index(layer_id)].fill_(layer_id + 11)
    return values


def exercise_model(pool, fb, values, *, start=0, end=2):
    calls = []
    original_broadcast = pool._broadcast_tensor_from_owner

    def broadcast(tensor, layer_id, *args, **kwargs):
        if tensor is pool.index_key_cache.remote_buffer:
            pass
        elif len(tensor.shape) == 2 or tensor.shape[-1] == pool.index_head_dim:
            calls.append(("index", layer_id, tensor.shape[0]))
        elif len(tensor.shape) == 4:
            calls.append(("main", layer_id, tensor.shape[0]))
        return original_broadcast(tensor, layer_id, *args, **kwargs)

    class TopK:
        def __init__(self, *args):
            self.topk_indices = None

        def update(self, value):
            self.topk_indices = value

        def publish(self):
            calls.append(("publish",))

    decoder_forward = forward_method("HYV4DecoderLayer", {
        "get_attn_tp_context": lambda: S(clear_attn_inputs=lambda: calls.append(("clear",))),
        "DeepseekV2MoE": type("MoE", (), {}),
    })

    class Layer:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.attn_boundary = S(prepare=lambda h, b: h, finish=lambda h, b: h)
            self.ffn_boundary = S(prepare=lambda h, b: h, finish=lambda h, b: h)

        def self_attn(self, positions, hidden, b, allocator, prev_topk_indices=None):
            calls.append(("attention", self.layer_id))
            assert pool._active_main_kv_page_plan is not None, "missing compact plan before first attention"
            index = pool.get_broadcastable_index_k_with_scale_buffer(self.layer_id)
            self_layer = self.layer_id
            assert torch.all(index[3] == self_layer + 11)
            assert torch.all(index[5, :pool.index_head_dim] == self_layer + 11)
            assert not pool._compact_index_k_enabled
            assert pool.translate_index_k_write_loc(self_layer, b.out_cache_loc) is b.out_cache_loc
            index_write = pool.get_index_k_with_scale_write_buffer(self_layer)
            key_bytes = pool.page_size * pool.index_head_dim
            keys = index_write[:, :key_bytes].view(-1, pool.page_size, pool.index_head_dim)
            pages, offsets = b.out_cache_loc // pool.page_size, b.out_cache_loc % pool.page_size
            keys[pages, offsets] = self_layer + 31
            pool.commit_index_k_with_scale_write_buffer(self_layer, b.out_cache_loc)
            read_keys = index[:, :key_bytes].view(-1, pool.page_size, pool.index_head_dim)
            assert torch.all(read_keys[pages, offsets] == self_layer + 31)
            current = torch.full((len(b.out_cache_loc), 1, 4), self.layer_id + 7, dtype=torch.bfloat16)
            pool.set_mla_kv_buffer(S(layer_id=self.layer_id), b.out_cache_loc, current[..., :2], current[..., 2:])
            physical = torch.cat((torch.tensor([192, 193, 320]), b.out_cache_loc))
            nope, rope = pool.get_mla_kv_buffer(S(layer_id=self.layer_id), physical)
            actual = torch.cat((nope, rope), dim=-1)
            expected = (values + self.layer_id * 16)[physical].clone()
            expected[3:] = current
            torch.testing.assert_close(actual, expected)
            return hidden + 1, torch.tensor([self.layer_id])

        def mlp(self, hidden):
            calls.append(("mlp", self.layer_id))
            return hidden

        def __call__(self, *args, **kwargs):
            return decoder_forward(self, *args, **kwargs)

    model_forward = forward_method("HYV4Model", {
        "PPProxyTensors": object,
        "torch": torch,
        "residual_batch": S(start=lambda b: None, final_norm=lambda h, b, n: h),
        "IndexTopKShareState": TopK,
        "BumpAllocator": lambda **kwargs: object(),
        "_ihc_forward_mode": lambda b: nullcontext(),
        "prepare_layer_split_forward": None if H is None else H.prepare_layer_split_forward,
    })
    model = S(
        pp_group=S(is_first_rank=True, is_last_rank=True),
        start_layer=start, end_layer=end, layers=[Layer(i) for i in range(2)],
        _head_norm=object(),
    )
    with (
        patch.object(pool, "_broadcast_tensor_from_owner", side_effect=broadcast),
        patch.object(pool, "_write_mla_kv_buffer", side_effect=scatter),
        patch.object(N, "get_mla_kv_buffer_triton", side_effect=gather),
    ):
        result = model_forward(model, fb.input_ids, torch.arange(4), fb, input_embeds=torch.zeros(4, 2))
    torch.testing.assert_close(result, torch.full((4, 2), float(end - start)))
    for layer_id in range(start, end):
        before = calls.index(("attention", layer_id))
        assert calls.index(("index", layer_id, 2)) < calls.index(("main", layer_id, 2)) < before, calls
        if layer_id > start:
            assert calls.index(("main", layer_id, 2)) < calls.index(("mlp", layer_id - 1)), calls
    assert [c[1] for c in calls if c[0] == "main"] == list(range(start, end)), calls
    assert [c[1] for c in calls if c[0] == "index"] == list(range(start, end)), calls
    return calls


class Stream:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def wait_stream(self, other):
        self.calls.append(("wait_stream", self.name, other.name))

    def wait_event(self, event):
        self.calls.append(("wait_event", self.name, event.stream.name))


class Device:
    def __init__(self, calls):
        self.current = Stream("forward", calls)

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, selected):
        previous, self.current = self.current, selected
        try:
            yield
        finally:
            self.current = previous


class Event:
    def __init__(self, device):
        self.device = device

    def record(self):
        self.stream = self.device.current_stream()


class FormalLayerSplitTests(unittest.TestCase):
    def test_model_forward_installs_plan_and_prefetches_next_before_mlp(self):
        with pool_scope() as (pool, _), patch.object(dist, "broadcast"):
            values = seed(pool)
            pool._is_layer_owned = lambda layer_id: True
            pool._get_layer_owner_rank = lambda layer_id: 0
            for layer_id in range(2):
                if not pool.kv_buffer[layer_id].numel():
                    pool.kv_buffer[layer_id] = values.clone() + layer_id * 16
                    pool.index_key_cache.buffer[layer_id] = torch.full_like(pool.index_key_cache.remote_buffer, layer_id + 11)
            fb = batch()
            fields = set(vars(fb))
            exercise_model(pool, fb, values)
            self.assertEqual(set(vars(fb)), fields)
            self.assertEqual(pool._active_main_kv_page_plan.history_page_ids.tolist(), [3, 5])
            self.assertEqual(pool._active_main_kv_compact_page_ids.tolist(), [3, 5, 7])
            exercise_model(pool, batch(), values, start=1, end=2)

    def test_zero_history_skips_broadcast_and_batch_change_rebuilds_mapping(self):
        with pool_scope() as (pool, _), patch.object(dist, "broadcast") as transfer:
            fb = batch(prefix_lens=(0, 0))
            prefetch = H.prepare_layer_split_forward(fb, 0)
            prefetch(1)
            transfer.assert_not_called()
            self.assertEqual(pool.translate_main_kv_loc_to_compact(torch.tensor([321, 448, -1, 0])).tolist(), [65, 128, -1, 0])
            previous = pool._active_main_kv_page_plan
            fb.out_cache_loc = torch.tensor([192, 193])
            H.prepare_layer_split_forward(fb, 0)
            self.assertIsNot(pool._active_main_kv_page_plan, previous)
            self.assertEqual(pool.translate_main_kv_loc_to_compact(torch.tensor([321, 192])).tolist(), [-1, 64])

    def test_ineligible_batches_clear_stale_layout(self):
        cases = [
            dict(tbo_split_seq_index=0), dict(tbo_parent_token_range=(0, 1)),
            dict(forward_mode=ForwardMode.DECODE), dict(forward_mode=ForwardMode.TARGET_VERIFY),
            dict(spec_info=object()),
            dict(attn_cp_metadata=None), dict(extend_prefix_lens_cpu=None),
            dict(out_cache_loc=None), dict(req_pool_indices=None),
        ]
        with pool_scope() as (pool, _), patch.object(dist, "broadcast"):
            for updates in cases:
                H.prepare_layer_split_forward(batch(), 0)
                fb = batch()
                for key, value in updates.items():
                    setattr(fb, key, value)
                self.assertIsNone(H.prepare_layer_split_forward(fb, 0))
                self.assertIsNone(pool._active_main_kv_page_plan)
                self.assertEqual(pool.translate_main_kv_loc_to_compact(torch.tensor([192])).tolist(), [192])
            for guard in ["is_in_breakable_cuda_graph", "is_in_tc_piecewise_cuda_graph"]:
                H.prepare_layer_split_forward(batch(), 0)
                with patch.object(dsa_utils, guard, return_value=True):
                    self.assertIsNone(H.prepare_layer_split_forward(batch(), 0))
                self.assertIsNone(pool._active_main_kv_page_plan)
            H.prepare_layer_split_forward(batch(), 0)
            with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                self.assertIsNone(H.prepare_layer_split_forward(batch(), 0))
            self.assertIsNone(pool._active_main_kv_page_plan)

    def test_disabled_path_and_pool_wrapper(self):
        with pool_scope() as (pool, reqs), patch.object(dist, "broadcast"):
            with patch.object(H, "is_hcu", return_value=False), patch.object(H, "get_token_to_kv_pool") as get_pool:
                self.assertIsNone(H.prepare_layer_split_forward(batch(), 0))
                get_pool.assert_not_called()
            with patch.object(H, "get_parallel", return_value=S(enable_dsa_cache_layer_split=False)):
                self.assertIsNone(H.prepare_layer_split_forward(batch(), 0))
            wrapped = S(full_kv_pool=pool)
            with F.forward_context(F.ForwardContext(attn_backend=S(token_to_kv_pool=wrapped, req_to_token_pool=reqs))):
                self.assertIsNotNone(H.prepare_layer_split_forward(batch(), 0))
            with patch.object(H, "get_token_to_kv_pool", return_value=object()):
                self.assertIsNone(H.prepare_layer_split_forward(batch(), 0))

    def test_side_stream_collective_order_and_consumer_waits(self):
        with pool_scope() as (pool, _), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH", None)
            calls = []
            device = Device(calls)
            pool.device_module = device
            side = pool.kv_broadcast_stream = Stream("prefetch", calls)
            pool._main_kv_scratch_stream = None
            pool.pending_remote_kv_event = Event(device)
            pool.index_key_cache.pending_event = Event(device)
            pool.layer_broadcast_comm = S(change_state=lambda **kwargs: nullcontext(), broadcast=lambda tensor, src: calls.append(("broadcast", device.current.name, tensor.ndim)))
            H.prepare_layer_split_forward(batch(), 0)
            self.assertEqual([c for c in calls if c[0] == "broadcast"], [("broadcast", "prefetch", 2), ("broadcast", "prefetch", 4)])
            self.assertTrue(pool.index_key_cache.pending_broadcast)
            self.assertTrue(pool.pending_remote_kv_broadcast)
            pool.index_key_cache.get_buffer(0)
            pool._get_broadcastable_kv_buffer(0)
            self.assertIn(("wait_stream", "prefetch", "forward"), calls)
            self.assertIn(("wait_stream", "forward", "prefetch"), calls)
            self.assertEqual(calls.count(("wait_event", "forward", "prefetch")), 2)
            self.assertIs(pool._get_layer_prefetch_stream(), device.current)
            self.assertIs(pool._get_layer_prefetch_stream(default_sync=False), side)
            for value, expected in [("1", device.current), ("0", side)]:
                os.environ["SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH"] = value
                self.assertIs(pool._get_layer_prefetch_stream(default_sync=False), expected)
            pool.shares_layer_split_scratch = True
            self.assertIs(pool._get_layer_prefetch_stream(default_sync=False), device.current)
            calls.clear()
            pool.prefetch_layer_buffers(None, default_sync=False)
            self.assertEqual(calls, [])


def gloo_worker(rank, port):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        with pool_scope(rank, dist.group.WORLD) as (pool, _):
            values = seed(pool)
            exercise_model(pool, batch(), values)
            fb = batch(prefix_lens=(0, 0))
            with patch.object(pool, "_broadcast_tensor_from_owner", wraps=pool._broadcast_tensor_from_owner) as broadcast:
                prefetch = H.prepare_layer_split_forward(fb, 0)
                prefetch(1)
                broadcast.assert_not_called()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "--gloo" in sys.argv:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(gloo_worker, args=(port,), nprocs=2, join=True)
        print("PASS: two real CPU Gloo ranks through formal model/decoder forwards, compact pool writes and public MLA reads")
    else:
        unittest.main()
