import ast
import importlib.util
import runpy
import sys
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir() else Path(__file__).resolve().parents[1]
name = 'hcu_sglang.disagg.metadata_copy'
spec = importlib.util.spec_from_file_location(name, ROOT / 'hcu_sglang/disagg/metadata_copy.py')
M = importlib.util.module_from_spec(spec)
sys.modules[name] = M
spec.loader.exec_module(M)


def sender():
    tree = ast.parse((ROOT / 'hcu_sglang/disagg/decode.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DecodePreallocQueue')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_send_kv_metadata')
    namespace = {'_use_async_page_metadata': lambda *_: True, '_accepted_metadata_kwargs': lambda receiver, kwargs: kwargs, 'np': np, 'KVTransferDestination': NS(HOST='host'), 'get_disagg': lambda: NS(disaggregation_decode_allocation_policy='early')}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<sender>', 'exec'), namespace)
    return namespace['_send_kv_metadata']


class MetadataTests(unittest.TestCase):
    def test_seed_header_initialized_once_and_payload_preserved(self):
        event = NS(query=Mock(return_value=False))
        pages = M.PendingPageIndices(torch.tensor([2, 5]), event)
        seed = torch.full((16, 16), 255, dtype=torch.uint8)
        recv = NS(send_metadata=Mock(), require_staging=False)
        req = NS(rid='seed', bootstrap_room=123, finished_reason=None, time_stats=NS(set_decode_transfer_queue_entry_time=Mock()))
        dr = NS(req=req, kv_receiver=recv, is_rebootstrap=False)
        q = NS(req_to_metadata_buffer_idx_allocator=NS(alloc=Mock(return_value=9)), metadata_buffers=NS(dfly_pd_seed=seed), transfer_queue=NS(enable_staging=False, locally_aborted_rids=set()), _num_published_destinations=0)
        fn = sender()
        q._send_kv_metadata = lambda *a, **kw: fn(q, *a, **kw)
        spec_metadata = {'seed_epoch': 7}
        with patch.dict(sys.modules, {'hcu_sglang.speculative_dfly.pd_seed': NS(HEADER_BYTES=8)}), patch.object(M, 'enqueue_page_indices', return_value=pages):
            q._send_kv_metadata(dr, torch.arange(128), 64, spec_metadata=spec_metadata)
        self.assertTrue(torch.all(seed[9, :8] == 0))
        self.assertTrue(torch.all(seed[9, 8:] == 255))
        self.assertTrue(torch.all(seed[8] == 255))
        seed[9, :8].fill_(42)
        event.query.return_value = True
        M.flush_pending_metadata(q)
        self.assertTrue(torch.all(seed[9, :8] == 42))
        self.assertIs(recv.send_metadata.call_args.kwargs['spec_metadata'], spec_metadata)
        q.req_to_metadata_buffer_idx_allocator.alloc.assert_called_once()
        recv.send_metadata.assert_called_once()

    def test_deferred_send_preserves_slot_and_counts_once(self):
        event = NS(query=Mock(return_value=False))
        pages = M.PendingPageIndices(torch.tensor([2, 5]), event)
        recv = NS(send_metadata=Mock(), require_staging=False)
        req = NS(rid='a', bootstrap_room=123, finished_reason=None, time_stats=NS(set_decode_transfer_queue_entry_time=Mock()))
        dr = NS(req=req, kv_receiver=recv, is_rebootstrap=False)
        q = NS(req_to_metadata_buffer_idx_allocator=NS(alloc=Mock(return_value=9)), metadata_buffers=NS(), transfer_queue=NS(enable_staging=False, locally_aborted_rids=set()), _num_published_destinations=0)
        fn = sender()
        q._send_kv_metadata = lambda *a, **kw: fn(q, *a, **kw)
        original = M.enqueue_page_indices
        M.enqueue_page_indices = lambda *_: pages
        try:
            q._send_kv_metadata(dr, torch.arange(128), 64, [pages], spec_metadata=None)
        finally:
            M.enqueue_page_indices = original
        self.assertEqual(dr.metadata_buffer_index, 9)
        self.assertEqual(q._num_published_destinations, 1)
        q._num_published_destinations -= 1
        M.flush_pending_metadata(q)
        recv.send_metadata.assert_not_called()
        event.query.return_value = True
        M.flush_pending_metadata(q)
        self.assertEqual(q._num_published_destinations, 0)
        q.req_to_metadata_buffer_idx_allocator.alloc.assert_called_once()
        self.assertEqual(recv.send_metadata.call_count, 1)
        np.testing.assert_array_equal(recv.send_metadata.call_args.args[0], [2, 5])
        M.flush_pending_metadata(q)
        self.assertEqual(recv.send_metadata.call_count, 1)

    def test_abort_receiver_and_room_changes_never_publish(self):
        for mode in ('abort', 'receiver', 'room', 'finished'):
            recv = object()
            req = NS(rid='a', bootstrap_room=3, finished_reason=None)
            dr = NS(req=req, kv_receiver=recv)
            q = NS(transfer_queue=NS(locally_aborted_rids=set()), _send_kv_metadata=Mock(), _pending_page_metadata=[(recv, 3, dr, 64, np.array([1]), None, {})])
            if mode == 'abort': q.transfer_queue.locally_aborted_rids.add('a')
            if mode == 'receiver': dr.kv_receiver = object()
            if mode == 'room': req.bootstrap_room = 4
            if mode == 'finished': req.finished_reason = object()
            M.flush_pending_metadata(q)
            q._send_kv_metadata.assert_not_called()
            self.assertFalse(q._pending_page_metadata)

    def test_async_predicate_and_required_runtime_import(self):
        tree = ast.parse((ROOT / 'hcu_sglang/disagg/decode.py').read_text())
        imported = {
            alias.name for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == 'sglang.srt.runtime_context'
            for alias in node.names
        }
        self.assertIn('get_spec', imported)
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_use_async_page_metadata')
        options = NS(algorithm='DFLY', fake=False)
        scope = {'_is_hcu':True, 'get_spec':lambda: NS(speculative_algorithm=options.algorithm),
                 'TransferBackend':NS(MOONCAKE='mooncake'), '_is_fake_transfer':lambda _: options.fake}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<predicate>', 'exec'), scope)
        queue = NS(transfer_backend='mooncake', scheduler=NS(enable_hisparse=False))
        request = NS(req=object())
        check = lambda: scope['_use_async_page_metadata'](queue, request)
        self.assertTrue(check())
        options.fake = True
        self.assertFalse(check())
        options.fake = False
        queue.scheduler.enable_hisparse = True
        self.assertFalse(check())
        queue.scheduler.enable_hisparse = False
        options.algorithm = None
        self.assertFalse(check())

    def test_cpu_page_order_empty_and_dtype(self):
        for length in (0, 1, 63, 64, 65, 4097):
            values = torch.arange(128, 128 + length)
            for dtype in (None, np.int32):
                result = M.enqueue_page_indices(values, 64, dtype)
                np.testing.assert_array_equal(result, (values[::64] // 64).numpy())
                self.assertEqual(result.dtype, np.int64 if dtype is None else dtype)


@unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
class GPUTests(unittest.TestCase):
    def test_gpu_pages(self):
        for length in (0, 1, 63, 64, 65, 4097):
            values = torch.arange(128, 128 + length, device='cuda')
            result = M.enqueue_page_indices(values, 64, np.int32)
            result.event.synchronize()
            np.testing.assert_array_equal(result.resolve(), np.arange(128, 128 + length)[::64] // 64)


if __name__ == '__main__':
    unittest.main(verbosity=2)
