import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.mem_cache import hyv4_staged_backup as staged
from hcu_sglang import hicache_pool_fix as fix


class Hyv4HiCacheFP8Tests(unittest.TestCase):
    def test_unsupported_one_layer_uses_staged_with_explicit_override_preserved(self):
        name = "SGLANG_OPT_HICACHE_STAGED_LAYER_SPLIT_BACKUP"
        for value, one_layer, write_back, sharded, expected in (
            (None, False, True, True, True),
            ("0", False, True, True, False),
            ("1", True, True, True, True),
            (None, True, True, True, False),
            (None, False, False, True, False),
            (None, False, True, False, False),
        ):
            with self.subTest(value=value, one_layer=one_layer, write_back=write_back, sharded=sharded):
                buffers = [torch.zeros(1) for _ in range(6)]
                device = SimpleNamespace(kv_buffer=buffers, device="cpu")
                pool = SimpleNamespace(device_pool=device, layer_num=2, layout="page_first",
                                       target_layer_num=2, _host_layer_index=lambda layer: {2: 0, 5: 1}[layer],
                                       can_use_jit=one_layer, can_use_write_back_jit=write_back,
                                       mtp_draft_device_pools=(),
                                       _is_device_layer_sharded=lambda _: sharded,
                                       _owned_device_layer_ids=lambda _: (2, 5))
                marker = object()
                envs = SimpleNamespace(SGLANG_OPT_HICACHE_STAGED_LAYER_SPLIT_BACKUP=SimpleNamespace(
                    get=lambda: os.environ.get(name, "0") == "1"))
                with patch.dict(os.environ, {}, clear=True), patch.object(staged, "is_hcu", return_value=True), \
                     patch("sglang.srt.environ.envs", envs):
                    if value is not None:
                        os.environ[name] = value
                    self.assertIs(staged.around_host_init(lambda *args: marker, pool), marker)
                pointers = pool._layer_split_staged_src_ptrs
                if expected:
                    self.assertEqual(pointers.tolist(), [buffers[2].data_ptr(), buffers[5].data_ptr()])
                else:
                    self.assertIsNone(pointers)

    def test_padding_precedes_draft_without_addressing_unowned_device_layers(self):
        buffers = [torch.zeros(1) for _ in range(6)]
        draft = torch.ones(1)
        device = SimpleNamespace(kv_buffer=buffers, device="cpu")
        pool = SimpleNamespace(device_pool=device, layer_num=4, target_layer_num=3,
                               layout="page_first", can_use_jit=False, can_use_write_back_jit=True,
                               mtp_draft_device_pools=(SimpleNamespace(kv_buffer=[draft]),),
                               _is_device_layer_sharded=lambda _: True,
                               _owned_device_layer_ids=lambda _: (2, 5),
                               _host_layer_index=lambda layer: {2: 0, 5: 1}[layer])
        envs = SimpleNamespace(SGLANG_OPT_HICACHE_STAGED_LAYER_SPLIT_BACKUP=SimpleNamespace(get=lambda: False))
        with patch.dict(os.environ, {}, clear=True), patch.object(staged, "is_hcu", return_value=True), \
             patch("sglang.srt.environ.envs", envs):
            staged.around_host_init(lambda *args: None, pool)
        self.assertEqual(pool._layer_split_staged_src_ptrs.tolist(),
                         [buffers[2].data_ptr(), buffers[5].data_ptr(), buffers[2].data_ptr(), draft.data_ptr()])

    def test_indexer_view_maps_sparse_layers_without_changing_device_storage(self):
        buffers = [torch.full((2, 4), layer, dtype=torch.uint8) for layer in (0, 1, 5, 9)]
        device = SimpleNamespace(indexer_layer_ids=(0, 1, 5, 9), layer_num=10,
                                 start_layer=0, index_k_with_scale_buffer=buffers)
        host = SimpleNamespace()
        view = fix._pool_view(host, device)
        self.assertIs(view.index_k_with_scale_buffer[5], buffers[2])
        self.assertIs(view.index_k_with_scale_buffer[9], buffers[3])
        self.assertIsNone(view.index_k_with_scale_buffer[2])
        self.assertIs(device.index_k_with_scale_buffer, buffers)
        self.assertIs(fix._pool_view(host, device), view)

    def test_indexer_init_failure_restores_device_and_draft_identity(self):
        device = SimpleNamespace(indexer_layer_ids=(5,), layer_num=10, start_layer=0,
                                 index_k_with_scale_buffer=[torch.ones(2, 4)],
                                 layer_shard_enabled=False)
        host = SimpleNamespace(device_pool=device, mtp_draft_device_pools=(),
                               _live_target_layers=[5])
        def fail(incoming):
            self.assertIsNot(incoming.device_pool, device)
            raise RuntimeError("allocation failed")
        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            fix._around_init_kv_buffer(fail, host)
        self.assertIs(host.device_pool, device)
        self.assertEqual(host.mtp_draft_device_pools, ())

    def test_indexer_rejects_empty_owned_storage_and_skips_remote_layer(self):
        device = SimpleNamespace(indexer_layer_ids=(5, 9), layer_num=10, start_layer=0,
                                 index_k_with_scale_buffer=[torch.empty(0, 4), torch.empty(0, 4)],
                                 layer_shard_enabled=True, _is_layer_owned=lambda layer: layer == 5)
        view = fix._pool_view(SimpleNamespace(), device)
        with self.assertRaisesRegex(ValueError, "no index storage"):
            fix._transfer_buffer(view, 5)
        self.assertIsNone(fix._transfer_buffer(view, 9))

    @unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "HCU opt-in")
    def test_sharded_indexer_native_backup_and_restore_preserve_packed_pages(self):
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost

        pages, page_size, row_bytes = 8, 64, 64 * (128 + 4)
        codes = [((torch.arange(pages * row_bytes).reshape(pages, row_bytes) + layer * 37) % 251).to(torch.uint8)
                 for layer in range(2)]
        sources = [value.cuda() for value in codes]
        draft_code = ((torch.arange(pages * row_bytes).reshape(pages, row_bytes) + 83) % 251).to(torch.uint8)
        draft_buffer = draft_code.cuda()
        device = SimpleNamespace(layer_shard_enabled=True, device="cuda", layer_num=6,
                                 index_k_with_scale_buffer=sources, indexer_layer_ids=(1, 4), start_layer=0,
                                 _is_layer_owned=lambda layer: layer in (1, 4))
        pool = object.__new__(DSAIndexerPoolHost)
        pool._is_dummy = False
        pool.device_pool = device
        pool.layout = "page_first"
        pool.page_size = page_size
        pool.target_layer_num = 2
        pool.layer_num = 3
        pool._live_target_layers = [1, 4]
        pool._device_to_host_layer = {1: 0, 4: 1}
        pool.mtp_draft_device_pools = (SimpleNamespace(index_k_with_scale_buffer=[draft_buffer],
                                                      indexer_layer_ids=(0,), layer_num=1,
                                                      start_layer=0, layer_shard_enabled=False),)
        pool.indexer_page_stride_size = row_bytes
        pool.indexer_layout_dim = pool.layer_num * row_bytes
        pool.index_k_device_ptrs = torch.tensor([b.data_ptr() for b in sources + [draft_buffer]],
                                               dtype=torch.uint64, device="cuda")
        pool.index_k_with_scale_buffer = torch.full((pages, pool.layer_num, 1, row_bytes),
                                                    173, dtype=torch.uint8, pin_memory=True)
        src = torch.cat((torch.arange(3 * page_size, 4 * page_size), torch.arange(page_size))).long().cuda()
        dst = torch.cat((torch.arange(5 * page_size, 6 * page_size), torch.arange(page_size, 2 * page_size))).long()
        hook = staged.around_indexer_backup
        original = lambda p, *args: DSAIndexerPoolHost.backup_from_device_all_layer(p, *args)
        with patch.object(staged, "is_hcu", return_value=True):
            hook(original, pool, device, dst, src, "kernel")
        torch.cuda.synchronize()
        expected = torch.full_like(pool.index_k_with_scale_buffer, 173)
        for slot, code in enumerate(codes + [draft_code]):
            expected[5, slot, 0].copy_(code[3])
            expected[1, slot, 0].copy_(code[0])
        torch.testing.assert_close(pool.index_k_with_scale_buffer, expected, rtol=0, atol=0)
        for layer, slot in [(1, 0), (4, 1)]:
            sources[slot].fill_(227)
            fix._around_transfer_layer(DSAIndexerPoolHost.load_to_device_per_layer,
                                       pool, device, dst.cuda(), src, layer, "kernel")
            torch.cuda.synchronize()
            restored = torch.full_like(codes[slot], 227)
            restored[3].copy_(codes[slot][3])
            restored[0].copy_(codes[slot][0])
            torch.testing.assert_close(sources[slot].cpu(), restored, rtol=0, atol=0)
        draft_buffer.fill_(227)
        fix._around_transfer_layer(DSAIndexerPoolHost.load_to_device_per_layer,
                                   pool, pool.mtp_draft_device_pools[0], dst.cuda(), src,
                                   device.layer_num, "kernel", is_draft=True)
        torch.cuda.synchronize()
        restored = torch.full_like(draft_code, 227)
        restored[3].copy_(draft_code[3])
        restored[0].copy_(draft_code[0])
        torch.testing.assert_close(draft_buffer.cpu(), restored, rtol=0, atol=0)
        fix._around_transfer_layer(DSAIndexerPoolHost.load_to_device_per_layer,
                                   pool, device, dst.cuda(), src, 3, "kernel")

    @unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "HCU opt-in")
    def test_staged_owned_layers_and_native_load_preserve_packed_bytes(self):
        from sgl_kernel.kvcacheio import transfer_kv_per_layer_mla_pf_lf
        for dim, layers in ((528, 2), (656, 2), (528, 3), (656, 3)):
            with self.subTest(dim=dim, layers=layers):
                size, page = 512, 64
                codes = [((torch.arange(size * dim).reshape(size, 1, dim) + layer * 31) % 251).to(torch.uint8)
                         for layer in range(6)]
                buffers = [value.cuda() for value in codes]
                device = SimpleNamespace(kv_buffer=buffers, device="cuda")
                host = torch.full((size, layers, 1, dim), 173, dtype=torch.uint8, pin_memory=True)
                pool = SimpleNamespace(device_pool=device, layer_num=layers, layout="page_first",
                                       target_layer_num=layers, _host_layer_index=lambda layer: {2: 0, 5: 1}[layer],
                                       can_use_jit=False, can_use_write_back_jit=True,
                                       mtp_draft_device_pools=(), kv_buffer=host,
                                       staging_buffer=torch.empty((page, layers, 1, dim), dtype=torch.uint8, device="cuda"),
                                       page_size=page, dcp_size=1, dcp_rank=0,
                                       _is_device_layer_sharded=lambda _: True,
                                       _owned_device_layer_ids=lambda _: (2, 5))
                envs = SimpleNamespace(SGLANG_OPT_HICACHE_STAGED_LAYER_SPLIT_BACKUP=SimpleNamespace(get=lambda: False))
                with patch.dict(os.environ, {}, clear=True), patch.object(staged, "is_hcu", return_value=True), \
                     patch("sglang.srt.environ.envs", envs):
                    staged.around_host_init(lambda *args: None, pool)
                src = torch.cat((torch.arange(128, 192), torch.arange(64))).long()
                dst = torch.cat((torch.arange(64, 128), torch.arange(256, 320))).long()
                expected = host.clone()
                for local, layer in enumerate((2, 5)):
                    for target, source in zip(dst.tolist(), src.tolist(), strict=True):
                        expected[target, local].copy_(codes[layer][source])
                staged.around_backup(lambda *args: self.fail("must use staged backup"), pool, device,
                                     dst.cuda(), src.cuda(), "kernel")
                torch.cuda.synchronize()
                torch.testing.assert_close(host[:, :2], expected[:, :2], rtol=0, atol=0)
                written = set(dst.tolist())
                for row in range(size):
                    if row not in written:
                        self.assertTrue(bool((host[row] == 173).all()))
                for local, layer in enumerate((2, 5)):
                    restored = torch.full_like(buffers[layer], 227)
                    transfer_kv_per_layer_mla_pf_lf(
                        src=host, dst=restored, src_indices=dst.cuda(), dst_indices=src.cuda(),
                        layer_id=local, item_size=dim, src_layout_dim=layers * dim)
                    torch.cuda.synchronize()
                    golden = torch.full_like(codes[layer], 227)
                    for source in src.tolist():
                        golden[source].copy_(codes[layer][source])
                    torch.testing.assert_close(restored.cpu(), golden, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
