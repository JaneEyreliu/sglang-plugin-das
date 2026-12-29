import sys, time, torch
sys.path.insert(0, '/workspace/sgl0522_hy4_flash/experiments/hs_v4_p1_1223/plugin')
from hcu_sglang import spec_fuse

device = 'cuda:0'
torch.manual_seed(42)

for bs in (1, 4, 16):
    for W in (7,):
        for idx_dtype in (torch.int32, torch.int64):
            max_reqs, dev_buf_size, page_size, num_layers = 64, 8192, 64, 42
            buf_cols = dev_buf_size + page_size
            extra_start = dev_buf_size + 1
            bank_start = extra_start + 7

            req_pool_indices = torch.randperm(max_reqs, device=device)[:bs].to(idx_dtype)
            seq_lens = torch.randint(0, 20000, (bs,), device=device, dtype=idx_dtype)
            seq_lens[0] = dev_buf_size - 3
            verify_cache_locs = torch.randperm(50000, device=device)[:bs * W].to(idx_dtype) + 100
            req_to_device_buffer = torch.randint(1, 100000, (max_reqs, buf_cols), device=device, dtype=idx_dtype)
            req_to_token = torch.randint(1, 50000, (max_reqs, 30000), device=device, dtype=idx_dtype)
            req_to_host_pool = torch.randint(1, 200000, (max_reqs, 30000), device=device, dtype=torch.int64)
            uniq_c = torch.randperm(40000, device=device)[:bs * W].to(idx_dtype) + 50001
            for r in range(bs):
                for s in range(W):
                    req_to_token[req_pool_indices[r], seq_lens[r] + s] = uniq_c[r * W + s]

            # --- Test 1: prepare_verify ---
            tok_ref = torch.full((num_layers, max_reqs, buf_cols), -1, device=device, dtype=torch.int32)
            loc_ref = torch.zeros((num_layers, max_reqs, buf_cols), device=device, dtype=torch.int32)
            map_ref = torch.zeros(100000, device=device, dtype=idx_dtype)
            tok_hip, loc_hip, map_hip = tok_ref.clone(), loc_ref.clone(), map_ref.clone()

            row_indices = torch.repeat_interleave(req_pool_indices, W)
            offsets = torch.arange(bs * W, dtype=torch.int64, device=device) % W
            token_positions = torch.repeat_interleave(seq_lens.to(torch.int64), W) + offsets
            columns = extra_start + offsets
            device_locs = req_to_device_buffer[row_indices, columns]
            tok_ref[:, row_indices, columns] = token_positions.to(torch.int32).unsqueeze(0)
            loc_ref[:, row_indices, columns] = device_locs.to(torch.int32).unsqueeze(0)
            map_ref[verify_cache_locs] = device_locs

            ok = spec_fuse.prepare_verify_fused(
                req_pool_indices, seq_lens, verify_cache_locs, req_to_device_buffer,
                tok_hip, loc_hip, map_hip, W, extra_start
            )
            assert ok
            torch.cuda.synchronize()
            assert torch.equal(tok_ref, tok_hip), f'prepare tok mismatch bs={bs} dt={idx_dtype}'
            assert torch.equal(loc_ref, loc_hip), f'prepare loc mismatch bs={bs} dt={idx_dtype}'
            assert torch.equal(map_ref, map_hip), f'prepare map mismatch bs={bs} dt={idx_dtype}'

            # --- Test 2: commit_accept ---
            accept_indices = torch.full((bs, W), -1, device=device, dtype=idx_dtype)
            for r in range(bs):
                cnt = (r % W) + 1
                for s in range(cnt):
                    accept_indices[r, s] = r * W + s

            rpi2 = req_pool_indices[:, None]
            valid = accept_indices >= 0
            counts = valid.sum(dim=1)
            steps = torch.arange(W, device=device)
            positions = seq_lens[:, None].to(torch.int64) + steps
            row_offsets = torch.arange(bs, device=device)[:, None] * W
            source_offsets = torch.where(valid, accept_indices, row_offsets + steps)
            src_ref = map_ref[verify_cache_locs[source_offsets]].clone()
            canon_locs = req_to_token[rpi2, positions]
            cache_mask = valid & ((positions < dev_buf_size) | (steps == counts[:, None] - 1))
            cache_positions = torch.where(cache_mask, positions.clamp(max=dev_buf_size), bank_start + steps)
            cache_locs = req_to_device_buffer[rpi2, cache_positions]
            dst_ref = torch.where(cache_mask, cache_locs, src_ref)
            host_ref = req_to_host_pool[rpi2, positions]
            map_ref.index_fill_(0, verify_cache_locs.to(torch.int64), 0)
            map_ref[canon_locs] = torch.where(cache_mask, cache_locs, 0)
            bank_cols = bank_start + steps
            tok_ref[:, rpi2, bank_cols] = torch.where(valid & ~cache_mask, positions.to(torch.int32), torch.full_like(positions, -1, dtype=torch.int32))
            tok_ref[:, rpi2, cache_positions] = torch.where(cache_mask, positions.to(torch.int32), tok_ref[:, rpi2, cache_positions])
            loc_ref[:, rpi2, cache_positions] = torch.where(cache_mask, cache_locs.to(torch.int32), loc_ref[:, rpi2, cache_positions])

            src_hip = torch.empty(bs * W, device=device, dtype=map_hip.dtype)
            dst_hip = torch.empty(bs * W, device=device, dtype=map_hip.dtype)
            host_hip = torch.empty(bs * W, device=device, dtype=req_to_host_pool.dtype)
            ok = spec_fuse.commit_accept_fused(
                req_pool_indices, seq_lens, accept_indices, verify_cache_locs,
                map_hip, req_to_token, req_to_device_buffer, req_to_host_pool,
                tok_hip, loc_hip, src_hip, dst_hip, host_hip,
                W, dev_buf_size, bank_start
            )
            assert ok
            torch.cuda.synchronize()
            assert torch.equal(src_ref.flatten(), src_hip), 'commit src mismatch'
            assert torch.equal(dst_ref.flatten(), dst_hip), 'commit dst mismatch'
            assert torch.equal(host_ref.flatten(), host_hip), 'commit host mismatch'
            assert torch.equal(map_ref, map_hip), 'commit map mismatch'
            assert torch.equal(tok_ref, tok_hip), 'commit tok mismatch'
            assert torch.equal(loc_ref, loc_hip), 'commit loc mismatch'

print('ALL_SPEC_FUSE_UNIT_TESTS_PASSED! (bs=1,4,16 x int32,int64)')
