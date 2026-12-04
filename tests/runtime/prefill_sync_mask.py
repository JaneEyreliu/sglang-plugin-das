from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as S
import json
import os
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang import prefill_graph_sync as O
from sglang.srt.managers.scheduler_components import dp_attn as N
from sglang.srt.plugins.hook_registry import HookRegistry


class Operations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))


class PrefillSyncMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HookRegistry.reset()
        O.register_hooks()
        HookRegistry.apply_hooks()

    def exercise(self, mask, dp=8, tp=1, cp=1, device='cpu'):
        info = N.MLPSyncBatchInfo(
            num_dp_ranks=dp, tp_size=tp, cp_size=cp,
            num_tokens=3, num_tokens_for_logprob=1,
            can_run_decode_cuda_graph=True, can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=True, is_extend_in_batch=False,
            local_can_run_tbo=True, local_forward_mode=N.ForwardMode.DECODE.value,
        )
        fallback = info._get_fallback_tensor('cpu')
        rows = info._get_local_tensor('cpu').repeat(dp * tp * cp, 1)
        for rank in range(len(rows)):
            rows[rank, 0] = rank + 3
            rows[rank, 1] = rank + 1
            rows[rank, 10] = 100 + rank
            rows[rank, 12:19] = torch.tensor([rank, rank + 1, 15, 0, 8, 1, 1])
        expected = rows.clone()
        if len(mask) >= len(rows):
            for rank in range(len(rows)):
                if mask[rank] == 0:
                    expected[rank].copy_(fallback)
        staged = rows.to(device)
        active_cpu = torch.tensor(mask, dtype=torch.int32)
        active = active_cpu.to(device)
        parallel = S(tp_group=S(active_ranks_cpu=active_cpu, active_ranks=active))
        exchanged = []

        def exchange(output, local, group):
            output.copy_(staged.flatten())
            exchanged.append(output)

        with patch.object(N, 'get_parallel', return_value=parallel), \
             patch.object(N, '_ENABLE_METRICS_DP_ATTENTION', False), \
             patch.object(O, 'exchange_sync_rows', side_effect=exchange):
            info.all_gather(device=device, group=object())
        torch.testing.assert_close(exchanged[0].cpu().view_as(expected), expected, rtol=0, atol=0)
        expected_dp = expected.view(dp, tp * cp, 19)[:, 0, :]
        torch.testing.assert_close(info.tp0_info_cpu, expected_dp, rtol=0, atol=0)
        self.assertEqual(info.global_num_tokens, expected_dp[:, 0].tolist())
        self.assertEqual(info.global_num_tokens_for_logprob, expected_dp[:, 1].tolist())
        self.assertEqual(info.can_run_decode_cuda_graph, bool(expected_dp[:, 2].min()))
        self.assertEqual(info.can_run_draft_cuda_graph, bool(expected_dp[:, 8].min()))
        return info

    def test_all_active(self):
        self.exercise([1] * 8)

    def test_inactive_rows_keep_every_fallback_field(self):
        self.exercise([0, 1, 1, 0, 1, 1, 1, 0])

    def test_all_inactive(self):
        self.exercise([0] * 8)

    def test_nonzero_activity_values_are_preserved(self):
        self.exercise([-1, 2, 0, 1, 3, 1, 0, -2])

    def test_dp_tp_cp_layout_and_noncontiguous_tp0_view(self):
        self.exercise([0, 1, 0, 1, 1, 0, 1, 0], dp=2, tp=2, cp=2)

    def test_short_activity_mask_preserves_existing_all_active_fallback(self):
        self.exercise([0, 1])

    def test_long_activity_mask_ignores_extra_slots(self):
        self.exercise([1] * 7 + [0, 0, 0])

    def test_mask_does_not_dispatch_boolean_advanced_indexing(self):
        operations = Operations()
        with operations:
            self.exercise([1, 0, 1, 0, 1, 1, 1, 0])
        forbidden = [name for name in operations.names if 'index_put' in name or 'nonzero' in name]
        self.assertEqual(forbidden, [])

    @unittest.skipUnless(os.environ.get('HCU_PLUGIN_RUN_GPU_TESTS') == '1', 'GPU opt-in')
    def test_gpu_mask_values_and_profile(self):
        torch.cuda.set_device(0)
        for mask in ([1] * 8, [0, 1, 1, 0, 1, 1, 1, 0], [0] * 8):
            self.exercise(mask, device='cuda')
        profile_dir = Path(os.environ['HCU_PLUGIN_MASK_PROFILE_DIR'])
        profile_dir.mkdir(parents=True, exist_ok=False)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            self.exercise([0, 1, 1, 0, 1, 1, 1, 0], device='cuda')
        path = profile_dir/'mask.trace.json'
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
        nonzero = [e for e in events if e.get('name') == 'aten::nonzero']
        small_d2h = [e for e in events if e.get('cat') == 'gpu_memcpy' and 'DtoH' in e.get('name', '') and str(e.get('args', {}).get('bytes')) == '4']
        where = [e for e in events if e.get('name') == 'aten::where']
        self.assertFalse(nonzero)
        self.assertFalse(small_d2h)
        self.assertTrue(where)
        (profile_dir/'summary.json').write_text(json.dumps(dict(nonzero_count=len(nonzero),d2h_4b_count=len(small_d2h),where_count=len(where)),indent=2))


if __name__ == '__main__':
    unittest.main()
