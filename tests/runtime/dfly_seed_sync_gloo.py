import argparse
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from hcu_sglang.prefill_graph_sync import MLPSyncBatchInfo
from hcu_sglang.speculative_dfly.phase_plan import PROTOCOL, plan_phase
from sglang.srt.managers.scheduler_components import dp_attn as native
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4
    parallel = SimpleNamespace(tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(4)))
    results = []
    try:
        with patch.object(native, 'get_parallel', return_value=parallel), patch.object(native, '_ENABLE_METRICS_DP_ATTENTION', False):
            for epoch, after_seed, mask, seeds in (
                (0, False, 15, [0,3,0,0]),
                (1, True, 15, [1,0,0,0]),
                (2, False, 0 if rank == 2 else 15, [0,3,0,0]),
            ):
                info = MLPSyncBatchInfo(num_dp_ranks=4, tp_size=1, cp_size=1,
                    num_tokens=seeds[rank] or 4, num_tokens_for_logprob=4,
                    can_run_decode_cuda_graph=seeds[rank] == 0, can_run_draft_cuda_graph=True,
                    can_run_prefill_cuda_graph=False, is_extend_in_batch=False,
                    local_can_run_tbo=False, local_forward_mode=ForwardMode.DECODE.value,
                    dfly_phase_fields=(seeds[rank],4,mask,int(after_seed),epoch,PROTOCOL,1))
                info.all_gather(device='cpu', group=dist.group.WORLD)
                plan = plan_phase(info.tp0_info_cpu[:,12:19].tolist(), rank)
                expected = ('SEED','NORMAL','LEGACY')[epoch]
                assert plan.phase == expected, plan
                if epoch == 0:
                    assert plan.bucket == 4 and plan.counts == tuple(seeds)
                    assert plan.role == ('SEED' if rank == 1 else 'SEED_IDLE')
                results.append(vars(plan))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir/f'rank{rank}.json').write_text(json.dumps(results, indent=2))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
