from dataclasses import MISSING, fields
import inspect
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch


class Hyv4PDSchedulingTests(unittest.TestCase):
    def test_fresh_pd_rows_seed_before_merging_into_relayed_draft_rows(self):
        from hcu_sglang import prefill_graph_sync as sync
        from hcu_sglang import speculative_dfly as dfly
        from sglang.srt.disaggregation import decode as native
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        class HiddenMode(int):
            def need_capture(self):
                return False

        def draft(row):
            state = DFlashDraftInputV2.create_idle_input(torch.device('cpu'))
            state.future_indices = torch.tensor([row])
            return state

        def batch(row, state, cpu_lengths):
            value = object.__new__(sync.ScheduleBatch)
            for field in fields(sync.ScheduleBatch):
                default = field.default
                if default is MISSING:
                    default = field.default_factory() if field.default_factory is not MISSING else None
                setattr(value, field.name, default)
            value.reqs = [NS(decode_batch_idx=0, beam_group=None)]
            value.spec_algorithm = NS(is_none=lambda: False)
            value.spec_info = state
            value.seq_lens = torch.tensor([30 if state else 12])
            value.seq_lens_cpu = cpu_lengths
            value.orig_seq_lens = value.seq_lens.to(torch.int32)
            value.req_pool_indices = torch.tensor([row])
            value.req_pool_indices_cpu = torch.tensor([row])
            value.input_ids = None
            value.device = 'cpu'
            value.model_config = NS(is_encoder_decoder=False)
            value.sampling_info = NS(merge_batch=lambda other: None,
                                    penalizer_orchestrator=NS(is_required=False))
            value.return_hidden_states_mode = HiddenMode(0)
            value.return_logprob = False
            value.has_grammar = False
            value.is_prefill_only = False
            value.hisparse_coordinator = None
            value.filter_batch = lambda: None
            value.is_empty = lambda: len(value.reqs) == 0
            value.merge_batch = MethodType(sync.ScheduleBatch.merge_batch, value)
            return value

        running_state = draft(7)
        running = batch(7, running_state, None)
        fresh = batch(11, None, torch.tensor([12]))
        prebuilt = [fresh, None]
        updates = []
        scheduler = NS(chunked_req=None, enable_hisparse=False,
                       tp_worker=NS(model_runner=NS(dfly_seed_phase_enabled=False)),
                       batch_result_processor=NS(process_batch_result_prebuilt=lambda value: None),
                       dp_attn_adapter=NS(maybe_prepare_mlp_sync_batch=lambda value: value),
                       get_new_prebuilt_batch=lambda running: prebuilt.pop(0))

        def update(value):
            updates.append(value)
            if value.spec_info is None:
                sync.ScheduleBatch.prepare_for_decode(value)
            return value

        scheduler.update_running_batch = update
        original = inspect.unwrap(native.SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run)
        dispatch = getattr(dfly, 'next_pd_decode_batch', lambda original, scheduler, running_batch:
                           original(scheduler, running_batch))
        with patch('sglang.srt.runtime_context.get_spec', return_value=NS(speculative_algorithm='DFLY')), \
             patch('sglang.srt.runtime_context.get_disagg', return_value=NS(disaggregation_mode='decode')), \
             patch.object(native, 'set_schedule_time_batch'), \
             patch.object(sync.SB, 'get_exec', return_value=NS(mamba=NS(enable_mamba_extra_buffer=False))), \
             patch.object(sync.SB, 'alloc_for_decode', side_effect=lambda value, **kwargs:
                          value.seq_lens_cpu + 1):
            first = dispatch(original, scheduler, running_batch=running)
            self.assertIs(first.batch_to_run, fresh)
            self.assertIs(first.running_batch, running)
            self.assertIs(running.spec_info, running_state)
            self.assertIsNone(running.seq_lens_cpu)
            self.assertEqual(running.seq_lens.tolist(), [30])
            self.assertEqual(running_state.future_indices.tolist(), [7])
            self.assertEqual(fresh.seq_lens_cpu.tolist(), [13])
            fresh.spec_info = draft(11)
            fresh.seq_lens_cpu = None
            second = dispatch(original, scheduler, running_batch=running)
            self.assertIs(second.batch_to_run, running)
            self.assertIs(second.running_batch, running)
            self.assertIs(running.spec_info, running_state)
            self.assertEqual(running.spec_info.future_indices.tolist(), [7, 11])
            self.assertEqual(running.req_pool_indices.tolist(), [7, 11])
            self.assertEqual(updates, [fresh, running])
            self.assertIsNone(getattr(scheduler, '_hy4_dfly_seed_batch', None))


if __name__ == '__main__':
    unittest.main()
