import sys
import types
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from test_hyv4_dp_dfly import extract


class DecodeCPULengthTests(unittest.TestCase):
    def test_allocation_and_increment_after_speculative_state_is_cleared(self):
        for speculative, present in ((False, False), (False, True), (True, False)):
            with self.subTest(speculative=speculative, present=present):
                original = torch.tensor([10, 20])
                cpu = original.clone() if present else None
                batch = NS(
                    seq_lens=original.clone(), seq_lens_cpu=cpu,
                    orig_seq_lens=original.clone(), spec_info=None,
                    spec_algorithm=NS(is_none=lambda: not speculative),
                    sampling_info=NS(penalizer_orchestrator=NS(is_required=False)),
                    model_config=NS(is_encoder_decoder=False),
                    reqs=[NS(decode_batch_idx=0), NS(decode_batch_idx=0)],
                    hisparse_coordinator=None,
                )
                seen = []
                def allocate(incoming, token_per_req):
                    self.assertEqual(token_per_req, 1)
                    torch.testing.assert_close(incoming.seq_lens_cpu, original)
                    self.assertEqual(incoming.seq_lens_cpu.device.type, "cpu")
                    if present:
                        self.assertIs(incoming.seq_lens_cpu, cpu)
                    seen.append(incoming.seq_lens_cpu.clone())
                    return torch.tensor([30, 40])
                runtime = types.ModuleType("sglang.srt.runtime_context")
                runtime.get_disagg = lambda: NS(disaggregation_mode="decode")
                native = NS(
                    torch=torch, ForwardMode=NS(DECODE="decode"),
                    strip_beam_tail=lambda _: None, append_beam_tail=lambda _: None,
                    alloc_for_decode=allocate,
                    get_exec=lambda: NS(mamba=NS(enable_mamba_extra_buffer=False)),
                )
                fn = extract("hcu_sglang/prefill_graph_sync.py", "ScheduleBatch",
                             "prepare_for_decode", dict(SB=native))
                with patch.dict(sys.modules, {runtime.__name__: runtime}):
                    fn(batch)
                self.assertEqual(len(seen), 1)
                torch.testing.assert_close(batch.seq_lens, original + 1)
                torch.testing.assert_close(batch.seq_lens_cpu, original + 1)
                self.assertEqual([r.decode_batch_idx for r in batch.reqs], [1, 1])

    def test_existing_speculative_preparation_keeps_ownership(self):
        calls = []
        batch = NS(
            spec_algorithm=NS(is_none=lambda: False),
            spec_info=object(), seq_lens_cpu=None,
        )
        module = types.ModuleType("sglang.srt.speculative.spec_utils")
        module.spec_prepare_for_decode = lambda incoming: calls.append(incoming)
        fn = extract("hcu_sglang/prefill_graph_sync.py", "ScheduleBatch",
                     "prepare_for_decode", dict(SB=NS(ForwardMode=NS(DECODE="decode"))))
        with patch.dict(sys.modules, {module.__name__: module}):
            fn(batch)
        self.assertEqual(calls, [batch])
        self.assertIsNone(batch.seq_lens_cpu)


if __name__ == "__main__":
    unittest.main()
