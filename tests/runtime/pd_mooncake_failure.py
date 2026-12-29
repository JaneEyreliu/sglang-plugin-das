from collections import defaultdict
from queue import SimpleQueue
from threading import Lock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager
from hcu_sglang.disagg.common_utils import TransferKVChunk
from hcu_sglang.disagg.transport_hidden_events import PDHiddenEventManager
from hcu_sglang.disagg.transport_source_drain import SourceDrainTracker
from hcu_sglang.disagg.worker import transfer_worker


class Sender:
    _room_notify_targets = CommonKVManager._room_notify_targets
    conclude_failure = CommonKVManager.conclude_failure
    conclude_transfer = CommonKVManager.conclude_transfer
    _prefill_unique_rank = CommonKVManager._prefill_unique_rank
    _encode_kv_status_message = CommonKVManager._encode_kv_status_message
    parse_kv_status_message = CommonKVManager.parse_kv_status_message
    send_kv_status_message = CommonKVManager.send_kv_status_message
    kv_status_msg_carries_reason = True
    kv_status_msg_tag = None
    pp_size = attn_cp_size = 1
    pp_rank = attn_cp_rank = 0
    attn_tp_rank = 3
    enable_staging = enable_trace = False
    enable_deferred_decode_kv_release = is_mla_backend = True
    deferred_bootstrap = None
    bootstrap_port = 8998

    def __init__(self):
        self.session_lock = Lock()
        self.failure_lock = Lock()
        self.session_failures = defaultdict(int)
        self.failed_sessions = set()
        self.state_layout_rejections = {}
        self.request_status = {}
        self.failure_records = {}
        self.transfer_infos = {}
        self.req_to_decode_prefix_len = {}
        self.decode_kv_args_table = {}
        self._staging_outstanding = defaultdict(int)
        self._source_drain = SourceDrainTracker()
        self.kv_args = NS(kv_data_ptrs=[1], state_types=[])
        events = self.pd_hidden_events = PDHiddenEventManager(self)
        self._mark_session_failed_and_sync = events.mark_session_failed_and_sync
        self._wake_pd_hidden_ack_waiters = events.wake_ack_waiters
        self._has_pd_hidden_state = events.has_state
        self._without_pd_hidden_state = events.without_state
        self._get_dsa_cache_transfer_skip_flags = lambda info: (False, False)
        self._notify_transfer_waiters = Mock()
        self._maybe_ack_drained_abort = Mock()
        self._poison_unsettled_send = Mock()
        self.poison_deferred_ack_room = Mock()
        self._send_multipart_locked = Mock()
        self.send_kvcache = Mock(return_value=0)
        self.maybe_send_extra = Mock(return_value=0)
        self.send_aux = Mock(return_value=0)
        self.check_status = self.request_status.get
        self.update_status = self.request_status.__setitem__
        self.record_failure = self.failure_records.setdefault

    def enqueue(self, q, room):
        self.request_status[room] = KVPoll.WaitingForInput
        req = NS(room=room, endpoint="127.0.0.1", dst_port=8000+room,
                 is_dummy=False, mooncake_session_id=str(room),
                 dst_kv_indices=[0], dst_device_kv_indices=None, required_dst_info_num=1)
        self.transfer_infos[room] = {0: req}
        self.decode_kv_args_table[str(room)] = NS(
            registration_error=None, requires_dcp_relayout=False, dst_aux_ptrs=[],
            dst_kv_ptrs=[2], dst_kv_layer_ids=[0], dst_kv_item_len=64,
            dst_attn_tp_size=1, v4_transfer_metadata=None)
        chunk = TransferKVChunk(room, [0], slice(0, 1), True, 0, None)
        self._source_drain.publish(chunk, q, lambda: True)
        return chunk


class PDTransferFailureTests(unittest.TestCase):
    def test_worker_failure_then_success(self):
        for case in ("missing", "mismatch", "send", "state", "hidden"):
            with self.subTest(case=case):
                m, q = Sender(), SimpleQueue()
                chunk = m.enqueue(q, 1)
                m.enqueue(q, 2)
                q.put(None)
                if case == "missing":
                    del m.decode_kv_args_table["1"]
                elif case == "mismatch":
                    m.transfer_infos[1][0].dst_kv_indices = []
                elif case == "send":
                    m.send_kvcache.side_effect = [-1, 0]
                elif case == "hidden":
                    chunk.state_indices = [[1]]
                    m._has_pd_hidden_state = lambda state: bool(state)
                    m._pd_hidden_state_index = lambda: 0
                    m._begin_pd_hidden_transfer = m.pd_hidden_events.begin_transfer
                    m._end_pd_hidden_transfer = m.pd_hidden_events.end_transfer
                    m._send_pd_hidden_packet = Mock(return_value=(-1, False))
                    m._release_or_mark_pd_hidden_done = Mock()
                else:
                    chunk.state_indices = [[1]]
                    m.maybe_send_extra.return_value = -1
                transfer_worker(m, q, None)
                self.assertTrue(m._source_drain.drained(1))
                self.assertTrue(m._source_drain.drained(2))
                self.assertFalse(m._staging_outstanding)
                self.assertEqual(m.request_status, {1: KVPoll.Failed, 2: KVPoll.Success})
                messages = [m.parse_kv_status_message(c.args[1])
                            for c in m._send_multipart_locked.call_args_list]
                self.assertEqual(messages[0], (1, KVPoll.Failed, 3, m.failure_records[1]))
                self.assertEqual(messages[1][:3], (2, KVPoll.Success, 3))
                self.assertEqual(len(messages), 2)
                if case in ("send", "state", "hidden"):
                    m._poison_unsettled_send.assert_called_once_with(1)
                    self.assertEqual(m.failed_sessions, {"1"})
                else:
                    self.assertFalse(m.failed_sessions)
                    m._poison_unsettled_send.assert_not_called()

    def test_unknown_submission_retains_source_and_reports_failure(self):
        m, q = Sender(), SimpleQueue()
        m.enqueue(q, 1)
        m.enqueue(q, 2)
        q.put(None)
        m.send_kvcache.side_effect = [RuntimeError("uncertain"), 0]
        transfer_worker(m, q, None)
        self.assertFalse(m._source_drain.drained(1))
        m.poison_deferred_ack_room.assert_called_once_with(1)
        self.assertTrue(m._source_drain.drained(2))
        self.assertEqual(m.request_status, {1: KVPoll.Failed, 2: KVPoll.Success})
        self.assertEqual(m.parse_kv_status_message(m._send_multipart_locked.call_args_list[0].args[1]),
                         (1, KVPoll.Failed, 3, "uncertain"))

    def test_failure_fanout_ack_and_late_room(self):
        m, q = Sender(), SimpleQueue()
        chunk = m.enqueue(q, 1)
        req = m.transfer_infos[1][0]
        m.transfer_infos[1].update({1: req, 2: NS(is_dummy=True),
                                   3: NS(is_dummy=False, endpoint="127.0.0.1", dst_port=9999)})
        waiter = SimpleQueue()
        m.pd_hidden_events.ack_waiters[(1, 3, 0)] = (waiter, chunk)
        def fail():
            m._mark_session_failed_and_sync(kv_chunk=chunk, req=req,
                                             prefill_unique_rank=3, failure_reason="timeout")
        fail()
        self.assertIs(waiter.get_nowait(), chunk)
        self.assertEqual(m._send_multipart_locked.call_count, 2)
        m.request_status.clear()
        m.failure_records.clear()
        fail()
        self.assertFalse(m.request_status)
        self.assertFalse(m.failure_records)
        self.assertEqual(m._send_multipart_locked.call_count, 2)


if __name__ == "__main__":
    unittest.main()
