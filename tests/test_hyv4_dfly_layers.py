# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace as NS

import torch

from hcu_sglang.models.hyv4_flash.config import (
    SLIDING_ATTENTION,
    SPARSE_ATTENTION,
    parse_dfly_config,
)
from test_hyv4_dp_dfly import extract


def parse(*, formal=True, width=7, **changes):
    fields = dict(
        _dfly_formal=formal,
        num_hidden_layers=4,
        vocab_size=128,
        index_topk=512,
        layer_types=[SPARSE_ATTENTION] * 4,
        indexer_types=["full", "full", "shared", "full"],
        dfly_num_hidden_layers=2,
        dfly_mask_token_id=42,
        dfly_target_kv_layers=[2, 3],
        dfly_target_index_layer=[1, 3],
    )
    return parse_dfly_config(NS(**{**fields, **changes}), width)


class LayerConfigTests(unittest.TestCase):
    def test_draft_widths_require_positive_integers(self):
        for formal in (True, False):
            for name in ("dfly_intermediate_size", "dfly_hidden_correction_intermediate_size"):
                for value in (0, -1, True, False, 1.5, "8"):
                    with self.subTest(formal=formal, name=name, value=value):
                        with self.assertRaisesRegex(ValueError, name):
                            parse(formal=formal, **{name: value})

    def test_unsupported_logit_correction(self):
        for formal in (True, False):
            for value in (True, 0, "false", None):
                with self.subTest(formal=formal, value=value):
                    with self.assertRaisesRegex(ValueError, "dfly_enable_logit_correction"):
                        parse(formal=formal, dfly_enable_logit_correction=value)

    def test_legacy_fusion_flag(self):
        for formal in (True, False):
            for value in (True, 0, "false"):
                with self.subTest(formal=formal, value=value):
                    with self.assertRaisesRegex(ValueError, "slot0|dfly_use_mtp_fuse012"):
                        parse(formal=formal, dfly_use_mtp_fuse012=value)

    def test_supported_draft_options_preserve_layer_mapping(self):
        for formal in (True, False):
            for width in (None, 256):
                with self.subTest(formal=formal, width=width):
                    self.assertEqual(
                        parse(
                            formal=formal,
                            dfly_intermediate_size=width,
                            dfly_hidden_correction_intermediate_size=width,
                            dfly_enable_logit_correction=False,
                            dfly_use_mtp_fuse012=True,
                            dfly_mtp_fusion="slot0",
                        ),
                        parse(formal=formal),
                    )

    def test_kv_and_index_producers_can_differ(self):
        cfg = parse()
        self.assertEqual(cfg.target_kv_layers, (2, 3))
        self.assertEqual(cfg.target_index_layers, (1, 3))

    def test_formal_index_must_produce_topk(self):
        with self.assertRaisesRegex(ValueError, "full"):
            parse(dfly_target_index_layer=[2, 3])

    def test_formal_still_rejects_layer_zero(self):
        with self.assertRaises(ValueError):
            parse(dfly_target_kv_layers=[0, 3])

    def test_flash_sparse_layer_zero(self):
        cfg = parse(formal=False, dfly_target_kv_layers=[0, 3], dfly_target_index_layer=[0, 3])
        self.assertEqual(cfg.target_index_layers, (0, 3))
        self.assertEqual(cfg.target_kv_layers, (0, 3))

    def test_flash_window_layer_zero_cannot_supply_kv_or_indices(self):
        for name in ("dfly_target_kv_layers", "dfly_target_index_layer"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse(formal=False, layer_types=[SLIDING_ATTENTION] + [SPARSE_ATTENTION] * 3,
                      **{name: [0, 3]})

    def test_invalid_layer_lists(self):
        for name in ("dfly_target_kv_layers", "dfly_target_index_layer"):
            for layers in (1.5, [1], [1, 1], [True, 3], [1, 4], [-1, 3]):
                with self.subTest(name=name, layers=layers), self.assertRaises(ValueError):
                    parse(**{name: layers})

    def test_topk_must_be_positive_integer(self):
        for topk in (0, -1, True, 512.0):
            with self.subTest(topk=topk), self.assertRaises(ValueError):
                parse(index_topk=topk)

    def test_invalid_block_width(self):
        for width in (1, 18, 6.5, "7"):
            with self.subTest(width=width), self.assertRaises(ValueError):
                parse(width=width)


class KVBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bind = extract("hcu_sglang/speculative_dfly/worker.py", "DFlyWorkerV2",
                           "_bind_topk_capture", {"torch": torch})

    def setUp(self):
        def layer(i):
            mla = NS(layer_id=i, tp_q_head_num=8, tp_k_head_num=1, head_dim=576,
                     v_head_dim=512, scaling=0.125)
            return NS(self_attn=NS(attn_mqa=mla, indexer=NS(dfly_topk_capture=None)))

        self.dfly_config = parse()
        self.device = "cpu"
        self._max_rows = 7
        self.target = NS(layers=[layer(i) for i in range(4)])
        self.model_runner = NS(model=NS(language_model=NS(model=self.target)))
        self.dfly = NS(layers=[layer(i) for i in self.dfly_config.target_kv_layers])

    def test_capture_follows_index_layers(self):
        for target in (NS(language_model=NS(model=self.target)), NS(model=self.target)):
            self.model_runner.model = target
            buf = self.bind()
            self.assertEqual(tuple(buf.shape), (2, 7, 512))
            for i, layer_id in enumerate((1, 3)):
                view = self.target.layers[layer_id].self_attn.indexer.dfly_topk_capture
                self.assertEqual(view.data_ptr(), buf[i].data_ptr())
            self.assertIsNone(self.target.layers[2].self_attn.indexer.dfly_topk_capture)

    def test_mismatch_fails_before_capture(self):
        draft = self.dfly.layers[1].self_attn.attn_mqa
        for field in vars(draft):
            with self.subTest(field=field):
                old = getattr(draft, field)
                setattr(draft, field, old + 1)
                with self.assertRaisesRegex(ValueError, "target layer 3"):
                    self.bind()
                self.assertIsNone(self.target.layers[1].self_attn.indexer.dfly_topk_capture)
                setattr(draft, field, old)

    def test_matching_but_wrong_layer_id(self):
        self.dfly.layers[0].self_attn.attn_mqa.layer_id = 1
        self.target.layers[2].self_attn.attn_mqa.layer_id = 1
        with self.assertRaisesRegex(ValueError, "target layer 2"):
            self.bind()

    def test_missing_draft_layer(self):
        self.dfly.layers.pop()
        with self.assertRaises(ValueError):
            self.bind()
