# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

EXPERTS = 256
LOCAL = 32
RANKS = EXPERTS // LOCAL
DENSE = 3
PHYSICAL = 78
SLOTS = (*range(54), *range(26, PHYSICAL))
SAMPLE_STRIDE = 32
TILE = 128
TOP_K = 8


def expand_map(rows):
    if not isinstance(rows, list) or len(rows) != PHYSICAL:
        raise ValueError("Expected one physical_to_logical_map row per physical layer")
    identity = list(range(EXPERTS))
    for layer, row in enumerate(rows):
        if (
            not isinstance(row, list)
            or len(row) != EXPERTS
            or any(type(i) is not int for i in row)
            or sorted(row) != identity
            or (layer < DENSE and row != identity)
        ):
            raise ValueError(
                f"Invalid GLM-5.4 expert permutation at physical layer {layer}"
            )
    return [rows[p] for p in SLOTS]


def dump_directory():
    from sglang.srt.environ import envs

    return envs.SGLANG_HCU_GLM54_EPLB_DUMP.get()


def resolve(view, config, layout, path, dump):
    text = getattr(config, "text_config", config)
    if (
        layout is None
        or layout.effective_to_physical != SLOTS
        or text.first_k_dense_replace != DENSE
        or text.n_routed_experts != EXPERTS
        or text.num_experts_per_tok != TOP_K
        or view.ep_size * LOCAL != EXPERTS
        or view.pp_size != 1
        or view.moe_a2a_backend not in ("deepep", "megamoe")
        or view.ep_num_redundant_experts
        or view.enable_eplb
        or view.init_expert_location != "trivial"
        or view.ep_dispatch_algorithm not in (None, "static")
        or view.elastic_ep_initial_size is not None
    ):
        raise ValueError(
            "GLM-5.4 static EPLB requires unreplicated EP8, PP1 and standard placement"
        )
    if dump:
        if path or view.moe_runner_backend != "humming":
            raise ValueError(
                "Collect GLM-5.4 EPLB on the unmapped Humming prefill baseline"
            )
        return {}
    if view.load_format in ("sharded_state", "remote_instance"):
        raise ValueError("Static EPLB needs a checkpoint with logical expert IDs")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"physical_to_logical_map"}:
        raise ValueError("Expected GLM-5.4 physical_to_logical_map")
    expanded = expand_map(data["physical_to_logical_map"])
    return {
        "init_expert_location": json.dumps(
            {"physical_to_logical_map": expanded}, separators=(",", ":")
        ),
        "ep_dispatch_algorithm": "static",
    }


def write_dump(directory, step, rank, records, counters, samples):
    if not 0 <= rank < RANKS:
        raise ValueError("Invalid GLM-5.4 rank")
    for record, row in zip(records, counters, strict=True):
        counts = row[14:]
        tiles = [(n + TILE - 1) // TILE for n in counts]
        if (
            len(counts) != LOCAL
            or min(counts) < 0
            or sum(counts) != row[2]
            or sum(tiles) != row[6]
        ):
            raise RuntimeError("Inconsistent Humming BM128 counts")
        record.update(rows=counts, tiles=tiles, early_jobs=row[0], late_jobs=row[1])
    payload = {"step": step, "rank": rank, "records": records, "samples": samples}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"step{step:06d}-rank{rank}.json"
    with target.open("x", encoding="utf-8") as output:
        json.dump(payload, output, separators=(",", ":"))
