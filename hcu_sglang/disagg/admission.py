# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import inspect
from functools import cache
from textwrap import dedent
from types import FunctionType

from .storage_queues import PreallocError, _align, all_reduce_cpu_flags


def vote(queue, condition, maximum=True):
    # A short-circuit guard (e.g. unset enable_lora) can return None.
    # Match Python if semantics without skipping a collective on any rank.
    flag = int(bool(condition))
    return bool(all_reduce_cpu_flags([flag], (queue.gloo_group,), maximum=maximum)[0])


def check_host_alloc(queue, pool, indices):
    if not vote(queue, indices is None):
        return False
    if indices is not None:
        pool.free(indices)
    return True


def fail(queue, entry, error):
    from http import HTTPStatus

    from sglang.srt.disaggregation.utils import prepare_abort

    prepare_abort(entry.req, str(error), status_code=HTTPStatus.SERVICE_UNAVAILABLE)
    queue.scheduler.output_streamer.stream_output([entry.req], entry.req.return_logprob)
    entry.kv_receiver.clear()
    entry.kv_receiver = None


_ROW = "self.req_to_token_pool.available_size() <= 0"
_STATE = "not ensure_mamba_capacity("
_ADMIT = "not self._admit_preallocation("
_HOST = "get_disagg().disaggregation_decode_host_receive_threshold < 1 and "
_GATES = {
    "move_preallocated": (
        "isinstance(decode_req.req.finished_reason, FINISH_ABORT)",
        "not decode_req.waiting_for_input",
        "self.req_to_metadata_buffer_idx_allocator.available_size() <= 0",
        "self.scheduler.enable_lora and ",
        _HOST,
        _ROW,
        _STATE,
        "hisparse_req_budget <= 0",
        "not self._prealloc_reservation_fits(",
        "reclaim_error is not None",
    ),
    "move_resumed": (_ROW, _STATE, _ADMIT),
    "allocate_host_staged": (_ROW, _ADMIT),
    "_pre_alloc_host": (
        "self.host_pool.available_size() < required_tokens",
        "host_pool.available_size() < required",
        "not self._host_receive_keeps_reserve(",
        "host_indices is None",
        "window_host_indices is None",
    ),
}


@cache
def _with_votes(original):
    source, line = inspect.getsourcelines(original)
    tree = ast.parse(dedent("".join(source)))
    fn = tree.body[0]
    if fn.decorator_list or original.__closure__ or fn.name != original.__name__:
        raise RuntimeError(
            f"Unexpected decode admission function {original.__qualname__}"
        )
    gates = _GATES[fn.name]
    matched = []
    guarded = 0
    for node in list(ast.walk(fn)):
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            if test == "prefix_match is not None and prefix_match.l1_prefix_len > 0":
                node.test = ast.parse(
                    "prefix_match is not None and decode_req.req.lock is not None",
                    mode="eval",
                ).body
                continue
            gate = next(
                (
                    g
                    for g in gates
                    if test == g or (g.endswith(("(", " and ")) and test.startswith(g))
                ),
                None,
            )
            if gate is None or (
                gate == "host_pool.available_size() < required"
                and not isinstance(node.body[0], ast.Return)
            ):
                continue
            matched.append(gate)
            if gate in ("host_indices is None", "window_host_indices is None"):
                pool, indices = (
                    ("self.host_pool", "host_indices")
                    if gate.startswith("host_")
                    else ("host_pool", "window_host_indices")
                )
                voted = f"_pd.check_host_alloc(self, {pool}, {indices})"
            else:
                voted = f"_pd.vote(self, {test}, maximum={gate != _HOST})"
            node.test = ast.copy_location(ast.parse(voted, mode="eval").body, node.test)
            if gate == "isinstance(decode_req.req.finished_reason, FINISH_ABORT)":
                node.body.insert(
                    0,
                    ast.parse(
                        "if not isinstance(decode_req.req.finished_reason, FINISH_ABORT):\n"
                        "    prepare_abort(decode_req.req, 'PD handshake failed on another rank')"
                    ).body[0],
                )
            if gate == "reclaim_error is not None":
                node.body.insert(
                    0,
                    ast.parse(
                        "reclaim_error = reclaim_error or 'PD capacity reclaim failed on another rank'"
                    ).body[0],
                )
        if isinstance(node, ast.For) and fn.name == "move_resumed":
            for i, stmt in enumerate(node.body):
                if (
                    isinstance(stmt, ast.Expr)
                    and ast.unparse(stmt) == "self._pre_alloc(req)"
                ):
                    node.body[i] = ast.parse(
                        "try:\n    self._pre_alloc(req)\nexcept _pd.PreallocError:\n"
                        "    resumed_reqs.pop()\n    req.is_retracted = True\n    break"
                    ).body[0]
                    guarded += 1
        if isinstance(node, ast.For) and fn.name == "move_preallocated":
            for i, stmt in enumerate(node.body):
                if (
                    isinstance(stmt, ast.Assign)
                    and ast.unparse(stmt.targets[0]) == "dst_kv_indices"
                ):
                    block = ast.parse(
                        "try:\n    pass\nexcept _pd.PreallocError as error:\n"
                        "    _pd.fail(self, decode_req, error)\n"
                        "    failed_reqs.append(decode_req)\n"
                        "    indices_to_remove.add(i)\n    continue"
                    ).body[0]
                    block.body = [stmt]
                    node.body[i] = ast.copy_location(block, stmt)
                    guarded += 1
    if sorted(matched) != sorted(gates) or guarded != int(
        fn.name in ("move_preallocated", "move_resumed")
    ):
        raise RuntimeError(
            f"Unexpected SGLang decode admission branches in {fn.name}: {matched}"
        )
    fn.body.insert(
        0, ast.parse("from hcu_sglang.disagg import admission as _pd").body[0]
    )
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, line - 1)
    code = compile(tree, original.__code__.co_filename, "exec")
    body = next(c for c in code.co_consts if getattr(c, "co_name", None) == fn.name)
    return FunctionType(body, original.__globals__, fn.name, original.__defaults__)


def move_preallocated(original, queue, dst, pp_good_rids=None, pp_bad_rids=None):
    if not _align(queue.queue, (queue.gloo_group,)):
        return [], []
    return _with_votes(original)(queue, dst, pp_good_rids, pp_bad_rids)


def move_resumed(original, queue, dst, rids_to_check=None):
    if not _align(queue.retracted_queue, (queue.gloo_group,)):
        raise RuntimeError("Retracted PD requests differ across ranks")
    return _with_votes(original)(queue, dst, rids_to_check)


def host_admission(original, queue, decode_req):
    try:
        return _with_votes(original)(queue, decode_req)
    except PreallocError:
        return False
