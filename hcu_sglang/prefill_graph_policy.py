"""Runner-owned prefill graph policy, independent of the attention backend.

SGLang v1.0.0 carries this policy upstream (``model_executor.runner_utils.prefill_graph``, with the zero-padded-tail
flag its padding readers consult) and its prefill graph runner enters that scope. On such a host the host's
functions are the policy here too, so HCU's readers see the scope the runner actually entered instead of a second,
private one. SGLang v0.5.22 has no such module: the scope below serves there.
"""

try:
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        get_prefill_raw_num_tokens,
        is_in_full_prefill_graph,
        is_in_prefill_graph_scope,
        prefill_graph_scope,
    )
except ImportError:
    from contextlib import contextmanager
    from contextvars import ContextVar
    from dataclasses import dataclass

    import torch

    @dataclass(frozen=True)
    class _PrefillGraphState:
        full_graph: bool
        raw_num_tokens: int | None

    _current: ContextVar[_PrefillGraphState | None] = ContextVar(
        "prefill_graph", default=None
    )

    def is_in_prefill_graph_scope() -> bool:
        """Whether the prefill runner owns this execution, regardless of graph backend."""
        # BCG/full prefill runs without torch.compile. Older supported PyTorch
        # builds cannot trace ContextVar.get(), including during decode/verify.
        if torch.compiler.is_compiling():
            return False
        return _current.get() is not None

    def is_in_full_prefill_graph() -> bool:
        if torch.compiler.is_compiling():
            return False
        state = _current.get()
        return state is not None and state.full_graph

    def get_prefill_raw_num_tokens() -> int | None:
        state = _current.get()
        return state.raw_num_tokens if state is not None else None

    @contextmanager
    def prefill_graph_scope(*, full_graph: bool, raw_num_tokens: int | None = None):
        reset_token = _current.set(_PrefillGraphState(full_graph, raw_num_tokens))
        try:
            yield
        finally:
            _current.reset(reset_token)
