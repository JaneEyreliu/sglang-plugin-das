# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep ``/tokenize`` responses JSON-serializable when the tokenizer reports an
HF sentinel ``model_max_length`` (for example ``int(1e30)``), which exceeds the
64-bit integer range accepted by the response serializer.
"""

from __future__ import annotations

_INT64_MAX = (1 << 63) - 1


def _valid_length(value) -> bool:
    return isinstance(value, int) and 0 < value <= _INT64_MAX


def clamp_model_max_length(tokenizer, fallback=None) -> None:
    if tokenizer is None:
        return
    tokens = [tokenizer]
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None:
        tokens.append(inner)
    replacement = fallback if _valid_length(fallback) else _INT64_MAX
    for tok in tokens:
        if _valid_length(getattr(tok, "model_max_length", None)):
            continue
        try:
            setattr(tok, "model_max_length", replacement)
        except (AttributeError, TypeError):
            pass


def around_tokenize_init(original, self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    manager = getattr(self, "tokenizer_manager", None)
    model_config = getattr(manager, "model_config", None)
    clamp_model_max_length(
        getattr(manager, "tokenizer", None),
        getattr(model_config, "context_len", None),
    )
    return result


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.entrypoints.openai.serving_tokenize.OpenAIServingTokenize.__init__",
        around_tokenize_init,
        HookType.AROUND,
    )
