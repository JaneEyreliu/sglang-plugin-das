# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import re

_QKVZ = "in_proj_qkvz"
_BA = "in_proj_ba"
_PEFT_TARGET_PREFIX = r"^(model\.language_model(?=\.).*\.("
_PEFT_TARGET_SUFFIX = "))$"
_CLI_TARGET_MODULES = (_QKVZ, _BA, "out_proj")
_TARGET_MODULES = {
    "in_proj_q": _QKVZ,
    "in_proj_k": _QKVZ,
    "in_proj_v": _QKVZ,
    "in_proj_qkv": _QKVZ,
    "in_proj_z": _QKVZ,
    "in_proj_b": _BA,
    "in_proj_a": _BA,
}


def _repeat_slices(weight, num_slices):
    repeats = [1] * weight.ndim
    repeats[-2] = num_slices
    return weight.repeat(*repeats)


def _pack_pair(weights, name, first, second, packed, shared_a_slices=1):
    other_name = name.replace(first, second)
    if other_name not in weights:
        return

    import torch

    first_weight = weights[name]
    if "lora_A" in name and shared_a_slices > 1:
        first_weight = _repeat_slices(first_weight, shared_a_slices)
    weights[name.replace(first, packed)] = torch.cat(
        (first_weight, weights[other_name]), dim=-2
    )
    del weights[name], weights[other_name]


def around_normalize_gdn(original, self, weights):
    result = original(self, weights)
    for name in list(weights):
        if "in_proj_qkv." in name:
            _pack_pair(weights, name, "in_proj_qkv.", "in_proj_z.", "in_proj_qkvz.", 3)
        elif "in_proj_b." in name:
            _pack_pair(weights, name, "in_proj_b.", "in_proj_a.", "in_proj_ba.")
        elif "in_proj_ba." in name and "lora_A" in name:
            weights[name] = _repeat_slices(weights[name], 2)
    return result


def around_normalized_target_modules(original, target_modules):
    return {_TARGET_MODULES.get(name, name) for name in original(target_modules)}


def around_stacked_multiply(original, module_name, base_model=None):
    if module_name == _BA and not hasattr(base_model, "get_stacked_multiply"):
        return 2
    return original(module_name, base_model)


def around_hidden_dim(original, self, module_name, layer_idx):
    if module_name == _BA:
        return self.config.hidden_size, self.config.linear_num_value_heads * 2
    return original(self, module_name, layer_idx)


def after_lora_config_init(result, self, *args, **kwargs):
    expression = self.target_modules
    if not isinstance(expression, str) or not expression.startswith(
        _PEFT_TARGET_PREFIX
    ):
        return result

    try:
        re.compile(expression)
    except re.error as exc:
        raise ValueError(f"Invalid target_modules regex: {expression!r}") from exc

    alternatives = expression.removeprefix(_PEFT_TARGET_PREFIX).removesuffix(
        _PEFT_TARGET_SUFFIX
    )
    modules = alternatives.split("|")
    if not expression.endswith(_PEFT_TARGET_SUFFIX) or not all(
        module.isascii() and module.isidentifier() for module in modules
    ):
        raise ValueError(f"Expected literal target module names in {expression!r}")

    from sglang.srt.lora import utils

    unsupported = (
        utils.get_normalized_target_modules(modules) - utils._KNOWN_LORA_TARGET_MODULES
    )
    if unsupported:
        raise ValueError(
            f"Unsupported LoRA target modules in regex: {sorted(unsupported)}"
        )
    self.target_modules = modules
    return result


def after_add_cli_args(result, parser):
    action = parser._option_string_actions.get("--lora-target-modules")
    if action is not None and action.choices is not None:
        action.choices = list(dict.fromkeys((*action.choices, *_CLI_TARGET_MODULES)))
    return result


def register_hooks():
    from sglang.srt.lora.lora import LoRAAdapter
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.lora.lora_config.LoRAConfig.__init__",
        after_lora_config_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.server_args.ServerArgs.add_cli_args",
        after_add_cli_args,
        HookType.AFTER,
    )

    if hasattr(LoRAAdapter, "_normalize_in_proj_ba"):
        return

    from sglang.srt.lora import mem_pool, utils
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM

    utils._KNOWN_LORA_TARGET_MODULES |= {_BA}
    utils.ATTN_TP_LORA_MODULE_NAMES |= {_BA}
    mem_pool.ATTN_TP_LORA_MODULE_NAMES |= {_BA}
    if _BA not in Qwen3_5ForCausalLM.supported_lora_modules:
        Qwen3_5ForCausalLM.supported_lora_modules.append(_BA)

    HookRegistry.register(
        "sglang.srt.lora.lora.LoRAAdapter._normalize_in_proj_qkvz",
        around_normalize_gdn,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.lora.utils.get_normalized_target_modules",
        around_normalized_target_modules,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.lora.utils.get_stacked_multiply",
        around_stacked_multiply,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.qwen3_5.Qwen3_5ForCausalLM.get_hidden_dim",
        around_hidden_dim,
        HookType.AROUND,
    )
