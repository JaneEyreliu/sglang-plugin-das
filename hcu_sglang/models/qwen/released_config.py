# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Load the released Qwen4-MoE family on the SGLang stack of this line.

Two checkpoint dialects differ from what this build registers natively:

``model_type``
    Released checkpoints ship ``qwen4_moe`` (``Qwen4MoeForConditionalGeneration``).
    ``qwen4_exp`` stays reserved for the Qwen3.8-Flash-Next series, so the
    release is aliased onto the same implementation classes while
    ``text_config.source_model_type`` keeps the provenance visible to recipes
    and model-side gates.

``compression_config.quant_method``
    The W8A8 export writes ``slimquant_w8a8``, a name this build has no config
    class for. Its scheme is exactly compressed-tensors W8A8-INT8 (int8
    static per-channel weights, int8 dynamic per-token activations), so the
    section is rewritten into the ``quantization_config`` layout the stock
    ``CompressedTensorsConfig`` already consumes. Weight tensors are untouched.
"""

from copy import deepcopy


MODEL_TYPE = "qwen4_moe"
ARCHITECTURE = "Qwen4MoeForConditionalGeneration"

SLIMQUANT_W8A8 = "slimquant_w8a8"


def _int8_channel_args(dynamic: bool) -> dict:
    """QuantizationArgs for int8 per-channel weights or per-token activations."""
    return {
        "actorder": None,
        "block_structure": None,
        "dynamic": dynamic,
        "group_size": None,
        "num_bits": 8,
        "observer": None if dynamic else "memoryless_minmax",
        "observer_kwargs": {},
        "scale_dtype": None,
        "strategy": "token" if dynamic else "channel",
        "symmetric": True,
        "type": "int",
        "zp_dtype": None,
    }


def _compressed_tensors_w8a8(compression: dict) -> dict:
    """Translate the ``slimquant_w8a8`` section into compressed-tensors form.

    The quantized-module list is not restated here: ``slimquant_w8a8`` states
    it negatively (an ``ignore`` list over everything that stays bf16) and the
    stock ``Linear`` target plus that same ignore list reproduces it exactly.
    """
    ignore = list(compression.get("ignore") or ())
    # PLE keeps key_proj / value_proj / conv1d / norms in bf16; only the
    # ngram table shards are int8. The release's ignore list does not say so
    # because its own loader treats PLE separately.
    ignore.append(r"re:.*\.ple\.(?!ple_embedding\.ngram_embedding\.).*")
    return {
        "config_groups": {
            "default": {
                "format": "int-quantized",
                "input_activations": _int8_channel_args(dynamic=True),
                "output_activations": None,
                "targets": ["Linear"],
                "weights": _int8_channel_args(dynamic=False),
            },
            # The ngram table is an embedding rather than a Linear, so it
            # needs its own group to be picked up.
            "ngram_embedding": {
                "format": "int-quantized",
                "input_activations": _int8_channel_args(dynamic=True),
                "output_activations": None,
                "targets": ["re:.*ngram_embedding.*"],
                "weights": _int8_channel_args(dynamic=False),
            },
        },
        "format": "int-quantized",
        "global_compression_ratio": None,
        "ignore": ignore,
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "transform_config": {},
    }


def _normalize_quantization(container: dict) -> None:
    """Replace a slimquant_w8a8 compression_config with quantization_config."""
    compression = container.get("compression_config")
    if not isinstance(compression, dict):
        return
    if compression.get("quant_method") != SLIMQUANT_W8A8:
        return
    del container["compression_config"]
    container["quantization_config"] = _compressed_tensors_w8a8(compression)


def normalize_released_config(raw):
    if raw.get("model_type") != MODEL_TYPE:
        return None

    normalized = deepcopy(raw)
    normalized["model_type"] = "qwen4_exp"
    normalized["architectures"] = [
        "Qwen4ExpForConditionalGeneration" if name == ARCHITECTURE else name
        for name in normalized.get("architectures") or ()
    ]
    text = normalized["text_config"]
    text["model_type"] = "qwen4_exp_text"
    text["source_model_type"] = MODEL_TYPE
    vision = normalized.get("vision_config")
    if isinstance(vision, dict):
        vision["model_type"] = "qwen4_exp"

    # The release writes the section twice (top level and text_config) with
    # identical content; rewrite both so neither path keeps a name the
    # quantization registry cannot resolve.
    _normalize_quantization(normalized)
    _normalize_quantization(text)
    return normalized


def around_parse(original, self, model, trust_remote_code, revision=None, **kwargs):
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
    from transformers import PretrainedConfig

    try:
        raw, unused_kwargs = PretrainedConfig.get_config_dict(
            model, revision=revision, **kwargs
        )
    except OSError:
        return original(
            self, model, trust_remote_code, revision=revision, **kwargs
        )
    normalized = normalize_released_config(raw)
    if normalized is None:
        return original(
            self, model, trust_remote_code, revision=revision, **kwargs
        )

    config = Qwen4ExpConfig.from_dict(normalized, **unused_kwargs)
    config._name_or_path = str(model)
    return config


def register_hooks():
    from sglang.srt.configs import qwen4_exp
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if hasattr(qwen4_exp, "normalize_qwen4_config_dict"):
        return

    class Qwen4MoeConfig(qwen4_exp.Qwen4ExpConfig):
        model_type = MODEL_TYPE

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            config_dict = {**config_dict, "model_type": cls.model_type}
            return qwen4_exp.Qwen4ExpConfig.from_dict(
                normalize_released_config(config_dict), **kwargs
            )

    if MODEL_TYPE not in CONFIG_MAPPING:
        AutoConfig.register(MODEL_TYPE, Qwen4MoeConfig)

    HookRegistry.register(
        "sglang.srt.hf_transformers.config.HfModelConfigParser.parse",
        around_parse,
        HookType.AROUND,
    )
