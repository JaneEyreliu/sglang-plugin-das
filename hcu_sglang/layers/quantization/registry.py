"""Lazy registration for plugin-owned quantization configurations."""

from __future__ import annotations

import sys
from functools import cache
from typing import Any, Callable


QUANTIZATION_NAME = "w4a8_int8"
SLIMQUANT_NAME = "slimquant_w4a8"
SLIMQUANT_MARLIN_NAME = "slimquant_w4a8_marlin"
_HCU_QUANTIZATION_NAMES = {
    QUANTIZATION_NAME,
    SLIMQUANT_NAME,
    SLIMQUANT_MARLIN_NAME,
    "slimquant_marlin",
}


@cache
def _load_config_class():
    from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import (
        SlimQuantW4A8Int8MarlinConfig,
    )

    return SlimQuantW4A8Int8MarlinConfig


@cache
def _load_base_config_class():
    from hcu_sglang.layers.quantization.slimquant_config import (
        SlimQuantW4A8Int8Config,
    )

    return SlimQuantW4A8Int8Config


class _LazyConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        return _load_config_class()(*args, **kwargs)

    def __getattr__(cls, name):
        return getattr(_load_config_class(), name)


class LazySlimQuantW4A8Int8MarlinConfig(metaclass=_LazyConfigMeta):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        if hf_quant_cfg.get("quant_method") == "slimquant_w4a8" and user_quant in (
            QUANTIZATION_NAME,
            "slimquant_w4a8_marlin",
            "slimquant_marlin",
        ):
            return SLIMQUANT_MARLIN_NAME
        if (
            hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and user_quant == SLIMQUANT_MARLIN_NAME
        ):
            return _load_config_class().override_quantization_method(
                hf_quant_cfg, user_quant
            )
        return None


class _LazyBaseConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        return _load_base_config_class()(*args, **kwargs)

    def __getattr__(cls, name):
        return getattr(_load_base_config_class(), name)


class LazySlimQuantW4A8Int8Config(metaclass=_LazyBaseConfigMeta):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        del hf_quant_cfg, user_quant
        return None



@cache
def _load_compressed_config_class():
    from hcu_sglang.layers.quantization.compressed_marlin import SlimQuantCompressedTensorsMarlinConfig
    return SlimQuantCompressedTensorsMarlinConfig


class _LazyCompressedConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        return _load_compressed_config_class()(*args, **kwargs)

    def __getattr__(cls, name):
        return getattr(_load_compressed_config_class(), name)


class LazySlimQuantCompressedTensorsMarlinConfig(metaclass=_LazyCompressedConfigMeta):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        if hf_quant_cfg.get("quant_method") == "compressed-tensors" and user_quant == "slimquant_marlin":
            return "slimquant_marlin"
        return None


def install_quantization_method(requested: str | None = None) -> bool:
    """Register the plugin's quantization configs.

    ``requested`` is the quantization name the launch resolves to, when the caller knows
    it. A name another provider registered first is left to that provider: the hcu-adapter
    slimquant bridge (``HCU_SLIMQUANT=1``, its default) registers ``slimquant_w4a8`` at
    bootstrap, and raising on it failed every launch of an image carrying both packages
    (release 1.0.0, bf16 checkpoints included). Only a launch that resolves to one of our
    names may not run on the other implementation and still raises.
    """
    quantization = sys.modules.get("sglang.srt.layers.quantization")
    if quantization is None:
        return False

    methods = {
        QUANTIZATION_NAME: LazySlimQuantW4A8Int8MarlinConfig,
        SLIMQUANT_NAME: LazySlimQuantW4A8Int8Config,
        SLIMQUANT_MARLIN_NAME: LazySlimQuantW4A8Int8MarlinConfig,
        "slimquant_marlin": LazySlimQuantCompressedTensorsMarlinConfig,
    }
    on_our_names = isinstance(requested, str) and requested in _HCU_QUANTIZATION_NAMES
    registries = (
        quantization.BASE_QUANTIZATION_METHODS,
        quantization.QUANTIZATION_METHODS,
    )
    for name, config in methods.items():
        foreign = [
            existing
            for registry in registries
            for existing in (registry.get(name),)
            if existing is not None and existing is not config
        ]
        if foreign:
            if on_our_names and not (requested == SLIMQUANT_MARLIN_NAME and name == SLIMQUANT_NAME):
                raise RuntimeError(
                    f"Quantization {name!r} is already registered by {foreign[0]!r}; "
                    "disable the other provider. With hcu-adapter, set "
                    "HCU_SLIMQUANT=0 before starting Python."
                )
            continue
        for registry in registries:
            registry.setdefault(name, config)

    quark_config = getattr(quantization, "QuarkConfig", None)
    if quark_config is not None:
        quantization.BASE_QUANTIZATION_METHODS.setdefault("quark", quark_config)
        quantization.BASE_QUANTIZATION_METHODS.setdefault("quark_mxfp4", quark_config)
        quantization.QUANTIZATION_METHODS.setdefault("quark", quark_config)
        quantization.QUANTIZATION_METHODS.setdefault("quark_mxfp4", quark_config)

    model_config = sys.modules.get("sglang.srt.configs.model_config")
    legacy_methods = getattr(model_config, "QUANTIZATION_METHODS", None)
    if legacy_methods is not None:
        for name, config in methods.items():
            legacy_methods.setdefault(name, config)
    return True


def around_get_quantization_config(
    original: Callable[..., Any], quantization: str
):
    install_quantization_method(quantization)
    return original(quantization)


def around_verify_quantization(original: Callable[..., Any], model_config):
    requested = getattr(model_config, "quantization", None)
    if requested is None:
        checkpoint_config = model_config._parse_quant_hf_config() or {}
        requested = checkpoint_config.get("quant_method")
    install_quantization_method(requested)
    if requested not in _HCU_QUANTIZATION_NAMES:
        return original(model_config)

    module = sys.modules.get("sglang.srt.configs.model_config")
    if module is None or not hasattr(module, "is_hip"):
        return original(model_config)

    original_is_hip = module.is_hip
    module.is_hip = lambda: False
    try:
        return original(model_config)
    finally:
        module.is_hip = original_is_hip


def around_get_quant_method(
    original: Callable[..., Any], config, layer, *args, **kwargs
):
    """A layer the INT8 config ignores gets the unquantized method its kind can use.

    SGLang's W8A8Int8Config answers UnquantizedLinearMethod for every ignored layer,
    whatever the layer is (the other configs ask the layer's kind first). On 1.0.0 an
    embedding then refuses it ("The class UnquantizedLinearMethod must implement the
    'embedding' method"; model CI run 50323516945: MiMo-V2-Flash-Channel-INT8 with
    --quantization w8a8_int8), and an attention layer, which asks for its KV scales, calls
    create_weights(layer) on it and dies (seen on a card, with the CI's own command). A
    linear layer keeps the config's answer; an embedding gets UnquantizedEmbeddingMethod,
    as the host gives it when the config has nothing; anything else gets None.
    """
    method = original(config, layer, *args, **kwargs)
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedEmbeddingMethod,
        UnquantizedLinearMethod,
    )
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if type(method) is not UnquantizedLinearMethod or isinstance(layer, LinearBase):
        return method
    if isinstance(layer, VocabParallelEmbedding):
        return UnquantizedEmbeddingMethod()
    return None


def _select_glm5next_weights(weights, model):
    model_types = {(cls.__module__, cls.__name__) for cls in type(model).__mro__}
    if model_types.intersection({
        ("sglang.srt.models.glm5_next_nextn", "Glm5NextForConditionalGenerationNextN"),
        ("hcu_sglang.models.glm5_next.nextn", "Glm5NextForConditionalGenerationNextN"),
    }):
        config = getattr(model.config, "text_config", None) or model.config
        layer_id = config.num_hidden_layers
        prefixes = (
            f"model.layers.{layer_id}.",
            f"language_model.model.layers.{layer_id}.",
            f"language_model.layers.{layer_id}.",
            f"model.language_model.layers.{layer_id}.",
        )
        return ((name, tensor) for name, tensor in weights if name.startswith(prefixes))
    if model_types.intersection({
        ("sglang.srt.models.glm5_next", "Glm5NextForConditionalGeneration"),
        ("hcu_sglang.models.glm5_next.model", "Glm5NextForConditionalGeneration"),
    }):
        if getattr(model, "encoder_only", getattr(getattr(model, "config", None), "encoder_only", False)):
            return ((name, tensor) for name, tensor in weights if "visual" in name)
        if getattr(model, "language_only", getattr(getattr(model, "config", None), "language_only", False)):
            return ((name, tensor) for name, tensor in weights if "visual" not in name)
    return weights


def around_get_all_weights(original, loader, model_config, model):
    weights = original(loader, model_config, model)
    quant_config = getattr(model, "quant_config", None)
    converter = getattr(quant_config, "convert_weights", None)
    if type(quant_config).__module__.startswith("hcu_sglang.layers.quantization.") and callable(converter):
        return converter(_select_glm5next_weights(weights, model))
    return weights


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.get_quantization_config",
        around_get_quantization_config,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._verify_quantization",
        around_verify_quantization,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.loader.DefaultModelLoader._get_all_weights",
        around_get_all_weights,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8Config.get_quant_method",
        around_get_quant_method,
        HookType.AROUND,
    )
