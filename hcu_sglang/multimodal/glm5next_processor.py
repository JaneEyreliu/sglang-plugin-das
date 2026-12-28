# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
# SPDX-License-Identifier: Apache-2.0

import inspect
import logging
from functools import wraps
from pathlib import Path

from .glm5next.config_loading_glm5next import (
    GLM5NEXT_MODEL_TYPES,
    hub_options,
    HUB_LOAD_KWARGS,
    read_config,
    resolve_config_file,
)

logger = logging.getLogger(__name__)

_GLM5NEXT_PROCESSOR_CLASSES = {"Glm5NextProcessor", "Glm5nextProcessor"}


def _find_glm5next_processor_config(
    *, tokenizer_name, model_name, revision, known_model=False, **hub_kwargs
):
    probe_kwargs = dict(hub_kwargs, revision=revision, local_files_only=True)

    candidates = []
    for candidate in (tokenizer_name, model_name):
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        candidate_kwargs = probe_kwargs.copy()
        if candidate != tokenizer_name:
            candidate_kwargs.pop("subfolder", None)
        processor_config = (
            read_config(candidate, "processor_config.json", **candidate_kwargs) or {}
        )
        if "AutoProcessor" in (processor_config.get("auto_map") or {}):
            return None, None
        if processor_config.get("processor_class") in _GLM5NEXT_PROCESSOR_CLASSES or (
            known_model and "image_processor" in processor_config
        ):
            return candidate, processor_config
        if isinstance(processor_config.get("image_processor"), dict):
            return None, None
        standalone = read_config(
            candidate, "preprocessor_config.json", **candidate_kwargs
        )
        if standalone is not None:
            if "AutoProcessor" not in (standalone.get("auto_map") or {}) and (
                known_model
                or standalone.get("processor_class") in _GLM5NEXT_PROCESSOR_CLASSES
            ):
                return candidate, processor_config
            return None, None
    return None, None


def adapt_glm5next_image_processor(processor):
    """Keep checkpoint fast preprocessing compatible with HF's resample API."""
    image_processor = getattr(processor, "image_processor", processor)
    if type(image_processor).__name__ != "Glm5nextImageProcessorFast":
        return
    cls = type(image_processor)
    if cls.__module__ == f"{__package__}.glm5next.image_processing_glm5next":
        return
    original = cls._preprocess
    if not getattr(original, "_sglang_resample_compat", False) and (
        "interpolation" in inspect.signature(original).parameters
    ):

        @wraps(original)
        def preprocess(self, *args, **kwargs):
            if "interpolation" not in kwargs:
                from transformers.image_utils import pil_torch_interpolation_mapping

                resample = kwargs.get("resample", self.resample)
                kwargs["interpolation"] = pil_torch_interpolation_mapping.get(
                    resample, resample
                )
            return original(self, *args, **kwargs)

        preprocess._sglang_resample_compat = True
        cls._preprocess = preprocess

    # Glm5nextImageProcessorFast was written against the old HF fast backend,
    # whose resize keyword is ``interpolation``. Transformers 5.12's
    # TorchvisionBackend renamed that keyword to ``resample``. Without this
    # shim the keyword is swallowed by **kwargs and resize silently falls back
    # to bilinear interpolation, changing the image tensor while remaining on
    # the fast path.
    resize = getattr(cls, "resize", None)
    if resize is not None:
        resize_signature = inspect.signature(resize)
        if (
            "resample" in resize_signature.parameters
            and "interpolation" not in resize_signature.parameters
            and not getattr(resize, "_sglang_resize_compat", False)
        ):
            resize_method = resize

            @wraps(resize_method)
            def resize_compat(self, *args, **kwargs):
                if "interpolation" in kwargs and "resample" not in kwargs:
                    kwargs["resample"] = kwargs.pop("interpolation")
                return resize_method(self, *args, **kwargs)

            resize_compat._sglang_resize_compat = True
            cls.resize = resize_compat


def _load_encoder_processors(original, preprocessor, server_args):
    from sglang.srt.runtime_context import get_mm, get_model, get_serving

    if preprocessor.model_type not in GLM5NEXT_MODEL_TYPES:
        return original(preprocessor, server_args)

    model = get_model()
    tokenizer_path = get_serving().tokenizer_path or model.model_path
    path, config = _find_glm5next_processor_config(
        tokenizer_name=tokenizer_path,
        model_name=model.model_path,
        revision=model.revision,
        known_model=True,
    )
    if config is None:
        result = original(preprocessor, server_args)
        adapt_glm5next_image_processor(preprocessor.image_processor)
        return result

    from transformers import AutoProcessor

    from .glm5next.processing_glm5next import _load_media_processors

    backend = get_mm().image_processor_backend
    image_options = {} if backend == "auto" else {"image_backend": backend}
    image, video, _ = _load_media_processors(
        path,
        config,
        trust_remote_code=model.trust_remote_code,
        revision=model.revision,
        **image_options,
    )
    adapt_glm5next_image_processor(image)
    preprocessor.image_processor = image
    preprocessor.video_processor = video
    preprocessor.audio_processor = None

    try:
        audio_processor = AutoProcessor.from_pretrained(
            tokenizer_path,
            trust_remote_code=model.trust_remote_code,
            revision=model.revision,
        )
    except (OSError, ValueError) as exc:
        logger.warning("Failed to load audio processor: %s", exc)
    else:
        if hasattr(audio_processor, "feature_extractor"):
            preprocessor.audio_processor = audio_processor


def _get_processor(
    original,
    tokenizer_name,
    *args,
    tokenizer_mode="auto",
    trust_remote_code=False,
    tokenizer_revision=None,
    use_fast=None,
    image_processor_backend=None,
    tokenizer_backend="huggingface",
    model_name=None,
    **kwargs,
):
    from sglang.srt.hf_transformers.common import (
        AutoConfig,
        resolve_runai_obj_uri,
    )

    def fallback():
        processor = original(
            tokenizer_name,
            *args,
            tokenizer_mode=tokenizer_mode,
            trust_remote_code=trust_remote_code,
            tokenizer_revision=tokenizer_revision,
            use_fast=use_fast,
            image_processor_backend=image_processor_backend,
            tokenizer_backend=tokenizer_backend,
            model_name=model_name,
            **kwargs,
        )
        adapt_glm5next_image_processor(processor)
        return processor

    revision = kwargs.get("revision", tokenizer_revision)
    tokenizer_path = resolve_runai_obj_uri(tokenizer_name)
    model_path = resolve_runai_obj_uri(model_name) if model_name is not None else None
    location = {key: kwargs[key] for key in HUB_LOAD_KWARGS & kwargs.keys()}
    location["revision"] = revision
    path, config = _find_glm5next_processor_config(
        tokenizer_name=tokenizer_path,
        model_name=model_path,
        **{key: value for key, value in location.items() if key != "force_download"},
    )
    if config is None:
        return fallback()

    model_location = location.copy()
    if model_path is not None and model_path != tokenizer_path:
        model_location.pop("subfolder", None)
    hf_config = AutoConfig.from_pretrained(
        model_path or tokenizer_path,
        trust_remote_code=trust_remote_code,
        **model_location,
    )
    if hf_config.model_type not in GLM5NEXT_MODEL_TYPES or getattr(
        hf_config, "language_model_only", False
    ):
        return fallback()

    from sglang.srt.hf_transformers.processor import (
        _normalize_image_processor_backend,
    )
    from sglang.srt.hf_transformers.tokenizer import (
        _fix_added_tokens_encoding,
        get_tokenizer,
    )

    from .glm5next.processing_glm5next import Glm5nextProcessor, _load_media_processors

    backend = _normalize_image_processor_backend(image_processor_backend, use_fast)
    load_kwargs = dict(kwargs)
    load_kwargs.update(revision=revision, trust_remote_code=trust_remote_code)
    if path != tokenizer_path:
        load_kwargs.pop("subfolder", None)
    if backend != "auto":
        load_kwargs["image_backend"] = backend
    image_processor, video_processor, tokenizer_kwargs = _load_media_processors(
        path,
        config,
        tokenizer_path=tokenizer_path,
        tokenizer_location=location,
        **load_kwargs,
    )
    adapt_glm5next_image_processor(image_processor)
    effective_revision = tokenizer_kwargs.pop("revision", revision)
    tokenizer_kwargs.pop("tokenizer_revision", None)
    if effective_revision is not None:
        tokenizer_kwargs["revision"] = effective_revision
    template_options = hub_options(tokenizer_kwargs)
    cleanup_set = "clean_up_tokenization_spaces" in tokenizer_kwargs
    cleanup = tokenizer_kwargs.pop("clean_up_tokenization_spaces", None)
    tokenizer = get_tokenizer(
        tokenizer_path,
        *args,
        tokenizer_mode=tokenizer_kwargs.pop("tokenizer_mode", tokenizer_mode),
        trust_remote_code=tokenizer_kwargs.pop("trust_remote_code", trust_remote_code),
        tokenizer_revision=effective_revision,
        tokenizer_backend=tokenizer_kwargs.pop("tokenizer_backend", tokenizer_backend),
        **tokenizer_kwargs,
    )
    if cleanup_set:
        tokenizer.clean_up_tokenization_spaces = cleanup
        tokenizer.init_kwargs["clean_up_tokenization_spaces"] = cleanup
    if tokenizer.chat_template is None and "chat_template" not in tokenizer_kwargs:
        jinja_path = resolve_config_file(
            tokenizer_path, "chat_template.jinja", **template_options
        )
        if jinja_path is not None:
            tokenizer.chat_template = Path(jinja_path).read_text(encoding="utf-8")
    _fix_added_tokens_encoding(tokenizer)
    return Glm5nextProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=tokenizer.chat_template,
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    HookRegistry.register(
        "sglang.srt.disaggregation.encoder.preprocessor.EncoderPreprocessor._load_mm_processor",
        _load_encoder_processors,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.hf_transformers.processor._get_processor",
        _get_processor,
        HookType.AROUND,
    )
