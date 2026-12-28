from __future__ import annotations

import asyncio
from functools import partial


async def around_process_image_items(original, preprocessor, mm_items, model_preprocessor):
    if preprocessor.model_type != "deepseek_v41" or model_preprocessor is None:
        return await original(preprocessor, mm_items, model_preprocessor)
    from sglang.srt.managers.schedule_batch import Modality
    from sglang.srt.multimodal.encoder_preprocessing import invoke_encoder_preprocessor

    images = await preprocessor._flatten_and_load_images(mm_items)
    invoke = partial(
        invoke_encoder_preprocessor, model_preprocessor, images, Modality.IMAGE,
        preprocessor.vision_config, image_processor=preprocessor.image_processor,
        use_gpu_preprocessing=preprocessor.use_image_processor_gpu,
    )
    return await asyncio.get_running_loop().run_in_executor(preprocessor.preproc_executor, invoke)


def around_num_tokens(original, preprocessor, grid, modality):
    from sglang.srt.managers.schedule_batch import Modality
    from hcu_sglang.multimodal.dsv41.encoder import num_image_tokens

    if preprocessor.model_type != "deepseek_v41" or modality != Modality.IMAGE:
        return original(preprocessor, grid, modality)
    values = grid.tolist() if hasattr(grid, "tolist") else list(grid)
    if len(values) != 2:
        raise ValueError("V4.1 encoder requires a two-dimensional aligner grid")
    return num_image_tokens(*values)


def around_get_mm_data(original, processor, prompt, embeddings, **kwargs):
    from hcu_sglang.multimodal.dsv41 import processor as implementation

    if processor.hf_config.model_type != "deepseek_v41":
        return original(processor, prompt, embeddings, **kwargs)
    return implementation.get_mm_data(processor, prompt, embeddings, **kwargs)


def around_processor_cls(original, hf_config, model_config=None):
    result = original(hf_config, model_config)
    if result is not None or getattr(hf_config, "model_type", None) != "deepseek_v41":
        return result
    if "DeepseekV41ForCausalLM" not in hf_config.architectures:
        return result
    from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor

    return DeepseekV41ImageProcessor


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.disagg import encoder_pool, encoder_errors
    from hcu_sglang.multimodal.dsv41 import processor
    from hcu_sglang.multimodal.dsv41.config import around_encoder_disaggregation
    from hcu_sglang.multimodal.dsv41.cp import around_execute_extend_cp

    DeepseekV41ImageProcessor._check_placeholder_count = processor._check_placeholder_count
    DeepseekV41ImageProcessor._expand_image_spans = processor._expand_image_spans
    HookRegistry.register(
        "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
        around_processor_cls, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.multimodal.processors.deepseek_v41.DeepseekV41ImageProcessor.get_mm_data",
        around_get_mm_data, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.arg_groups.pd_disaggregation_hook.handle_encoder_disaggregation",
        around_encoder_disaggregation, HookType.AROUND,
    )
    target = "sglang.srt.disaggregation.encoder.preprocessor.EncoderPreprocessor"
    HookRegistry.register(f"{target}._process_image_items", around_process_image_items, HookType.AROUND)
    HookRegistry.register(f"{target}.get_num_tokens", around_num_tokens, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_extend_cp",
        around_execute_extend_cp, HookType.AROUND,
    )
    encoder_pool.register_hooks()
    encoder_errors.register_hooks()
