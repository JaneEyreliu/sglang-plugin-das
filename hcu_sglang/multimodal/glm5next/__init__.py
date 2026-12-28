"""Bundled GLM-5-Next multimodal processor implementation.

This is used when a checkpoint declares the legacy nested ``processor_config.json``
format but does not provide ``auto_map`` entries for its processor classes.
"""

from importlib import import_module

_MODULES = {
    "Glm5nextImageProcessor": ".image_processing_glm5next",
    "Glm5nextImageProcessorFast": ".image_processing_glm5next",
    "Glm5nextProcessor": ".processing_glm5next",
    "Glm5nextVideoProcessor": ".video_processing_glm5next",
}

__all__ = list(_MODULES)


def __getattr__(name):
    module_name = _MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
