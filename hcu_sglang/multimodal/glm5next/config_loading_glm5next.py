# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json

GLM5NEXT_MODEL_TYPES = frozenset({"glm5_next", "glm5v_next"})
HUB_LOAD_KWARGS = {
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "revision",
    "subfolder",
    "token",
}


def resolve_config_file(model_path, filename, **hub_kwargs):
    from transformers.utils import cached_file

    return cached_file(
        model_path, filename, _raise_exceptions_for_missing_entries=False, **hub_kwargs
    )


def read_config(model_path, filename, **hub_kwargs):
    path = resolve_config_file(model_path, filename, **hub_kwargs)
    return read_json_object(path) if path is not None else None


def hub_options(options):
    return {key: options[key] for key in HUB_LOAD_KWARGS & options.keys()}


def read_json_object(path):
    with open(path, encoding="utf-8") as file:
        try:
            config = json.load(file)
        except ValueError as error:
            raise ValueError(f"Invalid JSON in {path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return config
