# SPDX-License-Identifier: Apache-2.0
from importlib import import_module


def import_kvcache_ops(module, legacy_path):
    path = f"sglang.kernels.ops.kvcache.{module}"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if not exc.name or not (path == exc.name or path.startswith(f"{exc.name}.")):
            raise
    return import_module(legacy_path)


dsa_index_k_cache = import_kvcache_ops(
    "dsa_index_k_cache", "sglang.kernels.ops.attention.dsa.index_buf_accessor"
)
