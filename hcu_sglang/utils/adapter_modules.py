# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Module lookups across the layout changes of adapter-das.

adapter-das moved a number of its modules under ``hcu_adapter.infra`` (#152); an adapter built before
that still serves them from the top-level package. A lookup names the current path first and the former
one next, so one plugin tree runs with both. Only a module that is missing falls through to the next
name; a module that exists but cannot be imported raises as is.
"""

import importlib


def adapter_module(*names):
    """The first of ``names`` the installed adapter serves, imported; the last ModuleNotFoundError if none."""
    if not names:
        raise TypeError("adapter_module() needs at least one module name")
    last = None
    for name in names:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing != name and not name.startswith(missing + "."):
                raise  # the module is there but broken: not a reason to try an older name
            last = exc
    raise last
