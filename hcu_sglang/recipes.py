# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Model-identity launch recipes: explicit > config > auto > default.

Replaces the per-flag `os.environ.setdefault()` tables with declarative YAML
recipes plus one resolver that:

1. applies a fixed precedence order,
2. records where every value came from, and
3. refuses to start when an explicit request contradicts the recipe.

Why this shape
--------------
`setdefault` alone cannot satisfy (2) or (3): it cannot tell an operator "this
value is yours" from "this value is ours", and it silently skips a recipe the
user clearly meant to use. Both make a mismatch look like a working server.

Precedence (highest first)
--------------------------
  explicit  value already present in the process environment
  config    HCU_CONFIG=<file.yaml> provided by the operator
  auto      derived from launch args (TP/DP/EP/PD/context) at startup
  default   the built-in recipe shipped next to this module

`auto` exists because some settings are only knowable from the command line:
a recipe that says "DEEPEP enabled" is wrong for a single-instance launch.
Rules live in the recipe file as `auto:` entries so the recipe stays the single
source of truth.

Conflict policy
---------------
`require` blocks state what must hold for the recipe to apply at all. If the
operator explicitly asks for a combination that contradicts the recipe, the
launcher exits with the reason instead of proceeding with mismatched settings.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

LOG = logging.getLogger("hcu_sglang.recipes")

RECIPE_DIR = Path(__file__).with_name("launch_configs")
REEXEC_MARKER = "_HCU_SGLANG_RECIPE_PID"

SOURCES = ("explicit", "config", "auto", "default")


class RecipeError(RuntimeError):
    """A recipe was selected but cannot be honoured."""


# --------------------------------------------------------------------------
# recipe loading


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - image always ships PyYAML
        raise RecipeError(f"PyYAML is required to read {path.name}") from exc
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RecipeError(f"cannot read recipe {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RecipeError(f"recipe {path} is not a mapping")
    return doc


def load_recipe(name: str) -> dict:
    """Load a bundled recipe by filename; reject path traversal."""
    if not name.endswith(".yaml") or os.path.basename(name) != name:
        raise RecipeError(f"invalid recipe name: {name!r}")
    path = RECIPE_DIR / name
    if not path.is_file():
        raise RecipeError(f"unknown recipe: {name} (looked in {RECIPE_DIR})")
    return _load_yaml(path)


def list_recipes() -> list[str]:
    return sorted(p.name for p in RECIPE_DIR.glob("*.yaml"))


# --------------------------------------------------------------------------
# identity matching


def _text_config(config: dict) -> dict:
    """Qwen4 stores the language config under text_config; accept both."""
    for key in ("text_config", "language_config"):
        inner = config.get(key)
        if isinstance(inner, dict):
            return inner
    return config


def _norm_dtype(value: Any) -> str:
    text = str(value or "").lower()
    return "bfloat16" if text in ("bfloat16", "bf16", "torch.bfloat16") else text


def _group_is_fp8_channel(group: dict) -> bool:
    weight, act = group.get("weights"), group.get("input_activations")
    if not isinstance(weight, dict) or not isinstance(act, dict):
        return False
    return (
        weight.get("num_bits") == 8 and weight.get("strategy") == "channel"
        and weight.get("type") == "float"
        and act.get("num_bits") == 8 and act.get("strategy") == "token"
        and act.get("type") == "float" and act.get("dynamic") is True
    )


def _group_is_int8_channel(group: dict) -> bool:
    weight, act = group.get("weights"), group.get("input_activations")
    if not isinstance(weight, dict) or not isinstance(act, dict):
        return False
    return (
        weight.get("num_bits") == 8 and weight.get("strategy") == "channel"
        and weight.get("type") == "int"
        and act.get("num_bits") == 8 and act.get("strategy") == "token"
        and act.get("type") == "int" and act.get("dynamic") is True
    )


def _qwen_27b_format(text, quant, compression, args):
    if (text.get("hidden_size"), text.get("num_hidden_layers"),
            text.get("intermediate_size")) != (5120, 64, 17408):
        return None
    if not quant and not compression:
        return "bf16" if not args.get("quantization") else None
    if quant and compression and quant != compression:
        return None
    spec = quant or compression
    if not isinstance(spec, dict) or spec.get("quant_method") != "compressed-tensors":
        return None
    if args.get("quantization") not in (None, "compressed-tensors"):
        return None
    groups = spec.get("config_groups")
    if not isinstance(groups, dict) or not groups or not all(isinstance(g, dict) for g in groups.values()):
        return None
    if all(_group_is_fp8_channel(g) for g in groups.values()):
        return "channel_fp8"
    if all(_group_is_int8_channel(g) for g in groups.values()):
        return "channel_int8"
    return None


def describe_checkpoint(config: dict, args: dict | None = None) -> dict:
    """Reduce a checkpoint config.json to the facts recipes match on."""
    args = args or {}
    text = _text_config(config)
    dtype = args.get("dtype", "auto")
    if dtype == "auto":
        dtype = text.get("dtype") or text.get("torch_dtype") or config.get("dtype")
    compression = config.get("compression_config") or text.get("compression_config")
    compression_method = compression.get("quant_method") if isinstance(compression, dict) else None
    quant = config.get("quantization_config") or text.get("quantization_config")
    groups = []
    if isinstance(quant, dict) and isinstance(quant.get("config_groups"), dict):
        groups = [g for g in quant["config_groups"].values() if isinstance(g, dict)]

    family = None
    if (config.get("model_type") == "qwen4_moe" and not quant
            and compression_method == "slimquant_w8a8"):
        family = "channel_int8"
    elif groups and all(_group_is_fp8_channel(g) for g in groups):
        family = "channel_fp8"
    elif groups and all(_group_is_int8_channel(g) for g in groups):
        family = "channel_int8"
    elif isinstance(quant, dict) and quant.get("quant_method") == "compressed-tensors":
        family = "compressed-tensors-other"

    return {
        "architecture": (config.get("architectures") or [None])[0],
        "model_type": config.get("model_type"),
        "text_model_type": text.get("model_type"),
        "source_model_type": text.get("source_model_type"),
        "qwen_27b_format": _qwen_27b_format(text, quant, compression, args),
        "is_35b": text.get("hidden_size") == 2048 and text.get("num_experts") == 256,
        "dtype": _norm_dtype(dtype),
        "family": family,
        "quantization": args.get("quantization", compression_method),
        "quant_method": quant.get("quant_method") if isinstance(quant, dict) else None,
    }


def _match_rule(rule: dict, facts: dict, args: dict) -> bool:
    """Every key present in `rule` must equal the observed value."""
    for key, expected in rule.items():
        if key == "argv_contains":
            token = str(expected)
            if token not in args.get("_argv", ()):
                return False
            continue
        if key == "argv_absent":
            token = str(expected)
            if token in args.get("_argv", ()):
                return False
            continue
        actual = facts.get(key)
        if key == "dtype":
            actual = _norm_dtype(actual)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


# --------------------------------------------------------------------------
# auto rules


def _arg(args: dict, name: str, default: Any = None) -> Any:
    return args.get(name, default)


def _eval_auto(spec: dict, args: dict) -> str | None:
    """Evaluate one `auto:` entry; return the value or None when not applicable.

    A rule looks like::

        auto:
          SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:
            when: {moe_a2a_backend: deepep}
            value: "256"

    `when` supports equality against launch args; all keys must match. `value`
    may reference an arg via `{arg: name}` for the copy-through case.
    """
    when = spec.get("when") or {}
    for key, expected in when.items():
        actual = _arg(args, key)
        if isinstance(expected, list):
            if actual not in expected:
                return None
        elif actual != expected:
            return None
    value = spec.get("value")
    if isinstance(value, dict) and "arg" in value:
        copied = _arg(args, value["arg"])
        return None if copied is None else str(copied)
    return None if value is None else str(value)


# --------------------------------------------------------------------------
# resolution


def _qwen4_35b_pinned_ple(args: dict, env: dict) -> bool:
    if (not args.get("ple_offload_embedding") or not args.get("model_path")
            or args.get("ple_offload_backend") != "pinned"):
        return False
    if str(env.get("SGLANG_PLE_PIN_MEMORY", "auto")).strip().lower() == "off":
        return False
    try:
        config = json.loads((Path(args["model_path"]) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    text = _text_config(config)
    if config.get("model_type") != "qwen4_moe" and not (
        config.get("model_type") == "qwen4_exp" and text.get("source_model_type") == "qwen4_moe"
    ):
        return False
    if _norm_dtype(text.get("ple_embedding_dtype") or "bfloat16") != "bfloat16":
        return False
    if any(c.get("quantization_config") or c.get("compression_config") for c in (config, text)):
        return False
    from hcu_sglang.models.qwen.ple_probe import is_qwen4_35b_ple

    return is_qwen4_35b_ple(SimpleNamespace(**text))


def resolve(recipe: dict, args: dict, inherited: dict | None = None,
            configured: dict | None = None) -> tuple[dict, dict]:
    """Merge the four layers; return (env, sources).

    `sources` maps key -> one of explicit/config/auto/default so a launch can
    print exactly who decided each value.
    """
    env = dict(os.environ if inherited is None else inherited)
    explicit = dict(env)
    configured = dict(configured or {})

    if recipe.get("name") == "qwen4-35b-a3b-bf16":
        overrides = {**configured, **explicit}
        pinned = _qwen4_35b_pinned_ple(args, overrides)
        args = {
            **args,
            "qwen4_35b_pinned_ple": pinned,
            "qwen4_35b_pinned_allocator": (
                pinned and str(overrides.get("HSA_USERPTR_FOR_PAGED_MEM", "0")) == "0"
                and "PYTORCH_CUDA_ALLOC_CONF" not in overrides
                and "PYTORCH_HIP_ALLOC_CONF" not in overrides
            ),
        }

    auto: dict[str, str] = {}
    for key, spec in (recipe.get("auto") or {}).items():
        value = _eval_auto(spec, args)
        if value is not None:
            auto[key] = value

    defaults = {k: str(v) for k, v in (recipe.get("env") or {}).items()}

    resolved: dict[str, str] = {}
    sources: dict[str, str] = {}
    for layer, values in (("explicit", explicit), ("config", configured),
                          ("auto", auto), ("default", defaults)):
        for key, value in values.items():
            if key not in resolved:
                resolved[key] = str(value)
                sources[key] = layer

    env.update(resolved)
    return env, sources


def check_require(recipe: dict, args: dict, env: dict, sources: dict) -> None:
    """Fail loudly when an explicit request contradicts the recipe.

    Two env forms:
      env:     {K: V}   -> K must equal V (unset fails)
      env_not: {K: [..]} -> K must not be any of the listed values (unset is OK)
    `env_not` exists because "0" and "unset" usually mean the same thing; forcing
    an explicit "0" produced false conflicts on keys the adapter may not export.
    """
    name = recipe.get("name", "recipe")
    for rule in recipe.get("require") or ():
        for key, expected in (rule.get("args") or {}).items():
            actual = _arg(args, key)
            if isinstance(expected, list):
                ok = actual in expected
            else:
                ok = actual == expected
            if not ok:
                raise RecipeError(
                    f"{name}: requires --{key.replace('_', '-')} {expected!r}, "
                    f"launch asks for {actual!r}. Drop the recipe or fix the flag."
                )
        for key, expected in (rule.get("env") or {}).items():
            actual = env.get(key)
            if str(actual) != str(expected):
                raise RecipeError(
                    f"{name}: requires {key}={expected} "
                    f"(set by {sources.get(key, 'unset')}), found {actual!r}."
                )
        for key, forbidden in (rule.get("env_not") or {}).items():
            actual = env.get(key)
            if actual is None:
                continue
            blocked = [str(v) for v in (forbidden if isinstance(forbidden, list) else [forbidden])]
            if str(actual) in blocked:
                raise RecipeError(
                    f"{name}: {key}={actual} contradicts this recipe "
                    f"(set by {sources.get(key, 'explicit')}). "
                    f"Unset it or use the matching recipe."
                )


def format_sources(env: dict, sources: dict) -> str:
    """One line, `KEY=value(source)` -- the auditable summary."""
    return " ".join(
        f"{key}={env[key]}({sources.get(key, '?')})" for key in sorted(env)
    )


# --------------------------------------------------------------------------
# entrypoint


def select_recipe(model_path: str | None, args: dict) -> tuple[str, dict] | None:
    """Return (recipe_name, recipe) for a checkpoint, or None if no match."""
    if not model_path:
        return None
    config_path = Path(model_path) / "config.json"
    facts: dict[str, Any] = {}
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text())
            if not isinstance(config, dict):
                return None
            facts = describe_checkpoint(config, args)
        except (OSError, ValueError) as exc:
            LOG.warning("recipe: cannot read %s (%s); skipping local match",
                        config_path, exc)
            return None
    else:
        # remote id: match on the declared id only, never guess from the name
        facts = {"_remote_id": model_path}

    for name in list_recipes():
        recipe = load_recipe(name)
        rule = recipe.get("match") or {}
        if not rule:
            continue
        if "_remote_id" in facts:
            if rule.get("remote_id") != facts["_remote_id"]:
                continue
        elif not _match_rule(rule, facts, args):
            continue
        return name, recipe

    return None


def apply(recipe_name: str | None = None, argv: list[str] | None = None, *, restart: bool = True) -> dict:
    """Resolve and (if needed) re-exec so the values land before runtime import.

    Returns the applied mapping; raises RecipeError on a refused launch.
    """
    args = parse_launch_args(sys.argv[1:] if argv is None else argv)
    if argv is None:
        full_argv = getattr(sys, "orig_argv", [sys.executable, *sys.argv])[1:]
    else:
        full_argv = [sys.argv[0], *argv]
    model_path = args.get("model_path")

    explicit_name = recipe_name
    if explicit_name:
        recipe = load_recipe(explicit_name)
        if recipe.get("match") and not _recipe_matches_checkpoint(recipe, model_path, args):
            raise RecipeError(
                f"HCU_CONFIG={explicit_name} does not match this checkpoint "
                f"({model_path}); refusing to start with mismatched settings."
            )
    else:
        selected = select_recipe(model_path, args)
        if selected is None:
            return {}
        explicit_name, recipe = selected

    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return {}

    configured = _operator_config()
    env, sources = resolve(recipe, args, configured=configured)
    check_require(recipe, args, env, sources)

    applied = {k: v for k, v in env.items() if os.environ.get(k) != v}
    if applied:
        # Only the keys this run actually set, so the line stays readable.
        sys.stderr.write(
            f"HCU recipe {explicit_name}: "
            + format_sources(applied, {k: sources.get(k, "default") for k in applied})
            + "\n")
        sys.stderr.flush()
        if restart:
            _reexec(env, full_argv)
        else:
            os.environ.update(applied)
    return applied


def _recipe_matches_checkpoint(recipe: dict, model_path: str | None, args: dict) -> bool:
    rule = recipe.get("match") or {}
    if not rule:
        return True
    if not model_path:
        return False
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return rule.get("remote_id") == model_path
    try:
        config = json.loads(config_path.read_text())
        if not isinstance(config, dict):
            return False
        facts = describe_checkpoint(config, args)
    except (OSError, ValueError):
        return False
    return _match_rule(rule, facts, args)


def _operator_config() -> dict:
    preset = os.environ.get("HCU_CONFIG", "")
    if not preset:
        return {}
    try:
        from hcu_adapter.infra.hcu_config import load

        doc = load()
    except Exception as exc:  # adapter absent or config invalid
        LOG.warning("recipe: cannot load HCU_CONFIG (%s); treating as empty", exc)
        return {}
    hosts = doc.get("hosts") or {}
    sglang = hosts.get("sglang") or {}
    env = sglang.get("env") or {}
    overrides = doc.get("overrides") or {}
    merged = {**overrides, **env}
    return {k: str(v) for k, v in merged.items()}


def _reexec(env: dict, argv: list[str]) -> None:
    if os.environ.get(REEXEC_MARKER) == str(os.getpid()):
        return
    env[REEXEC_MARKER] = str(os.getpid())
    # Replay the arguments this process was given, not sys.argv, so a caller
    # that installed a synthetic argv (tests, wrappers) is preserved.
    os.execve(sys.executable, [sys.executable, *argv], env)


# --------------------------------------------------------------------------
# argument scraping (deliberately minimal; no sglang import at this point)


_MODEL_FLAGS = ("--model-path", "--model")
# Flags that take a following value. Booleans such as --enable-dp-attention or
# --ple-offload-embedding must NOT appear here: listing one makes the parser
# swallow the next flag as its value.
_VALUE_KEYS = (
    "tp_size", "attn_dp_size", "dp_size", "ep_size", "pp_size", "moe_a2a_backend", "deepep_mode",
    "disaggregation_mode", "disaggregation_transfer_backend",
    "quantization", "kv_cache_dtype", "attention_backend", "speculative_algorithm",
    "dtype", "context_length", "moe_runner_backend", "prefill_delayer_queue_min_ratio",
    "ple_offload_backend",
)


def parse_launch_args(argv: list[str]) -> dict:
    """Pull the handful of launch options recipes depend on."""
    args: dict[str, Any] = {"_argv": argv}
    tokens = list(argv)
    if tokens[:1] == ["serve"]:
        tokens = tokens[1:]
        if tokens and not tokens[0].startswith("-"):
            args["model_path"] = tokens[0]

    def take(i: int, name: str) -> int:
        # A following token that starts with '-' is another flag, not a value;
        # treating it as one silently shifts every later argument.
        if i + 1 >= len(tokens) or tokens[i + 1].startswith("-"):
            args[name] = True
            return i
        args[name] = tokens[i + 1]
        return i + 1

    i = 0
    while i < len(tokens):
        token = tokens[i]
        flag, equal, value = token.partition("=")
        if flag in _MODEL_FLAGS:
            name = "model_path"
        elif flag.startswith("--"):
            name = flag[2:].replace("-", "_")
        else:
            i += 1
            continue
        if name == "model_path" or name in _VALUE_KEYS:
            if equal:
                args[name] = value
            else:
                i = take(i, name)
        elif name.startswith("no_"):
            args[name[3:]] = False
        else:
            args[name] = True
        i += 1
    args.setdefault("disaggregation_transfer_backend", "mooncake")
    args.setdefault("ple_offload_backend", "pinned")
    ratio = args.get("prefill_delayer_queue_min_ratio")
    if isinstance(ratio, str):
        try:
            args["prefill_delayer_queue_min_ratio"] = float(ratio)
        except ValueError:
            pass
    return args
