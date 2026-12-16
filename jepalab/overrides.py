"""Configuration overrides from the command line, e.g. 'world.bg_strength=0.3', applied to the
frozen configuration dataclasses."""

from __future__ import annotations

import ast
import dataclasses


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, (list, tuple)) else value


def parse_value(raw: str):
    """'3e-4' -> 0.0003, 'True' -> True, '((1,1),(2,5))' -> nested tuple, 'static' -> 'static'."""
    try:
        return _tuples(ast.literal_eval(raw))
    except (ValueError, SyntaxError):
        return raw


def _kind(value) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def set_field(cfg, dotted: str, value):
    """Copy of a (nested) frozen dataclass with one field replaced, e.g. 'world.bg_strength'."""
    name, _, rest = dotted.partition(".")
    if not dataclasses.is_dataclass(cfg) or name not in {f.name for f in dataclasses.fields(cfg)}:
        raise KeyError(f"{type(cfg).__name__} has no field {name!r}")
    current = getattr(cfg, name)
    if rest:
        value = set_field(current, rest, value)
    elif _kind(current) != _kind(value):
        raise TypeError(f"{name} is a {_kind(current)}, got {value!r}")
    elif isinstance(current, float):
        value = float(value)
    elif _kind(current) == "number" and isinstance(value, float):  # an integer field
        if not value.is_integer():
            raise TypeError(f"{name} is an integer, got {value!r}")
        value = int(value)
    return dataclasses.replace(cfg, **{name: value})


def apply_overrides(cfg, pairs: list[str]):
    """Apply 'key=value' strings in order. Raises KeyError for a field that does not exist and
    TypeError for a value of the wrong kind."""
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise TypeError(f"expected key=value, got {pair!r}")
        cfg = set_field(cfg, key.strip(), parse_value(raw.strip()))
    return cfg
