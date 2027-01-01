"""Normalise design limits and references in original graph coordinates."""

import math
from collections.abc import Mapping
from dataclasses import replace


DESIGN_OPTIONS = (
    "edge_limits",
    "node_limits",
    "degree_limits",
    "mandatory_edges",
    "dependencies",
)


def _number(value, name, integer=False):
    try:
        valid = not isinstance(value, bool) and value >= 0 and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid or (integer and not isinstance(value, int)):
        unit = "integer" if integer else "number"
        raise ValueError(f"{name} requires a finite non-negative {unit}.")


def _limits(values, name, items):
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    result = {}
    for key, bound in values.items():
        degree = name == "degree_limits"
        if degree:
            if key not in items:
                raise ValueError(f"Unknown degree_limits node {key!r}.")
        else:
            found = False
            for data in items.values():
                if key in data:
                    found = True
                    _number(data[key], f"{name} attribute {key!r}")
            if not found:
                raise ValueError(f"Unknown {name} attribute {key!r}.")
        if isinstance(bound, tuple):
            if len(bound) != 2:
                raise ValueError(f"{name} expects (lower, upper).")
            lower, upper = bound
        else:
            lower, upper = None, bound
        for value in (lower, upper):
            if value is not None:
                _number(value, name, degree)
        if (
            lower is None
            and upper is None
            or (lower is not None and upper is not None and lower > upper)
        ):
            raise ValueError(f"Invalid {name} interval for {key!r}.")
        result[key] = (lower, upper)
    return result


def _pair(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} requires pairs.")
    return value


def normalize_design(spec):
    graph = spec.graph

    def edge(value):
        u, v = _pair(value, "Edge reference")
        if not graph.has_edge(u, v):
            raise ValueError(f"Unknown edge {(u, v)!r}.")
        return (u, v)

    def reference(value):
        kind, key = _pair(value, "dependencies")
        if kind == "edge":
            return kind, edge(key)
        if kind == "node" and key in graph:
            return kind, key
        raise ValueError(f"Invalid dependencies reference {value!r}.")

    dependencies = []
    for rule in spec.dependencies:
        source, target = _pair(rule, "dependencies")
        dependencies.append((reference(source), reference(target)))
    return replace(
        spec,
        edge_limits=_limits(spec.edge_limits, "edge_limits", graph.edges),
        node_limits=_limits(spec.node_limits, "node_limits", graph.nodes),
        degree_limits=_limits(spec.degree_limits, "degree_limits", graph.nodes),
        mandatory_edges=tuple(dict.fromkeys(edge(e) for e in spec.mandatory_edges)),
        dependencies=tuple(dependencies),
    )
