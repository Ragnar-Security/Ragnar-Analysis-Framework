"""Vector representation over existing FunctionFeatures records."""

from __future__ import annotations

from typing import Any

from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures
from ragnar_analysis_framework.analyses.ml.representations.base import VectorRep
from ragnar_analysis_framework.registry import register

_SCALAR_FIELDS: tuple[str, ...] = (
    "cfg_nodes",
    "cfg_edges",
    "cyclomatic_complexity",
    "callee_count",
    "string_ref_count",
)

_HISTOGRAM_FIELDS: tuple[tuple[str, str], ...] = (
    ("llil_op_histogram", "llil"),
    ("mlil_op_histogram", "mlil"),
    ("hlil_op_histogram", "hlil"),
)


def flatten_function_features(features: FunctionFeatures) -> VectorRep:
    """Flatten `FunctionFeatures` into keyed numeric values."""
    keys: list[str] = []
    values: list[float] = []

    for field_name in _SCALAR_FIELDS:
        value = getattr(features, field_name, 0)
        if value is None:
            continue
        keys.append(f"scalar:{field_name}")
        values.append(float(value))

    for attr_name, level_prefix in _HISTOGRAM_FIELDS:
        histogram = getattr(features, attr_name, {}) or {}
        for op_name in sorted(histogram.keys()):
            count = histogram[op_name]
            if count is None:
                continue
            keys.append(f"{level_prefix}:{op_name}")
            values.append(float(count))

    return VectorRep(values=tuple(values), keys=tuple(keys))


@register("representation", "vector")
class VectorRepresentation:
    """Existing scalar/histogram feature view as a flat vector."""

    name = "vector"
    kind = "vector"

    def encode(self, function: FunctionFeatures, il_level: Any = None) -> VectorRep:
        return flatten_function_features(function)


__all__ = ["VectorRepresentation", "flatten_function_features"]
