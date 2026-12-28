"""Audit fitted preprocessing pipelines for numerical zeros becoming missing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .blocks import build_dmatrix_csr, iter_blocks, lookup_csr, numeric_block_arrays
from .columns import (
    UnsupportedPipelineError,
    feature_name,
    infer_numeric_columns,
    resolve_columns,
)
from .repair import ExplicitZeroStacker


def _resolve_pipeline(
    pipeline: Any,
) -> tuple[ColumnTransformer, list[Any] | None, Any | None, str]:
    if isinstance(pipeline, ExplicitZeroStacker):
        ct = pipeline.column_transformer
        if ct is None:
            raise UnsupportedPipelineError("ExplicitZeroStacker has no ColumnTransformer")
        return ct, pipeline.numeric_columns, pipeline, "explicit_zero_stacker"
    if isinstance(pipeline, ColumnTransformer):
        return pipeline, None, None, "column_transformer"
    if isinstance(pipeline, Pipeline):
        steps = list(pipeline.steps)
        if not steps:
            raise UnsupportedPipelineError("empty Pipeline")
        last = steps[-1][1]
        if isinstance(last, ExplicitZeroStacker):
            if len(steps) != 1:
                raise UnsupportedPipelineError(
                    "Pipeline ending in ExplicitZeroStacker must have no preceding steps"
                )
            ct = last.column_transformer
            if ct is None:
                raise UnsupportedPipelineError("ExplicitZeroStacker has no ColumnTransformer")
            return ct, last.numeric_columns, pipeline, "explicit_zero_pipeline"
        if isinstance(last, ColumnTransformer):
            for _name, step in steps[:-1]:
                if step == "passthrough":
                    continue
                if (
                    isinstance(step, FunctionTransformer)
                    and step.func is None
                    and step.inverse_func is None
                ):
                    continue
                raise UnsupportedPipelineError(
                    "only identity/passthrough steps are supported before ColumnTransformer"
                )
            return last, None, pipeline, "pipeline_column_transformer"
    raise UnsupportedPipelineError(
        "unsupported pipeline; pass ColumnTransformer, a compatible Pipeline, or "
        "ExplicitZeroStacker"
    )


def audit_pipeline(
    pipeline: Any,
    X: Any,
    numeric_columns: list[Any] | tuple[Any, ...] | None = None,
    *,
    pipeline_id: str | None = None,
) -> dict[str, Any]:
    """Run a fitted preprocessing pipeline and trace every original numeric cell.

    Returns provenance for each numeric cell and flags legitimate numerical
    zeros that are absent from ``xgboost.DMatrix.get_data()``.
    """
    ct, explicit_numeric, actual_pipeline, mode = _resolve_pipeline(pipeline)
    if numeric_columns is None and explicit_numeric is not None:
        cols = list(explicit_numeric)
    elif numeric_columns is not None:
        cols = list(numeric_columns)
    else:
        cols = infer_numeric_columns(X)
    numeric_positions = resolve_columns(X, cols)
    numeric_set = set(numeric_positions)

    blocks = iter_blocks(ct, X, numeric_positions=numeric_set)
    numeric_blocks = numeric_block_arrays(blocks)

    if actual_pipeline is not None:
        output = actual_pipeline.transform(X)
    else:
        output = ct.transform(X)
    _dm, data_csr = build_dmatrix_csr(output)
    output_rows = int(output.shape[0])
    output_cols = int(output.shape[1])

    provenance: list[dict[str, Any]] = []
    lost_zero_cells: list[dict[str, Any]] = []
    for block, raw, expected in numeric_blocks:
        for local, input_pos in enumerate(block.input_positions):
            output_col = block.offset + local
            in_name = feature_name(X, input_pos)
            for row in range(output_rows):
                raw_val = raw[row, local]
                input_missing = bool(pd.isna(raw_val))
                if input_missing:
                    input_state = "missing"
                elif float(raw_val) == 0.0:
                    input_state = "zero"
                else:
                    input_state = "nonzero"

                exp_val = expected[row, local]
                exp_missing = bool(pd.isna(exp_val))
                if exp_missing:
                    expected_state = "missing"
                elif float(exp_val) == 0.0:
                    expected_state = "zero"
                else:
                    expected_state = "nonzero"

                stored, actual = lookup_csr(data_csr, row, output_col)
                if not stored:
                    observed_state = "missing"
                elif actual == 0.0:
                    observed_state = "observed_zero"
                else:
                    observed_state = "observed_nonzero"

                lost_zero = bool(
                    input_state == "zero"
                    and expected_state == "zero"
                    and observed_state == "missing"
                )
                value_matches = None
                if not exp_missing:
                    value_matches = bool(
                        stored and abs(actual - float(np.float32(float(exp_val)))) <= 1e-6
                    )
                elif not stored:
                    value_matches = True
                cell = {
                    "row": row,
                    "output_col": output_col,
                    "input_col": input_pos,
                    "feature": in_name,
                    "input_state": input_state,
                    "expected_state": expected_state,
                    "expected_value": None if exp_missing else float(exp_val),
                    "observed_state": observed_state,
                    "observed_value": float(actual) if stored else None,
                    "value_matches": value_matches,
                    "lost_zero": lost_zero,
                }
                provenance.append(cell)
                if lost_zero:
                    lost_zero_cells.append(
                        {
                            "row": row,
                            "output_col": output_col,
                            "input_col": input_pos,
                            "feature": in_name,
                        }
                    )

    zero_cells = sum(1 for c in provenance if c["input_state"] == "zero")
    missing_cells = sum(1 for c in provenance if c["input_state"] == "missing")
    value_mismatches = sum(1 for c in provenance if c["value_matches"] is False)
    return {
        "pipeline_id": pipeline_id,
        "pipeline_type": type(pipeline).__name__,
        "pipeline_mode": mode,
        "numeric_columns": cols,
        "numeric_cells": len(provenance),
        "zero_cells": zero_cells,
        "missing_cells": missing_cells,
        "lost_zero_count": len(lost_zero_cells),
        "lost_zero_cells": lost_zero_cells,
        "value_mismatches": value_mismatches,
        "output_type": type(output).__name__,
        "output_format": "sparse" if sparse.issparse(output) else "dense",
        "output_shape": [output_rows, output_cols],
        "supported": True,
        "provenance": provenance,
    }


def lost_zero_keys(report: dict[str, Any]) -> set[tuple[int, int]]:
    return {(int(c["row"]), int(c["output_col"])) for c in report["lost_zero_cells"]}


def assert_no_lost_zeros(
    pipeline: Any,
    X: Any,
    numeric_columns: list[Any] | tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Pytest-friendly assertion that a fitted pipeline loses no numerical zeros."""
    report = audit_pipeline(pipeline, X, numeric_columns)
    if report["lost_zero_count"]:
        sample = report["lost_zero_cells"][:8]
        raise AssertionError(
            f"preprocessing lost {report['lost_zero_count']} numerical zeros "
            f"across {report['numeric_cells']} numeric cells; examples: {sample}"
        )
    return report


__all__ = ["assert_no_lost_zeros", "audit_pipeline", "lost_zero_keys"]
