"""Independent verification of repaired sparse outputs via XGBoost DMatrix.get_data()."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .blocks import (
    build_dmatrix_csr,
    iter_blocks,
    lookup_csr,
    numeric_block_arrays,
)
from .columns import infer_numeric_columns, resolve_columns
from .repair import ExplicitZeroStacker


def _slice_columns(matrix: Any, positions: list[int]) -> sparse.csr_matrix:
    if not positions:
        rows = matrix.shape[0]
        return sparse.csr_matrix((rows, 0), dtype=np.float32)
    if sparse.issparse(matrix):
        return matrix[:, positions].tocsr()
    arr = np.asarray(matrix)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return sparse.csr_matrix(arr[:, positions])


def _csr_equal(a: sparse.csr_matrix, b: sparse.csr_matrix) -> bool:
    if a.shape != b.shape:
        return False
    if a.indptr.shape != b.indptr.shape or not np.array_equal(a.indptr, b.indptr):
        return False
    if a.indices.shape != b.indices.shape or not np.array_equal(a.indices, b.indices):
        return False
    return bool(np.array_equal(a.data, b.data))


def verify_repair(
    column_transformer: Any,
    X: Any,
    numeric_columns: list[Any] | tuple[Any, ...] | None = None,
    *,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Apply ExplicitZeroStacker to a fitted ColumnTransformer and verify state.

    Checks every numeric input cell against the fitted numeric branch output as
    observed through the real ``xgboost.DMatrix.get_data()`` CSR, verifies that
    NaN/missing cells stay absent, compares the categorical sparse block with
    the original ColumnTransformer output, and computes sparse vs dense bytes.
    """
    cols = list(numeric_columns) if numeric_columns is not None else infer_numeric_columns(X)
    numeric_positions = set(resolve_columns(X, cols))
    repair = ExplicitZeroStacker(column_transformer, cols).fit(X)
    repaired = repair.transform(X)
    if not sparse.issparse(repaired):
        repaired_csr = sparse.csr_matrix(repaired)
    else:
        repaired_csr = repaired.tocsr()

    original = column_transformer.transform(X)
    _dm, data_csr = build_dmatrix_csr(repaired_csr)
    blocks = iter_blocks(
        column_transformer, X, numeric_positions=numeric_positions
    )
    numeric_blocks = numeric_block_arrays(blocks)
    numeric_out_positions = {
        block.offset + local
        for block, _raw, expected in numeric_blocks
        for local in range(expected.shape[1])
    }
    total_output_cols = sum(block.width for block in blocks)
    categorical_positions = [
        j for j in range(total_output_cols) if j not in numeric_out_positions
    ]

    numeric_cells = 0
    numeric_mismatches = 0
    zero_expected = 0
    zero_present = 0
    missing_expected = 0
    missing_changed = 0
    for block, raw, expected in numeric_blocks:
        for local in range(expected.shape[1]):
            out_col = block.offset + local
            for row in range(expected.shape[0]):
                numeric_cells += 1
                exp_val = expected[row, local]
                exp_missing = bool(pd.isna(exp_val))
                stored, actual = lookup_csr(data_csr, row, out_col)
                if exp_missing:
                    missing_expected += 1
                    if stored:
                        missing_changed += 1
                    else:
                        continue
                    continue
                exp_float = float(exp_val)
                is_zero = exp_float == 0.0
                if is_zero:
                    zero_expected += 1
                if stored and abs(actual - float(np.float32(exp_float))) <= atol:
                    if is_zero:
                        zero_present += 1
                else:
                    numeric_mismatches += 1
                _ = raw[row, local] if raw.ndim == 2 else None

    exact_numeric = bool(numeric_mismatches == 0 and missing_changed == 0)

    orig_cat = _slice_columns(original, categorical_positions)
    rep_cat = _slice_columns(repaired_csr, categorical_positions)
    categorical_changed = not _csr_equal(orig_cat, rep_cat)

    sparse_bytes = (
        int(repaired_csr.data.nbytes)
        + int(repaired_csr.indices.nbytes)
        + int(repaired_csr.indptr.nbytes)
    )
    itemsize = int(repaired_csr.data.dtype.itemsize) or 8
    dense_bytes = int(repaired_csr.shape[0] * repaired_csr.shape[1] * itemsize)
    ratio = float(sparse_bytes / dense_bytes) if dense_bytes else 1.0
    stored_zeros = int(np.count_nonzero(repaired_csr.data == 0.0))

    return {
        "exact_numeric_state": exact_numeric,
        "numeric_cells": numeric_cells,
        "numeric_mismatches": numeric_mismatches,
        "zero_cells_expected": zero_expected,
        "zero_cells_present": zero_present,
        "missing_cells_expected": missing_expected,
        "missing_changed": int(missing_changed),
        "categorical_changed": bool(categorical_changed),
        "categorical_columns": len(categorical_positions),
        "output_rows": int(repaired_csr.shape[0]),
        "output_columns": int(repaired_csr.shape[1]),
        "output_is_sparse": bool(sparse.issparse(repaired)),
        "sparse_nnz": int(repaired_csr.nnz),
        "stored_zeros": stored_zeros,
        "sparse_bytes": sparse_bytes,
        "dense_bytes": dense_bytes,
        "bytes_vs_dense": ratio,
        "dense_materializations": int(getattr(repair, "dense_materializations_", 0)),
        "repair_type": type(repair).__name__,
    }


__all__ = ["verify_repair"]
