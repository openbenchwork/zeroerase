"""Column selection and dense-block helpers for tabular transformers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


class UnsupportedPipelineError(ValueError):
    """Raised when a pipeline shape cannot be audited reliably."""


def n_columns(X: Any) -> int:
    if isinstance(X, pd.DataFrame):
        return int(X.shape[1])
    if sparse.issparse(X):
        return int(X.shape[1])
    arr = np.asarray(X)
    if arr.ndim == 1:
        return 1
    return int(arr.shape[1])


def infer_numeric_columns(X: Any) -> list[Any]:
    if isinstance(X, pd.DataFrame):
        return [
            c
            for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c].dtype)
        ]
    if sparse.issparse(X):
        return list(range(X.shape[1]))
    arr = np.asarray(X)
    if arr.ndim == 1:
        return [0]
    return [
        j
        for j in range(arr.shape[1])
        if np.issubdtype(arr[:, j].dtype, np.number)
    ]


def resolve_columns(X: Any, columns: Any) -> list[int]:
    """Resolve names/indices/slice into positional column indices."""
    total = n_columns(X)
    if columns is None:
        return list(range(total))
    if isinstance(columns, slice):
        return list(range(*columns.indices(total)))
    if isinstance(columns, (str, int, np.integer)):
        items = [columns]
    else:
        items = list(columns)
    out: list[int] = []
    for col in items:
        if isinstance(X, pd.DataFrame) and col in X.columns:
            pos = int(X.columns.get_loc(col))
        elif isinstance(col, (int, np.integer)):
            pos = int(col)
            if pos < 0:
                pos += total
        elif isinstance(X, pd.DataFrame) and isinstance(col, str):
            raise KeyError(col)
        else:
            raise KeyError(f"cannot resolve column {col!r}")
        if pos < 0 or pos >= total:
            raise IndexError(f"column position {pos} out of range for {total} columns")
        out.append(pos)
    return out


def select_positions(X: Any, positions: list[int]) -> Any:
    if not positions:
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, []]
        if sparse.issparse(X):
            return X[:, []]
        return np.asarray(X)[:, []]
    if isinstance(X, pd.DataFrame):
        return X.iloc[:, positions]
    if sparse.issparse(X):
        return X[:, positions]
    return np.asarray(X)[:, positions]


def raw_block_to_array(block: Any) -> np.ndarray:
    """Convert a selected numeric input block to a 2D dense array (small width)."""
    if isinstance(block, pd.DataFrame):
        arr = block.to_numpy()
    elif sparse.issparse(block):
        arr = block.toarray()
    else:
        arr = np.asarray(block)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def feature_name(X: Any, pos: int) -> str:
    if isinstance(X, pd.DataFrame):
        return str(X.columns[pos])
    return f"x{pos}"


__all__ = [
    "UnsupportedPipelineError",
    "feature_name",
    "infer_numeric_columns",
    "n_columns",
    "raw_block_to_array",
    "resolve_columns",
    "select_positions",
]
