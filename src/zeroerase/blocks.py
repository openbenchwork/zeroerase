"""Shared helpers for walking fitted ColumnTransformer branches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError

from .columns import (
    UnsupportedPipelineError,
    raw_block_to_array,
    resolve_columns,
    select_positions,
)


@dataclass
class BlockInfo:
    name: str
    transformer: Any
    input_positions: list[int]
    input_block: Any
    output: Any
    offset: int
    width: int
    is_numeric: bool


def apply_block(transformer: Any, block: Any) -> Any:
    if transformer == "drop":
        return None
    if transformer == "passthrough":
        return block
    if hasattr(transformer, "transform"):
        return transformer.transform(block)
    if callable(transformer):
        return transformer(block)
    raise UnsupportedPipelineError(f"transformer {transformer!r} has no transform")


def block_width(output: Any) -> int:
    if output is None:
        return 0
    if sparse.issparse(output):
        return int(output.shape[1])
    if isinstance(output, pd.DataFrame):
        return int(output.shape[1])
    arr = np.asarray(output)
    if arr.ndim == 0:
        return 1
    if arr.ndim == 1:
        return 1
    return int(arr.shape[1])


def dense_block(output: Any) -> np.ndarray:
    if isinstance(output, pd.DataFrame):
        arr = output.to_numpy()
    elif sparse.issparse(output):
        arr = output.toarray()
    else:
        arr = np.asarray(output)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise UnsupportedPipelineError(f"expected 2D block, got shape {arr.shape}")
    return arr


def transformer_column_positions(columns: Any, X: Any) -> list[int]:
    if columns is None:
        return list(range(X.shape[1] if hasattr(X, "shape") else len(X.columns)))
    if isinstance(columns, slice):
        total = X.shape[1] if hasattr(X, "shape") else len(X.columns)
        return list(range(*columns.indices(total)))
    if callable(columns):
        raise UnsupportedPipelineError("unresolved callable column selector")
    return resolve_columns(X, columns)


def require_fitted_column_transformer(ct: Any) -> ColumnTransformer:
    if not isinstance(ct, ColumnTransformer):
        raise UnsupportedPipelineError("expected a ColumnTransformer")
    if not hasattr(ct, "transformers_"):
        raise NotFittedError("ColumnTransformer must be fitted before auditing")
    return ct


def iter_blocks(
    ct: ColumnTransformer, X: Any, *, numeric_positions: set[int]
) -> list[BlockInfo]:
    require_fitted_column_transformer(ct)
    blocks: list[BlockInfo] = []
    offset = 0
    for entry in ct.transformers_:
        name, transformer, columns = entry[0], entry[1], entry[2]
        positions = transformer_column_positions(columns, X)
        input_block = select_positions(X, positions)
        output = apply_block(transformer, input_block)
        width = block_width(output)
        is_numeric = bool(positions) and all(p in numeric_positions for p in positions)
        blocks.append(
            BlockInfo(
                name=str(name),
                transformer=transformer,
                input_positions=positions,
                input_block=input_block,
                output=output,
                offset=offset,
                width=width,
                is_numeric=is_numeric,
            )
        )
        offset += width
    return blocks


def numeric_block_arrays(
    blocks: list[BlockInfo],
) -> list[tuple[BlockInfo, np.ndarray, np.ndarray]]:
    """Return (block, raw_input_values, expected_output_values) for numeric branches."""
    out: list[tuple[BlockInfo, np.ndarray, np.ndarray]] = []
    for block in blocks:
        if not block.is_numeric or block.output is None:
            continue
        raw = raw_block_to_array(block.input_block)
        expected = dense_block(block.output)
        if expected.shape[1] != len(block.input_positions):
            raise UnsupportedPipelineError(
                f"numeric branch {block.name!r} changed width from "
                f"{len(block.input_positions)} to {expected.shape[1]}; "
                "auditing requires a 1:1 numeric column mapping"
            )
        out.append((block, raw, expected))
    return out


def build_dmatrix_csr(matrix: Any) -> tuple[Any, sparse.csr_matrix]:
    """Build a real XGBoost DMatrix and return (dmatrix, get_data CSR)."""
    try:
        import xgboost as xgb
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("xgboost-cpu is required for ZeroErase") from exc
    dm = xgb.DMatrix(matrix)
    data = dm.get_data()
    if sparse.issparse(data):
        csr = data.tocsr()
    else:
        csr = sparse.csr_matrix(np.asarray(data))
    return dm, csr


def lookup_csr(csr: sparse.csr_matrix, row: int, col: int) -> tuple[bool, float]:
    if row < 0 or row >= csr.shape[0] or col < 0 or col >= csr.shape[1]:
        return False, 0.0
    start = int(csr.indptr[row])
    end = int(csr.indptr[row + 1])
    if end <= start:
        return False, 0.0
    idx = np.searchsorted(csr.indices[start:end], col)
    if idx < 0:
        return False, 0.0
    pos = start + int(idx)
    if pos >= end or int(csr.indices[pos]) != col:
        return False, 0.0
    return True, float(csr.data[pos])


__all__ = [
    "BlockInfo",
    "apply_block",
    "block_width",
    "build_dmatrix_csr",
    "dense_block",
    "iter_blocks",
    "lookup_csr",
    "numeric_block_arrays",
    "require_fitted_column_transformer",
    "transformer_column_positions",
]
