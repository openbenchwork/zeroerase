"""Pinned sparsity-preserving repair transformer for ZeroErase."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer

from .blocks import dense_block, iter_blocks, require_fitted_column_transformer
from .columns import UnsupportedPipelineError, infer_numeric_columns, resolve_columns


def _numeric_csr_with_explicit_zeros(array: np.ndarray) -> sparse.csr_matrix:
    """Convert a small dense numeric block to CSR keeping finite zeros explicit."""
    arr = np.asarray(array)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if not np.issubdtype(arr.dtype, np.number):
        raise UnsupportedPipelineError(f"numeric block has non-numeric dtype {arr.dtype}")
    finite = np.isfinite(arr)
    rows, cols = np.nonzero(finite)
    values = arr[rows, cols]
    csr = sparse.csr_matrix(
        (values, (rows, cols)),
        shape=arr.shape,
        dtype=arr.dtype,
    )
    # Deliberately do not call eliminate_zeros(): explicit numerical zeros are
    # the whole point of this transformer.
    return csr


class ExplicitZeroStacker(BaseEstimator, TransformerMixin):
    """Stack fitted ColumnTransformer branches while keeping numeric zeros explicit.

    Numeric branches are converted to CSR with every finite cell (including
    zero) stored explicitly; NaN/missing cells stay absent. Non-numeric branches
    such as sparse OneHotEncoder output are preserved as CSR without changing
    their stored positions/values. This avoids materializing the full stacked
    matrix densely, which matters for high-cardinality categorical blocks.
    """

    def __init__(
        self,
        column_transformer: ColumnTransformer | None = None,
        numeric_columns: list[Any] | tuple[Any, ...] | None = None,
    ) -> None:
        self.column_transformer = column_transformer
        self.numeric_columns = numeric_columns

    def _ensure_ready(self, X: Any) -> list[int]:
        ct = self.column_transformer
        if ct is None:
            raise ValueError("column_transformer must be provided")
        require_fitted_column_transformer(ct)
        if not hasattr(self, "numeric_columns_"):
            cols = (
                list(self.numeric_columns)
                if self.numeric_columns is not None
                else infer_numeric_columns(X)
            )
            self.numeric_columns_ = cols
            self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") else len(X.columns)
            self.dense_materializations_ = 0
        return resolve_columns(X, self.numeric_columns_)

    def fit(self, X: Any, y: Any = None) -> ExplicitZeroStacker:
        ct = self.column_transformer
        if ct is None:
            raise ValueError("column_transformer must be provided")
        if not isinstance(ct, ColumnTransformer):
            raise ValueError("column_transformer must be a ColumnTransformer")
        if not hasattr(ct, "transformers_"):
            ct.fit(X, y)
        cols = (
            list(self.numeric_columns)
            if self.numeric_columns is not None
            else infer_numeric_columns(X)
        )
        positions = resolve_columns(X, cols)
        if len(positions) != len(cols):
            raise UnsupportedPipelineError("numeric_columns must be unique")
        self.numeric_columns_ = cols
        self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") else len(X.columns)
        self.dense_materializations_ = 0
        return self

    def transform(self, X: Any) -> sparse.csr_matrix:
        numeric_positions = set(self._ensure_ready(X))
        ct = self.column_transformer
        assert ct is not None
        blocks = iter_blocks(ct, X, numeric_positions=numeric_positions)
        out_blocks: list[sparse.csr_matrix] = []
        dense_materializations = 0
        for block in blocks:
            if block.output is None:
                continue
            if block.is_numeric:
                arr = dense_block(block.output)
                if arr.shape[1] != len(block.input_positions):
                    raise UnsupportedPipelineError(
                        f"numeric branch {block.name!r} changed width "
                        f"{len(block.input_positions)} -> {arr.shape[1]}"
                    )
                # Only the narrow numeric block is densified. A wide numeric
                # block conversion counts as a reported dense materialization.
                if arr.shape[1] > 64:
                    dense_materializations += 1
                csr = _numeric_csr_with_explicit_zeros(arr)
            else:
                if sparse.issparse(block.output):
                    csr = block.output.tocsr(copy=True)
                else:
                    arr = dense_block(block.output)
                    if arr.shape[1] > 64:
                        dense_materializations += 1
                    csr = sparse.csr_matrix(arr)
            out_blocks.append(csr)
        if not out_blocks:
            result = sparse.csr_matrix(
                (X.shape[0] if hasattr(X, "shape") else len(X), 0), dtype=np.float64
            )
        else:
            result = sparse.hstack(out_blocks, format="csr")
        self.dense_materializations_ = dense_materializations
        self.last_output_shape_ = result.shape
        return result

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> sparse.csr_matrix:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        ct = self.column_transformer
        if ct is None:
            raise ValueError("column_transformer must be provided")
        try:
            return np.asarray(ct.get_feature_names_out(input_features))
        except Exception:  # noqa: BLE001 - optional informational helper
            names: list[str] = []
            for i in range(int(self.last_output_shape_[1])):
                names.append(f"x{i}")
            return np.asarray(names, dtype=object)


__all__ = ["ExplicitZeroStacker"]
