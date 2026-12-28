"""Shared deterministic fixture and pipeline helpers for ZeroErase experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REPORTS = ROOT / "reports"
TRANSFORMS: tuple[str, ...] = (
    "passthrough",
    "standard",
    "maxabs",
    "robust",
    "scale2",
)


def scale2(X: Any) -> Any:
    return X * 2.0


def numeric_transformer(kind: str) -> Any:
    if kind == "passthrough":
        return "passthrough"
    if kind == "standard":
        return StandardScaler(with_mean=False)
    if kind == "maxabs":
        return MaxAbsScaler()
    if kind == "robust":
        return RobustScaler(with_centering=False)
    if kind == "scale2":
        return FunctionTransformer(scale2)
    raise ValueError(f"unknown numeric transform: {kind!r}")


def build_column_transformer(
    transform_kind: str,
    numeric_columns: list[str],
    *,
    sparse_threshold: float = 0.4,
    high_card_categories: list[str] | None = None,
    categorical_column: str = "cat",
) -> ColumnTransformer:
    ohe_kwargs: dict[str, Any] = {
        "handle_unknown": "ignore",
        "sparse_output": True,
    }
    if high_card_categories is not None:
        ohe_kwargs["categories"] = [list(high_card_categories)]
    return ColumnTransformer(
        [
            ("num", numeric_transformer(transform_kind), numeric_columns),
            ("cat", OneHotEncoder(**ohe_kwargs), [categorical_column]),
        ],
        sparse_threshold=sparse_threshold,
    )


def make_dataset(
    seed: int,
    rows: int,
    numeric_columns: list[str],
    *,
    zero_prob: float = 0.55,
    missing_prob: float = 0.06,
    allow_zeros: bool = True,
    categorical_column: str = "cat",
    categorical_prefix: str = "c",
    high_card_categories: list[str] | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    data: dict[str, Any] = {}
    for feature in numeric_columns:
        values = np.empty(rows, dtype=np.float64)
        for i in range(rows):
            u = float(rng.random())
            if u < missing_prob:
                values[i] = np.nan
            elif allow_zeros and u < missing_prob + zero_prob:
                values[i] = 0.0
            else:
                # Nonzero magnitude >= 0.2, random sign.
                sign = -1.0 if rng.random() < 0.5 else 1.0
                values[i] = sign * (0.2 + float(rng.random()) * 1.8)
        data[feature] = values
    if high_card_categories is not None:
        chosen = rng.choice(
            np.asarray(high_card_categories, dtype=object),
            size=rows,
            replace=False,
        )
        data[categorical_column] = [str(x) for x in chosen]
    else:
        data[categorical_column] = [f"{categorical_prefix}-{i}" for i in range(rows)]
    return pd.DataFrame(data)


def write_report(name: str, payload: Any) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def stored_coordinate_set(csr: sparse.csr_matrix) -> set[tuple[int, int]]:
    coo = csr.tocoo()
    return {(int(r), int(c)) for r, c in zip(coo.row.tolist(), coo.col.tolist(), strict=True)}


def stored_zero_count(matrix: Any) -> int:
    if sparse.issparse(matrix):
        return int(np.count_nonzero(matrix.data == 0.0))
    arr = np.asarray(matrix)
    return int(np.count_nonzero(arr == 0.0))
