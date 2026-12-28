"""Synthetic tabular fixtures for ZeroErase tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from zeroerase.cli import build_column_transformer


def make_frame(
    seed: int = 1,
    rows: int = 18,
    numeric_columns: tuple[str, ...] = ("a", "b"),
    *,
    zero_prob: float = 0.5,
    missing_prob: float = 0.1,
    allow_zeros: bool = True,
    high_card_categories: list[str] | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {}
    for col in numeric_columns:
        vals = np.empty(rows, dtype=np.float64)
        for i in range(rows):
            u = float(rng.random())
            if u < missing_prob:
                vals[i] = np.nan
            elif allow_zeros and u < missing_prob + zero_prob:
                vals[i] = 0.0
            else:
                sign = -1.0 if rng.random() < 0.5 else 1.0
                vals[i] = sign * (0.2 + float(rng.random()) * 1.8)
        data[col] = vals
    if high_card_categories is not None:
        chosen = rng.choice(
            np.asarray(high_card_categories, dtype=object), size=rows, replace=False
        )
        data["cat"] = [str(x) for x in chosen]
    else:
        data["cat"] = [f"c-{seed}-{i}" for i in range(rows)]
    return pd.DataFrame(data)


def make_ct(
    numeric_columns: tuple[str, ...] = ("a", "b"),
    *,
    transform: str = "passthrough",
    sparse_threshold: float = 0.4,
    categories: list[list[Any]] | None = None,
):
    return build_column_transformer(
        list(numeric_columns),
        ["cat"],
        transform=transform,
        sparse_threshold=sparse_threshold,
        categorical_categories=categories,
    )
