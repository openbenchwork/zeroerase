#!/usr/bin/env python3
"""S4/S5: verify 60 repairs, 20 high-cardinality sparse repairs, and kill checks."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import (  # noqa: E402
    TRANSFORMS,
    build_column_transformer,
    make_dataset,
    write_report,
)

from zeroerase.audit import audit_pipeline  # noqa: E402
from zeroerase.verify import verify_repair  # noqa: E402

HIGH_CARD_CATEGORIES = [f"hc-{i:05d}" for i in range(10_000)]


def instrument_booster_fits() -> dict[str, int]:
    """Count any XGBoost model-fitting calls made while verifying repairs."""
    import xgboost as xgb

    counter = {"booster_fit_calls": 0}

    original_train = xgb.train

    def tracked_train(*args: Any, **kwargs: Any) -> Any:
        counter["booster_fit_calls"] += 1
        return original_train(*args, **kwargs)

    xgb.train = tracked_train
    if hasattr(xgb, "Booster") and hasattr(xgb.Booster, "update"):
        original_update = xgb.Booster.update

        def tracked_update(self: Any, *args: Any, **kwargs: Any) -> Any:
            counter["booster_fit_calls"] += 1
            return original_update(self, *args, **kwargs)

        xgb.Booster.update = tracked_update
    for class_name in ("XGBModel", "XGBClassifier", "XGBRegressor", "XGBRanker"):
        cls = getattr(xgb, class_name, None)
        if cls is not None and hasattr(cls, "fit"):
            original_fit = cls.fit

            def make_tracked(original_fit: Any) -> Any:
                def tracked_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
                    counter["booster_fit_calls"] += 1
                    return original_fit(self, *args, **kwargs)

                return tracked_fit

            cls.fit = make_tracked(original_fit)
    return counter


def main() -> int:
    counter = instrument_booster_fits()
    repair_rows: list[dict] = []
    high_rows: list[dict] = []
    errors = 0

    # 60 affected pipelines repaired and verified via DMatrix.get_data().
    for i in range(60):
        transform = TRANSFORMS[i % len(TRANSFORMS)]
        rows_n = 16 + (i % 3) * 4
        nnum = 2 + (i % 2)
        numeric_cols = [f"n{j}" for j in range(nnum)]
        seed = 300_000 + i * 17 + 5
        row: dict = {
            "id": f"rep-{i:02d}",
            "transform": transform,
            "seed": seed,
            "rows": rows_n,
            "numeric_columns": numeric_cols,
            "error": None,
        }
        try:
            frame = make_dataset(
                seed,
                rows_n,
                numeric_cols,
                zero_prob=0.55,
                missing_prob=0.08,
                allow_zeros=True,
                categorical_prefix=f"rep{i:02d}",
            )
            ct = build_column_transformer(transform, numeric_cols, sparse_threshold=0.4)
            ct.fit(frame)
            before = audit_pipeline(ct, frame, numeric_cols, pipeline_id=row["id"])
            verified = verify_repair(ct, frame, numeric_cols)
            row.update(
                {
                    "lost_zeros_before": int(before["lost_zero_count"]),
                    **verified,
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors += 1
            row["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
            row.setdefault("exact_numeric_state", False)
            row.setdefault("missing_changed", 0)
            row.setdefault("categorical_changed", False)
            row.setdefault("dense_materializations", 0)
        repair_rows.append(row)

    # 20 high-cardinality sparse datasets (>=10,000 output columns each).
    for i in range(20):
        transform = TRANSFORMS[i % len(TRANSFORMS)]
        rows_n = 6 + (i % 5)
        nnum = 2 + (i % 2)
        numeric_cols = [f"n{j}" for j in range(nnum)]
        seed = 400_000 + i * 31 + 7
        row = {
            "id": f"hc-{i:02d}",
            "transform": transform,
            "seed": seed,
            "rows": rows_n,
            "numeric_columns": numeric_cols,
            "error": None,
        }
        try:
            frame = make_dataset(
                seed,
                rows_n,
                numeric_cols,
                zero_prob=0.55,
                missing_prob=0.08,
                allow_zeros=True,
                categorical_prefix=f"hc{i:02d}",
                high_card_categories=HIGH_CARD_CATEGORIES,
            )
            ct = build_column_transformer(
                transform,
                numeric_cols,
                sparse_threshold=0.3,
                high_card_categories=HIGH_CARD_CATEGORIES,
            )
            ct.fit(frame)
            before = audit_pipeline(ct, frame, numeric_cols, pipeline_id=row["id"])
            verified = verify_repair(ct, frame, numeric_cols)
            row.update(
                {
                    "lost_zeros_before": int(before["lost_zero_count"]),
                    **verified,
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors += 1
            row["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
            row.setdefault("exact_numeric_state", False)
            row.setdefault("missing_changed", 0)
            row.setdefault("categorical_changed", False)
            row.setdefault("dense_materializations", 0)
            row.setdefault("output_columns", 0)
            row.setdefault("bytes_vs_dense", 1.0)
        high_rows.append(row)

    all_rows = repair_rows + high_rows
    exact = sum(1 for r in repair_rows if r.get("exact_numeric_state") is True)
    high_exact = sum(1 for r in high_rows if r.get("exact_numeric_state") is True)
    missing_changed = sum(
        int(r.get("missing_changed", 0))
        for r in all_rows
        if isinstance(r.get("missing_changed", 0), int)
        and not isinstance(r.get("missing_changed", 0), bool)
    )
    categorical_changed = sum(
        1 for r in all_rows if r.get("categorical_changed") is True
    )
    dense_materializations = sum(
        int(r.get("dense_materializations", 0))
        for r in all_rows
        if isinstance(r.get("dense_materializations", 0), int)
    )
    ratios = [
        float(r["bytes_vs_dense"])
        for r in high_rows
        if isinstance(r.get("bytes_vs_dense"), (int, float))
        and not isinstance(r.get("bytes_vs_dense"), bool)
    ]
    median_ratio = statistics.median(ratios) if ratios else 1.0
    min_columns = min(
        (int(r.get("output_columns", 0)) for r in high_rows), default=0
    )
    all_ge_10k = bool(high_rows) and all(
        int(r.get("output_columns", 0)) >= 10_000 for r in high_rows
    )
    booster_calls = int(counter["booster_fit_calls"])
    report = {
        "criterion": "S4/S5",
        "description": (
            "repair 60 affected pipelines with exact numeric state; preserve sparsity on "
            "20 >=10,000-column datasets; zero missing/categorical changes and zero "
            "booster fits"
        ),
        "threshold": {
            "repair_cases": 60,
            "exact_numeric_state": 60,
            "high_cardinality_cases": 20,
            "min_output_columns": 10_000,
            "max_median_bytes_vs_dense": 0.05,
            "dense_materializations": 0,
            "missing_changed": 0,
            "categorical_changed": 0,
            "booster_fit_calls": 0,
        },
        "repairs": {
            "total": len(repair_rows),
            "exact_numeric_state": exact,
            "missing_changed": missing_changed,
            "categorical_changed": categorical_changed,
            "dense_materializations": dense_materializations,
            "median_bytes_vs_dense": median_ratio,
            "high_cardinality_cases": len(high_rows),
            "high_cardinality_exact_numeric_state": high_exact,
            "high_cardinality_min_output_columns": min_columns,
            "high_cardinality_all_ge_10000_columns": all_ge_10k,
            "errors": errors,
        },
        "runtime": {"booster_fit_calls": booster_calls},
        "verification": (
            "real xgboost.DMatrix(repaired_sparse).get_data() CSR per numeric cell; "
            "finite values including explicit zeros present/equal; NaN expected-missing "
            "absent; categorical CSR data/indices/indptr compared to original pipeline"
        ),
        "rows": repair_rows,
        "high_cardinality_rows": high_rows,
    }
    path = write_report("repairs.json", report)
    print(
        json.dumps(
            {
                "repairs": report["repairs"],
                "runtime": report["runtime"],
            },
            sort_keys=True,
        )
        + f"\nwrote {path}"
    )
    ok = (
        len(repair_rows) == 60
        and exact == 60
        and len(high_rows) == 20
        and all_ge_10k
        and high_exact == 20
        and median_ratio <= 0.05
        and dense_materializations == 0
        and missing_changed == 0
        and categorical_changed == 0
        and booster_calls == 0
        and errors == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
