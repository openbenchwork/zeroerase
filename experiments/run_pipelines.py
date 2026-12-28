#!/usr/bin/env python3
"""S1/S2: execute 180 real sklearn/SciPy/XGBoost pipelines and trace lost zeros."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import (  # noqa: E402
    TRANSFORMS,
    build_column_transformer,
    make_dataset,
    stored_coordinate_set,
    write_report,
)

from zeroerase.audit import audit_pipeline, lost_zero_keys  # noqa: E402
from zeroerase.blocks import build_dmatrix_csr  # noqa: E402

PROFILES = [
    {"rows": 24, "nnum": 2, "zero_prob": 0.60, "missing_prob": 0.05},
    {"rows": 30, "nnum": 2, "zero_prob": 0.55, "missing_prob": 0.06},
    {"rows": 28, "nnum": 3, "zero_prob": 0.55, "missing_prob": 0.06},
]
THRESHOLDS = [0.25, 0.4, 0.6]
REPLICATES = 4
TOTAL = len(TRANSFORMS) * len(PROFILES) * len(THRESHOLDS) * REPLICATES


def main() -> int:
    pipeline_rows: list[dict] = []
    cell_rows: list[dict] = []
    executed = 0
    errors = 0
    total_numeric_cells = 0

    idx = 0
    for transform in TRANSFORMS:
        for profile_idx, profile in enumerate(PROFILES):
            numeric_cols = [f"n{j}" for j in range(int(profile["nnum"]))]
            for threshold in THRESHOLDS:
                for replicate in range(REPLICATES):
                    pipeline_id = (
                        f"pl-{idx:03d}-{transform}-p{profile_idx}-t{int(threshold * 100)}-r{replicate}"
                    )
                    wrapper = "pipeline" if ((idx // len(TRANSFORMS)) % 2 == 0) else "column_transformer"
                    seed = 100_000 + idx * 37 + 11
                    rows = int(profile["rows"])
                    row: dict = {
                        "id": pipeline_id,
                        "index": idx,
                        "wrapper": wrapper,
                        "transform": transform,
                        "profile": profile_idx,
                        "rows": rows,
                        "numeric_columns": numeric_cols,
                        "sparse_threshold": threshold,
                        "seed": seed,
                        "executed": False,
                        "error": None,
                        "output_type": None,
                        "output_format": None,
                        "output_shape": None,
                        "numeric_cells": 0,
                        "zero_cells": 0,
                        "missing_cells": 0,
                        "lost_zeros_truth": 0,
                        "detected": 0,
                        "false_negatives": 0,
                        "spurious_flags": 0,
                    }
                    try:
                        frame = make_dataset(
                            seed,
                            rows,
                            numeric_cols,
                            zero_prob=float(profile["zero_prob"]),
                            missing_prob=float(profile["missing_prob"]),
                            allow_zeros=True,
                            categorical_prefix=f"p{idx:03d}",
                        )
                        ct = build_column_transformer(
                            transform, numeric_cols, sparse_threshold=threshold
                        )
                        if wrapper == "pipeline":
                            pipe = Pipeline([("ct", ct)])
                            pipe.fit(frame)
                            fitted_pipeline = pipe
                        else:
                            ct.fit(frame)
                            fitted_pipeline = ct
                        audit = audit_pipeline(
                            fitted_pipeline,
                            frame,
                            numeric_cols,
                            pipeline_id=pipeline_id,
                        )
                        actual_output = (
                            fitted_pipeline.transform(frame)
                            if wrapper == "pipeline"
                            else ct.transform(frame)
                        )
                        _dm, actual_csr = build_dmatrix_csr(actual_output)
                        observed_coords = stored_coordinate_set(actual_csr)
                        raw_num = frame[numeric_cols].to_numpy(dtype=np.float64)
                        oracle_lost: set[tuple[int, int]] = set()
                        for r in range(raw_num.shape[0]):
                            for j in range(raw_num.shape[1]):
                                if np.isfinite(raw_num[r, j]) and raw_num[r, j] == 0.0:
                                    if (r, j) not in observed_coords:
                                        oracle_lost.add((r, j))
                        audit_lost = lost_zero_keys(audit)
                        detected_set = oracle_lost & audit_lost
                        false_negatives = oracle_lost - audit_lost
                        spurious = audit_lost - oracle_lost
                        for r, j in sorted(oracle_lost):
                            cell_rows.append(
                                {
                                    "pipeline_id": pipeline_id,
                                    "row": r,
                                    "output_col": j,
                                    "feature": numeric_cols[j],
                                    "input_state": "zero",
                                    "expected_output_state": "zero",
                                    "observed_state": "missing",
                                    "detected": (r, j) in detected_set,
                                }
                            )
                        total_numeric_cells += int(audit["numeric_cells"])
                        row.update(
                            {
                                "executed": True,
                                "output_type": audit["output_type"],
                                "output_format": audit["output_format"],
                                "output_shape": audit["output_shape"],
                                "numeric_cells": int(audit["numeric_cells"]),
                                "zero_cells": int(audit["zero_cells"]),
                                "missing_cells": int(audit["missing_cells"]),
                                "lost_zeros_truth": len(oracle_lost),
                                "detected": len(detected_set),
                                "false_negatives": len(false_negatives),
                                "spurious_flags": len(spurious),
                            }
                        )
                        executed += 1
                    except Exception as exc:  # noqa: BLE001 - recorded failure
                        errors += 1
                        row["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
                    pipeline_rows.append(row)
                    idx += 1

    truth_count = len(cell_rows)
    detected_count = sum(1 for c in cell_rows if c["detected"] is True)
    false_negatives_total = sum(1 for c in cell_rows if c["detected"] is not True)
    spurious_total = sum(int(r["spurious_flags"]) for r in pipeline_rows)
    affected = sum(1 for r in pipeline_rows if int(r["lost_zeros_truth"]) > 0)
    wrappers = Counter(r["wrapper"] for r in pipeline_rows)
    transforms = Counter(r["transform"] for r in pipeline_rows)
    output_formats = Counter(str(r["output_format"]) for r in pipeline_rows)

    pipelines_payload = {
        "criterion": "S1",
        "description": (
            "execute 180 real scikit-learn/SciPy/XGBoost pipelines with independently "
            "recorded numerical-cell provenance"
        ),
        "threshold": {"pipelines_executed": 180, "errors": 0},
        "pipelines": {
            "total": len(pipeline_rows),
            "executed": executed,
            "errors": errors,
            "affected_pipelines": affected,
            "numeric_cells": total_numeric_cells,
            "wrappers": dict(sorted(wrappers.items())),
            "transforms": dict(sorted(transforms.items())),
            "output_formats": dict(sorted(output_formats.items())),
        },
        "rows": pipeline_rows,
    }
    cells_payload = {
        "criterion": "S2",
        "description": (
            "recover every deliberately lost numerical zero across at least 5,000 "
            "labelled cell transitions"
        ),
        "threshold": {"min_truth_count": 5000, "false_negatives": 0},
        "oracle": (
            "independent coordination: raw numeric zero at (row, numeric column) is "
            "compared with presence of the same output coordinate in "
            "xgboost.DMatrix(actual_pipeline_output).get_data(); numeric branch is first"
        ),
        "cells": {
            "truth_count": truth_count,
            "detected": detected_count,
            "false_negatives": false_negatives_total,
            "spurious_flags": spurious_total,
        },
        "rows": cell_rows,
    }
    p1 = write_report("pipelines.json", pipelines_payload)
    p2 = write_report("cells.json", cells_payload)
    print(
        json.dumps(
            {
                "pipelines": pipelines_payload["pipelines"],
                "cells": cells_payload["cells"],
            },
            sort_keys=True,
        )
        + f"\nwrote {p1} and {p2}"
    )
    ok = (
        executed == TOTAL
        and errors == 0
        and truth_count >= 5000
        and false_negatives_total == 0
        and spurious_total == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
