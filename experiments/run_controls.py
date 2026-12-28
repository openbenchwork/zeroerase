#!/usr/bin/env python3
"""S3: <=2% (target 0) false alarms across 80 clean pipelines."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from common import (  # noqa: E402
    TRANSFORMS,
    build_column_transformer,
    make_dataset,
    stored_zero_count,
    write_report,
)

from zeroerase.audit import audit_pipeline  # noqa: E402
from zeroerase.repair import ExplicitZeroStacker  # noqa: E402


def main() -> int:
    rows: list[dict] = []
    errors = 0

    def run_control(
        case_id: str,
        group: str,
        transform: str,
        seed: int,
        rows_n: int,
        nnum: int,
        *,
        allow_zeros: bool,
        missing_prob: float,
        threshold: float,
    ) -> None:
        nonlocal errors
        numeric_cols = [f"n{j}" for j in range(nnum)]
        record: dict = {
            "id": case_id,
            "group": group,
            "transform": transform,
            "seed": seed,
            "rows": rows_n,
            "numeric_columns": numeric_cols,
            "allow_zeros": allow_zeros,
            "missing_prob": missing_prob,
            "sparse_threshold": threshold,
            "executed": False,
            "output_type": None,
            "output_format": None,
            "zero_cells": 0,
            "missing_cells": 0,
            "lost_zero_count": 0,
            "stored_zero_entries": 0,
            "false_alarm": False,
            "error": None,
        }
        try:
            frame = make_dataset(
                seed,
                rows_n,
                numeric_cols,
                zero_prob=0.55,
                missing_prob=missing_prob,
                allow_zeros=allow_zeros,
                categorical_prefix=case_id,
            )
            ct = build_column_transformer(transform, numeric_cols, sparse_threshold=threshold)
            ct.fit(frame)
            if group == "explicit_sparse_zeros":
                wrapper = ExplicitZeroStacker(ct, numeric_cols)
                pipe = Pipeline([("zero", wrapper)])
                pipe.fit(frame)
                audit = audit_pipeline(pipe, frame, numeric_cols, pipeline_id=case_id)
                actual = pipe.transform(frame)
            else:
                audit = audit_pipeline(ct, frame, numeric_cols, pipeline_id=case_id)
                actual = ct.transform(frame)
            lost = int(audit["lost_zero_count"])
            record.update(
                {
                    "executed": True,
                    "output_type": audit["output_type"],
                    "output_format": audit["output_format"],
                    "zero_cells": int(audit["zero_cells"]),
                    "missing_cells": int(audit["missing_cells"]),
                    "lost_zero_count": lost,
                    "stored_zero_entries": stored_zero_count(actual),
                    "false_alarm": bool(lost > 0),
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors += 1
            record["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
        rows.append(record)

    # 30 dense-output controls (ColumnTransformer sparse_threshold=0.0 forces dense).
    for i in range(30):
        run_control(
            f"ctl-dense-{i:02d}",
            "dense_output",
            TRANSFORMS[i % len(TRANSFORMS)],
            200_000 + i * 19,
            16 + (i % 4),
            2,
            allow_zeros=True,
            missing_prob=0.10,
            threshold=0.0,
        )
    # 25 explicit-sparse-zero controls (repaired/explicit-zero pipeline already in place).
    for i in range(25):
        run_control(
            f"ctl-explicit-{i:02d}",
            "explicit_sparse_zeros",
            TRANSFORMS[i % len(TRANSFORMS)],
            210_000 + i * 23,
            18 + (i % 4),
            2,
            allow_zeros=True,
            missing_prob=0.10,
            threshold=[0.25, 0.4, 0.6][i % 3],
        )
    # 25 intentional-missing controls (NaN only; no legitimate numeric zeros to lose).
    for i in range(25):
        run_control(
            f"ctl-missing-{i:02d}",
            "intentional_missing",
            TRANSFORMS[i % len(TRANSFORMS)],
            220_000 + i * 29,
            18 + (i % 4),
            2,
            allow_zeros=False,
            missing_prob=0.30,
            threshold=0.4,
        )

    total = len(rows)
    executed = sum(1 for r in rows if r["executed"] is True and r["error"] is None)
    false_positives = sum(1 for r in rows if r["false_alarm"] is True)
    groups = Counter(r["group"] for r in rows)
    group_fp = Counter(r["group"] for r in rows if r["false_alarm"] is True)
    report = {
        "criterion": "S3",
        "description": "no more than one false alarm across 80 clean pipelines",
        "threshold": {"total": 80, "max_false_positives": 1},
        "controls": {
            "total": total,
            "executed": executed,
            "errors": errors,
            "false_positives": false_positives,
            "false_positive_rate": false_positives / total if total else 1.0,
            "groups": dict(sorted(groups.items())),
            "false_positives_by_group": dict(sorted(group_fp.items())),
        },
        "rows": rows,
    }
    path = write_report("controls.json", report)
    print(json.dumps(report["controls"], sort_keys=True) + f"\nwrote {path}")
    return 0 if total == 80 and errors == 0 and false_positives <= 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
