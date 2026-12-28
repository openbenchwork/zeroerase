#!/usr/bin/env python3
"""Evaluate the pre-registered ZeroErase gate from checked-in reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EVIDENCE = ["pipelines.json", "cells.json", "controls.json", "repairs.json"]


def _load(name: str) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _evaluate_s1(pipelines: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if pipelines is None:
        return False, {"pipelines": {"missing": "reports/pipelines.json"}}
    rows = pipelines.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    total = len(entries)
    errors = sum(1 for r in entries if r.get("error") is not None)
    executed = sum(
        1 for r in entries if r.get("executed") is True and r.get("error") is None
    )
    summary = pipelines.get("pipelines")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "pipelines": {
            "total": total,
            "executed": executed,
            "errors": errors,
            "reported": {
                "total": summary.get("total"),
                "executed": summary.get("executed"),
                "errors": summary.get("errors"),
                "affected_pipelines": summary.get("affected_pipelines"),
            },
        }
    }
    passed = (
        total == 180
        and executed == 180
        and errors == 0
        and summary.get("total") == total
        and summary.get("executed") == executed
        and summary.get("errors") == errors
    )
    return bool(passed), observed


def _evaluate_s2(cells: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if cells is None:
        return False, {"cells": {"missing": "reports/cells.json"}}
    rows = cells.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    truth_count = len(entries)
    detected = sum(1 for r in entries if r.get("detected") is True)
    false_negatives = sum(1 for r in entries if r.get("detected") is not True)
    summary = cells.get("cells")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "cells": {
            "truth_count": truth_count,
            "detected": detected,
            "false_negatives": false_negatives,
            "reported": {
                "truth_count": summary.get("truth_count"),
                "detected": summary.get("detected"),
                "false_negatives": summary.get("false_negatives"),
                "spurious_flags": summary.get("spurious_flags"),
            },
        }
    }
    passed = (
        truth_count >= 5000
        and false_negatives == 0
        and summary.get("truth_count") == truth_count
        and summary.get("detected") == detected
        and summary.get("false_negatives") == 0
    )
    return bool(passed), observed


def _evaluate_s3(controls: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if controls is None:
        return False, {"controls": {"missing": "reports/controls.json"}}
    rows = controls.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    total = len(entries)
    false_positives = sum(1 for r in entries if r.get("false_alarm") is True)
    errors = sum(1 for r in entries if r.get("error") is not None)
    summary = controls.get("controls")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "controls": {
            "total": total,
            "executed": sum(1 for r in entries if r.get("executed") is True),
            "errors": errors,
            "false_positives": false_positives,
            "false_positive_rate": false_positives / total if total else 1.0,
            "reported": {
                "total": summary.get("total"),
                "false_positives": summary.get("false_positives"),
                "false_positive_rate": summary.get("false_positive_rate"),
            },
        }
    }
    passed = (
        total == 80
        and errors == 0
        and false_positives <= 1
        and summary.get("total") == total
        and summary.get("false_positives") == false_positives
    )
    return bool(passed), observed


def _evaluate_s4(repairs: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if repairs is None:
        return False, {"repairs": {"missing": "reports/repairs.json"}}
    rows = repairs.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    total = len(entries)
    exact = sum(1 for r in entries if r.get("exact_numeric_state") is True)
    summary = repairs.get("repairs")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "repairs": {
            "total": total,
            "exact_numeric_state": exact,
            "reported": {
                "total": summary.get("total"),
                "exact_numeric_state": summary.get("exact_numeric_state"),
            },
        }
    }
    passed = (
        total == 60
        and exact == 60
        and summary.get("total") == total
        and summary.get("exact_numeric_state") == exact
    )
    return bool(passed), observed


def _evaluate_s5(repairs: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if repairs is None:
        return False, {"repairs": {"missing": "reports/repairs.json"}}
    rows = repairs.get("high_cardinality_rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    total = len(entries)
    columns = [
        int(r.get("output_columns", 0))
        for r in entries
        if isinstance(r.get("output_columns"), int)
        and not isinstance(r.get("output_columns"), bool)
    ]
    ratios = [
        float(r["bytes_vs_dense"])
        for r in entries
        if isinstance(r.get("bytes_vs_dense"), (int, float))
        and not isinstance(r.get("bytes_vs_dense"), bool)
    ]
    dense_materializations = sum(
        int(r.get("dense_materializations", 0))
        for r in entries
        if isinstance(r.get("dense_materializations"), int)
        and not isinstance(r.get("dense_materializations"), bool)
    )
    all_ge_10k = total > 0 and len(columns) == total and all(c >= 10_000 for c in columns)
    median_ratio = statistics.median(ratios) if len(ratios) == total and ratios else None
    summary = repairs.get("repairs")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "repairs": {
            "high_cardinality_cases": total,
            "min_output_columns": min(columns) if columns else 0,
            "all_ge_10000_columns": bool(all_ge_10k),
            "median_bytes_vs_dense": median_ratio,
            "dense_materializations": dense_materializations,
            "reported": {
                "high_cardinality_cases": summary.get("high_cardinality_cases"),
                "median_bytes_vs_dense": summary.get("median_bytes_vs_dense"),
                "dense_materializations": summary.get("dense_materializations"),
            },
        }
    }
    passed = (
        total == 20
        and all_ge_10k
        and median_ratio is not None
        and median_ratio <= 0.05
        and dense_materializations == 0
        and summary.get("high_cardinality_cases") == total
        and isinstance(summary.get("median_bytes_vs_dense"), (int, float))
        and abs(float(summary["median_bytes_vs_dense"]) - median_ratio) <= 1e-12
        and summary.get("dense_materializations") == dense_materializations
    )
    return bool(passed), observed


def _evaluate_kills(
    repairs: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if repairs is None:
        observed = {
            "repairs": {"missing": "reports/repairs.json"},
            "runtime": {"missing": "reports/repairs.json"},
        }
        kills = [
            {
                "id": "K1",
                "description": (
                    "any repair changes a legitimate missing observation into an observed zero"
                ),
                "observed": {"repairs": observed["repairs"]},
                "triggered": True,
            },
            {
                "id": "K2",
                "description": (
                    "any repair alters a categorical feature's original sparse representation"
                ),
                "observed": {"repairs": {"missing": "reports/repairs.json"}},
                "triggered": True,
            },
            {
                "id": "K3",
                "description": (
                    "repair verification requires fitting an XGBoost model to demonstrate "
                    "the result"
                ),
                "observed": {"runtime": observed["runtime"]},
                "triggered": True,
            },
        ]
        return kills, {"missing": True, "booster_fit_calls": None}

    repair_rows = repairs.get("rows")
    high_rows = repairs.get("high_cardinality_rows")
    if not isinstance(repair_rows, list):
        repair_rows = []
    if not isinstance(high_rows, list):
        high_rows = []
    all_rows = [r for r in repair_rows + high_rows if isinstance(r, dict)]
    missing_values = []
    missing_valid = True
    for row in all_rows:
        value = row.get("missing_changed")
        if isinstance(value, int) and not isinstance(value, bool):
            missing_values.append(value)
        else:
            missing_valid = False
    missing_changed = sum(missing_values)
    categorical_changed = sum(
        1 for row in all_rows if row.get("categorical_changed") is True
    )
    categorical_valid = all(
        isinstance(row.get("categorical_changed"), bool) for row in all_rows
    )
    runtime = repairs.get("runtime")
    if not isinstance(runtime, dict):
        runtime = {}
    booster_calls = runtime.get("booster_fit_calls")
    booster_valid = isinstance(booster_calls, int) and not isinstance(booster_calls, bool)
    observer = {
        "missing_changed": missing_changed,
        "categorical_changed": categorical_changed,
        "booster_fit_calls": booster_calls,
    }
    k1_triggered = not (missing_valid and missing_changed == 0)
    k2_triggered = not (bool(all_rows) and categorical_valid and categorical_changed == 0)
    k3_triggered = not (booster_valid and booster_calls == 0)
    kills = [
        {
            "id": "K1",
            "description": (
                "any repair changes a legitimate missing observation into an observed zero"
            ),
            "observed": {
                "repairs": {
                    "missing_changed": missing_changed,
                    "valid_rows": len(all_rows),
                }
            },
            "triggered": bool(k1_triggered),
        },
        {
            "id": "K2",
            "description": (
                "any repair alters a categorical feature's original sparse representation"
            ),
            "observed": {
                "repairs": {
                    "categorical_changed": categorical_changed,
                }
            },
            "triggered": bool(k2_triggered),
        },
        {
            "id": "K3",
            "description": (
                "repair verification requires fitting an XGBoost model to demonstrate "
                "the result"
            ),
            "observed": {"runtime": {"booster_fit_calls": booster_calls}},
            "triggered": bool(k3_triggered),
        },
    ]
    return kills, observer


def build_gate() -> dict[str, Any]:
    pipelines = _load("pipelines.json")
    cells = _load("cells.json")
    controls = _load("controls.json")
    repairs = _load("repairs.json")

    s1_pass, s1_obs = _evaluate_s1(pipelines)
    s2_pass, s2_obs = _evaluate_s2(cells)
    s3_pass, s3_obs = _evaluate_s3(controls)
    s4_pass, s4_obs = _evaluate_s4(repairs)
    s5_pass, s5_obs = _evaluate_s5(repairs)
    kills, _kill_obs = _evaluate_kills(repairs)

    criteria = [
        {
            "id": "S1",
            "description": (
                "exercise 180 real scikit-learn/SciPy/XGBoost pipelines with independently "
                "recorded cell provenance"
            ),
            "threshold": "pipelines.executed == 180 and errors == 0",
            "observed": s1_obs,
            "passed": bool(s1_pass),
        },
        {
            "id": "S2",
            "description": (
                "recover every deliberately lost numerical zero across at least 5,000 "
                "labelled cell transitions"
            ),
            "threshold": "cells.truth_count >= 5000 and cells.false_negatives == 0",
            "observed": s2_obs,
            "passed": bool(s2_pass),
        },
        {
            "id": "S3",
            "description": (
                "produce no more than one false alarm across 80 clean pipelines, including "
                "explicit sparse zeros and intentional missing values"
            ),
            "threshold": "controls.total == 80 and controls.false_positives <= 1",
            "observed": s3_obs,
            "passed": bool(s3_pass),
        },
        {
            "id": "S4",
            "description": (
                "repair 60 affected pipelines and verify resulting numerical feature states "
                "using DMatrix.get_data()"
            ),
            "threshold": "repairs.exact_numeric_state == 60",
            "observed": s4_obs,
            "passed": bool(s4_pass),
        },
        {
            "id": "S5",
            "description": (
                "preserve sparsity on 20 high-cardinality datasets each with >=10,000 output "
                "columns"
            ),
            "threshold": (
                "repairs.median_bytes_vs_dense <= 0.05 and repairs.dense_materializations == 0"
            ),
            "observed": s5_obs,
            "passed": bool(s5_pass),
        },
    ]
    all_success = all(c["passed"] for c in criteria)
    any_kill = any(k["triggered"] for k in kills)
    return {
        "schema": "zeroerase.gate/v1",
        "gate_source": "GATE.md (pre-registered, copied from proposals/batch-11-codex.md)",
        "criteria": criteria,
        "kill_criteria": kills,
        "all_success_passed": bool(all_success),
        "kill_triggered": bool(any_kill),
        "gate_passed": bool(all_success and not any_kill),
    }


def render_gate(gate: dict[str, Any]) -> str:
    payload = dict(gate)
    payload["evidence_sha256"] = {
        name: _sha(REPORTS / name) for name in EVIDENCE if (REPORTS / name).is_file()
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    gate = build_gate()
    out = REPORTS / "gate.json"
    text = render_gate(gate)
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for c in gate["criteria"]:
        observed = json.dumps(c["observed"], sort_keys=True)
        print(f"  {c['id']}: passed={c['passed']} observed={observed}")
    for k in gate["kill_criteria"]:
        observed = json.dumps(k["observed"], sort_keys=True)
        print(f"  {k['id']}: triggered={k['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
