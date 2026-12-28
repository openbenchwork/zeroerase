"""Offline tests for checked-in ZeroErase evidence and gate evaluation."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = ["pipelines.json", "cells.json", "controls.json", "repairs.json"]


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("zeroerase_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE + ["gate.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_gate_fresh_and_passed() -> None:
    module = _load_gate_module()
    gate = module.build_gate()
    assert module.render_gate(gate) == (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert all(c["passed"] for c in gate["criteria"])
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert module.main(["--check"]) == 0


def test_reports_present_path_free_and_fields_match_gate_names() -> None:
    for name in EVIDENCE + ["gate.json"]:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/workspaces/" not in text
        assert "/tmp/" not in text
        assert 0 < len(text)

    module = _load_gate_module()
    gate = module.build_gate()
    observed = {c["id"]: c["observed"] for c in gate["criteria"]}
    assert observed["S1"]["pipelines"]["executed"] == 180
    assert observed["S2"]["cells"]["truth_count"] >= 5000
    assert observed["S2"]["cells"]["false_negatives"] == 0
    assert observed["S3"]["controls"]["false_positives"] == 0
    assert observed["S4"]["repairs"]["exact_numeric_state"] == 60
    assert observed["S5"]["repairs"]["median_bytes_vs_dense"] <= 0.05
    assert observed["S5"]["repairs"]["dense_materializations"] == 0
    kills = {k["id"]: k["observed"] for k in gate["kill_criteria"]}
    assert kills["K1"]["repairs"]["missing_changed"] == 0
    assert kills["K2"]["repairs"]["categorical_changed"] == 0
    assert kills["K3"]["runtime"]["booster_fit_calls"] == 0


def test_tampered_pipelines_fail_s1(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "pipelines.json")
    data["rows"][0]["executed"] = False
    _write(tmp_path / "pipelines.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S1"]["passed"] is False
    assert crit["S1"]["observed"]["pipelines"]["executed"] == 179


def test_tampered_cells_fail_s2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "cells.json")
    data["rows"][0]["detected"] = False
    _write(tmp_path / "cells.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S2"]["passed"] is False
    assert crit["S2"]["observed"]["cells"]["false_negatives"] == 1


def test_two_control_false_alarms_fail_s3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "controls.json")
    data["rows"][0]["false_alarm"] = True
    data["rows"][1]["false_alarm"] = True
    _write(tmp_path / "controls.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S3"]["passed"] is False
    assert crit["S3"]["observed"]["controls"]["false_positives"] == 2


def test_tampered_repair_exact_fails_s4(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    data["rows"][0]["exact_numeric_state"] = False
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S4"]["observed"]["repairs"]["exact_numeric_state"] == 59


def test_tampered_high_cardinality_sparsity_fails_s5(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    for row in data["high_cardinality_rows"]:
        row["bytes_vs_dense"] = 0.25
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S5"]["passed"] is False
    assert crit["S5"]["observed"]["repairs"]["median_bytes_vs_dense"] == 0.25

    _copy_reports(tmp_path)
    data2 = _read(tmp_path / "repairs.json")
    data2["high_cardinality_rows"][0]["output_columns"] = 9_999
    _write(tmp_path / "repairs.json", data2)
    gate2 = module.build_gate()
    crit2 = {c["id"]: c for c in gate2["criteria"]}
    assert crit2["S5"]["passed"] is False


def test_missing_changed_triggers_k1(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    data["rows"][0]["missing_changed"] = 1
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K1"]["triggered"] is True
    assert kills["K1"]["observed"]["repairs"]["missing_changed"] == 1


def test_categorical_changed_triggers_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    data["rows"][0]["categorical_changed"] = True
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K2"]["triggered"] is True


def test_booster_fit_call_triggers_k3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "repairs.json")
    data["runtime"]["booster_fit_calls"] = 1
    _write(tmp_path / "repairs.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K3"]["triggered"] is True
    assert kills["K3"]["observed"]["runtime"]["booster_fit_calls"] == 1


def test_missing_reports_fail_closed(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not c["passed"] for c in gate["criteria"])
    assert all(k["triggered"] for k in gate["kill_criteria"])
