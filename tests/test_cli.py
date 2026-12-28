"""CLI tests for ZeroErase CSV audit/repair commands."""

from __future__ import annotations

import json
from pathlib import Path

from scipy import sparse

from zeroerase.cli import main as cli_main


def _write_csv(path: Path) -> None:
    lines = ["a,b,cat"]
    values = [
        ("0.0", "1.5", "c1"),
        ("2.0", "0.0", "c2"),
        ("0.0", "", "c3"),
        ("-1.5", "0.0", "c4"),
        ("3.0", "2.5", "c5"),
        ("0.0", "0.0", "c6"),
        ("1.0", "4.0", "c7"),
        ("0.0", "1.0", "c8"),
        ("2.0", "", "c9"),
        ("0.0", "3.0", "c10"),
        ("1.5", "0.0", "c11"),
        ("0.0", "2.0", "c12"),
        ("2.5", "1.0", "c13"),
        ("0.0", "0.0", "c14"),
        ("1.0", "2.0", "c15"),
        ("0.0", "3.0", "c16"),
    ]
    lines.extend(",".join(row) for row in values)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cli_version(capsys) -> None:
    assert cli_main(["version"]) == 0
    assert capsys.readouterr().out.strip() == "0.1.0"


def test_cli_audit_detects_lost_zeros_and_fail_flag(tmp_path: Path, capsys) -> None:
    csv_path = tmp_path / "data.csv"
    _write_csv(csv_path)
    args = [
        "audit",
        "--input",
        str(csv_path),
        "--numeric",
        "a,b",
        "--categorical",
        "cat",
        "--sparse-threshold",
        "0.4",
    ]
    assert cli_main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_format"] == "sparse"
    assert payload["lost_zero_count"] > 0
    assert payload["numeric_cells"] == 32
    assert cli_main([*args, "--fail-on-loss"]) == 1
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["lost_zero_count"] == payload["lost_zero_count"]


def test_cli_repair_verifies_and_saves_sparse_matrix(tmp_path: Path, capsys) -> None:
    csv_path = tmp_path / "data.csv"
    _write_csv(csv_path)
    out = tmp_path / "repaired.npz"
    rc = cli_main(
        [
            "repair",
            "--input",
            str(csv_path),
            "--numeric",
            "a,b",
            "--categorical",
            "cat",
            "--transform",
            "standard",
            "--sparse-threshold",
            "0.4",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exact_numeric_state"] is True
    assert payload["missing_changed"] == 0
    assert payload["categorical_changed"] is False
    assert payload["dense_materializations"] == 0
    assert out.is_file()
    matrix = sparse.load_npz(out)
    assert sparse.issparse(matrix)
    assert matrix.shape[0] == 16
    assert payload["saved_rows"] == 16
    assert payload["saved_columns"] == matrix.shape[1]


def test_cli_error_paths(tmp_path: Path, capsys) -> None:
    assert (
        cli_main(
            [
                "audit",
                "--input",
                str(tmp_path / "missing.csv"),
                "--numeric",
                "a",
            ]
        )
        == 2
    )
    assert "error" in capsys.readouterr().err
    csv_path = tmp_path / "small.csv"
    csv_path.write_text("a,b,cat\n0.0,1.0,x\n1.0,0.0,y\n", encoding="utf-8")
    assert (
        cli_main(
            [
                "audit",
                "--input",
                str(csv_path),
                "--numeric",
                "missing_col",
            ]
        )
        == 2
    )
    assert "not in CSV" in capsys.readouterr().err
