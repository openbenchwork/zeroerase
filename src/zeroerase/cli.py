"""Command-line interface for ZeroErase."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from . import __version__
from .audit import audit_pipeline
from .columns import UnsupportedPipelineError
from .repair import ExplicitZeroStacker
from .verify import verify_repair


def _scale2(X: Any) -> Any:
    return X * 2.0


def _numeric_transformer(kind: str) -> Any:
    if kind == "passthrough":
        return "passthrough"
    if kind == "standard":
        return StandardScaler(with_mean=False)
    if kind == "maxabs":
        return MaxAbsScaler()
    if kind == "robust":
        return RobustScaler(with_centering=False)
    if kind == "scale2":
        return FunctionTransformer(_scale2)
    raise ValueError(f"unknown numeric transform: {kind!r}")


def build_column_transformer(
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    transform: str = "passthrough",
    sparse_threshold: float = 0.3,
    categorical_categories: list[list[Any]] | None = None,
) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        transformers.append(("num", _numeric_transformer(transform), numeric_columns))
    if categorical_columns:
        ohe_kwargs: dict[str, Any] = {
            "handle_unknown": "ignore",
            "sparse_output": True,
        }
        if categorical_categories is not None:
            ohe_kwargs["categories"] = categorical_categories
        transformers.append(
            ("cat", OneHotEncoder(**ohe_kwargs), categorical_columns)
        )
    if not transformers:
        raise ValueError("at least one numeric or categorical column is required")
    return ColumnTransformer(transformers, sparse_threshold=sparse_threshold)


def _parse_columns(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"input CSV not found: {path}")
    return pd.read_csv(p)


def _cmd_version(_args: argparse.Namespace) -> int:
    print(__version__)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        frame = _load_csv(args.input)
        numeric = _parse_columns(args.numeric)
        categorical = _parse_columns(args.categorical)
        missing = [c for c in numeric + categorical if c not in frame.columns]
        if missing:
            raise ValueError(f"columns not in CSV: {missing}")
        ct = build_column_transformer(
            numeric,
            categorical,
            transform=args.transform,
            sparse_threshold=args.sparse_threshold,
        )
        ct.fit(frame)
        report = audit_pipeline(ct, frame, numeric, pipeline_id="cli")
    except (OSError, ValueError, UnsupportedPipelineError) as exc:
        print(f"zeroerase audit: error: {exc}", file=sys.stderr)
        return 2
    payload = {k: v for k, v in report.items() if k != "provenance"}
    payload["lost_zero_cells"] = report["lost_zero_cells"][:100]
    payload["lost_zero_cells_truncated"] = max(0, len(report["lost_zero_cells"]) - 100)
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    if args.fail_on_loss and report["lost_zero_count"] > 0:
        return 1
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    try:
        frame = _load_csv(args.input)
        numeric = _parse_columns(args.numeric)
        categorical = _parse_columns(args.categorical)
        missing = [c for c in numeric + categorical if c not in frame.columns]
        if missing:
            raise ValueError(f"columns not in CSV: {missing}")
        ct = build_column_transformer(
            numeric,
            categorical,
            transform=args.transform,
            sparse_threshold=args.sparse_threshold,
        )
        ct.fit(frame)
        verified = verify_repair(ct, frame, numeric)
        if args.out:
            repair = ExplicitZeroStacker(ct, numeric).fit(frame)
            matrix = repair.transform(frame)
            from scipy import sparse

            sparse.save_npz(args.out, matrix)
            verified["saved_matrix"] = args.out
            verified["saved_rows"] = int(matrix.shape[0])
            verified["saved_columns"] = int(matrix.shape[1])
    except (OSError, ValueError, UnsupportedPipelineError) as exc:
        print(f"zeroerase repair: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(verified, indent=2, sort_keys=True, default=str))
    ok = bool(
        verified["exact_numeric_state"]
        and verified["missing_changed"] == 0
        and not verified["categorical_changed"]
    )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zeroerase",
        description=(
            "Audit scikit-learn preprocessing for numerical zeros turned into "
            "missing values by sparse conversion, and emit a sparse-preserving repair."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_version = sub.add_parser("version", help="print package version")
    p_version.set_defaults(func=_cmd_version)

    for name, func, help_text in [
        (
            "audit",
            _cmd_audit,
            "fit a standard ColumnTransformer and report numerical zeros lost",
        ),
        (
            "repair",
            _cmd_repair,
            "fit, repair and verify a standard ColumnTransformer on CSV input",
        ),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--input", required=True, help="CSV file")
        p.add_argument("--numeric", required=True, help="comma-separated numeric columns")
        p.add_argument("--categorical", default="", help="comma-separated categorical columns")
        p.add_argument(
            "--transform",
            default="passthrough",
            choices=["passthrough", "standard", "maxabs", "robust", "scale2"],
            help="numeric transformer (all choices preserve zero => zero)",
        )
        p.add_argument("--sparse-threshold", type=float, default=0.3)
        if name == "audit":
            p.add_argument("--fail-on-loss", action="store_true")
        else:
            p.add_argument("--out", help="optional .npz path for repaired CSR matrix")
        p.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError, UnsupportedPipelineError) as exc:
        print(f"zeroerase: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
