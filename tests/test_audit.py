"""Tests for the ZeroErase provenance auditor."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from helpers import make_ct, make_frame
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from zeroerase.audit import (
    assert_no_lost_zeros,
    audit_pipeline,
    lost_zero_keys,
)
from zeroerase.columns import UnsupportedPipelineError
from zeroerase.repair import ExplicitZeroStacker

warnings.filterwarnings("ignore")


def test_sparse_column_transformer_loses_zeros_and_audit_finds_all() -> None:
    frame = make_frame(3, 20, ("a", "b"), zero_prob=0.5, missing_prob=0.1)
    ct = make_ct(("a", "b"), transform="passthrough", sparse_threshold=0.4)
    ct.fit(frame)
    output = ct.transform(frame)
    assert sparse.issparse(output)
    report = audit_pipeline(ct, frame, ("a", "b"), pipeline_id="unit-sparse")
    assert report["output_format"] == "sparse"
    assert report["numeric_cells"] == 40
    assert report["lost_zero_count"] > 0
    raw = frame[["a", "b"]].to_numpy(dtype=float)
    expected_lost = {
        (r, c)
        for r in range(raw.shape[0])
        for c in range(raw.shape[1])
        if np.isfinite(raw[r, c]) and raw[r, c] == 0.0
    }
    assert lost_zero_keys(report) == expected_lost
    missing = sum(1 for r in range(raw.shape[0]) for c in range(raw.shape[1]) if np.isnan(raw[r, c]))
    assert report["missing_cells"] == missing
    assert all(
        not cell["lost_zero"]
        for cell in report["provenance"]
        if cell["input_state"] == "missing"
    )
    with pytest.raises(AssertionError, match="lost"):
        assert_no_lost_zeros(ct, frame, ("a", "b"))


def test_dense_output_and_repair_wrapper_have_no_lost_zeros() -> None:
    frame = make_frame(5, 20, ("a", "b"), zero_prob=0.5, missing_prob=0.1)
    dense_ct = make_ct(("a", "b"), transform="passthrough", sparse_threshold=0.0)
    dense_ct.fit(frame)
    dense_report = audit_pipeline(dense_ct, frame, ("a", "b"))
    assert dense_report["output_format"] == "dense"
    assert dense_report["zero_cells"] > 0
    assert dense_report["lost_zero_count"] == 0
    assert assert_no_lost_zeros(dense_ct, frame, ("a", "b")) == dense_report

    sparse_ct = make_ct(("a", "b"), transform="standard", sparse_threshold=0.4)
    sparse_ct.fit(frame)
    wrapper = ExplicitZeroStacker(sparse_ct, ("a", "b"))
    direct = audit_pipeline(wrapper, frame, ("a", "b"))
    assert direct["output_format"] == "sparse"
    assert direct["lost_zero_count"] == 0
    assert direct["pipeline_mode"] == "explicit_zero_stacker"

    pipe = Pipeline([("zero", wrapper)])
    pipe.fit(frame)
    piped = audit_pipeline(pipe, frame, ("a", "b"))
    assert piped["lost_zero_count"] == 0
    assert piped["pipeline_mode"] == "explicit_zero_pipeline"
    assert piped["value_mismatches"] == 0


def test_pipeline_with_column_transformer_audits_and_identity_step() -> None:
    frame = make_frame(7, 18, ("a", "b"), zero_prob=0.55, missing_prob=0.05)
    ct = make_ct(("a", "b"), transform="maxabs", sparse_threshold=0.4)
    pipe = Pipeline([("ct", ct)])
    pipe.fit(frame)
    report = audit_pipeline(pipe, frame, ("a", "b"))
    assert report["pipeline_mode"] == "pipeline_column_transformer"
    assert report["lost_zero_count"] > 0
    assert report["value_mismatches"] == report["lost_zero_count"]

    identity_pipe = Pipeline(
        [("identity", FunctionTransformer()), ("ct", make_ct(("a", "b"), transform="scale2"))]
    )
    identity_pipe.fit(frame)
    report2 = audit_pipeline(identity_pipe, frame, ("a", "b"))
    assert report2["lost_zero_count"] > 0


def test_nan_missing_only_control_is_clean() -> None:
    frame = make_frame(9, 18, ("a", "b"), allow_zeros=False, missing_prob=0.3)
    ct = make_ct(("a", "b"), transform="robust", sparse_threshold=0.4)
    ct.fit(frame)
    report = audit_pipeline(ct, frame, ("a", "b"))
    assert report["zero_cells"] == 0
    assert report["missing_cells"] > 0
    assert report["lost_zero_count"] == 0
    assert audit_pipeline(ct, frame, ("a", "b"))["output_format"] == "sparse"


def test_audit_rejects_unsupported_pipeline_and_non_1to1_numeric() -> None:
    frame = make_frame(11, 16, ("a", "b"), zero_prob=0.5, missing_prob=0.05)
    with pytest.raises(UnsupportedPipelineError):
        audit_pipeline(StandardScaler(), frame, ["a", "b"])
    # A transformer that changes numeric width is not silently mis-mapped.
    from sklearn.preprocessing import OneHotEncoder

    bad_ct = make_ct(("a",), transform="passthrough", sparse_threshold=0.4)
    bad_ct.transformers = [
        ("num", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ["a"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), ["cat"]),
    ]
    bad_ct.fit(frame)
    with pytest.raises(UnsupportedPipelineError):
        audit_pipeline(bad_ct, frame, ["a"])
