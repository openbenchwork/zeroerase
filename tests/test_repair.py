"""Tests for ExplicitZeroStacker and DMatrix.get_data() repair verification."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from helpers import make_ct, make_frame
from scipy import sparse
from sklearn.pipeline import Pipeline

from zeroerase.blocks import build_dmatrix_csr, lookup_csr
from zeroerase.repair import ExplicitZeroStacker
from zeroerase.verify import verify_repair

warnings.filterwarnings("ignore")


def test_repair_preserves_exact_numeric_state_and_categorical_sparse_block() -> None:
    frame = make_frame(13, 22, ("a", "b"), zero_prob=0.5, missing_prob=0.12)
    ct = make_ct(("a", "b"), transform="standard", sparse_threshold=0.4)
    ct.fit(frame)
    verified = verify_repair(ct, frame, ("a", "b"))
    assert verified["exact_numeric_state"] is True
    assert verified["numeric_mismatches"] == 0
    assert verified["zero_cells_expected"] > 0
    assert verified["zero_cells_present"] == verified["zero_cells_expected"]
    assert verified["missing_cells_expected"] > 0
    assert verified["missing_changed"] == 0
    assert verified["categorical_changed"] is False
    assert verified["output_is_sparse"] is True
    assert verified["dense_materializations"] == 0
    assert verified["sparse_nnz"] > 0

    repaired = ExplicitZeroStacker(ct, ("a", "b")).fit(frame).transform(frame)
    _dm, data_csr = build_dmatrix_csr(repaired)
    raw = frame[["a", "b"]].to_numpy(dtype=float)
    expected_block = ct.named_transformers_["num"].transform(frame[["a", "b"]])
    for r in range(frame.shape[0]):
        for j in range(2):
            expected = expected_block[r, j]
            stored, actual = lookup_csr(data_csr, r, j)
            if np.isnan(expected):
                assert not stored
            else:
                assert stored
                assert actual == pytest.approx(float(np.float32(expected)), abs=1e-6)
                if raw[r, j] == 0.0:
                    assert actual == 0.0


def test_repair_fit_transform_on_unfitted_ct_returns_sparse_pipeline() -> None:
    frame = make_frame(17, 20, ("a", "b"), zero_prob=0.55, missing_prob=0.1)
    ct = make_ct(("a", "b"), transform="maxabs", sparse_threshold=0.4)
    stacker = ExplicitZeroStacker(ct, ("a", "b"))
    transformed = stacker.fit_transform(frame)
    assert sparse.issparse(transformed)
    names = stacker.get_feature_names_out()
    assert len(names) == transformed.shape[1]
    pipe = Pipeline([("zero", ExplicitZeroStacker(ct, ("a", "b")))])
    pipe.fit(frame)
    assert pipe.transform(frame).shape == transformed.shape
    verified = verify_repair(ct, frame, ("a", "b"))
    assert verified["exact_numeric_state"] is True


def test_high_cardinality_ten_thousand_columns_stays_sparse() -> None:
    categories = [f"cat-{i:05d}" for i in range(10_000)]
    frame = make_frame(
        23,
        8,
        ("a", "b"),
        zero_prob=0.5,
        missing_prob=0.1,
        high_card_categories=categories,
    )
    ct = make_ct(("a", "b"), transform="robust", sparse_threshold=0.3, categories=[categories])
    ct.fit(frame)
    verified = verify_repair(ct, frame, ("a", "b"))
    assert verified["exact_numeric_state"] is True
    assert verified["output_columns"] == 10_002
    assert verified["output_columns"] >= 10_000
    assert verified["output_is_sparse"] is True
    assert verified["bytes_vs_dense"] <= 0.05
    assert verified["dense_materializations"] == 0
    assert verified["categorical_changed"] is False
    assert verified["missing_changed"] == 0


def test_wrong_missing_or_categorical_state_is_detected_by_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = make_frame(29, 16, ("a", "b"), zero_prob=0.5, missing_prob=0.2)
    ct = make_ct(("a", "b"), transform="passthrough", sparse_threshold=0.4)
    ct.fit(frame)
    good = verify_repair(ct, frame, ("a", "b"))
    assert good["exact_numeric_state"] is True

    # Simulate a repair that accidentally fills NaNs with zeros / changes output:
    original_transform = ExplicitZeroStacker.transform

    def bad_transform(self, X):  # noqa: ANN001
        result = original_transform(self, X).tolil()
        result[0, 0] = 999.0
        return result.tocsr()

    monkeypatch.setattr(ExplicitZeroStacker, "transform", bad_transform)
    bad = verify_repair(ct, frame, ("a", "b"))
    assert bad["exact_numeric_state"] is False
    assert bad["numeric_mismatches"] > 0 or bad["missing_changed"] > 0
