# AGENTS.md — zeroerase

## Project

Detect numerical zeros turned into missing values by sparse scikit-learn
preprocessing, and repair them with an explicit-zero sparse transformer verified
through real `xgboost.DMatrix.get_data()`. Public repo `openbenchwork/zeroerase`
(Apache-2.0), Python 3.12.13.

## Rules

- Work only in this repo. CPU-only, synthetic data only; no model weights, paid
  APIs, secrets, or public listeners. Never fit an XGBoost booster for repair
  verification (`runtime.booster_fit_calls` must stay 0).
- Pre-registered gate is `GATE.md` (copied verbatim from batch-11-codex #3).
  Never weaken S1–S5/K1–K3. Reports must come from real runs of
  `experiments/*.py`; `check_gate.py` recomputes from rows and fails closed.
- Repair must keep finite numeric zeros explicit in CSR, omit NaN/Inf, preserve
  non-numeric sparse blocks (categorical CSR arrays unchanged), and never
  densify the full stacked output. Keep reports path/timestamp-free and
  deterministic (CI runs all experiments and `git diff --exit-code -- reports/`).
- Audit requires 1:1 numeric branches; reject unsupported shapes rather than
  mis-mapping. Live reports/tests exercise real sklearn/scipy/xgboost packages.

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q                          # 24 tests
uv run python experiments/check_gate.py --check
uv build
make gate                                 # regenerate evidence + gate
```

## Snapshot

S1 180/180 pipelines, 0 errors (90 CT + 90 Pipeline; 5 transforms × 3 profiles ×
3 thresholds × 4); 11,520 numeric cells. S2 6,588/6,588 lost zero transitions
detected, 0 FN, 0 spurious. S3 80/80 controls (30 dense, 25 explicit sparse
zeros, 25 missing-only), 0 FP. S4 60/60 exact repairs across 3,000 cells;
1,626/1,626 zeros present, 245 NaNs absent. S5 20/20 high-card datasets
(10,002–10,003 cols), median bytes/dense 0.000550, 0 dense materializations.
K1–K3 clear (missing_changed 0, categorical_changed 0, booster_fit_calls 0).
CI main/tag run IDs tracked in workspace ledger after release.
