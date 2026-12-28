# Changelog

## [0.1.0] - 2026-12-28

Initial public release.

### Added

- Per-cell provenance auditor for fitted scikit-learn `ColumnTransformer` and
  compatible `Pipeline`/`ExplicitZeroStacker` preprocessing, comparing numeric
  branch expected outputs against real `xgboost.DMatrix.get_data()` CSR storage.
- Detection of legitimate numerical zeros lost as missing after density-driven
  sparse conversion, with pytest-friendly `assert_no_lost_zeros`.
- `ExplicitZeroStacker`: sklearn-compatible sparse-preserving repair that stores
  finite numeric zeros explicitly, keeps NaN/missing absent, preserves
  categorical sparse blocks, and avoids densifying high-cardinality outputs.
- `verify_repair`: DMatrix-based numeric/missing/categorical verification and
  sparse-vs-dense byte ratio reporting; tracks dense materializations.
- CLI `zeroerase audit|repair|version` with CSV input, optional `.npz` repaired
  CSR output, and `--fail-on-loss`.
- Pre-registered gate evidence: S1 180/180 pipelines, 0 errors; S2 6,588/6,588
  lost zeros detected (0 FN, 0 spurious); S3 0/80 clean-control false alarms
  (30 dense, 25 explicit sparse zeros, 25 missing-only); S4 60/60 exact numeric
  states (3,000 cells, 1,626 zeros, 245 NaNs); S5 20 high-cardinality datasets
  (10,002–10,003 cols), median ratio 0.000550, 0 dense materializations; K1–K3
  clear (0 missing changes, 0 categorical changes, 0 booster fits).
- 24 tests, docs/methodology, README, Makefile, CI with deterministic evidence
  regeneration and report diff verification.
