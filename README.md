# zeroerase

**Find the exact rows and features where ML preprocessing turns legitimate numerical zeros into missing values — then repair them with a sparse, metric-neutral transformer that keeps every zero explicit.**

XGBoost interprets absent sparse entries as missing. When scikit-learn's `ColumnTransformer` converts dense numeric columns with legitimate zeros plus sparse one-hot categorical columns into CSR, those zeros disappear. `zeroerase` traces every original numeric cell through a fitted preprocessing pipeline to a real `xgboost.DMatrix`, detects zeros lost as missing, and provides `ExplicitZeroStacker`: a sparse-preserving repair transformer that stores numeric zeros explicitly while leaving categorical sparse blocks untouched and preserving missing values.

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) were copied verbatim from `proposals/batch-11-codex.md` (§3 ZeroErase) before implementation. Checked-in reports come from real scikit-learn / SciPy / XGBoost executions and are evaluated by `experiments/check_gate.py`; `reports/gate.json` has `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | Exercise 180 real scikit-learn/SciPy/XGBoost pipelines with independently recorded cell provenance (`pipelines.executed == 180`) | **180/180** executed, **0** errors: 90 direct `ColumnTransformer` + 90 `Pipeline([("ct", ct)])`; 5 zero-preserving numeric transforms × 3 data profiles × 3 sparse thresholds × 4 replicates; all 180 produced sparse CSR outputs; **11,520** numeric cells traced; all 180 affected. |
| S2 | Recover every deliberately lost numerical zero across `>=5,000` labelled cell transitions (`cells.truth_count >= 5000`, `cells.false_negatives == 0`) | Independent oracle vs DMatrix found **6,588** lost-zero transitions; detector recovered **6,588/6,588** (`false_negatives = 0`, `spurious_flags = 0`). |
| S3 | `<=1` false alarm across 80 clean pipelines including explicit sparse zeros and intentional missing values | **80/80** executed, **0** errors, **0** false positives (`0.0%`): 30 dense-output controls, 25 explicit-sparse-zero controls, 25 intentional-missing-only controls. |
| S4 | Repair 60 affected pipelines and verify numerical states using `DMatrix.get_data()` (`repairs.exact_numeric_state == 60`) | **60/60** exact numeric states across **3,000** numeric cells: **1,626/1,626** expected zeros present as explicit zeros, **245** expected-missing cells stayed absent, 0 numerical mismatches. |
| S5 | Preserve sparsity on 20 high-cardinality datasets each with `>=10,000` output columns; `median_bytes_vs_dense <= 0.05` and `dense_materializations == 0` | **20/20** datasets (**10,002–10,003** output columns; 6–10 rows): median sparse/dense byte ratio **0.000550** (0.055%; max 0.000655), **0** dense materializations, `20/20` exact numeric states, **217/217** explicit zeros, **27** missing cells preserved. |
| Kill K1 | Any repair changes a legitimate missing observation into an observed zero (`repairs.missing_changed == 0`) | **0** missing changes across all 80 repair/high-card rows. |
| Kill K2 | Any repair alters a categorical feature's original sparse representation (`repairs.categorical_changed == 0`) | **0** altered categorical blocks; CSR `data`, `indices`, and `indptr` arrays identical to the original pipeline output (1,200 categorical output columns across 60 repairs + high-card blocks). |
| Kill K3 | Requires fitting an XGBoost model to demonstrate result (`runtime.booster_fit_calls == 0`) | **0** booster fit calls; `xgboost.train`, `Booster.update`, and XGB model `fit` methods were instrumented during repair verification. No model is ever trained. |

Pinned environment: Python **3.12.13**, CPU-only; `scikit-learn 1.10.0`, `scipy 1.18.1`, `numpy 2.5.5`, `pandas 3.1.2`, `xgboost-cpu 3.0.5`. Synthetic data only; no model weights, paid APIs, external services, or public listeners.

## Install

```bash
uv sync --locked --extra dev
```

Requires Python `>=3.12,<3.13` and [uv](https://docs.astral.sh/uv/).

## CLI

```bash
uv run zeroerase version
uv run zeroerase audit \
  --input data.csv --numeric a,b --categorical cat \
  --transform standard --sparse-threshold 0.4 --fail-on-loss
uv run zeroerase repair \
  --input data.csv --numeric a,b --categorical cat \
  --transform standard --sparse-threshold 0.4 --out repaired.npz
```

`audit` fits a standard `ColumnTransformer` (`--transform` choices: `passthrough`, `standard`, `maxabs`, `robust`, `scale2` — all zero-preserving), runs the real pipeline + `DMatrix`, and prints JSON with `lost_zero_count`, `zero_cells`, `missing_cells`, output format/shape, and lost cell coordinates. `--fail-on-loss` exits 1 when any lost zeros are found. `repair` fits, applies `ExplicitZeroStacker`, verifies numeric/missing/categorical state via `DMatrix.get_data()`, optionally saves the repaired CSR matrix with `scipy.sparse.save_npz(--out)`, and exits 0 only if verification passes.

## Python API

```python
from zeroerase.audit import audit_pipeline, assert_no_lost_zeros, lost_zero_keys
from zeroerase.repair import ExplicitZeroStacker
from zeroerase.verify import verify_repair

# ct is a fitted sklearn ColumnTransformer with zero-preserving numeric branch(es)
report = audit_pipeline(ct, frame, ["n0", "n1"])
print(report["lost_zero_count"], report["lost_zero_cells"][:3])

# pytest-friendly assertion (raises AssertionError with sample lost cells)
assert_no_lost_zeros(ct, frame, ["n0", "n1"])

# Sparse-preserving repair transformer
repaired = ExplicitZeroStacker(ct, ["n0", "n1"]).fit(frame).transform(frame)
verified = verify_repair(ct, frame, ["n0", "n1"])
print(verified["exact_numeric_state"], verified["missing_changed"],
      verified["categorical_changed"], verified["bytes_vs_dense"])

# After repair, the audit sees no lost zeros:
assert_no_lost_zeros(ExplicitZeroStacker(ct, ["n0", "n1"]).fit(frame), frame, ["n0", "n1"])
```

Modules:

- `columns.py` — column resolution/selection and small numeric block helpers.
- `blocks.py` — fitted `ColumnTransformer` branch walking, real `DMatrix` construction, CSR coordinate lookup.
- `audit.py` — per-cell provenance (`zero`/`missing`/`nonzero` → observed state) and lost-zero detection; supports `ColumnTransformer`, compatible `Pipeline`, and `ExplicitZeroStacker` pipelines.
- `repair.py` — sklearn-compatible `ExplicitZeroStacker`: converts numeric branch outputs to CSR with finite zeros stored explicitly, drops NaN/Inf as missing, preserves non-numeric sparse blocks, and never materializes the full stacked matrix densely.
- `verify.py` — `verify_repair`: checks every numeric cell against `DMatrix.get_data()`, verifies missing stays absent and categorical CSR arrays match, computes sparse/dense byte ratio and dense-materialization count.
- `cli.py` — `zeroerase audit|repair|version`.

## How the failure and repair work

With dense numeric columns containing legitimate zeros and a high-cardinality categorical column, `ColumnTransformer([("num", ..., numeric), ("cat", OneHotEncoder(sparse_output=True), cat)])` often sets `sparse_output_=True`. During `_hstack`, numeric dense arrays are converted to sparse; zeros are omitted. `DMatrix(pipeline_output).get_data()` then has no entries for those numeric zeros — indistinguishable from original NaNs. `zeroerase` compares each numeric branch's expected output (via the fitted numeric transformer) with coordinates stored in `DMatrix.get_data()`; a finite original zero whose expected output is zero and whose coordinate is absent is a lost zero.

`ExplicitZeroStacker` fixes this without densifying categorical data:

1. Numeric branches are transformed separately (small dense block), and every finite value — including `0.0` — is inserted explicitly into CSR (`np.nonzero(np.isfinite(arr))`, no `eliminate_zeros()`); NaN/Inf stay absent.
2. Non-numeric branches (e.g., sparse `OneHotEncoder`) are preserved as CSR copies without changing stored positions/values.
3. Blocks are horizontally stacked in the original fitted order. Column count/order and feature names match the original `ColumnTransformer`.

For high-cardinality datasets (10,000+ OHE columns), the categorical block is never densified; only the tiny numeric block is touched, so memory remains sparse.

## Key findings (pinned snapshot)

- **All 180 sparse pipelines lost legitimate zeros**: every one of 11,520 traced numeric cells had `6,588` labels where an original finite zero was absent from `DMatrix.get_data()`; audit recovered all 6,588 with zero false negatives and zero spurious flags. Half the pipelines were plain `ColumnTransformer`s and half were sklearn `Pipeline` wrappers.
- **Zero false alarms on clean pipelines**: dense output (`sparse_threshold=0.0`) preserves zeros through `DMatrix`; explicit-zero sparse repair outputs preserve stored zeros; NaN-only missing data is absent by design — 0/80 alarms across all three control groups.
- **Exact repair verified through real DMatrix state**: 60/60 repairs contained all 1,626 legitimate zeros as explicit stored zeros with correct transformed values, kept 245 NaNs absent, matched original numeric values to float32 tolerance, and left every categorical CSR block byte-for-byte at the same coordinates/values.
- **High-cardinality sparsity**: 20 datasets with 10,002–10,003 output columns used a median **0.055%** of dense bytes (`0.000550` ratio), with zero full-output dense materializations and zero booster fits.
- **Kill checks clear**: no missing-to-zero change, no categorical sparse representation change, no XGBoost fitting.

## Prior art, scope and limitations

- **Prior art:** [XGBoost FAQ](https://xgboost.readthedocs.io/en/stable/faq.html) explains sparse missing-value semantics; issues [#2630](https://github.com/dmlc/xgboost/issues/2630) and [#6580](https://github.com/dmlc/xgboost/issues/6580) document dense-vs-sparse differences; [scikit-learn ColumnTransformer docs](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html) document density-dependent output; [Openscoring's investigation](https://openscoring.io/blog/2022/04/12/onehot_encoding_sklearn_xgboost_pipeline/) explains the encoding problem. Bounded search found no automated per-cell provenance auditor plus selective explicit-zero stacking transformer; this is bounded novelty, not maintainer-confirmed, and no upstream issues/PRs were filed.
- **Numeric transformer scope:** auditing assumes 1:1 numeric column mapping (passthrough, `StandardScaler(with_mean=False)`, `MaxAbsScaler`, `RobustScaler(with_centering=False)`, element-wise `FunctionTransformer`). Transformers that change numeric width are rejected with `UnsupportedPipelineError`; gate positive transforms are all zero-preserving (zero maps to zero).
- **Pipeline shape scope:** supports a fitted `ColumnTransformer`, a sklearn `Pipeline` ending in a `ColumnTransformer` with identity/passthrough preceding steps, and `ExplicitZeroStacker` (direct or single-step `Pipeline`). Arbitrary preprocessing before a `ColumnTransformer` is not traced automatically.
- **Input scope:** gate inputs are dense pandas DataFrames with 16-dimensional synthetic numeric data patterns and high-cardinality categorical strings; no real datasets/model training/booster fitting, no GPU, no sparse numeric input auditing in this release.
- **Verification scope:** repair checks `DMatrix(repaired).get_data()` and categorical CSR structure; it does not prove downstream model accuracy or train an XGBoost booster (gate explicitly requires 0 booster fit calls).
- **Pinned versions:** results depend on scikit-learn 1.10.0 density selection, SciPy 1.18.1 sparse behavior, pandas 3.1.2 and XGBoost 3.0.5 `DMatrix.get_data()` returning CSR; other versions may behave differently.

## Development and evidence

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q                      # 24 tests
uv run python experiments/check_gate.py --check
uv build

# Regenerate full evidence (fast, offline CPU):
uv run python experiments/run_pipelines.py  # pipelines.json + cells.json (S1/S2)
uv run python experiments/run_controls.py   # controls.json (S3)
uv run python experiments/run_repairs.py    # repairs.json (S4/S5 + kills)
uv run python experiments/check_gate.py     # gate.json
uv run python experiments/check_gate.py --check
# or: make gate
```

Reports are path/timestamp-free JSON and regenerate byte-identically; CI reruns every experiment, enforces `git diff --exit-code -- reports/`, checks gate freshness, runs tests, and builds.

Repository layout:

```text
src/zeroerase/
  columns.py    column resolution and small-block helpers
  blocks.py     ColumnTransformer branch walking, DMatrix CSR, lookup
  audit.py      per-cell provenance and lost-zero detection
  repair.py     ExplicitZeroStacker sparse-preserving transformer
  verify.py     DMatrix.get_data() repair verification and byte ratios
  cli.py        `zeroerase audit|repair|version`
experiments/
  common.py, run_pipelines.py, run_controls.py, run_repairs.py, check_gate.py
reports/
  pipelines.json, cells.json, controls.json, repairs.json, gate.json
tests/
  helpers.py, test_audit.py, test_repair.py, test_cli.py, test_gate.py
docs/methodology.md
GATE.md, Makefile
```

## License

Apache-2.0. See [LICENSE](LICENSE).
