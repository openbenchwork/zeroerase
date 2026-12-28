# Methodology

## Question

Which rows and numerical features in a fitted scikit-learn preprocessing pipeline lose legitimate observed zeros when the output becomes sparse, and can those zeros be preserved (while keeping missing NaNs missing and categorical sparse blocks unchanged) without densifying high-cardinality outputs?

`GATE.md` was copied verbatim from `proposals/batch-11-codex.md` §3 ZeroErase before implementation and was not weakened.

## Pinned environment

- Python 3.12.13, CPU-only, no model fitting/weights/paid APIs.
- `scikit-learn 1.10.0`, `scipy 1.18.1`, `numpy 2.5.5`, `pandas 3.1.2`, `xgboost-cpu 3.0.5`; dev `pytest`, `ruff`.
- Real execution paths: fitted `sklearn.compose.ColumnTransformer` (+ `Pipeline` wrappers), `OneHotEncoder(sparse_output=True)`, zero-preserving numeric transformers (`passthrough`, `StandardScaler(with_mean=False)`, `MaxAbsScaler`, `RobustScaler(with_centering=False)`, element-wise `FunctionTransformer(x*2)`), SciPy CSR, and `xgboost.DMatrix(...).get_data()` returning a SciPy CSR matrix.

## Provenance model and auditor (`audit.py`, `blocks.py`)

- Input `X` is a dense pandas DataFrame; `numeric_columns` identifies the numeric inputs (auto-inferred if omitted).
- Fitted `ColumnTransformer.transformers_` branches are walked in output order. Each branch's input columns are selected positionally and its fitted transformer is applied to produce the output block; widths accumulate into global output column offsets.
- Numeric branches must map 1:1 input column → output column (`n_out == n_input_columns`; otherwise `UnsupportedPipelineError`, never silently mis-mapped). Applying the fitted numeric branch to the numeric subset yields expected output values for every numeric cell.
- The actual full pipeline is transformed (`ColumnTransformer.transform`, `Pipeline.transform`, or `ExplicitZeroStacker.transform`), then a real `xgboost.DMatrix` is built and `get_data()` is read as CSR. Stored coordinates are looked up by sorted indices in each CSR row.
- For every numeric input cell `(row, input_col)`:
  - input state: `missing` (NaN), `zero` (finite == 0.0), `nonzero`;
  - expected output state from the numeric branch: `missing` / `zero` / `nonzero`;
  - observed state in `DMatrix.get_data()`: `missing` (absent), `observed_zero` (stored 0.0), `observed_nonzero`;
  - `lost_zero` iff input state is `zero`, expected output state is `zero`, and observed state is `missing`.
- Reported per-pipeline: output type/format/shape, numeric cell counts, zero/missing counts, lost-zero coordinates, value mismatches.
- Supported pipeline shapes for auditing: direct `ColumnTransformer`; `Pipeline` ending in `ColumnTransformer` with only identity/`passthrough` preceding steps; `ExplicitZeroStacker` directly or as a single-step `Pipeline`; both fitted with real sklearn APIs.

## Repair transformer (`repair.py`)

`ExplicitZeroStacker(column_transformer, numeric_columns)` is an sklearn-compatible transformer (works standalone and inside `Pipeline`; `fit` uses an already-fitted ColumnTransformer or fits an unfitted one; `fit_transform` returns the repaired CSR matrix):

1. For each numbered branch in fitted order:
   - numeric branch output → small dense array; verify width equals number of input numeric columns. Build CSR from `np.nonzero(np.isfinite(arr))` so every finite cell **including 0.0** is explicitly stored and NaN/Inf are omitted. No `eliminate_zeros()`.
   - non-numeric branch (e.g., sparse `OneHotEncoder`) → preserve as CSR copy (`tocsr(copy=True)`); if dense, convert with `csr_matrix` (not applicable to sparse OHE gate cases).
2. `scipy.sparse.hstack(blocks, format="csr")`; explicit zeros are retained in the result (verified).
3. Only narrow numeric blocks are densified; wide non-numeric blocks stay sparse. `dense_materializations_` increments only if a branch block wider than 64 columns is converted to dense; gate repairs produce 0.

## Verification (`verify.py`)

`verify_repair(ct, X, numeric_columns)` fits/wraps the repair transformer, produces the repaired CSR output, builds `DMatrix(repaired).get_data()`, and checks every numeric cell against the expected fitted numeric branch output:

- Expected finite value (including exact zero) → coordinate must exist in `DMatrix.get_data()` and match `np.float32(expected)` within `1e-6` absolute tolerance; zeros must be stored as 0.0.
- Expected NaN/missing → coordinate must be absent (`missing_changed` counts violations).
- `exact_numeric_state` = no numeric mismatches and missing_changed == 0.
- Categorical block: slice original `ColumnTransformer` output and repaired output at non-numeric output columns; compare CSR `shape`, `indptr`, `indices`, `data` exactly; any difference sets `categorical_changed = true`.
- Sparsity: `sparse_bytes = data.nbytes + indices.nbytes + indptr.nbytes`; `dense_bytes = rows * cols * data.dtype.itemsize`; `bytes_vs_dense` ratio; report stored zeros and nnz.

## Experiments

### S1/S2 — `experiments/run_pipelines.py` → `reports/pipelines.json`, `cells.json`

- Matrix: 5 transforms (`passthrough`, `standard`, `maxabs`, `robust`, `scale2`) × 3 data profiles (`rows=24,nnum=2,zero_prob=.60,missing=.05`; `rows=30,nnum=2,.55/.06`; `rows=28,nnum=3,.55/.06`) × 3 `sparse_threshold` (0.25, 0.4, 0.6) × 4 replicates = **180** pipelines.
- Explicit category values are unique per row, guaranteeing sparse output (`ColumnTransformer` density below every threshold); 90 cases use direct `ColumnTransformer`, 90 use `Pipeline([("ct", ct)])`.
- Data generation: `np.random.default_rng(seed)`; per numeric feature/cell, missing (NaN), legitimate zero, or nonzero magnitude ≥0.2; deterministic categorical values.
- Independent cell provenance oracle: raw numeric dataframe zeros `(row, numeric_col_index)` are recorded beforehand. Because numeric branch is first and transforms are zero-preserving, expected output column is the numeric column index. The actual pipeline output is converted to `DMatrix.get_data()` CSR; any recorded zero coordinate absent from `DMatrix` is a truth lost zero. This oracle does not call audit internals.
- Detection: `audit_pipeline` lost keys are compared with oracle set; `false_negatives = truth - detected`; `spurious = detected - truth`. Each truth lost zero becomes a row in `cells.json` with `detected` boolean. Gate recomputes `pipelines.executed`/errors from pipeline rows and `cells.truth_count`/`false_negatives` from cell rows.
- Observed: 180/180 executed, 0 errors, all 180 affected; 11,520 numeric cells; truth 6,588, detected 6,588, false negatives 0, spurious 0.

### S3 — `experiments/run_controls.py` → `reports/controls.json`

80 clean pipelines, 0 alarms required (gate allows ≤1):

- 30 dense-output controls: `sparse_threshold=0.0`, zeros + NaNs; `ColumnTransformer` returns dense ndarray; DMatrix stores all finite entries incl zeros → no lost zeros.
- 25 explicit-sparse-zero controls: sparse `ColumnTransformer` wrapped in fitted `ExplicitZeroStacker` pipeline; actual output CSR stores zeros explicitly → audit finds none.
- 25 intentional-missing controls: only NaNs/nonzeros (no legitimate zeros), sparse output; NaNs are absent by design; no zero cell to flag.
- Observed 80/80 executed, 0 errors, 0 false alarms in all groups.

### S4/S5 + kill checks — `experiments/run_repairs.py` → `reports/repairs.json`

- 60 repair cases: transformations cycling all 5, rows 16/20/24, numeric cols 2/3, seeds `300000+i*17+5`, dense zeros + 8% NaNs + high-card OHE; each fit real CT, audit before repair (all lost zeros), then `verify_repair`.
- 20 high-cardinality cases: seeds `400000+i*31+7`, rows 6–10, numeric 2–3, explicit `OneHotEncoder(categories=[10000 unique strings])`, so output columns = 10,002–10,003; same audit-before + verify-repair; byte ratio from repaired CSR vs hypothetical dense bytes.
- Instrumentation wraps `xgboost.train`, `Booster.update`, and `XGBModel`/`XGBClassifier`/`XGBRegressor`/`XGBRanker.fit` during the entire repair verification phase; any call increments `runtime.booster_fit_calls`. No call occurs (0).
- Observed: 60/60 exact numeric state (3,000 cells; 1,626 zeros present; 245 NaNs absent; 0 mismatches); 20/20 high-card exact; min output columns 10,002; median ratio 0.000550 (max 0.000655); dense materializations 0; missing_changed 0; categorical_changed 0; booster_fit_calls 0.

### Gate checker — `experiments/check_gate.py`

Recomputes every criterion threshold and kill from checked-in report rows, not just summary fields: executes all 180 rows, counts oracle labelled rows and false negatives, counts control false alarms, counts 60 exact repair rows, evaluates 20 high-card rows/column widths/median ratio/dense materializations, and sums missing/categorical/booster counts across all 80 repair rows. Writes `reports/gate.json` with observed/passed per criterion, kill triggered statuses, gate flags, and evidence SHA-256 hashes; `--check` fails if missing, stale, or not passed. Missing/tampered reports fail closed; tests tamper each report and kill field independently.

## Determinism and limitations

- All data seeds, sklearn fits, sparse operations, and report ordering (sorted JSON) are deterministic; no timestamps/absolute paths in reports. Two full local regenerations produce byte-identical reports.
- Only 1:1 numeric branches and zero-preserving numeric transforms are audited; width-changing or non-zero-preserving numeric transforms are rejected/outside gate scope.
- If upstream pipeline already imputes missing values to a finite value, that value is treated as expected transformed output; repair does not undo upstream imputation. Gate repair cases preserve NaNs.
- Verification checks storage/numeric state and categorical CSR representation, not downstream model accuracy; no XGBoost training is performed.
- Synthetic dense numeric inputs and explicit 10k category vocabularies; no real dataset or GPU benchmarking.
