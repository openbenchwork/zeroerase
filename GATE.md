# ZeroErase — Pre-registered Gate

Copied verbatim from `/home/moy/workspaces/proposals/batch-11-codex.md`
(section `# 3. ZeroErase`) before implementation. Thresholds are not weakened.

# 3. ZeroErase

**Find the exact rows and features where an ML preprocessing pipeline turns legitimate numerical zeros into missing observations, then generate a verified representation-preserving repair.**

**AI/ML-related:** Yes — classical ML, tabular inference and feature pipelines.

### Problem and impact

XGBoost tree boosters interpret absent sparse entries as missing observations. A physical zero in a dense feature matrix can therefore acquire different semantics when converted into a sparse representation.

Scikit-learn's `ColumnTransformer` can change its output representation according to the combined density of transformed features.

A business feature such as zero previous purchases can consequently become indistinguishable from unavailable purchase history.

This matters to fraud detection, ranking, credit modelling, forecasting and other production tabular ML systems. The affected population includes teams combining numerical features with high-cardinality categorical or text features.

### Closest prior art and gap

- [XGBoost FAQ](https://xgboost.readthedocs.io/en/stable/faq.html) documents the difference between sparse and dense inputs.
- [XGBoost issue #2630](https://github.com/dmlc/xgboost/issues/2630) reports differing results between matrix representations.
- [XGBoost issue #6580](https://github.com/dmlc/xgboost/issues/6580) discusses missing-versus-zero semantics.
- [Scikit-learn ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html?highlight=columntransformer) documents its density-dependent output.
- [Openscoring's detailed XGBoost encoding investigation](https://openscoring.io/blog/2022/04/12/onehot_encoding_sklearn_xgboost_pipeline/) already explains the encoding problem and possible approaches.
- [XGBoost's DMatrix API](https://xgboost.readthedocs.io/en/stable/python/python_api.html) exposes the ingested representation for inspection.

The new contribution would be automated, per-feature provenance through a real preprocessing pipeline, detection of density-dependent representation transitions, and selective preservation of numerical zeros without densifying a large categorical block.

The user should see precisely which observations changed semantics and what the repair costs in memory.

### Three-week MVP

Build a scikit-learn-compatible auditing library supporting:

- `ColumnTransformer`, `Pipeline` and `OneHotEncoder`.
- Numeric passthrough and common scaling transformations.
- SciPy CSR/CSC conversions.
- XGBoost CPU `DMatrix` ingestion.

Generate a report tracing observed zero, missing, nonzero and absent states at each supported stage.

Offer a replacement stacking transformer that retains explicit zeros for designated numerical columns while preserving sparse categorical output.

**Machine fit.** Real preprocessing and `DMatrix` construction require no trained estimator. Use the available [xgboost-cpu 3.0.5 package](https://pypi.org/project/xgboost-cpu/3.0.5/) and bounded sparse matrices.

### Pre-registered release gate

| Success criterion | Automated verification |
|---|---|
| Exercise 180 real scikit-learn/SciPy/XGBoost pipelines with independently recorded cell provenance | `pipelines.executed == 180` |
| Recover every deliberately lost numerical zero across at least 5,000 labelled cell transitions | `cells.false_negatives == 0` and `cells.truth_count >= 5000` |
| Produce no more than one false alarm across 80 clean pipelines, including explicit sparse zeros and intentional missing values | `controls.false_positives <= 1` |
| Repair 60 affected pipelines and verify the resulting numerical feature states using `DMatrix.get_data()` | `repairs.exact_numeric_state == 60` |
| Preserve sparsity on 20 high-cardinality datasets, each having at least 10,000 output columns | `repairs.median_bytes_vs_dense <= 0.05` and `repairs.dense_materializations == 0` |

**Kill criteria.** Kill if any repair changes a legitimate missing observation into an observed zero, alters a categorical feature's original sparse representation, or requires fitting an XGBoost model to demonstrate the result.

Test those conditions through `repairs.missing_changed`, `repairs.categorical_changed` and `runtime.booster_fit_calls`, all of which must equal zero.

### Distribution and publication

Publish a Python package with a pytest assertion, notebook examples and a pipeline-compatible transformer. Target scikit-learn, XGBoost and model-export communities.

**Publication potential:** Good applied ML engineering article demonstrating the prevalence and cost of representation-dependent feature corruption.

**Novelty confidence: Medium-high.** The underlying failure is well established. The differentiation depends on automated cell-level localization and selective repair. A mature existing pipeline auditor implementing both would invalidate it.

---
