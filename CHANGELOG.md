# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-23
Repair release. The final test of 1.0.1 (145 general, 100 small imbalanced and 14 rare-event data sets, all functions, all settings)
found 20 faults. 19 are repaired here, each with a test that fails on 1.0.1 (`tests/test_repairs.py`); the last one, an outdated package on
PyPI, ends with the upload of this version. Models have to be trained again to profit from this; saved models of 1.0.x still load and give
their old predictions.

### Fixed
- **Categories** were divided wrongly with the default leaf growth (close to guessing). They are now split properly, up to 254 per column, for classes and numbers.
- **Monotone constraints** were broken by nearly every model; they now hold for every row.
- **`loss='mae'`** learned far too slowly; leaves are now the median of their errors.
- **`save_model` / `load_model`** lost the automatic learning rate, missing-value bins, categories and labels.
- **ONNX and SHAP export** used the wrong side for values exactly on a border, the wrong start value and class numbers instead of labels.
- **`cross_val_score` and `score`** did not work for numbers and ignored 15 settings.
- **A target of numbers** with default settings was treated as hundreds of classes.
- **`predict_proba_batch_parallel`** could hang, and both parallel functions were slower than `predict`; they now call it.
- **scikit-learn:** `clone`, `GridSearchCV`, `Pipeline` and `set_params` work; `check_estimator` passes, except for the checks that a row weight of 2 equals the same row twice.
- **pandas tables, lists and row weights** (`sample_weight`) are accepted.
- **A wrong number of columns** in `predict` is an error instead of a wrong answer.
- **Settings that did nothing** now work: `max_leaves`, `interaction_constraints`, `class_weight` as a dict, `custom_objective` with more than two classes, `scale_pos_weight` with the default objective.
- **Misspelled settings** are errors.
- **Missing values** always went to the low side; the direction is now learned at every split.
- **The automatic learning rate** changed with the units of the data and with a single missing cell.
- **Tables with two columns** used only one of them per tree.
- **`predict_contributions`** left out the start value, and did not work with categories.
- **8-bit bins** were lost from 28 columns on.
- **Two trainings at the same time** took 50 to 230 times as long as one (5,000 to 20,000 rows, 2 cores), because the threads waited for each
  other. The price of using several cores is now measured during the training: 1.4 to 1.8 times.
- **Several Python threads** that trained at once could stop the whole program (with numba's "workqueue" threads, for example on a Mac
  without OpenMP), and **forked processes** (`multiprocessing.Pool` on Linux) were killed, so that the program waited for ever.
- Also: DART enlarged all trees after the training, for numbers and two classes even twice, and failed for more than two classes; early
  stopping kept too many trees when it never stopped; a leaf was closed when its best split was too small, even if another split was
  possible; more than 32,767 columns.

### Added
- `BSSCLClassifier`, `BSSCLRegressor` and `BSSCLRanker`: short names that behave like scikit-learn estimators. The old names stay.
- `n_jobs`, `params_`, `feature_names_in_`, columns by name, NDCG for ranking in `score` and `cross_val_score`.
- `export_to_onnx(..., dtype='float64')` for programs that send 64-bit numbers.

### Changed
- **Automatic settings**, chosen on 73 data sets and confirmed on 186 others: learning rate 0.08 (more above 100,000 rows), 255 bins, smallest leaf weight 0.001,
  all columns up to 10 columns and 60 % above, `reg_lambda=3`. Data sets on which 1.1.0 is better : worse than 1.0.1 by more than 0.001,
  none of them used for the choice: ROC-AUC 29 : 5 and log loss 42 : 6 on 52 general sets, ROC-AUC 42 : 18 on 100 small imbalanced sets,
  PR-AUC 10 : 3 on 14 rare-event sets, RMSE 10 : 9 on 20 sets with numbers. On 23 large tables (12,000 to 230,000 rows) the log loss or
  RMSE is lower on 14 and higher on 4 (by more than 0.1 %). After tuning, both versions are equal (39 sets).
- **New engine** (seconds for 100 trees of depth 6, 20 columns, 2 cores, both versions in turn on the same computer):

  | | 1.0.1 | 1.1.0 |
  | :--- | ---: | ---: |
  | 1,000 rows | 0.083 | 0.050 |
  | 10,000 rows | 0.29 | 0.19 |
  | 100,000 rows | 3.6 | 1.0 |
  | 1,000,000 rows | 62.6 | 10.4 |
  | 10,000 rows, 1,000 columns | 16.5 | 5.5 |
  | 10,000 rows, 20 classes | 5.5 | 3.4 |
  | prediction of 100,000 rows | 0.41 | 0.054 |
  | prediction of one row | 0.000029 | 0.000015 |
  | extra memory, 500,000 rows and 30 columns | 90 MB | 63 MB |
  | first training after the installation (compiling) | 16 to 20 | 8 to 10 |
- Settings keep the value that was given (`'auto'` stays `'auto'`); the values that were used are in `params_`.
- **Ranking** weights a pair less when its scores already lie far apart and damps queries with a large sum, as LightGBM does.
- `device='cuda'` trains on the processor and says so. The old graphics-card mode added up all rows in plain Python for every node: with
  100,000 rows and 100 trees this alone took 18.5 s, even if the card itself had needed no time. The processor now needs 0.9 s for everything.

## [1.0.1] - 2026-08-21
### Added
- Comprehensive code audit: verified zero data leakage, correct gradient/Hessian computations, and numerically stable predict_proba.
- Fair multi-dataset benchmark across 8 datasets (Credit Card Fraud, Breast Cancer, Covertype, Digits, and 4 synthetic) vs XGBoost, LightGBM, CatBoost — all with best-available auto-weights.
- Proven advantages on extreme imbalance (99/1), noisy labels, and high-dimensional sparse data.

### Changed
- Renamed internal estimator class from `V1_2_2` to `V1_0_1` to align with PyPI semantic versioning.

### Fixed
- No bugs found during audit; release confirms production-readiness of the `power=0.35` balanced_sqrt engine.

## [1.0.0] - 2026-08-02
### Added
- Official PyPI Initial Release.
- Massive 20-file Academic Benchmarking Suite (Phase 3 & Phase 4).
- Enterprise-grade CI pipeline with OIDC PyPI publishing.
- Fully automated mutation testing capabilities via `mutmut`.
- 10-tier Ultimate QA testing (Differential, Reproducibility, Fault Injection).
- Native support for categorical features (no OHE required).
- Native monotonic constraints.

### Changed
- Refactored binning algorithm to safely intercept and auto-cast `np.float16` to `np.float64` to prevent deep Numba LLVM crashing.
- Strengthened hyperparameter bounds to enforce strict positivity.
- `predict()` now safely throws a `ValueError("Not fitted")` instead of an obscure internal `AttributeError` if called before `fit()`.

### Security
- Integrated `bandit` and `safety` into the GitHub Actions CI pipeline.

## [0.9.0] - 2026-08-01
### Added
- Core Numba JIT Hybrid Tree building engine.
- Extreme stress and scalability benchmarking framework.
- Auto-detected class weights and missing value mask handling.
