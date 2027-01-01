<h1 align="center">BSSCL-GBM</h1>
<h3 align="center">Hybrid Histogram Gradient Boosting Machine</h3>

<p align="center">
  <a href="https://pypi.org/project/bsscl-gbm/">
    <img src="https://img.shields.io/pypi/v/bsscl-gbm.svg" alt="PyPI Version">
  </a>
  <a href="https://pepy.tech/project/bsscl-gbm">
    <img src="https://static.pepy.tech/badge/bsscl-gbm" alt="Downloads">
  </a>
  <a href="https://github.com/Bhaskar19chowdary/bsscl-gbm/actions/workflows/ci.yml">
    <img src="https://github.com/Bhaskar19chowdary/bsscl-gbm/actions/workflows/ci.yml/badge.svg" alt="CI Build">
  </a>
  <a href="https://opensource.org/licenses/Apache-2.0">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License">
  </a>
  <a href="https://github.com/Bhaskar19chowdary/bsscl-gbm">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue" alt="Python Version">
  </a>
</p>

**BSSCL-GBM** is a pure-Python implementation of gradient boosting trees, compiled with [Numba](https://numba.pydata.org/). It trains classifiers, regressors and ranking models on tables, with good results at default settings and without tuning.

Developed by **Bhaskar**. Two things are special here: **hybrid `uint8` binning** (the bin of a value is first guessed from its position in the range and then found by a short search) and the dampened class weight **`balanced_sqrt`** (`power=0.35`) for imbalanced data such as fraud detection.

---

## ⚡ Features
* **Classes, numbers and ranking:** two classes, many classes, squared or absolute error, and LambdaMART.
* **Missing values:** `NaN` and `None` need no preparation. The best direction for them is learned at every split.
* **Categories:** text or numbers, up to 254 per column, the rest together. No one-hot encoding needed.
* **Imbalanced data:** `class_weight='balanced_sqrt'` (default), `'balanced'`, or a dict; `scale_pos_weight`; `sample_weight`.
* **Rules:** monotone constraints that hold for every row, and interaction constraints.
* **Fast:** compiled with Numba, uses all cores, 8-bit bins, histogram subtraction.
* **scikit-learn:** works in `Pipeline`, `GridSearchCV` and `cross_val_score`; takes NumPy arrays, pandas tables, lists and sparse matrices. The classes pass scikit-learn's own `check_estimator`, except for the two checks that a row weight of 2 equals the same row twice.
* **Export:** JSON files that keep every digit, ONNX, SHAP.
* **Clear errors:** a misspelled or impossible setting is an error that lists what is allowed.

---

## 📦 Installation

Install BSSCL-GBM via pip:

```bash
pip install bsscl-gbm
```

---

## 🚀 Quickstart

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from bsscl_gbm import BSSCLClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = BSSCLClassifier(random_state=0).fit(X_train, y_train)
print(model.score(X_test, y_test))
probs = model.predict_proba(X_test)
```

| Class | For |
| :--- | :--- |
| `BSSCLClassifier` | classes |
| `BSSCLRegressor` | numbers |
| `BSSCLRanker` | ranking |
| `HybridHistGBMNumbaV1_0_1` | the name used since version 1.0.1; finds out by itself whether `y` holds classes or numbers |

More examples are in the [tutorial](https://github.com/Bhaskar19chowdary/bsscl-gbm/blob/main/docs/TUTORIAL.md).

---

## 📊 Benchmarks (version 1.1.0)

**Default settings.** Every library was trained with its own default settings on the same rows and folds (5-fold cross-validation).
The table counts the data sets on which BSSCL-GBM was better : worse by more than 0.001 (the RMSE is divided by the standard deviation
of the target). Bold = statistically clear (Wilcoxon signed-rank test, p < 0.05). None of these data sets was used to choose the
automatic settings.

| BSSCL-GBM against | ROC-AUC, 52 data sets | Log loss, 52 data sets | RMSE, 20 data sets | ROC-AUC, 100 small imbalanced data sets |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost 3.5.0 | **32 : 5** | **39 : 10** | **17 : 3** | **70 : 6** |
| LightGBM 4.7.0 | **27 : 6** | **39 : 11** | 8 : 9 | **49 : 22** |
| HistGradientBoosting (scikit-learn 1.9.1) | **32 : 5** | **39 : 12** | 8 : 9 | **52 : 19** |
| CatBoost 1.2.10 | 11 : 20 | 18 : 28 | 10 : 9 | **9 : 58** |

So BSSCL-GBM is a good choice when there is no time for tuning. CatBoost is still a little more accurate, above all on small data.
After tuning all libraries with the same effort (15 tries each on 39 data sets) the differences nearly disappear: mean ROC-AUC
CatBoost 0.918, XGBoost 0.916, HistGradientBoosting 0.916, LightGBM 0.915, BSSCL-GBM 0.915.

**Time.** Seconds for 100 trees of depth 6 and 20 columns on 2 processor cores; the last line is one row with the normal call of `predict_proba`.

| | BSSCL-GBM | XGBoost | LightGBM | CatBoost | HistGradientBoosting |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1,000 rows | **0.05** | 0.13 | 0.06 | 0.22 | 0.16 |
| 10,000 rows | **0.19** | 0.28 | 0.22 | 0.40 | 0.36 |
| 100,000 rows | 1.2 | **0.9** | 1.2 | 1.5 | 1.3 |
| 1,000,000 rows | 10.5 | **8.0** | 8.1 | 13.3 | 10.6 |
| one row (milliseconds) | **0.015** | 0.120 | 0.383 | 0.097 | 0.699 |

The first training after the installation takes about 10 seconds longer, because the program is compiled then.

`python benchmarks/compare_libraries.py` repeats the first table, and [benchmarks/results_1.1.0.csv](https://github.com/Bhaskar19chowdary/bsscl-gbm/blob/main/benchmarks/results_1.1.0.csv) holds every score.
The data come from [PMLB](https://github.com/EpistasisLab/pmlb) and [KEEL](https://sci2s.ugr.es/keel/imbalanced.php).

---

## ✅ How it is tested
* Every split of a tree is recomputed from the rows in plain Python: no better split may exist, and monotone and interaction rules must hold.
* The gradients for ranking are compared with the formula written out in plain Python; saved, ONNX and SHAP models must give the same answers as the model itself.
* Every fault that was found in version 1.0.1 has a test that fails there ([CHANGELOG](https://github.com/Bhaskar19chowdary/bsscl-gbm/blob/main/CHANGELOG.md)). Models saved by 1.0.x still load.
* scikit-learn's `check_estimator` runs for the classifier and the regressor. All examples of this page and of the tutorial run as tests.
* Python 3.9 to 3.14, with the oldest and the newest versions of NumPy, Numba and scikit-learn that are allowed.

---

## 📁 Repository Structure
* `/src/bsscl_gbm`: `_engine.py` holds the compiled loops, `_table.py` tables, categories and bins, `_files.py` saving, ONNX and SHAP, `estimator.py` the classes.
* `/tests`: `pytest tests`.
* `/benchmarks`: `compare_libraries.py` and its results. The `suite_*.py` programs belong to version 1.0.0.
* `/docs` and `/examples`: the tutorial and two notebooks.
* `/archive`: the source code of earlier versions, for reference only.

## 🤝 Contributing
We welcome contributions! Please check `CONTRIBUTING.md` and read our `CODE_OF_CONDUCT.md`. 

## 📝 License & Academic Citation
Released under the **Apache 2.0 License**.

If you utilize BSSCL-GBM for academic research, please cite it using the provided `CITATION.cff` file or the following BibTeX:
```bibtex
@software{bsscl_gbm_2026,
  author = {Bhaskar},
  title = {BSSCL-GBM: Hybrid Histogram Gradient Boosting Machine},
  year = {2026},
  version = {1.1.0},
  url = {https://github.com/Bhaskar19chowdary/bsscl-gbm}
}
```
