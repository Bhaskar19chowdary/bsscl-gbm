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

Developed by **Bhaskar**. Two ideas come from this project: **hybrid `uint8` binning** (the bin of a value is first guessed from its position in the range and then found by a short search) and the dampened class weight **`balanced_sqrt`** (`power=0.35`) for imbalanced data such as fraud detection.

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

More examples are in the [tutorial](docs/TUTORIAL.md).

---

## 📊 Scientific Benchmarks (v1.0.1)

BSSCL-GBM has been rigorously benchmarked against XGBoost, LightGBM, and CatBoost using a strict anti-leakage protocol (stratified split, scaler fitted on train only, 3 random seeds averaged). Every competitor was given its **best available auto-weighting** for maximum fairness.

### 1. Extreme Imbalance — Credit Card Fraud (284K rows, 99.8% / 0.2%)

| Metric | BSSCL-GBM | XGBoost | CatBoost | LightGBM |
| :--- | :---: | :---: | :---: | :---: |
| ROC-AUC | **0.979** | 0.971 | 0.960 | 0.900 |
| F1 Score | 0.835 | **0.847** | 0.827 | 0.077 |
| Brier Score | 0.000484 | **0.000465** | 0.000500 | 0.052 |

### 2. Noisy Labels — Overlapping Features (50K rows, 98/2, 5% label noise)

| Metric | BSSCL-GBM | XGBoost | CatBoost | LightGBM |
| :--- | :---: | :---: | :---: | :---: |
| F1 Score | **0.505** | 0.436 | 0.461 | 0.355 |
| ROC-AUC | **0.713** | 0.710 | 0.706 | 0.706 |
| Brier Score | **0.031** | 0.047 | 0.038 | 0.088 |

> *BSSCL-GBM achieves the highest F1-Score on noisy data — the `power=0.35` dampening is exceptionally noise-resistant.*

### 3. High-Dimensional Sparse (100K rows, 100 features, 99/1)

| Metric | BSSCL-GBM | XGBoost | CatBoost | LightGBM |
| :--- | :---: | :---: | :---: | :---: |
| ROC-AUC | **0.819** | 0.805 | 0.793 | 0.787 |
| PR-AUC | **0.494** | 0.425 | 0.363 | 0.342 |
| Brier Score | **0.011** | 0.013 | 0.014 | 0.042 |

---

## 🔒 Code Audit (v1.0.1)

A comprehensive line-by-line audit of the full 4,299-line source code confirmed:

| Check | Status |
| :--- | :---: |
| Data Leakage | ✅ None |
| Gradient/Hessian Math | ✅ Correct |
| Class Weight Logic | ✅ Correct |
| Early Stopping Isolation | ✅ Clean |
| predict_proba Stability | ✅ Numerically Safe |

---

## 📁 Repository Structure
* `/src/bsscl_gbm`: The core pure-Python algorithms.
* `/tests`: Comprehensive Pytest unit validation suite.
* `/benchmarks/academic`: A 20-file scientific proving ground covering Ablation, Imbalance Severity, Learning Curves, and Statistical Significance.
* `/examples`: Jupyter notebooks for immediate onboarding.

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
  version = {1.0.1},
  url = {https://github.com/Bhaskar19chowdary/bsscl-gbm}
}
```
