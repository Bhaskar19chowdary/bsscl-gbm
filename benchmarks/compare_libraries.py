"""
BSSCL-GBM against XGBoost, LightGBM, CatBoost and scikit-learn, every library at its own default settings.

Repeats the comparison of the README on the 145 data sets of PMLB (https://github.com/EpistasisLab/pmlb), with the same
rows, folds and seeds. The data sets are downloaded once into benchmarks/data. ``results_1.1.0.csv`` holds the scores
of the README. "chosen here" in the column "settings" marks the data sets that were used to choose the automatic settings.

    pip install xgboost lightgbm catboost pandas
    python benchmarks/compare_libraries.py --sets 20        the 20 smallest data sets, about 2 minutes
    python benchmarks/compare_libraries.py                  all of them, a few hours
"""
import argparse
import os
import urllib.request
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "2")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

HERE = Path(__file__).parent
URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"


def models(classes, seed):
    from catboost import CatBoostClassifier, CatBoostRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor
    from xgboost import XGBClassifier, XGBRegressor

    from bsscl_gbm import BSSCLClassifier, BSSCLRegressor
    quiet = dict(verbose=0, allow_writing_files=False)
    if classes:
        return {"BSSCL-GBM": BSSCLClassifier(random_state=seed), "XGBoost": XGBClassifier(random_state=seed),
                "LightGBM": LGBMClassifier(random_state=seed, verbose=-1), "HistGB": HistGradientBoostingClassifier(random_state=seed),
                "CatBoost": CatBoostClassifier(random_seed=seed, **quiet)}
    return {"BSSCL-GBM": BSSCLRegressor(random_state=seed), "XGBoost": XGBRegressor(random_state=seed),
            "LightGBM": LGBMRegressor(random_state=seed, verbose=-1), "HistGB": HistGradientBoostingRegressor(random_state=seed),
            "CatBoost": CatBoostRegressor(random_seed=seed, **quiet)}


def load(name, classes):
    """At most 12,500 rows and 1.25 million cells; classes with fewer than 10 rows are left out."""
    path = HERE / "data" / f"{name}.tsv.gz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL.format(name), timeout=120).read())
    d = pd.read_csv(path, sep="\t", compression="gzip")
    y = d.pop("target").to_numpy()
    X = d.to_numpy(np.float64)
    most, r = min(12_500, 1_250_000 // X.shape[1]), np.random.RandomState(0)
    if len(y) > most:
        if classes:
            part = [r.choice(np.flatnonzero(y == k), max(1, int(round(c * most / len(y)))), replace=False) for k, c in zip(*np.unique(y, return_counts=True))]
            rows = np.sort(np.concatenate(part))
        else:
            rows = np.sort(r.choice(len(y), most, replace=False))
        X, y = X[rows], y[rows]
    if not classes:
        return X, y.astype(np.float64)
    kinds, count = np.unique(y, return_counts=True)
    keep = np.isin(y, kinds[count >= 10])
    return X[keep], np.unique(y[keep], return_inverse=True)[1]


def scores(name, classes):
    """Mean score of every library over 5 folds (two rounds of them for data sets under 1,000 rows)."""
    X, y = load(name, classes)
    out = {}
    for rep in range(2 if len(y) < 1000 else 1):
        for f, (a, b) in enumerate((StratifiedKFold if classes else KFold)(5, shuffle=True, random_state=1000 + rep).split(X, y)):
            for lib, m in models(classes, rep * 100 + f).items():
                m.fit(X[a], y[a])
                if classes:
                    p = np.asarray(m.predict_proba(X[b]), dtype=np.float64)
                    p /= p.sum(axis=1, keepdims=True)
                    K = p.shape[1]
                    auc = roc_auc_score(y[b], p[:, 1]) if K == 2 else np.mean([roc_auc_score(y[b] == k, p[:, k]) for k in range(K)])
                    out.setdefault(("roc_auc", lib), []).append(auc)
                    q = np.clip(p, 1e-6, 1 - 1e-6)
                    q /= q.sum(axis=1, keepdims=True)
                    out.setdefault(("log_loss", lib), []).append(-np.log(q[np.arange(len(b)), y[b]]).mean())
                else:
                    out.setdefault(("rmse", lib), []).append(np.sqrt(np.mean((m.predict(X[b]) - y[b]) ** 2)) / y.std())
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", type=int, default=None, help="only the smallest data sets")
    n = ap.parse_args().sets
    warnings.filterwarnings("ignore")
    todo = pd.read_csv(HERE / "results_1.1.0.csv")
    todo = todo[todo.source == "PMLB"].drop_duplicates("dataset").sort_values("rows")[:n]
    lines = []
    for name, task in zip(todo.dataset, todo.task):
        got = scores(name, task == "classes")
        lines += [dict(dataset=name, metric=metric, library=lib, score=v) for (metric, lib), v in got.items()]
        first = next(iter(got))[0]
        print(f"{name:<42} {first:<8}" + "".join(f" {lib} {v:.4f}" for (metric, lib), v in got.items() if metric == first), flush=True)
    t = pd.DataFrame(lines).pivot_table(index=["metric", "dataset"], columns="library", values="score")
    t.to_csv(HERE / "my_results.csv")
    print("\nBSSCL-GBM better : worse (by more than 0.001)")
    for metric, part in t.groupby("metric"):
        for lib in part.columns.drop("BSSCL-GBM"):
            d = (part["BSSCL-GBM"] - part[lib]) * (1 if metric == "roc_auc" else -1)
            print(f"  {metric:<9} {lib:<9} {(d > .001).sum():>3} : {(d < -.001).sum()}")


if __name__ == "__main__":
    main()
