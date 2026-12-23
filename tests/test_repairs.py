"""One test for every fault that the final test of version 1.0.1 found. Each of them fails on version 1.0.1."""
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bsscl_gbm import HybridHistGBMNumbaV1_0_1 as Model
from bsscl_gbm.estimator_v1_0_1 import HybridHistGBMRankerV1_0_1 as Ranker
from bsscl_gbm.estimator_v1_0_1 import HybridHistGBMRegressorV1_0_1 as Regressor


def classes(n=600, p=6, K=2, seed=0, missing=0.0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, p))
    z = X[:, :K] * 1.5 + 0.8 * X[:, [2]] * X[:, [3]] + r.standard_normal((n, K))
    y = z.argmax(1)
    X[r.random((n, p)) < missing] = np.nan
    return X, y


def values(n=600, p=5, seed=0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, p))
    return X, 3 * X[:, 0] + np.sin(3 * X[:, 1]) + X[:, 2] * X[:, 3] + 0.2 * r.standard_normal(n)


def raw(model, X):
    p = model.predict_proba(X)[:, 1]
    return np.log(p / (1 - p))


# ── 2  categories ────────────────────────────────────────────────────────────
def test_text_categories_are_used():
    r = np.random.default_rng(1)
    n = 5000
    towns, effect = np.array([f"town {i}" for i in range(40)]), r.normal(0, 1.5, 40)
    k = r.integers(0, 40, n)
    z = r.standard_normal(n)
    chance = 1 / (1 + np.exp(-(effect[k] + z)))
    y = (r.random(n) < chance).astype(int)
    X = np.empty((n, 2), dtype=object)
    X[:, 0], X[:, 1] = towns[k], z
    m = Model(categorical_features=[0], random_state=0, verbose=False).fit(X[:4000], y[:4000])
    best = roc_auc_score(y[4000:], chance[4000:])                                 # nobody can do better than the true chance
    assert roc_auc_score(y[4000:], m.predict_proba(X[4000:])[:, 1]) > best - 0.03


def test_categories_work_for_numbers_too():
    r = np.random.default_rng(1)
    k = r.integers(0, 30, 3000) * 7 + 100                                         # codes with gaps, far from 0 .. 63
    y = np.sin(k) * 5 + r.normal(0, 0.1, 3000)
    m = Regressor(categorical_features=[0], random_state=0, verbose=False).fit(k[:2000, None].astype(float), y[:2000])
    assert m.score(k[2000:, None].astype(float), y[2000:]) > 0.98


# ── 3  monotone rules ────────────────────────────────────────────────────────
@pytest.mark.parametrize("policy", ["leaf", "level"])
def test_monotone_rules_hold_everywhere(policy):
    r = np.random.default_rng(0)
    X = r.uniform(-2, 2, (1500, 4))
    y = (np.sin(4 * X[:, 0]) + X[:, 0] - X[:, 1] ** 3 / 4 + X[:, 2] * X[:, 0] + r.normal(0, 0.5, 1500) > 0).astype(int)
    m = Model(monotone_constraints=[1, -1, 0, 0], grow_policy=policy, random_state=0, verbose=False).fit(X, y)
    grid = np.linspace(-2, 2, 200)
    for column, sign in ((0, 1), (1, -1)):
        for row in X[:60]:
            line = np.tile(row, (200, 1))
            line[:, column] = grid
            assert (sign * np.diff(m.predict_proba(line)[:, 1]) >= 0).all()


# ── 4  absolute error ────────────────────────────────────────────────────────
def test_absolute_error_learns_like_other_libraries():
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y = values(3000)
    y = np.exp(y)
    A, B, a, b = train_test_split(X, y, random_state=0)
    other = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(A, a)
    mine = Regressor(loss="mae", random_state=0, verbose=False).fit(A, a)
    assert mean_absolute_error(b, mine.predict(B)) < 1.1 * mean_absolute_error(b, other.predict(B))


# ── 5  saving ────────────────────────────────────────────────────────────────
def table_with_everything(n=800):
    r = np.random.default_rng(3)
    X = np.empty((n, 4), dtype=object)
    X[:, 0] = r.choice(["red", "green", "blue", None], n)
    X[:, 1], X[:, 2], X[:, 3] = r.standard_normal(n), r.integers(0, 5, n), r.lognormal(0, 3, n)
    X[r.random(n) < 0.2, 1] = None
    y = np.where((X[:, 0] == "red") ^ (X[:, 2] > 2), "yes", np.where(X[:, 3] > 2, "no", "maybe"))
    return X, y


@pytest.mark.parametrize("case", ["auto rate", "missing", "categories and text labels", "numbers", "ranking"])
def test_json_gives_back_the_same_model(case, tmp_path):
    path = str(tmp_path / "model.json")
    if case == "categories and text labels":
        X, y = table_with_everything()
        m = Model(categorical_features=[0, 2], random_state=0, verbose=False).fit(X, y)
    elif case == "numbers":
        X, y = values()
        m = Regressor(random_state=0, verbose=False).fit(X, y)
    elif case == "ranking":
        X, y = classes(K=3)
        m = Ranker(random_state=0, verbose=False).fit(X, y, group=[20] * 30)
    else:
        X, y = classes(missing=0.2 if case == "missing" else 0.0)
        m = Model(random_state=0, verbose=False).fit(X, y)
    m.save_model(path)
    again = type(m).load_model(path)
    assert np.array_equal(m.predict(X), again.predict(X))
    if case not in ("numbers", "ranking"):
        assert np.array_equal(m.predict_proba(X), again.predict_proba(X))
        assert np.array_equal(m.classes_, again.classes_) and m.classes_.dtype == again.classes_.dtype
    assert type(again) is type(m) and again.get_params() == m.get_params()


# ── 6, 7  export ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("K,missing", [(2, 0.0), (2, 0.2), (3, 0.2), (0, 0.0)])
def test_onnx_gives_the_same_answers(K, missing, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    X, y = classes(K=K, missing=missing) if K else values()
    X = np.round(X, 1).astype(np.float32)                                         # many values lie exactly on a border between two bins
    y = np.array(["a", "b", "c"])[y] if K == 3 else y + 5 if K == 2 else y
    m = (Model if K else Regressor)(random_state=0, verbose=False).fit(X, y)
    m.export_to_onnx(str(tmp_path / "m.onnx"))
    out = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"]).run(None, {"X": X})
    if K:
        assert np.array_equal(out[0], m.predict(X))
        assert np.abs(out[1] - m.predict_proba(X)).max() < 1e-5
    else:
        assert np.abs(out[0][:, 0] - m.predict(X)).max() < 1e-5


def test_automatic_learning_rate_rises_only_for_large_tables():
    from bsscl_gbm.estimator import auto_settings
    rate = [auto_settings(n, 20, 2)["learning_rate"] for n in (100, 10_000, 100_000, 200_000, 1_000_000)]
    assert rate[:3] == [0.08] * 3 and 0.08 < rate[3] < rate[4] < 0.15


@pytest.mark.parametrize("K,missing", [(2, 0.2), (3, 0.0), (0, 0.0)])
def test_onnx_with_64_bit_numbers(K, missing, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    X, y = classes(K=K, missing=missing) if K else values()
    X = np.round(X, 1)                                                            # 0.1, 0.2, ... are rounded in 32 bits
    m = (Model if K else Regressor)(random_state=0, verbose=False).fit(X, y)
    T = np.vstack([X] + [np.nextafter(X, side) for side in (-9, 9)])              # the nearest numbers above and below as well
    m.export_to_onnx(str(tmp_path / "m.onnx"), dtype="float64")
    out = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"]).run(None, {"X": T})
    assert np.abs(out[-1].reshape(len(T), -1) - (m.predict_proba(T) if K else m.predict(T)[:, None])).max() < 1e-5
    with pytest.raises(ValueError, match="dtype"):
        m.export_to_onnx(str(tmp_path / "m.onnx"), dtype="int8")


@pytest.mark.parametrize("K,missing", [(2, 0.0), (2, 0.2), (3, 0.2), (0, 0.0)])
def test_shap_values_add_up(K, missing):
    shap = pytest.importorskip("shap")
    X, y = classes(K=K, missing=missing) if K else values()
    X = np.round(X, 1)
    m = (Model if K else Regressor)(random_state=0, verbose=False).fit(X, y)
    e = m.get_shap_explainer()
    assert isinstance(e, shap.TreeExplainer)
    total = np.asarray(e.shap_values(X, check_additivity=False)).sum(axis=1) + np.asarray(e.expected_value)
    if K == 3:
        p = np.exp(total - total.max(axis=1, keepdims=True))
        assert np.abs(p / p.sum(axis=1, keepdims=True) - m.predict_proba(X)).max() < 1e-6
    else:
        want = raw(m, X) if K else m.predict(X)
        assert np.abs(total.ravel() - want).max() < 1e-6 * max(1, np.abs(want).max())


# ── 8  scores ────────────────────────────────────────────────────────────────
def test_score_and_cross_validation_for_numbers():
    X, y = values(1000)
    m = Model(objective="regression", random_state=0, verbose=False)
    assert m.cross_val_score(X, y, cv=3, scoring="r2", random_state=0).mean() > 0.9
    assert Regressor(random_state=0, verbose=False).cross_val_score(X, y, cv=3, scoring="r2", random_state=0).mean() > 0.9
    assert m.fit(X, y).score(X, y) > 0.95


def test_cross_validation_uses_every_setting():
    X, y = classes(K=5, p=8)
    a = Model(max_leaves=3, reg_lambda=9, sampling_method="goss", random_state=0, verbose=False)
    seen = []

    class Spy(Model):
        def fit(self, *args, **kw):
            seen.append(self.get_params())
            return super().fit(*args, **kw)

    Spy(max_leaves=3, reg_lambda=9, sampling_method="goss", random_state=0, verbose=False).cross_val_score(X, y, cv=3, scoring="accuracy")
    assert len(seen) == 3 and all(s == a.get_params() for s in seen) and seen[0]["max_leaves"] == 3 and seen[0]["sampling_method"] == "goss"


# ── 9  numbers without being told ────────────────────────────────────────────
def test_a_number_target_is_noticed():
    X, y = values(300)
    m = Model(random_state=0, verbose=False).fit(X[:200], y[:200])
    assert np.sqrt(np.mean((m.predict(X[200:]) - y[200:]) ** 2)) < 0.5 * y.std()


# ── 10  parallel prediction ──────────────────────────────────────────────────
def test_parallel_prediction_ends_and_is_right():
    code = """
        import numpy as np
        from bsscl_gbm import HybridHistGBMNumbaV1_0_1 as Model
        r = np.random.default_rng(0)
        X = r.standard_normal((30000, 5)); y = (X[:, 0] > 0).astype(int)
        m = Model(n_estimators=20, random_state=0, verbose=False).fit(X, y)
        assert np.array_equal(m.predict_proba_batch_parallel(X, n_workers=2, batch_size=8000), m.predict_proba(X))
        assert np.array_equal(m.predict_batch_parallel(X, n_workers=2, batch_size=8000), m.predict(X))
    """
    path = [p for p in sys.path if p]
    subprocess.run([sys.executable, "-c", f"import sys; sys.path[:0] = {path!r}\n" + textwrap.dedent(code)], check=True, timeout=100)


# ── 11  scikit-learn ─────────────────────────────────────────────────────────
def test_grid_search_pipeline_and_clone():
    X, y = classes()
    m = Model(max_leaves=7, n_estimators=30, verbose=False, random_state=0)
    assert clone(m).get_params() == m.get_params()
    assert m.set_params(max_depth=2, learning_rate=0.3).get_params()["max_depth"] == 2
    assert m.fit(X, y).params_["max_depth"] == 2
    with pytest.raises(ValueError):
        m.set_params(max_dept=3)
    search = GridSearchCV(m, {"max_depth": [1, 4], "learning_rate": [0.01, 0.3]}, cv=3).fit(X, y)
    assert len(set(np.round(search.cv_results_["mean_test_score"], 6))) > 1
    pipe = make_pipeline(StandardScaler(), Model(n_estimators=30, verbose=False, random_state=0))
    assert cross_val_score(pipe, X, y, cv=3).mean() > 0.7


# ── 12  other tables and row weights ─────────────────────────────────────────
def test_pandas_lists_and_row_weights():
    pd = pytest.importorskip("pandas")
    X, y = classes()
    m = Model(random_state=0, verbose=False).fit(X, y)
    want = m.predict_proba(X)
    frame = pd.DataFrame(X, columns=list("abcdef"))
    f = Model(random_state=0, verbose=False).fit(frame, pd.Series(y))
    assert np.array_equal(f.predict_proba(frame), want) and list(f.feature_names_in_) == list("abcdef")
    assert np.array_equal(Model(random_state=0, verbose=False).fit(X.tolist(), y.tolist()).predict_proba(X.tolist()), want)
    with pytest.raises(ValueError, match="same order"):
        f.predict(frame[list("bacdef")])
    town = pd.DataFrame({"town": pd.Categorical(np.where(X[:, 0] > 0, "Fürth", "Bamberg")), "size": X[:, 1]})
    assert Model(random_state=0, verbose=False).fit(town, y).score(town, y) > 0.7
    # weight 0 = the row is not there; a heavy class is chosen more often
    w = np.where(X[:, 0] > 0, 1.0, 0.0)
    flipped = np.where(X[:, 0] > 0, y, 1 - y)
    k = Model(random_state=0, verbose=False)
    assert k.fit(X, flipped, sample_weight=w).score(X[w > 0], y[w > 0]) > 0.9
    share = [Model(class_weight=None, random_state=0, verbose=False).fit(X, y, sample_weight=np.where(y == 1, v, 1.0)).predict(X).mean() for v in (0.05, 1, 20)]
    assert share[0] < share[1] < share[2]


# ── 13  wrong number of columns ──────────────────────────────────────────────
def test_wrong_number_of_columns_is_an_error():
    X, y = classes()
    m = Model(random_state=0, verbose=False).fit(X, y)
    for bad in (X[:, :5], np.hstack([X, X])):
        with pytest.raises(ValueError, match="features"):
            m.predict(bad)


# ── 14  settings that did nothing ────────────────────────────────────────────
def leaves(m):
    return [int((np.asarray(t[0][:t[5]]) < 0).sum()) for t in m.trees]


def test_max_leaves_is_used():
    X, y = classes(3000)
    assert max(leaves(Model(max_leaves=4, max_depth=6, verbose=False, random_state=0).fit(X, y))) == 4
    assert max(leaves(Model(max_leaves=50, max_depth=6, verbose=False, random_state=0).fit(X, y))) > 31


def test_interaction_limits_are_used():
    X, y = classes(2000)
    m = Model(interaction_constraints=[[0, 1], [2, 3]], max_depth=4, verbose=False, random_state=0).fit(X, y)
    allowed = [{0, 1}, {2, 3}, {4}, {5}]
    for tf, _, _, left, right, _, _ in m.trees:
        todo = [(0, frozenset())]
        while todo:
            v, used = todo.pop()
            if tf[v] >= 0:
                used = used | {int(tf[v])}
                assert any(used <= g for g in allowed)
                todo += [(int(left[v]), used), (int(right[v]), used)]


def test_class_weight_dict_and_positive_weight():
    X, y = classes()
    fit = lambda **kw: Model(random_state=0, verbose=False, **kw).fit(X, y).predict_proba(X)[:, 1].mean()
    assert fit(class_weight={1: 20.0}) > fit(class_weight=None) + 0.05
    assert fit(class_weight={0: 20.0}) < fit(class_weight=None) - 0.05
    assert fit(scale_pos_weight=20.0) == pytest.approx(fit(class_weight={0: 1.0, 1: 20.0}), abs=0.02)


def test_custom_objective_with_three_classes():
    X, y = classes(K=3)
    calls = []

    def soft(y, F):
        calls.append(F.shape)
        p = np.exp(F - F.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return p - np.eye(3)[y], p * (1 - p)

    a = Model(custom_objective=soft, class_weight=None, random_state=0, verbose=False, n_estimators=20).fit(X, y).predict_proba(X)
    b = Model(class_weight=None, random_state=0, verbose=False, n_estimators=20).fit(X, y).predict_proba(X)
    assert calls == [(600, 3)] * 20 and np.abs(a - b).max() < 1e-6


# ── 15  misspelled settings ──────────────────────────────────────────────────
@pytest.mark.parametrize("wrong", [dict(loss="huber"), dict(objective="poisson"), dict(class_weight="balancd"), dict(grow_policy="leave"),
                                   dict(sampling_method="gos"), dict(boosting_type="dat"), dict(subsample=1.5), dict(n_estimators=10.5),
                                   dict(max_leaves=1), dict(device="gpu"), dict(max_depth="deep")])
def test_wrong_settings_are_errors(wrong):
    X, y = classes(100)
    with pytest.raises(ValueError):
        Model(verbose=False, **wrong).fit(X, y)


# ── 16  missing values ───────────────────────────────────────────────────────
def test_missing_values_can_go_to_either_side():
    x = np.concatenate([np.linspace(-1, 0, 200, endpoint=False), np.linspace(0.01, 1, 200), np.full(200, np.nan)])
    for like in (0, 1):                                                           # rows without a value behave like low, then like high values
        y = np.concatenate([np.zeros(200), np.ones(200), np.full(200, like)]).astype(int)
        m = Model(n_estimators=1, max_depth=1, subsample=1.0, learning_rate=1.0, random_state=0, verbose=False).fit(x[:, None], y)
        assert m.score(x[:, None], y) == 1.0


# ── 17  units ────────────────────────────────────────────────────────────────
def test_units_and_one_missing_cell_do_not_change_the_settings():
    X, y = classes()
    a = Model(random_state=0, verbose=False).fit(X, y)
    b = Model(random_state=0, verbose=False).fit(X * 1024, y)                      # a power of two, so no digit is lost
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X * 1024))
    Z = X.copy()
    Z[0, 0] = np.nan
    c = Model(random_state=0, verbose=False).fit(Z, y)
    assert np.abs(a.predict_proba(X) - c.predict_proba(X)).mean() < 0.02


# ── 18  two columns ──────────────────────────────────────────────────────────
def test_two_columns_work_together():
    X = np.random.default_rng(0).standard_normal((2000, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    assert Model(random_state=0, verbose=False).fit(X[:1500], y[:1500]).score(X[1500:], y[1500:]) > 0.95


# ── 19  contributions ────────────────────────────────────────────────────────
def test_contributions_add_up_to_the_score():
    X, y = classes(missing=0.1)
    y[:250] = 0
    m = Model(random_state=0, verbose=False).fit(X, y)
    c = m.predict_contributions(X)
    assert c.shape == (600, 7) and np.abs(c.sum(axis=1) - raw(m, X)).max() < 1e-6
    X, y = values()
    r = Regressor(random_state=0, verbose=False).fit(X, y)
    assert np.abs(r.predict_contributions(X).sum(axis=1) - r.predict(X)).max() < 1e-9
    X, y = classes(K=3)
    m = Model(random_state=0, verbose=False).fit(X, y)
    F = np.column_stack([c.sum(axis=1) for c in m.predict_contributions(X)])
    p = np.exp(F) / np.exp(F).sum(axis=1, keepdims=True)
    assert np.abs(p - m.predict_proba(X)).max() < 1e-9


# ── 20  8-bit bins ───────────────────────────────────────────────────────────
def test_bins_fit_into_8_bits_for_any_number_of_columns():
    from bsscl_gbm._table import Table, make_bins, to_bins
    X = np.random.default_rng(0).standard_normal((2000, 60))
    X[0, 5] = np.nan
    cuts, nb = make_bins(Table(X, fit=True), 255, np.random.default_rng(0))
    codes = to_bins(Table(X, fit=True), cuts, nb)
    assert nb.max() == 255 and codes.dtype == np.uint8 and codes[5, 0] == nb[5]


# ── found while reading the code ─────────────────────────────────────────────
def test_dart_predicts_what_it_trained():
    X, y = values(1500)
    m = Regressor(boosting_type="dart", dart_rate=0.2, random_state=0, verbose=False).fit(X[:1000], y[:1000])
    assert np.mean((m.predict(X[:1000]) - y[:1000]) ** 2) == pytest.approx(m.train_loss_history_[-1])
    assert m.score(X[1000:], y[1000:]) > 0.85
    X, y = classes(900, K=3)
    assert Model(boosting_type="dart", random_state=0, verbose=False).fit(X[:600], y[:600]).score(X[600:], y[600:]) > 0.6


@pytest.mark.parametrize("K", [2, 3, 0])
def test_early_stopping_keeps_the_best_round_even_without_stopping(K):
    X, y = classes(400, K=K) if K else values(400)
    noise = np.random.default_rng(0)                                              # noise: the validation loss rises again
    y = np.where(noise.random(400) < 0.3, 0, y) if K else y + noise.normal(0, 5, 400)
    m = (Model if K else Regressor)(n_estimators=80, learning_rate=0.3, early_stopping_rounds=1000, random_state=0, verbose=False)
    m.fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])])
    best = int(np.argmin(m.val_loss_history_))
    assert len(m.val_loss_history_) == 80 and m.best_iteration_ == best and m.n_trees_fitted_ == (best + 1) * max(1, K if K > 2 else 1)
    if K:
        p = m.predict_proba(X[200:])[np.arange(200), y[200:]]
        assert -np.log(p).mean() == pytest.approx(min(m.val_loss_history_))
    else:
        assert np.mean((m.predict(X[200:]) - y[200:]) ** 2) == pytest.approx(min(m.val_loss_history_))


def test_more_columns_than_fit_into_16_bits():
    r = np.random.default_rng(0)
    X = np.zeros((80, 40_000), dtype=np.float32)
    X[:, 39_999] = r.standard_normal(80)
    y = (X[:, 39_999] > 0).astype(int)
    m = Model(n_estimators=8, colsample_bytree=1.0, learning_rate=0.5, random_state=0, verbose=False).fit(X, y)
    assert m.score(X, y) == 1.0 and m.feature_importances_.argmax() == 39_999


def test_a_leaf_looks_for_another_split_when_the_best_one_is_too_small():
    x = np.arange(400) / 400
    odd = np.where(np.arange(400) % 200 == 7, 1.0, 0.0)                           # 2 rows with a huge value: the best split, but not allowed
    y = np.where(odd == 1, 500.0, np.where(x < 0.5, 0.0, 10.0))
    m = Regressor(min_samples_leaf=20, max_depth=1, n_estimators=1, subsample=1.0, colsample_bytree=1.0, learning_rate=1.0, reg_lambda=0.0,
                  random_state=0, verbose=False).fit(np.column_stack([odd, x]), y)
    assert len(np.unique(m.predict(np.column_stack([odd, x])))) == 2


def test_no_leaf_is_smaller_than_allowed():
    X, y = classes(500)
    m = Model(min_samples_leaf=40, max_depth=6, max_leaves=63, n_estimators=1, subsample=1.0, random_state=0, verbose=False, class_weight=None).fit(X, y)
    rows = np.unique(m.predict_proba(X)[:, 1], return_counts=True)[1]
    assert rows.min() >= 40 and len(rows) >= 7
