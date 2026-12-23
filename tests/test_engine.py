"""The compiled tree grower against a slow, simple check written in plain Python: every split of every tree is
recomputed from the rows, and no better split may exist."""
import numpy as np
import pytest

from bsscl_gbm import _engine as E


def problem(seed, n=160, p=6, missing=0.0, cats=(), mono=None, classes_like=True):
    r = np.random.default_rng(seed)
    nb = np.array([90 if j in cats else r.integers(2, 40) for j in range(p)])
    XT = np.array([r.integers(0, nb[j], n) if j not in cats else r.choice(90, 12, replace=False)[r.integers(0, 12, n)] for j in range(p)]).astype(np.uint8)
    for j in range(p):
        if j not in cats:
            XT[j, r.random(n) < missing] = nb[j]
    signal = XT[0] / nb[0] * 3 - (XT[1] > nb[1] / 2) + (XT[cats[0]] % 3 == 1) * 2 if cats else XT[0] / nb[0] * 3 - (XT[1] > nb[1] / 2)
    GH = np.column_stack([r.normal(0, 1, n) - signal, r.uniform(0.05, 0.25, n) if classes_like else np.ones(n)])
    info = np.zeros((p, 5), np.int64)
    info[:, 0], info[:, 2] = np.arange(p), nb
    info[1:, 1] = np.cumsum(nb + 1)[:-1]
    info[list(cats), 3] = 1
    if mono is not None:
        info[:, 4] = mono
    return XT, GH, info


def grow(XT, GH, info, rows=None, groups=None, leaves=31, depth=6, gamma=0.0, level=False, lam=1.0, mcw=1e-3, min_leaf=5, slots=40, par=None):
    p, n = XT.shape
    idx = np.arange(n, dtype=np.int32) if rows is None else rows.astype(np.int32)
    total = int((info[:, 2] + 1).sum())
    groups = np.zeros((0, p), bool) if groups is None else groups
    ti, tf, _ = E.grow_tree(XT, GH, idx, info, groups, leaves, depth, float(min_leaf), mcw, lam, gamma, level, np.empty((slots, total, 3)),
                         np.empty((slots, total), np.uint16), np.empty((2, n), np.int32), np.empty((n, 2)), par)
    return ti, tf, idx


def loss(G, H, w, lam):
    return 2 * G * w + (H + lam) * w * w


def all_splits(XT, GH, info, rows, lo, hi, allowed, lam, mcw, min_leaf):
    """Largest gain among all splits of these rows, one after the other."""
    G, H = GH[rows].sum(0)
    base = loss(G, H, np.clip(-G / (H + lam), lo, hi), lam)
    best = -np.inf
    for j, _, nb, cat, sign in info:
        if not allowed[j]:
            continue
        x = XT[j, rows].astype(int)
        if cat:
            codes = np.unique(x)
            sides = [(x == c, 0.0) for c in codes]                               # one against the others
            big = np.array([c for c in codes if (x == c).sum() >= 10])           # groups, sorted by mean gradient
            key = [GH[rows[x == c], 0].sum() / (GH[rows[x == c], 1].sum() + 10.0) for c in big]
            order = big[np.argsort(key, kind="stable")]
            for o in (order, order[::-1]):
                since = 0
                for k in range(1, len(o) + 1) if len(o) > 2 else ():
                    left = np.isin(x, o[:k])
                    since += (x == o[k - 1]).sum()
                    if left.sum() >= min_leaf and GH[rows[left], 1].sum() >= mcw and since >= 100:
                        sides.append((left, 10.0))
                        since = 0
        else:
            sides = [((x <= t) | (m & (x == nb)), 0.0) for t in np.unique(x[x < nb]) for m in (False, True)]
        for left, extra in sides:
            a, b = GH[rows[left]].sum(0), GH[rows[~left]].sum(0)
            if min(left.sum(), (~left).sum()) < min_leaf or min(a[1], b[1]) < mcw:
                continue
            wl, wr = (np.clip(-g[0] / (g[1] + lam + extra), lo, hi) for g in (a, b))
            if sign * (wr - wl) < 0:
                continue
            best = max(best, base - loss(*a, wl, lam + extra) - loss(*b, wr, lam + extra))
    return best


def check(XT, GH, info, ti, tf, idx, groups=None, depth=6, leaves=31, gamma=0.0, level=False, lam=1.0, mcw=1e-3, min_leaf=5):
    p = len(XT)
    cat, sign, nbs = info[:, 3], info[:, 4], info[:, 2]
    todo = [(0, 0, -np.inf, np.inf, frozenset())]
    n_leaves, last = 0, np.inf
    while todo:
        v, d, lo, hi, path = todo.pop()
        rows = np.sort(idx[ti[v, 7]:ti[v, 8]])
        assert len(rows) == tf[v, 2] >= (min_leaf if v else 0)
        G, H = GH[rows].sum(0)
        allowed = np.ones(p, bool)
        if groups is not None and path:
            allowed[:] = False
            for g in groups:
                if g[list(path)].all():
                    allowed |= g
        j = ti[v, 0]
        possible = all_splits(XT, GH, info, rows, lo, hi, allowed, lam, mcw, min_leaf) if d < depth else -np.inf
        if j < 0:
            n_leaves += 1
            if not level:
                last = min(last, -possible)
            continue
        assert allowed[j]
        assert tf[v, 1] == pytest.approx(possible, rel=1e-9, abs=1e-9)           # the best split, and its gain is right
        x = XT[j, rows].astype(int)
        if cat[j]:
            words = ti[v, [1, 4, 5, 6]].astype(np.uint64)
            left = ((words[x // 64] >> (x % 64).astype(np.uint64)) & np.uint64(1)) == 1
        else:
            left = (x <= ti[v, 1]) & (x < nbs[j]) | ((x == nbs[j]) & (ti[v, 3] == 1))
        a = ti[v, 2]
        assert np.array_equal(rows[left], np.sort(idx[ti[a, 7]:ti[a, 8]]))
        assert np.array_equal(rows[~left], np.sort(idx[ti[a + 1, 7]:ti[a + 1, 8]]))
        w = [np.clip(-GH[q, 0].sum() / (GH[q, 1].sum() + lam), lo, hi) for q in (rows[left], rows[~left])]
        if cat[j] and tf[a, 0] != pytest.approx(w[0], rel=1e-9):                 # a group of categories has the extra penalty
            w = [np.clip(-GH[q, 0].sum() / (GH[q, 1].sum() + lam + 10.0), lo, hi) for q in (rows[left], rows[~left])]
        assert tf[a:a + 2, 0] == pytest.approx(w, rel=1e-9, abs=1e-12)
        L, R = (lo, hi), (lo, hi)
        if sign[j]:
            assert sign[j] * (w[1] - w[0]) >= 0
            half = 0.5 * (w[0] + w[1])
            L, R = ((lo, half), (half, hi)) if sign[j] > 0 else ((half, hi), (lo, half))
        todo += [(a, d + 1, *L, path | {j}), (a + 1, d + 1, *R, path | {j})]
    assert n_leaves <= leaves
    if n_leaves < leaves and not level:                                          # it stopped only because nothing was left
        assert -last <= gamma + 1e-9
    return n_leaves


@pytest.mark.parametrize("seed", range(6))
def test_plain_columns(seed):
    XT, GH, info = problem(seed)
    out = grow(XT, GH, info)
    assert check(XT, GH, info, *out) > 4


@pytest.mark.parametrize("seed", range(6))
def test_missing_values_learn_their_direction(seed):
    XT, GH, info = problem(seed, missing=0.25)
    out = grow(XT, GH, info)
    check(XT, GH, info, *out)
    assert set(out[0][out[0][:, 0] >= 0, 3]) == {0, 1}                           # both directions are used


@pytest.mark.parametrize("seed", range(6))
def test_categories(seed):
    XT, GH, info = problem(seed, n=900, cats=(2, 3), missing=0.1, classes_like=False)
    out = grow(XT, GH, info)
    check(XT, GH, info, *out)
    assert 2 in out[0][:, 0]


@pytest.mark.parametrize("seed", range(6))
def test_monotone_rules(seed):
    XT, GH, info = problem(seed, mono=[1, -1, 0, 1, 0, -1], missing=0.1 * (seed % 2), classes_like=seed % 3 > 0)
    out = grow(XT, GH, info)
    check(XT, GH, info, *out)


@pytest.mark.parametrize("seed", range(4))
def test_interaction_limits(seed):
    XT, GH, info = problem(seed)
    groups = np.array([[1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1]], bool)
    out = grow(XT, GH, info, groups=groups)
    check(XT, GH, info, *out, groups=groups)


@pytest.mark.parametrize("seed", range(4))
def test_level_growth_gives_the_same_tree_in_both_orders(seed):
    XT, GH, info = problem(seed, missing=0.1)
    a = grow(XT, GH, info, level=True, depth=4, leaves=16)                       # nearest to the root first
    b = grow(XT, GH, info, level=True, depth=4, leaves=10**6)                    # depth first, few histograms open
    check(XT, GH, info, *a, level=True, depth=4, leaves=16)
    check(XT, GH, info, *b, level=True, depth=4, leaves=10**6)
    leaf = [{tuple(sorted(i[t[v, 7]:t[v, 8]])): round(f[v, 0], 12) for v in range(len(t)) if t[v, 0] < 0} for t, f, i in (a, b)]
    assert leaf[0] == leaf[1]


@pytest.mark.parametrize("slots", [2, 3, 5])
def test_few_histograms_give_the_same_tree(slots):
    XT, GH, info = problem(1, n=900, missing=0.1, classes_like=False)
    GH[:, 0] = np.round(GH[:, 0] * 64) / 64                                      # exact sums, so nothing depends on their order
    a, b = grow(XT, GH, info, leaves=60, depth=9), grow(XT, GH, info, leaves=60, depth=9, slots=slots)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_all_cores_give_the_same_tree_as_one():
    r = np.random.default_rng(0)
    n, p = 90_000, 5
    XT, GH, info = problem(3, n=n, p=p, missing=0.05)
    rows = np.sort(r.permutation(n)[:80_000])
    a = grow(XT, GH, info, rows=rows)
    for least_work in (1, 10 ** 12):                                             # every step on all cores, no step on all cores
        b = grow(XT, GH, info, rows=rows, par=least_work)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    check(XT, GH, info, *b)


def test_limits_of_leaf_size_and_weight():
    XT, GH, info = problem(5, n=400)
    for kw in (dict(min_leaf=30), dict(mcw=6.0), dict(leaves=3), dict(depth=1), dict(gamma=5.0), dict(lam=0.0)):
        out = grow(XT, GH, info, **kw)
        check(XT, GH, info, *out, **kw)


@pytest.mark.parametrize("n,k", [(10, 1), (10, 9), (1000, 800), (5000, 5000)])
def test_drawing_rows(n, k):
    a, b = E.draw(np.random.default_rng(1).random(n, dtype=np.float32), k)
    assert len(a) == k and np.array_equal(np.sort(np.concatenate([a, b])), np.arange(n)) and np.all(np.diff(a) > 0)


@pytest.mark.parametrize("make", [
    lambda r, n: r.standard_normal(n), lambda r, n: np.exp(3 * r.standard_normal(n)), lambda r, n: r.integers(0, 9, n).astype(float),
    lambda r, n: r.standard_cauchy(n) * 1e300, lambda r, n: np.where(r.random(n) < 0.9, 0.0, r.random(n)),
    lambda r, n: np.where(r.random(n) < 0.01, np.inf, r.random(n)), lambda r, n: np.full(n, 3.0)])
def test_binning_equals_a_simple_search(make):
    r = np.random.default_rng(0)
    for n in (300, 20_000):                                                      # without and with the cell table
        X = np.column_stack([make(r, n), make(r, n)])
        X[::7, 1] = np.nan
        with np.errstate(invalid="ignore"):
            cuts = [np.unique(np.quantile(c[np.isfinite(c)], np.linspace(0, 1, m))) for c, m in ((X[:, 0], 60), (X[:, 1], 250))]
        nb = np.array([len(c) + 1 for c in cuts])
        M = np.full((2, max(map(len, cuts))), np.inf)
        for j, c in enumerate(cuts):
            M[j, :len(c)] = c
        XT = E.bin_columns(X, M, nb)
        assert XT.dtype == np.uint8
        for j in range(2):
            want = np.where(np.isnan(X[:, j]), nb[j], np.searchsorted(cuts[j], X[:, j], side="right"))
            assert np.array_equal(XT[j], want)


def test_bins_have_similar_sizes():
    r = np.random.default_rng(0)
    for x in (r.standard_normal(5000), np.where(r.random(5000) < 0.6, 0.0, r.random(5000)), r.integers(0, 700, 5000).astype(float)):
        v, c = np.unique(x, return_counts=True)
        k = E.greedy_cuts(v, c.astype(float), 100)
        size = np.add.reduceat(c, np.concatenate([[0], k]))
        assert len(k) < 100 and np.all(np.diff(k) > 0) and size.sum() == 5000
        small = np.sort(size)[:-1]                                               # all but a possible bin of zeros
        assert len(size) > 60 and small.max() <= 3 * np.median(small)


def test_ranking_gradients():
    """LambdaMART with the 15 best places, against the formula written out in plain Python."""
    r = np.random.default_rng(0)
    size = [1, 2, 7, 30, 12, 40]
    start = np.concatenate([[0], np.cumsum(size)])
    y, F = r.integers(0, 5, sum(size)).astype(float), r.normal(size=(sum(size), 1)) * 3
    y[start[4]:start[5]] = 2.0                                                    # a query without any difference
    F[start[2]:start[3]] = 0.5                                                    # equal scores, as before the first tree
    want = np.zeros((len(y), 2))
    for a, b in zip(start[:-1], start[1:]):
        t, s = y[a:b], F[a:b, 0]
        place = np.empty(b - a, int)
        place[np.argsort(-s, kind="stable")] = np.arange(b - a)
        ideal = sum((2 ** v - 1) / np.log2(i + 2) for i, v in enumerate(sorted(t, reverse=True)[:15]))
        g, total = np.zeros((b - a, 2)), 0.0
        for i in range(b - a):
            for k in range(b - a):
                if t[i] > t[k] and min(place[i], place[k]) < 15:
                    change = (2 ** t[i] - 2 ** t[k]) * abs(1 / np.log2(place[i] + 2) - 1 / np.log2(place[k] + 2)) / ideal
                    if s.min() < s.max():
                        change /= 0.01 + abs(s[i] - s[k])
                    wrong = 1 / (1 + np.exp(s[i] - s[k]))
                    g[i] += -change * wrong, change * wrong * (1 - wrong)
                    g[k] += change * wrong, change * wrong * (1 - wrong)
                    total += 2 * change * wrong
        want[a:b] = g * np.log2(1 + total) / total if total else g
    for least_work in (None, 1):
        GH = np.full((1, len(y), 2), np.nan)
        E.rank_loss(y, F, start, GH, least_work)
        assert np.abs(GH[0] - want).max() < 1e-12
