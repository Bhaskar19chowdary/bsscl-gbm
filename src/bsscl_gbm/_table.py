"""
Everything between the user's data and the numbers that the engine works with: tables of any kind, column names,
categories, missing values, bins, and clear messages when something does not fit.
"""
import warnings

import numpy as np

from . import _engine as E

TOP_CATEGORIES = 254          # the most frequent categories get a code of their own
CUT_ROWS = 200_000            # bins are found on at most this many rows
BLOCK = 65_536                # rows that are converted at once


def is_frame(X):
    return hasattr(X, "columns") and hasattr(X, "dtypes") and hasattr(X, "to_numpy")


def _missing(a):
    """True where a value of a column is missing: None, NaN, NaT, pandas.NA."""
    if a.dtype.kind == "f":
        return np.isnan(a)
    if a.dtype.kind in "biu":
        return np.zeros(len(a), dtype=bool)
    if a.dtype.kind in "mM":
        return np.isnat(a)
    if a.dtype.kind in "US":
        return np.zeros(len(a), dtype=bool)
    out = np.empty(len(a), dtype=bool)
    for i, v in enumerate(a):
        same = v is not None and v == v
        out[i] = not (same is True or same is np.True_)
    return out


def _numbers(a, name):
    """One column as float64, or a message that names the column."""
    if a.dtype.kind in "mM":
        raise TypeError(f"column {name} holds dates; turn them into numbers first")
    if a.dtype.kind == "O":
        a = np.where(_missing(a), np.nan, a)
    try:
        with np.errstate(invalid="ignore", over="ignore"):
            return a.astype(np.float64)
    except TypeError as e:
        raise TypeError(f"column {name}: {e}") from None
    except ValueError as e:
        raise ValueError(f"column {name} holds text ({e}). Name the column in categorical_features, "
                         "or turn it into numbers.") from None


class Table:
    """Checks a table once and hands it out as float64 blocks with codes in place of categories."""

    def __init__(self, X, model="model", names=None, n_features=None, cats=None, fit=False):
        """names, n_features, cats: what the model was trained with; cats = {column: {category: code}}."""
        self.names = None
        if hasattr(X, "toarray") and hasattr(X, "tocsr"):
            X = X.toarray()
        frame = is_frame(X)
        if frame:
            columns = list(X.columns)
            if columns and all(isinstance(c, str) for c in columns):
                self.names = np.asarray(columns, dtype=object)
            elif any(isinstance(c, str) for c in columns):
                raise TypeError("Feature names are only supported if all input features have string names, but your input "
                                f"has {sorted({type(c).__name__ for c in columns})} as feature name / column name types. "
                                "Convert them with X.columns = X.columns.astype(str).")
            self.n, self.p = X.shape
        else:
            given, X = X, np.asarray(X)
            if X.dtype.kind in "US" and not isinstance(given, np.ndarray):
                X = np.asarray(given, dtype=object)    # keep the numbers of a mixed list as numbers
            if X.dtype.kind == "c":
                raise ValueError("Complex data not supported")
            if X.ndim != 2:
                raise ValueError(f"Expected 2D array, got {'scalar' if X.ndim == 0 else f'{X.ndim}D'} array instead. "
                                 "Reshape your data either using array.reshape(-1, 1) if your data has a single feature "
                                 "or array.reshape(1, -1) if it contains a single sample.")
            self.n, self.p = X.shape
        if fit and self.n < 1:
            raise ValueError(f"Found array with 0 sample(s) (shape={(self.n, self.p)}) while a minimum of 1 is required.")
        if self.p < 1:
            raise ValueError(f"Found array with 0 feature(s) (shape={(self.n, self.p)}) while a minimum of 1 is required.")
        if not fit:
            self._same_columns(model, names, n_features)
        self.X, self.frame = X, frame
        self.cats = cats or {}
        self.plain = not frame and not self.cats and X.dtype.kind in "fiub"
        self.ready = X if self.plain and X.dtype == np.float64 and X.flags.c_contiguous else None
        if not fit and not self.plain:
            self.ready = self._codes()

    def _same_columns(self, model, names, n_features):
        if names is not None and self.names is not None and not np.array_equal(names, self.names):
            extra, lost = [sorted(set(a) - set(b)) for a, b in ((self.names, names), (names, self.names))]
            text = "The feature names should match those that were passed during fit.\n"
            text += "".join(f"Feature names unseen at fit time:\n{''.join(f'- {c}' + chr(10) for c in extra[:5])}" if extra else "")
            text += "".join(f"Feature names seen at fit time, yet now missing:\n{''.join(f'- {c}' + chr(10) for c in lost[:5])}" if lost else "")
            if not extra and not lost:
                text += "Feature names must be in the same order as they were in fit.\n"
            raise ValueError(text)
        if self.p != n_features:
            raise ValueError(f"X has {self.p} features, but {model} is expecting {n_features} features as input")
        if names is not None and self.names is None:
            warnings.warn(f"X does not have valid feature names, but {model} was fitted with feature names", stacklevel=4)
        elif names is None and self.names is not None:
            warnings.warn(f"X has feature names, but {model} was fitted without feature names", stacklevel=4)

    # ── columns ──
    def raw(self, j):
        """Column j as it came."""
        if not self.frame:
            return self.X[:, j]
        c = self.X.iloc[:, j]
        if str(c.dtype) == "category":
            c = c.astype(object)
        return c.to_numpy()

    def title(self, j):
        return f"{j} ({self.names[j]!r})" if self.names is not None else str(j)

    def column(self, j, rows=None):
        """Column j as numbers."""
        a = self.raw(j)
        return _numbers(a if rows is None else a[rows], self.title(j))

    def learn_categories(self, columns):
        """Code 0 = most frequent category, 1 = the next one, ... A missing value counts as a category of its own.
        The last code stands for all others."""
        for j in columns:
            a = self.raw(j)
            gone = _missing(a)
            known = a[~gone]
            try:
                values, counts = np.unique(known, return_counts=True)
            except TypeError:                          # text and numbers in one column
                keys, where, counts = np.unique([f"{type(v).__name__} {v!r}" for v in known], return_index=True, return_counts=True)
                values = known[where]
            found = [(-int(c), i, _plain(v)) for i, (v, c) in enumerate(zip(values, counts))]
            if gone.any():
                found.append((-int(gone.sum()), len(found), None))
            found.sort(key=lambda t: t[:2])
            self.cats[j] = {v: k for k, (_, _, v) in enumerate(found[:TOP_CATEGORIES])}
        self.plain = not self.frame and not self.cats and self.X.dtype.kind in "fiub"
        self.ready = None if self.cats else self.ready

    def _codes(self):
        """The whole table as float64 with codes in place of categories."""
        out = np.empty((self.n, self.p))
        for j in range(self.p):
            out[:, j] = encode(self.raw(j), self.cats[j]) if j in self.cats else self.column(j)
        return out

    def blocks(self):
        """(first row, rows as float64) for the whole table; nothing is copied when the data already fit."""
        if self.ready is None and not self.plain:
            self.ready = self._codes()
        if self.ready is not None:
            yield 0, self.ready
            return
        for a in range(0, self.n, BLOCK):
            yield a, np.ascontiguousarray(self.X[a:a + BLOCK], dtype=np.float64)


def _plain(v):
    return v.item() if isinstance(v, np.generic) else v


def encode(a, codes):
    """Codes of one column of categories; len(codes) = all others."""
    out = np.full(len(a), float(len(codes)))
    known = [v for v in codes if v is not None]
    if a.dtype.kind in "fiub" and all(isinstance(v, (int, float, bool)) for v in known):
        order = np.array(sorted(known), dtype=np.float64)
        if len(order):
            k = np.minimum(np.searchsorted(order, a), len(order) - 1)
            hit = order[k] == a
            out[hit] = np.array([codes[v] for v in sorted(known)], dtype=np.float64)[k[hit]]
        if None in codes:
            out[_missing(a)] = codes[None]
        return out
    gone = _missing(a)
    for i, v in enumerate(a):
        if not gone[i]:
            try:
                out[i] = codes.get(_plain(v), len(codes))
            except TypeError:
                pass
    out[gone] = codes.get(None, len(codes))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Bins
# ─────────────────────────────────────────────────────────────────────────────
def find_cuts(x, max_bins, weight=None):
    """Cuts of one column: value < cut goes to the left bin. Each value its own bin if there is room, else bins of
    similar size. A cut lies in the middle between two neighbouring values."""
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.empty(0)
    if weight is None:
        v, c = np.unique(x, return_counts=True)
    else:
        v, where = np.unique(x, return_inverse=True)
        c = np.bincount(where.ravel(), weights=weight)
    k = np.arange(1, len(v)) if len(v) <= max_bins else E.greedy_cuts(v, c.astype(np.float64), max_bins)
    low, high = v[k - 1], v[k]
    with np.errstate(over="ignore", invalid="ignore"):
        mid = low / 2 + high / 2
    return np.where((mid > low) & (mid <= high), mid, high)


def make_bins(table, max_bins, rng, weight=None):
    """(cuts, number of bins) of all columns; categories have one bin each and one for all others."""
    rows = None
    if table.n > CUT_ROWS:
        rows = np.sort(rng.choice(table.n, CUT_ROWS, replace=False, shuffle=False))
    cuts = []
    for j in range(table.p):
        if j in table.cats:
            cuts.append(np.arange(0.5, len(table.cats[j])))
            continue
        x = table.column(j, rows)
        w = None if weight is None else (weight if rows is None else weight[rows])[~np.isnan(x)]
        cuts.append(find_cuts(x, max_bins, w))
    nb = np.array([len(c) + 1 for c in cuts], dtype=np.int64)
    out = np.full((table.p, max(1, int(nb.max()) - 1)), np.inf)
    for j, c in enumerate(cuts):
        out[j, :len(c)] = c
    return out, nb


def to_bins(table, cuts, nb, par=False):
    """Bin codes, one line per column."""
    parts = [(a, E.bin_columns(X, cuts, nb, par)) for a, X in table.blocks()]
    if len(parts) == 1:
        return parts[0][1]
    out = np.empty((table.p, table.n), dtype=parts[0][1].dtype)
    for a, codes in parts:
        out[:, a:a + codes.shape[1]] = codes
    return out
