"""
BSSCL-GBM: histogram gradient boosting for classes, numbers and ranking.

    HybridHistGBMNumbaV1_0_1      finds out by itself whether y holds classes or numbers
    BSSCLClassifier               for classes
    BSSCLRegressor                for numbers
    BSSCLRanker                   for ranking (LambdaMART)

The compiled inner loops are in ``_engine.py``, the handling of tables and categories in ``_table.py``,
saving and export in ``_files.py``.
"""
import numbers
import os
import threading
import time
import warnings
from contextlib import contextmanager

import numba
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import DataConversionWarning, NotFittedError
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets

from . import _engine as E
from . import _files
from ._table import Table, make_bins, to_bins

CLASSES = ("auto", "binary", "binary_focal", "multiclass")
HISTOGRAM_BYTES = 128 * 2 ** 20                # working memory for the histograms of the open leaves
ONE_AT_A_TIME = threading.Lock()               # held by the thread that uses several cores
ONE_CORE_ONLY = False                          # True in a forked process that must not use several cores


def auto_settings(n, p, K):
    """Values for every setting that is left on 'auto'. n rows, p columns, K classes (0 for numbers and ranking)."""
    if K > 10:                                 # many classes need deeper trees and more rounds
        depth = min(8, max(4, int(np.log2(max(n // 8, 8)))))
    else:
        depth = min(6, max(3, int(np.log2(max(n // 10, 8)))))
    if K <= 2:
        rounds = 150
    elif K <= 6:
        rounds = max(150, min(300, n // 10))
    elif K <= 15:
        rounds = max(200, min(400, n // 8))
    else:
        rounds = max(250, min(500, n // 6))
    rate = 0.08 * max(1.0, n / 100_000) ** 0.25           # many rows: larger steps, because the number of rounds stays the same
    return {
        "n_estimators": rounds, "max_depth": depth, "learning_rate": rate, "n_bins": 255, "min_child_weight": 1e-3, "gamma": 0.0,
        "subsample": 0.5 if n > 1_000_000 else 0.75 if n > 20_000 else 0.8,
        "colsample_bytree": 1.0 if p <= 10 else 0.6,
        "max_leaves": 63 if n > 10_000 else 15 if n < 2_000 else 31}


# name: (smallest value, largest value, must be a whole number, may be None)
RANGES = {
    "n_estimators": (1, np.inf, True, False), "max_depth": (1, np.inf, True, True), "learning_rate": (1e-300, np.inf, False, False),
    "n_bins": (2, 65_000, True, False), "reg_lambda": (0, np.inf, False, False), "min_samples_leaf": (1, np.inf, True, False),
    "min_child_weight": (0, np.inf, False, False), "gamma": (0, np.inf, False, False), "subsample": (1e-300, 1, False, False),
    "colsample_bytree": (1e-300, 1, False, False), "max_leaves": (2, np.inf, True, False), "focal_gamma": (0, np.inf, False, False),
    "top_rate": (0, 1, False, False), "other_rate": (0, 1, False, False), "dart_rate": (0, 0.999, False, False),
    "early_stopping_rounds": (1, np.inf, True, True), "scale_pos_weight": (1e-300, np.inf, False, True), "n_jobs": (-np.inf, np.inf, True, True)}
CHOICES = {
    "grow_policy": ("leaf", "level", "depth"), "binning_strategy": ("auto", "standard", "hybrid"), "loss": ("mse", "mae"),
    "device": ("cpu", "cuda"), "sampling_method": ("uniform", "goss"), "boosting_type": ("gbdt", "dart"),
    "objective": (*CLASSES, "regression", "lambdarank")}
AUTO = ("n_estimators", "max_depth", "learning_rate", "n_bins", "min_child_weight", "gamma", "subsample", "colsample_bytree", "max_leaves")


def _after_fork():
    """GNU OpenMP stops a forked process that starts its threads again after the parent has used them."""
    global ONE_CORE_ONLY
    try:
        ONE_CORE_ONLY = numba.threading_layer() == "omp"
    except ValueError:                         # the parent has not used several cores yet
        pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def cores(n_jobs, big):
    """
    Yields True when the work is big enough for several cores and several may be used. When a second Python thread trains
    or predicts at the same time it gets one core: the threads would only disturb each other, and some of numba's
    threading layers stop the whole program then. The number of cores never changes a result.
    """
    if not big or n_jobs == 1 or ONE_CORE_ONLY:
        yield False
        return
    before = numba.get_num_threads()
    if n_jobs is None:
        want = before
    else:
        want = n_jobs if n_jobs > 0 else (os.cpu_count() or 1) + 1 + n_jobs
        want = max(1, min(want, numba.config.NUMBA_NUM_THREADS))
    if want == 1 or not ONE_AT_A_TIME.acquire(blocking=False):
        yield False
        return
    try:
        numba.set_num_threads(want)
        yield True
    finally:
        numba.set_num_threads(before)
        ONE_AT_A_TIME.release()


def looks_like_numbers(y):
    """True when y is a quantity to predict and not a list of classes."""
    if y.dtype.kind not in "fiu":
        return False
    if y.dtype.kind == "f" and np.any(y != np.floor(y)):
        return True
    different = len(np.unique(y))
    if different > 20 and different > 0.5 * len(y):
        warnings.warn(f"y has {different} different whole numbers in {len(y)} rows, so it is treated as a number to predict. "
                      "If these are classes, use objective='multiclass'.", stacklevel=3)
        return True
    return False


def softmax(F):
    p = np.exp(F - F.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def _has_classes(self):
    return self._estimator_type == "classifier"


class HybridHistGBMNumbaV1_0_1(BaseEstimator):
    """
    Histogram gradient boosting, compiled with Numba.

    y decides what is trained: two classes (sigmoid, one tree per round), more classes (softmax, one tree per class
    and round) or a number (squared error). ``objective`` can fix the choice. Every setting on 'auto' is chosen from
    the number of rows, columns and classes; ``params_`` holds the values that were used.

    A setting never does nothing: a wrong name or value gives an error that lists what is allowed.

    Parameters
    ----------
    n_estimators : int or 'auto'
        Number of rounds. 'auto' = 150, and up to 500 for many classes.
    max_depth : int, None or 'auto'
        Largest depth of a tree; None = no limit. 'auto' = 3 to 6 (up to 8 for more than 10 classes), growing with the rows.
    learning_rate : float or 'auto'
        'auto' = 0.08, and more above 100,000 rows (0.14 for a million).
    n_bins : int or 'auto'
        Largest number of bins per column. 'auto' = 255, which fits into 8 bits together with the bin for missing values.
    reg_lambda : float
        L2 penalty on the leaf values.
    min_samples_leaf : int
        Smallest number of rows in a leaf.
    min_child_weight : float or 'auto'
        Smallest sum of hessians in a leaf. 'auto' = 0.001.
    gamma : float or 'auto'
        Smallest loss reduction of a split. 'auto' = 0.
    subsample : float or 'auto'
        Share of the rows for each round. 'auto' = 0.8, 0.75 above 20,000 rows and 0.5 above 1,000,000 rows.
    colsample_bytree : float or 'auto'
        Share of the columns for each round, at least two. 'auto' = 1.0 up to 10 columns, else 0.6.
    class_weight : 'balanced_sqrt', 'balanced', dict or None
        'balanced_sqrt' = (n / (classes * n_class)) ** 0.35, 'balanced' = the same with power 1, a dict gives the weight
        of each class (1 for classes that are not listed).
    grow_policy : 'leaf', 'level' or 'depth'
        'leaf' always splits the leaf with the largest gain. 'level' and 'depth' (the same) split level by level.
    max_leaves : int or 'auto'
        Largest number of leaves. 'auto' = 15, 31 or 63 (from 2,000 and 10,000 rows on); no limit for level growth.
    binning_strategy : 'auto', 'standard' or 'hybrid'
        Kept for older programs. All give the same bins; the fastest search is always used.
    monotone_constraints : list or dict or None
        1 = the prediction may only rise with this column, -1 = only fall, 0 = free. One entry per column, or
        {column: direction}.
    categorical_features : list or None
        Columns (positions or names) that hold categories: text or numbers. The 254 most frequent ones are used one by
        one, all others together. Pandas columns of type 'category' are found without being listed.
    early_stopping_rounds : int or None
        Stop when the loss on ``eval_set`` has not improved for this many rounds, and keep the best round.
    verbose : bool or int
    random_state : int, RandomState, Generator or None
    objective : 'auto', 'binary', 'binary_focal', 'multiclass', 'regression', 'lambdarank' or a function
        A function is used like ``custom_objective``.
    focal_gamma : float
        Strength of the focal loss (objective='binary_focal').
    loss : 'mse' or 'mae'
        For numbers: squared or absolute error.
    device : 'cpu'
    sampling_method : 'uniform' or 'goss'
        'goss' keeps the ``top_rate`` rows with the largest gradients and draws ``other_rate`` of all rows from the rest.
    top_rate, other_rate : float
    scale_pos_weight : float or None
        Two classes: weight of the second class; replaces ``class_weight``.
    custom_objective : function or None
        f(y, score) -> (gradient, hessian). Classes arrive as 0 .. K-1; for K > 2 classes score, gradient and hessian
        have K columns.
    boosting_type : 'gbdt' or 'dart'
        'dart' leaves out a share ``dart_rate`` of the older trees in every round (Rashmi and Gilad-Bachrach, 2015).
    dart_rate : float
    interaction_constraints : list of lists or None
        Columns may only work together in one branch when they share a group. Columns in no group work alone.
    n_jobs : int or None
        Number of cores; None = all, -1 = all, -2 = all but one. It never changes a result. Small steps, a second thread
        that trains at the same time and forked processes use one core.

    Attributes
    ----------
    classes_ : ndarray
        The classes, sorted.
    n_features_in_ : int
        Number of columns seen during fit.
    feature_names_in_ : ndarray
        Names of the columns seen during fit, when X has names that are all text.
    params_ : dict
        The value of every setting that was used.
    feature_importances_, feature_split_counts_ : ndarray
        Share of the total gain, and number of splits, of every column.
    best_iteration_ : int
        Best round on the validation data (counted from 0), or the last round.
    n_trees_fitted_ : int
    times_ : dict
        Milliseconds of the last binning, training and prediction.
    train_loss_history_, val_loss_history_ : list
        Log loss, mean squared or absolute error, or NDCG after every round.
    """

    def __init__(self, n_estimators="auto", max_depth="auto", learning_rate="auto", n_bins="auto", reg_lambda=3.0,
                 min_samples_leaf=5, min_child_weight="auto", gamma="auto", subsample="auto", colsample_bytree="auto",
                 class_weight="balanced_sqrt", grow_policy="leaf", max_leaves="auto", binning_strategy="auto",
                 monotone_constraints=None, categorical_features=None, early_stopping_rounds=None, verbose=True,
                 random_state=None, objective="auto", focal_gamma=2.0, loss="mse", device="cpu",
                 sampling_method="uniform", top_rate=0.2, other_rate=0.1, scale_pos_weight=None, custom_objective=None,
                 boosting_type="gbdt", dart_rate=0.1, interaction_constraints=None, n_jobs=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_bins = n_bins
        self.reg_lambda = reg_lambda
        self.min_samples_leaf = min_samples_leaf
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.class_weight = class_weight
        self.grow_policy = grow_policy
        self.max_leaves = max_leaves
        self.binning_strategy = binning_strategy
        self.monotone_constraints = monotone_constraints
        self.categorical_features = categorical_features
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose
        self.random_state = random_state
        self.objective = objective
        self.focal_gamma = focal_gamma
        self.loss = loss
        self.device = device
        self.sampling_method = sampling_method
        self.top_rate = top_rate
        self.other_rate = other_rate
        self.scale_pos_weight = scale_pos_weight
        self.custom_objective = custom_objective
        self.boosting_type = boosting_type
        self.dart_rate = dart_rate
        self.interaction_constraints = interaction_constraints
        self.n_jobs = n_jobs

    # ─────────────────────────────────────────────────────────────────────
    # What scikit-learn wants to know
    # ─────────────────────────────────────────────────────────────────────
    @property
    def _estimator_type(self):
        task = getattr(self, "_task", None)
        if task is None:
            task = {"regression": "numbers", "lambdarank": "ranking"}.get(self.objective if isinstance(self.objective, str) else None,
                                                                          "numbers" if self.loss == "mae" else "classes")
        return {"classes": "classifier", "numbers": "regressor", "ranking": None}[task]

    def __sklearn_tags__(self):
        from sklearn.utils import ClassifierTags, RegressorTags
        tags = super().__sklearn_tags__()
        kind = self._estimator_type
        tags.estimator_type = kind
        tags.classifier_tags = ClassifierTags() if kind == "classifier" else None
        tags.regressor_tags = RegressorTags() if kind == "regressor" else None
        tags.target_tags.required = True
        tags.input_tags.allow_nan = tags.input_tags.sparse = True
        return tags

    def _more_tags(self):                       # scikit-learn before 1.6
        return {"allow_nan": True, "requires_y": True}

    # ─────────────────────────────────────────────────────────────────────
    # Checks
    # ─────────────────────────────────────────────────────────────────────
    def _check_settings(self):
        for name, (low, high, whole, none) in RANGES.items():
            v = getattr(self, name)
            if (v is None and none) or (isinstance(v, str) and v == "auto" and name in AUTO):
                continue
            kind = numbers.Integral if whole else numbers.Real
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, kind) or not low <= v <= high:
                low = 0 if low == 1e-300 else low
                size = f"above {low}" if RANGES[name][0] == 1e-300 else f"at least {low}" if low > -np.inf else ""
                size += f" and at most {high}" if high < np.inf else ""
                raise ValueError(f"{name} must be a{' whole' if whole else ''} number {size}".rstrip()
                                 + (", or 'auto'" if name in AUTO else "") + (", or None" if none else "") + f"; got {v!r}")
        for name, allowed in CHOICES.items():
            v = getattr(self, name)
            if not (name == "objective" and callable(v)) and not (isinstance(v, str) and v in allowed):
                raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}"
                                 + (" or a function" if name == "objective" else "") + f"; got {v!r}")
        if self.custom_objective is not None and not callable(self.custom_objective):
            raise ValueError("custom_objective must be a function f(y, score) -> (gradient, hessian)")
        if self.n_jobs == 0:
            raise ValueError("n_jobs must not be 0; use None for all cores or 1 for one core")
        if self.sampling_method == "goss" and not 0 < self.top_rate + self.other_rate <= 1:
            raise ValueError("top_rate + other_rate must be above 0 and at most 1")
        if self.device == "cuda":
            warnings.warn("CUDA is not available any more: it was slower than one processor. Training runs with device='cpu'.", stacklevel=3)

    def _check_target(self, y, n):
        """y as a clean one-dimensional array."""
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        y = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            warnings.warn("A column-vector y was passed when a 1d array was expected. Please change the shape of y to "
                          "(n_samples, ), for example using ravel().", DataConversionWarning, stacklevel=4)
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError(f"y should be a 1d array, got an array of shape {y.shape} instead.")
        if len(y) != n:
            raise ValueError(f"Found input variables with inconsistent numbers of samples: [{n}, {len(y)}]")
        if y.dtype.kind == "O" and len(y) and all(isinstance(v, (numbers.Real, np.bool_)) for v in y):
            y = np.array(y.tolist())
        if y.dtype.kind == "c":
            raise ValueError("Complex data not supported")
        if y.dtype.kind == "f":
            if np.isnan(y).any():
                raise ValueError("Input y contains NaN.")
            if np.isinf(y).any():
                raise ValueError("Input y contains infinity or a value too large for dtype('float64').")
        elif y.dtype.kind == "O" and any(v is None or v != v for v in y):
            raise ValueError("Input y contains NaN.")
        return y

    @staticmethod
    def _check_weights(w, n):
        if w is None:
            return None
        w = np.asarray(w, dtype=np.float64)
        if w.ndim == 0:
            return np.full(n, float(w))
        if w.ndim != 1:
            raise ValueError("Sample weights must be 1D array or scalar")
        if len(w) != n:
            raise ValueError(f"sample_weight.shape == {w.shape}, expected {(n,)}!")
        if not np.isfinite(w).all() or (w < 0).any() or not w.any():
            raise ValueError("sample_weight must hold finite numbers of at least 0, and the weights must not all be zero")
        return w

    @staticmethod
    def _check_groups(group, n, name="group"):
        if group is None:
            raise ValueError(f"{name} (the number of rows of every query) is required for objective='lambdarank'")
        group = np.asarray(group, dtype=np.int64).ravel()
        if (group < 1).any() or group.sum() != n:
            raise ValueError(f"{name} must hold the number of rows of every query; its sum is {group.sum()}, but there are {n} rows")
        return np.concatenate([[0], np.cumsum(group)])

    def _place(self, column, table, what):
        """Position of a column that is given by position or by name."""
        if isinstance(column, str):
            if table.names is None or column not in table.names:
                raise ValueError(f"{what}: there is no column {column!r}")
            return int(np.flatnonzero(table.names == column)[0])
        if isinstance(column, (bool, np.bool_)) or not isinstance(column, numbers.Integral) or not -table.p <= column < table.p:
            raise ValueError(f"{what}: {column!r} is no column of a table with {table.p} columns")
        return int(column) % table.p

    def _check_columns(self, table):
        """Categories, monotone directions and interaction groups, by position."""
        cats = [] if self.categorical_features is None else [self._place(c, table, "categorical_features") for c in np.atleast_1d(np.asarray(self.categorical_features, dtype=object))]
        if self.categorical_features is None and table.frame:
            cats = [j for j, t in enumerate(table.X.dtypes) if str(t) == "category"]
        table.learn_categories(sorted(set(cats)))

        mono, given = np.zeros(table.p, dtype=np.int64), self.monotone_constraints
        if given is not None:
            if isinstance(given, dict):
                pairs = [(self._place(c, table, "monotone_constraints"), d) for c, d in given.items()]
            else:
                pairs = list(enumerate(given))
                if len(pairs) != table.p:
                    raise ValueError(f"monotone_constraints length ({len(pairs)}) must match n_features ({table.p})")
            for j, d in pairs:
                if d not in (-1, 0, 1):
                    raise ValueError(f"monotone_constraints must be -1, 0 or 1; got {d!r}")
                if d and j in table.cats:
                    warnings.warn(f"column {table.title(j)} holds categories, which have no order: its monotone rule is not used", stacklevel=3)
                    continue
                mono[j] = d

        groups = np.zeros((0, table.p), dtype=bool)
        if self.interaction_constraints is not None:
            groups = np.zeros((len(self.interaction_constraints), table.p), dtype=bool)
            for g, group in enumerate(self.interaction_constraints):
                groups[g, [self._place(c, table, "interaction_constraints") for c in group]] = True
            alone = np.flatnonzero(~groups.any(axis=0))
            groups = np.vstack([groups, np.eye(table.p, dtype=bool)[alone]])
        return mono, groups

    # ─────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────
    def fit(self, X, y, group=None, X_val=None, y_val=None, group_val=None, eval_set=None, sample_weight=None):
        """
        Train the model.

        Parameters
        ----------
        X : array, DataFrame, sparse matrix or list of shape (rows, columns)
            NaN and None are missing values; the best direction for them is learned at every split.
        y : classes (numbers or text), or a number for every row
        group : for ranking: the number of rows of every query, in the order of the rows
        eval_set : [(X_val, y_val)]
            Validation data for ``val_loss_history_`` and early stopping. X_val, y_val and group_val do the same.
        sample_weight : one weight per row, or None

        Returns
        -------
        self
        """
        self._check_settings()
        clock = time.perf_counter()
        table = Table(X, fit=True)
        n, p = table.n, table.p
        y = self._check_target(y, n)
        given = self._check_weights(sample_weight, n)
        mono, groups = self._check_columns(table)
        own = self.custom_objective or (self.objective if callable(self.objective) else None)

        # ── classes, numbers or ranking? ──
        aim = "auto" if callable(self.objective) else self.objective
        if aim == "lambdarank":
            task = "ranking"
        elif aim == "regression" or (aim == "auto" and (self.loss == "mae" or looks_like_numbers(y))):
            task = "numbers"
        else:
            task = "classes"
            check_classification_targets(y)
        if self.loss == "mae" and task != "numbers":
            raise ValueError("loss='mae' only works for numbers (objective='regression')")
        for name in ("classes_", "feature_names_in_"):
            self.__dict__.pop(name, None)
        labels = None
        if task == "classes":
            labels, y = np.unique(y, return_inverse=True)
            y = y.ravel().astype(np.int64)
            if aim in ("binary", "binary_focal") and len(labels) > 2:
                raise ValueError(f"objective={aim!r} needs two classes, but y has {len(labels)}")
        else:
            y = y.astype(np.float64)
        K = len(labels) if labels is not None else 0
        if self.scale_pos_weight is not None and K != 2:
            raise ValueError("scale_pos_weight only works with two classes; use class_weight={class: weight} or sample_weight")
        start = self._check_groups(group, n) if task == "ranking" else None
        if group is not None and task != "ranking":
            warnings.warn("group is only used with objective='lambdarank'", stacklevel=2)
        if task == "ranking" and (y < 0).any():
            raise ValueError("ranking needs relevance grades of at least 0 in y")

        # ── validation data ──
        val = None
        if eval_set is not None and len(eval_set):
            pair = eval_set if isinstance(eval_set, tuple) and len(eval_set) == 2 and not isinstance(eval_set[0], tuple) else eval_set[0]
            X_val, y_val = pair[0], pair[1]
        if X_val is not None and y_val is not None:
            vt = Table(X_val, type(self).__name__, table.names, p, table.cats)
            vy = self._check_target(y_val, vt.n)
            if labels is not None:
                place = np.minimum(np.searchsorted(labels, vy), K - 1)
                if (labels[place] != vy).any():
                    raise ValueError(f"y_val holds classes that are not in y: {sorted(set(vy[labels[place] != vy].tolist()))[:5]}")
                vy = place.astype(np.int64)
            else:
                vy = vy.astype(np.float64)
            val = vt, vy, self._check_groups(group_val, vt.n, "group_val") if task == "ranking" else None
        elif self.early_stopping_rounds is not None:
            warnings.warn("early_stopping_rounds needs eval_set=[(X_val, y_val)]; all rounds are trained", stacklevel=2)

        # ── settings ──
        params = {k: getattr(self, k) for k in (*RANGES, *CHOICES) if not callable(getattr(self, k))}
        auto = auto_settings(n, p, K)
        params.update({k: auto[k] for k in AUTO if isinstance(params[k], str)})
        level = self.grow_policy != "leaf"
        depth = 64 if params["max_depth"] is None else int(params["max_depth"])
        leaves = int(min(2 ** 31 if level and self.max_leaves == "auto" else params["max_leaves"], 2 ** 31))
        rng = self.random_state
        if not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(rng.randint(2 ** 31) if isinstance(rng, np.random.RandomState) else rng)

        # ── weights ──
        w = np.ones(n) if given is None else given.copy()
        if task == "classes":
            w *= self._class_weights(y, labels, w)[y]

        self._task, self.objective_ = task, aim if aim != "auto" else {"classes": "multiclass" if K > 2 else "binary", "numbers": "regression"}[task]
        self.n_features_in_, self.n_classes_ = p, max(K, 1)
        if table.names is not None:
            self.feature_names_in_ = table.names
        if labels is not None:
            self.classes_ = labels
        self.params_, self._cats = params, table.cats
        self.train_loss_history_, self.val_loss_history_, self._trees = [], [], []
        self.best_iteration_ = 0
        self.times_ = {"binning": 0.0, "training": 0.0, "inference": 0.0}
        self._base = self._start_value(task, y, w, K, own)

        with cores(self.n_jobs, n * p > E.PAR_WORK) as par:
            work = E.least_work() if par else None
            heavier = None
            if self.scale_pos_weight is not None:
                heavier = np.where(y == 1, float(self.scale_pos_weight), 1.0)
            self._cuts, self._nb = make_bins(table, int(params["n_bins"]), rng, heavier)
            XT = to_bins(table, self._cuts, self._nb, work)
            if val is not None:
                val = to_bins(val[0], self._cuts, self._nb, work), val[1], val[2]
            self.times_["binning"] = (time.perf_counter() - clock) * 1000
            clock = time.perf_counter()
            if self.verbose:
                self._say_start(n, params, leaves)
            if K != 1:                          # nothing to learn from a single class
                self._boost(XT, y, w, given, start, val, own, mono, groups, params, depth, leaves, level, rng, work)
        self.times_["training"] = (time.perf_counter() - clock) * 1000
        self._finish()
        if self.verbose:
            print(f"  Training complete: {self.n_trees_fitted_} trees, binning {self.times_['binning']:.0f} ms, "
                  f"training {self.times_['training']:.0f} ms" + (f", best round {self.best_iteration_ + 1}" if val is not None else ""))
        return self

    def _class_weights(self, y, labels, w):
        """One weight per class."""
        K, c = len(labels), self.class_weight
        if self.scale_pos_weight is not None:
            return np.array([1.0, float(self.scale_pos_weight)])
        if c is None:
            return np.ones(K)
        if isinstance(c, dict):
            known = labels.tolist()
            strange = [k for k in c if k not in known]
            if strange:
                raise ValueError(f"class_weight holds classes that are not in y: {strange}")
            return np.array([float(c.get(k, 1.0)) for k in known])
        if c not in ("balanced", "balanced_sqrt"):
            raise ValueError(f"class_weight must be 'balanced_sqrt', 'balanced', a dict or None; got {c!r}")
        size = np.bincount(y, weights=w, minlength=K)
        return (size.sum() / (K * np.maximum(size, 1e-300))) ** (0.35 if c == "balanced_sqrt" else 1.0)

    def _start_value(self, task, y, w, K, own):
        """Score of every class before the first tree."""
        if task == "ranking":
            return np.zeros(1)
        if task == "numbers":
            if self.loss == "mae" and own is None:
                order = np.argsort(y, kind="stable")
                half = np.searchsorted(np.cumsum(w[order]), 0.5 * w.sum())
                return np.array([np.median(y) if (w == w[0]).all() else y[order[min(half, len(y) - 1)]]])
            return np.array([np.average(y, weights=w)])
        if K == 2:
            p = np.clip(np.average(y, weights=w), 1e-7, 1 - 1e-7)
            return np.array([np.log(p / (1 - p))])
        return np.zeros(K)

    def _boost(self, XT, y, w, given, start, val, own, mono, groups, params, depth, leaves, level, rng, work):
        """The boosting rounds. work = least work that is worth several cores, None for one core."""
        task, K, (p, n) = self._task, len(self._base), XT.shape
        nb, is_cat = self._nb, np.array([j in self._cats for j in range(p)], dtype=np.int64)
        lr, rounds = float(params["learning_rate"]), int(params["n_estimators"])
        dart, goss = self.boosting_type == "dart" and self.dart_rate > 0, self.sampling_method == "goss"
        mae = task == "numbers" and self.loss == "mae" and own is None
        focal = float(self.focal_gamma) if self.objective_ == "binary_focal" else 0.0
        rows = n if goss or params["subsample"] == 1 else max(1, int(n * params["subsample"]))
        columns = min(p, max(2, int(p * params["colsample_bytree"] + 0.5)))

        # ── working memory ──
        total = int((nb + 1).sum())
        most = min(leaves, 2.0 ** min(depth, 40), rows // self.min_samples_leaf + 1)
        if level and leaves >= 2.0 ** min(depth, 40):
            most = min(most, depth + 1)
        slots = int(max(2, min(most + 1, HISTOGRAM_BYTES // (24 * total))))
        hist, occ = np.empty((slots, total, 3)), np.empty((slots, total), dtype=np.uint16)
        buf, gh, GH = np.empty((2, n), dtype=np.int32), np.empty((n, 2)), np.empty((K, n, 2))
        everything, nothing = np.arange(n, dtype=np.int32), np.empty(0, dtype=np.int32)
        info = np.zeros((columns, 5), dtype=np.int64)
        F = np.tile(self._base, (n, 1))
        if val is not None:
            VT, vy, vstart = val
            VF, vrows = np.tile(self._base, (VT.shape[1], 1)), np.arange(VT.shape[1], dtype=np.int32)
        better, best, since = (np.greater if task == "ranking" else np.less), None, 0
        gamma, again = float(params["gamma"]), 0.0
        limits = float(self.min_samples_leaf), max(float(params["min_child_weight"]), 1e-10), float(self.reg_lambda), gamma

        def loss_of(F_, y_, start_, GH_=None):
            """Mean loss (NDCG for ranking) of the scores; also fills the gradients when GH_ is given."""
            fill = np.empty((K, len(y_), 2)) if GH_ is None else GH_
            weight = w if GH_ is not None else np.ones(len(y_))
            if task == "classes":
                return E.class_loss(y_, F_, weight, focal, fill, work)
            if task == "numbers":
                return E.number_loss(y_, F_, weight, self.loss == "mae", fill)
            if GH_ is not None:
                E.rank_loss(y_, F_, start_, GH_, work)
                if given is not None:
                    GH_ *= w[None, :, None]
            return E.ndcg(y_, F_, start_)

        for m in range(rounds + 1):
            if work and time.perf_counter() > again:       # are the other cores still free? takes 3 % of the time at most
                clock = time.perf_counter()
                work = E.least_work()
                again = time.perf_counter() + max(0.1, 30 * (time.perf_counter() - clock))
            # ── loss of the model so far, and gradients for the next trees ──
            dropped = []
            if dart and 0 < m < rounds:
                dropped = np.flatnonzero(rng.random(m) < self.dart_rate).tolist() or [int(rng.integers(m))]
                self.train_loss_history_.append(loss_of(F, y, start))
                for i in dropped:
                    for k, scale, ti, tf, _ in self._trees[i * K:(i + 1) * K]:
                        E.add_rows(XT, everything, ti, tf, nb, is_cat, F, k, -scale, work)
            now = loss_of(F, y, start, GH)
            if m > 0 and not dropped:
                self.train_loss_history_.append(now)
            if m > 0 and self.verbose and (m % 20 == 0 or m == 1 or m == rounds):
                self._say_round(m, rounds, self.train_loss_history_[-1])
            if m == rounds or (m > 0 and since == self.early_stopping_rounds):
                break
            if own is not None:
                self._own_gradients(own, y, F, GH, given)

            # ── rows and columns of this round ──
            others = nothing
            if goss:
                chosen, others = self._goss(GH, rng)
            elif rows < n:
                chosen, others = E.draw(rng.random(n, dtype=np.float32), rows)
            else:
                chosen = everything
            feats = np.sort(rng.permutation(p)[:columns]) if columns < p else np.arange(p)
            info[:, 0], info[:, 2], info[:, 3], info[:, 4] = feats, nb[feats], is_cat[feats], mono[feats]
            info[1:, 1] = np.cumsum(nb[feats] + 1)[:-1]

            # ── one tree per class ──
            keep = 1 / (1 + lr)                 # DART: new and left-out trees together must not overshoot
            size = lr * keep if dropped else lr
            for k in range(K):
                idx = chosen.copy()
                ti, tf, deep = E.grow_tree(XT, GH[k], idx, info, groups, leaves, depth, *limits, level, hist, occ, buf, gh, work)
                if mae:
                    E.median_leaves(ti, tf, idx, y - F[:, 0], w if given is not None else np.empty(0))
                E.add_leaves(ti, tf, idx, F, k, size)
                E.add_rows(XT, others, ti, tf, nb, is_cat, F, k, size, work)
                if val is not None:
                    E.add_rows(VT, vrows, ti, tf, nb, is_cat, VF, k, size, work)
                self._trees.append((k, size, ti[:, :7 if self._cats else 4].copy(), tf[:, :3].copy(), deep))
            for i in dropped:                   # put the left-out trees back, a little smaller
                for q in range(i * K, (i + 1) * K):
                    k, scale, ti, tf, deep = self._trees[q]
                    self._trees[q] = (k, scale * keep, ti, tf, deep)
                    E.add_rows(XT, everything, ti, tf, nb, is_cat, F, k, scale * keep, work)
                    if val is not None:
                        E.add_rows(VT, vrows, ti, tf, nb, is_cat, VF, k, scale * (keep - 1), work)

            # ── validation ──
            if val is not None:
                now = loss_of(VF, vy, vstart)
                self.val_loss_history_.append(now)
                since += 1
                if best is None or better(now, best):
                    best, since, self.best_iteration_ = now, 0, m
                    if dart and self.early_stopping_rounds is not None:
                        snapshot = [t[1] for t in self._trees]

        if val is None:
            self.best_iteration_ = len(self._trees) // K - 1
        elif self.early_stopping_rounds is not None:
            self._trees = self._trees[:(self.best_iteration_ + 1) * K]
            if dart:                            # later rounds made older trees smaller: undo that
                self._trees = [(k, s, *rest) for (k, _, *rest), s in zip(self._trees, snapshot)]
            if self.verbose:
                print(f"  Best round on the validation data: {self.best_iteration_ + 1}")

    def _own_gradients(self, own, y, F, GH, given):
        g, h = own(y, F[:, 0].copy() if F.shape[1] == 1 else F.copy())
        for i, a in enumerate((g, h)):
            a = np.asarray(a, dtype=np.float64)
            if a.shape != (F[:, 0].shape if F.shape[1] == 1 else F.shape):
                raise ValueError(f"custom objective: the {('gradient', 'hessian')[i]} has shape {a.shape}, expected "
                                 f"{F[:, 0].shape if F.shape[1] == 1 else F.shape}")
            if not np.isfinite(a).all():
                raise ValueError(f"custom objective: the {('gradient', 'hessian')[i]} holds NaN or infinity")
            GH[:, :, i] = a.reshape(F.shape).T
        if given is not None:
            GH *= given[None, :, None]

    def _goss(self, GH, rng):
        """Rows with large gradients, and a random part of the others with a larger weight. Changes GH."""
        n = GH.shape[1]
        size = np.abs(GH[:, :, 0]).max(axis=0)
        top, extra = max(1, int(n * self.top_rate)), max(1, int(n * self.other_rate))
        order = np.argpartition(-size, min(top, n - 1))
        rest = order[top:]
        rest = rng.permutation(rest)[:extra]
        GH[:, rest] *= (1.0 - self.top_rate) / self.other_rate if self.other_rate > 0 else 1.0
        used = np.zeros(n, dtype=bool)
        used[order[:top]] = used[rest] = True
        return np.flatnonzero(used).astype(np.int32), np.flatnonzero(~used).astype(np.int32)

    def _finish(self):
        """Everything that follows from the trees."""
        K = len(self._base)
        gain, count = np.zeros(self.n_features_in_), np.zeros(self.n_features_in_, dtype=np.int64)
        for _, _, ti, tf, _ in self._trees:
            split = ti[:, 0] >= 0
            np.add.at(gain, ti[split, 0], tf[split, 1])
            np.add.at(count, ti[split, 0], 1)
        self.feature_importances_ = gain / gain.sum() if gain.sum() > 0 else gain
        self.feature_split_counts_ = count
        self.n_trees_fitted_ = len(self._trees)
        self.base_score_ = float(self._base[0]) if K == 1 and self._task == "classes" else 0.0
        self.init_score_ = float(self._base[0]) if self._task != "classes" else 0.0
        self._pack = _files.pack(self._trees, self._cuts, self._nb, self._cats)

    def _say_start(self, n, params, leaves):
        kind = {"numbers": "numbers", "ranking": "ranking (LambdaMART)"}.get(self._task, f"{self.n_classes_} classes")
        used = ", ".join(f"{k}={params[k]:g}" for k in AUTO if params[k] is not None and k != "max_leaves")
        print(f"\n  BSSCL-GBM: {kind}, {n} rows, {self.n_features_in_} columns\n  {used}, max_leaves={'no limit' if leaves >= 2 ** 31 else leaves}")

    def _say_round(self, m, rounds, loss):
        text = f"  round {m:>4}/{rounds}  train {loss:.6f}"
        print(text + (f"  validation {self.val_loss_history_[-1]:.6f}" if self.val_loss_history_ else ""))

    # ─────────────────────────────────────────────────────────────────────
    # Prediction
    # ─────────────────────────────────────────────────────────────────────
    def __sklearn_is_fitted__(self):
        return hasattr(self, "_trees")

    def _blocks(self, X):
        """The table in blocks of float64 rows, checked against the training data."""
        if not hasattr(self, "_trees"):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. Call 'fit' with appropriate "
                                 "arguments before using this estimator.")
        if (type(X) is np.ndarray and X.ndim == 2 and X.dtype == np.float64 and X.shape[1] == self.n_features_in_
                and X.flags.c_contiguous and not self._cats and "feature_names_in_" not in self.__dict__):
            return len(X), ((0, X),)            # nothing to check: keeps single rows fast
        table = Table(X, type(self).__name__, getattr(self, "feature_names_in_", None), self.n_features_in_, self._cats)
        return table.n, table.blocks()

    def _scores(self, X):
        """Raw score of every row and class."""
        n, blocks = self._blocks(X)
        clock = time.perf_counter()
        F = np.empty((n, len(self._base)))
        F[:] = self._base
        with cores(self.n_jobs, n > 512 and n * len(self._trees) > 4 * E.PAR_WORK) as par:
            for a, B in blocks:
                E.score(B, self._pack, F[a:a + len(B)], par)
        self.times_["inference"] = (time.perf_counter() - clock) * 1000
        return F

    @available_if(_has_classes)
    def predict_proba(self, X):
        """Probability of every class, in the order of ``classes_``."""
        F = self._scores(X)
        if len(self.classes_) == 1:
            return np.ones((len(F), 1))
        if F.shape[1] > 1:
            return softmax(F)
        p = 1.0 / (1.0 + np.exp(-np.clip(F, -500.0, 500.0)))
        return np.hstack([1.0 - p, p])

    def predict(self, X):
        """Class or number for every row; for ranking the score."""
        F = self._scores(X)
        if self._task != "classes":
            return F[:, 0]
        if F.shape[1] > 1:
            return self.classes_[F.argmax(axis=1)]
        return self.classes_[(F[:, 0] > 0).astype(np.int64) if len(self.classes_) > 1 else np.zeros(len(F), dtype=np.int64)]

    def predict_contributions(self, X):
        """
        How much each column moves the raw score of each row: the change of the node value along the path of the row
        (Saabas method, not exact Shapley values). Shape (rows, columns + 1); the last column holds the start value.
        Each line adds up to the raw score. For more than two classes: a list with one such matrix per class.
        """
        n, blocks = self._blocks(X)
        out = np.zeros((len(self._base), n, self.n_features_in_ + 1))
        out[:, :, -1] = self._base[:, None]
        with cores(self.n_jobs, n > 512 and n * len(self._trees) > E.PAR_WORK) as par:
            for a, B in blocks:
                E.path_contributions(B, self._pack[:-1], out[:, a:a + len(B)], par)
        return out[0] if len(out) == 1 else list(out)

    def predict_batch_parallel(self, X, n_workers=4, batch_size=10000):
        """The same as ``predict``, which already uses all cores. n_workers and batch_size are kept for older programs:
        separate processes had to load the model again and were 2 to 15 times slower."""
        return self.predict(X)

    def predict_proba_batch_parallel(self, X, n_workers=4, batch_size=10000):
        """The same as ``predict_proba``; see ``predict_batch_parallel``."""
        return self.predict_proba(X)

    def score(self, X, y, sample_weight=None):
        """Accuracy for classes, R² for numbers, mean NDCG over one query for ranking."""
        from sklearn.metrics import accuracy_score, r2_score
        guess = self.predict(X)
        if self._task == "classes":
            return float(accuracy_score(y, guess, sample_weight=sample_weight))
        if self._task == "numbers":
            return float(r2_score(y, guess, sample_weight=sample_weight))
        return float(E.ndcg(np.asarray(y, dtype=np.float64), guess[:, None], np.array([0, len(guess)])))

    # ─────────────────────────────────────────────────────────────────────
    # Tools
    # ─────────────────────────────────────────────────────────────────────
    def cross_val_score(self, X, y, cv=5, scoring=None, groups=None, random_state=None):
        """
        Cross-validation with all settings of this model.

        scoring : 'accuracy', 'f1', 'precision', 'recall', 'roc_auc', 'log_loss', 'mcc' for classes,
            'r2', 'mse', 'mae' for numbers, 'ndcg' for ranking. None = 'f1', 'r2' or 'ndcg'.
        groups : for ranking: the number of rows of every query. Queries are never divided.

        Returns an array with one score per fold.
        """
        from sklearn import metrics as M
        from sklearn.base import clone
        from sklearn.model_selection import KFold, StratifiedKFold

        table = Table(X, fit=True)
        X = X.reset_index(drop=True) if table.frame else table.X
        y = self._check_target(y, table.n)
        take = (lambda i: X.iloc[i]) if table.frame else (lambda i: X[i])
        aim = "auto" if callable(self.objective) else self.objective
        ranking = aim == "lambdarank"
        values = not ranking and (aim == "regression" or (aim == "auto" and (self.loss == "mae" or looks_like_numbers(y))))
        scoring = scoring or ("ndcg" if ranking else "r2" if values else "f1")
        allowed = ("ndcg",) if ranking else ("r2", "mse", "mae") if values else ("accuracy", "f1", "precision", "recall", "roc_auc", "log_loss", "mcc")
        if scoring not in allowed:
            raise ValueError(f"Unknown scoring metric: {scoring}. Possible here: {', '.join(allowed)}")
        model = clone(self).set_params(verbose=False)
        scores = []
        if ranking:
            start = self._check_groups(groups, table.n, "groups")
            for a, b in KFold(cv, shuffle=True, random_state=random_state).split(start[1:]):
                i, k = (np.concatenate([np.arange(start[q], start[q + 1]) for q in part]) for part in (a, b))
                model.fit(take(i), y[i], group=np.diff(start)[a])
                scores.append(E.ndcg(y[k].astype(np.float64), model.predict(take(k))[:, None], np.concatenate([[0], np.cumsum(np.diff(start)[b])])))
            return np.array(scores)
        labels = np.unique(y)
        mean = "binary" if len(labels) == 2 else "macro"
        for a, b in (KFold if values else StratifiedKFold)(cv, shuffle=True, random_state=random_state).split(np.zeros(len(y)), y):
            model.fit(take(a), y[a])
            if scoring in ("roc_auc", "log_loss"):
                P = model.predict_proba(take(b))
                if scoring == "log_loss":
                    scores.append(M.log_loss(y[b], P, labels=labels))
                else:
                    scores.append(M.roc_auc_score(y[b], P[:, 1]) if len(labels) == 2 else M.roc_auc_score(y[b], P, multi_class="ovr", labels=labels))
                continue
            guess = model.predict(take(b))
            if scoring in ("f1", "precision", "recall"):
                f = getattr(M, f"{scoring}_score")
                scores.append(f(np.searchsorted(labels, y[b]), np.searchsorted(labels, guess), average=mean, zero_division=0))
            else:
                scores.append({"accuracy": M.accuracy_score, "mcc": M.matthews_corrcoef, "r2": M.r2_score,
                               "mse": M.mean_squared_error, "mae": M.mean_absolute_error}[scoring](y[b], guess))
        return np.array(scores)

    def warmup(self, n_features=None):
        """Compile everything now, so that the first real call is fast. Call it once when a program starts."""
        if hasattr(self, "_trees"):
            F = np.empty((2, len(self._base)))
            E.score(np.zeros((2, self.n_features_in_)), self._pack, F)
            return
        r = np.random.default_rng(0)
        X = r.random((60, n_features or 10))
        small = HybridHistGBMNumbaV1_0_1(n_estimators=2, verbose=False)
        small.fit(X, r.integers(0, 2, 60)).predict_proba(X)

    def save_model(self, filepath):
        """Save the trained model as JSON text. The file holds everything that predictions need and can be read on any
        computer; the numbers are kept to the last digit."""
        self._blocks(np.empty((0, getattr(self, "n_features_in_", 1))))
        _files.save(self, filepath)

    @classmethod
    def load_model(cls, filepath, learning_rate=None):
        """Load a model that ``save_model`` wrote. learning_rate is only needed for files of version 1.0.x that were
        trained with learning_rate='auto': those files do not contain the value that was used."""
        return _files.load(cls, filepath, learning_rate)

    def export_to_onnx(self, filepath, input_name="X", dtype="float32"):
        """Export to ONNX (TreeEnsembleClassifier or TreeEnsembleRegressor) for C++, C#, Java or Rust programs.
        NaN is a missing value. dtype is the kind of numbers the other program will send: with 'float32' the answers are
        those of this model for the same 32-bit numbers, with 'float64' those for 64-bit numbers."""
        _files.to_onnx(self, filepath, input_name, dtype)
        if self.verbose:
            print(f"  ONNX model written to {filepath}")

    def get_shap_explainer(self, background_data=None, use_binned_thresholds=False):
        """A shap.TreeExplainer for this model. background_data: rows for the expected value (interventional SHAP)."""
        return _files.to_shap(self, background_data, use_binned_thresholds)

    def plot_feature_importance(self, importance_type="gain", top_n=10, feature_names=None):
        """Bar chart of the most important columns."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("Please install matplotlib to use plot_feature_importance().") from None
        if not hasattr(self, "_trees"):
            raise NotFittedError("Model must be fitted before plotting feature importance.")
        if importance_type not in ("gain", "split"):
            raise ValueError("importance_type must be 'gain' or 'split'.")
        values = self.feature_importances_ if importance_type == "gain" else self.feature_split_counts_
        names = feature_names if feature_names is not None else getattr(self, "feature_names_in_", [f"Feature {i}" for i in range(len(values))])
        order = np.argsort(values, kind="stable")[-top_n:]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(order)), values[order], color="#2c3e50")
        ax.set_yticks(range(len(order)), [str(names[i]) for i in order])
        ax.set_xlabel("Share of the total gain" if importance_type == "gain" else "Number of splits")
        ax.set_title("Most important columns")
        fig.tight_layout()
        plt.show()

    def summary(self):
        """Print the most important facts about the trained model."""
        if not hasattr(self, "_trees"):
            print("  Model not fitted.")
            return
        kind = {"numbers": "numbers", "ranking": "ranking (LambdaMART)"}.get(self._task, f"{self.n_classes_} classes")
        print("\n" + "=" * 60 + f"\n  BSSCL-GBM model: {kind}\n" + "=" * 60)
        if self._task == "classes":
            print(f"  Classes:       {self.classes_[:10].tolist()}{' ...' if len(self.classes_) > 10 else ''}")
        print(f"  Total trees:   {self.n_trees_fitted_}")
        for name in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda", "gamma"):
            print(f"  {name + ':':<18} {self.params_[name]}")
        if self.train_loss_history_:
            print(f"  Final loss:    {self.train_loss_history_[-1]:.6f}")
        print(f"  Train time:    {self.times_['training']:.2f} ms")
        print("\n  Most important columns:")
        names = getattr(self, "feature_names_in_", np.arange(self.n_features_in_))
        for j in np.argsort(-self.feature_importances_, kind="stable")[:5]:
            print(f"    {names[j]!s:<20} {self.feature_importances_[j] * 100:5.1f} % of the gain, {self.feature_split_counts_[j]:>5} splits")
        print("=" * 60)

    def production_info(self):
        """Print advice for using the model in a server."""
        print("\n" + "=" * 60 + "\n  BSSCL-GBM in production\n" + "=" * 60)
        print(f"  Model:         {type(self).__name__}")
        print(f"  Trees:         {getattr(self, 'n_trees_fitted_', 0)}")
        print(f"  Columns:       {getattr(self, 'n_features_in_', None)}")
        print("  Start:         call model.warmup() once, so that the first request does not wait for the compiler")
        print("  Save and load: model.save_model('model.json') or joblib.dump(model, 'model.joblib')")
        print("  Many rows:     model.predict(X) uses all cores; n_jobs limits them")
        print("  Several workers on one computer: set n_jobs=1 in each of them")
        print("=" * 60)

    # ─────────────────────────────────────────────────────────────────────
    # Names of version 1.0.x, and pickles
    # ─────────────────────────────────────────────────────────────────────
    def _old_trees(self, k):
        lr = self.params_["learning_rate"]
        return [(ti[:, 0].astype(np.int32), ti[:, 1].copy(), tf[:, 0] * scale / lr, ti[:, 2].astype(np.int32),
                 np.where(ti[:, 2] < 0, -1, ti[:, 2] + 1).astype(np.int32), len(ti), tf[:, 1].copy())
                for q, scale, ti, tf, _ in getattr(self, "_trees", []) if q == k]

    @property
    def times(self):
        """Milliseconds of the last binning, training and prediction."""
        return getattr(self, "times_", {"binning": 0.0, "training": 0.0, "inference": 0.0})

    @property
    def trees(self):
        """Trees of a model with one tree per round: (column, bin, value, left, right, number of nodes, gain)."""
        return self._old_trees(0) if hasattr(self, "_trees") and len(self._base) == 1 else []

    @property
    def mc_trees(self):
        """The same for every class of a model with more than two classes."""
        return [self._old_trees(k) for k in range(len(self._base))] if hasattr(self, "_trees") and len(self._base) > 1 else None

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_pack", None)                # rebuilt when the model is loaded
        return state

    def __setstate__(self, state):
        if "max_depth_init" in state:           # a pickle of version 1.0.x
            _files.from_old(self, state)
            return
        self.__dict__.update(state)
        if "_trees" in state:
            self._pack = _files.pack(self._trees, self._cuts, self._nb, self._cats)


class BSSCLClassifier(ClassifierMixin, HybridHistGBMNumbaV1_0_1):
    __doc__ = HybridHistGBMNumbaV1_0_1.__doc__.replace("Histogram gradient boosting, compiled with Numba.", "Histogram gradient boosting for classes.", 1)

    def __init__(self, n_estimators="auto", max_depth="auto", learning_rate="auto", n_bins="auto", reg_lambda=3.0,
                 min_samples_leaf=5, min_child_weight="auto", gamma="auto", subsample="auto", colsample_bytree="auto",
                 class_weight="balanced_sqrt", grow_policy="leaf", max_leaves="auto", monotone_constraints=None,
                 categorical_features=None, early_stopping_rounds=None, verbose=False, random_state=None,
                 objective="multiclass", focal_gamma=2.0, sampling_method="uniform", top_rate=0.2, other_rate=0.1,
                 scale_pos_weight=None, custom_objective=None, boosting_type="gbdt", dart_rate=0.1,
                 interaction_constraints=None, n_jobs=None):
        super().__init__(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, n_bins=n_bins, reg_lambda=reg_lambda,
            min_samples_leaf=min_samples_leaf, min_child_weight=min_child_weight, gamma=gamma, subsample=subsample,
            colsample_bytree=colsample_bytree, class_weight=class_weight, grow_policy=grow_policy, max_leaves=max_leaves,
            monotone_constraints=monotone_constraints, categorical_features=categorical_features,
            early_stopping_rounds=early_stopping_rounds, verbose=verbose, random_state=random_state, objective=objective,
            focal_gamma=focal_gamma, sampling_method=sampling_method, top_rate=top_rate, other_rate=other_rate,
            scale_pos_weight=scale_pos_weight, custom_objective=custom_objective, boosting_type=boosting_type,
            dart_rate=dart_rate, interaction_constraints=interaction_constraints, n_jobs=n_jobs)


class HybridHistGBMRegressorV1_0_1(RegressorMixin, HybridHistGBMNumbaV1_0_1):
    """Histogram gradient boosting for numbers. The settings are explained at HybridHistGBMNumbaV1_0_1."""

    def __init__(self, n_estimators="auto", max_depth="auto", learning_rate="auto", n_bins="auto", reg_lambda=3.0,
                 min_samples_leaf=5, min_child_weight="auto", gamma="auto", subsample="auto", colsample_bytree="auto",
                 grow_policy="leaf", max_leaves="auto", binning_strategy="auto", monotone_constraints=None,
                 categorical_features=None, early_stopping_rounds=None, verbose=True, random_state=None, loss="mse",
                 device="cpu", sampling_method="uniform", top_rate=0.2, other_rate=0.1, custom_objective=None,
                 boosting_type="gbdt", dart_rate=0.1, interaction_constraints=None, n_jobs=None):
        super().__init__(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, n_bins=n_bins, reg_lambda=reg_lambda,
            min_samples_leaf=min_samples_leaf, min_child_weight=min_child_weight, gamma=gamma, subsample=subsample,
            colsample_bytree=colsample_bytree, class_weight=None, grow_policy=grow_policy, max_leaves=max_leaves,
            binning_strategy=binning_strategy, monotone_constraints=monotone_constraints,
            categorical_features=categorical_features, early_stopping_rounds=early_stopping_rounds, verbose=verbose,
            random_state=random_state, objective="regression", loss=loss, device=device, sampling_method=sampling_method,
            top_rate=top_rate, other_rate=other_rate, custom_objective=custom_objective, boosting_type=boosting_type,
            dart_rate=dart_rate, interaction_constraints=interaction_constraints, n_jobs=n_jobs)


class HybridHistGBMRankerV1_0_1(HybridHistGBMNumbaV1_0_1):
    """LambdaMART ranking. fit needs group = the number of rows of every query; predict returns scores.
    The settings are explained at HybridHistGBMNumbaV1_0_1."""

    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1, n_bins="auto", min_samples_leaf=20, gamma=0.0,
                 reg_lambda=1.0, min_child_weight=1e-5, subsample=1.0, colsample_bytree=1.0, grow_policy="depth",
                 max_leaves="auto", random_state=None, binning_strategy="auto", early_stopping_rounds=None,
                 monotone_constraints=None, categorical_features=None, verbose=1, device="cpu", boosting_type="gbdt",
                 dart_rate=0.1, interaction_constraints=None, n_jobs=None):
        super().__init__(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, n_bins=n_bins,
            min_samples_leaf=min_samples_leaf, gamma=gamma, reg_lambda=reg_lambda, min_child_weight=min_child_weight,
            subsample=subsample, colsample_bytree=colsample_bytree, grow_policy=grow_policy, max_leaves=max_leaves,
            random_state=random_state, binning_strategy=binning_strategy, early_stopping_rounds=early_stopping_rounds,
            monotone_constraints=monotone_constraints, categorical_features=categorical_features, verbose=verbose,
            device=device, objective="lambdarank", class_weight=None, boosting_type=boosting_type, dart_rate=dart_rate,
            interaction_constraints=interaction_constraints, n_jobs=n_jobs)


class BSSCLRegressor(HybridHistGBMRegressorV1_0_1):
    """Histogram gradient boosting for numbers. The settings are explained at HybridHistGBMNumbaV1_0_1."""

    def __init__(self, n_estimators="auto", max_depth="auto", learning_rate="auto", n_bins="auto", reg_lambda=3.0,
                 min_samples_leaf=5, min_child_weight="auto", gamma="auto", subsample="auto", colsample_bytree="auto",
                 grow_policy="leaf", max_leaves="auto", monotone_constraints=None, categorical_features=None,
                 early_stopping_rounds=None, verbose=False, random_state=None, loss="mse", sampling_method="uniform",
                 top_rate=0.2, other_rate=0.1, custom_objective=None, boosting_type="gbdt", dart_rate=0.1,
                 interaction_constraints=None, n_jobs=None):
        super().__init__(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, n_bins=n_bins, reg_lambda=reg_lambda,
            min_samples_leaf=min_samples_leaf, min_child_weight=min_child_weight, gamma=gamma, subsample=subsample,
            colsample_bytree=colsample_bytree, grow_policy=grow_policy, max_leaves=max_leaves,
            monotone_constraints=monotone_constraints, categorical_features=categorical_features,
            early_stopping_rounds=early_stopping_rounds, verbose=verbose, random_state=random_state, loss=loss,
            sampling_method=sampling_method, top_rate=top_rate, other_rate=other_rate, custom_objective=custom_objective,
            boosting_type=boosting_type, dart_rate=dart_rate, interaction_constraints=interaction_constraints, n_jobs=n_jobs)


class BSSCLRanker(HybridHistGBMRankerV1_0_1):
    """LambdaMART ranking. fit needs group = the number of rows of every query; predict returns scores.
    The settings are explained at HybridHistGBMNumbaV1_0_1."""

    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1, n_bins="auto", min_samples_leaf=20, gamma=0.0,
                 reg_lambda=1.0, min_child_weight=1e-5, subsample=1.0, colsample_bytree=1.0, grow_policy="depth",
                 max_leaves="auto", random_state=None, early_stopping_rounds=None, monotone_constraints=None,
                 categorical_features=None, verbose=False, boosting_type="gbdt", dart_rate=0.1,
                 interaction_constraints=None, n_jobs=None):
        super().__init__(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, n_bins=n_bins,
            min_samples_leaf=min_samples_leaf, gamma=gamma, reg_lambda=reg_lambda, min_child_weight=min_child_weight,
            subsample=subsample, colsample_bytree=colsample_bytree, grow_policy=grow_policy, max_leaves=max_leaves,
            random_state=random_state, early_stopping_rounds=early_stopping_rounds, monotone_constraints=monotone_constraints,
            categorical_features=categorical_features, verbose=verbose, boosting_type=boosting_type, dart_rate=dart_rate,
            interaction_constraints=interaction_constraints, n_jobs=n_jobs)
