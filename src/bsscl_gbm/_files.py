"""
The trained model in other shapes: flat arrays for prediction, JSON files, models of version 1.0.x, ONNX and SHAP.

A tree is (class, scale, ti, tf, depth):  ti = column, threshold, left child, missing goes left, 3 more words for categories
                                          tf = value, gain, number of rows
Its contribution to a score is scale * value of the leaf.
"""
import json
import math
import warnings

import numpy as np

from . import __version__

FORMAT = 2
FITTED = ("_task", "objective_", "params_", "n_features_in_", "feature_names_in_", "n_classes_", "classes_", "_cats", "_cuts", "_nb", "_base",
          "_trees", "n_trees_fitted_", "best_iteration_", "train_loss_history_", "val_loss_history_", "feature_importances_",
          "feature_split_counts_", "base_score_", "init_score_")


# ─────────────────────────────────────────────────────────────────────────────
# Flat arrays for prediction
# ─────────────────────────────────────────────────────────────────────────────
def raw_thresholds(columns, codes, cuts, nb):
    """Bin threshold -> the largest number that still goes left (code <= t is the same as x <= raw)."""
    out = np.full(len(columns), np.inf)
    inside = codes < nb[columns] - 1
    out[inside] = np.nextafter(cuts[columns[inside], codes[inside]], -np.inf)
    return out


def pack(trees, cuts, nb, cats):
    """feat, thr, bits, kind, left, val, off, depth, cls, any_cat: see _engine._score_block."""
    sizes = np.array([len(t[2]) for t in trees], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(sizes)])
    ti = np.concatenate([t[2] for t in trees]) if trees else np.zeros((0, 7), dtype=np.int64)
    val = np.concatenate([t[1] * t[3][:, 0] for t in trees]) if trees else np.zeros(0)
    me, start = np.arange(len(ti)), np.repeat(off[:-1], sizes)
    leaf = ti[:, 0] < 0
    feat = np.where(leaf, 0, ti[:, 0])
    is_cat = np.isin(feat, list(cats)) & ~leaf
    number = ~leaf & ~is_cat
    thr = np.full(len(ti), np.inf)
    thr[number] = raw_thresholds(feat[number], ti[number, 1], cuts, nb)
    kind = np.where(is_cat, 2, np.where(leaf | (ti[:, 3] == 1), 1, 0)).astype(np.uint8)
    return (feat.astype(np.int32), thr, ti[:, [1, 4, 5, 6]] if cats else np.zeros((1, 4), dtype=np.int64), kind,
            np.where(leaf, me, ti[:, 2] + start).astype(np.int32), val, off,
            np.array([t[4] for t in trees], dtype=np.int64), np.array([t[0] for t in trees], dtype=np.int64), bool(cats))


# ─────────────────────────────────────────────────────────────────────────────
# JSON
# ─────────────────────────────────────────────────────────────────────────────
def _write(v):
    """Any fitted value as plain JSON. Python writes floats so that reading gives back exactly the same number."""
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "f":
            return {"floats": [_write(x) for x in v.ravel().tolist()], "shape": list(v.shape)}
        kind = "ints" if v.dtype.kind in "iu" else "bools" if v.dtype.kind == "b" else "text" if v.dtype.kind in "US" else "objects"
        return {kind: v.ravel().tolist(), "shape": list(v.shape), "dtype": v.dtype.str}
    if isinstance(v, np.generic):
        return _write(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return {"number": repr(v)}
    if isinstance(v, dict):
        return {"pairs": [[_write(a), _write(b)] for a, b in v.items()]}
    if isinstance(v, tuple):
        return {"tuple": [_write(x) for x in v]}
    if isinstance(v, list):
        return [_write(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    raise TypeError


def _read(v):
    if isinstance(v, list):
        return [_read(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "number" in v:
        return float(v["number"])
    if "pairs" in v:
        return {_read(a): _read(b) for a, b in v["pairs"]}
    if "tuple" in v:
        return tuple(_read(x) for x in v["tuple"])
    if "floats" in v:
        return np.array([_read(x) for x in v["floats"]], dtype=np.float64).reshape(v["shape"])
    kind = next(k for k in ("ints", "bools", "text", "objects") if k in v)
    return np.array(v[kind], dtype=np.dtype(v["dtype"])).reshape(v["shape"])


def save(model, path):
    settings, lost = {}, []
    for name, v in model.get_params(deep=False).items():
        try:
            settings[name] = _write(v)
        except TypeError:                              # a function or a random generator
            lost.append(name)
    if lost:
        warnings.warn(f"{', '.join(lost)} cannot be saved in a JSON file. Predictions do not need it; "
                      "set it again before the next fit.", stacklevel=3)
    state = {name: _write(model.__dict__[name]) for name in FITTED if name in model.__dict__}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"library": "bsscl-gbm", "version": __version__, "format": FORMAT, "class": type(model).__name__,
                   "settings": settings, "state": state}, f, allow_nan=False)


def load(cls, path, learning_rate=None):
    from . import estimator
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "format" not in data:
        return _load_old(cls, data, learning_rate)
    if data["format"] > FORMAT:
        raise ValueError(f"This file was written by bsscl-gbm {data['version']}; please update bsscl-gbm to read it.")
    own = getattr(estimator, data["class"], cls)
    model = (own if issubclass(own, cls) else cls)(**{k: _read(v) for k, v in data["settings"].items()})
    state = {k: _read(v) for k, v in data["state"].items()}
    state["times_"] = {"binning": 0.0, "training": 0.0, "inference": 0.0}
    model.__setstate__({**model.__dict__, **state})
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Models of version 1.0.x
# ─────────────────────────────────────────────────────────────────────────────
def _load_old(cls, data, learning_rate):
    p = dict(data["params"])
    rate = learning_rate or p.get("learning_rate")
    if rate is None or rate == "auto":
        raise ValueError("This file was written by bsscl-gbm 1.0.x with learning_rate='auto', and the value that was used is not in the "
                         "file, so its predictions would be wrong. Version 1.0.x printed the value during training: pass it with "
                         "load_model(path, learning_rate=...), or train the model again.")
    if data.get("_categorical_set"):
        raise ValueError("This file was written by bsscl-gbm 1.0.x for a model with categorical columns. The list of categories "
                         "is not in the file, so it cannot be used. Please train the model again.")
    state = {k: data.get(k) for k in ("n_classes_", "classes_", "n_features_in_", "objective", "_is_multiclass", "init_score_", "base_score_",
                                      "best_iteration_", "train_loss_history_", "val_loss_history_", "feature_importances_", "feature_split_counts_")}
    state.update({f"{k}_init": v for k, v in p.items()}, learning_rate=float(rate))
    state.update({k: v for k, v in p.items() if k not in state})
    edges, counts = np.array(data["bin_edges"], dtype=np.float64), np.array(data["feature_bin_counts"], dtype=np.int64)
    state["bin_edges"], state["feature_bin_counts"] = edges, counts
    # a column with missing values has one bin more than its edges make
    state["_nan_bin_id"] = np.where(counts == 1 + (np.diff(edges, axis=1) > 0).sum(axis=1), 0, -1)
    state["classes_"] = None if data["classes_"] is None else np.array(data["classes_"])
    old = lambda t: (np.array(t["features"]), np.array(t["thresholds"]), np.array(t["values"], dtype=np.float64), np.array(t["left"]),
                     np.array(t["right"]), t["node_count"], np.array(t.get("split_gains") or [0.0] * t["node_count"], dtype=np.float64))
    state["trees"] = [old(t) for t in data.get("trees") or []]
    state["mc_trees"] = [[old(t) for t in k] for k in data.get("mc_trees") or []]
    model = cls.__new__(cls)
    from_old(model, state)
    return model


def _convert(tree, k, lr):
    """A tree of version 1.0.x with the nodes in the order of this version: root, its two children, and so on."""
    tf, tt, tv, tl, tr, _, tg = tree
    order, place, depth = [0], {}, {0: 0}
    for v in order:                                    # the list grows while it is read
        if tf[v] >= 0:
            place[v] = len(order)
            order += [int(tl[v]), int(tr[v])]
            depth[int(tl[v])] = depth[int(tr[v])] = depth[v] + 1
    ti = np.array([[tf[v], tt[v], place.get(v, -1), 0] for v in order], dtype=np.int64)
    ti = np.hstack([ti, np.zeros((len(ti), 3), dtype=np.int64)])
    return k, lr, ti, np.array([[tv[v], tg[v], 0.0] for v in order]), max(depth.values())


def from_old(model, state):
    """Fill ``model`` with what a pickle of version 1.0.x held. Its predictions stay what they were."""
    fresh = type(model)()
    names = type(model)._get_param_names()
    for name, default in fresh.__dict__.items():
        old = "colsample_init" if name == "colsample_bytree" else name + "_init"
        setattr(model, name, state.get(old, state.get(name, default)) if name in names and name != "max_leaves" else default)
    if state.get("n_features_in_") is None or not (state.get("trees") or state.get("mc_trees")):
        return
    p, cats = int(state["n_features_in_"]), list(state.get("categorical_features") or [])
    aim, lr = state["objective"], float(state["learning_rate"])
    task = {"regression": "numbers", "lambdarank": "ranking"}.get(aim if isinstance(aim, str) else None, "classes")
    lists = state["mc_trees"] if state.get("_is_multiclass") else [state["trees"]]
    model._trees = [_convert(t, k, lr) for ts in zip(*lists) for k, t in enumerate(ts)]

    # Old rule: bin b holds edges[b] <= x < edges[b + 1]; in columns with missing values these had bin 0 and all other
    # bins were one higher. New rule: x < cuts[t] goes left. cuts[0] = -infinity stands for "only missing values go left".
    edges, missing = np.asarray(state["bin_edges"]), np.asarray(state["_nan_bin_id"]) >= 0
    last = np.asarray(state["feature_bin_counts"], dtype=np.int64) - 1 - missing
    cuts = np.full((p, max(1, int(last.max()) + 1)), np.inf)
    cuts[:, 0] = -np.inf
    for j in range(p):
        cuts[j, 1:last[j] + 1] = edges[j, 1:last[j] + 1]
    model._cuts, model._nb = cuts, last + 2
    for _, _, ti, _, _ in model._trees:
        split = (ti[:, 0] >= 0) & ~np.isin(ti[:, 0], cats)
        j = ti[split, 0]
        ti[split, 1] = np.minimum(ti[split, 1] + ~missing[j], last[j] + 1)
        limit = raw_thresholds(j, ti[split, 1], cuts, model._nb)
        # a missing value in a column that had none during training became 0 if other columns had some; else it had bin 0
        ti[split, 3] = missing[j] | (0.0 <= limit) if missing.any() else True
    model._cats = {}
    if cats:
        warnings.warn("This model was trained by bsscl-gbm 1.0.x with categorical columns, which that version divided wrongly. "
                      "Please train it again.", stacklevel=4)
        model._cats = {j: {_item(v): c for v, c in state["_cat_maps"][j].items()} for j in cats}
        for _, _, ti, _, _ in model._trees:            # bit 63 stood for all other categories; now it is the bit after the last one
            for v in np.flatnonzero(np.isin(ti[:, 0], cats)):
                known, bits = len(model._cats[ti[v, 0]]), int(ti[v, 1]) & (2 ** 64 - 1)
                bits = (bits & (2 ** known - 1)) | ((bits >> 63) << known)
                ti[v, 1] = bits - 2 ** 64 if bits >= 2 ** 63 else bits

    K = int(state["n_classes_"]) if task == "classes" else 1
    model._task, model.n_classes_, model.n_features_in_ = task, K, p
    model.objective_ = aim if isinstance(aim, str) and aim != "auto" else "multiclass" if K > 2 else "binary"
    if task == "classes":
        model.classes_ = np.asarray(state["classes_"])
        model._base = np.zeros(K) if K > 2 else np.array([float(state.get("base_score_") or 0.0)])
    else:
        model._base = np.array([float(state["init_score_"]) if task == "numbers" else 0.0])
    model.params_ = {k: state.get(k, getattr(model, k)) for k in names}
    model.train_loss_history_, model.val_loss_history_ = list(state["train_loss_history_"]), list(state["val_loss_history_"])
    model.best_iteration_ = int(state["best_iteration_"])
    model.times_ = {"binning": 0.0, "training": 0.0, "inference": 0.0}
    model._finish()


def _item(v):
    return v.item() if isinstance(v, np.generic) else v


# ─────────────────────────────────────────────────────────────────────────────
# ONNX and SHAP
# ─────────────────────────────────────────────────────────────────────────────
def _below(x):
    """The largest float32 that is not above x: for float32 data, v <= x and v <= _below(x) are the same."""
    with np.errstate(over="ignore"):
        y = x.astype(np.float32)
    return np.where(y > x, np.nextafter(y, np.float32(-np.inf)), y).astype(np.float32)


def to_onnx(model, path, input_name, dtype):
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError:
        raise ImportError("ONNX export requires the 'onnx' package. Run `pip install onnx`.") from None
    model._blocks(np.empty((0, getattr(model, "n_features_in_", 1))))
    if model._cats:
        raise NotImplementedError("ONNX export does not support categorical columns. Turn them into numbers or one-hot columns first.")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(f"dtype must be 'float32' or 'float64', got '{dtype}'")
    double = dtype == np.float64
    classes = model._task == "classes"
    K = len(model._base)
    feat, thr, _, kind, left, val, off, _, cls, _ = model._pack
    me = np.arange(len(feat))
    leaf = left == me
    tree = np.repeat(np.arange(len(off) - 1), np.diff(off))
    node = me - off[tree]
    child = np.where(leaf, 0, left - off[tree])
    limit = np.where(leaf, 0.0, thr)
    prefix = "class" if classes else "target"
    kind_in = TensorProto.DOUBLE if double else TensorProto.FLOAT

    def numbers(name, a):
        """64-bit numbers have attributes of their own."""
        a = np.asarray(a, dtype=dtype)
        return {name + "_as_tensor": helper.make_tensor(name, kind_in, a.shape, a)} if double else {name: a.tolist()}

    attr = {
        "nodes_treeids": tree.tolist(), "nodes_nodeids": node.tolist(), "nodes_featureids": feat.tolist(),
        "nodes_modes": ["LEAF" if z else "BRANCH_LEQ" for z in leaf], "nodes_truenodeids": child.tolist(),
        "nodes_falsenodeids": np.where(leaf, 0, child + 1).tolist(), "nodes_missing_value_tracks_true": np.where(leaf, 0, kind == 1).astype(int).tolist(),
        f"{prefix}_treeids": tree[leaf].tolist(), f"{prefix}_nodeids": node[leaf].tolist(),
        f"{prefix}_ids": cls[tree[leaf]].tolist(), **numbers("nodes_values", limit if double else _below(limit)),
        **numbers(f"{prefix}_weights", val[leaf]), **numbers("base_values", model._base)}
    x = helper.make_tensor_value_info(input_name, kind_in, [None, model.n_features_in_])
    if classes:
        labels = model.classes_
        if len(labels) < 2:
            raise NotImplementedError("ONNX export needs at least two classes.")
        whole = labels.dtype.kind in "iub" or (labels.dtype.kind == "f" and np.all(labels == np.floor(labels)))
        attr["classlabels_int64s" if whole else "classlabels_strings"] = [int(c) if whole else str(c) for c in labels.tolist()]
        attr["post_transform"] = "SOFTMAX" if K > 1 else "LOGISTIC"
        out = [helper.make_tensor_value_info("label", TensorProto.INT64 if whole else TensorProto.STRING, [None]),
               helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, len(labels)])]
    else:
        attr["n_targets"] = 1
        out = [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [None, 1])]
    op = helper.make_node("TreeEnsembleClassifier" if classes else "TreeEnsembleRegressor", [input_name], [o.name for o in out],
                          name="BSSCL_GBM_TreeEnsemble", domain="ai.onnx.ml", **attr)
    graph = helper.make_graph([op], "BSSCL_GBM", [x], out)
    result = helper.make_model(graph, producer_name=f"bsscl-gbm {__version__}", ir_version=8,
                               opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid("ai.onnx.ml", 3)])
    onnx.checker.check_model(result)
    onnx.save(result, path)


def to_shap(model, background, binned):
    try:
        import shap
    except ImportError:
        raise ImportError("Please install shap (pip install shap) to use get_shap_explainer().") from None
    model._blocks(np.empty((0, getattr(model, "n_features_in_", 1))))
    if model._cats:
        raise NotImplementedError("SHAP does not support the categorical columns of this model; predict_contributions does.")
    if binned:
        raise ValueError("use_binned_thresholds is no longer needed: the thresholds are exact now. Leave it out and pass X itself.")
    K, trees = len(model._base), []
    for k, scale, ti, tf, _ in model._trees:
        leaf = ti[:, 0] < 0
        values, rows = np.zeros((len(ti), K)), np.maximum(tf[:, 2], 1.0).copy()
        mean = scale * tf[:, 0]
        for v in range(len(ti) - 1, -1, -1):           # value of an inner node = mean of its rows, so the sums fit exactly
            if not leaf[v]:
                a, b = ti[v, 2], ti[v, 2] + 1
                rows[v] = rows[a] + rows[b]
                mean[v] = (rows[a] * mean[a] + rows[b] * mean[b]) / rows[v]
        values[:, k] = mean
        thr = np.full(len(ti), -1.0)
        thr[~leaf] = raw_thresholds(ti[~leaf, 0], ti[~leaf, 1], model._cuts, model._nb)
        left, right = np.where(leaf, -1, ti[:, 2]), np.where(leaf, -1, ti[:, 2] + 1)
        trees.append({"children_left": left, "children_right": right, "children_default": np.where(ti[:, 3] == 1, left, right),
                      "features": np.where(leaf, -1, ti[:, 0]), "thresholds": thr, "values": values, "node_sample_weight": rows})
    aim = "binary_crossentropy" if K == 1 else "multiclass"
    if model._task != "classes":
        aim = "absolute_error" if model.loss == "mae" else "squared_error"
    shape = {"trees": trees, "objective": aim, "tree_output": "raw_value", "base_offset": model._base.copy() if K > 1 else float(model._base[0])}
    if background is None:
        return shap.TreeExplainer(shape)
    return shap.TreeExplainer(shape, data=background, feature_perturbation="interventional")
