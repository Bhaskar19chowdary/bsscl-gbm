"""Models that version 1.0.1 saved must still load and give the predictions that version 1.0.1 gave for them.
The files in tests/data were written by version 1.0.1."""
import pathlib
import pickle

import numpy as np
import pytest

from bsscl_gbm.estimator_v1_0_1 import HybridHistGBMNumbaV1_0_1 as Model
from bsscl_gbm.estimator_v1_0_1 import HybridHistGBMRegressorV1_0_1 as Regressor

DATA = pathlib.Path(__file__).parent / "data"
ROWS = {"two": "new", "two_fixed_rate": "new", "three_missing": "new_missing", "level_hybrid": "new_missing", "standard_missing_later": "new_missing",
        "number": "new_missing", "rank": "new", "categories": "new_categories", "text_label_single": "new"}
want = np.load(DATA / "v101_expected.npz")

pytestmark = pytest.mark.skipif(tuple(int(v) for v in np.__version__.split(".")[:2]) < (1, 26), reason="numpy before 1.26 cannot read these pickles")


def answers(model, name):
    X = want[ROWS[name]]
    return model.predict(X) if name in ("number", "rank") else model.predict_proba(X)


@pytest.mark.filterwarnings("ignore:This model was trained")
@pytest.mark.parametrize("name", list(ROWS))
def test_old_pickles_give_their_old_predictions(name):
    with open(DATA / f"v101_{name}.pkl", "rb") as f:
        m = pickle.load(f)
    if name == "text_label_single":                                               # one class: the only answer is that class
        assert set(m.predict(want["new"])) == {"only"}
        return
    assert np.abs(answers(m, name) - want[name]).max() < 1e-12
    again = pickle.loads(pickle.dumps(m))
    assert np.array_equal(answers(again, name), answers(m, name))


@pytest.mark.parametrize("name", ["two_fixed_rate", "three_missing", "number"])
def test_old_json_files_give_their_old_predictions(name):
    m = (Regressor if name == "number" else Model).load_model(DATA / f"v101_{name}.json")
    assert np.abs(answers(m, name) - want[name]).max() < 1e-12


def test_old_json_files_that_lack_something_say_so():
    with pytest.raises(ValueError, match="learning_rate"):
        Model.load_model(DATA / "v101_two.json")
    with open(DATA / "v101_two.pkl", "rb") as f:
        rate = pickle.load(f).params_["learning_rate"]
    assert np.abs(answers(Model.load_model(DATA / "v101_two.json", learning_rate=rate), "two") - want["two"]).max() < 1e-12
    with pytest.raises(ValueError, match="categorical"):
        Model.load_model(DATA / "v101_categories.json")
