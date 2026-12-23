"""scikit-learn's own checks for estimators."""
import contextlib
import io

import pytest
import sklearn

from bsscl_gbm import BSSCLClassifier, BSSCLRegressor

SAME_ROWS = {  # training with weights is not the same as repeating rows: rows are drawn at random and leaves have a smallest number of rows
    f"check_sample_weight_equivalence_on_{kind}_data": "rows are drawn at random" for kind in ("dense", "sparse")}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.skipif(tuple(int(v) for v in sklearn.__version__.split(".")[:2]) < (1, 6), reason="check_estimator returns its results from scikit-learn 1.6 on")
@pytest.mark.parametrize("cls", [BSSCLClassifier, BSSCLRegressor])
def test_all_checks_of_scikit_learn(cls):
    from sklearn.utils.estimator_checks import check_estimator
    with contextlib.redirect_stdout(io.StringIO()):
        results = check_estimator(cls(), expected_failed_checks=SAME_ROWS, on_fail=None, on_skip=None)
    failed = [(r["check_name"], str(r["exception"])[:200]) for r in results if r["status"] == "failed"]
    assert len(results) > 50 and not failed
