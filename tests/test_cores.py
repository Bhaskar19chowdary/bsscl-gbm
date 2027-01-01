"""The number of cores, other threads and other programs may change the speed but never a result."""
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from bsscl_gbm import BSSCLClassifier, BSSCLRanker, BSSCLRegressor
from bsscl_gbm import _engine as E

R = np.random.default_rng(0)
X = R.standard_normal((40_000, 6))                                               # enough rows for every parallel step
SIGNAL = X[:, 0] + X[:, 1] * X[:, 2] + R.standard_normal(len(X))


def results(kind, n_jobs=None):
    if kind == "ranking":
        m = BSSCLRanker(n_estimators=6, n_jobs=n_jobs, random_state=0).fit(X[:20_000], (SIGNAL[:20_000] > 1) * 2, group=np.full(1000, 20))
        return [m.predict(X)]
    if kind == "numbers":
        m = BSSCLRegressor(n_estimators=6, n_jobs=n_jobs, random_state=0).fit(X, SIGNAL)
        return [m.predict(X), m.predict_contributions(X)]
    y = (SIGNAL > 0).astype(int) if kind == "two classes" else np.digitize(SIGNAL, [-1, 1])
    m = BSSCLClassifier(n_estimators=6, n_jobs=n_jobs, random_state=0).fit(X, y)
    return [m.predict_proba(X), np.asarray(m.predict_contributions(X))]


KINDS = ("two classes", "three classes", "numbers", "ranking")


@pytest.mark.parametrize("kind", KINDS)
def test_the_number_of_cores_changes_nothing(kind):
    one = results(kind, 1)
    for n_jobs in (None, 2, -1):
        assert all(np.array_equal(a, b) for a, b in zip(one, results(kind, n_jobs)))


def test_a_busy_computer_changes_nothing(monkeypatch):
    quiet = results("two classes")
    monkeypatch.setattr(E, "least_work", lambda: 10 ** 12)
    assert all(np.array_equal(a, b) for a, b in zip(quiet, results("two classes")))


def test_the_price_of_waking_the_cores_is_plausible():
    assert E.PAR_WORK <= E.least_work() < 10 ** 11


def threads_at_the_same_time():
    alone = {kind: results(kind) for kind in KINDS}
    with ThreadPoolExecutor(4) as pool:
        for kind, got in [(k, pool.submit(results, k)) for k in KINDS * 2]:
            assert all(np.array_equal(a, b) for a, b in zip(alone[kind], got.result()))


def forked_processes():
    alone = results("two classes")                                               # uses all cores, so the threads exist before the fork
    with multiprocessing.get_context("fork").Pool(2) as pool:
        for got in pool.map_async(results, ["two classes"] * 4).get(timeout=100):
            assert all(np.array_equal(a, b) for a, b in zip(alone, got))


def in_a_new_program(function, layer):
    here = Path(__file__).resolve()
    env = {**os.environ, "NUMBA_THREADING_LAYER": layer, "PYTHONPATH": os.pathsep.join([str(here.parent), str(here.parents[1] / "src")])}
    p = subprocess.run([sys.executable, "-c", f"import test_cores; test_cores.{function}()"], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]


@pytest.mark.parametrize("layer", ["default", "workqueue"])
def test_several_threads_at_the_same_time(layer):
    """numba's workqueue threads (a Mac without OpenMP) end the whole program when two Python threads use them at once."""
    in_a_new_program("threads_at_the_same_time", layer)


@pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "darwin", reason="processes are not forked on this system")
@pytest.mark.parametrize("layer", ["default", "workqueue"])
def test_forked_processes(layer):
    """GNU OpenMP ends a forked process that starts its threads again, and multiprocessing.Pool then waits for ever."""
    in_a_new_program("forked_processes", layer)
