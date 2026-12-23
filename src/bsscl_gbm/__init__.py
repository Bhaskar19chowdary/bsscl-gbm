"""
bsscl-gbm: a lightweight, pure-Python gradient boosting machine with JIT compilation.
"""
__version__ = "1.1.0"

from .estimator import (  # noqa: E402
    BSSCLClassifier,
    BSSCLRanker,
    BSSCLRegressor,
    HybridHistGBMNumbaV1_0_1,
    HybridHistGBMRankerV1_0_1,
    HybridHistGBMRegressorV1_0_1,
)
from .estimator_v1_0_0 import HybridHistGBMNumbaV2  # noqa: E402

__all__ = ["BSSCLClassifier", "BSSCLRanker", "BSSCLRegressor", "HybridHistGBMNumbaV1_0_1", "HybridHistGBMNumbaV2",
           "HybridHistGBMRankerV1_0_1", "HybridHistGBMRegressorV1_0_1"]
