"""Machine-learning research kit: purged CV, walk-forward prediction, evaluation, ML strategy.

Importing this package needs only the standard library; model factories import numpy,
scikit-learn and LightGBM lazily (``vietquant[ml]``).  Forecast comparison and conformal
intervals (:mod:`vietquant.ml.forecast`) are pure Python.
"""

from vietquant.ml.cv import (
    SampleWindows,
    Split,
    purged_kfold,
    sample_windows,
    walk_forward_splits,
)
from vietquant.ml.forecast import (
    ForecastComparison,
    compare_predictions,
    conformal_prediction_intervals,
)
from vietquant.ml.models import (
    Evaluation,
    ModelFactory,
    WalkForwardResult,
    available_models,
    evaluate_predictions,
    feature_importance,
    fit_predict_walk_forward,
    label_horizon,
    lightgbm_factory,
    model_factory,
    sklearn_factory,
)
from vietquant.ml.strategy import MLSignalStrategy, register_ml_signal

__all__ = [
    "Evaluation",
    "ForecastComparison",
    "MLSignalStrategy",
    "ModelFactory",
    "SampleWindows",
    "Split",
    "WalkForwardResult",
    "available_models",
    "compare_predictions",
    "conformal_prediction_intervals",
    "evaluate_predictions",
    "feature_importance",
    "fit_predict_walk_forward",
    "label_horizon",
    "lightgbm_factory",
    "model_factory",
    "purged_kfold",
    "register_ml_signal",
    "sample_windows",
    "sklearn_factory",
    "walk_forward_splits",
]
