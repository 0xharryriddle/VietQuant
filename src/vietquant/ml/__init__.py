"""Machine-learning research kit: purged CV, walk-forward prediction, evaluation, ML strategy.

Importing this package needs only the standard library; model factories import numpy,
scikit-learn and LightGBM lazily (``vietquant[ml]``).
"""

from vietquant.ml.cv import (
    SampleWindows,
    Split,
    purged_kfold,
    sample_windows,
    walk_forward_splits,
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
    "MLSignalStrategy",
    "ModelFactory",
    "SampleWindows",
    "Split",
    "WalkForwardResult",
    "available_models",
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
