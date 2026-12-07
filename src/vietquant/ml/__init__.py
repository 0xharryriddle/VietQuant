"""Machine-learning research kit: purged CV, walk-forward prediction, evaluation, ML strategy.

Importing this package needs only the standard library; model factories import numpy,
scikit-learn, LightGBM (and optionally XGBoost, CatBoost, PyTorch for ``vietquant.ml.torch_models``)
lazily (``vietquant[ml]``).  Forecast comparison and conformal
intervals (:mod:`vietquant.ml.forecast`) are pure Python.
"""

from vietquant.ml.cv import (
    CombinatorialSplit,
    CPCVResult,
    SampleWindows,
    Split,
    combinatorial_purged,
    cpcv_evaluate,
    cpcv_paths,
    purged_kfold,
    sample_windows,
    walk_forward_splits,
)
from vietquant.ml.datasets import TSDataset
from vietquant.ml.ensemble import (
    AveragingEnsemble,
    DoubleEnsemble,
    StackingEnsemble,
)
from vietquant.ml.forecast import (
    ForecastComparison,
    compare_predictions,
    conformal_prediction_intervals,
)
from vietquant.ml.importance import clustered_mda, clustered_mdi, mda, mdi, onc, sfi
from vietquant.ml.models import (
    Evaluation,
    FeatureScaler,
    ModelFactory,
    WalkForwardResult,
    available_models,
    binary_label,
    catboost_factory,
    evaluate_predictions,
    feature_importance,
    fit_predict_walk_forward,
    label_horizon,
    lightgbm_factory,
    model_factory,
    quantile_factory,
    sklearn_factory,
    xgboost_factory,
)
from vietquant.ml.online import ModelRegistry, OnlineManager, RollingPlan
from vietquant.ml.outliers import (
    DIGate,
    GatedModel,
    IsolationForestGate,
    OneClassSVMGate,
    dissimilarity_index,
    gated_factory,
)
from vietquant.ml.sampling import (
    average_uniqueness,
    concurrency,
    sample_weights,
    sequential_bootstrap,
)
from vietquant.ml.sizing import bet_size_probability, discretize_signal

_ENGINE = ("MLSignalStrategy", "register_ml_signal")

__all__ = [
    "AveragingEnsemble",
    "CPCVResult",
    "CombinatorialSplit",
    "average_uniqueness",
    "bet_size_probability",
    "clustered_mda",
    "clustered_mdi",
    "combinatorial_purged",
    "concurrency",
    "cpcv_evaluate",
    "cpcv_paths",
    "discretize_signal",
    "mda",
    "mdi",
    "onc",
    "sample_weights",
    "sequential_bootstrap",
    "sfi",
    "DIGate",
    "DoubleEnsemble",
    "Evaluation",
    "FeatureScaler",
    "GatedModel",
    "IsolationForestGate",
    "ModelRegistry",
    "OnlineManager",
    "OneClassSVMGate",
    "RollingPlan",
    "StackingEnsemble",
    "TSDataset",
    "ForecastComparison",
    "MLSignalStrategy",
    "ModelFactory",
    "SampleWindows",
    "Split",
    "WalkForwardResult",
    "available_models",
    "binary_label",
    "catboost_factory",
    "compare_predictions",
    "conformal_prediction_intervals",
    "dissimilarity_index",
    "evaluate_predictions",
    "feature_importance",
    "fit_predict_walk_forward",
    "gated_factory",
    "label_horizon",
    "lightgbm_factory",
    "model_factory",
    "purged_kfold",
    "quantile_factory",
    "register_ml_signal",
    "sample_windows",
    "sklearn_factory",
    "walk_forward_splits",
    "xgboost_factory",
]


def __getattr__(name: str) -> object:
    # ml.strategy is an engine-layer bridge module (see vietquant.layers); loaded on first use
    # so that importing this package does not import the backtest engine.
    if name in _ENGINE:
        from importlib import import_module

        value = getattr(import_module("vietquant.ml.strategy"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_ENGINE})
