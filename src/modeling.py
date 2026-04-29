"""Model training, evaluation, and interpretation utilities for the churn project.

All functions are deterministic given a fixed random seed. The notebook
`03_modeling.ipynb` orchestrates the modeling flow; this module exposes the
units so that Phase 4 (business insights) can consume model predictions
without re-implementing the training flow.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import NUMERIC_FEATURES

DEFAULT_SEED: int = 42
DEFAULT_CV_FOLDS: int = 5
DEFAULT_BOOTSTRAP_RESAMPLES: int = 1000


# -----------------------------------------------------------------------------
# Pipeline builders
# -----------------------------------------------------------------------------


def _build_preprocessor(feature_columns: List[str]) -> ColumnTransformer:
    """ColumnTransformer that scales numeric features and passes through binaries.

    Scaling binary 0/1 features adds no value and obscures coefficient
    interpretation. Only the columns listed in ``NUMERIC_FEATURES`` are scaled.
    """
    numeric_to_scale = [c for c in NUMERIC_FEATURES if c in feature_columns]
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_to_scale)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_logistic_pipeline(
    feature_columns: List[str],
    C: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Standard scaler + LogisticRegression with class_weight='balanced'.

    L2 regularisation is the default in sklearn (`penalty='l2'`).
    """
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(feature_columns)),
            (
                "model",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def build_baseline() -> DummyClassifier:
    """DummyClassifier predicting the majority class. Lower-bound reference."""
    return DummyClassifier(strategy="most_frequent")


def build_random_forest(
    feature_columns: List[str],
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Random Forest comparator. Tree-based models do not require scaling."""
    return Pipeline(
        steps=[
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def build_gradient_boosting(
    feature_columns: List[str],
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Gradient Boosting comparator. Tree-based, no scaling needed.

    Note: sklearn's ``GradientBoostingClassifier`` does not support
    ``class_weight``. The model handles imbalance via ``subsample`` and
    sample weights at predict time if needed.
    """
    return Pipeline(
        steps=[
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=seed,
                ),
            ),
        ]
    )


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute the standard battery of binary classification metrics.

    Parameters
    ----------
    y_true : array-like, shape (n,)
        Binary ground-truth labels.
    y_proba : array-like, shape (n,)
        Predicted probabilities for the positive class.
    threshold : float
        Decision threshold on ``y_proba`` to produce hard labels.

    Returns
    -------
    dict
        Keys: ``auc_roc``, ``avg_precision``, ``brier``, ``precision``,
        ``recall``, ``f1``, ``f2``, ``threshold``.
    """
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, y_proba)),
        "avg_precision": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "threshold": float(threshold),
    }


def cross_validated_oof_proba(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    n_folds: int = DEFAULT_CV_FOLDS,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Out-of-fold predicted probabilities via stratified k-fold CV.

    Each row receives a prediction from a model that did not see it during
    training. Useful for honest threshold selection and for scoring.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return cross_val_predict(
        estimator, X, y, cv=skf, method="predict_proba", n_jobs=-1
    )[:, 1]


def find_optimal_threshold_f2(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Tuple[float, float]:
    """Find the threshold that maximises F2-score on the precision-recall curve.

    F2 weights recall twice as much as precision, which matches the business
    asymmetry in churn prediction: a false negative costs a lost customer,
    while a false positive only costs an avoidable retention attempt.

    Returns
    -------
    threshold : float
        The threshold that maximises F2.
    f2_at_best : float
        The F2-score at that threshold.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # precisions and recalls have length len(thresholds) + 1 (extra point for
    # threshold = +inf). Compute F2 for the matched (precision, recall) pairs
    # over the actual threshold range.
    p, r = precisions[:-1], recalls[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = np.where(
            (4 * p + r) > 0,
            5 * p * r / (4 * p + r),
            0.0,
        )
    best_idx = int(np.argmax(f2))
    return float(thresholds[best_idx]), float(f2[best_idx])


# -----------------------------------------------------------------------------
# Interpretability — odds ratios with bootstrap CI
# -----------------------------------------------------------------------------


def fit_logistic_and_extract_coefs(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.Series:
    """Fit a logistic pipeline and return its coefficients in feature space.

    The pipeline scales numeric features, so the returned coefficients are
    on the scaled scale (interpretable as 'effect of one standard deviation'
    for numerics, and 'effect of presence' for binaries that are passed
    through unchanged).
    """
    fitted = pipeline.fit(X, y)
    coef = fitted.named_steps["model"].coef_.ravel()
    feature_names = fitted.named_steps["preprocessor"].get_feature_names_out()
    return pd.Series(coef, index=feature_names)


def bootstrap_odds_ratios(
    pipeline_factory,
    X: pd.DataFrame,
    y: pd.Series,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Bootstrap confidence intervals for logistic regression odds ratios.

    Resamples the training data with replacement ``n_resamples`` times,
    refits the pipeline on each resample, and computes percentile 95 % CI
    for each odds ratio (= exp(coef)).

    Parameters
    ----------
    pipeline_factory : callable
        Zero-argument callable that returns a fresh, unfitted pipeline. Using
        a factory (instead of a single pipeline reused via ``clone``) avoids
        any state leakage between bootstrap iterations.
    X, y : training data.
    n_resamples : number of bootstrap samples.
    seed : RNG seed for reproducibility.
    verbose : if True, print progress every 100 iterations.

    Returns
    -------
    pd.DataFrame
        Indexed by feature name. Columns: ``odds_ratio_point``, ``or_ci_low``,
        ``or_ci_high``, ``coef_point``, ``coef_ci_low``, ``coef_ci_high``.
        ``*_point`` values come from a single fit on the full training set.
    """
    rng = np.random.RandomState(seed)
    n = len(X)
    X_arr = X.reset_index(drop=True)
    y_arr = y.reset_index(drop=True)

    # Point estimate from the full training set.
    point_pipeline = pipeline_factory()
    point_coefs = fit_logistic_and_extract_coefs(point_pipeline, X_arr, y_arr)

    # Bootstrap samples.
    coef_matrix = np.zeros((n_resamples, len(point_coefs)))
    for b in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        Xb = X_arr.iloc[idx].reset_index(drop=True)
        yb = y_arr.iloc[idx].reset_index(drop=True)
        # Skip degenerate resamples (extremely rare with n=5634).
        if yb.nunique() < 2:
            coef_matrix[b] = np.nan
            continue
        pipe = pipeline_factory()
        coefs = fit_logistic_and_extract_coefs(pipe, Xb, yb)
        coef_matrix[b] = coefs.reindex(point_coefs.index).values
        if verbose and (b + 1) % 100 == 0:
            print(f"  bootstrap iter {b+1}/{n_resamples}")

    coef_ci_low = np.nanpercentile(coef_matrix, 2.5, axis=0)
    coef_ci_high = np.nanpercentile(coef_matrix, 97.5, axis=0)

    result = pd.DataFrame({
        "coef_point": point_coefs.values,
        "coef_ci_low": coef_ci_low,
        "coef_ci_high": coef_ci_high,
        "odds_ratio_point": np.exp(point_coefs.values),
        "or_ci_low": np.exp(coef_ci_low),
        "or_ci_high": np.exp(coef_ci_high),
    }, index=point_coefs.index)

    # Mark significance: CI does not include OR=1.
    result["significant_at_95"] = (
        (result["or_ci_low"] > 1) | (result["or_ci_high"] < 1)
    )
    return result


def confusion_matrix_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame for human reading."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(
        cm,
        index=pd.Index(["actual_no_churn", "actual_churn"], name="real"),
        columns=pd.Index(["pred_no_churn", "pred_churn"], name="predicho"),
    )
