"""Cross-validated training helpers for classical spectral regressors."""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline
import torch

from ..models.classical import (
    make_pca_svr,
    make_pls_regressor,
    make_scaled_pca_svr,
    make_scaled_svr,
)


def _validate_xy(X, y, name: str) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} features must have shape (samples, bands)")
    if X.shape[0] != y.size:
        raise ValueError(f"{name} features and targets have different sample counts")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name} features and targets must be finite")
    return X, y


def _make_cv_splits(X, y, groups, n_splits: int):
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    if groups is None:
        if X.shape[0] < n_splits:
            raise ValueError("n_splits cannot exceed the number of training samples")
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))
    else:
        groups = np.asarray(groups).reshape(-1)
        if groups.size != y.size:
            raise ValueError("groups must have one value per training sample")
        if np.unique(groups).size < n_splits:
            raise ValueError("n_splits cannot exceed the number of unique groups")
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups))

    smallest_fold_train = min(len(train_indices) for train_indices, _ in splits)
    max_components = min(X.shape[1], smallest_fold_train - 1)
    if max_components < 1:
        raise ValueError("Each CV training fold needs at least two samples")
    return splits, max_components


def _component_candidates(
    candidates: Sequence[int] | None, max_components: int
) -> list[int]:
    if candidates is None:
        return [value for value in (2, 4, 8, 12, 16) if value <= max_components] or [1]

    values = list(candidates)
    if not values or any(
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < 1
        or value > max_components
        for value in values
    ):
        raise ValueError(
            f"Component counts must be integers between 1 and {max_components}"
        )
    return values


def _variance_candidates(
    candidates: Sequence[int | float] | None, max_components: int
) -> list[int | float]:
    if candidates is None:
        return [0.8, 0.9, 0.95]

    values = list(candidates)
    valid = all(
        (
            isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_))
            and 1 <= value <= max_components
        )
        or (
            isinstance(value, (float, np.floating))
            and 0.0 < value < 1.0
        )
        for value in values
    )
    if not values or not valid:
        raise ValueError(
            "PCA components must be integers within the fold limit or "
            "fractions strictly between 0 and 1"
        )
    return values


def _search_and_evaluate(
    estimator,
    param_grid,
    X_train,
    y_train,
    X_valid,
    y_valid,
    groups_train,
    n_splits: int,
    n_jobs: int | None,
):
    X_train, y_train = _validate_xy(X_train, y_train, "Training")
    X_valid, y_valid = _validate_xy(X_valid, y_valid, "Validation")
    if X_train.shape[1] != X_valid.shape[1]:
        raise ValueError("Training and validation data must have the same bands")

    cv_splits, _ = _make_cv_splits(X_train, y_train, groups_train, n_splits)
    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv_splits,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)

    predictions = np.asarray(search.best_estimator_.predict(X_valid)).reshape(-1)
    pred_train = np.asarray(search.best_estimator_.predict(X_train)).reshape(-1)

    metrics = {
        "cv_rmse": float(-search.best_score_),
        "validation_rmse": float(np.sqrt(mean_squared_error(y_valid, predictions))),
        "validation_mae": float(mean_absolute_error(y_valid, predictions)),
    }
    print(f"Best parameters: {search.best_params_}")
    print(
        f"CV RMSE: {metrics['cv_rmse']:.4f} | "
        f"Validation RMSE: {metrics['validation_rmse']:.4f} | "
        f"Validation MAE: {metrics['validation_mae']:.4f}"
    )
    return search, metrics, {"train": pred_train, "val": predictions}


def train_pls_regression(
    X_train,
    y_train,
    X_valid,
    y_valid,
    groups_train=None,
    n_splits: int = 5,
    n_components: Sequence[int] | None = None,
    n_jobs: int | None = -1,
):
    X_train, y_train = _validate_xy(X_train, y_train, "Training")
    cv_splits, max_components = _make_cv_splits(
        X_train, y_train, groups_train, n_splits
    )
    components = _component_candidates(n_components, max_components)
    estimator = make_pls_regressor(n_components=components[0])
    return _search_and_evaluate(
        estimator,
        {"n_components": components},
        X_train,
        y_train,
        X_valid,
        y_valid,
        groups_train,
        n_splits,
        n_jobs,
    )


def train_scaled_svr(
    X_train,
    y_train,
    X_valid,
    y_valid,
    groups_train=None,
    n_splits: int = 5,
    C_values: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    epsilon_values: Sequence[float] = (0.01, 0.1, 0.5),
    gamma_values: Sequence[str | float] = ("scale", 0.01, 0.1, 1.0),
    n_jobs: int | None = -1,
):
    return _search_and_evaluate(
        make_scaled_svr(),
        {
            "svr__C": list(C_values),
            "svr__epsilon": list(epsilon_values),
            "svr__gamma": list(gamma_values),
        },
        X_train,
        y_train,
        X_valid,
        y_valid,
        groups_train,
        n_splits,
        n_jobs,
    )


def train_pca_svr(
    X_train,
    y_train,
    X_valid,
    y_valid,
    groups_train=None,
    n_splits: int = 5,
    pca_components: Sequence[int | float] | None = None,
    C_values: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    epsilon_values: Sequence[float] = (0.01, 0.1, 0.5),
    gamma_values: Sequence[str | float] = ("scale", 0.01, 0.1, 1.0),
    n_jobs: int | None = -1,
):
    X_train, y_train = _validate_xy(X_train, y_train, "Training")
    _, max_components = _make_cv_splits(
        X_train, y_train, groups_train, n_splits
    )
    components = _variance_candidates(pca_components, max_components)
    return _search_and_evaluate(
        make_pca_svr(),
        {
            "pca__n_components": components,
            "svr__C": list(C_values),
            "svr__epsilon": list(epsilon_values),
            "svr__gamma": list(gamma_values),
        },
        X_train,
        y_train,
        X_valid,
        y_valid,
        groups_train,
        n_splits,
        n_jobs,
    )


def train_scaled_pca_svr(
    X_train,
    y_train,
    X_valid,
    y_valid,
    groups_train=None,
    n_splits: int = 5,
    pca_components: Sequence[int | float] | None = None,
    C_values: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    epsilon_values: Sequence[float] = (0.01, 0.1, 0.5),
    gamma_values: Sequence[str | float] = ("scale", 0.01, 0.1, 1.0),
    n_jobs: int | None = -1,
):
    X_train, y_train = _validate_xy(X_train, y_train, "Training")
    _, max_components = _make_cv_splits(
        X_train, y_train, groups_train, n_splits
    )
    components = _variance_candidates(pca_components, max_components)
    return _search_and_evaluate(
        make_scaled_pca_svr(),
        {
            "pca__n_components": components,
            "svr__C": list(C_values),
            "svr__epsilon": list(epsilon_values),
            "svr__gamma": list(gamma_values),
        },
        X_train,
        y_train,
        X_valid,
        y_valid,
        groups_train,
        n_splits,
        n_jobs,
    )
