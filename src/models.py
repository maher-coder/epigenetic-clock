"""
Model training for epigenetic age prediction.
Primary model: HistGradientBoostingRegressor (sklearn).
Comparison: LightGBM, CatBoost, ElasticNet.

Our thesis: gradient boosting beats a 40.7M-param MLP on tabular methylation data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import cross_val_score, GroupKFold
from sklearn.metrics import mean_absolute_error
import optuna
import joblib
from pathlib import Path


def train_histgbr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    n_trials: int = 100,
    seed: int = 42,
) -> HistGradientBoostingRegressor:
    """
    Train HistGradientBoostingRegressor with Optuna hyperparameter search.

    HistGBR advantages over their DNN:
    - Native NaN handling (critical for CpG data with missing values)
    - No feature scaling needed
    - Built-in early stopping
    - ~100K effective parameters (vs 40.7M)
    - Minutes to train (vs hours on V100)
    """

    def objective(trial):
        params = {
            "max_iter": trial.suggest_int("max_iter", 200, 2000),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
            "max_bins": trial.suggest_int("max_bins", 64, 255),
            "random_state": seed,
            "early_stopping": True,
            "n_iter_no_change": 20,
            "validation_fraction": 0.15,
        }

        model = HistGradientBoostingRegressor(**params)
        # 5-fold CV for robust estimate
        scores = cross_val_score(
            model, X_train, y_train,
            cv=5, scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return -scores.mean()  # Optuna minimizes

    study = optuna.create_study(direction="minimize", seed=seed)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # Train final model with best params
    best_params = study.best_params
    best_params["random_state"] = seed
    best_params["early_stopping"] = True
    best_params["n_iter_no_change"] = 20
    best_params["validation_fraction"] = 0.15

    model = HistGradientBoostingRegressor(**best_params)
    model.fit(X_train, y_train)

    print(f"\nBest MAE (CV): {study.best_value:.3f}")
    print(f"Best params: {best_params}")

    return model


def train_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> ElasticNetCV:
    """
    ElasticNet baseline — this is what most epigenetic clocks use.
    If we can't beat this, something is wrong.
    """
    model = ElasticNetCV(
        l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99],
        alphas=np.logspace(-4, 1, 50),
        cv=5,
        max_iter=10000,
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    print(f"Best alpha: {model.alpha_:.6f}")
    print(f"Best l1_ratio: {model.l1_ratio_:.2f}")
    print(f"Non-zero coefficients: {np.sum(model.coef_ != 0)} / {len(model.coef_)}")

    return model


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 100,
    seed: int = 42,
):
    """LightGBM comparison model."""
    import lightgbm as lgb

    def objective(trial):
        params = {
            "objective": "regression",
            "metric": "mae",
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "random_state": seed,
            "verbosity": -1,
        }

        model = lgb.LGBMRegressor(**params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=5, scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return -scores.mean()

    study = optuna.create_study(direction="minimize", seed=seed)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_params["random_state"] = seed
    best_params["verbosity"] = -1

    model = lgb.LGBMRegressor(**best_params)
    model.fit(X_train, y_train)

    print(f"\nBest MAE (CV): {study.best_value:.3f}")
    return model


def save_model(model, path: str):
    """Save trained model."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path: str):
    """Load trained model."""
    return joblib.load(path)
