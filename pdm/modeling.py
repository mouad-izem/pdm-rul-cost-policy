"""Modèles de régression de la RUL, validation croisée par machine, métriques."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_models(seed: int = 7, quick: bool = False) -> dict:
    trees = 60 if quick else 150
    return {
        "baseline_mediane": DummyRegressor(strategy="median"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=trees, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=120 if quick else 300,
            learning_rate=0.06,
            max_leaf_nodes=24,
            l2_regularization=1.0,
            random_state=seed,
        ),
    }


def oof_predictions(model, X, y, groups, n_splits: int = 5) -> np.ndarray:
    """Prédictions « hors-pli » : chaque machine est prédite par un modèle qui ne l'a jamais vue."""
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict(X.iloc[va])
    return oof


def nasa_score(y, pred) -> float:
    """Score asymétrique (PHM08) moyen par ligne : prédire trop tard coûte plus cher que trop tôt."""
    d = np.asarray(pred) - np.asarray(y)
    return float(np.mean(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def regression_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(np.mean(np.abs(y - pred))),
        "nasa_score": nasa_score(y, pred),
    }
