"""Validation de la garantie de couverture sur plusieurs découpages aléatoires de machines."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import RUL_CAP, SEED
from .conformal import NormalizedConformal
from .features import RegimeNormalizer, build_features
from .modeling import oof_predictions
from .pipeline import split_units
from .simulate import simulate_fleet


def coverage_over_splits(n_units: int = 240, n_repeats: int = 10, alpha: float = 0.1, seed: int = SEED) -> dict:
    """Répète « train / calibration / test » avec des découpages différents.

    Une seule mesure de couverture est bruitée (peu de machines, cycles corrélés) : la moyenne
    sur plusieurs découpages dit si la garantie tient vraiment.
    """
    df = simulate_fleet(n_units, seed=seed)
    y = np.minimum(df["rul"].to_numpy(), RUL_CAP).astype(float)
    groups = df["unit"].to_numpy()
    covs = []
    for r in range(n_repeats):
        tr_u, ca_u, te_u = split_units(df["unit"].unique(), seed=1000 + r)
        tr, ca, te = (df["unit"].isin(s).to_numpy() for s in (tr_u, ca_u, te_u))
        X = build_features(df, RegimeNormalizer().fit(df[tr]))
        model = HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.06, max_leaf_nodes=24, l2_regularization=1.0, random_state=seed
        )
        oof = oof_predictions(model, X[tr], y[tr], groups[tr])
        model.fit(X[tr], y[tr])
        sigma = HistGradientBoostingRegressor(
            max_iter=100, learning_rate=0.06, max_leaf_nodes=16, random_state=seed
        ).fit(X[tr], np.abs(y[tr] - oof))
        conf = NormalizedConformal(sigma).calibrate(X[ca], y[ca], model.predict(X[ca]))
        lo, hi = conf.interval(X[te], model.predict(X[te]), alpha)
        covs.append(float(((y[te] >= lo) & (y[te] <= hi)).mean()))
    return {
        "target": 1 - alpha,
        "n_repeats": n_repeats,
        "coverages": covs,
        "mean": float(np.mean(covs)),
        "std": float(np.std(covs, ddof=1)),
        "min": float(np.min(covs)),
        "max": float(np.max(covs)),
    }
