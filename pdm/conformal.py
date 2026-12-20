"""Prédiction conforme normalisée : des intervalles avec une garantie de couverture.

Idée : sur des données de calibration jamais vues, on mesure l'erreur |y - ŷ| rapportée à la
difficulté estimée σ(x). Le quantile de ces « scores » donne la largeur des intervalles :
    [ŷ - q·σ(x), ŷ + q·σ(x)]
qui contient la vraie valeur avec probabilité >= 1-α (si calibration et test sont échangeables).
"""

from __future__ import annotations

import math

import numpy as np

from .config import RUL_CAP


def conformal_quantile(scores, alpha: float) -> float:
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration vide")
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être dans ]0, 1[")
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(scores[k - 1])


class NormalizedConformal:
    def __init__(self, sigma_model, floor: float = 1.0):
        self.sigma_model = sigma_model
        self.floor = floor
        self.scores_: np.ndarray | None = None

    def sigma(self, X) -> np.ndarray:
        return np.maximum(self.sigma_model.predict(X), self.floor)

    def calibrate(self, X, y, pred) -> NormalizedConformal:
        self.scores_ = np.abs(np.asarray(y) - np.asarray(pred)) / self.sigma(X)
        return self

    def interval(self, X, pred, alpha: float = 0.1):
        if self.scores_ is None:
            raise RuntimeError("Calibrer d'abord")
        q = conformal_quantile(self.scores_, alpha)
        half = q * self.sigma(X)
        return np.clip(pred - half, 0, RUL_CAP), np.clip(pred + half, 0, RUL_CAP)


def coverage_report(y, lo, hi, edges=(0, 15, 40, 80, RUL_CAP + 1)) -> dict:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    inside = (y >= lo) & (y <= hi)
    out = {"coverage": float(inside.mean()), "mean_width": float((hi - lo).mean()), "by_rul": {}}
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = (y >= a) & (y < b)
        if m.any():
            out["by_rul"][f"{a}-{min(b - 1, RUL_CAP)}"] = {
                "n": int(m.sum()),
                "coverage": float(inside[m].mean()),
                "mean_width": float((hi - lo)[m].mean()),
            }
    return out
