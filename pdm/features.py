"""Pré-traitement causal : normalisation par régime, signature saine, fenêtres glissantes.

« Causal » = la valeur d'une feature au cycle t n'utilise que les cycles <= t. C'est indispensable
en production (on ne connaît pas le futur) et c'est vérifié par un test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import BASELINE_CYCLES, N_REGIMES, SENSORS, WINDOW_LONG, WINDOW_SHORT


class RegimeNormalizer:
    """Centre/réduit chaque capteur par régime, d'après le début de vie des machines d'entraînement."""

    def __init__(self, early_frac: float = 0.2):
        self.early_frac = early_frac
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> RegimeNormalizer:
        length = df.groupby("unit")["cycle"].transform("max")
        early = df[df["cycle"] <= self.early_frac * length]
        self.mu_ = np.zeros((N_REGIMES, len(SENSORS)))
        self.sd_ = np.ones((N_REGIMES, len(SENSORS)))
        for r in range(N_REGIMES):
            part = early.loc[early["regime"] == r, SENSORS]
            if len(part) < 2:
                raise ValueError(f"Pas assez de données pour le régime {r}")
            self.mu_[r] = part.mean().to_numpy()
            self.sd_[r] = part.std().replace(0, 1).to_numpy()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.mu_ is None:
            raise RuntimeError("Normaliseur non entraîné")
        regime = df["regime"].to_numpy().astype(int)
        if regime.min() < 0 or regime.max() >= N_REGIMES:
            raise ValueError("Régime hors plage")
        return (df[SENSORS].to_numpy(float) - self.mu_[regime]) / self.sd_[regime]


def _windows(a: np.ndarray, w: int) -> np.ndarray:
    """Fenêtres glissantes causales (début complété par la première valeur) : (n, k, w)."""
    padded = np.vstack([np.repeat(a[:1], w - 1, axis=0), a])
    return sliding_window_view(padded, w, axis=0)


def _unit_features(g: pd.DataFrame, norm: RegimeNormalizer) -> pd.DataFrame:
    z = norm.transform(g)
    n = len(z)
    idx = np.arange(n)
    cummean = np.cumsum(z, axis=0) / (idx + 1)[:, None]
    base = np.where((idx < BASELINE_CYCLES)[:, None], cummean, cummean[min(BASELINE_CYCLES, n) - 1])
    zc = z - base  # retire la signature propre à la machine
    short, long_ = _windows(zc, WINDOW_SHORT), _windows(zc, WINDOW_LONG)
    centered = np.arange(WINDOW_LONG) - (WINDOW_LONG - 1) / 2
    slope = (long_ * centered).sum(axis=2) / (centered**2).sum()
    parts = {}
    for j, s in enumerate(SENSORS):
        parts[f"{s}_m5"] = short[:, j].mean(axis=1)
        parts[f"{s}_m20"] = long_[:, j].mean(axis=1)
        parts[f"{s}_sd20"] = long_[:, j].std(axis=1)
        parts[f"{s}_sl20"] = slope[:, j]
    parts["cycle"] = g["cycle"].to_numpy(float)
    return pd.DataFrame(parts, index=g.index)


def build_features(df: pd.DataFrame, norm: RegimeNormalizer) -> pd.DataFrame:
    """Features alignées sur l'index de df. df doit être trié par (unit, cycle)."""
    if not df.sort_values(["unit", "cycle"]).index.equals(df.index):
        raise ValueError("df doit être trié par (unit, cycle)")
    return pd.concat([_unit_features(g, norm) for _, g in df.groupby("unit", sort=False)])


def sensor_of(feature: str) -> str:
    return feature.split("_")[0] if feature != "cycle" else "cycle"
