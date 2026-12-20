"""Politiques de maintenance : transformer une prédiction en décision, et la chiffrer en coût."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST_FAILURE, COST_PLANNED, COST_WASTE_PER_CYCLE, PATIENCE


def first_alert(flags: np.ndarray, patience: int = PATIENCE) -> int | None:
    """Indice du premier cycle où `patience` alertes consécutives sont atteintes."""
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= patience:
            return i
    return None


def simulate_policy(units: np.ndarray, rul_true: np.ndarray, flags: np.ndarray, patience: int = PATIENCE) -> dict:
    """Rejoue la politique sur chaque machine (lignes triées par cycle) et totalise le coût."""
    total, failures, waste, n = 0.0, 0, [], 0
    for u in np.unique(units):
        m = units == u
        t = first_alert(flags[m], patience)
        n += 1
        if t is None:  # aucune alerte : la machine tombe en panne
            total += COST_FAILURE
            failures += 1
        else:  # intervention planifiée, vie restante gaspillée
            left = float(rul_true[m][t])
            total += COST_PLANNED + COST_WASTE_PER_CYCLE * left
            waste.append(left)
    return {
        "cost_per_unit": total / n,
        "failures": failures,
        "failure_rate": failures / n,
        "mean_wasted_cycles": float(np.mean(waste)) if waste else 0.0,
        "n_units": n,
    }


def tune_threshold(units, rul_true, signal, grid, patience: int = PATIENCE) -> tuple[float, dict]:
    """Seuil H minimisant le coût : on alerte quand signal <= H."""
    best = None
    for h in grid:
        res = simulate_policy(units, rul_true, signal <= h, patience)
        if best is None or res["cost_per_unit"] < best[1]["cost_per_unit"]:
            best = (float(h), res)
    return best


def tune_fixed_age(df: pd.DataFrame, grid) -> tuple[float, dict]:
    """Politique « remplacer à l'âge A » : le meilleur âge unique d'après l'historique de flotte."""
    best = None
    for a in grid:
        res = simulate_policy(df["unit"].to_numpy(), df["rul"].to_numpy(), (df["cycle"] >= a).to_numpy(), patience=1)
        if best is None or res["cost_per_unit"] < best[1]["cost_per_unit"]:
            best = (float(a), res)
    return best
