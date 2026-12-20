"""Surveillance de dérive : l'indice de stabilité de population (PSI)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, bins: int = 10) -> float:
    """PSI < 0,1 : stable · 0,1–0,25 : à surveiller · > 0,25 : dérive significative."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(X_ref: pd.DataFrame, X_cur: pd.DataFrame) -> pd.DataFrame:
    rows = [(c, psi(X_ref[c], X_cur[c])) for c in X_ref.columns if c != "cycle"]
    out = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    out["status"] = np.where(out["psi"] > 0.25, "dérive", np.where(out["psi"] > 0.1, "à surveiller", "stable"))
    return out.reset_index(drop=True)
