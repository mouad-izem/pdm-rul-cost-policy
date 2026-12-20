"""Simulateur de flotte de machines menées jusqu'à la panne.

Chaque machine a une santé cachée h(t) qui passe de 0 (neuve) à 1 (panne). Les capteurs
mesurent h à travers un gain, plus : un décalage par régime de fonctionnement (3 régimes
mélangés au hasard), une signature propre à la machine, et du bruit. Les capteurs s9..s12
ne contiennent aucune information de santé : ils servent de test pour l'explicabilité.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INFORMATIVE, N_REGIMES, N_SENSORS, SENSORS


def _physics(drift: bool):
    phys = np.random.default_rng(12345)  # même « modèle de machine » quelle que soit la flotte
    base = phys.uniform(20, 80, N_SENSORS)
    gain = np.zeros(N_SENSORS)
    gain[: len(INFORMATIVE)] = phys.choice([-1, 1], len(INFORMATIVE)) * phys.uniform(3, 9, len(INFORMATIVE))
    noise = phys.uniform(0.8, 1.6, N_SENSORS)
    regime_shift = phys.normal(0, 12, (N_REGIMES, N_SENSORS))
    if drift:  # vieillissement du parc / capteurs recalibrés : la distribution change
        gain[[2, 4]] *= 0.5
        regime_shift[2] += 6
        noise = noise * 1.4
    return base, gain, noise, regime_shift


def simulate_fleet(n_units: int = 200, seed: int = 0, drift: bool = False) -> pd.DataFrame:
    """Retourne un DataFrame (unit, cycle, regime, s1..s12, rul, health)."""
    rng = np.random.default_rng(seed)
    base, gain, noise, regime_shift = _physics(drift)
    frames = []
    for unit in range(1, n_units + 1):
        life = int(np.clip(rng.normal(210, 40), 110, 330))
        t = np.arange(1, life + 1)
        health = (t / life) ** rng.uniform(1.2, 2.5)
        probs = rng.dirichlet(np.ones(N_REGIMES) * 3)
        regime = rng.choice(N_REGIMES, size=life, p=probs)
        offset = rng.normal(0, 3, N_SENSORS)  # signature propre à la machine
        values = (
            base
            + regime_shift[regime]
            + offset
            + gain * health[:, None]
            + noise * rng.standard_normal((life, N_SENSORS))
        )
        df = pd.DataFrame(values, columns=SENSORS)
        df.insert(0, "regime", regime)
        df.insert(0, "cycle", t)
        df.insert(0, "unit", unit)
        df["rul"] = life - t
        df["health"] = health
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
