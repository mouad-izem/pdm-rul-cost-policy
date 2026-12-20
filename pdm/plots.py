"""Figures du rapport (matplotlib, rendu sans écran)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import INFORMATIVE, RUL_CAP  # noqa: E402

C = {"blue": "#2a6fb0", "red": "#c9453a", "green": "#1f8a5b", "grey": "#8b97a5", "amber": "#d38a12"}


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_sensors(df, feats, unit, path):
    g = df[df["unit"] == unit]
    f = feats.loc[g.index]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for r, col in zip(range(3), [C["blue"], C["red"], C["green"]], strict=True):
        m = g["regime"] == r
        ax[0].scatter(g.loc[m, "cycle"], g.loc[m, "s1"], s=6, color=col, label=f"régime {r}")
    ax[0].set(title=f"Capteur brut s1 (machine {unit}) : dominé par le régime", xlabel="cycle")
    ax[0].legend(markerscale=2)
    for s in ["s1", "s2", "s3", "s4"]:
        ax[1].plot(g["cycle"], f[f"{s}_m20"], label=s)
    ax[1].set(title="Après normalisation + signature saine : la dégradation apparaît", xlabel="cycle")
    ax[1].legend()
    _save(fig, path)


def fig_models(table, path):
    names = list(table)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [table[n]["rmse"] for n in names], 0.4, label="RMSE", color=C["blue"])
    ax.bar(x + 0.2, [table[n]["mae"] for n in names], 0.4, label="MAE", color=C["amber"])
    ax.set_xticks(x, [n.replace("_", "\n") for n in names])
    ax.set(ylabel="erreur (cycles) — plus bas = mieux", title="Comparaison des modèles sur les machines de test")
    ax.legend()
    _save(fig, path)


def fig_trajectories(t_df, pred, lo, hi, units, path):
    fig, axes = plt.subplots(1, len(units), figsize=(4.2 * len(units), 3.6), sharey=True)
    for ax, u in zip(np.atleast_1d(axes), units, strict=True):
        m = (t_df["unit"] == u).to_numpy()
        cyc = t_df.loc[m, "cycle"]
        ax.fill_between(cyc, lo[m], hi[m], color=C["blue"], alpha=0.2, label="intervalle 90 %")
        ax.plot(cyc, pred[m], color=C["blue"], label="prédiction")
        ax.plot(cyc, np.minimum(t_df.loc[m, "rul"], RUL_CAP), color="black", ls="--", label="vérité")
        ax.set(title=f"Machine {u}", xlabel="cycle")
    np.atleast_1d(axes)[0].set_ylabel("RUL (cycles)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    _save(fig, path)


def fig_coverage(reports, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for alpha, rep in reports.items():
        buckets = list(rep["by_rul"])
        ax.plot(
            buckets,
            [rep["by_rul"][b]["coverage"] for b in buckets],
            marker="o",
            label=f"α={alpha} (cible {1 - float(alpha):.0%})",
        )
        ax.axhline(1 - float(alpha), color=C["grey"], ls=":", lw=1)
    ax.set(
        ylim=(0.5, 1.02),
        xlabel="RUL réelle (cycles)",
        ylabel="couverture",
        title="Couverture des intervalles selon la zone de vie",
    )
    ax.legend(fontsize=8)
    _save(fig, path)


def fig_policies(table, path):
    names = list(table)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    bars = ax.bar(
        range(len(names)),
        [table[n]["cost_per_unit"] for n in names],
        color=[C["red"], C["grey"], C["amber"], C["blue"], C["green"]][: len(names)],
    )
    for b, n in zip(bars, names, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1,
            f"{table[n]['failure_rate']:.0%} pannes",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(len(names)), [textwrap.fill(n.replace("\n", " "), 16) for n in names], fontsize=8)
    ax.set(ylabel="coût moyen par machine", title="Coût des politiques de maintenance (machines de test)")
    _save(fig, path)


def fig_importance(imp, path):
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.barh(
        [k for k, _ in items],
        [v for _, v in items],
        color=[C["green"] if k in INFORMATIVE else C["red"] for k, _ in items],
    )
    ax.set(
        xlabel="hausse du RMSE si le capteur est mélangé",
        title="Importance par capteur (vert = informatif, rouge = bruit pur)",
    )
    _save(fig, path)


def fig_drift(psi_df, cov_ref, cov_drift, path):
    top = psi_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]})
    ax[0].barh(top["feature"], top["psi"], color=[C["red"] if p > 0.25 else C["amber"] for p in top["psi"]])
    ax[0].axvline(0.25, color="black", ls="--", lw=1)
    ax[0].set(title="PSI par feature (flotte dérivée vs référence)", xlabel="PSI")
    ax[1].bar(["normal", "dérive"], [cov_ref, cov_drift], color=[C["green"], C["red"]])
    ax[1].axhline(0.9, color="black", ls=":")
    ax[1].set(ylim=(0, 1.05), title="Couverture de l'intervalle 90 %")
    _save(fig, path)
