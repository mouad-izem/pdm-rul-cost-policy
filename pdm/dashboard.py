"""Tableau de bord Streamlit : `pdm-rul dashboard` (ou `streamlit run pdm/dashboard.py`)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from pdm.config import PATIENCE, RUL_CAP, SENSORS  # noqa: E402
from pdm.drift import drift_report  # noqa: E402
from pdm.features import build_features  # noqa: E402
from pdm.pipeline import alert_flags, predict_dataframe  # noqa: E402
from pdm.policy import simulate_policy  # noqa: E402
from pdm.simulate import simulate_fleet  # noqa: E402

BLUE, RED, GREEN, AMBER, GREY = "#2a6fb0", "#c9453a", "#1f8a5b", "#d38a12", "#8b97a5"
REQUIRED = ["unit", "cycle", "regime", *SENSORS]

st.set_page_config(page_title="Maintenance prédictive", page_icon="🛠️", layout="wide")


# ---------- données et modèle (mis en cache) ----------------------------------------------------
@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def simulated(n_units: int, seed: int, drift: bool) -> pd.DataFrame:
    return simulate_fleet(n_units, seed=seed, drift=drift)


@st.cache_data(show_spinner="Prédiction en cours…")
def score(model_path: str, df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    out = predict_dataframe(load_bundle(model_path), df, alpha)
    extra = ["unit", "cycle"] + [c for c in ("rul",) if c in df.columns]
    return out.merge(df[extra], on=["unit", "cycle"])


@st.cache_data(show_spinner=False)
def features_of(model_path: str, df: pd.DataFrame) -> pd.DataFrame:
    b = load_bundle(model_path)
    return build_features(df.sort_values(["unit", "cycle"]).reset_index(drop=True), b["normalizer"])[
        b["feature_columns"]
    ]


def current_cycles(df: pd.DataFrame, live: bool, seed: int) -> dict:
    """Cycle « actuel » de chaque machine : fin de l'historique, ou un stade aléatoire (vue en direct)."""
    last = df.groupby("unit")["cycle"].max()
    if not live:
        return last.to_dict()
    rng = np.random.default_rng(seed)
    return {u: int(max(25, rng.uniform(0.35, 0.97) * n)) if n > 25 else int(n) for u, n in last.items()}


def status_of(row, threshold: float) -> str:
    if row["alert"]:
        return "🔴 Intervenir"
    if row["rul_low"] <= 2 * threshold:
        return "🟠 À surveiller"
    return "🟢 OK"


# ---------- barre latérale -----------------------------------------------------------------------
st.sidebar.title("🛠️ Maintenance prédictive")
model_path = st.sidebar.text_input("Modèle", os.environ.get("PDM_MODEL", "outputs/model.joblib"))
if not Path(model_path).exists():
    st.error(f"Modèle introuvable : `{model_path}`. Lancez d'abord `pdm-rul run` dans un terminal.")
    st.stop()
bundle = load_bundle(model_path)

source = st.sidebar.radio("Flotte à analyser", ["Simulée (normale)", "Simulée (capteurs dérivés)", "Importer un CSV"])
if source == "Importer un CSV":
    up = st.sidebar.file_uploader("CSV : " + ", ".join(REQUIRED[:5]) + ", …", type="csv")
    if up is None:
        st.info("Importez un CSV avec les colonnes `unit, cycle, regime, s1…s12` (et `rul` si connue).")
        st.stop()
    fleet = pd.read_csv(up)
    missing = [c for c in REQUIRED if c not in fleet.columns]
    if missing:
        st.error(f"Colonnes manquantes : {', '.join(missing)}")
        st.stop()
    live = False
else:
    n_units = st.sidebar.slider("Nombre de machines", 10, 100, 40, 5)
    seed = st.sidebar.number_input("Graine", 0, 9999, 2024)
    live = st.sidebar.checkbox("Vue « en direct » (machines à des stades de vie différents)", True)
    fleet = simulated(n_units, int(seed), source.endswith("dérivés)"))
fleet = fleet.sort_values(["unit", "cycle"]).reset_index(drop=True)
has_truth = "rul" in fleet.columns

policy = bundle["policy"]
alpha = st.sidebar.select_slider(
    "Niveau d'erreur α de l'intervalle",
    [0.05, 0.1, 0.2],
    value=0.1,
    format_func=lambda a: f"{a} (intervalle à {1 - a:.0%})",
)
threshold = st.sidebar.slider(
    "Seuil d'alerte H (cycles)",
    0,
    80,
    int(policy["threshold"]),
    help="On recommande l'intervention quand la borne basse de la RUL passe sous H "
    f"pendant {policy['patience'] or PATIENCE} cycles de suite.",
)

scored = score(model_path, fleet, alpha)
scored["alert"] = alert_flags(scored["unit"].to_numpy(), scored["rul_low"].to_numpy(), threshold, policy["patience"])
now = current_cycles(fleet, live, int(seed) if source != "Importer un CSV" else 0)
current = scored[scored.apply(lambda r: r["cycle"] == now[r["unit"]], axis=1)].copy()
current["statut"] = current.apply(status_of, axis=1, threshold=threshold)

st.title("Maintenance prédictive : où en est ma flotte ?")
st.caption(
    f"Modèle : **{bundle['model_name']}** · intervalles conformes à {1 - alpha:.0%} · "
    "RUL = nombre de cycles avant la panne (plafonnée à 125)."
)

tab_fleet, tab_machine, tab_cost, tab_drift, tab_res = st.tabs(
    ["🚦 Flotte", "🔍 Machine", "💰 Décision & coût", "📉 Dérive", "📊 Résultats du projet"]
)

# ---------- onglet flotte ------------------------------------------------------------------------
with tab_fleet:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machines", len(current))
    c2.metric("🔴 À intervenir", int((current["statut"] == "🔴 Intervenir").sum()))
    c3.metric("🟠 À surveiller", int((current["statut"] == "🟠 À surveiller").sum()))
    c4.metric("🟢 OK", int((current["statut"] == "🟢 OK").sum()))
    cols = ["unit", "cycle", "statut", "rul_pred", "rul_low", "rul_high"] + (["rul"] if has_truth else [])
    table = current.sort_values("rul_low")[cols].rename(
        columns={
            "unit": "Machine",
            "cycle": "Cycle",
            "statut": "Statut",
            "rul_pred": "RUL prédite",
            "rul_low": "Borne basse",
            "rul_high": "Borne haute",
            "rul": "RUL réelle",
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "RUL prédite": st.column_config.ProgressColumn("RUL prédite", min_value=0, max_value=RUL_CAP, format="%.0f")
        },
    )
    st.caption(
        "Triées par urgence (borne basse de la RUL). La borne basse est volontairement prudente : "
        "on agit sur le pire cas plausible, pas sur la moyenne."
    )

# ---------- onglet machine -----------------------------------------------------------------------
with tab_machine:
    urgent = int(current.sort_values("rul_low")["unit"].iloc[0])
    units = sorted(fleet["unit"].unique())
    unit = st.selectbox("Machine", units, index=units.index(urgent), format_func=lambda u: f"Machine {u}")
    g = scored[scored["unit"] == unit]
    max_cycle = int(g["cycle"].max())
    cyc = st.slider("Cycle observé", 1, max_cycle, min(int(now[unit]), max_cycle)) if max_cycle > 1 else 1
    past = g[g["cycle"] <= cyc]
    row = past.iloc[-1]
    a, b, c = st.columns(3)
    a.metric("RUL prédite", f"{row['rul_pred']:.0f} cycles")
    b.metric("Intervalle", f"{row['rul_low']:.0f} – {row['rul_high']:.0f}")
    c.metric("Recommandation", "🔴 Intervenir" if row["alert"] else "Continuer")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.fill_between(past["cycle"], past["rul_low"], past["rul_high"], color=BLUE, alpha=0.2, label="intervalle")
    ax.plot(past["cycle"], past["rul_pred"], color=BLUE, label="RUL prédite")
    if has_truth:
        ax.plot(g["cycle"], np.minimum(g["rul"], RUL_CAP), "--", color="black", lw=1, label="RUL réelle")
    ax.axhline(threshold, color=RED, ls=":", label=f"seuil H = {threshold}")
    ax.axvline(cyc, color=GREY, lw=1)
    ax.set(xlabel="cycle", ylabel="RUL (cycles)", xlim=(0, max_cycle), ylim=(0, RUL_CAP + 5))
    ax.legend(loc="upper right", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    raw = fleet[fleet["unit"] == unit]
    z = pd.DataFrame(bundle["normalizer"].transform(raw), columns=SENSORS)
    smooth = z.rolling(10, min_periods=1).mean()
    smooth["cycle"] = raw["cycle"].to_numpy()
    shown = st.multiselect("Capteurs (normalisés par régime, lissés)", SENSORS, ["s1", "s3", "s5"])
    if shown:
        st.line_chart(smooth.set_index("cycle")[shown])
    st.caption("La dégradation n'est visible qu'après normalisation : les valeurs brutes sont dominées par le régime.")

# ---------- onglet décision ----------------------------------------------------------------------
with tab_cost:
    if not has_truth:
        st.info("Cet onglet nécessite la RUL réelle (colonne `rul`) pour rejouer les politiques.")
    else:
        st.markdown(
            "On rejoue chaque politique sur **l'historique complet** des machines jusqu'à leur panne. "
            "Panne non planifiée = **100** ; intervention = **10 + 0,4 × cycles de vie gaspillés**."
        )
        age = st.slider("Âge de remplacement fixe (cycles)", 60, 260, 150, 5)
        units_a, rul_a = scored["unit"].to_numpy(), scored["rul"].to_numpy()
        results = {
            "Aucune maintenance": simulate_policy(units_a, rul_a, np.zeros(len(scored), bool)),
            f"Âge fixe ({age})": simulate_policy(units_a, rul_a, (scored["cycle"] >= age).to_numpy(), 1),
            f"ML : ŷ ≤ {threshold}": simulate_policy(units_a, rul_a, (scored["rul_pred"] <= threshold).to_numpy()),
            f"ML conforme : borne basse ≤ {threshold}": simulate_policy(
                units_a, rul_a, (scored["rul_low"] <= threshold).to_numpy()
            ),
        }
        tab = pd.DataFrame(results).T[["cost_per_unit", "failure_rate", "mean_wasted_cycles"]]
        tab.columns = ["Coût par machine", "Taux de pannes", "Cycles gaspillés (moy.)"]
        left, right = st.columns([3, 2])
        left.dataframe(
            tab.style.format(
                {"Coût par machine": "{:.1f}", "Taux de pannes": "{:.0%}", "Cycles gaspillés (moy.)": "{:.1f}"}
            ),
            use_container_width=True,
        )
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.barh(list(results), tab["Coût par machine"], color=[RED, GREY, AMBER, BLUE])
        ax.invert_yaxis()
        ax.set(xlabel="coût moyen par machine")
        right.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Essayez de monter le seuil H : plus d'interventions précoces (gaspillage) mais moins de pannes. "
            "Le seuil par défaut a été optimisé sur d'autres machines (voir README)."
        )

# ---------- onglet dérive ------------------------------------------------------------------------
with tab_drift:
    report = drift_report(bundle["reference_features"], features_of(model_path, fleet))
    n_drift = int((report["status"] == "dérive").sum())
    n_watch = int((report["status"] == "à surveiller").sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Features en dérive (PSI > 0,25)", n_drift)
    d2.metric("À surveiller (0,1 – 0,25)", n_watch)
    d3.metric("PSI maximal", f"{report['psi'].max():.2f}")
    if n_drift > 0:
        st.error(
            "⚠️ La flotte ne ressemble plus aux données d'entraînement : les prédictions sont moins fiables. "
            "Vérifiez les capteurs et envisagez un ré-entraînement."
        )
    else:
        st.success("✅ Aucune dérive significative : la flotte ressemble aux données d'entraînement.")
    top = report.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top["feature"], top["psi"], color=[RED if p > 0.25 else AMBER if p > 0.1 else GREEN for p in top["psi"]])
    ax.axvline(0.25, color="black", ls="--", lw=1)
    ax.set(xlabel="PSI (indice de stabilité de population)")
    st.pyplot(fig)
    plt.close(fig)

# ---------- onglet résultats ---------------------------------------------------------------------
with tab_res:
    res_path = Path(model_path).parent / "results.json"
    if not res_path.exists():
        st.info("`results.json` introuvable à côté du modèle.")
    else:
        res = json.loads(res_path.read_text(encoding="utf-8"))
        st.subheader("Modèles (RMSE en cycles)")
        st.dataframe(
            pd.DataFrame(
                {
                    "CV (train)": {k: v["rmse"] for k, v in res["cv"].items()},
                    "Test": {k: v["rmse"] for k, v in res["test"].items()},
                }
            ).round(2)
        )
        cov = res["coverage"]["0.1"]
        st.metric("Couverture mesurée de l'intervalle à 90 %", f"{cov['coverage']:.1%}")
        st.subheader("Politiques de maintenance (machines de test)")
        st.dataframe(pd.DataFrame(res["policies"]).T[["cost_per_unit", "failure_rate"]].round(3))
        figs = sorted((Path(model_path).parent / "figures").glob("*.png"))
        for i in range(0, len(figs), 2):
            cols = st.columns(2)
            for col, f in zip(cols, figs[i : i + 2], strict=False):
                col.image(str(f), use_container_width=True)
