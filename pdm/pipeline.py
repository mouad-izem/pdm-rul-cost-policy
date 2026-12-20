"""Pipeline complet : simulation → features → modèles → conforme → décision → dérive → rapport."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor

from . import plots
from .config import INFORMATIVE, PATIENCE, RUL_CAP, SEED, SENSORS
from .conformal import NormalizedConformal, coverage_report
from .drift import drift_report
from .features import RegimeNormalizer, build_features, sensor_of
from .modeling import make_models, oof_predictions, regression_metrics
from .policy import first_alert, simulate_policy, tune_fixed_age, tune_threshold
from .simulate import simulate_fleet

ALPHAS = (0.05, 0.1, 0.2)
H_GRID = list(range(0, 82, 2))


def split_units(units, seed: int = SEED, fractions=(0.6, 0.2, 0.2)):
    """Découpage PAR MACHINE (jamais par ligne) : évite la fuite entre cycles d'une même machine."""
    units = np.array(sorted(units))
    perm = np.random.default_rng(seed).permutation(units)
    a = int(len(perm) * fractions[0])
    b = a + int(len(perm) * fractions[1])
    return set(perm[:a]), set(perm[a:b]), set(perm[b:])


def grouped_permutation_importance(model, X, y, seed: int = SEED) -> dict:
    """Mélange simultanément toutes les features d'un capteur et mesure la perte de précision."""
    rng = np.random.default_rng(seed)
    base = regression_metrics(y, model.predict(X))["rmse"]
    out = {}
    for s in SENSORS:
        cols = [c for c in X.columns if sensor_of(c) == s]
        Xp = X.copy()
        Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
        out[s] = regression_metrics(y, model.predict(Xp))["rmse"] - base
    return out


def alert_flags(units, signal, h, patience=PATIENCE):
    """Drapeau « action recommandée » par ligne (patience alertes consécutives atteintes)."""
    flags = np.zeros(len(units), bool)
    for u in np.unique(units):
        m = np.where(units == u)[0]
        t = first_alert(signal[m] <= h, patience)
        if t is not None:
            flags[m[t:]] = True
    return flags


def run(
    n_units: int = 240, seed: int = SEED, out_dir: str | Path = "outputs", quick: bool = False, verbose: bool = True
) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    log = (lambda m: print(f"[{time.time() - t0:5.1f}s] {m}")) if verbose else (lambda m: None)

    df = simulate_fleet(n_units, seed=seed)
    tr_u, ca_u, te_u = split_units(df["unit"].unique(), seed)
    tr, ca, te = (df["unit"].isin(s).to_numpy() for s in (tr_u, ca_u, te_u))
    log(
        f"Flotte : {n_units} machines, {len(df)} lignes — train/calib/test = "
        f"{len(tr_u)}/{len(ca_u)}/{len(te_u)} machines"
    )

    norm = RegimeNormalizer().fit(df[tr])
    X = build_features(df, norm)
    y = np.minimum(df["rul"].to_numpy(), RUL_CAP).astype(float)
    groups = df["unit"].to_numpy()
    log(f"Features : {X.shape[1]} colonnes (normalisation par régime, signature saine, fenêtres)")

    # --- 1. comparaison des modèles (validation croisée par machine sur le train) -----------
    models = make_models(seed, quick)
    cv, oof = {}, {}
    for name, model in models.items():
        oof[name] = oof_predictions(model, X[tr], y[tr], groups[tr])
        cv[name] = regression_metrics(y[tr], oof[name])
        log(f"CV {name:<24} RMSE {cv[name]['rmse']:.2f}")
    best = min((n for n in models if n != "baseline_mediane"), key=lambda n: cv[n]["rmse"])

    fitted = {n: clone(m).fit(X[tr], y[tr]) for n, m in models.items()}
    test = {n: regression_metrics(y[te], fitted[n].predict(X[te])) for n in models}
    model = fitted[best]
    log(f"Meilleur modèle (CV) : {best} — RMSE test {test[best]['rmse']:.2f}")

    # --- 2. incertitude : prédiction conforme normalisée ------------------------------------
    sigma_model = HistGradientBoostingRegressor(
        max_iter=100 if quick else 200, learning_rate=0.06, max_leaf_nodes=16, random_state=seed
    )
    sigma_model.fit(X[tr], np.abs(y[tr] - oof[best]))
    conf = NormalizedConformal(sigma_model).calibrate(X[ca], y[ca], model.predict(X[ca]))
    pred = model.predict(X)
    intervals = {a: conf.interval(X, pred, a) for a in ALPHAS}
    coverage = {str(a): coverage_report(y[te], intervals[a][0][te], intervals[a][1][te]) for a in ALPHAS}
    log("Couverture test : " + ", ".join(f"α={a} → {coverage[str(a)]['coverage']:.1%}" for a in ALPHAS))

    # --- 3. explicabilité vs vérité terrain du simulateur -----------------------------------
    sample = np.where(te)[0][:: max(1, te.sum() // 4000)]
    importance = grouped_permutation_importance(model, X.iloc[sample], y[sample], seed)
    top8 = sorted(importance, key=importance.get, reverse=True)[:8]
    recovered = len(set(top8) & set(INFORMATIVE))
    log(f"Importance : {recovered}/8 des capteurs les plus importants sont vraiment informatifs")

    # --- 4. décision : coût des politiques de maintenance -----------------------------------
    units, rul = df["unit"].to_numpy(), df["rul"].to_numpy()
    h_pt, _ = tune_threshold(units[ca], rul[ca], pred[ca], H_GRID)
    best_conf = None
    for a in ALPHAS:
        h, res = tune_threshold(units[ca], rul[ca], intervals[a][0][ca], H_GRID)
        if best_conf is None or res["cost_per_unit"] < best_conf[2]["cost_per_unit"]:
            best_conf = (a, h, res)
    a_c, h_c, _ = best_conf
    age, _ = tune_fixed_age(df[tr | ca], range(60, 260, 5))

    policies = {
        "Aucune maintenance\n(panne)": simulate_policy(units[te], rul[te], np.zeros(te.sum(), bool)),
        f"Âge fixe\n({age:.0f} cycles)": simulate_policy(units[te], rul[te], df.loc[te, "cycle"].to_numpy() >= age, 1),
        f"ML point\n(ŷ ≤ {h_pt:.0f})": simulate_policy(units[te], rul[te], pred[te] <= h_pt),
        f"ML conforme\n(borne basse α={a_c} ≤ {h_c:.0f})": simulate_policy(
            units[te], rul[te], intervals[a_c][0][te] <= h_c
        ),
    }
    n_te = len(te_u)
    policies["Oracle\n(parfait)"] = {
        "cost_per_unit": 10.0,
        "failures": 0,
        "failure_rate": 0.0,
        "mean_wasted_cycles": 0.0,
        "n_units": n_te,
    }
    for k, v in policies.items():
        log(f"Politique {k.replace(chr(10), ' '):<44} coût {v['cost_per_unit']:6.1f}  pannes {v['failure_rate']:.0%}")

    # --- 5. dérive : une flotte dont les capteurs ont changé ----------------------------------
    d_df = simulate_fleet(max(40, n_units // 4), seed=seed + 1000, drift=True)
    Xd = build_features(d_df, norm)
    yd = np.minimum(d_df["rul"].to_numpy(), RUL_CAP)
    pd_pred = model.predict(Xd)
    lo_d, hi_d = conf.interval(Xd, pd_pred, 0.1)
    cov_drift = float(((yd >= lo_d) & (yd <= hi_d)).mean())
    psi_ok = drift_report(X[tr], X[te])
    psi_dr = drift_report(X[tr], Xd)
    drift = {
        "coverage_normal": coverage["0.1"]["coverage"],
        "coverage_drift": cov_drift,
        "rmse_drift": regression_metrics(yd, pd_pred)["rmse"],
        "rmse_normal": test[best]["rmse"],
        "mean_width_normal": coverage["0.1"]["mean_width"],
        "mean_width_drift": float((hi_d - lo_d).mean()),
        "max_psi_normal": float(psi_ok["psi"].max()),
        "max_psi_drift": float(psi_dr["psi"].max()),
        "n_drifted_features": int((psi_dr["psi"] > 0.25).sum()),
        "n_drifted_features_normal": int((psi_ok["psi"] > 0.25).sum()),
    }
    log(
        f"Dérive : couverture {drift['coverage_normal']:.1%} → {cov_drift:.1%}, "
        f"{drift['n_drifted_features']} features en dérive (PSI>0,25) "
        f"vs {drift['n_drifted_features_normal']} sans dérive"
    )

    # --- 6. sorties ------------------------------------------------------------------------
    fig = out / "figures"
    u_show = sorted(te_u)[:3]
    plots.fig_sensors(df, X, sorted(tr_u)[0], fig / "01_capteurs.png")
    plots.fig_models({k: v for k, v in test.items()}, fig / "02_modeles.png")
    plots.fig_trajectories(
        df[te], pred[te], intervals[0.1][0][te], intervals[0.1][1][te], u_show, fig / "03_trajectoires.png"
    )
    plots.fig_coverage({str(a): coverage[str(a)] for a in ALPHAS}, fig / "04_couverture.png")
    plots.fig_policies(policies, fig / "05_politiques.png")
    plots.fig_importance(importance, fig / "06_importance.png")
    plots.fig_drift(psi_dr, coverage["0.1"]["coverage"], cov_drift, fig / "07_derive.png")

    bundle = {
        "normalizer": norm,
        "model": model,
        "model_name": best,
        "conformal": conf,
        "policy": {"alpha": a_c, "threshold": h_c, "patience": PATIENCE},
        "feature_columns": list(X.columns),
        "reference_features": X[tr].sample(3000, random_state=seed, replace=len(X[tr]) < 3000),
    }
    joblib.dump(bundle, out / "model.joblib")

    results = {
        "config": {
            "n_units": n_units,
            "seed": seed,
            "rows": len(df),
            "rul_cap": RUL_CAP,
            "units": {"train": len(tr_u), "calibration": len(ca_u), "test": len(te_u)},
        },
        "cv": cv,
        "test": test,
        "best_model": best,
        "coverage": coverage,
        "importance": importance,
        "importance_informative_recovered": recovered,
        "policies": {k.replace("\n", " "): v for k, v in policies.items()},
        "policy_params": {
            "point_threshold": h_pt,
            "conformal_alpha": a_c,
            "conformal_threshold": h_c,
            "fixed_age": age,
        },
        "drift": drift,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Terminé : {out}/results.json, model.joblib, figures/")
    return results


def predict_dataframe(bundle: dict, df: pd.DataFrame, alpha: float | None = None) -> pd.DataFrame:
    """Prédit RUL + intervalle + recommandation pour de nouvelles données (unit, cycle, regime, s1..s12)."""
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    X = build_features(df, bundle["normalizer"])[bundle["feature_columns"]]
    pred = bundle["model"].predict(X)
    a = alpha or bundle["policy"]["alpha"]
    lo, hi = bundle["conformal"].interval(X, pred, a)
    flag = alert_flags(df["unit"].to_numpy(), lo, bundle["policy"]["threshold"], bundle["policy"]["patience"])
    return pd.DataFrame(
        {
            "unit": df["unit"],
            "cycle": df["cycle"],
            "rul_pred": pred.round(1),
            "rul_low": lo.round(1),
            "rul_high": hi.round(1),
            "maintenance_recommended": flag,
        }
    )
