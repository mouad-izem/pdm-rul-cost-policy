import json

import joblib
import pandas as pd

from pdm.cli import main
from pdm.pipeline import predict_dataframe, run


def test_end_to_end_quick(tmp_path):
    res = run(n_units=60, seed=3, out_dir=tmp_path, quick=True, verbose=False)
    assert res["test"]["hist_gradient_boosting"]["rmse"] < res["test"]["baseline_mediane"]["rmse"] / 2
    assert 0.7 < res["coverage"]["0.1"]["coverage"] <= 1
    pol = res["policies"]
    ml = next(v for k, v in pol.items() if k.startswith("ML point"))
    assert ml["cost_per_unit"] < pol["Aucune maintenance (panne)"]["cost_per_unit"]
    assert res["drift"]["n_drifted_features"] > res["drift"]["n_drifted_features_normal"]
    for name in ["model.joblib", "results.json", "figures/03_trajectoires.png", "figures/07_derive.png"]:
        assert (tmp_path / name).exists()
    assert json.loads((tmp_path / "results.json").read_text())["config"]["n_units"] == 60

    # prédiction sur de nouvelles données via la CLI
    new = tmp_path / "new.csv"
    assert main(["simulate", "--units", "4", "--seed", "99", "--out", str(new)]) == 0
    out = tmp_path / "pred.csv"
    assert main(["predict", "--model", str(tmp_path / "model.joblib"), "--csv", str(new), "--out", str(out)]) == 0
    pred = pd.read_csv(out)
    assert {"rul_pred", "rul_low", "rul_high", "maintenance_recommended"} <= set(pred.columns)
    assert (pred["rul_low"] <= pred["rul_high"]).all()

    # l'alerte ne doit jamais se « désactiver » une fois déclenchée sur une machine
    for _, g in pred.groupby("unit"):
        assert g["maintenance_recommended"].is_monotonic_increasing

    bundle = joblib.load(tmp_path / "model.joblib")
    wide = predict_dataframe(bundle, pd.read_csv(new), alpha=0.05)
    narrow = predict_dataframe(bundle, pd.read_csv(new), alpha=0.2)
    assert ((wide["rul_high"] - wide["rul_low"]) >= (narrow["rul_high"] - narrow["rul_low"]) - 1e-9).all()


def test_cli_errors(tmp_path, capsys):
    assert main(["predict", "--model", str(tmp_path / "nope.joblib"), "--csv", str(tmp_path / "x.csv")]) == 1
    assert "Erreur" in capsys.readouterr().err
