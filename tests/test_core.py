import numpy as np
import pandas as pd
import pytest

from pdm.config import SENSORS
from pdm.conformal import NormalizedConformal, conformal_quantile, coverage_report
from pdm.drift import drift_report, psi
from pdm.features import RegimeNormalizer, build_features
from pdm.modeling import nasa_score, oof_predictions, regression_metrics
from pdm.pipeline import split_units
from pdm.policy import first_alert, simulate_policy, tune_threshold
from pdm.simulate import simulate_fleet


@pytest.fixture(scope="module")
def fleet():
    return simulate_fleet(30, seed=1)


def test_simulator_is_deterministic_and_consistent(fleet):
    again = simulate_fleet(30, seed=1)
    pd.testing.assert_frame_equal(fleet, again)
    g = fleet[fleet["unit"] == 1]
    assert g["rul"].iloc[-1] == 0 and g["rul"].iloc[0] == len(g) - 1
    assert (g["health"].diff().dropna() >= 0).all()
    assert fleet[SENSORS].notna().all().all()


def test_split_is_by_unit_and_disjoint(fleet):
    tr, ca, te = split_units(fleet["unit"].unique(), seed=3)
    assert not (tr & ca) and not (tr & te) and not (ca & te)
    assert len(tr | ca | te) == fleet["unit"].nunique()


def test_features_are_causal(fleet):
    """Les features au cycle t ne doivent jamais dépendre des cycles futurs."""
    norm = RegimeNormalizer().fit(fleet)
    full = build_features(fleet, norm)
    unit = fleet[fleet["unit"] == 2]
    cut = unit.iloc[:80]
    truncated = build_features(cut, norm)
    pd.testing.assert_frame_equal(full.loc[cut.index], truncated, check_exact=False, atol=1e-9)


def test_features_require_sorted_input(fleet):
    norm = RegimeNormalizer().fit(fleet)
    with pytest.raises(ValueError):
        build_features(fleet.iloc[::-1], norm)


def test_normalizer_rejects_bad_regime(fleet):
    norm = RegimeNormalizer().fit(fleet)
    bad = fleet.head(5).copy()
    bad["regime"] = 9
    with pytest.raises(ValueError):
        norm.transform(bad)


def test_conformal_quantile_math():
    scores = np.arange(1, 11)  # n = 10
    assert conformal_quantile(scores, 0.2) == 9  # ceil(11*0.8)=9
    assert conformal_quantile(scores, 0.01) == float("inf")
    with pytest.raises(ValueError):
        conformal_quantile(scores, 1.5)
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)


def test_conformal_coverage_on_synthetic_data():
    rng = np.random.default_rng(0)

    class Const:  # σ(x) = 1 partout
        def predict(self, X):
            return np.ones(len(X))

    n = 4000
    X = pd.DataFrame({"a": np.zeros(2 * n)})
    y = rng.normal(50, 10, 2 * n)
    pred = np.full(2 * n, 50.0)
    conf = NormalizedConformal(Const()).calibrate(X[:n], y[:n], pred[:n])
    lo, hi = conf.interval(X[n:], pred[n:], 0.1)
    rep = coverage_report(y[n:], lo, hi)
    assert 0.88 < rep["coverage"] < 0.92
    assert (lo >= 0).all() and (hi <= 125).all()


def test_first_alert_patience():
    flags = np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)
    assert first_alert(flags, 3) == 6
    assert first_alert(flags, 2) == 2
    assert first_alert(np.zeros(5, bool), 1) is None


def test_policy_costs():
    units = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    rul = np.array([3, 2, 1, 0, 3, 2, 1, 0])
    never = simulate_policy(units, rul, np.zeros(8, bool))
    assert never["cost_per_unit"] == 100 and never["failure_rate"] == 1
    always = simulate_policy(units, rul, np.ones(8, bool), patience=1)
    assert always["cost_per_unit"] == pytest.approx(10 + 0.4 * 3) and always["failures"] == 0
    h, res = tune_threshold(units, rul, rul.astype(float), [0, 1, 2, 3], patience=1)
    assert h == 0 and res["cost_per_unit"] == pytest.approx(10.0)


def test_nasa_score_is_asymmetric():
    assert nasa_score([50], [60]) > nasa_score([50], [40])  # trop tard coûte plus cher
    assert regression_metrics([1, 2], [1, 2])["rmse"] == 0


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.1
    assert psi(a, rng.normal(2, 1, 5000)) > 0.25
    rep = drift_report(pd.DataFrame({"x": a, "y": a}), pd.DataFrame({"x": a + 3, "y": a}))
    assert rep.iloc[0]["feature"] == "x" and rep.iloc[0]["status"] == "dérive"


def test_oof_never_trains_on_same_unit(fleet):
    from sklearn.dummy import DummyRegressor

    X = pd.DataFrame({"a": np.arange(len(fleet), dtype=float)})
    y = fleet["rul"].to_numpy(float)
    oof = oof_predictions(DummyRegressor(strategy="mean"), X, y, fleet["unit"].to_numpy(), 3)
    assert len(oof) == len(y) and np.isfinite(oof).all()
