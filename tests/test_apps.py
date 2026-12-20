import pytest

pytest.importorskip("fastapi")
pytest.importorskip("streamlit")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from pdm.config import SENSORS  # noqa: E402
from pdm.pipeline import run  # noqa: E402
from pdm.simulate import simulate_fleet  # noqa: E402


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    run(n_units=60, seed=3, out_dir=out, quick=True, verbose=False)
    return out


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv("PDM_MODEL", str(model_dir / "model.joblib"))
    from pdm.api import app

    with TestClient(app) as c:
        yield c


def _payload(n_units=2, units_cycles=40, **extra):
    df = simulate_fleet(n_units, seed=99)
    df = df[df["cycle"] <= units_cycles]
    rows = df[["unit", "cycle", "regime", *SENSORS]].to_dict("records")
    return {"readings": rows, **extra}


def test_api_health_and_model(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model").json()
    assert info["n_features"] == 49 and "policy" in info


def test_api_predict(client):
    r = client.post("/predict", json=_payload(alpha=0.2))
    assert r.status_code == 200
    body = r.json()
    assert len(body["latest"]) == 2 and body["alpha"] == 0.2
    for p in body["predictions"]:
        assert 0 <= p["rul_low"] <= p["rul_pred"] + 1e-6 or p["rul_low"] <= p["rul_high"]
        assert p["rul_low"] <= p["rul_high"]


def test_api_rejects_bad_input(client):
    bad = _payload()
    bad["readings"][0]["regime"] = 7
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json={"readings": []}).status_code == 422
    assert client.post("/predict", json=_payload(alpha=1.5)).status_code == 422
    dup = _payload()
    dup["readings"].append(dup["readings"][0])
    assert client.post("/predict", json=dup).status_code == 422
    gap = _payload()
    gap["readings"] = [r for r in gap["readings"] if not (r["unit"] == 1 and r["cycle"] == 5)]
    assert client.post("/predict", json=gap).status_code == 422
    nan = _payload()
    nan["readings"][0]["s1"] = "NaN"
    assert client.post("/predict", json=nan).status_code == 422


def test_api_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("PDM_MODEL", str(tmp_path / "absent.joblib"))
    from pdm.api import app

    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=_payload()).status_code == 503


def test_dashboard_runs_without_error(model_dir, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PDM_MODEL", str(model_dir / "model.joblib"))
    script = Path(__file__).resolve().parents[1] / "pdm" / "dashboard.py"
    at = AppTest.from_file(str(script), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 5
    assert at.metric[0].label == "Machines"
    # source dérivée : l'onglet dérive doit alerter
    at.sidebar.radio[0].set_value("Simulée (capteurs dérivés)").run()
    assert not at.exception, at.exception
    assert any("dérive" in e.value or "ne ressemble plus" in e.value for e in at.error)
