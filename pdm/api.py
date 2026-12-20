"""API de scoring FastAPI : `pdm-rul api` puis http://127.0.0.1:8000/docs."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from .config import SENSORS
from .pipeline import predict_dataframe

MAX_ROWS = 5000

Reading = create_model(
    "Reading",
    unit=(int, Field(ge=1, description="identifiant de la machine")),
    cycle=(int, Field(ge=1, description="numéro de cycle (1, 2, 3…)")),
    regime=(int, Field(ge=0, le=2, description="régime de fonctionnement 0, 1 ou 2")),
    **{s: (float, Field(allow_inf_nan=False)) for s in SENSORS},
)


class PredictRequest(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=MAX_ROWS)  # type: ignore[valid-type]
    alpha: float | None = Field(
        None, gt=0, lt=1, description="niveau d'erreur de l'intervalle (0,1 = intervalle à 90 %)"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("PDM_MODEL", "outputs/model.joblib"))
    app.state.bundle = joblib.load(path) if path.exists() else None
    app.state.model_path = str(path)
    yield


app = FastAPI(
    title="Maintenance prédictive : API de scoring",
    description="Prédit la durée de vie restante (RUL) avec un intervalle conforme et une recommandation.",
    version="1.0.0",
    lifespan=lifespan,
)


def _bundle():
    bundle = app.state.bundle
    if bundle is None:
        raise HTTPException(503, f"Modèle introuvable ({app.state.model_path}). Lancez d'abord : pdm-rul run")
    return bundle


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.bundle is not None}


@app.get("/model")
def model_info():
    b = _bundle()
    return {
        "model": b["model_name"],
        "n_features": len(b["feature_columns"]),
        "policy": b["policy"],
        "rul_cap": 125,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    import pandas as pd

    df = pd.DataFrame([r.model_dump() for r in req.readings])
    if df.duplicated(["unit", "cycle"]).any():
        raise HTTPException(422, "Doublons (unit, cycle) dans les mesures")
    for unit, g in df.groupby("unit"):
        cycles = sorted(g["cycle"])
        if cycles != list(range(1, len(cycles) + 1)):
            raise HTTPException(
                422, f"Machine {unit} : les cycles doivent être consécutifs à partir de 1 (historique complet requis)"
            )
    b = _bundle()
    out = predict_dataframe(b, df, req.alpha)
    records = json.loads(out.to_json(orient="records"))
    latest = json.loads(out.groupby("unit").tail(1).to_json(orient="records"))
    return {
        "model": b["model_name"],
        "alpha": req.alpha or b["policy"]["alpha"],
        "predictions": records,
        "latest": latest,
    }
