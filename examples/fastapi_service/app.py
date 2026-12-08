"""
FastAPI-сервис: модель загружается один раз при старте, вход валидируется pydantic, ответ содержит версию модели.

    uvicorn app:app --port 8000
    curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
         -d '{"tenure_months": 5, "monthly_fee": 42.5, "support_calls": 4, "tariff": "basic", "region": "north"}'
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = "model.joblib"
THRESHOLD = 0.5
log = logging.getLogger("predictions")
state: dict = {}


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")              # лишние поля — ошибка 422, а не тихое игнорирование
    tenure_months: float = Field(ge=0, le=600)
    monthly_fee: float | None = Field(default=None, ge=0)  # пропуск допустим — его заполнит импьютер в пайплайне
    support_calls: int = Field(ge=0, le=1000)
    tariff: Literal["basic", "standard", "premium"]
    region: str = Field(min_length=1, max_length=40)      # новый регион не ломает модель: handle_unknown="ignore"


class Prediction(BaseModel):
    churn_probability: float
    churn: bool
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load(MODEL_PATH)
    state.update(bundle)
    yield
    state.clear()


app = FastAPI(title="Churn model", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": state["model_version"], "sklearn_version": state["sklearn_version"]}


@app.post("/predict", response_model=Prediction)
def predict(client: Client) -> Prediction:
    t0 = time.perf_counter()
    row = pd.DataFrame([client.model_dump()])[state["features"]]
    row["monthly_fee"] = row["monthly_fee"].astype(float)     # None → NaN
    p = float(state["pipeline"].predict_proba(row)[0, 1])
    # лог для мониторинга: вход, выход, версия, задержка
    log.info(json.dumps({"input": client.model_dump(), "proba": round(p, 4), "version": state["model_version"],
                         "latency_ms": round(1000 * (time.perf_counter() - t0), 2)}))
    return Prediction(churn_probability=round(p, 4), churn=p >= THRESHOLD, model_version=state["model_version"])
