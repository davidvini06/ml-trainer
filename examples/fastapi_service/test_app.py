"""pytest: контракт API и совпадение ответа с моделью. Перед запуском — python train.py."""
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app

GOOD = {"tenure_months": 5, "monthly_fee": 42.5, "support_calls": 4, "tariff": "basic", "region": "north"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:        # with — чтобы отработал lifespan (загрузка модели)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_matches_pipeline(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    bundle = joblib.load("model.joblib")
    expected = bundle["pipeline"].predict_proba(pd.DataFrame([GOOD])[bundle["features"]])[0, 1]
    assert abs(body["churn_probability"] - round(expected, 4)) < 1e-9
    assert body["model_version"] == bundle["model_version"]


def test_missing_fee_is_ok(client):
    r = client.post("/predict", json={**GOOD, "monthly_fee": None})
    assert r.status_code == 200


def test_unknown_region_is_ok(client):
    assert client.post("/predict", json={**GOOD, "region": "atlantis"}).status_code == 200


@pytest.mark.parametrize("bad", [
    {**GOOD, "tariff": "gold"},                 # не из списка
    {**GOOD, "support_calls": -1},              # отрицательное
    {k: v for k, v in GOOD.items() if k != "tenure_months"},   # нет поля
    {**GOOD, "extra": 1},                       # лишнее поле
    {**GOOD, "tenure_months": "много"},         # не число
])
def test_invalid_input_422(client, bad):
    assert client.post("/predict", json=bad).status_code == 422
