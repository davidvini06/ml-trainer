"""
Обучение одной командой: синтетические данные оттока → Pipeline (пропуски, масштаб, one-hot, модель) → model.joblib.

    python train.py            # печатает CV ROC-AUC и сохраняет model.joblib
"""
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_VERSION = "1.0.0"
NUM = ["tenure_months", "monthly_fee", "support_calls"]
CAT = ["tariff", "region"]
TARIFFS = ["basic", "standard", "premium"]
REGIONS = ["north", "south", "east", "west"]


def make_data(n=3000, seed=0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 72, n).astype(float),
        "monthly_fee": np.round(rng.normal(30, 10, n).clip(5), 2),
        "support_calls": rng.poisson(1.5, n).astype(float),
        "tariff": rng.choice(TARIFFS, n, p=[0.5, 0.35, 0.15]),
        "region": rng.choice(REGIONS, n),
    })
    logit = -1.0 - 0.04 * df.tenure_months + 0.03 * df.monthly_fee + 0.45 * df.support_calls + np.where(df.tariff == "basic", 0.6, 0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # пропуски: часть клиентов не указала ежемесячный платёж
    df.loc[rng.random(n) < 0.08, "monthly_fee"] = np.nan
    return df, y


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def main() -> None:
    X, y = make_data()
    pipe = build_pipeline()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"CV ROC-AUC: {auc.mean():.4f} ± {auc.std():.4f}")
    pipe.fit(X, y)
    bundle = {
        "pipeline": pipe,
        "model_version": MODEL_VERSION,
        "features": NUM + CAT,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cv_roc_auc": round(float(auc.mean()), 4),
        # эталонные распределения числовых признаков — для мониторинга дрейфа
        "reference": {c: X[c].dropna().quantile(np.linspace(0, 1, 11)).round(4).tolist() for c in NUM},
    }
    joblib.dump(bundle, "model.joblib")
    print("сохранено model.joblib:", json.dumps({k: v for k, v in bundle.items() if k in ("model_version", "sklearn_version", "cv_roc_auc")}))


if __name__ == "__main__":
    sys.exit(main())
