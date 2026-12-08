"""
CatBoost локально: категориальные признаки, eval_set + early stopping, важность признаков.
В браузере (Pyodide) CatBoost нет — запусти этот скрипт у себя:

    python3 -m venv .venv && .venv/bin/pip install catboost scikit-learn pandas numpy
    .venv/bin/python examples/catboost_local.py

Данные синтетические (генерируются здесь же): отток клиентов с категориями «город» и «тариф».
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 6000
cities = np.array([f"city_{i:02d}" for i in range(40)])
city_effect = dict(zip(cities, rng.normal(0, 0.8, len(cities))))       # у каждого города своя склонность к оттоку
tariffs = np.array(["basic", "plus", "pro", "family"])
tariff_effect = {"basic": 0.6, "plus": 0.0, "pro": -0.5, "family": -0.2}

df = pd.DataFrame({
    "city": rng.choice(cities, n, p=np.r_[np.full(10, 0.06), np.full(30, 0.4 / 30)]),   # 10 крупных и 30 мелких городов
    "tariff": rng.choice(tariffs, n),
    "months": rng.integers(1, 60, n),
    "support_calls": rng.poisson(1.5, n),
    "monthly_fee": np.round(rng.uniform(5, 50, n), 2),
})
logit = (-1.5 + df["city"].map(city_effect) + df["tariff"].map(tariff_effect)
         - 0.03 * df["months"] + 0.45 * df["support_calls"] + 0.01 * df["monthly_fee"])
df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

X, y = df.drop(columns="churn"), df["churn"]
cat_features = ["city", "tariff"]
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=0)
print(f"train {len(X_tr)}, val {len(X_val)}, test {len(X_test)}; доля оттока {y.mean():.3f}")

# ── CatBoost: категории передаём как есть, кодирование (ordered target statistics) — внутри ──
model = CatBoostClassifier(
    iterations=3000,             # с запасом: остановит early stopping
    learning_rate=0.05,
    depth=6,                     # глубина симметричного (oblivious) дерева
    eval_metric="AUC",
    random_seed=0,
    verbose=500,
)
model.fit(
    X_tr, y_tr,
    cat_features=cat_features,
    eval_set=(X_val, y_val),
    early_stopping_rounds=200,   # 200 итераций без улучшения AUC на val — стоп
    use_best_model=True,         # оставить деревья до лучшей итерации
)
print("лучшая итерация:", model.get_best_iteration(), "| деревьев в модели:", model.tree_count_)

proba = model.predict_proba(X_test)[:, 1]
print(f"CatBoost   test ROC-AUC {roc_auc_score(y_test, proba):.4f}, AP {average_precision_score(y_test, proba):.4f}")

# ── важность признаков: два типа из документации CatBoost ──
imp = pd.Series(model.get_feature_importance(type="PredictionValuesChange"), index=X.columns)
print("\nPredictionValuesChange (по умолчанию):\n", imp.sort_values(ascending=False).round(2).to_string())
val_pool = Pool(X_val, y_val, cat_features=cat_features)
lfc = pd.Series(model.get_feature_importance(val_pool, type="LossFunctionChange"), index=X.columns)
print("\nLossFunctionChange на val (насколько ухудшится лосс без признака):\n", lfc.sort_values(ascending=False).round(4).to_string())

# ── сравнение: sklearn-бустинг, категории как порядковые коды ──
hgb = HistGradientBoostingClassifier(categorical_features="from_dtype", early_stopping=True, random_state=0)
to_cat = lambda d: d.astype({c: "category" for c in cat_features})
hgb.fit(to_cat(X_tmp), y_tmp)
p2 = hgb.predict_proba(to_cat(X_test))[:, 1]
print(f"\nHistGradientBoosting test ROC-AUC {roc_auc_score(y_test, p2):.4f}, AP {average_precision_score(y_test, p2):.4f}")
