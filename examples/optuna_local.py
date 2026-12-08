"""
Optuna локально: подбор гиперпараметров градиентного бустинга по кросс-валидации, сравнение с GridSearchCV.
В браузере (Pyodide) Optuna нет — запусти у себя:

    python3 -m venv .venv && .venv/bin/pip install optuna scikit-learn numpy
    .venv/bin/python examples/optuna_local.py
"""
import time

import numpy as np
import optuna
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split

X, y = make_classification(n_samples=3000, n_features=20, n_informative=8, weights=[0.8, 0.2], random_state=0)
X_tr, X_test, y_tr, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def objective(trial: optuna.Trial) -> float:
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),   # лог-шкала для «масштабных» параметров
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "max_iter": 300,
    }
    model = HistGradientBoostingClassifier(**params, random_state=0)
    # подбор только по train через CV — тест не трогаем
    return cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1).mean()


optuna.logging.set_verbosity(optuna.logging.WARNING)
t0 = time.time()
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=40)
print(f"Optuna (TPE), 40 испытаний, {time.time() - t0:.1f} с")
print("  лучшие параметры:", {k: round(v, 5) if isinstance(v, float) else v for k, v in study.best_params.items()})
print(f"  CV ROC-AUC: {study.best_value:.4f}")

# та же задача сеткой: 3 × 3 × 2 × 2 = 36 комбинаций — сравнимый бюджет
t0 = time.time()
grid = GridSearchCV(
    HistGradientBoostingClassifier(max_iter=300, random_state=0),
    {"learning_rate": [0.01, 0.05, 0.2], "max_leaf_nodes": [8, 16, 32],
     "min_samples_leaf": [10, 50], "l2_regularization": [1e-6, 1.0]},
    cv=cv, scoring="roc_auc", n_jobs=-1,
)
grid.fit(X_tr, y_tr)
print(f"\nGridSearchCV, {len(grid.cv_results_['params'])} комбинаций, {time.time() - t0:.1f} с")
print("  лучшие параметры:", grid.best_params_)
print(f"  CV ROC-AUC: {grid.best_score_:.4f}")

# финальная оценка — один раз, на отложенном тесте
best = HistGradientBoostingClassifier(**study.best_params, max_iter=300, random_state=0).fit(X_tr, y_tr)
print(f"\nТест (Optuna-модель): ROC-AUC {roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]):.4f}")
print(f"Тест (Grid-модель):   ROC-AUC {roc_auc_score(y_test, grid.predict_proba(X_test)[:, 1]):.4f}")

# история: лучшее значение после каждого испытания
best_so_far = np.maximum.accumulate([t.value for t in study.trials])
print("\nOptuna, лучшее после испытаний 1, 10, 20, 40:", np.round(best_so_far[[0, 9, 19, 39]], 4))
