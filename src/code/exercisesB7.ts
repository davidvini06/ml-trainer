/** Упражнения блока 7 (пайплайн и деплой): SimpleImputer, ColumnTransformer, дрейф, pydantic-валидация. */
import type { Exercise } from './exercises';

const py = String.raw;

export const B7_EXERCISES: Exercise[] = [
  {
    id: 'simple-imputer',
    block: 'b7',
    chapter: 'missing',
    title: 'SimpleImputer с индикатором пропуска',
    task: 'Напиши `imputer_fit(X, strategy)` и `imputer_transform(X, state)` — как `SimpleImputer(strategy=..., add_indicator=True)`. `X` — numpy-массив с `np.nan`. `strategy`: `"mean"`, `"median"` или `"most_frequent"` (при равенстве частот — наименьшее). `state` — что угодно, что вернул fit. Выход transform: заполненные столбцы, справа — индикаторы (0/1) только для столбцов, где пропуски были в **train**.',
    starter: py`import numpy as np


def imputer_fit(X, strategy):
    raise NotImplementedError


def imputer_transform(X, state):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def _mode(v):
    vals, counts = np.unique(v, return_counts=True)
    return vals[np.argmax(counts)]          # np.unique сортирует -> при равенстве берётся наименьшее


def imputer_fit(X, strategy):
    X = np.asarray(X, dtype=float)
    stats = []
    for j in range(X.shape[1]):
        v = X[~np.isnan(X[:, j]), j]
        stats.append({"mean": np.mean, "median": np.median, "most_frequent": _mode}[strategy](v))
    cols = np.where(np.isnan(X).any(axis=0))[0]
    return np.array(stats), cols


def imputer_transform(X, state):
    stats, cols = state
    X = np.asarray(X, dtype=float)
    mask = np.isnan(X)
    filled = np.where(mask, stats, X)
    return np.hstack([filled, mask[:, cols].astype(float)])
`,
    tests: py`import numpy as np
from sklearn.impute import SimpleImputer

rng = np.random.default_rng(3)
X = rng.integers(0, 6, (30, 4)).astype(float)
X[:, 1] = rng.normal(5, 2, 30)
X[rng.random((30, 4)) < 0.2] = np.nan
X[:, 2] = rng.integers(0, 3, 30)            # столбец без пропусков
Xq = rng.integers(0, 6, (8, 4)).astype(float)
Xq[rng.random((8, 4)) < 0.4] = np.nan


def test_matches_sklearn():
    """Совпадает с SimpleImputer(add_indicator=True) для mean, median, most_frequent"""
    for s in ["mean", "median", "most_frequent"]:
        ref = SimpleImputer(strategy=s, add_indicator=True).fit(X).transform(Xq)
        mine = imputer_transform(Xq, imputer_fit(X, s))
        assert mine.shape == ref.shape, f"{s}: форма {mine.shape} vs {ref.shape}"
        assert np.allclose(mine, ref), f"{s}: значения не совпали"


def test_indicator_from_train():
    """Индикаторы — по столбцам с пропусками в train, даже если в новых данных пропусков нет"""
    state = imputer_fit(X, "median")
    out = imputer_transform(np.ones((2, 4)), state)
    assert out.shape == (2, 4 + 3), f"форма {out.shape}: ожидалось 4 + 3 индикатора"
    assert np.all(out[:, 4:] == 0)
`,
    hints: [
      'Пропуски: `mask = np.isnan(X)`; наблюдённые значения столбца — `X[~mask[:, j], j]`.',
      'Мода с наименьшим при равенстве: `vals, counts = np.unique(v, return_counts=True); vals[np.argmax(counts)]`.',
      'Заполнение одной строкой: `np.where(mask, stats, X)` (stats транслируется по строкам). Индикаторы: `mask[:, cols]`, где `cols` вычислены на train.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'column-transformer',
    block: 'b7',
    chapter: 'missing',
    title: 'ColumnTransformer: числа и категории в одном пайплайне',
    task: 'Напиши `build_pipeline(num_cols, cat_cols)` → `Pipeline([("pre", ColumnTransformer(...)), ("clf", LogisticRegression(max_iter=1000))])`. Числа: медиана + индикатор пропуска, затем `StandardScaler`. Категории: заполнить пропуски строкой `"missing"`, затем one-hot, который **не падает** на новых категориях. Тест обучит пайплайн на pandas-таблице с пропусками и проверит ширину признаков, качество на CV и прогноз для строки с невиданной категорией.',
    starter: py`from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(num_cols, cat_cols):
    raise NotImplementedError
`,
    solution: py`from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(num_cols, cat_cols):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore")), cat_cols),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
`,
    tests: py`import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({
    "age": rng.integers(18, 70, n).astype(float),
    "income": rng.lognormal(10, 0.5, n),
    "visits": rng.poisson(3, n).astype(float),
    "city": rng.choice(["A", "B", "C", "D"], n),
    "plan": rng.choice(["free", "pro"], n),
})
logit = 0.04 * (df.age - 40) + 0.5 * (df.visits - 3) + np.where(df.plan == "pro", 1.2, -0.4) + np.where(df.city == "A", 0.8, 0)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
df.loc[rng.random(n) < 0.1, "income"] = np.nan
df.loc[rng.random(n) < 0.1, "visits"] = np.nan
df.loc[rng.random(n) < 0.05, "city"] = np.nan
NUM, CAT = ["age", "income", "visits"], ["city", "plan"]


def test_width():
    """Ширина: 3 числа + 2 индикатора + 5 категорий города (с "missing") + 2 тарифа = 12"""
    pipe = build_pipeline(NUM, CAT).fit(df, y)
    Z = pipe.named_steps["pre"].transform(df)
    assert Z.shape[1] == 12, f"признаков после предобработки: {Z.shape[1]}"


def test_cv_quality():
    """CV ROC-AUC > 0,7 — пайплайн учится (предобработка внутри CV, без утечки)"""
    auc = cross_val_score(build_pipeline(NUM, CAT), df, y, cv=5, scoring="roc_auc").mean()
    assert auc > 0.7, f"ROC-AUC {auc:.3f}"


def test_unknown_and_missing():
    """Новая категория и пропуски в проде не ломают прогноз"""
    pipe = build_pipeline(NUM, CAT).fit(df, y)
    row = pd.DataFrame([{"age": 30.0, "income": np.nan, "visits": np.nan, "city": "Z", "plan": "pro"}])
    p = pipe.predict_proba(row)[0, 1]
    assert 0 < p < 1
`,
    hints: [
      'Числовая ветка: `make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())`.',
      'Категориальная ветка: `make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore"))`.',
      '`ColumnTransformer([("num", ..., num_cols), ("cat", ..., cat_cols)])`, а пайплайн — с шагами `"pre"` и `"clf"`.',
    ],
    packages: ['numpy', 'pandas', 'scikit-learn'],
  },
  {
    id: 'drift-psi-ks',
    block: 'b7',
    chapter: 'monitoring',
    title: 'Дрейф: PSI и статистика Колмогорова–Смирнова',
    task: 'Напиши `psi(ref, cur, bins=10, eps=1e-4)`: внутренние границы — квантили эталона `k/bins` (`np.quantile`), объект попадает в бин `np.searchsorted(edges, x, side="left")`; доли меньше `eps` поднимаются до `eps`; PSI = Σ (q − p)·ln(q/p). И `ks_stat(a, b)` = max |F_a(x) − F_b(x)| по эмпирическим функциям распределения — без scipy.',
    starter: py`import numpy as np


def psi(ref, cur, bins=10, eps=1e-4):
    raise NotImplementedError


def ks_stat(a, b):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def psi(ref, cur, bins=10, eps=1e-4):
    edges = np.quantile(ref, np.arange(1, bins) / bins)
    p = np.bincount(np.searchsorted(edges, ref, side="left"), minlength=bins) / len(ref)
    q = np.bincount(np.searchsorted(edges, cur, side="left"), minlength=bins) / len(cur)
    p, q = np.maximum(p, eps), np.maximum(q, eps)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_stat(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    Fa = np.searchsorted(a, grid, side="right") / len(a)
    Fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(Fa - Fb)))
`,
    tests: py`import numpy as np
from scipy.special import rel_entr
from scipy.stats import ks_2samp

rng = np.random.default_rng(7)
ref = rng.normal(0, 1, 3000)


def test_ks_matches_scipy():
    """ks_stat совпадает с scipy.stats.ks_2samp, в том числе с повторяющимися значениями"""
    for cur in [rng.normal(0.3, 1, 1000), rng.normal(0, 2, 500), rng.integers(0, 5, 40).astype(float)]:
        base = ref if cur.size > 100 else rng.integers(0, 6, 30).astype(float)
        assert abs(ks_stat(base, cur) - ks_2samp(base, cur, method="asymp").statistic) < 1e-12


def test_psi_reference():
    """PSI = KL(q‖p) + KL(p‖q) по тем же бинам; ≈ 0 без сдвига, растёт со сдвигом"""
    edges = np.quantile(ref, np.arange(1, 10) / 10)
    for shift in [0.0, 0.2, 0.5, 1.0]:
        cur = rng.normal(shift, 1, 2000)
        p = np.maximum(np.bincount(np.searchsorted(edges, ref), minlength=10) / len(ref), 1e-4)
        q = np.maximum(np.bincount(np.searchsorted(edges, cur), minlength=10) / len(cur), 1e-4)
        expected = rel_entr(q, p).sum() + rel_entr(p, q).sum()
        assert abs(psi(ref, cur) - expected) < 1e-10, f"сдвиг {shift}: {psi(ref, cur):.5f} vs {expected:.5f}"
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.1 < psi(ref, rng.normal(1, 1, 2000))


def test_psi_empty_bin():
    """Пустой бин не даёт бесконечность"""
    v = psi(ref, rng.normal(10, 0.1, 500))
    assert np.isfinite(v) and v > 1
`,
    hints: [
      'Границы: `edges = np.quantile(ref, np.arange(1, bins) / bins)` — их `bins − 1`, крайние бины открыты.',
      'Доли: `np.bincount(np.searchsorted(edges, x, side="left"), minlength=bins) / len(x)`, потом `np.maximum(..., eps)`.',
      'ECDF в точке t: `np.searchsorted(np.sort(a), t, side="right") / len(a)`. Максимум разности достигается в одной из точек a ∪ b.',
    ],
    packages: ['numpy', 'scipy'],
  },
  {
    id: 'pydantic-request',
    block: 'b7',
    chapter: 'serving',
    title: 'Валидация запроса к /predict на pydantic',
    task: 'Опиши pydantic-модель `Client`: `tenure_months` — число от 0 до 600; `monthly_fee` — число ≥ 0 или `None` (по умолчанию `None`); `support_calls` — целое ≥ 0; `tariff` — одно из `"basic"`, `"standard"`, `"premium"`; `region` — строка длиной 1–40. Лишние поля запрещены. Напиши `handle(payload: dict)` → `(200, client.model_dump())` или `(422, sorted_fields)`, где `sorted_fields` — отсортированный список имён полей с ошибками (как FastAPI отдаёт 422).',
    starter: py`from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Client(BaseModel):
    pass


def handle(payload):
    raise NotImplementedError
`,
    solution: py`from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenure_months: float = Field(ge=0, le=600)
    monthly_fee: float | None = Field(default=None, ge=0)
    support_calls: int = Field(ge=0)
    tariff: Literal["basic", "standard", "premium"]
    region: str = Field(min_length=1, max_length=40)


def handle(payload):
    try:
        return 200, Client(**payload).model_dump()
    except ValidationError as e:
        return 422, sorted({str(err["loc"][0]) for err in e.errors()})
`,
    tests: py`GOOD = {"tenure_months": 5, "monthly_fee": 42.5, "support_calls": 4, "tariff": "basic", "region": "north"}


def test_good():
    """Корректный запрос: 200, пропущенный monthly_fee становится None"""
    code, body = handle(GOOD)
    assert code == 200 and body["tariff"] == "basic", (code, body)
    code, body = handle({k: v for k, v in GOOD.items() if k != "monthly_fee"})
    assert code == 200 and body["monthly_fee"] is None, (code, body)


def test_bad_fields():
    """Ошибочные поля: 422 и их имена"""
    cases = [
        ({**GOOD, "tariff": "gold"}, ["tariff"]),
        ({**GOOD, "support_calls": -1}, ["support_calls"]),
        ({**GOOD, "tenure_months": 700, "region": ""}, ["region", "tenure_months"]),
        ({k: v for k, v in GOOD.items() if k != "tariff"}, ["tariff"]),
        ({**GOOD, "monthly_fee": -3}, ["monthly_fee"]),
        ({**GOOD, "tenure_months": "много"}, ["tenure_months"]),
    ]
    for payload, fields in cases:
        assert handle(payload) == (422, fields), f"{payload} -> {handle(payload)}, ожидалось {fields}"


def test_extra_forbidden():
    """Опечатка в имени поля — 422, а не тихое игнорирование"""
    code, fields = handle({**GOOD, "tenure_month": 5})
    assert code == 422 and "tenure_month" in fields
`,
    hints: [
      'Лишние поля: `model_config = ConfigDict(extra="forbid")`.',
      'Диапазоны — через `Field(ge=..., le=..., min_length=..., max_length=...)`; список значений — `Literal["basic", "standard", "premium"]`; необязательное — `float | None = Field(default=None, ge=0)`.',
      'В `except ValidationError as e` имена полей — `err["loc"][0]` для каждого `err` в `e.errors()`.',
    ],
    packages: ['pydantic'],
  },
];
