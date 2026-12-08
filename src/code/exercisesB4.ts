/** Упражнения блока 4 (валидация и подбор): сверка со sklearn.model_selection. */
import type { Exercise } from './exercises';

const py = String.raw;

export const B4_EXERCISES: Exercise[] = [
  {
    id: 'kfold-indices',
    block: 'b4',
    chapter: 'cv',
    title: 'KFold своими руками',
    task: 'Напиши `kfold_indices(n, k)` → список из `k` пар `(train_idx, val_idx)` (массивы numpy), как `KFold(n_splits=k)` без перемешивания: val — подряд идущие блоки, первые `n % k` фолдов на один объект больше.',
    starter: py`import numpy as np


def kfold_indices(n, k):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def kfold_indices(n, k):
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    idx = np.arange(n)
    folds, start = [], 0
    for s in sizes:
        val = idx[start:start + s]
        train = np.concatenate([idx[:start], idx[start + s:]])
        folds.append((train, val))
        start += s
    return folds
`,
    tests: py`import numpy as np
from sklearn.model_selection import KFold


def test_matches_sklearn():
    """Совпадает с KFold для разных n и k"""
    for n, k in [(10, 3), (23, 5), (7, 7), (100, 10)]:
        mine = kfold_indices(n, k)
        ref = list(KFold(k).split(np.zeros(n)))
        assert len(mine) == k
        for i, ((tr, va), (etr, eva)) in enumerate(zip(mine, ref)):
            assert np.array_equal(va, eva), f"n={n}, k={k}, фолд {i}: val {list(va)} vs {list(eva)}"
            assert np.array_equal(np.sort(tr), etr), f"n={n}, k={k}, фолд {i}: train не совпал"


def test_each_once():
    """Каждый объект ровно один раз в валидации"""
    vals = np.concatenate([va for _, va in kfold_indices(17, 4)])
    assert np.array_equal(np.sort(vals), np.arange(17))
`,
    hints: [
      'Размеры: `sizes = np.full(k, n // k); sizes[: n % k] += 1`.',
      'Иди по размерам, сдвигая `start`: val — `idx[start:start + s]`.',
      'train — всё остальное: `np.concatenate([idx[:start], idx[start + s:]])`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'time-series-split',
    block: 'b4',
    chapter: 'cv',
    title: 'TimeSeriesSplit: только прошлое → будущее',
    task: 'Напиши `ts_split(n, k)` → список из `k` пар `(train_idx, val_idx)`, как `TimeSeriesSplit(n_splits=k)`: размер val $\\lfloor n/(k+1)\\rfloor$, val-блоки идут подряд в конце ряда, train — все индексы до начала val.',
    starter: py`import numpy as np


def ts_split(n, k):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def ts_split(n, k):
    test_size = n // (k + 1)
    out = []
    for i in range(k):
        start = n - (k - i) * test_size
        out.append((np.arange(start), np.arange(start, start + test_size)))
    return out
`,
    tests: py`import numpy as np
from sklearn.model_selection import TimeSeriesSplit


def test_matches_sklearn():
    """Совпадает с TimeSeriesSplit"""
    for n, k in [(12, 3), (20, 4), (17, 5), (100, 6)]:
        for i, ((tr, va), (etr, eva)) in enumerate(zip(ts_split(n, k), TimeSeriesSplit(k).split(np.zeros(n)))):
            assert np.array_equal(tr, etr) and np.array_equal(va, eva), f"n={n}, k={k}, шаг {i}: train до {len(tr)}, val {list(va)[:3]}… vs {list(eva)[:3]}…"


def test_no_future():
    """В train нет ни одного индекса позже val"""
    for tr, va in ts_split(50, 5):
        assert tr.max() < va.min()
`,
    hints: [
      'Размер теста: `n // (k + 1)`.',
      'Шаг i (с нуля) начинается с `n - (k - i) * test_size`.',
      'train — `np.arange(start)`, val — `np.arange(start, start + test_size)`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'poly-degree',
    block: 'b4',
    chapter: 'complexity',
    title: 'Степень полинома по кросс-валидации',
    task: 'Напиши `cv_mse(x, y, degree, k)` — средний MSE на валидации по `KFold(k, shuffle=True, random_state=0)` для `np.polyfit(..., degree)` и `best_degree(x, y, degrees, k)` — степень с минимальным `cv_mse`. Ответ сверяется с `GridSearchCV` над `PolynomialFeatures + LinearRegression` на тех же фолдах.',
    starter: py`import numpy as np
from sklearn.model_selection import KFold


def cv_mse(x, y, degree, k=5):
    cv = KFold(k, shuffle=True, random_state=0)
    raise NotImplementedError


def best_degree(x, y, degrees, k=5):
    raise NotImplementedError
`,
    solution: py`import numpy as np
from sklearn.model_selection import KFold


def cv_mse(x, y, degree, k=5):
    cv = KFold(k, shuffle=True, random_state=0)
    errs = []
    for tr, va in cv.split(x):
        coef = np.polyfit(x[tr], y[tr], degree)
        errs.append(np.mean((np.polyval(coef, x[va]) - y[va]) ** 2))
    return float(np.mean(errs))


def best_degree(x, y, degrees, k=5):
    return min(degrees, key=lambda d: cv_mse(x, y, d, k))
`,
    tests: py`import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

_rng = np.random.default_rng(1)
_x = np.sort(_rng.uniform(-1, 1, 60))
_y = np.sin(3 * _x) + _rng.normal(0, 0.2, 60)


def test_cv_mse():
    """cv_mse совпадает с GridSearchCV (neg MSE) на тех же фолдах"""
    gs = GridSearchCV(make_pipeline(PolynomialFeatures(), LinearRegression()),
                      {"polynomialfeatures__degree": [1, 3, 5]}, cv=KFold(5, shuffle=True, random_state=0),
                      scoring="neg_mean_squared_error").fit(_x[:, None], _y)
    for d, s in zip([1, 3, 5], gs.cv_results_["mean_test_score"]):
        assert abs(cv_mse(_x, _y, d) + s) < 1e-8, f"degree {d}: {cv_mse(_x, _y, d)} vs {-s}"


def test_best():
    """Выбранная степень — не 0–1 (недообучение) и не 12 (переобучение)"""
    d = best_degree(_x, _y, list(range(0, 13)))
    assert 3 <= d <= 8, f"степень {d}"
`,
    hints: [
      '`for tr, va in cv.split(x):` — индексы train и val каждого фолда.',
      '`np.polyfit(x[tr], y[tr], degree)` → коэффициенты, `np.polyval(coef, x[va])` → предсказания.',
      '`min(degrees, key=lambda d: cv_mse(x, y, d, k))`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'grid-search',
    block: 'b4',
    chapter: 'tuning',
    title: 'GridSearchCV своими руками',
    task: 'Напиши `my_grid_search(X, y, alphas, cv)` → `(best_alpha, best_score)`: для каждого `alpha` посчитай средний `cross_val_score(Ridge(alpha=alpha), X, y, cv=cv, scoring="neg_mean_squared_error")` и выбери максимум (при равенстве — первый). Должно совпасть с `GridSearchCV`.',
    starter: py`import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score


def my_grid_search(X, y, alphas, cv):
    raise NotImplementedError
`,
    solution: py`import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score


def my_grid_search(X, y, alphas, cv):
    scores = [cross_val_score(Ridge(alpha=a), X, y, cv=cv, scoring="neg_mean_squared_error").mean() for a in alphas]
    i = int(np.argmax(scores))
    return alphas[i], scores[i]
`,
    tests: py`import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold

_rng = np.random.default_rng(2)
_X = _rng.normal(size=(80, 30))
_y = _X[:, :5] @ np.array([2.0, -1.0, 0.5, 1.5, -2.0]) + _rng.normal(0, 2.0, 80)
_alphas = [0.01, 0.1, 1.0, 10.0, 30.0, 100.0, 1000.0]
_cv = KFold(5, shuffle=True, random_state=0)


def test_matches_gridsearch():
    """Лучший alpha и его оценка совпадают с GridSearchCV"""
    a, s = my_grid_search(_X, _y, _alphas, _cv)
    gs = GridSearchCV(Ridge(), {"alpha": _alphas}, cv=_cv, scoring="neg_mean_squared_error").fit(_X, _y)
    assert a == gs.best_params_["alpha"], f"alpha {a} vs {gs.best_params_['alpha']}"
    assert abs(s - gs.best_score_) < 1e-10, f"score {s} vs {gs.best_score_}"


def test_interior():
    """Лучший alpha — не крайний: слабая регуляризация переобучается, сильная зануляет полезные веса"""
    a, _ = my_grid_search(_X, _y, _alphas, _cv)
    assert a not in (_alphas[0], _alphas[-1]), f"alpha {a} на краю сетки"
`,
    hints: [
      'Список средних оценок: `[cross_val_score(...).mean() for a in alphas]`.',
      'scoring="neg_mean_squared_error" — «больше лучше», поэтому ищем максимум.',
      '`i = int(np.argmax(scores))` — при равенстве argmax вернёт первый.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'pipeline-cv',
    block: 'b4',
    chapter: 'pipeline',
    title: 'Pipeline против утечки',
    task: 'Данные — чистый шум. Напиши `leaky_score(X, y)`: отбор 20 признаков `SelectKBest(f_classif)` **на всех данных**, затем `cross_val_score(LogisticRegression(), ..., cv=5)` — и `honest_score(X, y)`: то же, но отбор и модель внутри `Pipeline`. Обе функции возвращают среднюю accuracy. Тесты проверят, что утечка даёт иллюзию качества, а Pipeline — честные ≈ 0,5.',
    starter: py`import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


def leaky_score(X, y):
    raise NotImplementedError


def honest_score(X, y):
    raise NotImplementedError
`,
    solution: py`import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


def leaky_score(X, y):
    X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)      # отбор видел все фолды
    return cross_val_score(LogisticRegression(), X_sel, y, cv=5).mean()


def honest_score(X, y):
    pipe = Pipeline([("select", SelectKBest(f_classif, k=20)), ("clf", LogisticRegression())])
    return cross_val_score(pipe, X, y, cv=5).mean()
`,
    tests: py`import numpy as np

_cache = []


def _runs():
    if not _cache:
        for s in range(4):
            rng = np.random.default_rng(s)
            X = rng.normal(size=(60, 2000))
            y = np.array([0, 1] * 30)
            rng.shuffle(y)
            _cache.append((leaky_score(X, y), honest_score(X, y)))
    return _cache


def test_leak():
    """Отбор до CV на шуме даёт «качество» заметно выше 0,5"""
    leak = np.mean([a for a, _ in _runs()])
    assert leak > 0.75, f"утечка дала всего {leak:.3f} — отбор точно сделан на всех данных до CV?"


def test_honest():
    """Pipeline на шуме — около 0,5"""
    hon = np.mean([b for _, b in _runs()])
    assert abs(hon - 0.5) < 0.12, f"честная оценка {hon:.3f} — отбор точно внутри Pipeline?"
`,
    hints: [
      'Утечка: `X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)`, потом CV по `X_sel`.',
      'Честно: `Pipeline([("select", SelectKBest(f_classif, k=20)), ("clf", LogisticRegression())])`.',
      'В честном варианте в `cross_val_score` передаётся исходный `X` — отбор переобучается на каждом фолде.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
];
