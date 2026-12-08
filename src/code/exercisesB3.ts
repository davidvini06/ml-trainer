/** Упражнения блока 3 (деревья и ансамбли): своя реализация сверяется со sklearn. */
import type { Exercise } from './exercises';

const py = String.raw;

export const B3_EXERCISES: Exercise[] = [
  {
    id: 'tree-impurity',
    block: 'b3',
    chapter: 'tree',
    title: 'Gini, энтропия и прирост информации',
    task: 'Напиши `gini(y)`, `entropy(y)` (в битах) для массива меток `0…K−1` и `information_gain(y, left_mask, criterion)` — уменьшение impurity при разбиении на `y[left_mask]` и `y[~left_mask]` (веса — доли объектов). `criterion` — `"gini"` или `"entropy"`.',
    starter: py`import numpy as np


def gini(y):
    raise NotImplementedError


def entropy(y):
    raise NotImplementedError


def information_gain(y, left_mask, criterion="entropy"):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def _p(y):
    return np.bincount(y) / len(y)


def gini(y):
    p = _p(y)
    return 1 - np.sum(p ** 2)


def entropy(y):
    p = _p(y)
    p = p[p > 0]                      # 0·log 0 = 0
    return -np.sum(p * np.log2(p))


def information_gain(y, left_mask, criterion="entropy"):
    imp = gini if criterion == "gini" else entropy
    yl, yr = y[left_mask], y[~left_mask]
    n = len(y)
    return imp(y) - len(yl) / n * imp(yl) - len(yr) / n * imp(yr)
`,
    tests: py`import numpy as np
from scipy.stats import entropy as sp_entropy


def test_values():
    """Gini и энтропия: чистый узел, 50/50, три класса (сверка со scipy)"""
    assert abs(gini(np.array([1, 1, 1]))) < 1e-12 and abs(entropy(np.array([1, 1, 1]))) < 1e-12
    assert abs(gini(np.array([0, 1, 0, 1])) - 0.5) < 1e-12 and abs(entropy(np.array([0, 1, 0, 1])) - 1) < 1e-12
    y = np.array([0, 0, 1, 2, 2, 2])
    assert abs(entropy(y) - sp_entropy([2, 1, 3], base=2)) < 1e-12, entropy(y)
    assert abs(gini(y) - (1 - (4 + 1 + 9) / 36)) < 1e-12, gini(y)


def test_gain():
    """Идеальный сплит 50/50 даёт 1 бит, бесполезный — 0"""
    y = np.array([0, 0, 1, 1])
    assert abs(information_gain(y, np.array([True, True, False, False])) - 1) < 1e-12
    assert abs(information_gain(y, np.array([True, False, True, False]))) < 1e-12
    assert abs(information_gain(y, np.array([True, True, False, False]), "gini") - 0.5) < 1e-12
`,
    hints: [
      'Доли классов: `np.bincount(y) / len(y)`.',
      'В энтропии выкинь нулевые доли перед логарифмом: `p = p[p > 0]`.',
      'Прирост: `imp(y) - len(yl)/n * imp(yl) - len(yr)/n * imp(yr)`.',
    ],
    packages: ['numpy', 'scipy'],
  },
  {
    id: 'best-split',
    block: 'b3',
    chapter: 'tree',
    title: 'Лучший сплит, как в sklearn',
    task: 'Напиши `best_split(X, y)` → `(feature, threshold)`: перебери все признаки и все пороги — середины между соседними **различными** значениями — и выбери сплит `X[:, j] <= t` с минимальной взвешенной Gini детей. Результат сверяется с корнем `DecisionTreeClassifier(max_depth=1)`.',
    starter: py`import numpy as np


def gini(y):
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - np.sum(p ** 2)


def best_split(X, y):
    """-> (feature, threshold)"""
    raise NotImplementedError
`,
    solution: py`import numpy as np


def gini(y):
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - np.sum(p ** 2)


def best_split(X, y):
    """-> (feature, threshold)"""
    n, d = X.shape
    best = (np.inf, None, None)
    for j in range(d):
        values = np.unique(X[:, j])
        for t in (values[:-1] + values[1:]) / 2:
            left = X[:, j] <= t
            w = left.mean() * gini(y[left]) + (~left).mean() * gini(y[~left])
            if w < best[0] - 1e-12:
                best = (w, j, t)
    return best[1], best[2]
`,
    tests: py`import numpy as np
from sklearn.tree import DecisionTreeClassifier

_rng = np.random.default_rng(3)


def test_matches_sklearn():
    """Признак и порог совпадают с корнем DecisionTreeClassifier(max_depth=1)"""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = np.round(rng.normal(size=(60, 3)), 3)
        y = ((X[:, seed % 3] + 0.3 * rng.normal(size=60)) > 0.2).astype(int)
        j, t = best_split(X, y)
        m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
        assert j == m.tree_.feature[0], f"seed {seed}: признак {j}, у sklearn {m.tree_.feature[0]}"
        assert abs(t - m.tree_.threshold[0]) < 1e-5, f"seed {seed}: порог {t}, у sklearn {m.tree_.threshold[0]:.5f}"


def test_simple():
    """1D: классы разделяются ровно посередине между 3 и 10"""
    j, t = best_split(np.array([[1.0], [2.0], [3.0], [10.0], [11.0]]), np.array([0, 0, 0, 1, 1]))
    assert j == 0 and abs(t - 6.5) < 1e-12, (j, t)
`,
    hints: [
      'Кандидаты порогов для признака: `v = np.unique(X[:, j]); (v[:-1] + v[1:]) / 2`.',
      'Взвешенная Gini: `left.mean() * gini(y[left]) + (~left).mean() * gini(y[~left])`, где `left` — булева маска.',
      'Обновляй лучший только при строгом улучшении — при равенстве sklearn оставляет первый найденный.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'bagging',
    block: 'b3',
    chapter: 'forest',
    title: 'Бэггинг деревьев своими руками',
    task: 'Напиши `bootstrap_indices(n, rng)` (n индексов с возвращением) и `bagging_predict(X, y, X_test, n_estimators, seed)`: обучи `n_estimators` глубоких `DecisionTreeRegressor` на бутстрэп-выборках и усредни предсказания. Тесты проверят долю out-of-bag (≈ 1/e) и что бэггинг точнее одного дерева.',
    starter: py`import numpy as np
from sklearn.tree import DecisionTreeRegressor


def bootstrap_indices(n, rng):
    raise NotImplementedError


def bagging_predict(X, y, X_test, n_estimators=50, seed=0):
    rng = np.random.default_rng(seed)
    raise NotImplementedError
`,
    solution: py`import numpy as np
from sklearn.tree import DecisionTreeRegressor


def bootstrap_indices(n, rng):
    return rng.integers(0, n, n)


def bagging_predict(X, y, X_test, n_estimators=50, seed=0):
    rng = np.random.default_rng(seed)
    preds = []
    for _ in range(n_estimators):
        idx = bootstrap_indices(len(X), rng)
        tree = DecisionTreeRegressor(random_state=0).fit(X[idx], y[idx])
        preds.append(tree.predict(X_test))
    return np.mean(preds, axis=0)
`,
    tests: py`import numpy as np
from sklearn.tree import DecisionTreeRegressor

_rng = np.random.default_rng(0)
_X = _rng.uniform(0, 6, (150, 1))
_y = np.sin(_X[:, 0]) + _rng.normal(0, 0.4, 150)
_Xt = np.linspace(0, 6, 300)[:, None]
_yt = np.sin(_Xt[:, 0])


def test_oob():
    """Доля объектов вне бутстрэпа ≈ (1 − 1/n)ⁿ ≈ 0,368"""
    rng = np.random.default_rng(1)
    n = 2000
    idx = bootstrap_indices(n, rng)
    assert len(idx) == n and idx.min() >= 0 and idx.max() < n
    oob = 1 - len(np.unique(idx)) / n
    assert abs(oob - (1 - 1 / n) ** n) < 0.02, f"OOB {oob:.3f}"


def test_better_than_tree():
    """Бэггинг заметно точнее одного глубокого дерева"""
    p = bagging_predict(_X, _y, _Xt, 60, seed=2)
    single = DecisionTreeRegressor(random_state=0).fit(_X, _y).predict(_Xt)
    mse_bag, mse_tree = np.mean((p - _yt) ** 2), np.mean((single - _yt) ** 2)
    assert mse_bag < 0.7 * mse_tree, f"MSE бэггинга {mse_bag:.4f}, дерева {mse_tree:.4f}"
`,
    hints: [
      '`rng.integers(0, n, n)` — n случайных индексов от 0 до n−1 с повторами.',
      'В цикле: индексы → `DecisionTreeRegressor().fit(X[idx], y[idx])` → `predict(X_test)` в список.',
      'Итог — `np.mean(preds, axis=0)`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'boosting-stumps',
    block: 'b3',
    chapter: 'boosting',
    title: 'Градиентный бустинг = GradientBoostingRegressor',
    task: 'Напиши `boost_fit(X, y, n_trees, lr, depth)` → `(F0, trees)` и `boost_predict(F0, trees, lr, X)`: $F_0 = \\bar y$, каждое дерево `DecisionTreeRegressor(max_depth=depth)` учится на остатках $y - F_{m-1}$, $F_m = F_{m-1} + \\eta h_m$. Предсказания должны совпасть с `GradientBoostingRegressor` до $10^{-8}$.',
    starter: py`import numpy as np
from sklearn.tree import DecisionTreeRegressor


def boost_fit(X, y, n_trees=50, lr=0.1, depth=1):
    raise NotImplementedError


def boost_predict(F0, trees, lr, X):
    raise NotImplementedError
`,
    solution: py`import numpy as np
from sklearn.tree import DecisionTreeRegressor


def boost_fit(X, y, n_trees=50, lr=0.1, depth=1):
    F0 = y.mean()
    F = np.full(len(y), F0)
    trees = []
    for _ in range(n_trees):
        h = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y - F)
        F += lr * h.predict(X)
        trees.append(h)
    return F0, trees


def boost_predict(F0, trees, lr, X):
    return F0 + lr * sum(t.predict(X) for t in trees)
`,
    tests: py`import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

_rng = np.random.default_rng(4)
_X = _rng.uniform(0, 10, (80, 1))
_y = np.sin(_X[:, 0]) + 0.1 * _X[:, 0] + _rng.normal(0, 0.3, 80)
_Xt = np.linspace(0.05, 9.95, 50)[:, None]


def test_matches_sklearn():
    """Совпадает с GradientBoostingRegressor (пни и деревья глубины 3)"""
    for depth, lr, n in [(1, 0.1, 60), (3, 0.3, 20)]:
        F0, trees = boost_fit(_X, _y, n, lr, depth)
        gbr = GradientBoostingRegressor(n_estimators=n, learning_rate=lr, max_depth=depth, random_state=0).fit(_X, _y)
        diff = np.abs(boost_predict(F0, trees, lr, _Xt) - gbr.predict(_Xt)).max()
        assert diff < 1e-8, f"depth={depth}: расхождение {diff:.2e}"


def test_train_loss_decreases():
    """Train MSE не растёт с числом деревьев"""
    F0, trees = boost_fit(_X, _y, 30, 0.2, 1)
    losses = [np.mean((boost_predict(F0, trees[:m], 0.2, _X) - _y) ** 2) for m in range(31)]
    assert all(b <= a + 1e-12 for a, b in zip(losses, losses[1:]))
`,
    hints: [
      'Начни с `F = np.full(len(y), y.mean())`.',
      'В цикле: дерево на `y - F`, затем `F += lr * h.predict(X)`.',
      'Предсказание: `F0 + lr * sum(t.predict(X) for t in trees)` (при пустом списке sum даст 0).',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'early-stopping',
    block: 'b3',
    chapter: 'catboost',
    title: 'Ранняя остановка по валидации',
    task: 'Напиши `early_stop(val_losses, patience)` → `(best, stopped_at)`: идём по лоссам, помним лучший индекс; если `patience` шагов подряд нет улучшения — останавливаемся. И `best_n_estimators(model, X_val, y_val)` — число деревьев обученного `GradientBoostingRegressor` с минимальным MSE на валидации (через `staged_predict`; первая стадия — это 1 дерево).',
    starter: py`import numpy as np
from sklearn.metrics import mean_squared_error


def early_stop(val_losses, patience):
    raise NotImplementedError


def best_n_estimators(model, X_val, y_val):
    raise NotImplementedError
`,
    solution: py`import numpy as np
from sklearn.metrics import mean_squared_error


def early_stop(val_losses, patience):
    best = 0
    for m in range(1, len(val_losses)):
        if val_losses[m] < val_losses[best]:
            best = m
        elif m - best >= patience:
            return best, m
    return best, len(val_losses) - 1


def best_n_estimators(model, X_val, y_val):
    losses = [mean_squared_error(y_val, p) for p in model.staged_predict(X_val)]
    return int(np.argmin(losses)) + 1
`,
    tests: py`import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error


def test_early_stop():
    """Стоп после patience шагов без улучшения"""
    assert early_stop([5, 4, 3, 3.5, 3.2, 3.1, 3.3], 3) == (2, 5)
    assert early_stop([5, 4, 3, 2], 3) == (3, 3)
    assert early_stop([1, 2, 3, 4, 5], 2) == (0, 2)


def test_best_n():
    """Лучшее число деревьев совпадает с перебором моделей разного размера"""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, (200, 1))
    y = np.sin(X[:, 0]) + rng.normal(0, 0.5, 200)
    Xtr, ytr, Xv, yv = X[:120], y[:120], X[120:], y[120:]
    m = GradientBoostingRegressor(n_estimators=150, learning_rate=0.3, max_depth=3, random_state=0).fit(Xtr, ytr)
    k = best_n_estimators(m, Xv, yv)
    full = [mean_squared_error(yv, GradientBoostingRegressor(n_estimators=j, learning_rate=0.3, max_depth=3, random_state=0).fit(Xtr, ytr).predict(Xv)) for j in (k, 150)]
    assert 1 <= k < 150, f"k = {k}: переобучение должно наступить раньше 150 деревьев"
    assert full[0] <= full[1], full
`,
    hints: [
      'Храни индекс лучшего значения; при улучшении обновляй его, иначе проверяй `m - best >= patience`.',
      '`model.staged_predict(X_val)` выдаёт предсказания после 1, 2, …, n деревьев.',
      'Номер лучшей стадии `np.argmin(losses)` плюс 1 — это число деревьев.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
];
