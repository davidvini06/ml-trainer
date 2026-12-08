/** Упражнения блока 2 (метрики): своя реализация сверяется со sklearn.metrics. */
import type { Exercise } from './exercises';

const py = String.raw;

export const B2_EXERCISES: Exercise[] = [
  {
    id: 'confusion-prf',
    block: 'b2',
    chapter: 'confusion',
    title: 'Матрица ошибок и precision / recall / F1',
    task: 'Напиши `confusion_matrix(y, y_pred)` → массив 2×2 **в раскладке sklearn** `[[TN, FP], [FN, TP]]` и `precision_recall_f1(y, y_pred)` → `(precision, recall, f1)`. При делении 0/0 возвращай 0, как sklearn с `zero_division=0`. Метки — 0 и 1.',
    starter: py`import numpy as np


def confusion_matrix(y, y_pred):
    """-> np.array([[TN, FP], [FN, TP]])"""
    raise NotImplementedError


def precision_recall_f1(y, y_pred):
    """-> (precision, recall, f1); 0/0 -> 0"""
    raise NotImplementedError
`,
    solution: py`import numpy as np


def confusion_matrix(y, y_pred):
    """-> np.array([[TN, FP], [FN, TP]])"""
    y, y_pred = np.asarray(y), np.asarray(y_pred)
    tp = np.sum((y == 1) & (y_pred == 1))
    fp = np.sum((y == 0) & (y_pred == 1))
    fn = np.sum((y == 1) & (y_pred == 0))
    tn = np.sum((y == 0) & (y_pred == 0))
    return np.array([[tn, fp], [fn, tp]])


def _div(a, b):
    return a / b if b else 0.0


def precision_recall_f1(y, y_pred):
    """-> (precision, recall, f1); 0/0 -> 0"""
    (tn, fp), (fn, tp) = confusion_matrix(y, y_pred)
    p = _div(tp, tp + fp)
    r = _div(tp, tp + fn)
    return p, r, _div(2 * tp, 2 * tp + fp + fn)
`,
    tests: py`import numpy as np
from sklearn import metrics as M

_rng = np.random.default_rng(1)
_y = _rng.integers(0, 2, 50)
_p = np.where(_rng.random(50) < 0.75, _y, 1 - _y)


def test_layout():
    """Раскладка как у sklearn: [[TN, FP], [FN, TP]]"""
    got = np.asarray(confusion_matrix(_y, _p))
    exp = M.confusion_matrix(_y, _p)
    assert got.shape == (2, 2), f"shape {got.shape}"
    assert np.array_equal(got, exp), f"{got.tolist()} vs sklearn {exp.tolist()}"


def test_prf():
    """precision, recall, F1 совпадают со sklearn"""
    p, r, f = precision_recall_f1(_y, _p)
    assert abs(p - M.precision_score(_y, _p)) < 1e-12, f"precision {p}"
    assert abs(r - M.recall_score(_y, _p)) < 1e-12, f"recall {r}"
    assert abs(f - M.f1_score(_y, _p)) < 1e-12, f"F1 {f}"


def test_zero_division():
    """Модель ни разу не сказала «1» — precision и F1 равны 0, без деления на ноль"""
    y = np.array([1, 0, 1, 0])
    p, r, f = precision_recall_f1(y, np.zeros(4, dtype=int))
    assert (p, r, f) == (0.0, 0.0, 0.0), (p, r, f)
`,
    hints: [
      'Булевы маски: `(y == 1) & (y_pred == 1)` — это TP, `np.sum` считает True как 1.',
      'Порядок строк — истинный класс 0, потом 1; столбцов — предсказанный 0, потом 1.',
      'F1 удобнее через счётчики: `2*tp / (2*tp + fp + fn)` — заодно не нужно отдельно обрабатывать P + R = 0.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'roc-auc',
    block: 'b2',
    chapter: 'roc',
    title: 'ROC-кривая и AUC своими руками',
    task: 'Напиши `roc_curve(y, scores)` → `(fpr, tpr)` как `sklearn.metrics.roc_curve(..., drop_intermediate=False)`: первая точка (0, 0), затем по одной точке на каждый **различный** скор по убыванию. И `roc_auc(y, scores)` — площадь методом трапеций. Сверка со sklearn, в данных есть одинаковые скоры.',
    starter: py`import numpy as np


def roc_curve(y, scores):
    """-> (fpr, tpr), оба начинаются с 0"""
    raise NotImplementedError


def roc_auc(y, scores):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def roc_curve(y, scores):
    """-> (fpr, tpr), оба начинаются с 0"""
    y, s = np.asarray(y), np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    # последний индекс каждой группы одинаковых скоров
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tpr = np.r_[0, tps[last] / tps[-1]]
    fpr = np.r_[0, fps[last] / fps[-1]]
    return fpr, tpr


def roc_auc(y, scores):
    fpr, tpr = roc_curve(y, scores)
    return np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
`,
    tests: py`import numpy as np
from sklearn import metrics as M

_rng = np.random.default_rng(2)
_y = _rng.integers(0, 2, 60)
_s = np.round(0.3 * _y + _rng.random(60), 1)     # округление -> много одинаковых скоров


def test_curve():
    """Точки совпадают с roc_curve(drop_intermediate=False)"""
    fpr, tpr = roc_curve(_y, _s)
    efpr, etpr, _ = M.roc_curve(_y, _s, drop_intermediate=False)
    assert len(fpr) == len(efpr), f"точек {len(fpr)}, у sklearn {len(efpr)} — одинаковые скоры дают одну точку"
    assert np.allclose(fpr, efpr) and np.allclose(tpr, etpr)


def test_auc():
    """AUC совпадает с roc_auc_score"""
    a = roc_auc(_y, _s)
    assert abs(a - M.roc_auc_score(_y, _s)) < 1e-12, f"{a} vs {M.roc_auc_score(_y, _s)}"


def test_perfect_and_reversed():
    """Идеальные скоры → 1, развёрнутые → 0"""
    y = np.array([0, 0, 1, 1])
    assert abs(roc_auc(y, [0.1, 0.2, 0.8, 0.9]) - 1) < 1e-12
    assert abs(roc_auc(y, [0.9, 0.8, 0.2, 0.1])) < 1e-12
`,
    hints: [
      'Отсортируй объекты по убыванию скора и посчитай накопленные суммы позитивов и негативов: `np.cumsum`.',
      'Одинаковые скоры — одна точка: бери только последний индекс каждой группы, где `np.diff(s) != 0`.',
      'Трапеции: `np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'best-threshold',
    block: 'b2',
    chapter: 'roc',
    title: 'Порог по F1 и по стоимости ошибок',
    task: 'Напиши `best_f1_threshold(y, scores)` → порог $t$ из множества скоров, при котором предсказание `scores >= t` даёт максимальный F1, и `min_cost_threshold(y, scores, c_fp, c_fn)` → порог из скоров с минимальной стоимостью `c_fp·FP + c_fn·FN`. При равенстве бери **больший** порог.',
    starter: py`import numpy as np


def best_f1_threshold(y, scores):
    raise NotImplementedError


def min_cost_threshold(y, scores, c_fp, c_fn):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def _counts(y, scores, t):
    p = scores >= t
    return np.sum(p & (y == 1)), np.sum(p & (y == 0)), np.sum(~p & (y == 1))


def best_f1_threshold(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    best_t, best = None, -1.0
    for t in np.unique(scores)[::-1]:          # от большего порога к меньшему
        tp, fp, fn = _counts(y, scores, t)
        f1 = 2 * tp / (2 * tp + fp + fn)
        if f1 > best:
            best_t, best = t, f1
    return best_t


def min_cost_threshold(y, scores, c_fp, c_fn):
    y, scores = np.asarray(y), np.asarray(scores)
    best_t, best = None, np.inf
    for t in np.unique(scores)[::-1]:
        tp, fp, fn = _counts(y, scores, t)
        cost = c_fp * fp + c_fn * fn
        if cost < best:
            best_t, best = t, cost
    return best_t
`,
    tests: py`import numpy as np
from sklearn.metrics import f1_score

_rng = np.random.default_rng(4)
_y = (_rng.random(80) < 0.3).astype(int)
_s = np.round(np.clip(0.3 * _y + _rng.normal(0.4, 0.2, 80), 0, 1), 2)


def test_f1():
    """Максимум F1 среди всех порогов (проверка через sklearn)"""
    t = best_f1_threshold(_y, _s)
    f = f1_score(_y, (_s >= t).astype(int))
    best = max(f1_score(_y, (_s >= u).astype(int)) for u in np.unique(_s))
    assert abs(f - best) < 1e-12, f"F1 при t={t}: {f:.4f}, а лучший {best:.4f}"


def test_cost():
    """Дорогой пропуск → порог ниже; дорогая ложная тревога → выше"""
    t_fn = min_cost_threshold(_y, _s, 1, 20)
    t_fp = min_cost_threshold(_y, _s, 20, 1)
    assert t_fn < t_fp, f"{t_fn} vs {t_fp}"


def test_cost_optimal():
    """Найденный порог действительно минимален"""
    def cost(u):
        p = _s >= u
        return 2 * np.sum(p & (_y == 0)) + 5 * np.sum(~p & (_y == 1))
    t = min_cost_threshold(_y, _s, 2, 5)
    assert cost(t) == min(cost(u) for u in np.unique(_s)), f"cost({t}) = {cost(t)}"
`,
    hints: [
      'Кандидаты — `np.unique(scores)`: между соседними скорами предсказания не меняются.',
      'Перебирай пороги от большего к меньшему и обновляй лучший только при строгом улучшении — так при равенстве останется больший.',
      'Для каждого порога: `p = scores >= t`, `tp = np.sum(p & (y == 1))`, `fp = np.sum(p & (y == 0))`, `fn = np.sum(~p & (y == 1))`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'balanced-weights',
    block: 'b2',
    chapter: 'imbalance',
    title: "class_weight='balanced' и стратификация",
    task: "Напиши `balanced_weights(y)` → словарь `{класс: вес}` по формуле sklearn $w_c = n/(k\\cdot n_c)$ и `stratified_split(y, test_frac, seed)` → `(train_idx, test_idx)`: из **каждого** класса в тест идёт `round(test_frac · n_c)` случайных объектов. Проверяется: совпадение весов с `compute_class_weight` и сохранение доли классов.",
    starter: py`import numpy as np


def balanced_weights(y):
    raise NotImplementedError


def stratified_split(y, test_frac, seed=0):
    rng = np.random.default_rng(seed)
    raise NotImplementedError
`,
    solution: py`import numpy as np


def balanced_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    n, k = len(y), len(classes)
    return {c: n / (k * m) for c, m in zip(classes.tolist(), counts)}


def stratified_split(y, test_frac, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    test = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = int(round(test_frac * len(idx)))
        test.extend(rng.choice(idx, size=k, replace=False))
    test = np.sort(np.array(test, dtype=int))
    train = np.setdiff1d(np.arange(len(y)), test)
    return train, test
`,
    tests: py`import numpy as np
from sklearn.utils.class_weight import compute_class_weight

_y = np.array([0] * 180 + [1] * 15 + [2] * 5)


def test_weights():
    """Совпадает с compute_class_weight('balanced')"""
    w = balanced_weights(_y)
    exp = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=_y)
    assert sorted(w) == [0, 1, 2], f"ключи {sorted(w)}"
    assert np.allclose([w[0], w[1], w[2]], exp), f"{w} vs {exp}"


def test_total_weight():
    """Суммарный вес каждого класса одинаков (n / k)"""
    w = balanced_weights(_y)
    totals = [w[c] * np.sum(_y == c) for c in (0, 1, 2)]
    assert np.allclose(totals, len(_y) / 3), totals


def test_split():
    """Индексы не пересекаются, покрывают всё, доли классов в тесте как в данных"""
    tr, te = stratified_split(_y, 0.2, seed=3)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(_y)
    counts = [int(np.sum(_y[te] == c)) for c in (0, 1, 2)]
    assert counts == [36, 3, 1], f"в тесте по классам {counts}, ожидалось [36, 3, 1]"
`,
    hints: [
      '`np.unique(y, return_counts=True)` сразу даёт классы и их количества.',
      'Для разбиения: по каждому классу `idx = np.flatnonzero(y == c)`, затем `rng.choice(idx, size=k, replace=False)`.',
      'train — всё, что не попало в test: `np.setdiff1d(np.arange(len(y)), test)`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'regression-metrics',
    block: 'b2',
    chapter: 'reg-metrics',
    title: 'Метрики регрессии',
    task: 'Напиши `regression_metrics(y, y_pred)` → словарь с ключами `mae`, `mse`, `rmse`, `mape`, `r2`, совпадающий со sklearn. MAPE — как в sklearn: доля, в знаменателе `max(|y|, eps)`, где `eps = np.finfo(np.float64).eps`.',
    starter: py`import numpy as np


def regression_metrics(y, y_pred):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def regression_metrics(y, y_pred):
    y, p = np.asarray(y, dtype=float), np.asarray(y_pred, dtype=float)
    e = p - y
    mse = np.mean(e ** 2)
    eps = np.finfo(np.float64).eps
    return {
        "mae": np.mean(np.abs(e)),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mape": np.mean(np.abs(e) / np.maximum(np.abs(y), eps)),
        "r2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
    }
`,
    tests: py`import numpy as np
from sklearn import metrics as M

_rng = np.random.default_rng(6)
_y = _rng.normal(10, 3, 40)
_p = _y + _rng.normal(0, 1.5, 40)


def test_all():
    """Все пять метрик совпадают со sklearn"""
    m = regression_metrics(_y, _p)
    exp = {"mae": M.mean_absolute_error(_y, _p), "mse": M.mean_squared_error(_y, _p),
           "rmse": np.sqrt(M.mean_squared_error(_y, _p)), "mape": M.mean_absolute_percentage_error(_y, _p),
           "r2": M.r2_score(_y, _p)}
    for k, v in exp.items():
        assert k in m, f"нет ключа {k}"
        assert abs(m[k] - v) < 1e-10, f"{k}: {m[k]} vs sklearn {v}"


def test_negative_r2():
    """Константа хуже среднего → R² < 0"""
    m = regression_metrics(_y, np.full(40, _y.mean() + 5))
    assert abs(m["r2"] - M.r2_score(_y, np.full(40, _y.mean() + 5))) < 1e-10 and m["r2"] < 0


def test_mape_zero():
    """MAPE при y = 0 огромная, но конечная (как в sklearn)"""
    y, p = np.array([0.0, 2.0]), np.array([0.5, 2.0])
    m = regression_metrics(y, p)["mape"]
    assert np.isfinite(m) and abs(m - M.mean_absolute_percentage_error(y, p)) / m < 1e-9
`,
    hints: [
      'Сначала вектор ошибок `e = y_pred - y`, всё остальное из него.',
      'R²: `1 - sum(e**2) / sum((y - y.mean())**2)`.',
      'MAPE: `np.mean(np.abs(e) / np.maximum(np.abs(y), eps))`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
];
