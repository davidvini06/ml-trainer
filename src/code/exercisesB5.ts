/** Упражнения блока 5: kNN, SVM, k-means, PCA, target encoding — сверка со sklearn. */
import type { Exercise } from './exercises';

const py = String.raw;

export const B5_EXERCISES: Exercise[] = [
  {
    id: 'knn-predict',
    block: 'b5',
    chapter: 'knn',
    title: 'kNN на numpy',
    task: 'Напиши `knn_predict(X_train, y_train, X_query, k)` — метки для каждой строки `X_query` голосованием `k` ближайших (евклидово расстояние; при равенстве голосов — меньшая метка). Без циклов по обучающим точкам: используй broadcasting. Сверка с `KNeighborsClassifier`.',
    starter: py`import numpy as np


def knn_predict(X_train, y_train, X_query, k):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def knn_predict(X_train, y_train, X_query, k):
    d = ((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(-1)   # (q, n)
    nb = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.array([np.bincount(y_train[row]).argmax() for row in nb])
`,
    tests: py`import numpy as np
from sklearn.neighbors import KNeighborsClassifier

_rng = np.random.default_rng(5)
_X = _rng.normal(size=(80, 3))
_y = (_X[:, 0] - _X[:, 2] + _rng.normal(0, 0.7, 80) > 0).astype(int)
_Q = _rng.normal(size=(40, 3))


def test_matches_sklearn():
    """Совпадает с KNeighborsClassifier для k = 1, 5, 15"""
    for k in [1, 5, 15]:
        mine = knn_predict(_X, _y, _Q, k)
        ref = KNeighborsClassifier(k).fit(_X, _y).predict(_Q)
        assert np.array_equal(mine, ref), f"k={k}: расхождений {int((mine != ref).sum())}"


def test_multiclass():
    """Работает с тремя классами"""
    y3 = np.digitize(_X[:, 1], [-0.5, 0.5])
    assert np.array_equal(knn_predict(_X, y3, _Q, 7), KNeighborsClassifier(7).fit(_X, y3).predict(_Q))


def test_k1_train():
    """k = 1 на самом train — 100% совпадение с метками"""
    assert np.array_equal(knn_predict(_X, _y, _X, 1), _y)
`,
    hints: [
      'Матрица квадратов расстояний: `((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(-1)` — форма (q, n).',
      '`np.argsort(d, axis=1)[:, :k]` — индексы k ближайших для каждой строки.',
      '`np.bincount(labels).argmax()` — самый частый класс, при равенстве — меньший.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'svm-margin',
    block: 'b5',
    chapter: 'svm',
    title: 'SVM: полоса, опорные векторы, hinge',
    task: 'Дана обученная линейная `SVC`. Напиши: `margin_width(svc)` — ширину полосы $2/\\|w\\|$; `margin_points(svc, X, eps)` — индексы точек, у которых $|f(x)| \\le 1 + \\text{eps}$ (на краю полосы или внутри); `hinge_total(svc, X, y)` — сумму hinge loss $\\max(0, 1 - y f(x))$ при $y \\in \\{0, 1\\}$, переведённых в $\\pm1$.',
    starter: py`import numpy as np


def margin_width(svc):
    raise NotImplementedError


def margin_points(svc, X, eps=1e-3):
    raise NotImplementedError


def hinge_total(svc, X, y):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def margin_width(svc):
    return 2 / np.linalg.norm(svc.coef_[0])


def margin_points(svc, X, eps=1e-3):
    f = svc.decision_function(X)
    return np.where(np.abs(f) <= 1 + eps)[0]


def hinge_total(svc, X, y):
    s = np.where(y == 1, 1, -1)
    return float(np.maximum(0, 1 - s * svc.decision_function(X)).sum())
`,
    tests: py`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

_X, _y = make_blobs(60, centers=[[-1.5, -1], [1.5, 1]], cluster_std=1.0, random_state=7)


def test_width():
    """Ширина полосы растёт при уменьшении C"""
    ws = [margin_width(SVC(kernel="linear", C=c, tol=1e-6).fit(_X, _y)) for c in [100, 1, 0.01]]
    assert ws[0] < ws[1] < ws[2], f"ширины {ws}"
    m = SVC(kernel="linear", C=1, tol=1e-6).fit(_X, _y)
    assert abs(margin_width(m) - 2 / np.hypot(*m.coef_[0])) < 1e-12


def test_support_vectors():
    """Точки на краю полосы и внутри неё — это опорные векторы SVC"""
    m = SVC(kernel="linear", C=1, tol=1e-6).fit(_X, _y)
    assert set(margin_points(m, _X).tolist()) == set(m.support_.tolist())


def test_hinge():
    """Сумма hinge = (½‖w‖² + C·Σhinge − ½‖w‖²)/C — проверка через прямую задачу"""
    m = SVC(kernel="linear", C=1, tol=1e-6).fit(_X, _y)
    s = np.where(_y == 1, 1, -1)
    f = _X @ m.coef_[0] + m.intercept_[0]
    assert abs(hinge_total(m, _X, _y) - np.maximum(0, 1 - s * f).sum()) < 1e-9
    assert hinge_total(m, _X, _y) > 0
`,
    hints: [
      '`svc.coef_[0]` — вектор w, `svc.intercept_[0]` — b, `svc.decision_function(X)` — f(x) = w·x + b.',
      'Опорные векторы — точки с |f(x)| ≤ 1: на краю полосы или внутри неё (а также ошибки).',
      'Метки 0/1 → ±1: `np.where(y == 1, 1, -1)`; hinge — `np.maximum(0, 1 - s * f)`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'kmeans-step',
    block: 'b5',
    chapter: 'clustering',
    title: 'Шаг k-means',
    task: 'Напиши `kmeans_step(X, centers)` → `(labels, new_centers)`: назначь каждую точку ближайшему центру и пересчитай центры как средние (пустой кластер сохраняет старый центр). И `kmeans(X, centers, n_iter)` — повтори шаг `n_iter` раз и верни `(labels, centers, inertia)`. Сверка с `KMeans(init=centers, n_init=1, algorithm="lloyd")`.',
    starter: py`import numpy as np


def kmeans_step(X, centers):
    raise NotImplementedError


def kmeans(X, centers, n_iter=100):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def kmeans_step(X, centers):
    d = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = d.argmin(1)
    new = np.array([X[labels == j].mean(0) if (labels == j).any() else centers[j] for j in range(len(centers))])
    return labels, new


def kmeans(X, centers, n_iter=100):
    for _ in range(n_iter):
        labels, new = kmeans_step(X, centers)
        if np.allclose(new, centers):
            break
        centers = new
    labels = ((X[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    inertia = float(((X - centers[labels]) ** 2).sum())
    return labels, centers, inertia
`,
    tests: py`import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

_X, _ = make_blobs(120, centers=4, cluster_std=1.2, random_state=2)
_init = _X[[0, 1, 2, 3]].copy()


def test_one_step():
    """Один шаг = KMeans(max_iter=1)"""
    _, c = kmeans_step(_X, _init)
    ref = KMeans(4, init=_init, n_init=1, max_iter=1, algorithm="lloyd").fit(_X)
    assert np.allclose(c, ref.cluster_centers_), "центры после одного шага не совпали"


def test_converged():
    """До сходимости: те же центры и инерция, что у KMeans"""
    labels, c, inertia = kmeans(_X, _init.copy())
    ref = KMeans(4, init=_init, n_init=1, tol=0, algorithm="lloyd").fit(_X)
    assert np.allclose(c, ref.cluster_centers_), "центры не совпали"
    assert abs(inertia - ref.inertia_) < 1e-6 * ref.inertia_, f"инерция {inertia} vs {ref.inertia_}"
    assert np.array_equal(labels, ref.labels_)
`,
    hints: [
      'Расстояния до центров: `((X[:, None, :] - centers[None]) ** 2).sum(-1)` → форма (n, k), метки — `argmin(1)`.',
      'Новый центр j — `X[labels == j].mean(0)`; если точек нет — оставь `centers[j]`.',
      'Инерция — `((X - centers[labels]) ** 2).sum()` с метками, пересчитанными по финальным центрам.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'pca-eig',
    block: 'b5',
    chapter: 'pca',
    title: 'PCA через собственные векторы',
    task: 'Напиши `pca_fit(X, k)` → `(components, explained_variance_ratio)`: центрируй X, посчитай ковариацию (ddof = 1), собственные векторы `np.linalg.eigh`, отсортируй по убыванию, возьми первые `k` (строками, как `components_`) и долю дисперсии каждой. Знак компоненты не важен — тест сравнивает с точностью до знака.',
    starter: py`import numpy as np


def pca_fit(X, k):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def pca_fit(X, k):
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / (len(X) - 1)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    return V[:, :k].T, lam[:k] / lam.sum()
`,
    tests: py`import numpy as np
from sklearn.decomposition import PCA

_rng = np.random.default_rng(3)
_A = _rng.normal(size=(5, 5))
_X = _rng.normal(size=(200, 5)) @ _A + 3


def test_ratio():
    """Доли дисперсии = explained_variance_ratio_"""
    _, r = pca_fit(_X, 3)
    assert np.allclose(r, PCA(3).fit(_X).explained_variance_ratio_), f"{r}"


def test_components():
    """Компоненты = components_ с точностью до знака"""
    c, _ = pca_fit(_X, 3)
    ref = PCA(3).fit(_X).components_
    assert c.shape == (3, 5), f"форма {c.shape}, нужна (3, 5) — компоненты строками"
    for i in range(3):
        assert np.allclose(c[i], ref[i]) or np.allclose(c[i], -ref[i]), f"компонента {i}"
`,
    hints: [
      'Ковариация: `Xc.T @ Xc / (n - 1)` или `np.cov(X, rowvar=False)`.',
      '`np.linalg.eigh` возвращает значения по возрастанию — разверни порядок.',
      'Собственные векторы — столбцы V; components_ — строки, поэтому транспонируй.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'target-encoding',
    block: 'b5',
    chapter: 'encoding',
    title: 'Target encoding: сглаживание и out-of-fold',
    task: 'Напиши `te_fit(cats, y, m)` → `(table, prior)`: словарь «категория → (Σy + m·prior)/(n + m)» и prior = среднее y; `te_apply(table, prior, cats)` — массив значений (неизвестная категория → prior); и `te_oof(cats, y, m, folds)` — out-of-fold: для строк каждого val-фолда значения по таблице, построенной на его train. Сверка с `TargetEncoder`.',
    starter: py`import numpy as np


def te_fit(cats, y, m):
    raise NotImplementedError


def te_apply(table, prior, cats):
    raise NotImplementedError


def te_oof(cats, y, m, folds):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def te_fit(cats, y, m):
    prior = float(np.mean(y))
    table = {}
    for c in np.unique(cats):
        mask = cats == c
        table[c] = (y[mask].sum() + m * prior) / (mask.sum() + m)
    return table, prior


def te_apply(table, prior, cats):
    return np.array([table.get(c, prior) for c in cats])


def te_oof(cats, y, m, folds):
    out = np.empty(len(cats))
    for tr, va in folds:
        table, prior = te_fit(cats[tr], y[tr], m)
        out[va] = te_apply(table, prior, cats[va])
    return out
`,
    tests: py`import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

_rng = np.random.default_rng(8)
_cats = _rng.choice(list("abcdefghij"), 150, p=[.25, .2, .15, .1, .1, .06, .05, .04, .03, .02])
_y = (_rng.random(150) < np.where(np.isin(_cats, list("abc")), 0.65, 0.3)).astype(int)


def test_fit_apply():
    """Сглаживание = TargetEncoder(smooth=5).fit().transform(); неизвестная категория → prior"""
    table, prior = te_fit(_cats, _y, 5.0)
    ref = TargetEncoder(smooth=5.0, target_type="binary").fit(_cats[:, None], _y).transform(_cats[:, None])[:, 0]
    assert np.allclose(te_apply(table, prior, _cats), ref)
    assert te_apply(table, prior, np.array(["zzz"]))[0] == prior


def test_oof():
    """Out-of-fold = TargetEncoder(cv=5, shuffle=False).fit_transform()"""
    folds = list(StratifiedKFold(5).split(_cats, _y))
    ref = TargetEncoder(smooth=5.0, target_type="binary", cv=5, shuffle=False).fit_transform(_cats[:, None], _y)[:, 0]
    assert np.allclose(te_oof(_cats, _y, 5.0, folds), ref)
`,
    hints: [
      'prior — `y.mean()`; для категории c: `(y[cats == c].sum() + m * prior) / ((cats == c).sum() + m)`.',
      '`table.get(c, prior)` — неизвестные категории получают prior.',
      'В te_oof для каждого фолда: `te_fit(cats[tr], y[tr], m)`, затем `out[va] = te_apply(...)` — prior тоже по train фолда.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
];
