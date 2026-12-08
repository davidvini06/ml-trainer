/**
 * Упражнения режима «Код»: «допиши функцию» + автотесты (pytest-подобные функции test_*, докстринг — название теста).
 * tests/exercises.test.ts прогоняет каждое упражнение в CPython: эталон проходит все тесты, заготовка — нет.
 */
import type { BlockId } from '../lib/types';
import { B2_EXERCISES } from './exercisesB2';
import { B3_EXERCISES } from './exercisesB3';
import { B4_EXERCISES } from './exercisesB4';
import { B5_EXERCISES } from './exercisesB5';
import { B6_EXERCISES } from './exercisesB6';
import { B7_EXERCISES } from './exercisesB7';

export interface Exercise {
  id: string;
  block: BlockId;
  chapter: string;
  title: string;
  /** Условие (RichText). */
  task: string;
  starter: string;
  solution: string;
  tests: string;
  /** Подсказки по уровням: от намёка до почти решения. */
  hints: string[];
  /** Пакеты Pyodide сверх стандартной библиотеки. */
  packages: string[];
}

const py = String.raw;

const B01_EXERCISES: Exercise[] = [
  // ───────────── Блок 0 ─────────────
  {
    id: 'np-pairwise',
    block: 'b0',
    chapter: 'numpy',
    title: 'Попарные расстояния без циклов',
    task: 'Напиши `pairwise_sq_dists(A, B)`: квадраты евклидовых расстояний между каждой строкой `A` (n, d) и каждой строкой `B` (m, d), результат (n, m). **Без циклов** `for`/`while` — только векторные операции numpy. Это сердце k-NN и k-means.',
    starter: py`import numpy as np


def pairwise_sq_dists(A, B):
    """(n, d), (m, d) -> (n, m): D[i, j] = ||A[i] - B[j]||^2"""
    # твой код
    raise NotImplementedError
`,
    solution: py`import numpy as np


def pairwise_sq_dists(A, B):
    """(n, d), (m, d) -> (n, m): D[i, j] = ||A[i] - B[j]||^2"""
    a2 = (A ** 2).sum(axis=1)[:, None]   # (n, 1)
    b2 = (B ** 2).sum(axis=1)[None, :]   # (1, m)
    D = a2 - 2 * A @ B.T + b2
    return np.maximum(D, 0)              # убираем -1e-15 от округления
`,
    tests: py`import numpy as np

_rng = np.random.default_rng(0)
_A = _rng.normal(size=(6, 3))
_B = _rng.normal(size=(4, 3))


def test_shape():
    """Форма результата (n, m)"""
    D = pairwise_sq_dists(_A, _B)
    assert np.shape(D) == (6, 4), f"ожидали (6, 4), получили {np.shape(D)}"


def test_values():
    """Значения совпадают с честным двойным циклом"""
    ref = np.array([[((a - b) ** 2).sum() for b in _B] for a in _A])
    D = np.asarray(pairwise_sq_dists(_A, _B))
    assert np.allclose(D, ref, atol=1e-9), f"максимальное расхождение {np.abs(D - ref).max():.3g}"


def test_self_zero():
    """Расстояние от точки до самой себя — ноль, матрица симметрична"""
    D = np.asarray(pairwise_sq_dists(_A, _A))
    assert np.allclose(np.diag(D), 0, atol=1e-9), "на диагонали должны быть нули"
    assert np.allclose(D, D.T), "D(A, A) должна быть симметричной"


def test_no_loops():
    """Без циклов for / while"""
    code = __user_code__
    assert " for " not in code and "\nfor " not in code and "while" not in code, "найден цикл — попробуй через broadcasting и A @ B.T"
`,
    hints: [
      'Раскрой квадрат: $\\|a-b\\|^2 = \\|a\\|^2 - 2a^\\top b + \\|b\\|^2$.',
      'Все скалярные произведения $a_i^\\top b_j$ сразу — это `A @ B.T`, shape (n, m).',
      'Квадраты норм строк: `(A**2).sum(axis=1)`. Сделай из них столбец `[:, None]` и строку `[None, :]` — broadcasting сложит всё в (n, m).',
    ],
    packages: ['numpy'],
  },
  {
    id: 'np-standardize',
    block: 'b0',
    chapter: 'numpy',
    title: 'StandardScaler своими руками',
    task: 'Напиши `fit_scaler(X)` → `(mu, sigma)` (среднее и стандартное отклонение **каждого признака**, ddof=0; если σ = 0, вместо неё 1) и `transform(X, mu, sigma)` → стандартизованная матрица. Без циклов.',
    starter: py`import numpy as np


def fit_scaler(X):
    """X (n, d) -> mu (d,), sigma (d,)"""
    raise NotImplementedError


def transform(X, mu, sigma):
    """(X - mu) / sigma для каждого столбца"""
    raise NotImplementedError
`,
    solution: py`import numpy as np


def fit_scaler(X):
    """X (n, d) -> mu (d,), sigma (d,)"""
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    return mu, sigma


def transform(X, mu, sigma):
    """(X - mu) / sigma для каждого столбца"""
    return (X - mu) / sigma
`,
    tests: py`import numpy as np

_X = np.array([[1.0, 100.0, 5.0], [2.0, 300.0, 5.0], [3.0, 200.0, 5.0], [6.0, 400.0, 5.0]])


def test_shapes():
    """mu и sigma — по одному числу на признак"""
    mu, sigma = fit_scaler(_X)
    assert np.shape(mu) == (3,) and np.shape(sigma) == (3,), f"shape mu={np.shape(mu)}, sigma={np.shape(sigma)}; нужен axis=0"


def test_values():
    """Среднее 0 и σ = 1 у каждого непостоянного признака"""
    mu, sigma = fit_scaler(_X)
    Z = transform(_X, mu, sigma)
    assert np.allclose(Z[:, :2].mean(axis=0), 0), "средние после масштабирования должны быть 0"
    assert np.allclose(Z[:, :2].std(axis=0), 1), "std после масштабирования должна быть 1 (ddof=0)"


def test_constant_column():
    """Постоянный признак не превращается в nan"""
    mu, sigma = fit_scaler(_X)
    Z = transform(_X, mu, sigma)
    assert np.all(np.isfinite(Z)), "есть nan/inf — замени нулевую sigma на 1"
    assert np.allclose(Z[:, 2], 0)


def test_train_stats_on_new_data():
    """transform применяет статистики train к новым данным"""
    mu, sigma = fit_scaler(_X)
    z = transform(np.array([[3.0, 250.0, 5.0]]), mu, sigma)
    assert np.allclose(z, (np.array([[3.0, 250.0, 5.0]]) - _X.mean(0)) / np.where(_X.std(0) == 0, 1, _X.std(0)))
`,
    hints: [
      'Среднее и std по объектам — это `axis=0`.',
      'Нулевую σ можно заменить через `np.where(sigma == 0, 1.0, sigma)`.',
      'transform — одна строка: `(X - mu) / sigma`, broadcasting растянет (d,) на (n, d).',
    ],
    packages: ['numpy'],
  },
  {
    id: 'np-loglik',
    block: 'b0',
    chapter: 'probability',
    title: 'Log-likelihood и MLE',
    task: 'Напиши `normal_loglik(x, mu, sigma)` — $\\sum_i \\ln \\mathcal N(x_i\\mid\\mu,\\sigma^2)$ — и `normal_mle(x)` → `(mu_hat, sigma_hat)` (σ с делением на n). Только numpy, без scipy.',
    starter: py`import numpy as np


def normal_loglik(x, mu, sigma):
    raise NotImplementedError


def normal_mle(x):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def normal_loglik(x, mu, sigma):
    x = np.asarray(x, dtype=float)
    n = x.size
    return -0.5 * n * np.log(2 * np.pi * sigma ** 2) - ((x - mu) ** 2).sum() / (2 * sigma ** 2)


def normal_mle(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    return mu, np.sqrt(((x - mu) ** 2).mean())
`,
    tests: py`import math
import numpy as np

_x = [2.1, 3.4, 1.9, 2.8, 3.0, 2.2]


def test_loglik():
    """log-likelihood совпадает с суммой логарифмов плотностей"""
    ref = sum(math.log(math.exp(-(v - 2.5) ** 2 / (2 * 0.36)) / (0.6 * math.sqrt(2 * math.pi))) for v in _x)
    got = float(normal_loglik(np.array(_x), 2.5, 0.6))
    assert abs(got - ref) < 1e-9, f"получили {got:.6f}, ожидали {ref:.6f}"


def test_mle():
    """MLE: среднее и σ с делением на n"""
    mu, s = normal_mle(np.array(_x))
    assert abs(mu - np.mean(_x)) < 1e-12
    assert abs(s - np.std(_x)) < 1e-12, "σ̂ делится на n, а не на n − 1"


def test_mle_is_max():
    """В точке MLE правдоподобие больше, чем рядом"""
    mu, s = normal_mle(np.array(_x))
    best = normal_loglik(np.array(_x), mu, s)
    for dm, ds in [(0.1, 0), (-0.1, 0), (0, 0.1), (0, -0.1)]:
        assert normal_loglik(np.array(_x), mu + dm, s + ds) < best
`,
    hints: [
      '$\\ln \\mathcal N(x\\mid\\mu,\\sigma^2) = -\\tfrac12\\ln(2\\pi\\sigma^2) - \\frac{(x-\\mu)^2}{2\\sigma^2}$. Просуммируй по всем x.',
      'Сумма: $-\\tfrac n2\\ln(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\sum(x_i-\\mu)^2$.',
      'MLE: `mu = x.mean()`, `sigma = np.sqrt(((x - mu)**2).mean())`.',
    ],
    packages: ['numpy'],
  },

  // ───────────── Блок 1 ─────────────
  {
    id: 'lin-mse',
    block: 'b1',
    chapter: 'linreg',
    title: 'predict, MSE и его градиент',
    task: 'Напиши три функции линейной регрессии: `predict(X, w, b)`, `mse(y, y_hat)` и `mse_grad(X, y, w, b)` → `(dw, db)`. Градиент проверяется численно.',
    starter: py`import numpy as np


def predict(X, w, b):
    raise NotImplementedError


def mse(y, y_hat):
    raise NotImplementedError


def mse_grad(X, y, w, b):
    """-> (dw (d,), db float)"""
    raise NotImplementedError
`,
    solution: py`import numpy as np


def predict(X, w, b):
    return X @ w + b


def mse(y, y_hat):
    return np.mean((y_hat - y) ** 2)


def mse_grad(X, y, w, b):
    """-> (dw (d,), db float)"""
    r = predict(X, w, b) - y
    n = len(y)
    return 2 / n * X.T @ r, 2 / n * r.sum()
`,
    tests: py`import numpy as np

_rng = np.random.default_rng(1)
_X = _rng.normal(size=(20, 3))
_y = _X @ np.array([1.0, -2.0, 0.5]) + 3 + _rng.normal(scale=0.1, size=20)
_w = np.array([0.2, 0.1, -0.3])
_b = 0.4


def test_predict():
    """predict = X @ w + b, shape (n,)"""
    p = np.asarray(predict(_X, _w, _b))
    assert p.shape == (20,), f"shape {p.shape}"
    assert np.allclose(p, _X @ _w + _b)


def test_mse():
    """MSE — средний квадрат ошибки"""
    assert abs(mse(_y, _X @ _w + _b) - np.mean((_X @ _w + _b - _y) ** 2)) < 1e-12


def _num_grad():
    h = 1e-6
    f = lambda w, b: np.mean((_X @ w + b - _y) ** 2)
    g = np.array([(f(_w + h * e, _b) - f(_w - h * e, _b)) / (2 * h) for e in np.eye(3)])
    return g, (f(_w, _b + h) - f(_w, _b - h)) / (2 * h)


def test_grad_w():
    """∂MSE/∂w совпадает с численным градиентом"""
    dw, _ = mse_grad(_X, _y, _w, _b)
    g, _ = _num_grad()
    assert np.shape(dw) == (3,), f"dw shape {np.shape(dw)}, нужен (d,)"
    assert np.allclose(dw, g, atol=1e-5), f"dw={np.round(dw, 4)}, численно {np.round(g, 4)}. Не забыл множитель 2/n?"


def test_grad_b():
    """∂MSE/∂b совпадает с численным градиентом"""
    _, db = mse_grad(_X, _y, _w, _b)
    _, g = _num_grad()
    assert abs(float(db) - g) < 1e-5, f"db={float(db):.5f}, численно {g:.5f}"
`,
    hints: [
      'Остатки `r = X @ w + b - y` — вектор (n,).',
      '$\\partial/\\partial w = \\frac2n X^\\top r$, $\\partial/\\partial b = \\frac2n\\sum r_i$.',
      '`return 2 / n * X.T @ r, 2 / n * r.sum()`',
    ],
    packages: ['numpy'],
  },
  {
    id: 'gd-train',
    block: 'b1',
    chapter: 'gd',
    title: 'Обучение градиентным спуском',
    task: 'Напиши `fit_gd(X, y, lr, epochs)` → `(w, b, history)`: batch-градиентный спуск по MSE с нулевой инициализацией, `history` — MSE **до** каждого шага (длина `epochs`). На масштабированных данных должен сойтись к решению МНК.',
    starter: py`import numpy as np


def fit_gd(X, y, lr=0.1, epochs=500):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    history = []
    for _ in range(epochs):
        # 1) посчитай остатки и запиши MSE в history
        # 2) шаг по w и b
        raise NotImplementedError
    return w, b, history
`,
    solution: py`import numpy as np


def fit_gd(X, y, lr=0.1, epochs=500):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    history = []
    for _ in range(epochs):
        r = X @ w + b - y
        history.append(np.mean(r ** 2))
        w = w - lr * 2 / n * X.T @ r
        b = b - lr * 2 / n * r.sum()
    return w, b, history
`,
    tests: py`import numpy as np

_rng = np.random.default_rng(2)
_X = _rng.normal(size=(50, 2))
_y = _X @ np.array([2.0, -1.0]) + 0.5 + _rng.normal(scale=0.2, size=50)
_A = np.c_[np.ones(50), _X]
_theta = np.linalg.lstsq(_A, _y, rcond=None)[0]


def test_converges():
    """Сходится к решению МНК (lstsq)"""
    w, b, _ = fit_gd(_X, _y, lr=0.1, epochs=2000)
    assert np.allclose(w, _theta[1:], atol=1e-4) and abs(b - _theta[0]) < 1e-4, f"w={np.round(w, 4)}, b={b:.4f}; МНК: w={np.round(_theta[1:], 4)}, b={_theta[0]:.4f}"


def test_history():
    """history длины epochs и не возрастает при нормальном lr"""
    _, _, h = fit_gd(_X, _y, lr=0.05, epochs=100)
    assert len(h) == 100, f"len(history) = {len(h)}"
    assert all(h[i + 1] <= h[i] + 1e-12 for i in range(99)), "MSE выросла на каком-то шаге — проверь знак шага"


def test_diverges_with_huge_lr():
    """При огромном lr лосс растёт (проверка, что шаг честный)"""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, h = fit_gd(_X, _y, lr=5.0, epochs=20)
    assert h[-1] > h[0] or not np.isfinite(h[-1])
`,
    hints: [
      'Сначала `r = X @ w + b - y`, потом `history.append(np.mean(r**2))`.',
      'Шаг: `w = w - lr * 2/n * X.T @ r`, `b = b - lr * 2/n * r.sum()`. Минус!',
      'Не забудь убрать `raise NotImplementedError` из цикла.',
    ],
    packages: ['numpy'],
  },
  {
    id: 'sigmoid-logloss',
    block: 'b1',
    chapter: 'logreg',
    title: 'Устойчивые sigmoid и log loss',
    task: 'Напиши `sigmoid(z)` для массива, которая **не переполняется** при z = ±1000, и `log_loss(y, z)` — средний log loss **по логитам** z (не по вероятностям): $\\ell = \\ln(1+e^{z}) - yz$.',
    starter: py`import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    raise NotImplementedError


def log_loss(y, z):
    """средний log loss по логитам z"""
    raise NotImplementedError
`,
    solution: py`import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1 + e)
    return out


def log_loss(y, z):
    """средний log loss по логитам z"""
    return np.mean(np.logaddexp(0, z) - y * z)
`,
    tests: py`import numpy as np


def test_values():
    """σ(0) = 0,5, σ(z) + σ(−z) = 1"""
    z = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    s = sigmoid(z)
    assert np.allclose(s, 1 / (1 + np.exp(-z)))
    assert np.allclose(s + sigmoid(-z), 1)


def test_no_overflow():
    """Нет переполнения при z = ±1000"""
    with np.errstate(over="raise", invalid="raise"):
        s = sigmoid(np.array([-1000.0, 1000.0]))
    assert np.allclose(s, [0.0, 1.0])


def test_logloss():
    """log loss совпадает с формулой через вероятности"""
    y = np.array([1, 0, 1, 1, 0])
    z = np.array([2.0, -1.0, 0.3, -0.7, 1.5])
    p = 1 / (1 + np.exp(-z))
    ref = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert abs(log_loss(y, z) - ref) < 1e-12, f"{log_loss(y, z):.6f} vs {ref:.6f}"


def test_logloss_extreme():
    """Уверенная ошибка: конечное большое число, а не inf/nan"""
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        v = log_loss(np.array([1.0]), np.array([-800.0]))
    assert abs(v - 800) < 1e-9
`,
    hints: [
      'Для z ≥ 0 считай `1/(1+exp(-z))`, для z < 0 — `exp(z)/(1+exp(z))`: экспонента всегда от неположительного числа.',
      'Маска `pos = z >= 0` и присваивание `out[pos] = …`, `out[~pos] = …`.',
      '$\\ln(1+e^z)$ без переполнения — `np.logaddexp(0, z)`.',
    ],
    packages: ['numpy'],
  },
  {
    id: 'logreg-train',
    block: 'b1',
    chapter: 'logreg',
    title: 'Логистическая регрессия градиентным спуском',
    task: 'Напиши `fit_logreg(X, y, lr, epochs)` → `(w, b)`: GD по среднему log loss, нулевая инициализация. Можно использовать готовую устойчивую сигмоиду ниже. Тест проверит, что в конце градиент почти ноль, а точность адекватная.',
    starter: py`import numpy as np


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def fit_logreg(X, y, lr=0.5, epochs=3000):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    # твой цикл
    raise NotImplementedError
`,
    solution: py`import numpy as np


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def fit_logreg(X, y, lr=0.5, epochs=3000):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        w = w - lr * X.T @ (p - y) / n
        b = b - lr * (p - y).mean()
    return w, b
`,
    tests: py`import numpy as np

_rng = np.random.default_rng(3)
_X = np.vstack([_rng.normal([-1, -1], 1.3, size=(60, 2)), _rng.normal([1, 1], 1.3, size=(60, 2))])
_y = np.r_[np.zeros(60), np.ones(60)]


def _sig(z):
    return 1 / (1 + np.exp(-z))


def test_gradient_zero():
    """В найденной точке градиент log loss ≈ 0"""
    w, b = fit_logreg(_X, _y, lr=0.5, epochs=5000)
    p = _sig(_X @ w + b)
    g = np.r_[_X.T @ (p - _y) / len(_y), (p - _y).mean()]
    assert np.abs(g).max() < 1e-4, f"градиент {np.round(g, 5)} — модель не дошла до минимума"


def test_accuracy():
    """Точность на train > 80%"""
    w, b = fit_logreg(_X, _y)
    acc = ((_sig(_X @ w + b) >= 0.5) == _y).mean()
    assert acc > 0.8, f"accuracy {acc:.2f}"


def test_direction():
    """Оба веса положительные: класс 1 справа-сверху"""
    w, _ = fit_logreg(_X, _y)
    assert w[0] > 0 and w[1] > 0, f"w = {w}"
`,
    hints: [
      'Каждую эпоху: `p = sigmoid(X @ w + b)`.',
      'Градиент: `X.T @ (p - y) / n` и `(p - y).mean()` — тот же вид, что у MSE.',
      'Не забудь `return w, b` после цикла.',
    ],
    packages: ['numpy'],
  },
  {
    id: 'ridge-fit',
    block: 'b1',
    chapter: 'regularization',
    title: 'Ridge в замкнутой форме',
    task: 'Напиши `ridge_fit(X, y, alpha)` → `(w, b)`, минимизирующий $\\|y - Xw - b\\|^2 + \\alpha\\|w\\|^2$ (свободный член **не** штрафуется, как в sklearn). Подсказка: центрируй данные.',
    starter: py`import numpy as np


def ridge_fit(X, y, alpha):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def ridge_fit(X, y, alpha):
    mx, my = X.mean(axis=0), y.mean()
    Xc, yc = X - mx, y - my
    d = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)
    return w, my - mx @ w
`,
    tests: py`import numpy as np

_rng = np.random.default_rng(4)
_X = _rng.normal(size=(30, 3)) * [1, 3, 0.5] + [1, -2, 4]
_y = _X @ np.array([1.5, -0.5, 2.0]) + 3 + _rng.normal(scale=0.3, size=30)


def _ref(alpha):
    # второй способ: Ridge как МНК на расширенной системе [Xc; sqrt(a) I] w = [yc; 0]
    mx, my = _X.mean(0), _y.mean()
    A = np.vstack([_X - mx, np.sqrt(alpha) * np.eye(3)])
    t = np.r_[_y - my, np.zeros(3)]
    w = np.linalg.lstsq(A, t, rcond=None)[0]
    return w, my - mx @ w


def test_alpha_values():
    """Совпадает с эталоном при разных alpha"""
    for a in [0.0, 1.0, 10.0, 1000.0]:
        w, b = ridge_fit(_X, _y, a)
        rw, rb = _ref(a)
        assert np.allclose(w, rw, atol=1e-8) and abs(b - rb) < 1e-8, f"alpha={a}: w={np.round(w, 4)}, эталон {np.round(rw, 4)}"


def test_shrink():
    """Норма весов убывает с ростом alpha"""
    norms = [np.linalg.norm(ridge_fit(_X, _y, a)[0]) for a in [0.1, 10, 1000]]
    assert norms[0] > norms[1] > norms[2]


def test_intercept_not_penalized():
    """При огромном alpha b → среднее y (а не 0)"""
    w, b = ridge_fit(_X, _y, 1e9)
    assert abs(b - _y.mean()) < 1e-3, f"b = {b:.4f}, среднее y = {_y.mean():.4f}: свободный член штрафовать нельзя"
`,
    hints: [
      'Центрируй: `Xc = X - X.mean(0)`, `yc = y - y.mean()` — тогда b уйдёт из задачи.',
      'Веса: решение системы $(X_c^\\top X_c + \\alpha I)w = X_c^\\top y_c$ — `np.linalg.solve`.',
      'Свободный член: `b = y.mean() - X.mean(0) @ w`.',
    ],
    packages: ['numpy'],
  },
  {
    id: 'lasso-cd',
    block: 'b1',
    chapter: 'regularization',
    title: 'Lasso координатным спуском',
    task: 'Напиши `soft_threshold(z, t)` и `lasso_cd(X, y, alpha, n_iter)` → `(w, b)` для лосса sklearn $\\frac{1}{2n}\\|y - Xw - b\\|^2 + \\alpha\\|w\\|_1$. По очереди обновляй каждую координату: $w_j = S(\\rho_j, \\alpha)/z_j$, где $\\rho_j = \\frac1n x_j^\\top r_{(j)}$ — по остатку **без** вклада $j$-го признака, $z_j = \\frac1n\\|x_j\\|^2$. Ответ сверяется со sklearn.',
    starter: py`import numpy as np


def soft_threshold(z, t):
    raise NotImplementedError


def lasso_cd(X, y, alpha, n_iter=1000):
    mx, my = X.mean(axis=0), y.mean()
    Xc, yc = X - mx, y - my
    n, d = X.shape
    w = np.zeros(d)
    # твой координатный спуск
    raise NotImplementedError
`,
    solution: py`import numpy as np


def soft_threshold(z, t):
    return np.sign(z) * max(abs(z) - t, 0.0)


def lasso_cd(X, y, alpha, n_iter=1000):
    mx, my = X.mean(axis=0), y.mean()
    Xc, yc = X - mx, y - my
    n, d = X.shape
    w = np.zeros(d)
    z = (Xc ** 2).sum(axis=0) / n
    r = yc - Xc @ w
    for _ in range(n_iter):
        for j in range(d):
            rho = Xc[:, j] @ (r + Xc[:, j] * w[j]) / n
            new = soft_threshold(rho, alpha) / z[j]
            r -= Xc[:, j] * (new - w[j])
            w[j] = new
    return w, my - mx @ w
`,
    tests: py`import numpy as np
from sklearn.linear_model import Lasso

_rng = np.random.default_rng(5)
_X = _rng.normal(size=(60, 5))
_y = _X @ np.array([3.0, 0.0, -2.0, 0.0, 0.5]) + 1 + _rng.normal(scale=0.3, size=60)


def test_soft_threshold():
    """S(3, 1) = 2, S(−3, 1) = −2, S(0,5, 1) = 0"""
    assert soft_threshold(3.0, 1.0) == 2.0
    assert soft_threshold(-3.0, 1.0) == -2.0
    assert soft_threshold(0.5, 1.0) == 0.0


def test_matches_sklearn():
    """Совпадает со sklearn.linear_model.Lasso"""
    for a in [0.05, 0.3, 1.0]:
        w, b = lasso_cd(_X, _y, a, n_iter=500)
        sk = Lasso(alpha=a, tol=1e-12, max_iter=100000).fit(_X, _y)
        assert np.allclose(w, sk.coef_, atol=1e-6) and abs(b - sk.intercept_) < 1e-6, f"alpha={a}: {np.round(w, 4)} vs sklearn {np.round(sk.coef_, 4)}"


def test_sparsity():
    """Бесполезные признаки зануляются ровно"""
    w, _ = lasso_cd(_X, _y, 0.3, n_iter=500)
    assert w[1] == 0 and w[3] == 0, f"w = {w}"
`,
    hints: [
      '`soft_threshold`: `np.sign(z) * max(abs(z) - t, 0.0)`.',
      'Держи остаток `r = yc - Xc @ w` и обновляй его после каждого изменения `w[j]`: `r -= Xc[:, j] * (new - w[j])`.',
      '`rho = Xc[:, j] @ (r + Xc[:, j] * w[j]) / n` — добавляем обратно вклад j-го признака.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'linreg-vs-sklearn',
    block: 'b1',
    chapter: 'linreg',
    title: 'Практика блока: GD своими руками vs sklearn',
    task: 'Признаки в разных масштабах. Напиши `fit(X, y)` → `(w, b)` **в исходных единицах**: стандартизуй X, обучи GD на стандартизованных данных, затем пересчитай веса обратно: $w_j = w^{(z)}_j/\\sigma_j$, $b = b^{(z)} - \\sum_j w^{(z)}_j\\mu_j/\\sigma_j$. Результат сверяется с `sklearn.linear_model.LinearRegression`. Попробуй сначала без стандартизации — и посмотри, что станет со сходимостью.',
    starter: py`import numpy as np


def fit(X, y, lr=0.1, epochs=3000):
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / sigma
    n, d = Z.shape
    wz, bz = np.zeros(d), 0.0
    # 1) GD на Z
    # 2) пересчёт весов в исходные единицы
    raise NotImplementedError
`,
    solution: py`import numpy as np


def fit(X, y, lr=0.1, epochs=3000):
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / sigma
    n, d = Z.shape
    wz, bz = np.zeros(d), 0.0
    for _ in range(epochs):
        r = Z @ wz + bz - y
        wz = wz - lr * 2 / n * Z.T @ r
        bz = bz - lr * 2 / n * r.sum()
    w = wz / sigma
    b = bz - (wz * mu / sigma).sum()
    return w, b
`,
    tests: py`import numpy as np
from sklearn.linear_model import LinearRegression

_rng = np.random.default_rng(6)
_X = np.c_[_rng.uniform(30, 120, 80), _rng.uniform(1, 5, 80), _rng.uniform(0, 30, 80)]   # площадь, комнаты, возраст дома
_y = 0.08 * _X[:, 0] + 0.5 * _X[:, 1] - 0.03 * _X[:, 2] + 2 + _rng.normal(scale=0.2, size=80)


def test_matches_sklearn():
    """Веса и свободный член совпадают с LinearRegression"""
    w, b = fit(_X, _y)
    sk = LinearRegression().fit(_X, _y)
    assert np.allclose(w, sk.coef_, atol=1e-4), f"w={np.round(w, 5)}, sklearn {np.round(sk.coef_, 5)}"
    assert abs(b - sk.intercept_) < 1e-3, f"b={b:.5f}, sklearn {sk.intercept_:.5f}"


def test_predictions():
    """Предсказания на новых данных совпадают"""
    w, b = fit(_X, _y)
    sk = LinearRegression().fit(_X, _y)
    Xn = np.array([[50.0, 2.0, 10.0], [100.0, 4.0, 1.0]])
    assert np.allclose(Xn @ w + b, sk.predict(Xn), atol=1e-3)
`,
    hints: [
      'Цикл GD — как в упражнении «Обучение градиентным спуском», только по Z вместо X.',
      'Модель на Z: $\\hat y = \\sum_j w^{(z)}_j\\frac{x_j-\\mu_j}{\\sigma_j} + b^{(z)}$. Раскрой скобки и собери коэффициент при $x_j$ и свободный член.',
      '`w = wz / sigma`, `b = bz - (wz * mu / sigma).sum()`.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
];

export const EXERCISES: Exercise[] = [...B01_EXERCISES, ...B2_EXERCISES, ...B3_EXERCISES, ...B4_EXERCISES, ...B5_EXERCISES, ...B6_EXERCISES, ...B7_EXERCISES];

export const exerciseById = (id: string) => EXERCISES.find((e) => e.id === id);
