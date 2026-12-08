/** Упражнения блока 6: softmax/CE, двухслойная сеть (forward + backward с проверкой градиента), XOR, Adam. */
import type { Exercise } from './exercises';

const py = String.raw;

export const B6_EXERCISES: Exercise[] = [
  {
    id: 'softmax-ce',
    block: 'b6',
    chapter: 'softmax',
    title: 'Устойчивые softmax и cross-entropy',
    task: 'Напиши `softmax(Z)` для матрицы логитов `(n, C)` (по строкам, устойчиво к большим логитам), `cross_entropy(Z, y)` — средний $-\\log p_{y_i}$ **по логитам** (через logsumexp, без `log(softmax)`), и `ce_grad(Z, y)` — градиент средней CE по `Z`: $(p - \\text{onehot}(y))/n$.',
    starter: py`import numpy as np


def softmax(Z):
    raise NotImplementedError


def cross_entropy(Z, y):
    raise NotImplementedError


def ce_grad(Z, y):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(Z, y):
    Zs = Z - Z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(Zs).sum(axis=1))
    return float(np.mean(lse - Zs[np.arange(len(y)), y]))


def ce_grad(Z, y):
    P = softmax(Z)
    P[np.arange(len(y)), y] -= 1
    return P / len(y)
`,
    tests: py`import numpy as np
from scipy.special import softmax as sp_softmax
from sklearn.metrics import log_loss

_rng = np.random.default_rng(4)
_Z = _rng.normal(0, 3, (30, 5))
_y = _rng.integers(0, 5, 30)


def test_softmax():
    """softmax = scipy.special.softmax и не ломается на логитах ~1000"""
    assert np.allclose(softmax(_Z), sp_softmax(_Z, axis=1))
    big = softmax(np.array([[1000.0, 999.0, 0.0]]))
    assert np.all(np.isfinite(big)), "переполнение: вычти максимум по строке"
    assert np.allclose(big, sp_softmax([[1000.0, 999.0, 0.0]], axis=1))


def test_ce():
    """cross_entropy = sklearn log_loss; конечна даже при огромных логитах"""
    assert abs(cross_entropy(_Z, _y) - log_loss(_y, sp_softmax(_Z, axis=1), labels=range(5))) < 1e-10
    v = cross_entropy(np.array([[0.0, 2000.0]]), np.array([0]))
    assert np.isfinite(v) and abs(v - 2000.0) < 1e-6, f"CE = {v}: считай через logsumexp, а не log(softmax)"


def test_grad():
    """Градиент = численному"""
    g = ce_grad(_Z, _y)
    h = 1e-6
    for i, j in [(0, 0), (3, 2), (17, 4), (29, 1)]:
        Zp = _Z.copy(); Zp[i, j] += h
        Zm = _Z.copy(); Zm[i, j] -= h
        num = (cross_entropy(Zp, _y) - cross_entropy(Zm, _y)) / (2 * h)
        assert abs(g[i, j] - num) < 1e-6, f"[{i},{j}]: {g[i, j]} vs {num}"
`,
    hints: [
      'Вычитай максимум по строке: `Z - Z.max(axis=1, keepdims=True)` — softmax не меняется.',
      'CE по логитам: `logsumexp(z) − z_y`, где logsumexp считается по сдвинутым логитам.',
      'Градиент: `softmax(Z)`, из правильных ячеек вычесть 1, всё разделить на n.',
    ],
    packages: ['numpy', 'scipy', 'scikit-learn'],
  },
  {
    id: 'two-layer-backprop',
    block: 'b6',
    chapter: 'backprop',
    title: 'Двухслойная сеть: forward и backward',
    task: 'Сеть: `Z1 = X @ W1 + b1`, `A1 = tanh(Z1)`, `Z2 = A1 @ W2 + b2`, `P = sigmoid(Z2)` (форма `(n, 1)`), лосс — средний BCE. Напиши `forward(X, params)` → `(Z1, A1, P)`, `loss(X, y, params)` и `backward(X, y, params)` → словарь градиентов с ключами `W1, b1, W2, b2` (формы как у параметров). Тест сверит с численным градиентом и с `MLPClassifier.predict_proba`.',
    starter: py`import numpy as np


def forward(X, params):
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    raise NotImplementedError


def loss(X, y, params):
    raise NotImplementedError


def backward(X, y, params):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def forward(X, params):
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)
    Z2 = A1 @ W2 + b2
    P = 1 / (1 + np.exp(-Z2))
    return Z1, A1, P


def loss(X, y, params):
    p = forward(X, params)[2][:, 0]
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def backward(X, y, params):
    Z1, A1, P = forward(X, params)
    n = len(X)
    d2 = (P - y[:, None]) / n
    dW2 = A1.T @ d2
    db2 = d2.sum(0)
    d1 = (d2 @ params["W2"].T) * (1 - np.tanh(Z1) ** 2)
    dW1 = X.T @ d1
    db1 = d1.sum(0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
`,
    tests: py`import warnings
import numpy as np
from sklearn.neural_network import MLPClassifier

_rng = np.random.default_rng(6)
_X = _rng.normal(size=(15, 3))
_y = (_rng.random(15) < 0.5).astype(int)
_params = {"W1": _rng.normal(0, 0.7, (3, 4)), "b1": _rng.normal(0, 0.2, 4), "W2": _rng.normal(0, 0.7, (4, 1)), "b2": _rng.normal(0, 0.2, 1)}


def test_forward_sklearn():
    """forward = MLPClassifier.predict_proba с теми же весами"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", max_iter=1).fit(_X, _y)
    clf.coefs_ = [_params["W1"], _params["W2"]]
    clf.intercepts_ = [_params["b1"], _params["b2"]]
    P = forward(_X, _params)[2]
    assert P.shape == (15, 1), f"форма P {P.shape}"
    assert np.allclose(P[:, 0], clf.predict_proba(_X)[:, 1])


def test_grad_check():
    """backward = центральная разность по каждому параметру"""
    g = backward(_X, _y, _params)
    h = 1e-6
    for k, W in _params.items():
        assert g[k].shape == W.shape, f"{k}: форма {g[k].shape}, нужна {W.shape}"
        for idx in np.ndindex(W.shape):
            p1 = {kk: vv.copy() for kk, vv in _params.items()}; p1[k][idx] += h
            p2 = {kk: vv.copy() for kk, vv in _params.items()}; p2[k][idx] -= h
            num = (loss(_X, _y, p1) - loss(_X, _y, p2)) / (2 * h)
            assert abs(g[k][idx] - num) < 1e-6, f"{k}{idx}: {g[k][idx]:.6g} vs {num:.6g}"
`,
    hints: [
      'Выход: для сигмоиды + BCE `∂L/∂Z2 = (P − y)/n` (y приведи к столбцу: `y[:, None]`).',
      '`dW2 = A1.T @ d2`, `db2 = d2.sum(0)`; назад: `d1 = (d2 @ W2.T) * (1 − tanh(Z1)²)`.',
      '`dW1 = X.T @ d1`, `db1 = d1.sum(0)` — формы совпадут с W1 и b1.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
  {
    id: 'xor-mlp',
    block: 'b6',
    chapter: 'mlp',
    title: 'Обучи MLP на XOR',
    task: 'Напиши `train_xor(hidden, epochs, lr, seed)` → `(params, losses)`: двухслойная сеть `2 → hidden (tanh) → 1 (sigmoid)`, веса из `N(0, 1)` (генератор `np.random.default_rng(seed)`), смещения нули, полный батч из 4 точек XOR, обычный градиентный спуск. Можно использовать свои forward/backward. Тест проверит, что сеть решает XOR, а без скрытого слоя (одна сигмоида) — нет. Попробуй `seed=0`: сеть застревает в локальном минимуме с лоссом ≈ 0,35 — так тоже бывает, поэтому в тесте несколько сидов.',
    starter: py`import numpy as np

X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])


def train_xor(hidden=4, epochs=3000, lr=1.0, seed=0):
    raise NotImplementedError


def predict(params, X):
    raise NotImplementedError
`,
    solution: py`import numpy as np

X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])


def _forward(X, p):
    A1 = np.tanh(X @ p["W1"] + p["b1"])
    P = 1 / (1 + np.exp(-(A1 @ p["W2"] + p["b2"])))
    return A1, P


def train_xor(hidden=4, epochs=3000, lr=1.0, seed=0):
    rng = np.random.default_rng(seed)
    p = {"W1": rng.normal(size=(2, hidden)), "b1": np.zeros(hidden), "W2": rng.normal(size=(hidden, 1)), "b2": np.zeros(1)}
    X, y = X_XOR, Y_XOR
    losses = []
    for _ in range(epochs):
        A1, P = _forward(X, p)
        pr = np.clip(P[:, 0], 1e-12, 1 - 1e-12)
        losses.append(float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))))
        d2 = (P - y[:, None]) / len(X)
        d1 = (d2 @ p["W2"].T) * (1 - A1 ** 2)
        p["W2"] -= lr * A1.T @ d2
        p["b2"] -= lr * d2.sum(0)
        p["W1"] -= lr * X.T @ d1
        p["b1"] -= lr * d1.sum(0)
    return p, losses


def predict(params, X):
    return (_forward(X, params)[1][:, 0] > 0.5).astype(int)
`,
    tests: py`import numpy as np


def _linear_baseline():
    w = np.zeros(2); b = 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(X_XOR @ w + b)))
        g = p - Y_XOR
        w -= 1.0 * X_XOR.T @ g / 4
        b -= 1.0 * g.mean()
    p = 1 / (1 + np.exp(-(X_XOR @ w + b)))
    return -np.mean(Y_XOR * np.log(p) + (1 - Y_XOR) * np.log(1 - p))


def test_solves_xor():
    """MLP с 4 скрытыми нейронами решает XOR хотя бы при 3 из 4 сидов (лосс < 0,05, все 4 точки верно)"""
    solved = 0
    for seed in [1, 2, 3, 4]:
        params, losses = train_xor(4, 3000, 1.0, seed)
        assert len(losses) == 3000 and losses[-1] < losses[0], f"сид {seed}: лосс не падает"
        if losses[-1] < 0.05 and np.array_equal(predict(params, X_XOR), Y_XOR):
            solved += 1
    assert solved >= 3, f"решено при {solved} из 4 сидов"


def test_linear_fails():
    """Для сравнения: одна сигмоида застревает на лоссе log 2 ≈ 0,69"""
    assert _linear_baseline() > 0.68
`,
    hints: [
      'Параметры: `W1` (2, hidden), `b1` (hidden,), `W2` (hidden, 1), `b2` (1,).',
      'Градиенты те же, что в упражнении про двухслойную сеть: `d2 = (P − y)/n`, `d1 = (d2 @ W2.T) * (1 − A1²)`.',
      'Шаг: `W -= lr * grad` для всех четырёх параметров; лосс записывай каждую эпоху.',
    ],
    packages: ['numpy'],
  },
  {
    id: 'adam-step',
    block: 'b6',
    chapter: 'optimizers',
    title: 'Adam своими руками',
    task: 'Напиши `adam_step(p, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8)` → `(p_new, m_new, v_new)` по формулам Kingma & Ba (с поправкой на смещение; `t` — номер шага, начиная с 1). И `minimize(grad_fn, p0, lr, steps)` — траектория Adam: список массивов, первым идёт `p0`. Сверка с `AdamOptimizer` из sklearn (при ε = 0 формулы совпадают).',
    starter: py`import numpy as np


def adam_step(p, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    raise NotImplementedError


def minimize(grad_fn, p0, lr, steps):
    raise NotImplementedError
`,
    solution: py`import numpy as np


def adam_step(p, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return p - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def minimize(grad_fn, p0, lr, steps):
    p = np.asarray(p0, dtype=float)
    m = np.zeros_like(p); v = np.zeros_like(p)
    path = [p.copy()]
    for t in range(1, steps + 1):
        p, m, v = adam_step(p, grad_fn(p), m, v, t, lr)
        path.append(p.copy())
    return path
`,
    tests: py`import numpy as np
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer

_grad = lambda p: np.array([2 * p[0], 50 * p[1]])


def test_vs_sklearn():
    """При ε = 0 десять шагов совпадают с AdamOptimizer"""
    p = np.array([1.0, -1.0]); m = np.zeros(2); v = np.zeros(2)
    ref = [np.array([1.0, -1.0])]
    opt = AdamOptimizer(ref, learning_rate_init=0.05, epsilon=0.0)
    for t in range(1, 11):
        g = _grad(p)
        p, m, v = adam_step(p, g, m, v, t, 0.05, eps=0.0)
        opt.update_params(ref, [_grad(ref[0])])
        assert np.allclose(p, ref[0]), f"шаг {t}: {p} vs {ref[0]}"


def test_first_step():
    """Первый шаг по каждой координате ≈ lr, независимо от масштаба градиента"""
    path = minimize(_grad, [1.0, -1.0], 0.05, 1)
    assert np.allclose(np.abs(path[1] - path[0]), 0.05, atol=1e-6)


def test_converges():
    """За 500 шагов доходит до минимума (0, 0)"""
    path = minimize(_grad, [1.0, -1.0], 0.05, 500)
    assert len(path) == 501
    assert np.linalg.norm(path[-1]) < 0.05, f"конец траектории {path[-1]}"
`,
    hints: [
      '`m = b1·m + (1 − b1)·g`, `v = b2·v + (1 − b2)·g²`.',
      'Поправка: `m_hat = m / (1 − b1**t)`, `v_hat = v / (1 − b2**t)`; шаг `lr · m_hat / (sqrt(v_hat) + eps)`.',
      'В minimize t начинается с 1, а m и v — нули той же формы, что p.',
    ],
    packages: ['numpy', 'scikit-learn'],
  },
];
