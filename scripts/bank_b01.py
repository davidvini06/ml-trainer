"""Задачи блоков 0 (numpy, вероятность) и 1 (линейные модели). Каждый ответ перепроверяется вторым способом."""
from fractions import Fraction

import numpy as np
from scipy import special, stats
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.preprocessing import StandardScaler

from bank_common import check, choice, coef, num, numgrad, problem, shape_answer, tex, texvec, tp, txt

ACC = " Ответ — с точностью до $0{,}001$."


def shp(s):
    s = tuple(s)
    return "(" + ", ".join(map(str, s)) + ("," if len(s) == 1 else "") + ")"


# ───────────────────────── Блок 0: numpy ─────────────────────────

def broadcast_manual(a, b):
    n = max(len(a), len(b))
    a = (1,) * (n - len(a)) + tuple(a)
    b = (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(a, b):
        if x != y and x != 1 and y != 1:
            return None
        out.append(y if x == 1 else x)
    return tuple(out)


def np_broadcast(a, b):
    try:
        return tuple(np.broadcast_shapes(a, b))
    except ValueError:
        return None


def rand_shape(rng, ndim):
    return tuple(int(rng.choice([1, 2, 3, 4, 5, 8])) for _ in range(ndim))


def gen_np_broadcast(rng):
    a = rand_shape(rng, int(rng.integers(1, 4)))
    if rng.random() < 0.6:  # чаще совместимые: берём хвост a и местами ставим 1
        k = int(rng.integers(1, len(a) + 1))
        b = tuple(1 if rng.random() < 0.35 else d for d in a[-k:])
        if rng.random() < 0.3:
            b = (int(rng.choice([2, 3, 6])),) + b
    else:
        b = rand_shape(rng, int(rng.integers(1, 4)))
    out = broadcast_manual(a, b)
    check(0 if out is None else 1, 0 if np_broadcast(a, b) is None else 1, "совместимость")
    assert out == np_broadcast(a, b)
    n = max(len(a), len(b))
    pa = "(" + ", ".join(["·"] * (n - len(a)) + [str(x) for x in a]) + ")"
    pb = "(" + ", ".join(["·"] * (n - len(b)) + [str(x) for x in b]) + ")"
    steps = [
        f"Выравниваем формы по правому краю: `{pa}` и `{pb}` (точка — недостающая ось, считается за 1).",
        "Идём по осям справа налево: размеры должны совпадать, либо один из них равен 1 (тогда он растягивается).",
        f"Итог: `{shp(out)}`." if out is not None else "На какой-то оси размеры разные и ни один не равен 1 — numpy бросит `ValueError: operands could not be broadcast together`.",
    ]
    return problem(
        f"Массивы `a.shape = {shp(a)}`, `b.shape = {shp(b)}`. Какой shape у `a + b`? Если операция упадёт — напиши «ошибка».",
        [shape_answer("shape", out)],
        "Выровняй формы по правому краю и сравни оси попарно: равны или одна из них 1.",
        steps, "numpy")


def matmul_manual(a, b):
    A = (1,) + tuple(a) if len(a) == 1 else tuple(a)
    B = tuple(b) + (1,) if len(b) == 1 else tuple(b)
    if A[-1] != B[-2]:
        return None
    batch = broadcast_manual(A[:-2], B[:-2])
    if batch is None:
        return None
    out = list(batch) + [A[-2], B[-1]]
    if len(b) == 1:
        out.pop(-1)
    if len(a) == 1:
        out.pop(-1 if len(b) == 1 else -2)
    return tuple(out)


def np_matmul(a, b):
    try:
        return tuple((np.empty(a) @ np.empty(b)).shape)
    except ValueError:
        return None


def gen_np_matmul(rng):
    dims = [2, 3, 4, 5, 8, 16, 32]
    kind = int(rng.integers(0, 5))
    n, k, m = (int(rng.choice(dims)) for _ in range(3))
    if kind == 0:
        a, b = (n, k), (k, m)
    elif kind == 1:
        a, b = (n, k), (k,)
    elif kind == 2:
        a, b = (int(rng.choice([8, 16, 32])), n, k), (k, m)
    elif kind == 3:
        a, b = (k,), (k, m)
    else:
        a, b = (n, k), (int(rng.choice([d for d in dims if d != k])), m)
    out = matmul_manual(a, b)
    assert out == np_matmul(a, b), (a, b, out, np_matmul(a, b))
    steps = [
        "У `@` сворачиваются последняя ось левого и предпоследняя ось правого (у 1D-вектора — его единственная ось).",
        f"Здесь сворачиваем `{a[-1]}` и `{b[-2] if len(b) > 1 else b[0]}`" + (" — совпадают." if out is not None else " — не совпадают, будет `ValueError`."),
    ]
    if out is not None:
        steps.append("Ведущие (batch) оси broadcast-ятся, 1D-операнд в конце теряет свою ось." if len(a) > 2 or len(a) == 1 or len(b) == 1 else "Остаются строки левого и столбцы правого.")
        steps.append(f"Итог: `{shp(out)}`.")
    return problem(
        f"`A.shape = {shp(a)}`, `B.shape = {shp(b)}`. Какой shape у `A @ B`? Если упадёт — «ошибка».",
        [shape_answer("shape", out)],
        "(n, k) @ (k, m) → (n, m). Внутренние размеры обязаны совпасть.",
        steps, "numpy")


def gen_np_reduce(rng):
    a = tuple(int(x) for x in rng.choice([2, 3, 4, 5, 6, 10], size=int(rng.integers(2, 5))))
    axis = int(rng.integers(-len(a), len(a)))
    keep = bool(rng.random() < 0.4)
    out = np.empty(a).sum(axis=axis, keepdims=keep).shape
    ax = axis % len(a)
    manual = tuple(1 if i == ax else d for i, d in enumerate(a)) if keep else tuple(d for i, d in enumerate(a) if i != ax)
    assert out == manual
    return problem(
        f"`X.shape = {shp(a)}`. Какой shape у `X.sum(axis={axis}{', keepdims=True' if keep else ''})`?",
        [shape_answer("shape", out)],
        "Ось, по которой суммируем, исчезает (а с keepdims=True — остаётся размером 1). Отрицательная ось считается с конца.",
        [f"`axis={axis}` — это ось номер {ax} (размер {a[ax]}).",
         "С `keepdims=True` она становится 1 — удобно, чтобы результат дальше broadcast-ился обратно на X." if keep else "Она пропадает.",
         f"Итог: `{shp(out)}`."], "numpy")


# ───────────────────────── Блок 0: вероятность ─────────────────────────

BAYES_CTX = [
    ("болезнь", "Болезнью страдает {prior} людей. Тест ловит больного с вероятностью {sens} (чувствительность), а здорового правильно называет здоровым с вероятностью {spec} (специфичность). Тест положительный. Какова вероятность, что человек действительно болен?"),
    ("спам", "Спам — {prior} всех писем. Фильтр помечает спам как спам с вероятностью {sens}, а нормальное письмо оставляет нормальным с вероятностью {spec}. Письмо помечено как спам. Какова вероятность, что это правда спам?"),
    ("фрод", "Мошеннические транзакции — {prior} всех. Модель антифрода поднимает тревогу на мошеннической с вероятностью {sens}, а на честной молчит с вероятностью {spec}. Сработала тревога. Какова вероятность, что транзакция мошенническая?"),
]


def pct(x):
    return txt(x * 100, 2) + "\\%"


def gen_bayes(rng):
    prior = float(rng.choice([0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]))
    sens = float(rng.choice([0.8, 0.85, 0.9, 0.95, 0.98, 0.99]))
    spec = float(rng.choice([0.8, 0.85, 0.9, 0.95, 0.98, 0.99]))
    ctx, text = BAYES_CTX[int(rng.integers(0, len(BAYES_CTX)))]
    post = prior * sens / (prior * sens + (1 - prior) * (1 - spec))
    P, S, C = (Fraction(str(v)) for v in (prior, sens, spec))
    exact = P * S / (P * S + (1 - P) * (1 - C))
    check(post, float(exact), "Байес: float vs Fraction")
    st = text.format(prior=f"${pct(prior)}$", sens=f"${tex(sens)}$", spec=f"${tex(spec)}$")
    return problem(
        st + ACC,
        [num("P", post)],
        "P(A|+) = P(+|A)·P(A) / P(+), а P(+) раскладывается по формуле полной вероятности на «настоящие» и «ложные» срабатывания.",
        [f"Истинные срабатывания: $P(A)\\,P(+|A) = {tex(prior)}\\cdot{tex(sens)} = {tex(prior * sens, 6)}$.",
         f"Ложные: $(1-P(A))\\,(1-\\text{{spec}}) = {tex(1 - prior)}\\cdot{tex(1 - spec)} = {tex((1 - prior) * (1 - spec), 6)}$.",
         f"$P(A|+) = \\dfrac{{{tex(prior * sens, 6)}}}{{{tex(prior * sens, 6)} + {tex((1 - prior) * (1 - spec), 6)}}} \\approx {tex(post)}$.",
         "Если редкое событие — даже хороший тест даёт много ложных тревог. Это та же история, что precision при дисбалансе классов."],
        "probability")


def gen_bern_loglik(rng):
    n = int(rng.integers(5, 11))
    ys = rng.integers(0, 2, size=n)
    if ys.sum() in (0, n):
        return None
    p = float(rng.choice([0.2, 0.3, 0.4, 0.6, 0.7, 0.8]))
    k = int(ys.sum())
    ll = k * np.log(p) + (n - k) * np.log(1 - p)
    check(ll, stats.bernoulli.logpmf(ys, p).sum(), "log-likelihood Бернулли")
    mle = k / n
    check(mle, float(Fraction(k, n)), "MLE")
    seq = ", ".join(map(str, ys))
    return problem(
        f"Монетка (Бернулли) выдала $y = ({seq})$. Найди log-likelihood $\\ln L(p)$ при $p = {tex(p)}$ (натуральный логарифм) и оценку максимального правдоподобия $\\hat p$." + ACC,
        [num("ln L", ll), num("p̂", mle)],
        "ln L(p) = k·ln p + (n − k)·ln(1 − p), где k — число единиц. Максимум — где производная по p равна нулю.",
        [f"Единиц $k = {k}$, всего $n = {n}$.",
         f"$\\ln L = {k}\\ln {tex(p)} + {n - k}\\ln {tex(1 - p)} \\approx {tex(ll)}$.",
         f"$\\frac{{d}}{{dp}}\\ln L = \\frac{{k}}{{p}} - \\frac{{n-k}}{{1-p}} = 0 \\Rightarrow \\hat p = \\frac{{k}}{{n}} = \\frac{{{k}}}{{{n}}} \\approx {tex(mle)}$.",
         "Минус log-likelihood на объект — это ровно log loss. Обучая логистическую регрессию, мы максимизируем правдоподобие."],
        "probability")


def gen_normal_mle(rng):
    n = int(rng.integers(4, 7))
    xs = np.round(rng.normal(float(rng.integers(-3, 10)), float(rng.choice([1, 2, 3])), size=n), 1)
    mu, sigma = xs.mean(), xs.std()
    smu, ssig = stats.norm.fit(xs)
    check([mu, sigma], [smu, ssig], "MLE нормального: numpy vs scipy")
    return problem(
        f"Выборка $x = ({'; '.join(tex(v) for v in xs)})$ из нормального распределения. Найди оценки максимального правдоподобия $\\hat\\mu$ и $\\hat\\sigma$." + ACC,
        [num("μ̂", mu), num("σ̂", sigma)],
        "MLE для μ — среднее; для σ² — средний квадрат отклонения с делением на n (не на n − 1!).",
        [f"$\\hat\\mu = \\frac{{1}}{{n}}\\sum x_i = {tex(mu)}$.",
         f"$\\hat\\sigma^2 = \\frac{{1}}{{n}}\\sum (x_i-\\hat\\mu)^2 = {tex(sigma**2)}$, $\\hat\\sigma \\approx {tex(sigma)}$.",
         "В numpy это `x.std()` (ddof=0 по умолчанию); в pandas `s.std()` по умолчанию ddof=1 — частый источник расхождений."],
        "probability")


# ───────────────────────── Блок 1: линейная регрессия и GD ─────────────────────────

def small_reg_data(rng, n=None):
    n = n or int(rng.integers(3, 6))
    x = rng.choice(np.arange(-3, 6), size=n, replace=False).astype(float)
    y = np.round(float(rng.choice([-2, -1, 0.5, 1, 1.5, 2])) * x + float(rng.integers(-3, 4)) + rng.integers(-2, 3, size=n), 0)
    return x, y


def data_tex(x, y):
    return "$x = (" + "; ".join(tex(v) for v in x) + ")$, $y = (" + "; ".join(tex(v) for v in y) + ")$"


def gen_mse(rng):
    x, y = small_reg_data(rng)
    w, b = float(rng.choice([-1, -0.5, 0.5, 1, 1.5, 2])), float(rng.integers(-2, 3))
    pred = w * x + b
    manual = sum((p - t) ** 2 for p, t in zip(pred, y)) / len(x)
    check(manual, mean_squared_error(y, pred), "MSE вручную vs sklearn")
    res = pred - y
    return problem(
        f"Данные: {data_tex(x, y)}. Модель $\\hat y = {coef(w, 'x')}{'' if b == 0 else (' + ' if b > 0 else ' - ') + tex(abs(b))}$. Найди MSE." + ACC,
        [num("MSE", manual)],
        "Посчитай предсказания, остатки ŷ − y, возведи в квадрат и усредни.",
        [f"$\\hat y = ({'; '.join(tex(v) for v in pred)})$.",
         f"Остатки $\\hat y - y = ({'; '.join(tex(v) for v in res)})$.",
         f"$\\text{{MSE}} = \\frac{{1}}{{{len(x)}}}({' + '.join(tex(v**2) for v in res)}) = {tex(manual)}$."],
        "linreg")


def mse_wb(x, y):
    return lambda t: np.mean((t[0] * x + t[1] - y) ** 2)


def gen_mse_grad(rng):
    x, y = small_reg_data(rng)
    w, b = float(rng.choice([-1, 0, 0.5, 1, 2])), float(rng.integers(-2, 3))
    n = len(x)
    r = w * x + b - y
    dw, db = 2 / n * (r * x).sum(), 2 / n * r.sum()
    check([dw, db], numgrad(mse_wb(x, y), [w, b]), "градиент MSE: аналитика vs численно", tol=1e-6)
    return problem(
        f"Данные: {data_tex(x, y)}, модель $\\hat y = wx + b$ в точке $w = {tex(w)}$, $b = {tex(b)}$. Найди градиент MSE: $\\partial L/\\partial w$ и $\\partial L/\\partial b$." + ACC,
        [num("∂L/∂w", dw), num("∂L/∂b", db)],
        "∂MSE/∂w = (2/n)·Σ(ŷᵢ − yᵢ)·xᵢ, ∂MSE/∂b = (2/n)·Σ(ŷᵢ − yᵢ).",
        [f"Остатки $r = \\hat y - y = ({'; '.join(tex(v) for v in r)})$.",
         f"$\\partial L/\\partial w = \\frac{{2}}{{{n}}}\\sum r_i x_i = \\frac{{2}}{{{n}}}\\cdot {tex((r * x).sum())} = {tex(dw)}$.",
         f"$\\partial L/\\partial b = \\frac{{2}}{{{n}}}\\sum r_i = \\frac{{2}}{{{n}}}\\cdot {tex(r.sum())} = {tex(db)}$."],
        "linreg")


def gen_gd_step(rng):
    x, y = small_reg_data(rng)
    w, b = float(rng.choice([-1, 0, 0.5, 1])), float(rng.integers(-1, 2))
    lr = float(rng.choice([0.01, 0.02, 0.05, 0.1]))
    n = len(x)
    r = w * x + b - y
    dw, db = 2 / n * (r * x).sum(), 2 / n * r.sum()
    g = numgrad(mse_wb(x, y), [w, b])
    check([w - lr * dw, b - lr * db], [w - lr * g[0], b - lr * g[1]], "шаг GD", tol=1e-6)
    return problem(
        f"Данные: {data_tex(x, y)}. Модель $\\hat y = wx + b$, старт $w = {tex(w)}$, $b = {tex(b)}$, learning rate $\\eta = {tex(lr)}$, потери — MSE. Сделай один шаг градиентного спуска: найди новые $w$ и $b$." + ACC,
        [num("w₁", w - lr * dw), num("b₁", b - lr * db)],
        "Сначала градиент (2/n)·Σrᵢxᵢ и (2/n)·Σrᵢ, где r = ŷ − y. Потом θ ← θ − η·∇L. Минус! Идём против градиента.",
        [f"$r = ({'; '.join(tex(v) for v in r)})$.",
         f"$\\nabla L = ({tex(dw)};\\ {tex(db)})$.",
         f"$w_1 = {tex(w)} - {tex(lr)}\\cdot{tp(dw)} = {tex(w - lr * dw)}$, $b_1 = {tex(b)} - {tex(lr)}\\cdot{tp(db)} = {tex(b - lr * db)}$."],
        "gd")


def gen_gd_quad(rng):
    a = float(rng.choice([0.5, 1, 2, 4]))
    c = float(rng.integers(-3, 4))
    w0 = float(rng.integers(-4, 6))
    if w0 == c:
        return None
    lr = float(rng.choice([0.05, 0.1, 0.2, 0.25, 0.3, 0.4]))
    k = int(rng.integers(1, 4))
    w = w0
    for _ in range(k):
        w = w - lr * 2 * a * (w - c)
    q = 1 - 2 * a * lr
    check(w, c + q**k * (w0 - c), "GD на параболе: цикл vs формула")
    return problem(
        f"$f(w) = {'' if a == 1 else tex(a) + chr(92) + ','}(w {'-' if c >= 0 else '+'} {tex(abs(c))})^2$, старт $w_0 = {tex(w0)}$, $\\eta = {tex(lr)}$. Чему равно $w_{k}$ после {k} шаг{'а' if k == 1 else 'ов'} градиентного спуска?" + ACC,
        [num(f"w{k}", w)],
        "f'(w) = 2a(w − c). Тогда w − c на каждом шаге умножается на (1 − 2aη).",
        [f"$f'(w) = {'' if 2 * a == 1 else tex(2 * a)}(w - {tp(c)})$, $c = {tex(c)}$.",
         f"$w_{{t+1}} - c = (1 - 2a\\eta)(w_t - c) = {tex(q)}\\,(w_t - c)$.",
         f"$w_{k} = {tex(c)} + {tp(q)}^{k}\\cdot{tp(w0 - c)} = {tex(w)}$."],
        "gd")


REGIMES = ["Плавно сходится к минимуму", "Сходится, перепрыгивая минимум туда-обратно", "Вечно скачет между двумя точками", "Расходится"]


def regime_rule(a, lr):
    q = 1 - 2 * a * lr
    if abs(q + 1) < 1e-12:
        return 2
    if abs(q) > 1:
        return 3
    return 1 if q < 0 else 0


def regime_sim(a, lr):
    w = 1.0
    ws = [w]
    for _ in range(60):
        w = w - lr * 2 * a * w
        ws.append(w)
    ws = np.array(ws)
    if abs(ws[-1]) > 10:
        return 3
    if np.allclose(np.abs(ws), 1):
        return 2
    return 1 if (ws[1:] * ws[:-1] < 0).any() else 0


def gen_gd_regime(rng):
    a = float(rng.choice([0.5, 1, 2, 5]))
    lr = float(rng.choice([0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.2, 2.0])) / a
    lr = round(lr, 4)
    r = regime_rule(a, lr)
    assert r == regime_sim(a, lr), (a, lr)
    q = 1 - 2 * a * lr
    return problem(
        f"Градиентный спуск минимизирует $f(w) = {coef(a, 'w^2')}$ из точки $w_0 = 1$ с шагом $\\eta = {tex(lr)}$. Что будет?",
        [choice(REGIMES, r, f"За шаг $w$ умножается на $1 - 2a\\eta = {tex(q)}$.")],
        "f'(w) = 2aw, значит w ← (1 − 2aη)·w. Смотри на знак и модуль множителя.",
        [f"$w_{{t+1}} = w_t - \\eta\\cdot 2a w_t = (1 - 2a\\eta)\\,w_t = {tex(q)}\\,w_t$.",
         "Множитель в (0; 1) — плавно к нулю; в (−1; 0) — к нулю со сменой знака; ровно −1 — качели; |q| > 1 — разлёт.",
         f"Граница сходимости: $\\eta < 2/f'' = 1/a = {tex(1 / a)}$."] + ([f"Здесь $\\eta = 1/(2a)$: множитель ровно 0 — попадаем в минимум за один шаг."] if abs(q) < 1e-12 else []),
        "gd")


def gen_normal_eq(rng):
    x, y = small_reg_data(rng, int(rng.integers(3, 6)))
    A = np.c_[np.ones_like(x), x]
    b_, w_ = np.linalg.lstsq(A, y, rcond=None)[0]
    lr = LinearRegression().fit(x[:, None], y)
    check([w_, b_], [lr.coef_[0], lr.intercept_], "МНК: lstsq vs sklearn")
    n = len(x)
    sx, sy, sxx, sxy = x.sum(), y.sum(), (x * x).sum(), (x * y).sum()
    return problem(
        f"Данные: {data_tex(x, y)}. Найди веса $w$ и $b$ модели $\\hat y = wx + b$, минимизирующие MSE (нормальное уравнение)." + ACC,
        [num("w", w_), num("b", b_)],
        "Для одного признака нормальное уравнение — система 2×2: [n Σx; Σx Σx²]·[b; w] = [Σy; Σxy].",
        [f"$n = {n}$, $\\sum x = {tex(sx)}$, $\\sum y = {tex(sy)}$, $\\sum x^2 = {tex(sxx)}$, $\\sum xy = {tex(sxy)}$.",
         f"$\\begin{{pmatrix}} {n} & {tex(sx)} \\\\ {tex(sx)} & {tex(sxx)} \\end{{pmatrix}}\\begin{{pmatrix}} b \\\\ w \\end{{pmatrix}} = \\begin{{pmatrix}} {tex(sy)} \\\\ {tex(sxy)} \\end{{pmatrix}}$.",
         f"$w = \\frac{{n\\sum xy - \\sum x\\sum y}}{{n\\sum x^2 - (\\sum x)^2}} = {tex(w_)}$, $b = \\bar y - w\\bar x = {tex(b_)}$."],
        "linreg")


# ───────────────────────── Блок 1: логистическая регрессия ─────────────────────────

def gen_sigmoid_logloss(rng):
    w = rng.choice([-2, -1, -0.5, 0.5, 1, 1.5, 2], size=2).astype(float)
    b = float(rng.choice([-1, -0.5, 0, 0.5, 1]))
    x = rng.integers(-2, 3, size=2).astype(float)
    y = int(rng.integers(0, 2))
    z = float(w @ x + b)
    p = float(special.expit(z))
    check(p, 1 / (1 + np.exp(-z)), "сигмоида")
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    check(loss, log_loss([y], [p], labels=[0, 1]), "log loss: вручную vs sklearn")
    return problem(
        f"Логистическая регрессия: $w = {texvec(w)}$, $b = {tex(b)}$. Объект $x = {texvec(x)}$, истинный класс $y = {y}$. Найди $p = \\sigma(w^\\top x + b)$ и log loss на этом объекте." + ACC,
        [num("p", p), num("loss", loss)],
        "z = w·x + b, p = 1/(1 + e^(−z)), loss = −[y·ln p + (1 − y)·ln(1 − p)].",
        [f"$z = {tp(w[0])}\\cdot{tp(x[0])} + {tp(w[1])}\\cdot{tp(x[1])} + {tp(b)} = {tex(z)}$.",
         f"$p = \\sigma({tex(z)}) = {tex(p)}$.",
         f"$y = {y}$, поэтому $\\text{{loss}} = -\\ln {'p' if y else '(1-p)'} = {tex(loss)}$."],
        "logreg")


def gen_logreg_grad(rng):
    n = 3
    x = rng.choice(np.arange(-3, 4), size=n, replace=False).astype(float)
    y = rng.integers(0, 2, size=n).astype(float)
    w, b = float(rng.choice([-1, -0.5, 0, 0.5, 1])), float(rng.choice([-0.5, 0, 0.5]))
    p = special.expit(w * x + b)
    dw, db = ((p - y) * x).mean(), (p - y).mean()

    def L(t):
        q = special.expit(t[0] * x + t[1])
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    check([dw, db], numgrad(L, [w, b]), "градиент log loss", tol=1e-6)
    return problem(
        f"Логистическая регрессия с одним признаком: $p = \\sigma(wx + b)$, $w = {tex(w)}$, $b = {tex(b)}$. Данные: $x = ({'; '.join(tex(v) for v in x)})$, $y = ({'; '.join(str(int(v)) for v in y)})$. Найди градиент среднего log loss." + ACC,
        [num("∂L/∂w", dw), num("∂L/∂b", db)],
        "Красивый факт: ∂L/∂z = p − y. Поэтому ∂L/∂w = mean((p − y)·x), ∂L/∂b = mean(p − y).",
        [f"$p = ({'; '.join(tex(v) for v in p)})$.",
         f"$p - y = ({'; '.join(tex(v) for v in p - y)})$.",
         f"$\\partial L/\\partial w = \\frac13\\sum (p_i - y_i)x_i = {tex(dw)}$, $\\partial L/\\partial b = \\frac13\\sum(p_i - y_i) = {tex(db)}$."],
        "logreg")


def gen_logreg_boundary(rng):
    w1, w2 = (float(v) for v in rng.choice([-2, -1, 1, 2, 3], size=2))
    b = float(rng.integers(-3, 4))
    t = float(rng.choice([0.5, 0.5, 0.2, 0.8, 0.9]))
    x1 = float(rng.integers(-2, 4))
    zt = float(np.log(t / (1 - t)))
    x2 = (zt - b - w1 * x1) / w2
    check(special.expit(w1 * x1 + w2 * x2 + b), t, "точка лежит на границе")
    return problem(
        f"Логистическая регрессия: $w = ({tex(w1)};\\ {tex(w2)})$, $b = {tex(b)}$, порог $t = {tex(t)}$. Граница решений — прямая на плоскости $(x_1, x_2)$. Найди $x_2$ точки границы с $x_1 = {tex(x1)}$." + ACC,
        [num("x₂", x2)],
        "На границе p = t, то есть z = ln(t/(1 − t)). При t = 0,5 это z = 0.",
        [f"$\\sigma(z) = t \\iff z = \\ln\\frac{{t}}{{1-t}} = {tex(zt)}$.",
         f"${coef(w1, 'x_1')} + {tp(w2)}x_2 + {tp(b)} = {tex(zt)}$.",
         f"$x_2 = \\frac{{{tex(zt)} - {tp(b)} - {tp(w1)}\\cdot{tp(x1)}}}{{{tex(w2)}}} = {tex(x2)}$."],
        "logreg")


# ───────────────────────── Блок 1: регуляризация и масштабирование ─────────────────────────

def gen_ridge_1d(rng):
    n = int(rng.integers(3, 5))
    x = rng.choice([-3, -2, -1, 1, 2, 3], size=n).astype(float)
    y = np.round(float(rng.choice([1, 1.5, 2, -1])) * x + rng.integers(-1, 2, size=n), 0)
    alpha = float(rng.choice([0.5, 1, 2, 5, 10]))
    w = (x @ y) / (x @ x + alpha)
    check(w, Ridge(alpha=alpha, fit_intercept=False).fit(x[:, None], y).coef_[0], "Ridge 1D: формула vs sklearn")
    w_ols = (x @ y) / (x @ x)
    return problem(
        f"Ridge без свободного члена: минимизируем $\\sum (y_i - wx_i)^2 + \\alpha w^2$ (как `Ridge(alpha, fit_intercept=False)` в sklearn). Данные: {data_tex(x, y)}, $\\alpha = {tex(alpha)}$. Найди $w$." + ACC,
        [num("w", w)],
        "Производная по w: −2Σxᵢ(yᵢ − wxᵢ) + 2αw = 0.",
        [f"$\\sum x_iy_i = {tex(x @ y)}$, $\\sum x_i^2 = {tex(x @ x)}$.",
         f"$w = \\frac{{\\sum x_iy_i}}{{\\sum x_i^2 + \\alpha}} = \\frac{{{tex(x @ y)}}}{{{tex(x @ x)} + {tex(alpha)}}} = {tex(w)}$.",
         f"Без штрафа было бы ${tex(w_ols)}$: Ridge тянет вес к нулю, но не зануляет."],
        "regularization")


def gen_lasso_1d(rng):
    n = 4
    x = rng.choice([-2, -1, 1, 2], size=n).astype(float)
    y = np.round(float(rng.choice([0.5, 1, 1.5, -1])) * x + rng.integers(-2, 3, size=n), 0)
    alpha = float(rng.choice([0.1, 0.25, 0.5, 1, 2]))
    rho, z = (x @ y) / n, (x @ x) / n
    w = np.sign(rho) * max(abs(rho) - alpha, 0) / z
    sk = Lasso(alpha=alpha, fit_intercept=False, tol=1e-14, max_iter=100000).fit(x[:, None], y).coef_[0]
    check(w, sk, "Lasso 1D: soft-threshold vs sklearn", tol=1e-8)
    return problem(
        f"Lasso без свободного члена в параметризации sklearn: минимизируем $\\frac{{1}}{{2n}}\\sum (y_i - wx_i)^2 + \\alpha|w|$. Данные: {data_tex(x, y)}, $\\alpha = {tex(alpha)}$. Найди $w$." + ACC,
        [num("w", w)],
        "Решение — soft-thresholding: w = S(ρ, α)/z, где ρ = Σxᵢyᵢ/n, z = Σxᵢ²/n, S(ρ, α) = sign(ρ)·max(|ρ| − α, 0).",
        [f"$\\rho = \\frac1n\\sum x_iy_i = {tex(rho)}$, $z = \\frac1n\\sum x_i^2 = {tex(z)}$.",
         (f"$|\\rho| = {tex(abs(rho))} \\le \\alpha = {tex(alpha)}$ — вес зануляется: $w = 0$. Так L1 и делает отбор признаков."
          if abs(rho) <= alpha else
          f"$w = \\frac{{\\operatorname{{sign}}(\\rho)(|\\rho| - \\alpha)}}{{z}} = \\frac{{{tex(np.sign(rho) * (abs(rho) - alpha))}}}{{{tex(z)}}} = {tex(w)}$.")],
        "regularization")


def gen_zscore(rng):
    n = 5
    scale = float(rng.choice([1, 10, 100, 1000]))
    col = np.round(rng.normal(0, 1, size=n) * scale + scale * float(rng.integers(1, 5)), 0)
    if col.std() == 0:
        return None
    i = int(rng.integers(0, n))
    z = (col[i] - col.mean()) / col.std()
    check(z, StandardScaler().fit_transform(col[:, None])[i, 0], "z-score: формула vs StandardScaler")
    return problem(
        f"Признак (столбец train-выборки): $({'; '.join(tex(v) for v in col)})$. Какое значение получит объект со значением ${tex(col[i])}$ после `StandardScaler`?" + ACC,
        [num("z", z)],
        "z = (x − μ)/σ, μ — среднее столбца, σ — стандартное отклонение с делением на n (так считает StandardScaler).",
        [f"$\\mu = {tex(col.mean())}$, $\\sigma = {tex(col.std())}$.",
         f"$z = \\frac{{{tex(col[i])} - {tp(col.mean())}}}{{{tex(col.std())}}} = {tex(z)}$.",
         "μ и σ берутся только с train и потом применяются к val/test, иначе утечка."],
        "regularization")


# ───────────────────────── Концептуальные вопросы ─────────────────────────
# (вопрос, [варианты], индекс верного, объяснение, глава)

CONCEPTS_B0 = [
    ("Почему векторизованный `X @ w` в numpy быстрее цикла `for` по строкам?",
     ["Цикл идёт в C-коде без интерпретатора Python на каждый элемент", "numpy использует GPU", "Python кэширует результат цикла", "Разницы нет"], 0,
     "numpy выполняет операцию одним вызовом в скомпилированном коде (BLAS), без накладных расходов интерпретатора на каждую итерацию. GPU numpy не использует.", "numpy"),
    ("`a.shape = (5,)`. Чем `a` отличается от массива формы `(5, 1)`?",
     ["Это 1D-вектор без второй оси; `(5, 1)` — столбец, и при сложении с `(5,)` получится `(5, 5)`", "Ничем", "`(5,)` — строка, `(5, 1)` — столбец, но складываются они в `(5,)`", "`(5,)` нельзя умножать матрично"], 0,
     "Broadcasting `(5,1) + (5,)` → `(5,5)`: классический баг, когда y лежит как столбец, а предсказания — как вектор. MSE от этого «считается», но неверно.", "numpy"),
    ("`b = a[1:3]` в numpy. Что будет с `a`, если сделать `b[0] = 100`?",
     ["`a[1]` тоже станет 100: срез — это view", "Ничего: срез — это копия", "Ошибка: view только на чтение", "Изменится `a[0]`"], 0,
     "Базовые срезы возвращают view на те же данные. Нужна независимая копия — `a[1:3].copy()`. Fancy indexing (`a[[1, 2]]`) возвращает копию.", "numpy"),
    ("Модель выдала P(спам | слово «бесплатно») = 0,8. Что из этого «likelihood» в формуле Байеса?",
     ["P(«бесплатно» | спам)", "P(спам)", "P(спам | «бесплатно»)", "P(«бесплатно»)"], 0,
     "Posterior = likelihood · prior / evidence: P(спам | слово) ∝ P(слово | спам)·P(спам).", "probability"),
    ("Почему при обучении максимизируют log-likelihood, а не саму likelihood?",
     ["Логарифм монотонен (максимум тот же), произведение превращается в сумму и не уходит в машинный ноль", "Логарифм делает задачу выпуклой всегда", "Так быстрее считать экспоненту", "Likelihood может быть отрицательной"], 0,
     "Произведение тысяч вероятностей < 1 в float64 превращается в 0. Сумма логарифмов устойчива, и производную суммы брать проще.", "probability"),
    ("Если шум в данных гауссовский с постоянной дисперсией, то максимизация правдоподобия линейной модели равносильна…",
     ["минимизации MSE", "минимизации MAE", "минимизации log loss", "максимизации R² только на тесте"], 0,
     "−ln N(y | ŷ, σ²) = (y − ŷ)²/(2σ²) + const, поэтому MLE ⇔ минимум суммы квадратов. Для шума Лапласа получился бы MAE.", "probability"),
]

CONCEPTS_B1 = [
    ("Train-лосс падает, а val-лосс после какой-то эпохи начал расти. Что происходит?",
     ["Переобучение: модель запоминает train", "Недообучение", "Слишком маленький learning rate", "Утечка данных из val в train"], 0,
     "Классическая картина overfitting. Лечится регуляризацией, ранней остановкой, упрощением модели, увеличением данных.", "regularization"),
    ("Loss на train скачет и растёт до `nan` уже на первых шагах. Самое вероятное?",
     ["Слишком большой learning rate", "Слишком маленький learning rate", "Модель переобучилась", "Мало эпох"], 0,
     "При η больше порога устойчивости шаги перелетают минимум с растущей амплитудой — потери уходят в бесконечность.", "gd"),
    ("Почему у линейной регрессии с MSE нет «плохих» локальных минимумов?",
     ["MSE — выпуклая функция весов", "Потому что градиент всегда отрицательный", "Из-за нормализации признаков", "Есть, просто GD их обходит"], 0,
     "MSE(w) = ‖Xw − y‖²/n — выпуклая квадратичная форма: любой локальный минимум глобальный.", "linreg"),
    ("Когда нормальное уравнение хуже градиентного спуска?",
     ["Когда признаков очень много: решать систему d×d дорого (~d³)", "Когда объектов мало", "Когда данные масштабированы", "Никогда"], 0,
     "Решение системы стоит O(d³) и требует XᵀX в памяти. При огромных d и n — GD/SGD. Плюс XᵀX может быть плохо обусловлена.", "linreg"),
    ("Почему в логистической регрессии используют log loss, а не MSE?",
     ["MSE от сигмоиды невыпуклая и даёт крошечный градиент на уверенных ошибках", "MSE нельзя посчитать для вероятностей", "Log loss быстрее считается", "Так исторически сложилось, разницы нет"], 0,
     "Log loss — это −log-likelihood Бернулли, он выпуклый по w, а градиент (p − y)·x не затухает, когда модель уверенно ошибается.", "logreg"),
    ("Логистическая регрессия выдала p = 0,7. Что это значит?",
     ["Оценка вероятности класса 1 при этих признаках (если модель откалибрована)", "Точность модели 70%", "Модель уверена на 70% в любом объекте", "70% признаков указывают на класс 1"], 0,
     "Это σ(z) для конкретного объекта. Хорошо ли оно совпадает с реальной частотой — вопрос калибровки.", "logreg"),
    ("Чем L1 отличается от L2-регуляризации?",
     ["L1 зануляет часть весов (отбор признаков), L2 равномерно уменьшает все веса", "L2 зануляет веса, L1 — нет", "L1 работает только для классификации", "Ничем, это разные названия"], 0,
     "У ромба L1 «углы» на осях — оптимум часто попадает в угол (вес = 0). Круг L2 гладкий — веса сжимаются, но не обнуляются.", "regularization"),
    ("Зачем масштабировать признаки перед Ridge/Lasso?",
     ["Штраф одинаков для всех весов, а размер веса зависит от единиц признака", "Чтобы ускорить predict", "Без этого Ridge не сходится вообще", "Чтобы признаки стали нормально распределёнными"], 0,
     "Признак в миллиметрах получает крошечный вес и почти не штрафуется, тот же признак в километрах — огромный вес и штрафуется сильно. StandardScaler выравнивает.", "regularization"),
    ("Где правильно вызывать `scaler.fit`?",
     ["Только на train, затем `transform` на val/test", "На всём датасете до разбиения", "Отдельно на train и отдельно на test", "Не важно"], 0,
     "fit на всём датасете — утечка: в μ и σ попадает информация из теста. fit на тесте отдельно — признаки train и test окажутся в разных шкалах.", "regularization"),
    ("Признаки сильно коррелированы, Lasso оставил только один из пары. Что лучше попробовать, если нужны оба?",
     ["Elastic Net: L2-часть «делит» вес между коррелированными признаками", "Увеличить α у Lasso", "Убрать масштабирование", "Взять MSE без штрафа на тесте"], 0,
     "Lasso среди коррелированных выбирает почти произвольно один. Elastic Net с l1_ratio < 1 держит группу вместе.", "regularization"),
    ("Свободный член b в Ridge sklearn…",
     ["не штрафуется", "штрафуется так же, как веса", "штрафуется вдвое сильнее", "всегда равен нулю"], 0,
     "Штраф на b сдвигал бы предсказания к нулю без пользы. sklearn центрирует данные и штрафует только w.", "regularization"),
    ("Чем SGD отличается от обычного (batch) градиентного спуска?",
     ["Градиент считается по случайному объекту/мини-батчу — шаги дешёвые, но шумные", "SGD всегда сходится быстрее и точнее", "SGD не использует learning rate", "SGD — это GD с моментом"], 0,
     "Шум мини-батча помогает на больших данных и даже регуляризует, но у минимума траектория «дрожит» — поэтому lr уменьшают по расписанию.", "gd"),
]


def concepts_gen(items):
    """Возвращает генератор, который выдаёт вопросы по очереди с перемешанными (детерминированно) вариантами."""
    state = {"i": 0}

    def gen(rng):
        i = state["i"]
        if i >= len(items):
            return None
        state["i"] += 1
        q, opts, correct, explain, chapter = items[i]
        order = rng.permutation(len(opts))
        shuffled = [opts[j] for j in order]
        new_correct = int(np.where(order == correct)[0][0])
        assert shuffled[new_correct] == opts[correct]
        return problem(q, [choice(shuffled, new_correct, explain)], "Подумай, что меняется в формуле или на графике потерь.", [explain], chapter)

    return gen


TYPES_B0 = {
    "np-broadcast": (gen_np_broadcast, 60),
    "np-matmul": (gen_np_matmul, 60),
    "np-reduce": (gen_np_reduce, 40),
    "bayes": (gen_bayes, 60),
    "bern-loglik": (gen_bern_loglik, 60),
    "normal-mle": (gen_normal_mle, 60),
    "concept-b0": (concepts_gen(CONCEPTS_B0), len(CONCEPTS_B0)),
}

TYPES_B1 = {
    "mse": (gen_mse, 60),
    "mse-grad": (gen_mse_grad, 60),
    "gd-step": (gen_gd_step, 60),
    "gd-quad": (gen_gd_quad, 60),
    "gd-regime": (gen_gd_regime, 30),
    "normal-eq": (gen_normal_eq, 60),
    "sigmoid-logloss": (gen_sigmoid_logloss, 60),
    "logreg-grad": (gen_logreg_grad, 60),
    "logreg-boundary": (gen_logreg_boundary, 60),
    "ridge-1d": (gen_ridge_1d, 60),
    "lasso-1d": (gen_lasso_1d, 60),
    "zscore": (gen_zscore, 60),
    "concept-b1": (concepts_gen(CONCEPTS_B1), len(CONCEPTS_B1)),
}
