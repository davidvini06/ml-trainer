"""Задачи блока 6 (нейросети). Ответы перепроверяются scipy/sklearn, численным градиентом и вторым способом."""
import numpy as np
from scipy.special import softmax as sp_softmax
from sklearn.metrics import log_loss
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer

from bank_common import check, choice, num, numgrad, problem, shape_answer, tex, texvec, tp

ACC = " Ответ — с точностью до $0{,}001$."
INT = 0.01


def gen_softmax(rng):
    z = rng.integers(-3, 4, 3).astype(float)
    p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    check(p, sp_softmax(z), "softmax vs scipy")
    return problem(
        f"Логиты $z = {texvec(z)}$. Найди $\\operatorname{{softmax}}(z)$." + ACC,
        [num("p₁", p[0]), num("p₂", p[1]), num("p₃", p[2])],
        "p_i = e^{z_i} / Σ e^{z_j}. Для устойчивости вычти максимум — ответ не изменится.",
        [f"Вычтем $\\max z = {tex(z.max())}$: $z - \\max = {texvec(z - z.max())}$.",
         f"$e^{{z - \\max}} = {texvec(np.exp(z - z.max()))}$, сумма $\\approx {tex(np.exp(z - z.max()).sum())}$.",
         f"$p = {texvec(p)}$; сумма вероятностей — 1."],
        "softmax")


def gen_ce(rng):
    z = rng.integers(-3, 4, 3).astype(float)
    k = int(rng.integers(0, 3))
    p = sp_softmax(z)
    ce = float(np.log(np.exp(z).sum()) - z[k])
    check(ce, log_loss([k], [p], labels=[0, 1, 2]), "CE vs log_loss")
    g = p.copy()
    g[k] -= 1
    zk = z.copy()
    gnum = numgrad(lambda v: float(np.log(np.exp(v).sum()) - v[k]), zk)
    check(g, gnum, "градиент CE", tol=1e-5)
    return problem(
        f"Логиты $z = {texvec(z)}$, правильный класс — №{k + 1}. Найди cross-entropy $-\\log p_{{{k + 1}}}$ и производную лосса по логиту правильного класса $\\partial L/\\partial z_{{{k + 1}}}$." + ACC,
        [num("CE", ce), num(f"∂L/∂z{k + 1}", g[k])],
        "CE = logsumexp(z) − z_k; градиент по логитам — p − onehot(k).",
        [f"$p = \\operatorname{{softmax}}(z) \\approx {texvec(p)}$.",
         f"CE $= -\\log {tex(p[k])} \\approx {tex(ce)}$.",
         f"$\\partial L/\\partial z_{{{k + 1}}} = p_{{{k + 1}}} - 1 \\approx {tex(g[k])}$; для остальных классов — просто $p_j$. Градиент толкает логит правильного класса вверх."],
        "softmax")


def gen_shapes(rng):
    B = int(rng.choice([16, 32, 64, 128]))
    d = int(rng.integers(2, 50))
    h1 = int(rng.choice([8, 16, 32, 64, 128]))
    h2 = int(rng.choice([8, 16, 32, 64]))
    C = int(rng.integers(2, 11))
    W1 = np.zeros((d, h1)); W2 = np.zeros((h1, h2)); W3 = np.zeros((h2, C))
    H2 = np.zeros((B, d)) @ W1 @ W2
    out = H2 @ W3
    params = sum(W.size + W.shape[1] for W in (W1, W2, W3))
    check(params, d * h1 + h1 + h1 * h2 + h2 + h2 * C + C, "число параметров")
    return problem(
        f"MLP: вход ${d}$ признаков → скрытый слой ${h1}$ → скрытый слой ${h2}$ → ${C}$ {"класса" if C < 5 else "классов"} (softmax). Батч из ${B}$ объектов, $Z = A W + b$ (веса — «вход × выход», как в sklearn). Какая форма у $W_1$, у выхода второго скрытого слоя и у логитов? Сколько всего параметров?",
        [shape_answer("W₁", W1.shape), shape_answer("выход 2-го слоя", H2.shape), shape_answer("логиты", out.shape), num("параметров", params, INT)],
        "Каждый слой: (B × in) · (in × out) = (B × out); параметров у слоя in·out + out (смещения).",
        [f"$W_1$: $({d}, {h1})$; второй слой даёт $({B}, {h2})$, логиты — $({B}, {C})$.",
         f"Параметры: ${d}\\cdot{h1} + {h1} + {h1}\\cdot{h2} + {h2} + {h2}\\cdot{C} + {C} = {params}$.",
         "Размер батча на число параметров не влияет — он только в первой размерности активаций."],
        "mlp")


def gen_backprop(rng):
    x = rng.integers(-2, 3, 2).astype(float)
    w = rng.integers(-2, 3, 2).astype(float) / 2
    b = float(rng.integers(-2, 3)) / 2
    y = int(rng.integers(0, 2))
    z = float(w @ x + b)
    a = 1 / (1 + np.exp(-z))
    gw = (a - y) * x
    gb = a - y

    def L(par):
        zz = par[:2] @ x + par[2]
        aa = 1 / (1 + np.exp(-zz))
        return -(y * np.log(aa) + (1 - y) * np.log(1 - aa))
    check(np.r_[gw, gb], numgrad(L, np.r_[w, b]), "градиент нейрона", tol=1e-5)
    return problem(
        f"Нейрон: $z = w_1x_1 + w_2x_2 + b$, $a = \\sigma(z)$, лосс $L = -[y\\log a + (1-y)\\log(1-a)]$. Дано $x = {texvec(x)}$, $w = {texvec(w)}$, $b = {tex(b)}$, $y = {y}$. Найди $a$, $\\partial L/\\partial w_1$ и $\\partial L/\\partial b$." + ACC,
        [num("a", a), num("∂L/∂w₁", gw[0]), num("∂L/∂b", gb)],
        "Цепное правило: ∂L/∂z = a − y (для пары сигмоида + BCE), ∂z/∂w₁ = x₁, ∂z/∂b = 1.",
        [f"$z = {tex(z)}$, $a = \\sigma(z) \\approx {tex(a)}$.",
         f"$\\partial L/\\partial z = a - y \\approx {tex(gb)}$ — производная сигмоиды сокращается с производной логарифма.",
         f"$\\partial L/\\partial w_1 = (a - y)\\,x_1 \\approx {tex(gw[0])}$, $\\partial L/\\partial b = {tex(gb)}$."],
        "backprop")


def gen_adam(rng):
    lr = float(rng.choice([0.1, 0.01, 0.05]))
    p0 = float(rng.integers(-3, 4))
    g1 = float(rng.integers(-5, 6))
    g2 = float(rng.integers(-5, 6))
    if g1 == 0 or g2 == 0:
        return None
    b1, b2 = 0.9, 0.999
    m1 = (1 - b1) * g1; v1 = (1 - b2) * g1 ** 2
    p1 = p0 - lr * (m1 / (1 - b1)) / np.sqrt(v1 / (1 - b2))
    m2 = b1 * m1 + (1 - b1) * g2; v2 = b2 * v1 + (1 - b2) * g2 ** 2
    p2 = p1 - lr * (m2 / (1 - b1 ** 2)) / np.sqrt(v2 / (1 - b2 ** 2))
    prm = [np.array([p0])]
    opt = AdamOptimizer(prm, learning_rate_init=lr, epsilon=0.0)
    opt.update_params(prm, [np.array([g1])])
    opt.update_params(prm, [np.array([g2])])
    check(p2, prm[0][0], "Adam vs sklearn")
    return problem(
        f"Adam: $\\eta = {tex(lr)}$, $\\beta_1 = 0{{,}}9$, $\\beta_2 = 0{{,}}999$, $\\varepsilon$ пренебречь, $m_0 = v_0 = 0$. Параметр $p_0 = {tex(p0)}$, градиенты на первых двух шагах: $g_1 = {tex(g1)}$, $g_2 = {tex(g2)}$. Найди $p_1$ и $p_2$." + ACC,
        [num("p₁", p1), num("p₂", p2)],
        "m = β₁m + (1−β₁)g, v = β₂v + (1−β₂)g², m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ), p −= η m̂/√v̂.",
        [f"Шаг 1: $\\hat m = g_1$, $\\hat v = g_1^2$ — поправка на смещение убирает нулевой старт, шаг ровно $\\eta\\cdot\\operatorname{{sign}}(g_1)$: $p_1 = {tex(p1)}$.",
         f"Шаг 2: $m_2 = {tex(m2, 5)}$, $v_2 = {tex(v2, 6)}$; $\\hat m = {tex(m2 / (1 - b1 ** 2))}$, $\\sqrt{{\\hat v}} = {tex(np.sqrt(v2 / (1 - b2 ** 2)))}$.",
         f"$p_2 = {tp(p1)} - {tex(lr)}\\cdot{tex(m2 / (1 - b1 ** 2) / np.sqrt(v2 / (1 - b2 ** 2)))} \\approx {tex(p2)}$."],
        "optimizers")


def gen_momentum(rng):
    lr = float(rng.choice([0.1, 0.05, 0.2]))
    mu = float(rng.choice([0.5, 0.9]))
    p0 = float(rng.integers(-3, 4))
    g1 = float(rng.integers(-4, 5))
    g2 = float(rng.integers(-4, 5))
    v1 = g1; p1 = p0 - lr * v1
    v2 = mu * v1 + g2; p2 = p1 - lr * v2
    prm = [np.array([p0])]
    opt = SGDOptimizer(prm, learning_rate_init=lr, momentum=mu, nesterov=False)
    opt.update_params(prm, [np.array([g1])])
    opt.update_params(prm, [np.array([g2])])
    check(p2, prm[0][0], "momentum vs sklearn SGDOptimizer")
    return problem(
        f"SGD с моментом (как в PyTorch): $v_t = \\mu v_{{t-1}} + g_t$, $p_t = p_{{t-1}} - \\eta v_t$, $v_0 = 0$. Дано $\\eta = {tex(lr)}$, $\\mu = {tex(mu)}$, $p_0 = {tex(p0)}$, $g_1 = {tex(g1)}$, $g_2 = {tex(g2)}$. Найди $v_2$ и $p_2$." + ACC,
        [num("v₂", v2), num("p₂", p2)],
        "Момент копит сумму прошлых градиентов с затуханием μ.",
        [f"$v_1 = {tex(v1)}$, $p_1 = {tex(p1)}$.",
         f"$v_2 = {tex(mu)}\\cdot{tp(v1)} + {tp(g2)} = {tex(v2)}$, $p_2 = {tex(p2)}$.",
         "В sklearn та же формула записана как $v = \\mu v - \\eta g$, $p \\mathrel{+}= v$ — траектория одинаковая."],
        "optimizers")


ACTS = {
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), "\\sigma(z)", "\\sigma(z)(1 - \\sigma(z))"),
    "tanh": (np.tanh, "\\tanh z", "1 - \\tanh^2 z"),
    "relu": (lambda z: np.maximum(z, 0), "\\operatorname{ReLU}(z)", "[z > 0]"),
}


def gen_act(rng):
    name = str(rng.choice(list(ACTS)))
    z = float(rng.choice([-3, -2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2, 3, 4]))
    f, ftex, dtex = ACTS[name]
    val = float(f(z))
    d = float(numgrad(lambda v: f(v[0]), np.array([z]))[0])
    exact = {"sigmoid": val * (1 - val), "tanh": 1 - val ** 2, "relu": float(z > 0)}[name]
    check(exact, d, "производная активации", tol=1e-5)
    return problem(
        f"Найди значение ${ftex}$ и производную по $z$ в точке $z = {tex(z)}$." + ACC,
        [num("значение", val), num("производная", exact)],
        f"Производная: ${dtex}$.",
        [f"Значение $\\approx {tex(val)}$.",
         f"Производная $= {dtex} \\approx {tex(exact)}$.",
         "У сигмоиды производная не больше 0,25, у tanh — не больше 1: при умножении по многим слоям градиент затухает. У ReLU — ровно 1 при z > 0."],
        "activations")


CONCEPTS_B6 = [
    ("Почему одна прямая (логрегрессия) не решает XOR?",
     ["Классы XOR линейно неразделимы — нужна нелинейная граница; скрытый слой с нелинейной активацией её строит", "Не хватает данных", "Нужна другая функция потерь", "Нужен больший learning rate"], 0,
     "Точки (0,0), (1,1) против (0,1), (1,0) нельзя разделить одной прямой.", "mlp"),
    ("Что будет с MLP, если убрать все нелинейные активации?",
     ["Сеть схлопнется в одну линейную модель — композиция линейных отображений линейна", "Станет мощнее", "Не сможет обучаться вообще", "Станет деревом"], 0,
     "W₂(W₁x + b₁) + b₂ = Wx + b.", "activations"),
    ("Что такое backprop?",
     ["Эффективное вычисление градиента лосса по всем параметрам цепным правилом, от выхода к входу, с переиспользованием промежуточных значений", "Оптимизатор", "Способ инициализации весов", "Регуляризация"], 0,
     "Backprop считает градиенты; что с ними делать (SGD, Adam) — дело оптимизатора.", "backprop"),
    ("Зачем при прямом проходе сохранять активации?",
     ["Они нужны в обратном проходе: ∂L/∂W = Aᵀ·δ и производные активаций", "Для визуализации", "Чтобы ускорить forward", "Не нужно"], 0,
     "Поэтому обучение требует больше памяти, чем инференс.", "backprop"),
    ("Почему глубокие сети с сигмоидой плохо учатся?",
     ["σ′ ≤ 0,25: градиент — произведение по слоям — затухает экспоненциально с глубиной", "Сигмоида слишком медленно считается", "Сигмоида не дифференцируема", "Из-за переобучения"], 0,
     "ReLU, правильная инициализация (He/Xavier), нормализация и residual-связи решают проблему.", "activations"),
    ("Проблема «мёртвых ReLU» — это…",
     ["Нейрон с z < 0 на всех объектах даёт нулевой градиент и перестаёт обучаться", "ReLU не дифференцируема в нуле, и обучение падает", "ReLU насыщается при больших z", "Слишком большие выходы"], 0,
     "Причины — большой learning rate, плохая инициализация. Лечение — Leaky ReLU, меньший lr.", "activations"),
    ("Почему веса нельзя инициализировать нулями?",
     ["Все нейроны слоя получат одинаковые градиенты и останутся одинаковыми — симметрия не нарушится", "Будет деление на ноль", "Сеть сразу переобучится", "Можно, это стандарт"], 0,
     "Случайная инициализация (Xavier для tanh/sigmoid, He для ReLU) ломает симметрию и держит масштаб сигнала.", "mlp"),
    ("Чем momentum помогает в «овраге»?",
     ["Колебания поперёк оврага гасятся, а движение вдоль дна накапливается", "Уменьшает learning rate", "Делает шаг строго по градиенту", "Ничем"], 0,
     "Градиент поперёк меняет знак — усредняется в ноль, вдоль — сохраняет знак — разгоняется.", "optimizers"),
    ("Что делает Adam по сравнению с SGD?",
     ["Свой шаг для каждого параметра: делит момент на корень из среднего квадрата градиента", "Использует вторые производные (гессиан)", "Всегда сходится к глобальному минимуму", "Удваивает learning rate"], 0,
     "Параметры с большими градиентами получают меньший шаг, с маленькими — больший; плюс поправка на смещение в начале.", "optimizers"),
    ("Зачем в Adam поправка на смещение (bias correction)?",
     ["m и v стартуют с нуля и в первые шаги занижены; деление на 1 − βᵗ это компенсирует", "Чтобы добавить регуляризацию", "Чтобы учесть свободный член b", "Чтобы ускорить вычисления"], 0,
     "Без поправки первые шаги были бы слишком маленькими (при β₂ = 0,999 — заметно).", "optimizers"),
    ("Loss стал NaN после нескольких итераций. Первое, что проверить?",
     ["Слишком большой learning rate (расходимость) и численная устойчивость softmax/log", "Число эпох", "Размер теста", "Метрику качества"], 0,
     "Уменьши lr, вычитай максимум в softmax, используй log-softmax / CrossEntropyLoss по логитам.", "optimizers"),
    ("Почему softmax считают как exp(z − max z)?",
     ["exp(1000) переполняется; сдвиг на константу не меняет результат", "Так быстрее", "Чтобы сумма была 1", "Это другая функция"], 0,
     "softmax(z) = softmax(z − c) для любого c.", "softmax"),
    ("Чему равен градиент cross-entropy по логитам?",
     ["p − onehot(y)", "−1/p_y", "p(1 − p)", "z − y"], 0,
     "Простая формула — причина, по которой softmax и CE объединяют в один слой (CrossEntropyLoss в PyTorch принимает логиты).", "softmax"),
    ("Сеть на train: loss падает, на val растёт. Что из нейросетевого арсенала поможет?",
     ["Ранняя остановка, weight decay (L2), dropout, аугментации, больше данных", "Больше слоёв", "Больший learning rate", "Убрать активации"], 0,
     "Тот же диагноз переобучения, что и в Блоке 4, — свои инструменты.", "mlp"),
]


def concepts_gen(items):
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
        return problem(q, [choice(shuffled, new_correct, explain)], "Подумай о цепном правиле, линейности и масштабе градиентов.", [explain], chapter)

    return gen


TYPES_B6 = {
    "softmax-calc": (gen_softmax, 60),
    "ce-calc": (gen_ce, 60),
    "nn-shapes": (gen_shapes, 60),
    "neuron-grad": (gen_backprop, 60),
    "adam-step": (gen_adam, 60),
    "momentum-step": (gen_momentum, 50),
    "act-deriv": (gen_act, 30),
    "concept-b6": (concepts_gen(CONCEPTS_B6), len(CONCEPTS_B6)),
}
