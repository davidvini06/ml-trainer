"""Задачи блока 3 (деревья и ансамбли). Ответы перепроверяются sklearn / scipy / Fraction / прямым моделированием."""
from fractions import Fraction

import numpy as np
from scipy.stats import entropy as sp_entropy
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from bank_common import check, choice, num, problem, tex, texvec

ACC = " Ответ — с точностью до $0{,}001$."


def gini_f(counts):
    n = sum(counts)
    return 1 - sum(Fraction(c, n) ** 2 for c in counts)


def ent(counts):
    n = sum(counts)
    return -sum((c / n) * np.log2(c / n) for c in counts if c)


def ctex(counts):
    return "(" + ",\\ ".join(map(str, counts)) + ")"


def gen_gini_entropy(rng):
    k = int(rng.choice([2, 2, 3]))
    counts = [int(v) for v in rng.integers(0, 12, k)]
    if sum(counts) < 2 or sum(1 for c in counts if c) < 1:
        return None
    G = gini_f(counts)
    H = ent(counts)
    check(H, sp_entropy(counts, base=2), "энтропия vs scipy")
    check(float(G), 1 - float(np.sum((np.array(counts) / sum(counts)) ** 2)), "Gini numpy")
    n = sum(counts)
    ps = ", ".join(f"\\tfrac{{{c}}}{{{n}}}" for c in counts)
    return problem(
        f"В узле дерева объекты классов распределены так: ${ctex(counts)}$. Найди Gini impurity и энтропию (в битах, $\\log_2$)." + ACC,
        [num("Gini", G), num("H", H)],
        "Сначала доли классов p_k = n_k / n. Gini = 1 − Σp_k², энтропия = −Σ p_k log₂ p_k (слагаемое с p = 0 равно 0).",
        [f"Доли: $p = ({ps})$.",
         f"$\\mathrm{{Gini}} = 1 - \\sum p_k^2 \\approx {tex(G)}$.",
         f"$H = -\\sum p_k\\log_2 p_k \\approx {tex(H)}$ бит.",
         f"Чистый узел — 0 по обеим метрикам; максимум при равных долях: Gini $= 1 - 1/K$, $H = \\log_2 K$."],
        "tree")


def gen_info_gain(rng):
    a, b = (int(v) for v in rng.integers(2, 16, 2))
    la = int(rng.integers(0, a + 1))
    lb = int(rng.integers(0, b + 1))
    left, right = [la, lb], [a - la, b - lb]
    if sum(left) == 0 or sum(right) == 0:
        return None
    parent = [a, b]
    n = a + b
    nl, nr = sum(left), sum(right)
    ig = ent(parent) - nl / n * ent(left) - nr / n * ent(right)
    dg = gini_f(parent) - Fraction(nl, n) * gini_f(left) - Fraction(nr, n) * gini_f(right)
    # второй способ: из массивов меток
    yl = np.r_[np.zeros(la), np.ones(lb)]
    yr = np.r_[np.zeros(a - la), np.ones(b - lb)]
    yp = np.r_[yl, yr]
    H = lambda v: sp_entropy(np.bincount(v.astype(int), minlength=2), base=2)
    check(ig, H(yp) - len(yl) / len(yp) * H(yl) - len(yr) / len(yp) * H(yr), "IG через массивы")
    G = lambda v: 1 - np.sum((np.bincount(v.astype(int), minlength=2) / len(v)) ** 2)
    check(float(dg), G(yp) - len(yl) / len(yp) * G(yl) - len(yr) / len(yp) * G(yr), "ΔGini через массивы")
    return problem(
        f"Узел с классами ${ctex(parent)}$ делим на левый ${ctex(left)}$ и правый ${ctex(right)}$. Найди прирост информации (по энтропии, биты) и уменьшение Gini." + ACC,
        [num("IG", ig), num("ΔGini", dg)],
        "Прирост = impurity родителя − взвешенная impurity детей, веса — доли объектов n_L/n и n_R/n.",
        [f"$H(\\text{{родитель}}) \\approx {tex(ent(parent))}$, $H(L) \\approx {tex(ent(left))}$, $H(R) \\approx {tex(ent(right))}$.",
         f"$IG = {tex(ent(parent))} - \\tfrac{{{nl}}}{{{n}}}\\cdot{tex(ent(left))} - \\tfrac{{{nr}}}{{{n}}}\\cdot{tex(ent(right))} \\approx {tex(ig)}$.",
         f"Gini: ${tex(gini_f(parent))} - \\tfrac{{{nl}}}{{{n}}}\\cdot{tex(gini_f(left))} - \\tfrac{{{nr}}}{{{n}}}\\cdot{tex(gini_f(right))} \\approx {tex(dg)}$.",
         "Если доли классов в детях такие же, как у родителя, прирост равен нулю — сплит бесполезен."],
        "tree")


def best_stump_gini(x, y):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = len(x)
    best = None
    for k in range(n - 1):
        if xs[k + 1] == xs[k]:
            continue
        l, r = ys[: k + 1], ys[k + 1:]
        w = Fraction(len(l), n) * gini_f(list(np.bincount(l, minlength=2))) + Fraction(len(r), n) * gini_f(list(np.bincount(r, minlength=2)))
        t = Fraction(int(xs[k]) + int(xs[k + 1]), 2)
        best = (w, t) if best is None or w < best[0] else best
    return best


def gen_best_threshold(rng):
    n = int(rng.integers(6, 9))
    x = np.sort(rng.choice(np.arange(0, 20), n, replace=False))
    y = (rng.random(n) < np.linspace(0.15, 0.85, n)).astype(int)
    if y.sum() in (0, n):
        return None
    w, t = best_stump_gini(x, y)
    # единственность лучшего порога
    ws = []
    for k in range(n - 1):
        l, r = y[: k + 1], y[k + 1:]
        ws.append(Fraction(len(l), n) * gini_f(list(np.bincount(l, minlength=2))) + Fraction(len(r), n) * gini_f(list(np.bincount(r, minlength=2))))
    if ws.count(min(ws)) > 1:
        return None
    m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(x[:, None], y)
    check(float(t), m.tree_.threshold[0], "порог vs sklearn", tol=1e-6)
    pairs = ";\\ ".join(f"({a},\\,{b})" for a, b in zip(x, y))
    return problem(
        f"Точки $(x, y)$: ${pairs}$. Найди лучший порог одного сплита $x \\le t$ по критерию Gini (как в sklearn — середина между соседними значениями) и взвешенный Gini детей." + ACC,
        [num("t", t), num("Gini детей", w)],
        "Перебери пороги между соседними x; для каждого посчитай (n_L/n)·Gini(L) + (n_R/n)·Gini(R) и возьми минимум.",
        [*(f"$t = {tex(Fraction(int(x[k]) + int(x[k + 1]), 2))}$: взвешенный Gini $\\approx {tex(ws[k])}$" for k in range(n - 1)),
         f"Минимум — при $t = {tex(t)}$: ${tex(w)}$."],
        "tree")


def gen_reg_stump(rng):
    n = int(rng.integers(5, 8))
    x = np.sort(rng.choice(np.arange(0, 15), n, replace=False)).astype(float)
    y = rng.integers(0, 20, n).astype(float)
    sse = []
    for k in range(n - 1):
        l, r = y[: k + 1], y[k + 1:]
        sse.append(((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum())
    sse = np.array(sse)
    kb = int(np.argmin(sse))
    if np.sum(np.isclose(sse, sse[kb])) > 1:
        return None
    t = (x[kb] + x[kb + 1]) / 2
    vl, vr = y[: kb + 1].mean(), y[kb + 1:].mean()
    m = DecisionTreeRegressor(max_depth=1, random_state=0).fit(x[:, None], y)
    check(t, m.tree_.threshold[0], "порог регрессии vs sklearn", tol=1e-6)
    check([vl, vr], m.predict([[x[0]], [x[-1]]]), "значения листьев")
    return problem(
        f"Регрессия: $x = {texvec(x)}$, $y = {texvec(y)}$. Регрессионный «пень» (дерево глубины 1, критерий MSE) выбирает порог $x \\le t$. Найди $t$ и предсказания в левом и правом листе." + ACC,
        [num("t", t), num("ŷ слева", vl), num("ŷ справа", vr)],
        "Для каждого порога сумма квадратов отклонений от среднего в левой и правой части; лист предсказывает среднее своих y.",
        [*(f"$t = {tex((x[k] + x[k + 1]) / 2)}$: $SSE_L + SSE_R \\approx {tex(sse[k])}$" for k in range(n - 1)),
         f"Минимум при $t = {tex(t)}$; листья: среднее слева ${tex(vl)}$, справа ${tex(vr)}$.",
         "Дерево регрессии — кусочно-постоянная функция: «ступенька» с одной ступенью на каждый сплит."],
        "tree")


def gen_oob(rng):
    n = int(rng.choice([100, 1000])) if rng.random() < 0.1 else int(rng.integers(2, 61))
    p_out = Fraction(n - 1, n) ** n
    p = (1 - 1 / n) ** n
    check(float(p_out), p, "OOB вероятность")
    # прямое моделирование для маленьких n: перебор всех бутстрэп-выборок
    if n <= 5:
        import itertools
        cnt = sum(1 for s in itertools.product(range(n), repeat=n) if 0 not in s)
        check(float(p_out), cnt / n ** n, "перебор всех выборок")
    uniq = n * (1 - p)
    return problem(
        f"Бутстрэп: из ${n}$ объектов выбираем ${n}$ раз с возвращением. Найди вероятность, что конкретный объект ни разу не попадёт в выборку (будет out-of-bag), и ожидаемое число **различных** объектов в выборке." + ACC,
        [num("P(OOB)", p_out), num("E[различных]", uniq)],
        "За один выбор объект не берётся с вероятностью 1 − 1/n; выборов n, они независимы.",
        [f"$P(\\text{{OOB}}) = (1 - 1/{n})^{{{n}}} \\approx {tex(p)}$.",
         f"Каждый объект попадает с вероятностью $1 - {tex(p)}$, поэтому ожидаемое число различных $= {n}\\cdot(1 - {tex(p)}) \\approx {tex(uniq)}$.",
         "При $n \\to \\infty$: $(1-1/n)^n \\to 1/e \\approx 0{,}368$ — около 37% объектов каждого дерева леса не видели, на них и считают OOB-оценку."],
        "forest")


def gen_ensemble_var(rng):
    s2 = float(rng.choice([1, 2, 4, 9]))
    rho = float(rng.choice([0, 0.1, 0.2, 0.3, 0.5, 0.8]))
    B = int(rng.choice([2, 5, 10, 50, 100]))
    v = rho * s2 + (1 - rho) * s2 / B
    S = s2 * (rho * np.ones((B, B)) + (1 - rho) * np.eye(B))
    check(v, np.ones(B) @ S @ np.ones(B) / B ** 2, "дисперсия через ковариационную матрицу")
    return problem(
        f"$B = {B}$ моделей, у каждой дисперсия предсказания $\\sigma^2 = {tex(s2)}$, попарная корреляция ошибок $\\rho = {tex(rho)}$. Найди дисперсию их среднего." + ACC,
        [num("Var", v)],
        "Var(среднего) = (1/B²)·Σᵢⱼ Cov = ρσ² + (1 − ρ)σ²/B.",
        [f"$\\mathrm{{Var}} = \\rho\\sigma^2 + \\frac{{(1-\\rho)\\sigma^2}}{{B}} = {tex(rho)}\\cdot{tex(s2)} + \\frac{{{tex(1 - rho)}\\cdot{tex(s2)}}}{{{B}}} \\approx {tex(v)}$.",
         f"Предел при $B\\to\\infty$ — ${tex(rho * s2)}$: усреднение не убирает коррелированную часть.",
         "Поэтому случайный лес декоррелирует деревья (бутстрэп + случайные признаки в узлах): меньше ρ — сильнее выигрыш от усреднения."],
        "forest")


def gen_boost_step(rng):
    n = int(rng.integers(4, 7))
    x = np.sort(rng.choice(np.arange(0, 12), n, replace=False)).astype(float)
    y = rng.integers(0, 15, n).astype(float)
    eta = float(rng.choice([0.1, 0.2, 0.5, 1.0]))
    F0 = y.mean()
    r = y - F0
    sse = []
    for k in range(n - 1):
        l, rr = r[: k + 1], r[k + 1:]
        sse.append(((l - l.mean()) ** 2).sum() + ((rr - rr.mean()) ** 2).sum())
    sse = np.array(sse)
    kb = int(np.argmin(sse))
    if np.sum(np.isclose(sse, sse[kb])) > 1:
        return None
    t = (x[kb] + x[kb + 1]) / 2
    hl, hr = r[: kb + 1].mean(), r[kb + 1:].mean()
    j = int(rng.integers(0, n))
    h = hl if x[j] <= t else hr
    F1 = F0 + eta * h
    gbr = GradientBoostingRegressor(n_estimators=1, learning_rate=eta, max_depth=1, random_state=0).fit(x[:, None], y)
    check(F1, gbr.predict([[x[j]]])[0], "F₁ vs GradientBoostingRegressor")
    return problem(
        f"Градиентный бустинг (MSE) на $x = {texvec(x)}$, $y = {texvec(y)}$, learning rate $\\eta = {tex(eta)}$, деревья — пни. Первый пень на остатках делит по $x \\le {tex(t)}$. Найди $F_0$, предсказание $F_1$ в точке $x = {tex(x[j])}$ и остаток в этой точке после первого шага." + ACC,
        [num("F₀", F0), num("F₁", F1), num("остаток", y[j] - F1)],
        "F₀ — среднее y. Остатки r = y − F₀; лист пня предсказывает среднее остатков своих точек; F₁ = F₀ + η·h₁(x).",
        [f"$F_0 = \\bar y = {tex(F0)}$, остатки $r = {texvec(r)}$.",
         f"Листья пня: слева (x ≤ {tex(t)}) среднее остатков ${tex(hl)}$, справа ${tex(hr)}$.",
         f"$F_1({tex(x[j])}) = {tex(F0)} + {tex(eta)}\\cdot({tex(h)}) \\approx {tex(F1)}$; остаток $= {tex(y[j])} - {tex(F1)} \\approx {tex(y[j] - F1)}$.",
         "Для MSE антиградиент лосса по предсказанию — ровно остаток, поэтому «дерево на остатках» = шаг градиентного спуска в пространстве функций."],
        "boosting")


def gen_boost_shrink(rng):
    y = float(rng.integers(5, 30))
    F0 = float(rng.integers(0, 10))
    eta = float(rng.choice([0.1, 0.2, 0.3, 0.5]))
    m = int(rng.choice([1, 2, 3, 5, 10]))
    Fm = y - (1 - eta) ** m * (y - F0)
    F = F0
    for _ in range(m):
        F += eta * (y - F)          # дерево подогнало остаток точно
    check(Fm, F, "формула vs цикл")
    return problem(
        f"Объект с $y = {tex(y)}$, начальное предсказание $F_0 = {tex(F0)}$. Каждое новое дерево предсказывает для него ровно текущий остаток, learning rate $\\eta = {tex(eta)}$. Чему равно $F_{{{m}}}$?" + ACC,
        [num(f"F{m}", Fm)],
        "Остаток после шага умножается на (1 − η): r_m = (1 − η)·r_{m−1}.",
        [f"$r_0 = {tex(y)} - {tex(F0)} = {tex(y - F0)}$, $r_{{{m}}} = (1 - {tex(eta)})^{{{m}}}\\cdot r_0 \\approx {tex((1 - eta) ** m * (y - F0))}$.",
         f"$F_{{{m}}} = y - r_{{{m}}} \\approx {tex(Fm)}$.",
         "Маленький η — медленнее подходим к цели, но меньше переобучаемся; поэтому при уменьшении η увеличивают число деревьев."],
        "boosting")


CONCEPTS_B3 = [
    ("Почему одиночное глубокое дерево переобучается?",
     ["Без ограничений оно делит, пока листья не станут чистыми, и запоминает шум", "Потому что использует Gini", "Деревья всегда недообучаются", "Из-за масштаба признаков"], 0,
     "Глубокое дерево — модель с низким смещением и огромной дисперсией: другой train — другое дерево. Лечится max_depth, min_samples_leaf, ансамблями.", "tree"),
    ("Нужно ли масштабировать признаки для решающего дерева?",
     ["Нет: сплит x ≤ t инвариантен к монотонным преобразованиям признака", "Да, обязательно StandardScaler", "Только для энтропии", "Только для регрессии"], 0,
     "Дерево смотрит только на порядок значений. Масштабирование не меняет ни сплиты, ни предсказания.", "tree"),
    ("Чем Gini отличается от энтропии на практике?",
     ["Почти всегда дают похожие деревья; Gini чуть быстрее (нет логарифма)", "Энтропия работает только с 2 классами", "Gini нельзя использовать для многоклассовой задачи", "Энтропия всегда точнее"], 0,
     "Обе — вогнутые меры «нечистоты» с максимумом при равных долях. Разница в выбранных сплитах обычно мала.", "tree"),
    ("Что такое out-of-bag оценка случайного леса?",
     ["Качество на объектах, не попавших в бутстрэп конкретных деревьев — почти бесплатная валидация", "Качество на тесте", "Оценка на train", "Ошибка самого плохого дерева"], 0,
     "Каждый объект OOB примерно для 37% деревьев; их голосование по нему — честный прогноз. `oob_score=True` в sklearn.", "forest"),
    ("Зачем в случайном лесу `max_features` < числа признаков?",
     ["Чтобы деревья были менее коррелированы — усреднение сильнее снижает дисперсию", "Чтобы ускорить predict", "Чтобы деревья были глубже", "Чтобы уменьшить смещение"], 0,
     "Если есть один сильный признак, все деревья бэггинга начнут с него и будут похожи. Случайное подмножество признаков в узле ломает эту корреляцию.", "forest"),
    ("Увеличили число деревьев в случайном лесу с 200 до 2000. Что будет?",
     ["Качество не ухудшится (лес не переобучается от числа деревьев), но вырастет время", "Сильное переобучение", "Качество упадёт", "Модель станет линейной"], 0,
     "Больше деревьев — точнее оценка среднего; после некоторого числа выигрыш исчезает. Переобучение леса регулируется глубиной деревьев и min_samples_leaf.", "forest"),
    ("Увеличили число деревьев градиентного бустинга при том же learning rate. Что может случиться?",
     ["Переобучение: val-лосс после минимума начнёт расти", "Ничего, как у леса", "Только улучшение", "Модель перестанет обучаться"], 0,
     "Каждое дерево дальше подгоняет остатки train, включая шум. Число деревьев — главный гиперпараметр бустинга, его выбирают ранней остановкой по val.", "boosting"),
    ("Что обучает каждое следующее дерево в градиентном бустинге с MSE?",
     ["Остатки y − F(x) — антиградиент лосса", "Исходный таргет y", "Бутстрэп-выборку исходных данных", "Ошибки классификации 0/1"], 0,
     "Для L = ½(y − F)² антиградиент по F равен y − F. Для других лоссов дерево учится на антиградиенте (псевдо-остатках).", "boosting"),
    ("Learning rate бустинга уменьшили в 10 раз. Как обычно меняют число деревьев?",
     ["Увеличивают примерно во столько же раз", "Уменьшают в 10 раз", "Оставляют", "Ставят 1"], 0,
     "Маленькие шаги — нужно больше шагов; итог часто чуть лучше генерализует (shrinkage). Подбирают пару (η, n_estimators) с ранней остановкой.", "boosting"),
    ("Чем CatBoost обрабатывает категориальные признаки?",
     ["Ordered target statistics: среднее таргета по категории только по объектам «из прошлого» в случайной перестановке", "One-hot для всех категорий", "Хешированием строк", "Удаляет их"], 0,
     "Обычный target encoding по всей выборке использует таргет самого объекта — утечка и переобучение. Ordered TS считает статистику только по предыдущим объектам.", "catboost"),
    ("Что такое симметричное (oblivious) дерево в CatBoost?",
     ["На каждом уровне все узлы используют один и тот же сплит", "Дерево с одинаковым числом объектов в листьях", "Дерево глубины 1", "Дерево без листьев"], 0,
     "Одинаковое условие на уровне: дерево глубины d — это 2^d листьев и d условий. Быстрое применение и регуляризация.", "catboost"),
    ("Как правильно использовать early stopping в бустинге?",
     ["Следить за метрикой на отдельной валидации (eval_set) и брать лучшую итерацию; тест не трогать", "Останавливать по train-лоссу", "Использовать тест как eval_set и отчитаться по нему", "Ставить фиксированно 100 деревьев"], 0,
     "Если eval_set = тест, число деревьев подобрано по тесту и отчётная метрика оптимистична. Нужна тройка train / val / test или CV.", "catboost"),
    ("Что в первую очередь уменьшает бэггинг, а что бустинг?",
     ["Бэггинг — дисперсию, бустинг — смещение", "Бэггинг — смещение, бустинг — дисперсию", "Оба — только смещение", "Оба — только дисперсию"], 0,
     "Бэггинг усредняет переобученные (низкое смещение, высокая дисперсия) глубокие деревья. Бустинг последовательно складывает слабые мелкие деревья с высоким смещением.", "bag-vs-boost"),
    ("Табличные данные, 50 тысяч строк, много категорий, нужна максимальная точность. Разумный старт?",
     ["Градиентный бустинг (CatBoost / LightGBM / HistGradientBoosting) с ранней остановкой", "Одно глубокое дерево", "kNN на сырых признаках", "Нейросеть без предобработки"], 0,
     "На табличных данных бустинг — сильный бейзлайн. Случайный лес — хороший быстрый вариант почти без настройки.", "bag-vs-boost"),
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
        return problem(q, [choice(shuffled, new_correct, explain)], "Подумай, что каждый метод делает со смещением и дисперсией.", [explain], chapter)

    return gen


TYPES_B3 = {
    "gini-entropy": (gen_gini_entropy, 60),
    "info-gain": (gen_info_gain, 60),
    "best-threshold-1d": (gen_best_threshold, 50),
    "reg-stump": (gen_reg_stump, 50),
    "oob": (gen_oob, 40),
    "ensemble-var": (gen_ensemble_var, 60),
    "boost-step": (gen_boost_step, 50),
    "boost-shrink": (gen_boost_shrink, 60),
    "concept-b3": (concepts_gen(CONCEPTS_B3), len(CONCEPTS_B3)),
}
