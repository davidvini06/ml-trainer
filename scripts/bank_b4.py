"""Задачи блока 4 (валидация и подбор). Ответы перепроверяются разбиениями sklearn, PolynomialFeatures, Fraction и перебором."""
import math
from fractions import Fraction

import numpy as np
from sklearn.model_selection import KFold, ParameterGrid, TimeSeriesSplit
from sklearn.preprocessing import PolynomialFeatures

from bank_common import check, choice, num, problem, tex, texvec, tp

ACC = " Ответ — с точностью до $0{,}001$."
INT = 0.01


def gen_kfold_sizes(rng):
    k = int(rng.choice([3, 4, 5, 6, 10]))
    n = int(rng.integers(k + 1, 120))
    i = int(rng.integers(1, k + 1))
    sizes = [n // k + (1 if j < n % k else 0) for j in range(k)]
    val = sizes[i - 1]
    folds = list(KFold(k).split(np.zeros(n)))
    check(val, len(folds[i - 1][1]), "размер val vs KFold")
    check(n - val, len(folds[i - 1][0]), "размер train vs KFold")
    return problem(
        f"`KFold(n_splits={k})` (без перемешивания) на ${n}$ объектах. Сколько объектов в валидации и в обучении на фолде №{i}?",
        [num("val", val, INT), num("train", n - val, INT)],
        "sklearn делает фолды размера n // k, а первые n % k фолдов — на один объект больше.",
        [f"${n} = {k}\\cdot{n // k} + {n % k}$: базовый размер ${n // k}$, остаток ${n % k}$.",
         (f"Первые ${n % k}$ фолдов по ${n // k + 1}$, остальные по ${n // k}$; фолд №{i} — ${val}$ объектов." if n % k
          else f"Делится нацело — все фолды по ${n // k}$."),
         f"train = ${n} - {val} = {n - val}$."],
        "cv")


def gen_kfold_indices(rng):
    k = int(rng.choice([3, 4, 5]))
    n = int(rng.integers(2 * k, 40))
    i = int(rng.integers(1, k + 1))
    sizes = [n // k + (1 if j < n % k else 0) for j in range(k)]
    start = sum(sizes[: i - 1])
    end = start + sizes[i - 1] - 1
    va = list(KFold(k).split(np.zeros(n)))[i - 1][1]
    check([start, end], [va[0], va[-1]], "границы val vs KFold")
    return problem(
        f"`KFold(n_splits={k})` без перемешивания, объекты с индексами $0, 1, \\dots, {n - 1}$. Какие индексы попадут в валидацию на фолде №{i}? Назови первый и последний.",
        [num("первый", start, INT), num("последний", end, INT)],
        "Без shuffle фолды — подряд идущие блоки; размеры: первые n % k на один больше.",
        [f"Размеры фолдов: ${', '.join(map(str, sizes))}$.",
         f"До фолда №{i} идут ${start}$ объектов, значит val — индексы ${start}\\dots{end}$.",
         "Если данные отсортированы (например, по дате или по классу), без shuffle фолды получатся «перекошенными» — поэтому для i.i.d. данных ставят shuffle=True."],
        "cv")


def gen_tss(rng):
    k = int(rng.choice([3, 4, 5]))
    n = int(rng.integers(3 * (k + 1), 60))
    i = int(rng.integers(1, k + 1))
    ts = n // (k + 1)
    start = n - k * ts + (i - 1) * ts
    tr, va = list(TimeSeriesSplit(k).split(np.zeros(n)))[i - 1]
    check([start, start, ts], [len(tr), va[0], len(va)], "TimeSeriesSplit")
    return problem(
        f"`TimeSeriesSplit(n_splits={k})` на ${n}$ наблюдениях (индексы $0\\dots{n - 1}$ по времени). На разбиении №{i}: сколько объектов в train, с какого индекса начинается val и сколько в нём объектов?",
        [num("train", start, INT), num("начало val", start, INT), num("размер val", ts, INT)],
        "Размер теста n // (k + 1); тестовые блоки стоят в конце ряда подряд, train — всё, что раньше теста.",
        [f"Размер val $= \\lfloor {n}/{k + 1}\\rfloor = {ts}$.",
         f"Первый тест начинается с $n - k\\cdot{ts} = {n - k * ts}$, каждый следующий — на ${ts}$ позже: №{i} начинается с ${start}$.",
         f"train — индексы $0\\dots{start - 1}$, то есть ${start}$ объектов: окно обучения растёт, будущее в train не попадает."],
        "cv")


def gen_cv_fits(rng):
    m = int(rng.integers(2, 4))
    names = ["alpha", "max_depth", "learning_rate", "C"][:m]
    sizes = [int(v) for v in rng.integers(2, 7, m)]
    k = int(rng.choice([3, 5, 10]))
    grid = {nm: list(range(s)) for nm, s in zip(names, sizes)}
    combos = len(ParameterGrid(grid))
    check(combos, math.prod(sizes), "число комбинаций")
    fits = combos * k + 1
    desc = ", ".join(f"`{nm}` — {s} {'значения' if s < 5 else 'значений'}" for nm, s in zip(names, sizes))
    return problem(
        f"`GridSearchCV(..., cv={k}, refit=True)` с сеткой: {desc}. Сколько комбинаций проверится и сколько раз всего будет обучена модель?",
        [num("комбинаций", combos, INT), num("обучений", fits, INT)],
        "Сетка — декартово произведение; каждая комбинация обучается на каждом из k фолдов; refit=True — ещё одно обучение лучшей модели на всём train.",
        [f"Комбинаций: ${' \\cdot '.join(map(str, sizes))} = {combos}$.",
         f"Обучений: ${combos}\\cdot{k} + 1 = {fits}$ (единица — финальный refit).",
         "Сетка растёт экспоненциально с числом гиперпараметров — поэтому при 4+ параметрах берут случайный поиск или Optuna."],
        "tuning")


def gen_poly_features(rng):
    p = int(rng.integers(1, 11))
    d = int(rng.integers(2, 5))
    n = math.comb(p + d, d)
    check(n, PolynomialFeatures(d).fit(np.zeros((1, p))).n_output_features_, "PolynomialFeatures")
    return problem(
        f"`PolynomialFeatures(degree={d})` (со свободным членом, по умолчанию) применили к ${p}$ признакам. Сколько признаков получится?",
        [num("признаков", n, INT)],
        "Это число одночленов степени не выше d от p переменных: C(p + d, d).",
        [f"$\\binom{{p+d}}{{d}} = \\binom{{{p + d}}}{{{d}}} = {n}$.",
         "Число признаков растёт как $p^d/d!$ — с полиномами высокой степени очень легко переобучиться (и тут нужна регуляризация)."],
        "complexity")


def gen_bias_var(rng):
    f0 = float(rng.integers(-3, 6))
    preds = np.round(f0 + float(rng.choice([-1.5, -1, -0.5, 0, 0.5, 1])) + rng.normal(0, 1.0, 5), 1)
    s2 = float(rng.choice([0.25, 0.5, 1.0]))
    mean = preds.mean()
    bias2 = (mean - f0) ** 2
    var = preds.var()
    total = bias2 + var + s2
    check(total, np.mean((f0 - preds) ** 2) + s2, "разложение = средний квадрат ошибки + шум")
    return problem(
        f"Модель обучили на 5 разных выборках; в точке $x_0$ она предсказала ${texvec(preds)}$. Истинное значение $f(x_0) = {tex(f0)}$, дисперсия шума $\\sigma^2 = {tex(s2)}$. Найди смещение² (bias²), дисперсию (как среднее по 5 моделям, без поправки) и ожидаемую ошибку $\\mathbb E(y - \\hat f)^2$." + ACC,
        [num("bias²", bias2), num("variance", var), num("ошибка", total)],
        "Средний прогноз — оценка E f̂. bias² = (E f̂ − f)², variance = среднее (f̂ − E f̂)², ошибка = bias² + variance + σ².",
        [f"$\\mathbb E\\hat f \\approx {tex(mean)}$; bias² $= ({tex(mean)} - {tp(f0)})^2 \\approx {tex(bias2)}$.",
         f"variance $= \\frac15\\sum(\\hat f_j - {tp(mean)})^2 \\approx {tex(var)}$.",
         f"Ошибка $= {tex(bias2)} + {tex(var)} + {tex(s2)} \\approx {tex(total)}$.",
         "Проверка: то же даёт среднее $(f - \\hat f_j)^2$ плюс $\\sigma^2$ — разложение точное."],
        "complexity")


def gen_random_search(rng):
    q = float(rng.choice([0.01, 0.02, 0.05, 0.1, 0.2]))
    n = int(rng.choice([5, 10, 20, 30, 60, 100]))
    p = 1 - (1 - q) ** n
    check(p, float(1 - (1 - Fraction(str(q))) ** n), "Fraction")
    nmin = math.ceil(math.log(0.05) / math.log(1 - q))
    # перебором: наименьшее n с вероятностью ≥ 0,95
    m = 1
    while 1 - (1 - q) ** m < 0.95:
        m += 1
    check(nmin, m, "минимальное число испытаний")
    return problem(
        f"Случайный поиск: каждое испытание независимо с вероятностью ${tex(q)}$ попадает в «лучшие» ${tex(q * 100)}\\%$ пространства гиперпараметров. Какова вероятность хотя бы одного такого попадания за ${n}$ испытаний? И сколько испытаний нужно, чтобы эта вероятность была не меньше $0{{,}}95$?" + ACC,
        [num("P", p), num("испытаний", nmin, INT)],
        "P(ни разу) = (1 − q)ⁿ; нужное n — наименьшее, при котором 1 − (1 − q)ⁿ ≥ 0,95.",
        [f"$P = 1 - (1 - {tex(q)})^{{{n}}} \\approx {tex(p)}$.",
         f"$n \\ge \\frac{{\\ln 0{{,}}05}}{{\\ln(1 - {tex(q)})}} \\approx {tex(math.log(0.05) / math.log(1 - q), 2)}$ → ${nmin}$.",
         "Число испытаний не зависит от числа гиперпараметров — главное преимущество случайного поиска перед сеткой (Bergstra & Bengio, 2012)."],
        "tuning")


CONCEPTS_B4 = [
    ("Зачем нужен отдельный тест, если есть кросс-валидация?",
     ["CV используется для выбора модели и гиперпараметров, и её оценка смещена вверх; тест — честная финальная оценка", "Не нужен", "Тест нужен для обучения финальной модели", "CV работает только для регрессии"], 0,
     "Выбирая лучшее из многих вариантов по CV, мы немного «подгоняемся» под фолды. Тест, который не участвовал в выборе, это исправляет.", "cv"),
    ("Данные — продажи по дням. Почему не обычный KFold?",
     ["Он кладёт будущее в train и прошлое в val — оценка завышена и не соответствует проду", "Он слишком медленный", "KFold нельзя использовать для регрессии", "Нет разницы"], 0,
     "В проде модель всегда предсказывает будущее по прошлому. TimeSeriesSplit сохраняет порядок: train всегда раньше val.", "cv"),
    ("В данных по 20 строк на каждого клиента. Какое разбиение для CV?",
     ["GroupKFold по id клиента", "Обычный KFold с shuffle", "StratifiedKFold по таргету", "TimeSeriesSplit"], 0,
     "Иначе строки одного клиента окажутся и в train, и в val — модель «узнаёт» клиента, метрика завышена.", "cv"),
    ("Train-ошибка падает с ростом сложности модели, а val сначала падает, потом растёт. Что справа от минимума?",
     ["Переобучение: дисперсия растёт быстрее, чем падает смещение", "Недообучение", "Шум данных растёт", "Утечка"], 0,
     "Это классическая U-кривая валидационной ошибки. Слева — высокое смещение, справа — высокая дисперсия.", "complexity"),
    ("И train, и val ошибки высокие и близки друг к другу. Что делать?",
     ["Усложнить модель/добавить признаки — это недообучение", "Добавить регуляризацию", "Уменьшить число признаков", "Собрать тест побольше"], 0,
     "Малый разрыв при высокой ошибке — высокое смещение. Регуляризация сделает только хуже.", "complexity"),
    ("Поможет ли больше данных при переобучении? А при недообучении?",
     ["При переобучении обычно да (дисперсия падает), при недообучении почти нет", "Наоборот", "Помогает в обоих случаях одинаково", "Не помогает никогда"], 0,
     "Кривые обучения: при высокой дисперсии val-ошибка снижается с ростом n; при высоком смещении train и val уже сошлись на высоком уровне.", "complexity"),
    ("Почему случайный поиск часто эффективнее сетки при том же бюджете?",
     ["Обычно важны 1–2 гиперпараметра; сетка тратит испытания на повторы по неважным, а случайный поиск пробует больше разных значений важных", "Случайный поиск всегда находит оптимум", "Сетка не умеет в непрерывные параметры", "Случайный поиск использует градиент"], 0,
     "Сетка 5×5 даёт лишь 5 разных значений каждого параметра, 25 случайных точек — 25 разных.", "tuning"),
    ("Чем Optuna (TPE) отличается от случайного поиска?",
     ["Использует результаты прошлых испытаний, чтобы чаще пробовать перспективные области", "Перебирает все комбинации", "Обучает модель на тесте", "Ничем"], 0,
     "TPE строит две плотности: по хорошим и по плохим испытаниям, и выбирает точки, где отношение l(x)/g(x) велико.", "tuning"),
    ("Learning rate подбираем от 1e-4 до 1. Как задать распределение?",
     ["Логарифмическое (log=True / loguniform)", "Равномерное", "Только сетку [0,1; 0,5; 1]", "Нормальное с центром 0,5"], 0,
     "Равномерное на [1e-4, 1] почти все точки поставит в [0,1; 1]. Для «масштабных» параметров (lr, C, alpha) — лог-шкала.", "tuning"),
    ("Подобрали гиперпараметры по GridSearchCV и отчитались best_score_. Что не так?",
     ["best_score_ оптимистичен — это максимум по многим вариантам; нужна оценка на отложенном тесте или nested CV", "Всё правильно", "best_score_ — это train-метрика", "best_score_ всегда меньше реальной"], 0,
     "Максимум из многих шумных оценок смещён вверх. Финальная метрика — на данных, которые в выборе не участвовали.", "tuning"),
    ("StandardScaler обучили на всём датасете, потом сделали cross_val_score. Это утечка?",
     ["Да: статистики val-фолдов попали в преобразование train; правильно — Pipeline внутри CV", "Нет, масштабирование не использует таргет", "Только если данных мало", "Нет, если потом не трогать тест"], 0,
     "Для скейлера эффект обычно маленький, но принцип тот же. А для отбора признаков или target encoding — огромный.", "pipeline"),
    ("Отбор признаков (SelectKBest) сделали на всём датасете до CV. Данные — шум. Что покажет CV?",
     ["Accuracy заметно выше 0,5 — ложное «качество»", "Ровно 0,5", "Ошибку sklearn", "Ниже 0,5"], 0,
     "Отобраны признаки, случайно коррелирующие с таргетом на всех данных, включая будущие val-фолды. Внутри Pipeline оценка честная — около 0,5.", "pipeline"),
    ("Какой из признаков — утечка таргета в задаче «уйдёт ли клиент в следующем месяце»?",
     ["Дата закрытия договора", "Число звонков в поддержку за прошлый месяц", "Тариф", "Стаж клиента"], 0,
     "Дата закрытия известна только после ухода — в момент прогноза её нет. Модель с ней блестит на валидации и бесполезна в проде.", "pipeline"),
    ("Как в GridSearchCV обратиться к параметру шага Pipeline с именем `clf`?",
     ["`clf__C` — имя шага, два подчёркивания, имя параметра", "`clf.C`", "`C`", "`clf-C`"], 0,
     "Двойное подчёркивание — разделитель вложенных параметров: `{'scaler__with_mean': [...], 'clf__C': [...]}`.", "pipeline"),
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
        return problem(q, [choice(shuffled, new_correct, explain)], "Подумай, какая информация попадает в обучение и откуда берётся оценка качества.", [explain], chapter)

    return gen


TYPES_B4 = {
    "kfold-sizes": (gen_kfold_sizes, 60),
    "kfold-indices": (gen_kfold_indices, 60),
    "tss-split": (gen_tss, 60),
    "cv-fits": (gen_cv_fits, 60),
    "poly-features": (gen_poly_features, 30),
    "bias-var": (gen_bias_var, 60),
    "random-search": (gen_random_search, 30),
    "concept-b4": (concepts_gen(CONCEPTS_B4), len(CONCEPTS_B4)),
}
