"""Задачи блока 7 (пропуски, сервис, мониторинг). Ответы перепроверяются sklearn/scipy и вторым способом."""
import numpy as np
from scipy.special import rel_entr
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bank_common import check, choice, num, problem, tex, texvec

ACC = " Ответ — с точностью до $0{,}001$."
INT = 0.01
STRATS = {"mean": "среднее", "median": "медиана", "most_frequent": "самое частое значение"}


def fmt_col(col):
    return "[" + ",\\ ".join("\\text{NaN}" if np.isnan(v) else tex(v) for v in col) + "]"


def gen_impute(rng):
    n = int(rng.integers(6, 10))
    col = rng.integers(0, 10, n).astype(float)
    if rng.random() < 0.5:
        col[rng.integers(0, n)] = float(rng.integers(20, 60))      # выброс: среднее и медиана расходятся
    miss = rng.choice(n, int(rng.integers(1, 3)), replace=False)
    col[miss] = np.nan
    s = str(rng.choice(list(STRATS)))
    obs = col[~np.isnan(col)]
    val = float(SimpleImputer(strategy=s).fit(col.reshape(-1, 1)).statistics_[0])
    if s == "mean":
        check(val, obs.mean(), "mean")
    elif s == "median":
        check(val, np.median(obs), "median")
    else:
        u, c = np.unique(obs, return_counts=True)
        check(val, u[np.argmax(c)], "mode (наименьшее при равенстве)")
    filled = np.where(np.isnan(col), val, col)
    return problem(
        f"Столбец train: ${fmt_col(col)}$. Чем заполнит пропуски `SimpleImputer(strategy=\"{s}\")` ({STRATS[s]})? И какое станет стандартное отклонение столбца (ddof = 0) после заполнения?" + ACC,
        [num("значение", val), num("std после", filled.std())],
        "Статистика считается только по наблюдённым значениям. При равенстве частот most_frequent берёт наименьшее.",
        [f"Наблюдённые значения: ${texvec(np.sort(obs))}$.",
         f"{STRATS[s].capitalize()} $= {tex(val)}$.",
         f"После заполнения $\\sigma \\approx {tex(filled.std())}$ (до: ${tex(obs.std())}$ по наблюдённым) — заполнение константой сжимает разброс."],
        "missing")


def gen_ct_width(rng):
    n_num = int(rng.integers(2, 7))
    n_miss = int(rng.integers(0, n_num + 1))
    cards = [int(v) for v in rng.integers(2, 9, int(rng.integers(1, 4)))]
    drop = bool(rng.random() < 0.4)
    N = 40
    Xn = rng.normal(size=(N, n_num))
    for j in range(n_miss):
        Xn[j, j] = np.nan
    Xc = np.column_stack([np.arange(N) % k for k in cards])
    X = np.column_stack([Xn, Xc]).astype(object)
    ct = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), list(range(n_num))),
        ("cat", OneHotEncoder(drop="first" if drop else None), list(range(n_num, n_num + len(cards)))),
    ])
    width = ct.fit_transform(X).shape[1]
    check(width, n_num + n_miss + sum(k - drop for k in cards), "ширина")
    return problem(
        f"В train ${n_num}$ числовых признаков, пропуски есть в ${n_miss}$ из них. Категориальные признаки с числом категорий ${', '.join(map(str, cards))}$. "
        f"`ColumnTransformer`: числа → `SimpleImputer(strategy=\"median\", add_indicator=True)` + `StandardScaler`; категории → `OneHotEncoder({'drop=\"first\"' if drop else ''})`. Сколько столбцов на выходе?",
        [num("столбцов", width, INT)],
        "add_indicator добавляет по столбцу-флагу только для признаков, где в train были пропуски. One-hot даёт k столбцов (k − 1 с drop='first').",
        [f"Числовые: ${n_num}$ + индикаторы ${n_miss}$.",
         f"One-hot: ${' + '.join(str(k - drop) for k in cards)} = {sum(k - drop for k in cards)}$.",
         f"Итого ${width}$."],
        "missing")


def gen_psi(rng):
    B = int(rng.choice([3, 4, 5]))
    p = rng.dirichlet(np.full(B, 4.0))
    p = np.round(p, 2); p[-1] = round(1 - p[:-1].sum(), 2)
    q = rng.dirichlet(np.full(B, 4.0) + 30 * p * rng.choice([0.3, 1, 3]))
    q = np.round(q, 2); q[-1] = round(1 - q[:-1].sum(), 2)
    if (p <= 0.01).any() or (q <= 0.01).any():
        return None
    val = float(np.sum((q - p) * np.log(q / p)))
    check(val, rel_entr(q, p).sum() + rel_entr(p, q).sum(), "PSI = KL(q‖p) + KL(p‖q)")
    verdict = 0 if val < 0.1 else 1 if val < 0.25 else 2
    return problem(
        f"Доли признака по ${B}$ бинам на обучении: $p = {texvec(p)}$, в проде за неделю: $q = {texvec(q)}$. Посчитай $\\text{{PSI}} = \\sum (q_i - p_i)\\ln(q_i/p_i)$ и оцени по эмпирическим порогам (0,1 и 0,25).",
        [num("PSI", val), choice(["< 0,1: стабильно", "0,1–0,25: умеренный сдвиг, присмотреться", "> 0,25: сильный сдвиг, разбираться"], verdict, f"PSI ≈ {val:.3f}".replace(".", ","))],
        "Каждое слагаемое неотрицательно: знаки (q − p) и ln(q/p) совпадают.",
        ["Слагаемые: $" + ",\\ ".join(tex((qi - pi) * np.log(qi / pi)) for pi, qi in zip(p, q)) + "$.",
         f"Сумма $\\approx {tex(val)}$."],
        "monitoring")


def gen_ks(rng):
    na, nb = int(rng.integers(4, 7)), int(rng.integers(4, 7))
    shift = int(rng.integers(0, 4))
    a = np.sort(rng.integers(0, 10, na)).astype(float)
    b = np.sort(rng.integers(0 + shift, 10 + shift, nb)).astype(float)
    grid = np.union1d(a, b)
    Fa = np.array([np.mean(a <= v) for v in grid]); Fb = np.array([np.mean(b <= v) for v in grid])
    k = int(np.argmax(np.abs(Fa - Fb)))
    D = float(np.abs(Fa - Fb).max())
    check(D, ks_2samp(a, b, method="asymp").statistic, "KS vs scipy")
    return problem(
        f"Эталонная выборка признака: $A = {texvec(a)}$, текущая: $B = {texvec(b)}$. Найди статистику Колмогорова–Смирнова $D = \\max_x |F_A(x) - F_B(x)|$ (эмпирические функции распределения)." + ACC,
        [num("D", D)],
        "Проверь все точки, где меняется хотя бы одна ECDF: это значения из A ∪ B; F(x) — доля элементов ≤ x.",
        [f"Точки: ${texvec(grid)}$.",
         f"$F_A = {texvec(Fa)}$, $F_B = {texvec(Fb)}$.",
         f"Максимум $|F_A - F_B| = {tex(D)}$ в $x = {tex(grid[k])}$."],
        "monitoring")


def gen_mean_shift(rng):
    """Как среднее заполнение искажает корреляцию: доля пропусков и сжатие дисперсии."""
    n = int(rng.choice([100, 200, 400, 500, 1000]))
    frac = float(rng.choice([0.1, 0.2, 0.25, 0.3, 0.4, 0.5]))
    var = float(rng.choice([4, 9, 16, 25, 36]))
    m = int(round(n * frac))
    new_var = var * (n - m) / n          # при MCAR: дисперсия наблюдённых ≈ var, заполненные дают 0
    x = rng.normal(0, np.sqrt(var), n)
    x = (x - x.mean()) / x.std() * np.sqrt(var)
    x[:m] = np.nan
    obs = x[m:]
    obs = (obs - obs.mean()) / obs.std() * np.sqrt(var)
    filled = np.concatenate([np.zeros(m), obs])
    check(filled.var(), new_var, "сжатие дисперсии")
    return problem(
        f"Признак с дисперсией ${tex(var)}$ (по наблюдённым значениям, ddof = 0), пропущено ${m}$ из ${n}$ значений случайно (MCAR). Пропуски заполнили средним наблюдённых. Какой станет дисперсия столбца? Во сколько раз она уменьшилась?" + ACC,
        [num("дисперсия", new_var), num("во сколько раз", var / new_var)],
        "Заполненные точки стоят ровно в среднем — их отклонения нулевые. Среднее столбца не меняется.",
        [f"Сумма квадратов отклонений: $(n - m)\\sigma^2 = {n - m}\\cdot{tex(var)}$ — заполненные добавляют 0.",
         f"Новая дисперсия: ${tex(var)}\\cdot\\frac{{{n - m}}}{{{n}}} = {tex(new_var)}$ — в ${tex(var / new_var)}$ раза меньше."],
        "missing")


CONCEPTS_B7 = [
    ("Пропуски в признаке «доход» чаще у безработных (у которых доход низкий). Какой это механизм и что делать?",
     ["MNAR: сам факт пропуска несёт информацию — заполнить и добавить индикатор пропуска", "MCAR: можно просто удалить строки", "MAR по таргету: заполнять таргетом", "Пропуски не важны для деревьев"],
     0, "Пропуск зависит от неизвестного значения (MNAR). Индикатор позволяет модели использовать этот сигнал; удаление строк сместит выборку.", "missing"),
    ("Почему статистику SimpleImputer считают только на train?",
     ["Иначе информация из val/test утечёт в обучение — это утечка, как со скейлером", "Так быстрее", "На test нет пропусков", "Это не важно для медианы"],
     0, "Импьютер — часть модели: fit на train внутри Pipeline/CV, transform на остальном.", "missing"),
    ("Чем медиана лучше среднего для заполнения?",
     ["Устойчива к выбросам: один огромный доход не сдвинет значение заполнения", "Всегда даёт лучший ROC-AUC", "Сохраняет дисперсию", "Работает с категориями"],
     0, "Среднее тянется за хвостом. Но обе стратегии сжимают дисперсию и ослабляют связи.", "missing"),
    ("Что делает OneHotEncoder(handle_unknown=\"ignore\") с новой категорией в проде?",
     ["Кодирует её нулями во всех one-hot столбцах этого признака", "Бросает ошибку", "Относит к самой частой категории", "Удаляет строку"],
     0, "Нулевой вектор = «ни одна из известных». Без ignore — исключение на первом же новом значении.", "missing"),
    ("HistGradientBoosting и LightGBM принимают NaN. Нужен ли им SimpleImputer?",
     ["Обычно нет: при обучении они сами выбирают, в какую ветку отправлять пропуски", "Да, иначе ошибка", "Да, иначе деревья переобучаются", "Нет, они удаляют строки с NaN"],
     0, "Нативная обработка часто лучше заполнения: пропуск идёт туда, где это снижает лосс.", "missing"),
    ("Как сохранить sklearn-пайплайн для сервиса?",
     ["joblib.dump весь Pipeline (с предобработкой) + версии библиотек; загружать той же версией sklearn", "Сохранить только коэффициенты модели", "pickle только классификатора, скейлер переписать в сервисе", "Экспортировать в CSV"],
     0, "Предобработка — часть модели. Pickle между версиями sklearn не гарантированно совместим — фиксируй версии.", "serving"),
    ("Где в FastAPI-сервисе загружать модель?",
     ["Один раз при старте (lifespan) и держать в памяти", "В каждом запросе /predict", "В отдельном потоке каждые 5 секунд", "В браузере клиента"],
     0, "Загрузка в каждом запросе — секунды задержки и лишний I/O.", "serving"),
    ("Зачем pydantic-схема с extra=\"forbid\" на входе /predict?",
     ["Опечатка в имени поля даст 422, а не тихий NaN и мусорный прогноз", "Чтобы ускорить модель", "Для сжатия JSON", "Это требование uvicorn"],
     0, "Без forbid «tenure_month» игнорируется, а поле tenure_months становится пропуском — сервис уверенно врёт.", "serving"),
    ("Зачем отдавать model_version в каждом ответе?",
     ["Чтобы связать прогноз с конкретной моделью при разборе инцидентов и A/B", "Для красоты", "Этого требует HTTP", "Чтобы клиент выбрал модель"],
     0, "Без версии в логах не понять, какая модель выдала странный прогноз.", "serving"),
    ("Дрейф данных (data drift) — это…",
     ["Изменение распределения входных признаков P(X) по сравнению с обучением", "Падение качества из-за бага в коде", "Изменение гиперпараметров", "Рост числа запросов"],
     0, "Concept drift — изменение P(y | X): те же признаки теперь означают другое.", "monitoring"),
    ("Метки (y) приходят через 3 месяца. Что мониторить сразу после выкатки?",
     ["Дрейф признаков (PSI/KS), распределение прогнозов, долю пропусков, задержку и ошибки", "Только ROC-AUC", "Ничего, ждать меток", "Только нагрузку CPU"],
     0, "Пока нет меток, прокси-сигналы — входы и выходы модели; качество — когда приедут метки.", "monitoring"),
    ("PSI = 0,4 по признаку «возраст». Первый шаг?",
     ["Проверить, не сломался ли источник данных (единицы, парсинг, пропуски), и только потом думать о переобучении", "Сразу переобучить модель", "Удалить признак", "Ничего — PSI ничего не значит"],
     0, "Огромный сдвиг чаще всего — баг пайплайна (годы vs месяцы), а не реальный мир.", "monitoring"),
    ("KS-тест на 1 000 000 строк даёт p-value < 1e-10 при крошечном сдвиге. Вывод?",
     ["На больших выборках значим любой сдвиг — смотри на величину (D, PSI) и влияние на метрику, а не на p-value", "Срочно переобучать", "Тест сломан", "Данные поддельные"],
     0, "Статистическая значимость ≠ практическая важность.", "monitoring"),
    ("Зачем лог каждого запроса (вход, прогноз, версия, задержка)?",
     ["Это данные для мониторинга дрейфа, отладки и будущего переобучения", "Только для оплаты", "Чтобы сервис работал быстрее", "Его требует pydantic"],
     0, "Без логов не посчитать PSI на проде и не воспроизвести ошибку. Персональные данные — по правилам компании.", "monitoring"),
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
        return problem(q, [choice(shuffled, new_correct, explain)], "Подумай, что модель увидит в проде и что из этого можно узнать без меток.", [explain], chapter)

    return gen


TYPES_B7 = {
    "impute-calc": (gen_impute, 60),
    "impute-variance": (gen_mean_shift, 40),
    "ct-width": (gen_ct_width, 50),
    "psi-calc": (gen_psi, 60),
    "ks-calc": (gen_ks, 60),
    "concept-b7": (concepts_gen(CONCEPTS_B7), len(CONCEPTS_B7)),
}
