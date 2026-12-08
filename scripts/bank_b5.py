"""Задачи блока 5 (kNN, SVM, кластеризация, PCA, кодирование). Ответы перепроверяются sklearn/numpy."""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from bank_common import check, choice, num, problem, tex, texvec, tp

ACC = " Ответ — с точностью до $0{,}001$."
INT = 0.01


def pt(p):
    return f"({tex(p[0])};\\ {tex(p[1])})"


def gen_knn_vote(rng):
    n = int(rng.integers(6, 9))
    X = rng.integers(-4, 5, (n, 2)).astype(float)
    if len({tuple(r) for r in X.tolist()}) < n:
        return None
    y = rng.integers(0, 2, n)
    q = rng.integers(-3, 4, 2).astype(float)
    k = int(rng.choice([1, 3, 5]))
    d = np.sqrt(((X - q) ** 2).sum(1))
    ds = np.sort(d)
    if ds[k - 1] == ds[k] or ds[0] == 0:          # неоднозначный k-й сосед
        return None
    nb = np.argsort(d)[:k]
    votes = int(y[nb].sum())
    pred = int(votes * 2 > k)
    check(pred, int(KNeighborsClassifier(k).fit(X, y).predict([q])[0]), "kNN vs sklearn")
    rows = ", ".join(f"${pt(X[i])}$ — класс {y[i]}" for i in range(n))
    return problem(
        f"Обучающие точки: {rows}. Какой класс предскажет kNN ($k = {k}$, евклидово расстояние) для точки ${pt(q)}$? И сколько среди её {k} соседей точек класса 1?",
        [num("класс", pred, INT), num("соседей класса 1", votes, INT)],
        "Посчитай расстояния (можно квадраты — порядок тот же), возьми k ближайших, голосуй большинством.",
        [f"Квадраты расстояний: {', '.join(f'${tex(v * v, 2)}$' for v in d)}.",
         f"{k} ближайших — точки №{', '.join(str(i + 1) for i in nb)}; из них класса 1: ${votes}$.",
         f"Большинство — класс ${pred}$."],
        "knn")


def gen_knn_metric(rng):
    a = rng.integers(-5, 6, 2)
    b = rng.integers(-5, 6, 2)
    if (a == b).all():
        return None
    l1 = float(np.abs(a - b).sum())
    l2 = float(np.sqrt(((a - b) ** 2).sum()))
    check(l2, float(np.linalg.norm(a - b)), "L2")
    return problem(
        f"Найди манхэттенское ($L_1$) и евклидово ($L_2$) расстояния между точками ${pt(a)}$ и ${pt(b)}$." + ACC,
        [num("L1", l1), num("L2", l2)],
        "L1 — сумма модулей разностей координат, L2 — корень из суммы квадратов.",
        [f"Разности: ${tex(abs(a[0] - b[0]))}$ и ${tex(abs(a[1] - b[1]))}$.",
         f"$L_1 = {tex(l1)}$, $L_2 = \\sqrt{{{tex((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)}}} \\approx {tex(l2)}$.",
         "Всегда $L_2 \\le L_1$. В kNN метрика меняет форму «окрестности»: круг для L2, ромб для L1."],
        "knn")


def gen_svm_margin(rng):
    w = rng.integers(-3, 4, 2).astype(float)
    if not w.any():
        return None
    b = float(rng.integers(-3, 4))
    x = rng.integers(-2, 3, 2).astype(float)
    y = int(rng.choice([-1, 1]))
    f = float(w @ x + b)
    width = 2 / np.linalg.norm(w)
    h = max(0.0, 1 - y * f)
    check(h, float(np.maximum(0, 1 - y * f)), "hinge")
    return problem(
        f"Линейная SVM: $w = {texvec(w)}$, $b = {tex(b)}$. Найди ширину полосы (зазора) $2/\\|w\\|$ и hinge loss точки ${pt(x)}$ с меткой $y = {y}$." + ACC,
        [num("ширина", width), num("hinge", h)],
        "f(x) = w·x + b; hinge = max(0, 1 − y·f(x)); полоса — между прямыми f = ±1.",
        [f"$\\|w\\| = \\sqrt{{{tex(w @ w)}}}$, ширина $= {tex(width)}$.",
         f"$f(x) = {tex(f)}$, $y f(x) = {tex(y * f)}$.",
         f"hinge $= \\max(0,\\ 1 - {tp(y * f)}) = {tex(h)}$" + (" — точка за своей границей полосы, штрафа нет." if h == 0 else " — точка внутри полосы или на чужой стороне.")],
        "svm")


def gen_kmeans_step(rng):
    n = int(rng.integers(6, 9))
    X = rng.integers(0, 10, (n, 2)).astype(float)
    C = rng.integers(0, 10, (2, 2)).astype(float)
    if (C[0] == C[1]).all():
        return None
    d = ((X[:, None, :] - C[None]) ** 2).sum(2)
    if (d[:, 0] == d[:, 1]).any():
        return None
    lab = d.argmin(1)
    if len(set(lab.tolist())) < 2:
        return None
    newC = np.array([X[lab == j].mean(0) for j in range(2)])
    inert = float(((X - newC[lab]) ** 2).sum())
    km = KMeans(2, init=C, n_init=1, max_iter=1, algorithm="lloyd").fit(X)
    check(newC, km.cluster_centers_, "центры после одного шага")
    pts = ", ".join(f"${pt(p)}$" for p in X)
    return problem(
        f"Точки: {pts}. Центры: $c_1 = {pt(C[0])}$, $c_2 = {pt(C[1])}$. Сделай один шаг k-means (назначение → пересчёт центров). Найди новые центры и инерцию (сумму квадратов расстояний до **новых** центров при этом назначении)." + ACC,
        [num("c₁, x", newC[0, 0]), num("c₁, y", newC[0, 1]), num("c₂, x", newC[1, 0]), num("c₂, y", newC[1, 1]), num("инерция", inert)],
        "Каждую точку — к ближайшему центру; новый центр — среднее своих точек.",
        [f"К $c_1$ отходят точки №{', '.join(str(i + 1) for i in np.where(lab == 0)[0])}, к $c_2$ — №{', '.join(str(i + 1) for i in np.where(lab == 1)[0])}.",
         f"Новые центры: ${pt(newC[0])}$ и ${pt(newC[1])}$.",
         f"Инерция $= {tex(inert)}$. Следующее назначение может сменить кластеры — шаги повторяют до стабилизации."],
        "clustering")


KINDS = ["core (ядро)", "border (граница)", "noise (шум)"]


def gen_dbscan(rng):
    n = int(rng.integers(7, 11))
    x = np.sort(rng.choice(np.arange(0, 20), n, replace=False)).astype(float)
    eps = float(rng.choice([1, 1.5, 2, 2.5, 3]))
    ms = int(rng.choice([2, 3, 4]))
    i = int(rng.integers(0, n))
    cnt = np.array([(np.abs(x - v) <= eps).sum() for v in x])
    core = cnt >= ms
    if core[i]:
        kind = 0
    elif any(core[j] and abs(x[j] - x[i]) <= eps for j in range(n)):
        kind = 1
    else:
        kind = 2
    d = DBSCAN(eps=eps, min_samples=ms).fit(x[:, None])
    sk_core = np.zeros(n, bool)
    sk_core[d.core_sample_indices_] = True
    sk_kind = 0 if sk_core[i] else (1 if d.labels_[i] >= 0 else 2)
    check(kind, sk_kind, "тип точки DBSCAN")
    nclu = int(d.labels_.max() + 1)
    return problem(
        f"Точки на прямой: ${', '.join(tex(v) for v in x)}$. DBSCAN с $\\varepsilon = {tex(eps)}$, `min_samples` $= {ms}$ (сама точка считается). Каков тип точки ${tex(x[i])}$? Сколько всего кластеров?",
        [choice(KINDS, kind, "core — в ε-окрестности ≥ min_samples точек; border — не core, но рядом с core; noise — остальные."), num("кластеров", nclu, INT)],
        "Для каждой точки посчитай, сколько точек (включая её) на расстоянии ≤ ε.",
        [f"Размеры окрестностей: {', '.join(f'${c}$' for c in cnt)}.",
         f"Точка ${tex(x[i])}$: окрестность ${cnt[i]}$ → {KINDS[kind]}.",
         f"Кластеры — связные группы ядер (вместе с граничными точками): ${nclu}$."],
        "clustering")


def gen_pca_eig(rng):
    a = float(rng.integers(1, 10))
    c = float(rng.integers(1, 10))
    b = float(rng.integers(-4, 5))
    if a * c - b * b <= 0:
        return None
    m = (a + c) / 2
    r = np.sqrt(((a - c) / 2) ** 2 + b * b)
    l1, l2 = m + r, m - r
    ev = np.linalg.eigvalsh([[a, b], [b, c]])
    check([l2, l1], ev.tolist(), "eigvalsh")
    ratio = l1 / (l1 + l2)
    return problem(
        f"Ковариационная матрица двух признаков $\\Sigma = \\begin{{pmatrix}}{tex(a)} & {tex(b)}\\\\ {tex(b)} & {tex(c)}\\end{{pmatrix}}$. Найди собственные значения $\\lambda_1 \\ge \\lambda_2$ и долю дисперсии, объяснённую первой главной компонентой." + ACC,
        [num("λ₁", l1), num("λ₂", l2), num("доля PC1", ratio)],
        "λ = (a + c)/2 ± √(((a − c)/2)² + b²); доля = λ₁ / (λ₁ + λ₂), а λ₁ + λ₂ = след матрицы.",
        [f"$\\frac{{a + c}}2 = {tex(m)}$, $\\sqrt{{({tex((a - c) / 2)})^2 + {tp(b)}^2}} = {tex(r)}$.",
         f"$\\lambda_1 = {tex(l1)}$, $\\lambda_2 = {tex(l2)}$; сумма $= {tex(a + c)}$ — общая дисперсия.",
         f"Доля PC1 $= {tex(ratio)}$."],
        "pca")


def gen_pca_k(rng):
    d = int(rng.integers(4, 8))
    lam = np.sort(rng.integers(1, 30, d).astype(float))[::-1]
    thr = float(rng.choice([0.8, 0.9, 0.95]))
    ratio = np.cumsum(lam) / lam.sum()
    k = int(np.searchsorted(ratio, thr - 1e-12) + 1)
    check(k, int(np.argmax(ratio >= thr - 1e-12) + 1), "k по накопленной доле")
    return problem(
        f"Собственные значения ковариационной матрицы: ${', '.join(tex(v) for v in lam)}$. Сколько главных компонент нужно оставить, чтобы объяснить не меньше ${tex(thr * 100)}\\%$ дисперсии? Какая доля объяснена при этом?" + ACC,
        [num("компонент", k, INT), num("доля", ratio[k - 1])],
        "Накопленная доля — сумма первых k значений, делённая на сумму всех.",
        [f"Сумма $= {tex(lam.sum())}$; накопленные доли: {', '.join(f'${tex(v, 3)}$' for v in ratio)}.",
         f"Первая доля ≥ ${tex(thr)}$ — на $k = {k}$.",
         f"В sklearn то же самое — `PCA(n_components={thr})`."],
        "pca")


def gen_target_enc(rng):
    n_c = int(rng.integers(1, 15))
    pos = int(rng.integers(0, n_c + 1))
    N = int(rng.integers(40, 200))
    P = int(rng.integers(int(0.1 * N), int(0.6 * N)))
    if P < pos or N - n_c < P - pos:
        return None
    m = float(rng.choice([1, 2, 5, 10, 20]))
    prior = P / N
    enc = (pos + m * prior) / (n_c + m)
    cats = np.array(["x"] * n_c + ["o"] * (N - n_c))
    y = np.array([1] * pos + [0] * (n_c - pos) + [1] * (P - pos) + [0] * (N - n_c - (P - pos)))
    sk = TargetEncoder(smooth=m, target_type="binary").fit(cats[:, None], y).transform([["x"]])[0, 0]
    check(enc, sk, "TargetEncoder")
    naive = pos / n_c
    return problem(
        f"В датасете ${N}$ строк, из них ${P}$ с $y = 1$. Категория «x» встречается ${n_c}$ раз, из них ${pos}$ с $y = 1$. Найди target encoding категории «x» без сглаживания и со сглаживанием $m = {tex(m)}$: $\\frac{{\\sum y + m\\cdot\\text{{prior}}}}{{n + m}}$." + ACC,
        [num("без сглаживания", naive), num("со сглаживанием", enc)],
        "prior — общая доля единиц; сглаживание тянет среднее редкой категории к prior.",
        [f"Без сглаживания: ${pos}/{n_c} \\approx {tex(naive)}$.",
         f"prior $= {P}/{N} \\approx {tex(prior)}$.",
         f"$\\frac{{{pos} + {tex(m)}\\cdot{tex(prior)}}}{{{n_c} + {tex(m)}}} \\approx {tex(enc)}$" + (" — у редкой категории сглаживание сильно сдвигает значение." if n_c < m else ".")],
        "encoding")


def gen_onehot(rng):
    k = int(rng.integers(2, 5))
    card = [int(v) for v in rng.integers(2, 9, k)]
    drop = bool(rng.integers(0, 2))
    ncol = sum(card) - (k if drop else 0)
    X = np.array([[f"v{(i + j) % c}" for j, c in enumerate(card)] for i in range(max(card))])
    enc = OneHotEncoder(drop="first" if drop else None).fit(X)
    check(ncol, enc.transform(X).shape[1], "OneHotEncoder")
    return problem(
        f"`OneHotEncoder({'drop=\"first\"' if drop else ''})` применили к {k} категориальным признакам с числом уникальных значений ${', '.join(map(str, card))}$. Сколько столбцов получится?",
        [num("столбцов", ncol, INT)],
        "Каждый признак с c значениями даёт c столбцов; drop='first' убирает по одному в каждом признаке.",
        [f"${' + '.join(map(str, card))} = {sum(card)}$" + (f", минус ${k}$ (по одному на признак) $= {ncol}$." if drop else "."),
         "drop='first' нужен линейным моделям без регуляризации (иначе столбцы линейно зависимы со свободным членом); деревьям и регуляризованным моделям он обычно не нужен."],
        "encoding")


CONCEPTS_B5 = [
    ("Что происходит с kNN при k = 1?",
     ["Train-ошибка 0, граница рваная — высокая дисперсия", "Сильное смещение, гладкая граница", "Модель предсказывает самый частый класс", "Ничего особенного"], 0,
     "Каждая точка train — сама себе ближайший сосед. С ростом k граница сглаживается, при k = n — константа.", "knn"),
    ("Почему kNN обязательно нужен StandardScaler?",
     ["Расстояние доминирует признак с самым большим масштабом", "Без него kNN не обучится", "Чтобы ускорить сортировку", "Не нужен"], 0,
     "Доход в рублях и возраст в годах: расстояние почти полностью определит доход.", "knn"),
    ("Проклятие размерности для kNN — это…",
     ["В высокой размерности расстояния до ближайшей и дальней точки почти одинаковы — «соседи» перестают быть близкими", "kNN нельзя запустить больше чем на 3 признаках", "Слишком много соседей", "Переполнение памяти"], 0,
     "Отношение (d_max − d_min)/d_min стремится к нулю с ростом размерности для случайных данных.", "knn"),
    ("Что такое опорные векторы?",
     ["Точки на границе полосы или внутри неё (α > 0) — только они определяют решение", "Все точки train", "Центры классов", "Точки, далёкие от границы"], 0,
     "Удали любую точку с α = 0 — гиперплоскость не изменится.", "svm"),
    ("Что делает C в SVM?",
     ["Большой C — сильный штраф за нарушения, узкая полоса (жёсткий зазор); малый — широкая полоса, больше нарушений", "C — число опорных векторов", "C — ширина ядра", "Большой C — сильнее регуляризация"], 0,
     "C — обратная сила регуляризации, как в LogisticRegression.", "svm"),
    ("Зачем SVM ядро?",
     ["Неявно переводит данные в пространство, где классы разделимы гиперплоскостью; считаются только скалярные произведения K(x, x')", "Чтобы ускорить линейную SVM", "Чтобы получить вероятности", "Для отбора признаков"], 0,
     "Kernel trick: RBF-ядро соответствует бесконечномерному пространству признаков.", "svm"),
    ("k-means: что минимизирует алгоритм?",
     ["Инерцию — сумму квадратов расстояний точек до их центров", "Число кластеров", "Расстояние между центрами", "Число итераций"], 0,
     "Оба шага (назначение и пересчёт) не увеличивают инерцию, поэтому алгоритм сходится — но к локальному минимуму.", "clustering"),
    ("Почему k-means запускают несколько раз (n_init) и с k-means++?",
     ["Результат зависит от начальных центров — локальные минимумы", "Чтобы подобрать k", "Каждый запуск даёт новые точки", "Для вероятностей"], 0,
     "k-means++ разносит начальные центры, n_init выбирает лучший запуск по инерции.", "clustering"),
    ("Когда DBSCAN лучше k-means?",
     ["Кластеры произвольной формы, есть шум и выбросы, число кластеров неизвестно", "Кластеры шарообразные и одного размера", "Нужен ровно k кластеров", "Данные очень высокоразмерные"], 0,
     "k-means режет «полумесяцы» прямой; DBSCAN идёт по плотности и помечает выбросы как шум (-1).", "clustering"),
    ("Как выбрать k для k-means?",
     ["Метод «локтя» по инерции и силуэт; плюс здравый смысл задачи", "По минимуму инерции — чем больше k, тем лучше", "k всегда равно числу признаков", "Через accuracy"], 0,
     "Инерция монотонно падает с ростом k (при k = n она 0), поэтому смотрят на излом или силуэт.", "clustering"),
    ("Что такое главные компоненты?",
     ["Собственные векторы ковариационной матрицы; PC1 — направление максимальной дисперсии", "Самые важные исходные признаки", "Центры кластеров", "Столбцы с наибольшим средним"], 0,
     "Собственное значение — дисперсия данных вдоль своей компоненты.", "pca"),
    ("Почему перед PCA признаки обычно стандартизуют?",
     ["Иначе PC1 почти совпадёт с признаком с наибольшим масштабом", "PCA не работает без нулевого среднего", "Чтобы получить целые числа", "Не нужно"], 0,
     "Центрирование PCA делает сам; масштаб — нет. Дисперсия в рублях ≫ дисперсии в годах.", "pca"),
    ("Target encoding редкой категории без сглаживания, посчитанный на всём train. Что будет?",
     ["Утечка: у категории из одной строки encoding = её собственный таргет — идеальный train, провал на val", "Ничего страшного", "Ошибка sklearn", "Признак станет константой"], 0,
     "Лечение: сглаживание к prior и out-of-fold (TargetEncoder.fit_transform делает это сам).", "encoding"),
    ("One-hot для признака с 50 000 уникальных значений (id города). Что не так?",
     ["Огромная разреженная матрица, редкие категории почти без данных — лучше target/частотное кодирование или эмбеддинги", "Всё нормально", "OneHotEncoder не поддерживает строки", "Будет 1 столбец"], 0,
     "Высокая кардинальность — классический случай для target encoding (с OOF) или CatBoost.", "encoding"),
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
        return problem(q, [choice(shuffled, new_correct, explain)], "Вспомни, на чём основан алгоритм: расстояния, зазор, плотность, дисперсия или статистика таргета.", [explain], chapter)

    return gen


TYPES_B5 = {
    "knn-vote": (gen_knn_vote, 60),
    "knn-metric": (gen_knn_metric, 40),
    "svm-margin": (gen_svm_margin, 60),
    "kmeans-step": (gen_kmeans_step, 60),
    "dbscan-kind": (gen_dbscan, 60),
    "pca-eig": (gen_pca_eig, 60),
    "pca-k": (gen_pca_k, 40),
    "target-enc": (gen_target_enc, 60),
    "onehot-cols": (gen_onehot, 30),
    "concept-b5": (concepts_gen(CONCEPTS_B5), len(CONCEPTS_B5)),
}
