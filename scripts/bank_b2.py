"""Задачи блока 2 (метрики). Каждый ответ считается вручную и перепроверяется sklearn / Fraction / перебором."""
from fractions import Fraction

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score, mean_absolute_error,
                             mean_absolute_percentage_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

from bank_common import check, choice, num, problem, tex, texvec, tp

ACC = " Ответ — с точностью до $0{,}001$."


def fr(a, b):
    return Fraction(int(a), int(b)) if b else Fraction(0)


def labels_from_counts(tp_, fp, fn, tn):
    """Восстанавливаем y и ŷ по матрице ошибок — чтобы перепроверить формулы через sklearn."""
    y = [1] * tp_ + [0] * fp + [1] * fn + [0] * tn
    yp = [1] * tp_ + [1] * fp + [0] * fn + [0] * tn
    return np.array(y), np.array(yp)


def conf_tex(tp_, fp, fn, tn):
    return (f"$\\mathrm{{TP}} = {tp_}$, $\\mathrm{{FP}} = {fp}$, $\\mathrm{{FN}} = {fn}$, $\\mathrm{{TN}} = {tn}$")


CONF_CTX = [
    "Антиспам-фильтр проверил письма (положительный класс — спам).",
    "Модель ищет мошеннические транзакции (положительный класс — фрод).",
    "Скрининговая модель ищет болезнь (положительный класс — болен).",
    "Модель предсказывает отток клиентов (положительный класс — уйдёт).",
    "Детектор брака на конвейере (положительный класс — брак).",
]


def gen_conf_metrics(rng):
    tp_ = int(rng.integers(3, 60))
    fp = int(rng.integers(1, 40))
    fn = int(rng.integers(1, 40))
    tn = int(rng.integers(20, 300))
    ctx = CONF_CTX[int(rng.integers(0, len(CONF_CTX)))]
    P, R = fr(tp_, tp_ + fp), fr(tp_, tp_ + fn)
    F1 = 2 * P * R / (P + R)
    A = fr(tp_ + tn, tp_ + fp + fn + tn)
    y, yp = labels_from_counts(tp_, fp, fn, tn)
    check(float(P), precision_score(y, yp), "precision")
    check(float(R), recall_score(y, yp), "recall")
    check(float(F1), f1_score(y, yp), "F1")
    check(float(A), accuracy_score(y, yp), "accuracy")
    check(float(F1), float(fr(2 * tp_, 2 * tp_ + fp + fn)), "F1 через счётчики")
    return problem(
        f"{ctx} Матрица ошибок: {conf_tex(tp_, fp, fn, tn)}. Найди accuracy, precision, recall и F1." + ACC,
        [num("accuracy", A), num("precision", P), num("recall", R), num("F1", F1)],
        "Precision — доля верных среди предсказанных положительными (TP + FP), recall — доля найденных среди реально положительных (TP + FN). F1 — гармоническое среднее.",
        [f"accuracy $= \\frac{{TP + TN}}{{n}} = \\frac{{{tp_ + tn}}}{{{tp_ + fp + fn + tn}}} \\approx {tex(A)}$.",
         f"precision $= \\frac{{TP}}{{TP + FP}} = \\frac{{{tp_}}}{{{tp_ + fp}}} \\approx {tex(P)}$.",
         f"recall $= \\frac{{TP}}{{TP + FN}} = \\frac{{{tp_}}}{{{tp_ + fn}}} \\approx {tex(R)}$.",
         f"$F_1 = \\frac{{2PR}}{{P + R}} = \\frac{{2\\,TP}}{{2\\,TP + FP + FN}} = \\frac{{{2 * tp_}}}{{{2 * tp_ + fp + fn}}} \\approx {tex(F1)}$.",
         "TN не входит ни в precision, ни в recall — поэтому при огромном числе «нормальных» объектов accuracy высокая, а эти метрики честнее."],
        "confusion")


def gen_fbeta(rng):
    tp_ = int(rng.integers(5, 50))
    fp = int(rng.integers(1, 40))
    fn = int(rng.integers(1, 40))
    tn = int(rng.integers(20, 200))
    beta = float(rng.choice([0.5, 2.0]))
    P, R = fr(tp_, tp_ + fp), fr(tp_, tp_ + fn)
    b2 = Fraction(str(beta)) ** 2
    F = (1 + b2) * P * R / (b2 * P + R)
    y, yp = labels_from_counts(tp_, fp, fn, tn)
    check(float(F), fbeta_score(y, yp, beta=beta), "Fβ")
    what = "recall важнее (β = 2: пропуск дороже ложной тревоги)" if beta == 2 else "precision важнее (β = 0,5: ложная тревога дороже пропуска)"
    return problem(
        f"Матрица ошибок: {conf_tex(tp_, fp, fn, tn)}. Найди $F_\\beta$ при $\\beta = {tex(beta)}$." + ACC,
        [num(f"F{'2' if beta == 2 else '0,5'}", F)],
        "Fβ = (1 + β²)·P·R / (β²·P + R). Сначала precision и recall.",
        [f"$P = \\frac{{{tp_}}}{{{tp_ + fp}}} \\approx {tex(P)}$, $R = \\frac{{{tp_}}}{{{tp_ + fn}}} \\approx {tex(R)}$, $\\beta^2 = {tex(b2)}$.",
         f"$F_\\beta = \\frac{{(1 + {tex(b2)})\\cdot {tex(P)}\\cdot {tex(R)}}}{{{tex(b2)}\\cdot {tex(P)} + {tex(R)}}} \\approx {tex(F)}$.",
         f"Смысл: {what}."],
        "confusion")


def rand_scores(rng, n, sep):
    """Скоры с двумя знаками, все разные; позитивы в среднем выше на sep."""
    for _ in range(100):
        y = (rng.random(n) < 0.45).astype(int)
        if y.sum() < 2 or y.sum() > n - 2:
            continue
        s = np.clip(np.round(0.35 + sep * y + rng.normal(0, 0.2, n), 2), 0.01, 0.99)
        if len(set(s)) == n:
            return y, s
    return None, None


def vec_txt(v, d=2):
    return "(" + ";\\ ".join(tex(x, d) for x in v) + ")"


def gen_scores_confusion(rng):
    n = int(rng.integers(8, 13))
    y, s = rand_scores(rng, n, 0.25)
    if y is None:
        return None
    t = float(rng.choice([0.3, 0.4, 0.5, 0.6, 0.7]))
    yp = (s >= t).astype(int)
    if yp.sum() in (0, n):  # вырожденный порог: все предсказания одинаковые
        return None
    tp_ = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum()); tn = int(((yp == 0) & (y == 0)).sum())
    tn2, fp2, fn2, tp2 = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    check([tp_, fp, fn, tn], [tp2, fp2, fn2, tn2], "матрица ошибок")
    pred = "; ".join(str(v) for v in yp)
    return problem(
        f"Истинные метки $y = {vec_txt(y, 0)}$, скоры модели $s = {vec_txt(s)}$. Класс 1 предсказываем при $s \\ge {tex(t)}$. Найди TP, FP, FN, TN.",
        [num("TP", tp_, 0.01), num("FP", fp, 0.01), num("FN", fn, 0.01), num("TN", tn, 0.01)],
        "Сначала преврати скоры в предсказания 0/1 по порогу, затем сравни с y попарно.",
        [f"Предсказания $\\hat y = ({pred})$ (единица там, где $s \\ge {tex(t)}$).",
         f"TP — $\\hat y = 1, y = 1$: {tp_}; FP — $\\hat y = 1, y = 0$: {fp}.",
         f"FN — $\\hat y = 0, y = 1$: {fn}; TN — $\\hat y = 0, y = 0$: {tn}.",
         "Порог выше → меньше FP, но больше FN. Где его ставить — решает цена ошибок, а не 0,5 по умолчанию."],
        "confusion")


def gen_roc_point(rng):
    n = int(rng.integers(8, 13))
    y, s = rand_scores(rng, n, 0.25)
    if y is None:
        return None
    t = float(rng.choice([0.3, 0.4, 0.5, 0.6]))
    yp = (s >= t).astype(int)
    if yp.sum() in (0, n):
        return None
    tp_ = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    P, N = int(y.sum()), int((1 - y).sum())
    tpr, fpr_ = fr(tp_, P), fr(fp, N)
    check(float(tpr), recall_score(y, yp), "TPR = recall")
    check(float(fpr_), 1 - recall_score(1 - y, 1 - yp), "FPR = 1 − specificity")
    return problem(
        f"$y = {vec_txt(y, 0)}$, $s = {vec_txt(s)}$. Найди координаты точки ROC-кривой при пороге $s \\ge {tex(t)}$: FPR и TPR." + ACC,
        [num("FPR", fpr_), num("TPR", tpr)],
        "TPR = TP / P (доля пойманных позитивов), FPR = FP / N (доля негативов, на которых сработали ложно).",
        [f"Позитивов $P = {P}$, негативов $N = {N}$.",
         f"При пороге ${tex(t)}$: $TP = {tp_}$, $FP = {fp}$.",
         f"$\\mathrm{{TPR}} = {tp_}/{P} \\approx {tex(tpr)}$, $\\mathrm{{FPR}} = {fp}/{N} \\approx {tex(fpr_)}$.",
         "Двигая порог от 1 к 0, точка идёт из (0, 0) в (1, 1) — это и есть ROC-кривая."],
        "roc")


def gen_auc_pairs(rng):
    npos = int(rng.integers(2, 5))
    nneg = int(rng.integers(2, 5))
    for _ in range(50):
        s = np.round(rng.uniform(0.05, 0.95, npos + nneg), 2)
        if len(set(s)) == npos + nneg:
            break
    else:
        return None
    y = np.array([1] * npos + [0] * nneg)
    perm = rng.permutation(npos + nneg)
    y, s = y[perm], s[perm]
    pos, neg = s[y == 1], s[y == 0]
    wins = sum(int(p > q) for p in pos for q in neg)
    auc = fr(wins, npos * nneg)
    check(float(auc), roc_auc_score(y, s), "AUC пары vs sklearn")
    return problem(
        f"$y = {vec_txt(y, 0)}$, $s = {vec_txt(s)}$. Найди ROC-AUC через подсчёт пар «позитив — негатив»." + ACC,
        [num("AUC", auc)],
        "AUC = доля пар (позитив, негатив), в которых скор позитива выше. Всего пар P·N.",
        [f"Скоры позитивов: ${vec_txt(sorted(pos, reverse=True))}$, негативов: ${vec_txt(sorted(neg, reverse=True))}$.",
         f"Всего пар $P\\cdot N = {npos}\\cdot{nneg} = {npos * nneg}$; правильно упорядоченных — ${wins}$.",
         f"$\\mathrm{{AUC}} = {wins}/{npos * nneg} \\approx {tex(auc)}$.",
         "Это ровно площадь под ROC-кривой (статистика Манна–Уитни). Ничьи по скору считались бы за ½."],
        "roc")


def gen_prevalence_precision(rng):
    rec = float(rng.choice([0.7, 0.8, 0.9, 0.95]))
    fpr_ = float(rng.choice([0.01, 0.02, 0.05, 0.1]))
    pi = float(rng.choice([0.5, 0.2, 0.1, 0.05, 0.01]))
    prec = pi * rec / (pi * rec + (1 - pi) * fpr_)
    exact = Fraction(str(pi)) * Fraction(str(rec)) / (Fraction(str(pi)) * Fraction(str(rec)) + (1 - Fraction(str(pi))) * Fraction(str(fpr_)))
    check(prec, float(exact), "precision через долю позитивов")
    # третий способ — на «популяции» из 100 000 объектов
    Npop = 100000
    tp_, fp = pi * Npop * rec, (1 - pi) * Npop * fpr_
    check(prec, tp_ / (tp_ + fp), "precision на популяции")
    return problem(
        f"У классификатора TPR (recall) $= {tex(rec)}$ и FPR $= {tex(fpr_)}$ — точка на ROC не зависит от баланса классов. Какой будет precision, если доля положительного класса $\\pi = {tex(pi)}$?" + ACC,
        [num("precision", prec)],
        "Представь 100 000 объектов: сколько среди них позитивов, сколько из них поймано, сколько ложных срабатываний на негативах.",
        [f"Истинные срабатывания: $\\pi\\cdot\\mathrm{{TPR}} = {tex(pi)}\\cdot{tex(rec)} = {tex(pi * rec, 6)}$ (на объект).",
         f"Ложные: $(1-\\pi)\\cdot\\mathrm{{FPR}} = {tex(1 - pi)}\\cdot{tex(fpr_)} = {tex((1 - pi) * fpr_, 6)}$.",
         f"precision $= \\frac{{{tex(pi * rec, 6)}}}{{{tex(pi * rec, 6)} + {tex((1 - pi) * fpr_, 6)}}} \\approx {tex(prec)}$.",
         "Та же ROC-точка, а precision проседает при редком классе — поэтому при дисбалансе смотрят PR-кривую. Это Байес из Блока 0."],
        "roc")


def gen_threshold_cost(rng):
    n = int(rng.integers(8, 11))
    y, s = rand_scores(rng, n, 0.3)
    if y is None:
        return None
    cfp = int(rng.integers(1, 4))
    cfn = int(rng.choice([2, 5, 10]))
    cands = [0.3, 0.5, 0.7]
    costs = []
    for t in cands:
        yp = (s >= t).astype(int)
        fp = int(((yp == 1) & (y == 0)).sum()); fn = int(((yp == 0) & (y == 1)).sum())
        tn2, fp2, fn2, tp2 = confusion_matrix(y, yp, labels=[0, 1]).ravel()
        check([fp, fn], [fp2, fn2], "FP/FN")
        costs.append((cfp * fp + cfn * fn, fp, fn))
    best = min(c[0] for c in costs)
    if sum(1 for c in costs if c[0] == best) > 1:
        return None
    bi = [c[0] for c in costs].index(best)
    return problem(
        f"$y = {vec_txt(y, 0)}$, $s = {vec_txt(s)}$. Ложная тревога стоит ${cfp}$, пропуск позитива — ${cfn}$. Какой порог из $0{{,}}3$, $0{{,}}5$, $0{{,}}7$ даёт минимальную суммарную стоимость, и чему она равна?",
        [num("порог", cands[bi], 0.01), num("стоимость", best, 0.01)],
        "Для каждого порога посчитай FP и FN, затем cost = c_FP·FP + c_FN·FN.",
        [*(f"$t = {tex(t)}$: FP $= {fp}$, FN $= {fn}$, стоимость ${cfp}\\cdot{fp} + {cfn}\\cdot{fn} = {c}$." for t, (c, fp, fn) in zip(cands, costs)),
         f"Минимум — при $t = {tex(cands[bi])}$: ${best}$.",
         "Чем дороже пропуск относительно ложной тревоги, тем ниже выгодный порог."],
        "roc")


def gen_class_weights(rng):
    k = int(rng.choice([2, 3]))
    counts = sorted((int(rng.integers(5, 900)) for _ in range(k)), reverse=True)
    target = int(rng.integers(0, k))
    n = sum(counts)
    w = fr(n, k * counts[target])
    y = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
    cw = compute_class_weight("balanced", classes=np.arange(k), y=y)
    check(float(w), cw[target], "balanced vs sklearn")
    names = ["A", "B", "C"]
    dist = ", ".join(f"{names[i]} — {c}" for i, c in enumerate(counts))
    return problem(
        f"В обучающей выборке {k} класса: {dist}. Какой вес получит класс {names[target]} при `class_weight='balanced'`?" + ACC,
        [num(f"w_{names[target]}", w)],
        "sklearn: w_c = n / (k · n_c), где n — всего объектов, k — число классов.",
        [f"$n = {' + '.join(map(str, counts))} = {n}$, $k = {k}$, $n_{names[target]} = {counts[target]}$.",
         f"$w_{names[target]} = \\frac{{{n}}}{{{k}\\cdot{counts[target]}}} \\approx {tex(w)}$.",
         "Каждый класс в сумме получает одинаковый «вес» n/k: редкий класс — большой вес на объект. Это эквивалентно оверсэмплингу без копирования строк."],
        "imbalance")


def gen_dumb_accuracy(rng):
    n = int(rng.choice([800, 1000, 2000, 4000, 5000, 10000]))
    pos = int(round(n * float(rng.choice([0.005, 0.01, 0.02, 0.03, 0.05, 0.1]))))
    y = np.array([1] * pos + [0] * (n - pos))
    yp = np.zeros(n, dtype=int)
    acc = fr(n - pos, n)
    check(float(acc), accuracy_score(y, yp), "accuracy константы")
    check(0.0, recall_score(y, yp), "recall константы")
    return problem(
        f"В тестовой выборке ${n}$ транзакций, из них ${pos}$ мошеннические. «Модель» всегда отвечает «не фрод». Найди её accuracy и recall по классу «фрод».",
        [num("accuracy", acc), num("recall", 0, 1e-6)],
        "Константа угадывает всех негативов и не находит ни одного позитива.",
        [f"Верно классифицированы все ${n - pos}$ нормальных: accuracy $= {n - pos}/{n} = {tex(acc)}$.",
         f"Из ${pos}$ фродов не найден ни один: recall $= 0/{pos} = 0$.",
         "Высокая accuracy при дисбалансе ничего не значит — сравнивай с долей мажоритарного класса и смотри recall/PR-AUC."],
        "imbalance")


def gen_reg_metrics(rng):
    n = int(rng.integers(4, 7))
    y = rng.integers(1, 20, n).astype(float)
    p = y + rng.integers(-4, 5, n)
    if np.all(p == y) or np.all(y == y[0]):
        return None
    e = p - y
    MAE = Fraction(int(np.abs(e).sum()), n)
    MSE = Fraction(int((e ** 2).sum()), n)
    ybar = Fraction(int(y.sum()), n)
    sst = sum((Fraction(int(v)) - ybar) ** 2 for v in y)
    R2 = 1 - Fraction(int((e ** 2).sum())) / sst
    check(float(MAE), mean_absolute_error(y, p), "MAE")
    check(float(MSE), mean_squared_error(y, p), "MSE")
    check(float(R2), r2_score(y, p), "R²")
    RMSE = float(MSE) ** 0.5
    return problem(
        f"Истинные значения $y = {texvec(y)}$, предсказания $\\hat y = {texvec(p)}$. Найди MAE, RMSE и $R^2$." + ACC,
        [num("MAE", MAE), num("RMSE", RMSE), num("R²", R2)],
        "Ошибки eᵢ = ŷᵢ − yᵢ. MAE — среднее |e|, RMSE — корень из среднего e², R² = 1 − Σe² / Σ(y − ȳ)².",
        [f"Ошибки $e = {texvec(e)}$.",
         f"MAE $= \\frac{{{int(np.abs(e).sum())}}}{{{n}}} \\approx {tex(MAE)}$; MSE $= \\frac{{{int((e ** 2).sum())}}}{{{n}}} \\approx {tex(MSE)}$, RMSE $= \\sqrt{{\\mathrm{{MSE}}}} \\approx {tex(RMSE)}$.",
         f"$\\bar y = {tex(ybar)}$, $\\sum(y_i - \\bar y)^2 = {tex(sst)}$, $R^2 = 1 - \\frac{{{int((e ** 2).sum())}}}{{{tex(sst)}}} \\approx {tex(R2)}$.",
         "RMSE ≥ MAE всегда; чем сильнее они расходятся, тем больше в ошибках крупных промахов."],
        "reg-metrics")


def gen_mape(rng):
    n = int(rng.integers(3, 6))
    y = rng.integers(2, 50, n).astype(float)
    p = np.round(y * (1 + rng.choice([-0.3, -0.2, -0.1, 0.1, 0.2, 0.25, 0.5], n)), 1)
    m = sum(Fraction(str(abs(pi - yi))) / Fraction(int(yi)) for yi, pi in zip(y, p)) / n
    check(float(m), mean_absolute_percentage_error(y, p), "MAPE vs sklearn")
    rel = [abs(pi - yi) / yi for yi, pi in zip(y, p)]
    return problem(
        f"$y = {texvec(y)}$, $\\hat y = {texvec(p)}$. Найди MAPE (как долю, а не в процентах — так возвращает sklearn)." + ACC,
        [num("MAPE", m)],
        "MAPE = среднее |ŷᵢ − yᵢ| / |yᵢ|.",
        [f"Относительные ошибки: ${texvec(rel)}$.",
         f"MAPE $= \\frac{{1}}{{{n}}}\\sum \\approx {tex(m)}$, то есть ${tex(float(m) * 100, 2)}\\%$.",
         "При $y$ около нуля знаменатель крошечный и MAPE взрывается — для таких целевых переменных MAPE не берут."],
        "reg-metrics")


def gen_r2_negative(rng):
    n = int(rng.integers(4, 6))
    y = rng.integers(1, 15, n).astype(float)
    if np.all(y == y[0]):
        return None
    c = float(rng.integers(0, 20))
    p = np.full(n, c)
    ybar = Fraction(int(y.sum()), n)
    sse = sum((Fraction(int(v)) - Fraction(int(c))) ** 2 for v in y)
    sst = sum((Fraction(int(v)) - ybar) ** 2 for v in y)
    R2 = 1 - sse / sst
    check(float(R2), r2_score(y, p), "R² константы")
    check(float(R2), float(-(ybar - int(c)) ** 2 * n / sst), "R² константы: −n(ȳ − c)²/SST")
    return problem(
        f"$y = {texvec(y)}$. Модель всегда предсказывает ${tex(c)}$. Найди $R^2$." + ACC,
        [num("R²", R2)],
        "R² = 1 − SS_res / SS_tot. Константа ȳ даёт ровно 0, любая другая константа — меньше нуля.",
        [f"$\\bar y = {tex(ybar)}$, $SS_{{tot}} = \\sum(y_i - \\bar y)^2 = {tex(sst)}$.",
         f"$SS_{{res}} = \\sum(y_i - {tex(c)})^2 = {tex(sse)}$.",
         f"$R^2 = 1 - {tex(sse)}/{tex(sst)} \\approx {tex(R2)}$.",
         "$R^2 < 0$ — модель хуже, чем просто предсказывать среднее. На тесте это бывает, на train у линейной регрессии со свободным членом — нет."],
        "reg-metrics")


CONCEPTS_B2 = [
    ("Модель скрининга рака. Что важнее максимизировать?",
     ["Recall: пропущенный больной дороже лишнего дообследования", "Precision", "Accuracy", "Specificity"], 0,
     "FN (пропуск болезни) здесь гораздо дороже FP (лишний анализ). Поэтому порог ставят ниже и следят за recall, а precision держат на приемлемом уровне.", "confusion"),
    ("Спам-фильтр отправил важное письмо в спам. Какую метрику это портит?",
     ["Precision (это FP)", "Recall (это FN)", "Specificity не меняется", "Ни одну"], 0,
     "Нормальное письмо, помеченное спамом, — ложное срабатывание (FP), оно снижает precision. Для спам-фильтра FP дороже, чем пропущенный спам.", "confusion"),
    ("Почему F1 — гармоническое, а не арифметическое среднее P и R?",
     ["Гармоническое «наказывает» за провал одной из метрик: при R → 0 F1 → 0", "Так проще считать", "Арифметическое может быть больше 1", "Разницы нет"], 0,
     "При P = 1 и R = 0,01 арифметическое ≈ 0,5, а F1 ≈ 0,02. Модель, которая почти ничего не находит, не должна выглядеть «наполовину хорошей».", "confusion"),
    ("ROC-AUC = 0,5 означает…",
     ["Скоры не различают классы лучше случайного угадывания", "Модель ошибается в половине случаев при пороге 0,5", "Precision = 0,5", "Модель идеальна для сбалансированных данных"], 0,
     "AUC — вероятность, что случайный позитив получит скор выше случайного негатива. 0,5 — монетка; от порога AUC не зависит вообще.", "roc"),
    ("ROC-AUC = 0,2. Что можно сделать?",
     ["Модель путает классы местами: развернуть скор (1 − s) даст AUC 0,8", "Ничего, модель бесполезна", "Поднять порог", "Добавить class_weight"], 0,
     "AUC(1 − s) = 1 − AUC(s). Скорее всего перепутаны метки или знак. Повод искать баг, а не радоваться.", "roc"),
    ("Позитивов 0,5%. ROC-AUC = 0,95, но на практике модель «шумит». Что посмотреть?",
     ["PR-кривую и PR-AUC (average precision)", "Accuracy", "Только ROC-AUC на train", "R²"], 0,
     "FPR считается по огромному числу негативов, поэтому даже 1% FPR — тысячи ложных тревог при небольшом числе TP. PR-кривая показывает это сразу.", "roc"),
    ("Как меняется ROC-кривая, если в тесте стало в 10 раз больше негативов (той же природы)?",
     ["Почти не меняется: TPR и FPR нормированы внутри каждого класса", "Опускается вниз", "Поднимается вверх", "Становится прямой"], 0,
     "TPR делится на P, FPR — на N; доли от числа объектов в классе не зависят. А вот precision упадёт.", "roc"),
    ("Модель выдаёт вероятности, нужен бинарный ответ. Как выбрать порог?",
     ["По валидации: максимум F1 или минимум ожидаемой стоимости ошибок", "Всегда 0,5", "По тесту, на котором потом отчитываемся", "Медиана скоров"], 0,
     "0,5 оптимален только при равной цене ошибок и откалиброванных вероятностях. Порог — гиперпараметр: подбирается на валидации, тест не трогаем.", "roc"),
    ("95% объектов класса 0, модель даёт accuracy 95%. Что это скорее всего?",
     ["Модель всегда предсказывает 0 — проверь recall и матрицу ошибок", "Отличная модель", "Переобучение", "Утечка данных"], 0,
     "Это accuracy константного предсказания. Всегда сравнивай с бейзлайном «самый частый класс».", "imbalance"),
    ("Зачем `stratify=y` в `train_test_split`?",
     ["Чтобы доля классов в train и test совпадала с исходной", "Чтобы перемешать данные", "Чтобы train был больше test", "Чтобы убрать дубликаты"], 0,
     "При 5% редкого класса и небольшом тесте случайное разбиение может дать заметно другую долю (или вообще ноль) позитивов в тесте — метрики прыгают.", "imbalance"),
    ("Что делает `class_weight='balanced'` в логистической регрессии?",
     ["Умножает лосс объектов редкого класса на больший вес, граница сдвигается к мажоритарному классу", "Удаляет часть объектов частого класса", "Копирует редкие объекты", "Меняет порог на 0,5"], 0,
     "w_c = n/(k·n_c). Ошибки на редком классе стоят дороже — модель чаще говорит «1», recall растёт, precision обычно падает.", "imbalance"),
    ("Где делать оверсэмплинг (например, SMOTE)?",
     ["Только на train внутри CV, после разбиения", "На всём датасете до разбиения", "На тесте", "Не важно"], 0,
     "Синтетика до разбиения — утечка: копии или соседи тестовых объектов окажутся в train, и метрика будет завышена.", "imbalance"),
    ("Чем MAE отличается от RMSE?",
     ["RMSE сильнее штрафует большие ошибки (квадрат), MAE устойчивее к выбросам", "Ничем, это одно и то же", "MAE всегда больше RMSE", "RMSE не зависит от единиц измерения"], 0,
     "RMSE ≥ MAE. Один выброс в 10 раз больше остальных сильно поднимет RMSE, MAE — умеренно. Обе метрики в единицах y.", "reg-metrics"),
    ("Когда нельзя использовать MAPE?",
     ["Когда целевая переменная бывает около нуля", "Когда y всегда положителен и далёк от нуля", "Для прогноза продаж", "Когда ошибок нет"], 0,
     "Деление на |y|: при y ≈ 0 относительная ошибка взрывается. Плюс MAPE несимметрична — недопрогноз и перепрогноз штрафуются по-разному.", "reg-metrics"),
    ("R² на тесте получился −0,3. Это значит…",
     ["Модель хуже, чем всегда предсказывать среднее", "Ошибка в формуле: R² не бывает отрицательным", "Модель объясняет 30% дисперсии", "Отрицательная корреляция"], 0,
     "R² = 1 − SS_res/SS_tot. Если SS_res > SS_tot — меньше нуля. На тесте возможно, особенно при сдвиге распределения или переобучении.", "reg-metrics"),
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
        return problem(q, [choice(shuffled, new_correct, explain)], "Подумай, какая ошибка (FP или FN) здесь дороже и что именно нормирует метрика.", [explain], chapter)

    return gen


TYPES_B2 = {
    "conf-metrics": (gen_conf_metrics, 60),
    "fbeta": (gen_fbeta, 50),
    "scores-confusion": (gen_scores_confusion, 60),
    "roc-point": (gen_roc_point, 60),
    "auc-pairs": (gen_auc_pairs, 60),
    "prevalence-precision": (gen_prevalence_precision, 50),
    "threshold-cost": (gen_threshold_cost, 50),
    "class-weights": (gen_class_weights, 60),
    "dumb-accuracy": (gen_dumb_accuracy, 30),
    "reg-metrics": (gen_reg_metrics, 60),
    "mape": (gen_mape, 50),
    "r2-negative": (gen_r2_negative, 50),
    "concept-b2": (concepts_gen(CONCEPTS_B2), len(CONCEPTS_B2)),
}
