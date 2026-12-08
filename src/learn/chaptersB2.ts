/** Главы блока 2: метрики классификации и регрессии. */
import type { Chapter } from './chapters';

/** String.raw, в котором \` превращается в обычный обратный апостроф (для `кода` внутри текста). */
const r = (s: TemplateStringsArray, ...v: unknown[]) => String.raw(s, ...v).replace(/\\`/g, '`');

export const B2_CHAPTERS: Chapter[] = [
  // ─────────────────────────────── 2.1 матрица ошибок ───────────────────────────────
  {
    id: 'confusion',
    block: 'b2',
    title: 'Матрица ошибок, precision, recall, F1',
    tagline: 'Какие ошибки делает модель и какие из них тебе дороже',
    why: r`Первый вопрос на любом ML-собесе после «что такое переобучение»: «чем precision отличается от recall и что важнее для X». На работе ты будешь объяснять заказчику, почему модель с accuracy 99% бесполезна, и выбирать порог под цену ошибок: пропущенный фрод и заблокированный честный клиент стоят по-разному.`,
    essence: r`Модель отвечает «да» или «нет», и ошибиться можно двумя способами: сказать «да» зря (**ложная тревога**, FP) или пропустить настоящее «да» (**пропуск**, FN). **Precision** — насколько можно верить её «да». **Recall** — какую долю настоящих «да» она нашла. Эти метрики тянут в разные стороны: поднимаешь порог — меньше ложных тревог, но больше пропусков. **F1** — компромисс, который обваливается, если провалена хотя бы одна из двух.`,
    sims: ['threshold-confusion'],
    theory: [
      { type: 'h', text: 'Матрица ошибок' },
      { type: 'text', text: r`Положительный класс (1) — то, что мы ищем: спам, фрод, болезнь. Модель выдаёт скор $s$, предсказание $\hat y = [s \ge t]$ при пороге $t$. Каждый объект попадает ровно в одну из четырёх клеток:` },
      { type: 'formula', tex: r`\begin{array}{c|cc} & \hat y = 1 & \hat y = 0 \\ \hline y = 1 & \mathrm{TP} & \mathrm{FN} \\ y = 0 & \mathrm{FP} & \mathrm{TN} \end{array}`, caption: r`В sklearn \`confusion_matrix(y, y_pred)\` строки — истина, столбцы — предсказание, классы по возрастанию: \`[[TN, FP], [FN, TP]]\`.` },
      { type: 'h', text: 'Метрики' },
      { type: 'formula', tex: r`\mathrm{accuracy} = \frac{\mathrm{TP} + \mathrm{TN}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN} + \mathrm{TN}}` },
      { type: 'formula', tex: r`\mathrm{precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}},\qquad \mathrm{recall} = \mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}`, caption: 'Precision — доля верных среди всех «да» модели. Recall (он же sensitivity, TPR) — доля найденных среди всех настоящих «да».' },
      { type: 'formula', tex: r`\mathrm{specificity} = \mathrm{TNR} = \frac{\mathrm{TN}}{\mathrm{TN} + \mathrm{FP}},\qquad \mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{FP} + \mathrm{TN}} = 1 - \mathrm{specificity}` },
      { type: 'formula', tex: r`F_1 = \frac{2\,\mathrm{P}\cdot\mathrm{R}}{\mathrm{P} + \mathrm{R}} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}`, caption: 'Гармоническое среднее: если одна из метрик близка к нулю, F1 тоже.' },
      { type: 'formula', tex: r`F_\beta = \frac{(1+\beta^2)\,\mathrm{P}\cdot\mathrm{R}}{\beta^2\,\mathrm{P} + \mathrm{R}}`, caption: r`$\beta > 1$ — recall важнее (F2: пропуск дороже), $\beta < 1$ — precision важнее (F0,5: ложная тревога дороже).` },
      { type: 'tip', kind: 'idea', text: r`Precision и recall — это условные вероятности: precision $= P(y = 1 \mid \hat y = 1)$, recall $= P(\hat y = 1 \mid y = 1)$. Перепутать их — та же ошибка, что перепутать $P(A\mid B)$ и $P(B\mid A)$ в теореме Байеса.` },
      { type: 'tip', kind: 'trap', text: r`Ни precision, ни recall не используют TN. Поэтому при 99% «нормальных» объектов accuracy почти всегда высокая и почти ничего не говорит, а P и R показывают, как модель работает именно на редком классе.` },
      { type: 'h', text: 'Многоклассовый случай' },
      { type: 'formula', tex: r`\text{macro-}F_1 = \frac1K\sum_{k=1}^{K} F_1^{(k)},\qquad \text{micro-}F_1 = \frac{2\sum_k\mathrm{TP}_k}{2\sum_k\mathrm{TP}_k + \sum_k\mathrm{FP}_k + \sum_k\mathrm{FN}_k}`, caption: r`Macro — все классы равноправны (редкий класс весит как частый). Micro — по всем объектам сразу; при одной метке на объект micro-F1 = accuracy. \`weighted\` — macro с весами по числу объектов класса.` },
    ],
    code: [
      {
        caption: 'Матрица ошибок и отчёт в sklearn',
        src: `import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, fbeta_score, classification_report

y      = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 0])
scores = np.array([.9, .4, .65, .3, .55, .1, .8, .2, .7, .05])
y_pred = (scores >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()   # порядок именно такой!
precision_score(y, y_pred)          # tp / (tp + fp) = 3/5
recall_score(y, y_pred)             # tp / (tp + fn) = 3/4
f1_score(y, y_pred)                 # 2·3 / (2·3 + 2 + 1) = 0.667
fbeta_score(y, y_pred, beta=2)      # recall важнее
print(classification_report(y, y_pred, digits=3))   # P/R/F1 по каждому классу + macro/weighted`,
      },
      {
        caption: 'То же руками на numpy',
        src: `tp = np.sum((y_pred == 1) & (y == 1))
fp = np.sum((y_pred == 1) & (y == 0))
fn = np.sum((y_pred == 0) & (y == 1))
precision = tp / (tp + fp) if tp + fp else 0.0   # sklearn при 0/0 вернёт 0 и предупредит
recall = tp / (tp + fn) if tp + fn else 0.0`,
      },
    ],
    fails: [
      { title: 'Отчитались accuracy на дисбалансе', text: 'При 1% позитивов «всегда 0» даёт 99%. Всегда показывай матрицу ошибок и бейзлайн «самый частый класс».' },
      { title: 'Перепутали порядок в `confusion_matrix(...).ravel()`', text: 'Для бинарного случая это `tn, fp, fn, tp` — не `tp, fp, fn, tn`. И первый аргумент — истина, второй — предсказание: поменяешь местами — precision и recall поменяются местами.' },
      { title: 'Положительным классом оказалась не та метка', text: 'Если метки `"spam"/"ham"` или `1/2`, sklearn по умолчанию считает положительным `pos_label=1`, а для строк потребует указать его явно. Проверь, какой класс ты на самом деле ищешь.' },
      { title: 'Порог 0,5 «по умолчанию»', text: '`model.predict` режет по 0,5. Если FN в 10 раз дороже FP, оптимальный порог совсем другой — подбирай его на валидации по `predict_proba`.' },
      { title: 'macro против micro', text: 'На несбалансированной мультиклассовой задаче micro-F1 ≈ accuracy и маскирует провал на редких классах. Если редкие классы важны — macro.' },
    ],
    quiz: [
      { q: 'TP = 40, FP = 10, FN = 40. Precision и recall?', options: ['P = 0,8, R = 0,5', 'P = 0,5, R = 0,8', 'P = 0,8, R = 0,8', 'P = 0,5, R = 0,5'], correct: 0, explain: 'P = 40/(40+10) = 0,8 — «да» модели верны в 80%. R = 40/(40+40) = 0,5 — найдена половина.' },
      { q: 'Порог подняли с 0,5 до 0,8. Что скорее всего произойдёт?', options: ['Precision вырастет, recall упадёт', 'Оба вырастут', 'Recall вырастет, precision упадёт', 'Ничего не изменится'], correct: 0, explain: 'Модель говорит «да» реже и только в уверенных случаях: меньше FP (precision ↑), больше FN (recall ↓). Precision, правда, не обязана расти монотонно.' },
      { q: 'Для антифрода блокировка честного клиента обходится дороже пропуска мелкого мошенничества. Какую метрику оптимизировать?', options: ['F0,5 (precision важнее)', 'F2 (recall важнее)', 'Accuracy', 'Recall'], correct: 0, explain: 'β < 1 даёт precision больший вес. Если бы пропуск был дороже — F2.' },
    ],
    cheat: {
      know: [
        r`$P = \frac{TP}{TP+FP}$, $R = \frac{TP}{TP+FN}$, $F_1 = \frac{2TP}{2TP+FP+FN}$.`,
        r`\`confusion_matrix(y, y_pred).ravel()\` → \`tn, fp, fn, tp\`.`,
        'Порог ↑ → precision обычно ↑, recall ↓.',
        'F2 — recall важнее, F0,5 — precision важнее.',
      ],
      derive: [
        'Все метрики по матрице ошибок за 30 секунд.',
        r`$F_1 = 2TP/(2TP + FP + FN)$ из гармонического среднего.`,
      ],
    },
    practice: ['conf-metrics', 'fbeta', 'scores-confusion', 'concept-b2'],
    exercises: ['confusion-prf'],
  },

  // ─────────────────────────────── 2.2 ROC и PR ───────────────────────────────
  {
    id: 'roc',
    block: 'b2',
    title: 'ROC-AUC, PR-AUC и выбор порога',
    tagline: 'Как оценить скоры, не выбирая порог, — и как потом его выбрать',
    why: r`ROC-AUC — метрика по умолчанию в скоринге, антифроде, рекомендациях и на Kaggle. На собесе спрашивают «что такое AUC в одном предложении», «почему при дисбалансе смотрят PR-кривую» и «как выбрать порог». Ответ «AUC — это площадь под кривой» без объяснения, что это вероятность, обычно считают слабым.`,
    essence: r`Модель выдаёт скоры, а порог можно поставить где угодно. Каждый порог — одна точка: сколько позитивов поймали (**TPR**) против того, сколько негативов задели зря (**FPR**). Пройди все пороги — получишь **ROC-кривую**. Площадь под ней (**AUC**) — вероятность, что случайный позитив получил скор выше случайного негатива: 0,5 — монетка, 1 — идеальная сортировка. При редком позитивном классе ROC слишком оптимистична, и честнее **PR-кривая**: precision против recall.`,
    sims: ['roc-pr'],
    theory: [
      { type: 'h', text: 'ROC-кривая' },
      { type: 'formula', tex: r`\mathrm{TPR}(t) = \frac{\mathrm{TP}(t)}{P},\qquad \mathrm{FPR}(t) = \frac{\mathrm{FP}(t)}{N}`, caption: r`$P$ и $N$ — число позитивов и негативов. Порог идёт от $+\infty$ (точка $(0,0)$) до минимального скора (точка $(1,1)$).` },
      { type: 'text', text: r`Чтобы построить кривую, сортируем объекты по убыванию скора и идём сверху вниз: встретили позитив — шаг вверх на $1/P$, негатив — вправо на $1/N$. Одинаковые скоры — одна точка (диагональный отрезок).` },
      { type: 'h', text: 'AUC как вероятность' },
      { type: 'formula', tex: r`\mathrm{AUC} = \int_0^1 \mathrm{TPR}\;d\,\mathrm{FPR} = P\big(s^{+} > s^{-}\big) + \tfrac12 P\big(s^{+} = s^{-}\big)`, caption: r`$s^+$ — скор случайного позитива, $s^-$ — случайного негатива. Посчитать можно трапециями по ROC-точкам или перебором всех $P\cdot N$ пар (это статистика Манна–Уитни $U/(PN)$).` },
      { type: 'tip', kind: 'idea', text: r`AUC зависит только от **порядка** скоров: возведи скоры в куб или пропусти через сигмоиду — AUC не изменится. Поэтому AUC ничего не говорит о калибровке вероятностей.` },
      { type: 'h', text: 'PR-кривая и average precision' },
      { type: 'formula', tex: r`\mathrm{AP} = \sum_{k} \big(R_k - R_{k-1}\big)\,P_k`, caption: r`Так считает \`average_precision_score\`: ступеньки по порогам, без интерполяции и без трапеций (трапеции по PR-точкам дают завышенную оценку). Случайная модель даёт AP ≈ доле позитивов $\pi$, а не 0,5.` },
      { type: 'formula', tex: r`\mathrm{precision} = \frac{\pi\cdot\mathrm{TPR}}{\pi\cdot\mathrm{TPR} + (1-\pi)\cdot\mathrm{FPR}}`, caption: r`При той же ROC-точке precision падает вместе с долей позитивов $\pi$. Поэтому при дисбалансе ROC почти не меняется, а PR проседает.` },
      { type: 'h', text: 'Выбор порога' },
      { type: 'formula', tex: r`t^* = \arg\min_t\; c_{FP}\cdot\mathrm{FP}(t) + c_{FN}\cdot\mathrm{FN}(t)`, caption: r`Если вероятности откалиброваны, оптимум по стоимости — предсказывать 1 при $p \ge \dfrac{c_{FP}}{c_{FP} + c_{FN}}$. Без цен ошибок часто берут максимум $F_1$ или нужный уровень recall при допустимой precision.` },
      { type: 'tip', kind: 'trap', text: 'Порог — гиперпараметр. Подбирай его на валидации (или по out-of-fold предсказаниям), а итоговую метрику считай на тесте с уже зафиксированным порогом.' },
    ],
    code: [
      {
        caption: 'ROC, PR и AUC в sklearn',
        src: `from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

proba = model.predict_proba(X_val)[:, 1]      # скор класса 1, а не predict()!
fpr, tpr, thr = roc_curve(y_val, proba)        # thr[0] = inf — точка (0, 0)
roc_auc_score(y_val, proba)
average_precision_score(y_val, proba)          # PR-AUC без интерполяции

prec, rec, thr_pr = precision_recall_curve(y_val, proba)
f1 = 2 * prec * rec / (prec + rec + 1e-12)
t_best = thr_pr[np.argmax(f1[:-1])]             # последняя точка PR-кривой без порога`,
      },
      {
        caption: 'AUC подсчётом пар (для проверки понимания)',
        src: `pos, neg = proba[y_val == 1], proba[y_val == 0]
diff = pos[:, None] - neg[None, :]               # (P, N) — все пары через broadcasting
auc = (diff > 0).mean() + 0.5 * (diff == 0).mean()`,
      },
    ],
    fails: [
      { title: 'AUC от `predict` вместо `predict_proba`', text: 'По жёстким 0/1 ROC-кривая — две ломаные через одну точку, AUC занижен и зависит от порога 0,5. Нужны непрерывные скоры.' },
      { title: 'ROC-AUC при 0,1% позитивов', text: 'AUC 0,98 и при этом из каждых 100 срабатываний 95 ложные — обычная история. Смотри PR-AUC и precision на рабочем пороге.' },
      { title: 'Порог подобрали на тесте', text: 'Тогда тестовая метрика уже не честная — порог «подсмотрел» ответы. Подбор только на валидации.' },
      { title: 'AUC < 0,5 и «модель плохая»', text: 'Скорее перепутаны метки или знак скора: 1 − AUC от развёрнутого скора будет > 0,5. Это повод искать баг в данных.' },
    ],
    quiz: [
      { q: 'AUC = 0,8. Что это значит?', options: ['В 80% пар «позитив — негатив» позитив получил скор выше', 'Accuracy 80% при пороге 0,5', '80% позитивов найдено', 'Precision 0,8'], correct: 0, explain: 'AUC = P(s⁺ > s⁻). От порога не зависит вообще.' },
      { q: 'Все скоры модели умножили на 10 и прибавили 3. AUC…', options: ['не изменится', 'вырастет', 'упадёт', 'станет больше 1'], correct: 0, explain: 'Монотонное преобразование не меняет порядок объектов, а AUC зависит только от порядка.' },
      { q: 'Доля позитивов упала с 50% до 1%, модель та же. Что произойдёт с ROC- и PR-кривыми?', options: ['ROC почти та же, PR сильно опустится', 'Обе опустятся', 'ROC опустится, PR та же', 'Обе не изменятся'], correct: 0, explain: 'TPR и FPR нормированы внутри классов, а precision = πTPR / (πTPR + (1−π)FPR) падает с π.' },
    ],
    cheat: {
      know: [
        r`ROC: TPR = TP/P против FPR = FP/N по всем порогам.`,
        r`AUC $= P(s^+ > s^-)$ (+½ за ничьи), от порога и монотонных преобразований не зависит.`,
        r`AP $= \sum (R_k - R_{k-1})P_k$; случайная модель: AP ≈ π.`,
        'При дисбалансе — PR-кривая; порог — на валидации.',
      ],
      derive: [
        'AUC маленького набора подсчётом пар.',
        r`precision через TPR, FPR и долю позитивов (это Байес).`,
        r`Порог по стоимости $c_{FP}/(c_{FP} + c_{FN})$ из сравнения ожидаемых потерь.`,
      ],
    },
    practice: ['roc-point', 'auc-pairs', 'prevalence-precision', 'threshold-cost', 'concept-b2'],
    exercises: ['roc-auc', 'best-threshold'],
  },

  // ─────────────────────────────── 2.3 дисбаланс ───────────────────────────────
  {
    id: 'imbalance',
    block: 'b2',
    title: 'Дисбаланс классов',
    tagline: 'Когда интересного класса 1%, а всё остальное — шум',
    why: r`Почти все бизнес-задачи классификации несбалансированы: отток, фрод, клики, брак, болезни. На собесе спрашивают «что делать с дисбалансом» — и ждут не «SMOTE», а порядок: правильная метрика, стратификация, веса классов, порог, и только потом ресэмплинг.`,
    essence: r`Когда позитивов 1%, модель легко «выигрывает», отвечая всегда «нет». Чинится это в первую очередь **метрикой** (recall, PR-AUC вместо accuracy) и **порогом**. Второе — **стратифицированное разбиение**: иначе в маленький тест может попасть заметно меньше редкого класса, и метрики будут прыгать от сида к сиду. Третье — **веса классов**: ошибка на редком объекте стоит дороже, и граница модели сдвигается в сторону частого класса.`,
    sims: ['stratify', 'class-weight'],
    theory: [
      { type: 'h', text: 'Почему accuracy врёт' },
      { type: 'formula', tex: r`\mathrm{accuracy}(\hat y \equiv 0) = 1 - \pi`, caption: r`$\pi$ — доля позитивов. Любую accuracy сравнивай с этим бейзлайном. Полезнее balanced accuracy $= \tfrac12(\mathrm{TPR} + \mathrm{TNR})$: у константы она ровно 0,5.` },
      { type: 'h', text: 'Стратификация' },
      { type: 'text', text: r`\`train_test_split(X, y, test_size=0.2, stratify=y)\` берёт из каждого класса одну и ту же долю объектов, поэтому доля позитивов в train и test совпадает с исходной (с точностью до округления). Без \`stratify\` число позитивов в тесте случайно (гипергеометрическое распределение), и при малом их числе тест может получиться почти без них. В кросс-валидации то же делает \`StratifiedKFold\` — для классификаторов \`cross_val_score\` использует его по умолчанию.` },
      { type: 'h', text: 'Веса классов' },
      { type: 'formula', tex: r`w_c = \frac{n}{k\cdot n_c}`, caption: r`\`class_weight='balanced'\`: $n$ — всего объектов, $k$ — число классов, $n_c$ — объектов класса $c$. Суммарный вес каждого класса одинаков и равен $n/k$.` },
      { type: 'formula', tex: r`L(w, b) = -\sum_{i=1}^{n} w_{y_i}\big[y_i\ln p_i + (1-y_i)\ln(1-p_i)\big]`, caption: 'Взвешенный log loss: ошибки на редком классе штрафуются сильнее. В точке минимума взвешенная сумма градиентов равна нулю — модель «уделяет» редкому классу столько же внимания, сколько частому.' },
      { type: 'tip', kind: 'idea', text: r`Веса классов для логистической регрессии в основном сдвигают свободный член: граница уезжает в сторону частого класса, модель чаще говорит «1». Похожего эффекта часто можно добиться, просто понизив порог, — а вероятности при этом останутся откалиброванными.` },
      { type: 'h', text: 'Ресэмплинг' },
      { type: 'text', text: r`Undersampling выкидывает часть частого класса (теряем данные), oversampling дублирует редкий, SMOTE генерирует синтетические объекты между соседями редкого класса (пакет imbalanced-learn). Любой ресэмплинг — **только на train и внутри фолдов CV**, тест остаётся с реальным распределением.` },
      { type: 'tip', kind: 'trap', text: 'После undersampling или весов классов предсказанные вероятности смещены вверх: модель «думает», что позитивов больше, чем в жизни. Если нужны честные вероятности — калибруй или пересчитывай с учётом реальной доли.' },
    ],
    code: [
      {
        caption: 'Стратификация, веса классов, порог',
        src: `from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
y_tr.mean(), y_te.mean()                     # доли позитивов совпадают

compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)   # n / (k · n_c)
clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_tr, y_tr)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
cross_val_score(clf, X_tr, y_tr, cv=cv, scoring="average_precision")   # а не accuracy`,
      },
    ],
    fails: [
      { title: 'SMOTE до разбиения', text: 'Синтетические соседи тестовых объектов попадают в train — метрика завышена. Ресэмплинг только внутри обучения (например, `imblearn.pipeline.Pipeline`).' },
      { title: 'Сравнили с нулём, а не с бейзлайном', text: 'Accuracy 97% при 97% негативов — это ноль полезной работы. Всегда пиши рядом метрику `DummyClassifier`.' },
      { title: 'Забыли stratify в маленьком датасете', text: 'При 30 позитивах и тесте 20% в тест попадёт от 2 до 10 позитивов в зависимости от сида — разброс метрик больше, чем разница между моделями.' },
      { title: 'class_weight и честные вероятности', text: 'С весами `predict_proba` больше не оценка реальной вероятности. Для ранжирования не важно, для расчёта ожидаемых потерь — важно.' },
    ],
    quiz: [
      { q: 'Классы: 900 и 100 объектов. Вес редкого класса при balanced?', options: ['5', '0,1', '9', '0,5'], correct: 0, explain: 'n/(k·n_c) = 1000/(2·100) = 5. У частого: 1000/(2·900) ≈ 0,556.' },
      { q: 'Что сделать в первую очередь при дисбалансе 1:100?', options: ['Выбрать подходящую метрику (PR-AUC, recall при фиксированной precision) и стратифицировать разбиение', 'Сразу SMOTE', 'Удалить 99% негативов', 'Ничего: модели сами разберутся'], correct: 0, explain: 'Без правильной метрики невозможно понять, помогло ли что-то ещё. Затем — веса классов, порог, и только потом ресэмплинг.' },
      { q: "Как `class_weight='balanced'` меняет границу логистической регрессии?", options: ['Сдвигает её в сторону частого класса — модель чаще отвечает «1»', 'Поворачивает на 90°', 'Делает нелинейной', 'Никак'], correct: 0, explain: 'Ошибки на редком классе дороже, поэтому модель готова зацепить больше частого класса, чтобы не пропустить редкий. Recall растёт, precision обычно падает.' },
    ],
    cheat: {
      know: [
        r`Бейзлайн accuracy $= 1 - \pi$; balanced accuracy константы = 0,5.`,
        r`\`stratify=y\`, \`StratifiedKFold\` — доля классов сохраняется.`,
        r`balanced: $w_c = n/(k\,n_c)$.`,
        'Ресэмплинг — только на train, внутри CV.',
      ],
      derive: [
        'Вес любого класса по счётчикам.',
        'Почему веса классов сдвигают свободный член, а не поворачивают границу (в основном).',
      ],
    },
    practice: ['class-weights', 'dumb-accuracy', 'concept-b2'],
    exercises: ['balanced-weights'],
  },

  // ─────────────────────────────── 2.4 регрессия ───────────────────────────────
  {
    id: 'reg-metrics',
    block: 'b2',
    title: 'Метрики регрессии',
    tagline: 'MAE, RMSE, MAPE, R² — и почему один выброс меняет всё',
    why: r`Прогноз спроса, цены, времени доставки — всё это регрессия, и выбор метрики там — бизнес-решение: штрафовать ли сильнее крупные промахи, важна ли относительная ошибка, понятна ли метрика менеджеру. На собесе классика: «MAE или RMSE?», «почему R² бывает отрицательным», «чем плох MAPE».`,
    essence: r`**MAE** — средний промах в единицах цели, спокойно относится к выбросам. **RMSE** — корень из среднего квадрата: крупные промахи весят непропорционально много. **MAPE** — средняя ошибка в процентах, понятна бизнесу, но взрывается, когда цель около нуля. **R²** — насколько модель лучше константы «всегда среднее»: 1 — идеально, 0 — не лучше среднего, меньше нуля — хуже.`,
    sims: ['reg-outlier'],
    theory: [
      { type: 'h', text: 'Определения' },
      { type: 'formula', tex: r`\mathrm{MAE} = \frac1n\sum_{i=1}^n |y_i - \hat y_i|,\qquad \mathrm{MSE} = \frac1n\sum_{i=1}^n (y_i - \hat y_i)^2,\qquad \mathrm{RMSE} = \sqrt{\mathrm{MSE}}` },
      { type: 'formula', tex: r`\mathrm{MAPE} = \frac1n\sum_{i=1}^n \frac{|y_i - \hat y_i|}{\max(|y_i|,\,\varepsilon)}`, caption: r`Так в sklearn: результат — доля (0,2 = 20%), $\varepsilon$ — машинный эпсилон, поэтому при $y_i = 0$ метрика огромная, но конечная.` },
      { type: 'formula', tex: r`R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2} = 1 - \frac{\mathrm{MSE}}{\mathrm{Var}(y)}`, caption: r`Константа $\bar y$ даёт $R^2 = 0$, любая другая константа $c$ — $R^2 = -\dfrac{n(\bar y - c)^2}{\sum(y_i - \bar y)^2} < 0$.` },
      { type: 'h', text: 'Что оптимизирует каждая метрика' },
      { type: 'formula', tex: r`\arg\min_c \sum_i (y_i - c)^2 = \bar y,\qquad \arg\min_c \sum_i |y_i - c| = \operatorname{median}(y)`, caption: 'MSE-модель тянется к среднему (выбросы его сдвигают), MAE-модель — к медиане (выбросам всё равно).' },
      { type: 'formula', tex: r`\mathrm{MAE} \le \mathrm{RMSE} \le \sqrt{n}\cdot\mathrm{MAE}`, caption: 'Равенство слева — когда все ошибки по модулю одинаковые. Большой разрыв между RMSE и MAE — признак редких крупных промахов.' },
      { type: 'tip', kind: 'trap', text: r`R² на тесте может быть отрицательным — это не баг формулы, а модель хуже среднего. А на train у линейной регрессии со свободным членом $R^2 \in [0, 1]$.` },
      { type: 'tip', kind: 'hack', text: 'Если цель — цены или объёмы с длинным хвостом, часто обучают на `log1p(y)` и смотрят RMSE в логарифмах (RMSLE): ошибка становится относительной, а выбросы перестают доминировать.' },
    ],
    code: [
      {
        caption: 'Метрики регрессии в sklearn',
        src: `from sklearn.metrics import (mean_absolute_error, mean_squared_error, root_mean_squared_error,
                             mean_absolute_percentage_error, r2_score)

mean_absolute_error(y, y_pred)
mean_squared_error(y, y_pred)
root_mean_squared_error(y, y_pred)          # = np.sqrt(mean_squared_error(...))
mean_absolute_percentage_error(y, y_pred)   # доля, не проценты
r2_score(y, y_pred)                          # порядок аргументов важен: (истина, прогноз)`,
      },
      {
        caption: 'Руками и сравнение с константами',
        src: `e = y_pred - y
mae, rmse = np.abs(e).mean(), np.sqrt((e ** 2).mean())
r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()

from sklearn.dummy import DummyRegressor
DummyRegressor(strategy="mean").fit(X_tr, y_tr)     # бейзлайн для RMSE / R²
DummyRegressor(strategy="median").fit(X_tr, y_tr)   # бейзлайн для MAE`,
      },
    ],
    fails: [
      { title: '`r2_score(y_pred, y)`', text: 'R² несимметричен: знаменатель — разброс первого аргумента. Перепутаешь порядок — получишь другое число без ошибки.' },
      { title: 'MAPE при нулях в цели', text: 'Продажи 0 штук в какой-то день → ошибка 10¹⁵. Для таких данных — MAE, WAPE (Σ|e| / Σ|y|) или sMAPE.' },
      { title: 'Сравнили RMSE моделей на разных таргетах', text: 'RMSE в единицах y: RMSE по ценам в рублях и в тысячах рублей отличаются в 1000 раз. Сравнивай только на одном и том же y (и том же тесте).' },
      { title: 'Обучили на MSE, отчитались MAE', text: 'Модель оптимизирует среднее, а метрика — медиану. Если бизнесу важна MAE — обучай с MAE / Huber-лоссом или хотя бы подбирай по ней гиперпараметры.' },
    ],
    quiz: [
      { q: 'Ошибки модели: (1, −1, 1, −1, 10). Что больше и почему?', options: ['RMSE: квадрат раздувает ошибку 10', 'MAE: модуль больше квадрата', 'Они равны', 'Зависит от y'], correct: 0, explain: 'MAE = 14/5 = 2,8, RMSE = √(104/5) ≈ 4,56. Один крупный промах доминирует в RMSE.' },
      { q: 'Модель всегда предсказывает среднее по train. R² на train?', options: ['0', '1', '−1', 'не определён'], correct: 0, explain: 'SS_res = SS_tot, поэтому R² = 1 − 1 = 0. На тесте среднее train ≠ среднему теста, так что R² будет чуть меньше нуля.' },
      { q: 'Какая константа минимизирует MAE?', options: ['Медиана', 'Среднее', 'Мода', 'Ноль'], correct: 0, explain: 'Производная Σ|yᵢ − c| — это (число точек слева) − (число справа); она равна нулю в медиане.' },
    ],
    cheat: {
      know: [
        'MAE — к выбросам устойчива, оптимум — медиана; MSE/RMSE — оптимум среднее, крупные ошибки весят сильнее.',
        r`$R^2 = 1 - SS_{res}/SS_{tot}$; константа $\bar y$ → 0; бывает < 0.`,
        'MAPE — доля, ломается при y ≈ 0.',
        r`MAE ≤ RMSE.`,
      ],
      derive: [
        r`$R^2$ константы $c$: $-n(\bar y - c)^2/SS_{tot}$.`,
        'Почему минимум Σ|y − c| — медиана.',
      ],
    },
    practice: ['reg-metrics', 'mape', 'r2-negative', 'concept-b2'],
    exercises: ['regression-metrics'],
  },
];
