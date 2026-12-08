/** Главы блока 4: кросс-валидация, сложность модели, подбор гиперпараметров, Pipeline и утечки. */
import optunaScript from '../../examples/optuna_local.py?raw';
import type { Chapter } from './chapters';

/** String.raw, в котором \` превращается в обычный обратный апостроф (для `кода` внутри текста). */
const r = (s: TemplateStringsArray, ...v: unknown[]) => String.raw(s, ...v).replace(/\\`/g, '`');

export const B4_CHAPTERS: Chapter[] = [
  // ─────────────────────────────── 4.1 CV ───────────────────────────────
  {
    id: 'cv',
    block: 'b4',
    title: 'Кросс-валидация: K-fold, Stratified, TimeSeriesSplit',
    tagline: 'Как честно оценить модель, когда данных мало, и не заглянуть в будущее',
    why: r`Одно случайное разбиение train/val даёт шумную оценку: другой сид — другая метрика, и легко «выбрать» модель, которой просто повезло. Кросс-валидация — стандарт оценки в любой ML-команде. На собесе спрашивают: «как устроен K-fold», «что делать с временными рядами», «как валидировать, если у клиента много строк».`,
    essence: r`Делим данные на $k$ частей (фолдов). По очереди каждая часть становится валидацией, а модель учится на остальных. Получаем $k$ оценок — их среднее надёжнее одной, а разброс показывает, насколько оценке можно верить. **Stratified** сохраняет долю классов в каждом фолде. Для временных рядов перемешивать нельзя: **TimeSeriesSplit** всегда учится на прошлом и проверяет на будущем. Если у объектов есть группы (клиент, пациент), вся группа должна попасть в один фолд.`,
    sims: ['cv-folds'],
    theory: [
      { type: 'h', text: 'K-fold' },
      { type: 'formula', tex: r`\widehat{\mathrm{CV}} = \frac1k\sum_{i=1}^{k} \mathrm{score}\big(\hat f^{(-i)},\, D_i\big)`, caption: r`$\hat f^{(-i)}$ — модель, обученная на всех фолдах, кроме $D_i$. В sklearn \`KFold(n_splits=k)\` без перемешивания режет подряд: размеры фолдов $\lfloor n/k\rfloor$, а первые $n \bmod k$ — на один больше.` },
      { type: 'text', text: r`Каждый объект ровно один раз в валидации. $k = 5$ или $10$ — обычный компромисс: меньше $k$ — модели учатся на меньшей доле данных (оценка пессимистичнее), больше $k$ — дольше и выше корреляция между моделями.` },
      { type: 'h', text: 'Stratified K-fold' },
      { type: 'text', text: r`\`StratifiedKFold\` раскладывает объекты каждого класса по фолдам так, чтобы доля классов в каждом фолде была почти как во всём датасете. Для классификаторов \`cross_val_score(model, X, y, cv=5)\` по умолчанию берёт именно его (без перемешивания!).` },
      { type: 'h', text: 'TimeSeriesSplit' },
      { type: 'formula', tex: r`\text{test\_size} = \Big\lfloor \frac{n}{k+1}\Big\rfloor,\qquad \text{train}_i = [0,\, s_i),\quad \text{val}_i = [s_i,\, s_i + \text{test\_size})`, caption: r`$s_i = n - (k - i + 1)\cdot\text{test\_size}$ для $i = 1..k$. Окно обучения растёт, будущее в train не попадает. Параметр \`gap\` выкидывает объекты между train и val (если признаки «смотрят» на несколько дней назад).` },
      { type: 'h', text: 'Группы' },
      { type: 'text', text: r`\`GroupKFold\` / \`StratifiedGroupKFold\`: все строки одной группы (клиент, пациент, сессия) — в одном фолде. Иначе модель запоминает конкретного клиента по train-строкам и «угадывает» его же в val.` },
      { type: 'tip', kind: 'trap', text: r`Без \`shuffle=True\` \`KFold\` режет данные по порядку. Если датасет отсортирован по классу или дате, фолды получатся совсем разными по составу. Для независимых объектов — \`KFold(5, shuffle=True, random_state=0)\`; для временных — наоборот, никакого перемешивания.` },
    ],
    code: [
      {
        caption: 'Разные разбиения в sklearn',
        src: `from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, GroupKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
print(f"{scores.mean():.3f} ± {scores.std():.3f}")      # разброс по фолдам — тоже информация

for tr, va in TimeSeriesSplit(n_splits=4).split(X):     # прошлое -> будущее
    print(len(tr), va[0], va[-1])

cross_val_score(model, X, y, groups=client_id, cv=GroupKFold(n_splits=5))`,
      },
      {
        caption: 'KFold руками',
        src: `def kfold_indices(n, k):
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    start, folds = 0, []
    for s in sizes:
        val = np.arange(start, start + s)
        folds.append((np.setdiff1d(np.arange(n), val), val))
        start += s
    return folds`,
      },
    ],
    fails: [
      { title: 'KFold с перемешиванием на временном ряде', text: 'Модель видит будущее в train. Метрика на CV отличная, в проде — провал. Для времени — TimeSeriesSplit или разбиение по дате.' },
      { title: 'Строки одного объекта в train и val', text: 'Несколько снимков одного пациента, несколько заказов одного клиента — нужен GroupKFold. Иначе метрика завышена.' },
      { title: 'Предобработка до CV', text: 'Скейлер, отбор признаков, target encoding на всём датасете до `cross_val_score` — утечка. Вся предобработка — внутри Pipeline (глава 4.4).' },
      { title: 'Смотрим только на среднее', text: 'Модель A: 0,81 ± 0,05, модель B: 0,80 ± 0,05 — это не «A лучше». Сравнивай с учётом разброса и на одних и тех же фолдах.' },
    ],
    quiz: [
      { q: 'KFold(4) без перемешивания на 10 объектах: размеры фолдов?', options: ['3, 3, 2, 2', '2, 2, 3, 3', '2, 2, 2, 4', '3, 3, 3, 1'], correct: 0, explain: '10 = 4·2 + 2: первые 2 фолда на один объект больше.' },
      { q: 'Что делает TimeSeriesSplit с train на каждом шаге?', options: ['Берёт все наблюдения до начала val — окно растёт', 'Берёт случайные наблюдения', 'Берёт всё, кроме val, включая будущее', 'Берёт только последние 10 наблюдений'], correct: 0, explain: 'train = [0, s_i): прошлое целиком (можно ограничить max_train_size).' },
      { q: 'cross_val_score(LogisticRegression(), X, y, cv=5) — какое разбиение используется?', options: ['StratifiedKFold(5) без перемешивания', 'KFold(5) с перемешиванием', 'ShuffleSplit', 'TimeSeriesSplit'], correct: 0, explain: 'Для классификаторов целое cv превращается в StratifiedKFold; shuffle по умолчанию False.' },
    ],
    cheat: {
      know: [
        r`KFold: размеры $\lfloor n/k\rfloor$, первые $n \bmod k$ на один больше; без shuffle — подряд.`,
        'StratifiedKFold — доля классов в фолдах; дефолт для классификаторов в cross_val_score.',
        r`TimeSeriesSplit: test $= \lfloor n/(k+1)\rfloor$, train — всё раньше.`,
        'Группы — GroupKFold; предобработка — внутри CV.',
      ],
      derive: ['Индексы val любого фолда KFold и TimeSeriesSplit.'],
    },
    practice: ['kfold-sizes', 'kfold-indices', 'tss-split', 'concept-b4'],
    exercises: ['kfold-indices', 'time-series-split'],
  },

  // ─────────────────────────────── 4.2 сложность ───────────────────────────────
  {
    id: 'complexity',
    block: 'b4',
    title: 'Сложность модели: недообучение и переобучение',
    tagline: 'U-образная кривая валидационной ошибки и что с ней делать',
    why: r`«Модель переобучилась» — самый частый диагноз в ML, и каждый раз нужно понять: недообучение это или переобучение, и что крутить. На собесе это вопросы «train падает, val растёт — почему?», «поможет ли больше данных?» и «объясни bias–variance».`,
    essence: r`Слишком простая модель (прямая на синусоиде) ошибается систематически — и на train, и на val: это **недообучение**, высокое смещение. Слишком гибкая (полином 15-й степени на 20 точках) проходит через каждую шумную точку: на train ошибка почти ноль, на val — огромная. Это **переобучение**, высокая дисперсия: обучи её на другой выборке — получится совсем другая кривая. Лучшая сложность — в минимуме ошибки на валидации, а не на train.`,
    sims: ['poly-degree'],
    theory: [
      { type: 'h', text: 'Разложение ошибки' },
      { type: 'formula', tex: r`\mathbb E\big[(y - \hat f(x))^2\big] = \big(f(x) - \mathbb E\hat f(x)\big)^2 + \mathrm{Var}\,\hat f(x) + \sigma^2`, caption: r`Смещение² + дисперсия + неустранимый шум; матожидание — по случайным обучающим выборкам. Рост сложности уменьшает смещение и увеличивает дисперсию.` },
      { type: 'h', text: 'Полиномиальная регрессия' },
      { type: 'formula', tex: r`\hat y = w_0 + w_1x + w_2x^2 + \dots + w_dx^d`, caption: r`Это всё ещё **линейная** регрессия — по признакам $1, x, x^2, \dots, x^d$ (\`PolynomialFeatures\` + \`LinearRegression\`). Степень $d$ — ручка сложности.` },
      { type: 'formula', tex: r`\#\text{признаков PolynomialFeatures}(d)\text{ от } p = \binom{p+d}{d}`, caption: 'Число признаков растёт очень быстро: 10 признаков, степень 3 — уже 286.' },
      { type: 'h', text: 'Диагностика' },
      { type: 'text', text: r`**Высокое смещение**: train и val ошибки высокие и близки. Лечение: сложнее модель, больше признаков, меньше регуляризации. Больше данных почти не поможет. **Высокая дисперсия**: train ошибка низкая, val — заметно выше. Лечение: регуляризация, проще модель, больше данных, ансамбли (бэггинг), ранняя остановка.` },
      { type: 'tip', kind: 'hack', text: r`Кривые обучения (\`learning_curve\`): ошибка train и val от размера обучающей выборки. Сходятся на высоком уровне — смещение; большой разрыв, который сужается с ростом n, — дисперсия, данные помогут. \`validation_curve\` — то же самое, но по значению гиперпараметра.` },
    ],
    code: [
      {
        caption: 'Кривая валидации по степени полинома',
        src: `from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import validation_curve

model = make_pipeline(PolynomialFeatures(), LinearRegression())
degrees = np.arange(0, 13)
tr, va = validation_curve(model, x[:, None], y, param_name="polynomialfeatures__degree",
                          param_range=degrees, cv=5, scoring="neg_mean_squared_error")
best = degrees[np.argmax(va.mean(axis=1))]`,
      },
      {
        caption: 'Кривые обучения',
        src: `from sklearn.model_selection import learning_curve
sizes, tr, va = learning_curve(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 8),
                               scoring="neg_root_mean_squared_error")
# -tr.mean(1), -va.mean(1) — RMSE train и val от размера выборки`,
      },
    ],
    fails: [
      { title: 'Выбор сложности по train', text: 'Train-ошибка монотонно падает со сложностью — по ней всегда выиграет самая сложная модель. Сложность выбирают по валидации.' },
      { title: 'Регуляризация при недообучении', text: 'Если train и val ошибки одинаково плохи, больше α сделает только хуже. Сначала диагноз, потом лечение.' },
      { title: 'Полиномы без масштабирования', text: 'x до 1000 в степени 10 — это 10³⁰: численная катастрофа и бессмысленные веса. Масштабируй x перед PolynomialFeatures (или используй сплайны).' },
      { title: 'Экстраполяция полиномом', text: 'За пределами данных полином высокой степени улетает в ±∞. Даже хорошо подобранная степень не делает модель пригодной вне диапазона train.' },
    ],
    quiz: [
      { q: 'Train RMSE = 0,1, val RMSE = 3,2. Диагноз?', options: ['Переобучение (высокая дисперсия)', 'Недообучение', 'Всё хорошо', 'Утечка в val'], correct: 0, explain: 'Огромный разрыв train/val — классическая высокая дисперсия.' },
      { q: 'Train RMSE = 2,9, val RMSE = 3,0, а цель — 1,0. Что поможет?', options: ['Сложнее модель / новые признаки', 'Больше регуляризации', 'Больше данных того же вида', 'Уменьшить число признаков'], correct: 0, explain: 'Train и val близки и плохи — высокое смещение. Нужна более выразительная модель.' },
      { q: 'PolynomialFeatures(degree=2) на 3 признаках даёт…', options: ['10 признаков', '6 признаков', '9 признаков', '7 признаков'], correct: 0, explain: 'C(3 + 2, 2) = 10: 1, x₁, x₂, x₃, x₁², x₂², x₃², x₁x₂, x₁x₃, x₂x₃.' },
    ],
    cheat: {
      know: [
        r`Ошибка = смещение² + дисперсия + $\sigma^2$.`,
        'Недообучение: обе ошибки высокие и близки. Переобучение: train ≪ val.',
        'Сложность выбирают по минимуму val-ошибки.',
        r`PolynomialFeatures: $\binom{p+d}{d}$ признаков.`,
      ],
      derive: ['bias² и variance по нескольким предсказаниям в точке.', 'Число полиномиальных признаков.'],
    },
    practice: ['bias-var', 'poly-features', 'concept-b4'],
    exercises: ['poly-degree'],
  },

  // ─────────────────────────────── 4.3 подбор ───────────────────────────────
  {
    id: 'tuning',
    block: 'b4',
    title: 'Подбор гиперпараметров: сетка, случайный поиск, Optuna',
    tagline: 'Как не тратить вычисления на неважные гиперпараметры',
    why: r`На работе ты будешь подбирать гиперпараметры почти для каждой модели, а вычислительный бюджет всегда ограничен. На собесе спрашивают: «GridSearch или RandomizedSearch», «как работает Optuna», «почему best_score_ нельзя отчитать как итоговую метрику». В вакансиях Optuna часто упоминают отдельно.`,
    essence: r`**Сетка** перебирает все комбинации заданных значений — понятно, но число комбинаций растёт экспоненциально, и много испытаний тратится на повторы неважных параметров. **Случайный поиск** берёт случайные точки: при том же бюджете он пробует больше разных значений каждого параметра. **Optuna** (по умолчанию TPE) учится на прошлых испытаниях и чаще пробует там, где уже было хорошо. В любом случае оценка — по кросс-валидации на train, а тест — один раз в конце.`,
    sims: ['hp-search'],
    theory: [
      { type: 'h', text: 'Сетка и случайный поиск' },
      { type: 'formula', tex: r`\#\text{обучений GridSearchCV} = \Big(\prod_{j} |\Theta_j|\Big)\cdot k + 1`, caption: r`$|\Theta_j|$ — число значений $j$-го гиперпараметра, $k$ — фолдов, $+1$ — финальный \`refit\` на всём train.` },
      { type: 'formula', tex: r`P(\text{хотя бы одно испытание в лучших } q) = 1 - (1-q)^n`, caption: r`Для случайного поиска это не зависит от размерности пространства: $n = 59$ испытаний дают 95% шанс попасть в лучшие 5%.` },
      { type: 'tip', kind: 'idea', text: r`Почему случайный поиск обычно выигрывает: из нескольких гиперпараметров по-настоящему важны 1–2. Сетка $5\times5$ даёт всего 5 разных значений важного параметра, 25 случайных точек — 25 разных значений.` },
      { type: 'h', text: 'Последовательный поиск: идея TPE' },
      { type: 'formula', tex: r`x_{\text{next}} = \arg\max_x \frac{l(x)}{g(x)}`, caption: r`TPE делит прошедшие испытания на «хорошие» (верхняя доля $\gamma$) и остальные, оценивает их плотности $l(x)$ и $g(x)$ и предлагает точку, где хорошие гуще всего относительно плохих. Это — **идея**; модель ниже — упрощённая иллюстрация, а не реализация Optuna.` },
      { type: 'text', text: r`Масштаб: learning rate, $C$, $\alpha$ подбирают в **логарифмической** шкале (\`loguniform\`, \`log=True\`). Число деревьев бустинга часто не подбирают, а берут из ранней остановки. Optuna умеет **прунинг** — досрочно обрывать явно плохие испытания по промежуточным метрикам.` },
      { type: 'tip', kind: 'trap', text: r`\`best_score_\` — максимум из многих шумных оценок, он смещён вверх. Итоговая метрика — на отложенном тесте или во вложенной (nested) CV, где подбор идёт внутри внешних фолдов.` },
    ],
    code: [
      {
        caption: 'GridSearchCV и RandomizedSearchCV (работает в браузере)',
        src: `from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from scipy.stats import loguniform

grid = GridSearchCV(SVC(), {"C": [0.1, 1, 10, 100], "gamma": [1e-3, 1e-2, 1e-1]}, cv=5, n_jobs=-1)
grid.fit(X_train, y_train)
grid.best_params_, grid.best_score_            # best_score_ — оптимистичная оценка

rnd = RandomizedSearchCV(SVC(), {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-4, 1)},
                         n_iter=30, cv=5, random_state=0, n_jobs=-1)
rnd.fit(X_train, y_train)
rnd.score(X_test, y_test)                      # тест — один раз, в конце`,
      },
      { caption: 'Запусти локально: examples/optuna_local.py (Optuna нет в Pyodide)', src: optunaScript.trimEnd() },
    ],
    fails: [
      { title: 'Сетка из 6 параметров по 5 значений', text: '15 625 комбинаций × 5 фолдов. Для больших пространств — случайный поиск или Optuna с ограниченным числом испытаний.' },
      { title: 'Линейная шкала для learning rate', text: '`np.linspace(0.0001, 1, 10)` почти все значения ставит выше 0,1. Нужна `np.logspace(-4, 0, 10)` или `loguniform`.' },
      { title: 'Оптимум на краю сетки', text: 'Если лучшее значение — крайнее в сетке, настоящий оптимум, скорее всего, за ней. Расширь диапазон.' },
      { title: 'Подбор по тесту', text: 'Перебор вариантов «по тесту» превращает тест в валидацию — и честной оценки не остаётся вовсе.' },
    ],
    quiz: [
      { q: 'GridSearchCV: 4 × 3 значения, cv=5, refit=True. Сколько обучений?', options: ['61', '60', '12', '17'], correct: 0, explain: '12 комбинаций × 5 фолдов + 1 refit.' },
      { q: 'Какую шкалу выбрать для C у SVM от 0,001 до 1000?', options: ['Логарифмическую', 'Линейную', 'Только целые', 'Не важно'], correct: 0, explain: 'Значения меняются на порядки — равномерно по логарифму.' },
      { q: 'Чем TPE отличается от случайного поиска?', options: ['Выбирает новые точки с учётом результатов прошлых испытаний', 'Перебирает все комбинации', 'Использует градиент метрики', 'Ничем'], correct: 0, explain: 'Он моделирует, где «хорошие» испытания гуще, и семплирует туда чаще.' },
    ],
    cheat: {
      know: [
        r`Обучений GridSearchCV $= \prod|\Theta_j|\cdot k + 1$.`,
        r`Случайный поиск: $1 - (1-q)^n$; 59 испытаний → 95% попасть в топ-5%.`,
        'TPE: максимизирует l(x)/g(x) — плотность хороших к плохим.',
        'lr, C, α — лог-шкала; best_score_ оптимистичен.',
      ],
      derive: ['Сколько испытаний случайного поиска нужно для заданной вероятности.'],
    },
    practice: ['cv-fits', 'random-search', 'concept-b4'],
    exercises: ['grid-search'],
  },

  // ─────────────────────────────── 4.4 Pipeline ───────────────────────────────
  {
    id: 'pipeline',
    block: 'b4',
    title: 'Pipeline и утечка данных',
    tagline: 'Почему вся предобработка должна жить внутри кросс-валидации',
    why: r`Утечка данных — главная причина, по которой модель «блестит» на валидации и проваливается в проде. Pipeline — стандартный способ её избежать и заодно сделать код воспроизводимым: одна и та же цепочка преобразований на обучении и на прогнозе. На собесе: «что такое утечка, приведи примеры», «зачем Pipeline».`,
    essence: r`Любой шаг, который **учится на данных** — скейлер (среднее и разброс), заполнение пропусков, отбор признаков, кодирование категорий по таргету, — должен видеть только train. Если сделать его один раз на всём датасете и потом запустить CV, информация из валидационных фолдов уже «протекла» в признаки. Нагляднее всего с отбором признаков на чистом шуме: выбери «лучшие» признаки по всем данным — и CV покажет качество выше случайного там, где его нет. **Pipeline** склеивает предобработку и модель в один объект, и CV обучает его целиком на каждом фолде.`,
    sims: ['leakage'],
    theory: [
      { type: 'h', text: 'Что такое утечка' },
      { type: 'text', text: r`**Утечка** — когда при обучении или оценке модель получает информацию, которой не будет в момент реального прогноза. Два вида: **утечка через предобработку** (статистики val/test попали в преобразования train) и **утечка таргета** (признак содержит сам ответ или то, что известно только после него: «дата закрытия договора» в задаче оттока, «назначенное лечение» в задаче диагноза).` },
      { type: 'h', text: 'Почему отбор признаков до CV врёт' },
      { type: 'formula', tex: r`\max_{j=1..d} |\hat\rho(x_j, y)| \approx \sqrt{\frac{2\ln d}{n}}\quad(\text{все } x_j \text{ — шум})`, caption: r`При $d = 2000$ шумовых признаков и $n = 60$ лучшие «корреляции» — около 0,5. Отобранные на всех данных, они «предсказывают» и val-фолды, потому что отбирались в том числе по ним.` },
      { type: 'h', text: 'Pipeline' },
      { type: 'formula', tex: r`\text{Pipeline}(T_1, \dots, T_m, \text{model}).\mathrm{fit}(X) :\; T_1.\mathrm{fit\_transform} \to \dots \to \text{model}.\mathrm{fit}`, caption: r`На \`predict\` — только \`transform\` у всех шагов. Внутри \`cross_val_score\`/\`GridSearchCV\` весь Pipeline заново обучается на каждом train-фолде.` },
      { type: 'text', text: r`\`ColumnTransformer\` — разные преобразования для разных столбцов (числа — скейлер, категории — one-hot), всё внутри одного Pipeline. Гиперпараметры шагов подбираются через \`имяшага__параметр\`: \`{"select__k": [5, 10], "clf__C": [0.1, 1]}\`.` },
      { type: 'tip', kind: 'trap', text: 'Признак-«утечка» не ловится ни Pipeline, ни CV: он честно есть и в train, и в val. Подозрительно высокая метрика и признак с огромной важностью — повод спросить: «а будет ли этот признак известен в момент прогноза?»' },
    ],
    code: [
      {
        caption: 'Утечка и честная оценка на чистом шуме',
        src: `import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 2000))
y = rng.integers(0, 2, 60)                            # таргет не связан с X вообще

X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)       # утечка: отбор по всем данным
cross_val_score(LogisticRegression(), X_sel, y, cv=5).mean()   # 0.95 — иллюзия

pipe = Pipeline([("select", SelectKBest(f_classif, k=20)), ("clf", LogisticRegression())])
cross_val_score(pipe, X, y, cv=5).mean()                       # 0.5 — правда`,
      },
      {
        caption: 'ColumnTransformer + Pipeline + GridSearchCV',
        src: `from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
search = GridSearchCV(pipe, {"clf__C": [0.01, 0.1, 1, 10]}, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)          # предобработка учится заново на каждом фолде`,
      },
    ],
    fails: [
      { title: '`scaler.fit(X)` до разбиения', text: 'Классика. Для скейлера эффект часто небольшой, но та же ошибка с отбором признаков или target encoding даёт огромную иллюзию качества.' },
      { title: 'Заполнение пропусков средним по всему датасету', text: 'Тоже утечка: в среднее попали значения из val/test. SimpleImputer — внутрь Pipeline.' },
      { title: 'Признаки «из будущего»', text: 'Агрегаты, посчитанные по всему периоду (включая даты после прогноза), статусы, которые проставляются после события. Проверяй, когда каждый признак становится известен.' },
      { title: 'Дубликаты в train и test', text: 'Одинаковые строки (или почти одинаковые снимки) по обе стороны разбиения — модель просто вспоминает ответ. Дедупликация до разбиения или групповое разбиение.' },
    ],
    quiz: [
      { q: 'Какой из шагов НЕ создаёт утечку, если сделать его до CV?', options: ['Удаление столбца-идентификатора', 'StandardScaler.fit на всех данных', 'SelectKBest по таргету на всех данных', 'Target encoding по всем данным'], correct: 0, explain: 'Удаление столбца ничему не «учится» на данных. Остальные шаги используют статистики (а два последних — ещё и таргет) всех фолдов.' },
      { q: 'Как назвать параметр C шага "clf" в сетке GridSearchCV для Pipeline?', options: ['clf__C', 'clf.C', 'C', 'clf_C'], correct: 0, explain: 'Имя шага + два подчёркивания + имя параметра.' },
      { q: 'Модель оттока: ROC-AUC 0,99 на валидации, главный признак — «число дней до закрытия договора». Что это?', options: ['Утечка таргета: признак известен только после ухода', 'Отличная модель', 'Переобучение по глубине', 'Проблема масштаба'], correct: 0, explain: 'В момент прогноза этого признака нет. Его нужно убрать и перепроверить метрику.' },
    ],
    cheat: {
      know: [
        'Всё, что учится на данных (скейлер, импьютер, отбор, кодирование), — внутри Pipeline и CV.',
        'Утечка таргета — признак, недоступный в момент прогноза; CV её не ловит.',
        r`Параметры шагов: \`шаг__параметр\`.`,
        'ColumnTransformer — разные преобразования для числовых и категориальных столбцов.',
      ],
      derive: ['Почему отбор признаков на всех данных даёт accuracy выше 0,5 на чистом шуме.'],
    },
    practice: ['concept-b4'],
    exercises: ['pipeline-cv'],
  },
];
