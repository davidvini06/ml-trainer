/** Главы блока 5: kNN, SVM, кластеризация, PCA, кодирование категорий. */
import type { Chapter } from './chapters';

const r = (s: TemplateStringsArray, ...v: unknown[]) => String.raw(s, ...v).replace(/\\`/g, '`');

export const B5_CHAPTERS: Chapter[] = [
  // ─────────────────────────────── 5.1 kNN ───────────────────────────────
  {
    id: 'knn',
    block: 'b5',
    title: 'kNN: метод ближайших соседей',
    tagline: 'Модель без обучения: «скажи мне, кто твои соседи»',
    why: r`kNN — самый простой бейзлайн и хороший способ понять, что такое «близость» объектов. На нём видны масштабирование признаков, проклятие размерности и компромисс смещения и дисперсии через одну ручку $k$. Те же соседи лежат в основе рекомендаций и поиска похожих (векторные базы, эмбеддинги). На собесе спрашивают: «что будет при k = 1», «почему нужен скейлинг», «сложность предсказания».`,
    essence: r`Обучения нет — модель просто запоминает train. Чтобы предсказать новую точку, находим $k$ ближайших объектов и голосуем их метками (в регрессии — усредняем). Маленькое $k$ — граница повторяет каждую точку и шум (дисперсия), большое — сглаживает всё до самого частого класса (смещение). Результат целиком зависит от того, как считать расстояние: признаки нужно привести к одному масштабу.`,
    sims: ['knn-boundary'],
    theory: [
      { type: 'h', text: 'Предсказание' },
      { type: 'formula', tex: r`\hat y(x) = \arg\max_c \sum_{i \in N_k(x)} [y_i = c],\qquad \hat y_{\text{рег}}(x) = \frac1k\sum_{i\in N_k(x)} y_i`, caption: r`$N_k(x)$ — индексы $k$ ближайших объектов train. Вероятность класса в sklearn — доля голосов: \`predict_proba\`.` },
      { type: 'formula', tex: r`L_2(a, b) = \sqrt{\textstyle\sum_j (a_j - b_j)^2},\qquad L_1(a, b) = \textstyle\sum_j |a_j - b_j|`, caption: r`В sklearn — \`metric="minkowski"\` с \`p=2\` (по умолчанию) или \`p=1\`. Окрестность в $L_2$ — круг, в $L_1$ — ромб.` },
      { type: 'text', text: r`\`weights="distance"\` — голос соседа с весом $1/d$: ближние важнее. Сложность: обучение $O(1)$, предсказание — $O(nd)$ на точку полным перебором; KD-дерево и Ball tree ускоряют поиск в малой размерности, для эмбеддингов используют приближённый поиск (ANN).` },
      { type: 'tip', kind: 'trap', text: r`Проклятие размерности: при сотнях признаков расстояния до ближайшего и самого дальнего соседа почти равны, и «соседство» теряет смысл. kNN хорош на малой размерности или на хороших эмбеддингах.` },
    ],
    code: [
      {
        caption: 'kNN в sklearn — всегда с масштабированием',
        src: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
search = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 11, 21, 51],
                             "kneighborsclassifier__weights": ["uniform", "distance"]}, cv=5)
search.fit(X_train, y_train)`,
      },
      {
        caption: 'kNN на numpy',
        src: `def knn_predict(X_train, y_train, X_query, k):
    d = ((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(-1)   # (q, n) квадраты расстояний
    nb = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.array([np.bincount(y_train[row]).argmax() for row in nb])`,
      },
    ],
    fails: [
      { title: 'Без масштабирования', text: 'Признак в тысячах (доход) полностью заглушает признак в единицах (возраст). StandardScaler или MinMaxScaler — внутри Pipeline.' },
      { title: 'k выбрали по train', text: 'При k = 1 train-accuracy = 100% всегда. k выбирают кросс-валидацией.' },
      { title: 'Чётное k в бинарной задаче', text: 'Ничьи голосов разрешаются в пользу меньшей метки — систематический перекос. Берут нечётное k или weights="distance".' },
      { title: 'Большие данные в проде', text: 'Каждое предсказание — проход по всему train. На миллионах объектов нужен индекс (FAISS, HNSW) или другая модель.' },
    ],
    quiz: [
      { q: 'Train-accuracy kNN при k = 1 (без дубликатов с разными метками)?', options: ['100%', 'Около 50%', 'Зависит от метрики', 'Около доли большего класса'], correct: 0, explain: 'Каждая точка — сама себе ближайший сосед.' },
      { q: 'Что будет при k = n (все объекты train)?', options: ['Всегда предсказывается самый частый класс', 'Переобучение', 'Граница станет рваной', 'Ошибка'], correct: 0, explain: 'Все точки голосуют за всех — получается константа.' },
      { q: 'Расстояния L1 и L2 между (0, 0) и (3, 4)?', options: ['7 и 5', '5 и 7', '7 и 7', '25 и 5'], correct: 0, explain: '|3| + |4| = 7; √(9 + 16) = 5.' },
    ],
    cheat: {
      know: ['Голосование k ближайших; регрессия — среднее.', 'Малое k — дисперсия, большое — смещение.', 'Скейлинг обязателен; проклятие размерности.', 'Предсказание O(nd) на точку.'],
      derive: ['Предсказание kNN для точки по таблице соседей.', 'Расстояния L1 и L2.'],
    },
    practice: ['knn-vote', 'knn-metric', 'concept-b5'],
    exercises: ['knn-predict'],
  },

  // ─────────────────────────────── 5.2 SVM ───────────────────────────────
  {
    id: 'svm',
    block: 'b5',
    title: 'SVM: максимальный зазор (идея)',
    tagline: 'Разделить классы как можно более широкой полосой',
    why: r`SVM — классика собеседований: «что такое опорные векторы», «что делает C», «зачем ядра». Сейчас её используют реже бустинга, но идеи живы: hinge loss, зазор, kernel trick и то, что решение зависит только от части объектов.`,
    essence: r`Если классы можно разделить прямой, таких прямых бесконечно много. SVM выбирает ту, что проходит посередине **самой широкой полосы** без точек. Полосу определяют несколько точек на её краях — **опорные векторы**; остальные можно удалить, и решение не изменится. Если без нарушений не обойтись, точкам разрешают заходить в полосу за штраф: $C$ решает, что важнее — широкая полоса или мало нарушений. Ядра позволяют строить кривую границу, считая лишь «похожесть» пар точек.`,
    sims: ['svm-margin'],
    theory: [
      { type: 'h', text: 'Задача с мягким зазором' },
      { type: 'formula', tex: r`\min_{w,\,b,\,\xi}\ \frac12\|w\|^2 + C\sum_{i}\xi_i\quad\text{при}\quad y_i(w^\top x_i + b) \ge 1 - \xi_i,\ \ \xi_i \ge 0`, caption: r`$y_i \in \{-1, +1\}$. Полоса — между прямыми $w^\top x + b = \pm1$, её ширина $2/\|w\|$: минимизировать $\|w\|$ — значит расширять полосу.` },
      { type: 'formula', tex: r`\text{то же самое:}\quad \min_{w,b}\ \frac12\|w\|^2 + C\sum_i \max\big(0,\ 1 - y_i(w^\top x_i + b)\big)`, caption: r`**Hinge loss** $\max(0, 1 - yf)$: ноль за правильно классифицированные точки за краем полосы, линейный штраф за остальные. Сравни с логистической потерей $\log(1 + e^{-yf})$ — она штрафует всех понемногу.` },
      { type: 'h', text: 'Опорные векторы и двойственная задача' },
      { type: 'formula', tex: r`w = \sum_i \alpha_i y_i x_i,\qquad 0 \le \alpha_i \le C`, caption: r`Решение — комбинация точек с $\alpha_i > 0$, это и есть опорные векторы: на краю полосы ($0 < \alpha_i < C$) или внутри неё / с ошибкой ($\alpha_i = C$). sklearn \`SVC\` решает двойственную задачу алгоритмом SMO (libsvm).` },
      { type: 'h', text: 'Ядра — одной картинкой' },
      { type: 'formula', tex: r`f(x) = \sum_i \alpha_i y_i\, K(x_i, x) + b,\qquad K_{\text{RBF}}(x, x') = e^{-\gamma\|x - x'\|^2}`, caption: r`В двойственной задаче данные входят только через скалярные произведения — их заменяют ядром $K$. Это неявный переход в пространство признаков, где классы разделимы гиперплоскостью (kernel trick). $\gamma$ — «радиус влияния» точки: большой $\gamma$ даёт рваную границу.` },
      { type: 'tip', kind: 'idea', text: r`$C$ — обратная сила регуляризации (как в \`LogisticRegression\`): большой $C$ — узкая полоса и подгонка под каждую точку, малый — широкая полоса, больше нарушений, проще модель.` },
    ],
    code: [
      {
        caption: 'Линейная и RBF SVM в sklearn',
        src: `from sklearn.svm import SVC, LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

lin = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0)).fit(X, y)
svc = lin[-1]
svc.coef_, svc.intercept_         # w и b
svc.support_                      # индексы опорных векторов
2 / np.linalg.norm(svc.coef_)     # ширина полосы (в масштабированных признаках)

rbf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma=0.5)).fit(X, y)
# вероятностей по умолчанию нет: decision_function или SVC(probability=True) / CalibratedClassifierCV`,
      },
    ],
    fails: [
      { title: 'Без масштабирования', text: 'Зазор измеряется в евклидовой метрике — как и kNN, SVM чувствительна к масштабу признаков.' },
      { title: 'SVC на сотнях тысяч строк', text: 'Ядерная SVM обучается за O(n²)–O(n³) по памяти и времени. Для больших данных — LinearSVC/SGDClassifier(loss="hinge") или бустинг.' },
      { title: 'decision_function как вероятность', text: 'Это расстояние со знаком, а не вероятность. Нужна калибровка (probability=True или CalibratedClassifierCV).' },
      { title: 'Огромные C и γ', text: 'RBF с большими γ и C запоминает train: граница обходит каждую точку, на val — провал. Подбирай оба по CV в лог-шкале.' },
    ],
    quiz: [
      { q: 'w = (3, 4). Ширина полосы?', options: ['0,4', '0,2', '5', '2,5'], correct: 0, explain: '2/‖w‖ = 2/5.' },
      { q: 'Удалили из train точку с α = 0. Что изменится?', options: ['Ничего', 'Полоса станет шире', 'Изменится b', 'Нужно заново подбирать C'], correct: 0, explain: 'Решение определяется только опорными векторами (α > 0).' },
      { q: 'Hinge loss точки с y = +1 и f(x) = 0,3?', options: ['0,7', '0', '1,3', '0,3'], correct: 0, explain: 'max(0, 1 − 0,3) = 0,7: точка внутри полосы.' },
    ],
    cheat: {
      know: [r`$\min \frac12\|w\|^2 + C\sum\xi_i$; ширина $2/\|w\|$.`, r`Hinge: $\max(0, 1 - yf)$.`, 'Опорные векторы — α > 0; w = Σ αᵢyᵢxᵢ.', 'Ядро: f(x) = Σ αᵢyᵢK(xᵢ, x) + b; RBF, γ.'],
      derive: ['Ширина полосы и hinge loss точки по w, b.'],
    },
    practice: ['svm-margin', 'concept-b5'],
    exercises: ['svm-margin'],
  },

  // ─────────────────────────────── 5.3 кластеризация ───────────────────────────────
  {
    id: 'clustering',
    block: 'b5',
    title: 'Кластеризация: k-means и DBSCAN',
    tagline: 'Группы без меток: центры против плотности',
    why: r`Сегментация клиентов, группировка товаров и текстов, поиск аномалий: меток часто нет, а структуру найти хочется. На собесе спрашивают: «как работает k-means и почему он сходится», «как выбрать k», «когда DBSCAN лучше».`,
    essence: r`**k-means** повторяет два шага: каждую точку — к ближайшему центру, каждый центр — в среднее своих точек. Оба шага уменьшают инерцию (сумму квадратов расстояний до центров), поэтому алгоритм сходится, но к локальному минимуму: результат зависит от старта. Кластеры получаются «шарами» примерно одного размера. **DBSCAN** ищет плотные области: точка с достаточно многими соседями в радиусе $\varepsilon$ — ядро, ядра-соседи сливаются в кластер, а одиночки — шум. Форма кластеров любая, число $k$ задавать не нужно.`,
    sims: ['kmeans-steps', 'dbscan'],
    theory: [
      { type: 'h', text: 'k-means' },
      { type: 'formula', tex: r`J = \sum_{i=1}^{n} \|x_i - \mu_{c(i)}\|^2 \;\to\; \min`, caption: r`Инерция (\`inertia_\`). Шаг назначения минимизирует $J$ по $c(i)$ при фиксированных центрах, шаг пересчёта $\mu_j = \text{mean}\{x_i : c(i) = j\}$ — по центрам при фиксированных метках. $J$ не растёт ⇒ сходимость за конечное число шагов.` },
      { type: 'text', text: r`**k-means++**: первый центр случаен, каждый следующий выбирается с вероятностью $\propto$ квадрату расстояния до ближайшего уже выбранного — центры разносятся по данным. \`n_init\` запусков, берётся лучший по инерции. Выбор $k$: «локоть» на графике $J(k)$, силуэт, смысл задачи. Сама инерция с ростом $k$ всегда падает.` },
      { type: 'h', text: 'DBSCAN' },
      { type: 'formula', tex: r`N_\varepsilon(x) = \{x' : \|x - x'\| \le \varepsilon\},\qquad x\ \text{— ядро} \iff |N_\varepsilon(x)| \ge \text{min\_samples}`, caption: r`Сама точка входит в свою окрестность. **Граничная** точка — не ядро, но в окрестности ядра; **шум** — остальные (метка $-1$). Кластер — компонента связности ядер плюс их граничные точки.` },
      { type: 'tip', kind: 'hack', text: r`Подбор $\varepsilon$: отсортируй расстояния до $k$-го соседа ($k$ = min_samples) и найди «колено» кривой. Признаки — в одном масштабе, иначе $\varepsilon$ бессмыслен.` },
    ],
    code: [
      {
        caption: 'k-means: выбор k и DBSCAN',
        src: `from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(k, round(km.inertia_, 1), round(silhouette_score(X, km.labels_), 3))

db = DBSCAN(eps=0.3, min_samples=5).fit(X)
labels = db.labels_                     # -1 — шум
n_clusters = labels.max() + 1`,
      },
      {
        caption: 'Один шаг k-means на numpy',
        src: `def kmeans_step(X, centers):
    d = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = d.argmin(1)
    new = np.array([X[labels == j].mean(0) if (labels == j).any() else centers[j]
                    for j in range(len(centers))])
    return labels, new`,
      },
    ],
    fails: [
      { title: 'k выбрали по минимуму инерции', text: 'Инерция монотонно падает с k и равна 0 при k = n. Смотри на излом и силуэт.' },
      { title: 'k-means на «полумесяцах»', text: 'Кластеры k-means — выпуклые области вокруг центров. Невыпуклые формы — DBSCAN, спектральная или агломеративная кластеризация.' },
      { title: 'Разный масштаб признаков', text: 'Как и в kNN, расстояния доминирует один признак. Стандартизуй перед кластеризацией.' },
      { title: 'Один запуск с random init', text: 'Плохой старт — плохой локальный минимум. k-means++ и n_init > 1.' },
    ],
    quiz: [
      { q: 'Точки 1, 2, 9, 10 на прямой; центры 0 и 4. Где центры после одного шага?', options: ['1,5 и 9,5', '0 и 4', '1 и 10', '5,5 и 5,5'], correct: 0, explain: 'К центру 0: {1, 2} → 1,5; к центру 4: {9, 10} → 9,5.' },
      { q: 'DBSCAN: у точки 2 соседа в радиусе ε (включая её), min_samples = 3, и один из соседей — ядро. Тип точки?', options: ['Граничная', 'Ядро', 'Шум', 'Не определён'], correct: 0, explain: 'Не ядро (2 < 3), но в окрестности ядра.' },
      { q: 'Почему k-means всегда сходится?', options: ['Каждый шаг не увеличивает инерцию, а разбиений конечное число', 'Потому что центры случайны', 'Из-за k-means++', 'Он не всегда сходится'], correct: 0, explain: 'Монотонность J и конечное число назначений — значит, через конечное число шагов назначения стабилизируются.' },
    ],
    cheat: {
      know: ['k-means: назначение ↔ пересчёт; минимизирует инерцию; локальный минимум.', 'k-means++ и n_init.', 'DBSCAN: core (|N_ε| ≥ min_samples), border, noise (−1).', 'k — локоть/силуэт; DBSCAN — произвольные формы.'],
      derive: ['Новые центры и инерция после шага.', 'Тип точки DBSCAN по окрестностям.'],
    },
    practice: ['kmeans-step', 'dbscan-kind', 'concept-b5'],
    exercises: ['kmeans-step'],
  },

  // ─────────────────────────────── 5.4 PCA ───────────────────────────────
  {
    id: 'pca',
    block: 'b5',
    title: 'PCA: метод главных компонент',
    tagline: 'Повернуть систему координат так, чтобы первые оси несли больше всего дисперсии',
    why: r`PCA сжимает данные, убирает коррелированные признаки, позволяет нарисовать многомерные данные на плоскости и ускоряет модели. Это прямое применение линейной алгебры: собственные векторы и SVD. На собесе: «что такое главные компоненты», «как выбрать число компонент», «связь с SVD», «нужно ли масштабировать».`,
    essence: r`Центрируем данные и ищем направление, вдоль которого точки разбросаны сильнее всего, — это первая главная компонента. Вторая — самое «разбросанное» направление, перпендикулярное первой, и так далее. Оказывается, это собственные векторы ковариационной матрицы, а собственные значения — дисперсии вдоль них. Оставив первые несколько компонент, мы теряем меньше всего информации (в смысле квадратичной ошибки восстановления).`,
    sims: ['pca-2d', 'pca-3d'],
    theory: [
      { type: 'h', text: 'Ковариация и собственные векторы' },
      { type: 'formula', tex: r`\Sigma = \frac{1}{n-1}\,X_c^\top X_c,\qquad \Sigma v_j = \lambda_j v_j,\quad \lambda_1 \ge \lambda_2 \ge \dots`, caption: r`$X_c$ — центрированные данные. $v_1$ максимизирует дисперсию проекции $v^\top\Sigma v$ при $\|v\| = 1$, и эта дисперсия равна $\lambda_1$.` },
      { type: 'formula', tex: r`\text{EVR}_j = \frac{\lambda_j}{\sum_k \lambda_k},\qquad z = V_k^\top (x - \mu),\qquad \hat x = \mu + V_k z`, caption: r`Доля объяснённой дисперсии (\`explained_variance_ratio_\`), проекция на $k$ компонент и восстановление. $\sum_k\lambda_k = \operatorname{tr}\Sigma$ — общая дисперсия.` },
      { type: 'formula', tex: r`\lambda_{1,2} = \frac{a + c}{2} \pm \sqrt{\Big(\frac{a - c}{2}\Big)^2 + b^2}\quad\text{для}\quad \Sigma = \begin{pmatrix} a & b\\ b & c\end{pmatrix}`, caption: 'Собственные значения 2×2 ковариации — по формуле, без вычислителя.' },
      { type: 'h', text: 'Связь с SVD' },
      { type: 'formula', tex: r`X_c = U S V^\top \;\Rightarrow\; \Sigma = V\,\frac{S^2}{n-1}\,V^\top,\qquad \lambda_j = \frac{s_j^2}{n-1}`, caption: r`sklearn считает PCA через SVD центрированной матрицы — устойчивее, чем явная ковариация. Знак компоненты произволен; sklearn фиксирует его (\`svd_flip\`).` },
      { type: 'tip', kind: 'trap', text: 'PCA центрирует данные сам, но не масштабирует. Если признаки в разных единицах — сначала StandardScaler, иначе PC1 ≈ признак с наибольшей дисперсией. И PCA ничего не знает о таргете: направление максимальной дисперсии не обязано быть полезным для предсказания.' },
    ],
    code: [
      {
        caption: 'PCA в sklearn и руками',
        src: `from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Xs = StandardScaler().fit_transform(X)
pca = PCA(n_components=0.95).fit(Xs)      # столько компонент, чтобы объяснить 95%
pca.n_components_, pca.explained_variance_ratio_.cumsum()
Z = pca.transform(Xs)

# то же через собственные векторы
C = np.cov(Xs, rowvar=False)              # ddof = 1
lam, V = np.linalg.eigh(C)                # по возрастанию!
lam, V = lam[::-1], V[:, ::-1]`,
      },
    ],
    fails: [
      { title: 'PCA без масштабирования', text: 'Признак в рублях «съедает» PC1. Стандартизуй признаки в разных единицах.' },
      { title: 'PCA на всём датасете до CV', text: 'Это тоже обучаемое преобразование — утечка, как со скейлером. PCA — шаг Pipeline.' },
      { title: 'Интерпретация компонент как признаков', text: 'PC — смесь всех исходных признаков; знак произволен. «PC1 = доход» — почти всегда неправда.' },
      { title: 'np.linalg.eigh возвращает значения по возрастанию', text: 'Забыли развернуть — взяли компоненты с наименьшей дисперсией.' },
    ],
    quiz: [
      { q: 'Σ = diag(9, 1). Доля дисперсии PC1?', options: ['0,9', '0,75', '0,5', '0,1'], correct: 0, explain: 'λ = 9 и 1; 9/10.' },
      { q: 'Чему равна сумма собственных значений ковариации?', options: ['Сумме дисперсий признаков (следу Σ)', 'Числу признаков', '1', 'Определителю Σ'], correct: 0, explain: 'След не меняется при повороте базиса.' },
      { q: 'Связь сингулярных чисел X_c и собственных значений Σ?', options: ['λ = s²/(n − 1)', 'λ = s', 'λ = √s', 'Связи нет'], correct: 0, explain: 'X_cᵀX_c = V S² Vᵀ.' },
    ],
    cheat: {
      know: [r`Σ = X_cᵀX_c/(n − 1); $\Sigma v = \lambda v$.`, 'EVR = λⱼ/Σλ; n_components=0.95.', r`SVD: $\lambda = s^2/(n-1)$.`, 'Масштабируй; PCA — внутри Pipeline.'],
      derive: ['Собственные значения 2×2 и доля дисперсии.', 'Сколько компонент для заданной доли.'],
    },
    practice: ['pca-eig', 'pca-k', 'concept-b5'],
    exercises: ['pca-eig'],
  },

  // ─────────────────────────────── 5.5 кодирование ───────────────────────────────
  {
    id: 'encoding',
    block: 'b5',
    title: 'Кодирование категориальных признаков',
    tagline: 'One-hot, target encoding и как не устроить утечку',
    why: r`Почти в каждой табличной задаче есть категории: город, тариф, категория товара. От того, как их закодировать, зависят качество и честность валидации. На собесе: «one-hot или target encoding», «что делать с высокой кардинальностью», «почему target encoding течёт».`,
    essence: r`**One-hot** превращает категорию в набор столбцов 0/1 — честно, но при тысячах значений таблица раздувается, а редкие категории почти не обучаются. **Target encoding** заменяет категорию средним таргетом по ней — один столбец, зато легко утечь: у категории из одной строки «среднее» — это её собственный ответ, и модель запоминает его. Лечение: **сглаживание** к общему среднему (редкие категории тянутся к prior) и **out-of-fold**: значение для строки считается по данным без её фолда.`,
    sims: ['target-encoding'],
    theory: [
      { type: 'h', text: 'One-hot' },
      { type: 'text', text: r`Признак с $c$ значениями → $c$ бинарных столбцов (или $c - 1$ при \`drop="first"\` — для линейной модели без регуляризации, чтобы столбцы не были линейно зависимы со свободным членом). \`handle_unknown="ignore"\` — новое значение в проде даёт строку из нулей. Для деревьев и бустинга с низкой кардинальностью — нормально; при высокой — разреженно и медленно.` },
      { type: 'h', text: 'Target encoding со сглаживанием' },
      { type: 'formula', tex: r`\text{TE}(c) = \frac{\sum_{i:\,x_i = c} y_i + m\cdot\text{prior}}{n_c + m},\qquad \text{prior} = \bar y`, caption: r`$m$ — сила сглаживания: при $n_c \gg m$ получается среднее по категории, при $n_c \ll m$ — prior. В sklearn — \`TargetEncoder(smooth=m)\` (по умолчанию \`smooth="auto"\` — эмпирический Байес).` },
      { type: 'h', text: 'Out-of-fold' },
      { type: 'text', text: r`На train значение для строки из фолда $k$ считают по таблице, построенной на остальных фолдах; на test — по таблице со всего train. \`TargetEncoder.fit_transform\` делает это сам (cross fitting), а \`fit(...).transform(...)\` на том же train — нет: это и есть утечка. CatBoost решает ту же проблему упорядоченными статистиками (ordered target statistics, глава 3.4).` },
      { type: 'tip', kind: 'trap', text: 'Признак-идентификатор (id клиента, номер заказа) с target encoding — почти гарантированная утечка: у каждого id одна-две строки, и encoding ≈ таргет.' },
    ],
    code: [
      {
        caption: 'One-hot и TargetEncoder в Pipeline',
        src: `from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pre = ColumnTransformer([
    ("low", OneHotEncoder(handle_unknown="ignore"), ["tariff", "region"]),     # мало значений
    ("high", TargetEncoder(smooth="auto"), ["city", "device_model"]),          # тысячи значений
    ("num", StandardScaler(), num_cols),
])
pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
# внутри fit Pipeline вызывает TargetEncoder.fit_transform — out-of-fold на train`,
      },
      {
        caption: 'Target encoding со сглаживанием руками',
        src: `def target_encode(cat_train, y_train, cat_apply, m):
    prior = y_train.mean()
    df = pd.DataFrame({"c": cat_train, "y": y_train}).groupby("c")["y"].agg(["sum", "count"])
    table = (df["sum"] + m * prior) / (df["count"] + m)
    return pd.Series(cat_apply).map(table).fillna(prior).to_numpy()`,
      },
    ],
    fails: [
      { title: 'fit_transform против fit().transform()', text: 'У TargetEncoder это разные вещи: первое — out-of-fold, второе — утечка на train. В Pipeline всё правильно автоматически.' },
      { title: 'Target encoding без сглаживания', text: 'Категория из 1–2 строк получает значение 0 или 1 — модель запоминает таргет.' },
      { title: 'One-hot для id', text: 'Десятки тысяч столбцов, по строке на столбец — никакой обобщающей силы. Либо убрать, либо агрегаты, либо частотное кодирование.' },
      { title: 'Новые категории в проде', text: 'OneHotEncoder без handle_unknown упадёт; таблица target encoding должна возвращать prior для неизвестных.' },
    ],
    quiz: [
      { q: 'Категория встречается 2 раза, оба y = 1; prior = 0,2; m = 8. TE со сглаживанием?', options: ['0,36', '1', '0,2', '0,6'], correct: 0, explain: '(2 + 8·0,2)/(2 + 8) = 3,6/10.' },
      { q: 'Три признака с 4, 3 и 5 значениями, OneHotEncoder(drop="first"). Столбцов?', options: ['9', '12', '3', '60'], correct: 0, explain: '(4 − 1) + (3 − 1) + (5 − 1).' },
      { q: 'Что делает out-of-fold target encoding?', options: ['Для строки считает статистику без её фолда — модель не видит свой таргет в признаке', 'Удаляет редкие категории', 'Кодирует только test', 'Делает one-hot'], correct: 0, explain: 'Так значение признака для строки не зависит от её собственного y.' },
    ],
    cheat: {
      know: ['One-hot: c столбцов (c − 1 с drop="first"); handle_unknown.', r`TE: $(\sum y + m\cdot\text{prior})/(n_c + m)$.`, 'Out-of-fold на train; TargetEncoder.fit_transform.', 'Высокая кардинальность → TE/частоты/CatBoost.'],
      derive: ['TE со сглаживанием по счётчикам.', 'Число столбцов после one-hot.'],
    },
    practice: ['target-enc', 'onehot-cols', 'concept-b5'],
    exercises: ['target-encoding'],
  },
];
