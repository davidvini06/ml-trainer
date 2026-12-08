/** Главы блока 6 (опционально): MLP, backprop, активации, оптимизаторы, softmax и cross-entropy. */
import type { Chapter } from './chapters';

const r = (s: TemplateStringsArray, ...v: unknown[]) => String.raw(s, ...v).replace(/\\`/g, '`');

export const B6_CHAPTERS: Chapter[] = [
  // ─────────────────────────────── 6.1 MLP ───────────────────────────────
  {
    id: 'mlp',
    block: 'b6',
    title: 'Перцептрон и MLP',
    tagline: 'Нейрон — это логистическая регрессия; слой нейронов строит новые признаки',
    why: r`Нейросети — основа работы с текстом, изображениями и звуком, а MLP — их простейший кирпич. Понимая MLP, ты понимаешь, что происходит внутри любой большой сети: линейный слой, нелинейность, повторить. На собесе спрашивают: «почему нужна нелинейность», «сколько параметров у сети», «как инициализировать веса».`,
    essence: r`Один нейрон — это $\sigma(w^\top x + b)$, то есть логистическая регрессия: он проводит одну прямую. XOR одной прямой не разделить. Скрытый слой из нескольких нейронов проводит несколько прямых и выдаёт новые признаки — «по какую сторону какой прямой лежит точка». В этих признаках задача уже линейно разделима, и выходной нейрон её решает. Без нелинейных активаций всё схлопывается обратно в одну линейную модель.`,
    sims: ['mlp-playground'],
    theory: [
      { type: 'h', text: 'Слой' },
      { type: 'formula', tex: r`Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)},\qquad A^{(l)} = f\big(Z^{(l)}\big),\qquad A^{(0)} = X`, caption: r`$A^{(l-1)}$ — матрица $(B \times n_{l-1})$ для батча из $B$ объектов, $W^{(l)}$ — $(n_{l-1} \times n_l)$ (как \`coefs_\` в sklearn; в PyTorch \`nn.Linear\` хранит транспонированную). Параметров у слоя $n_{l-1}n_l + n_l$.` },
      { type: 'formula', tex: r`f\big(W_2(W_1x + b_1) + b_2\big)\quad\text{при } f = \text{id}\quad=\quad Wx + b`, caption: 'Без нелинейности любая глубина эквивалентна одному линейному слою.' },
      { type: 'h', text: 'Выход и лосс' },
      { type: 'text', text: r`Бинарная классификация — один выход с сигмоидой и log loss; многоклассовая — $C$ выходов, softmax и cross-entropy (глава 6.5); регрессия — линейный выход и MSE. **Теорема об универсальной аппроксимации**: сеть с одним достаточно широким скрытым слоем приближает любую непрерывную функцию на компакте — но ничего не говорит о том, сколько нужно нейронов и найдёт ли их обучение.` },
      { type: 'h', text: 'Инициализация' },
      { type: 'formula', tex: r`\text{Xavier: } W \sim \mathcal N\Big(0, \frac{2}{n_{\text{in}} + n_{\text{out}}}\Big),\qquad \text{He: } W \sim \mathcal N\Big(0, \frac{2}{n_{\text{in}}}\Big)`, caption: 'Нули нельзя: все нейроны слоя получат одинаковые градиенты и останутся копиями друг друга. Масштаб подбирают так, чтобы дисперсия сигнала не росла и не затухала от слоя к слою (Xavier — для tanh/sigmoid, He — для ReLU).' },
      { type: 'tip', kind: 'idea', text: 'Для табличных данных бустинг обычно лучше MLP. Нейросети выигрывают там, где признаки нужно извлекать из сырых данных: пиксели, токены, звук.' },
    ],
    code: [
      {
        caption: 'MLP в sklearn',
        src: `from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

mlp = make_pipeline(StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-4,
                                  learning_rate_init=1e-3, early_stopping=True, max_iter=500, random_state=0))
mlp.fit(X_train, y_train)
net = mlp[-1]
[W.shape for W in net.coefs_]       # [(d, 32), (32, 16), (16, n_out)]
net.loss_curve_                     # лосс по эпохам`,
      },
      {
        caption: 'То же в PyTorch (запусти локально)',
        src: `import torch
from torch import nn

model = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, n_classes))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()                # принимает логиты, softmax внутри
for xb, yb in loader:
    opt.zero_grad()
    loss = loss_fn(model(xb), yb)
    loss.backward()                            # backprop
    opt.step()`,
      },
    ],
    fails: [
      { title: 'Без масштабирования входов', text: 'Признаки в тысячах насыщают сигмоиды и раскачивают градиенты. StandardScaler перед MLP — обязательно.' },
      { title: 'Нулевая инициализация', text: 'Все нейроны слоя одинаковы навсегда. Фреймворки инициализируют случайно — не переписывай это без причины.' },
      { title: 'Сеть вместо бустинга на табличке из 2000 строк', text: 'Дольше, капризнее, обычно хуже. Сначала сильный табличный бейзлайн.' },
      { title: 'Оценка по train-лоссу', text: 'Большая сеть запомнит train. Нужна валидация и ранняя остановка, как в Блоке 4.' },
    ],
    quiz: [
      { q: 'Вход 10 → 20 → 3. Сколько параметров?', options: ['283', '230', '263', '600'], correct: 0, explain: '10·20 + 20 + 20·3 + 3 = 283.' },
      { q: 'Сеть из 5 линейных слоёв без активаций эквивалентна…', options: ['одному линейному слою', 'сети с ReLU', 'дереву глубины 5', 'kNN'], correct: 0, explain: 'Композиция линейных отображений линейна.' },
      { q: 'Почему веса не инициализируют нулями?', options: ['Нейроны слоя останутся одинаковыми — симметрия не нарушится', 'Будет деление на ноль', 'Из-за переполнения', 'Можно, это стандарт'], correct: 0, explain: 'Одинаковые нейроны получают одинаковые градиенты.' },
    ],
    cheat: {
      know: ['Нейрон = σ(wᵀx + b); слой — Z = AW + b, A = f(Z).', 'Без нелинейности сеть линейна.', 'Параметров у слоя in·out + out.', 'Xavier (tanh/sigmoid), He (ReLU); не нули.'],
      derive: ['Формы тензоров по слоям и число параметров.'],
    },
    practice: ['nn-shapes', 'concept-b6'],
    exercises: ['xor-mlp'],
  },

  // ─────────────────────────────── 6.2 backprop ───────────────────────────────
  {
    id: 'backprop',
    block: 'b6',
    title: 'Backprop: обратное распространение',
    tagline: 'Цепное правило на графе вычислений',
    why: r`\`loss.backward()\` — самая часто вызываемая строка в глубоком обучении. Понимание backprop нужно, чтобы отлаживать обучение (затухающие и взрывающиеся градиенты, NaN), писать свои слои и проверять градиенты. Классика собеса: «выведи градиент для одного нейрона», «зачем хранить активации».`,
    essence: r`Любое вычисление — граф из простых операций: умножить, сложить, применить сигмоиду. **Прямой проход** считает значения от входа к лоссу. **Обратный** идёт от лосса назад: каждый узел получает «сколько лосс меняется от моего выхода» и умножает это на свою локальную производную — так получается градиент для его входов. Если узел используется несколько раз, вклады складываются. Один обратный проход даёт градиенты по всем параметрам сразу — примерно за ту же цену, что и прямой.`,
    sims: ['backprop-graph'],
    theory: [
      { type: 'h', text: 'Цепное правило' },
      { type: 'formula', tex: r`\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial z}{\partial w}`, caption: r`Для нейрона $z = w^\top x + b$, $a = \sigma(z)$, $L = \text{BCE}(a, y)$: $\frac{\partial L}{\partial a}\frac{\partial a}{\partial z} = a - y$ — производная сигмоиды сокращается с производной логарифма. Итого $\nabla_w L = (a - y)\,x$ — тот же градиент, что у логистической регрессии.` },
      { type: 'h', text: 'Матричная форма для слоя' },
      { type: 'formula', tex: r`\delta^{(L)} = \frac{\hat Y - Y}{B},\qquad \frac{\partial L}{\partial W^{(l)}} = A^{(l-1)\top}\delta^{(l)},\qquad \frac{\partial L}{\partial b^{(l)}} = \textstyle\sum_{\text{батч}} \delta^{(l)}`, caption: r`$\delta^{(l)} = \partial L/\partial Z^{(l)}$ — «ошибка» слоя. Для пар sigmoid + BCE, softmax + CE, линейный выход + ½MSE она на выходе одинакова: $\hat Y - Y$ (делённое на размер батча).` },
      { type: 'formula', tex: r`\delta^{(l-1)} = \big(\delta^{(l)} W^{(l)\top}\big) \odot f'\big(Z^{(l-1)}\big)`, caption: r`Ошибка уходит назад через транспонированные веса и умножается поэлементно на производную активации. Поэтому прямой проход сохраняет $Z$ и $A$ — память при обучении больше, чем при инференсе.` },
      { type: 'h', text: 'Проверка градиента' },
      { type: 'formula', tex: r`\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta + h e_i) - L(\theta - h e_i)}{2h},\qquad h \sim 10^{-5}`, caption: 'Центральная разность — независимая проверка своего backprop на маленькой сети. Относительная ошибка ~1e-7 — всё верно; ~1e-2 — баг.' },
      { type: 'tip', kind: 'hack', text: r`Автодифференцирование (PyTorch autograd, JAX) строит этот граф само при прямом проходе — и делает ровно то, что в модели ниже, только для миллионов узлов.` },
    ],
    code: [
      {
        caption: 'Двухслойная сеть: forward и backward на numpy',
        src: `def forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)
    Z2 = A1 @ W2 + b2
    P = 1 / (1 + np.exp(-Z2))                  # (n, 1)
    return Z1, A1, P

def backward(X, y, W1, W2, Z1, A1, P):
    n = len(X)
    d2 = (P - y[:, None]) / n                  # ∂L/∂Z2 для sigmoid + BCE
    dW2 = A1.T @ d2;  db2 = d2.sum(0)
    d1 = (d2 @ W2.T) * (1 - np.tanh(Z1) ** 2)  # назад через W2 и tanh'
    dW1 = X.T @ d1;   db1 = d1.sum(0)
    return dW1, db1, dW2, db2`,
      },
    ],
    fails: [
      { title: 'Забыли разделить на размер батча', text: 'Градиент в n раз больше — learning rate «внезапно» приходится уменьшать в n раз.' },
      { title: 'Перепутали транспонирование', text: 'Формы не сойдутся — это хорошо: ошибка видна сразу. Хуже, когда матрица квадратная и всё «работает» неправильно. Проверка градиента ловит и это.' },
      { title: 'Градиент не обнулили (PyTorch)', text: '`.backward()` накапливает градиенты. Без `opt.zero_grad()` каждый шаг использует сумму всех предыдущих.' },
      { title: 'Проверка градиента на ReLU в нуле', text: 'В точке излома численная производная врёт. Проверяй на гладких активациях или в точках вдали от нуля.' },
    ],
    quiz: [
      { q: 'σ + BCE: чему равно ∂L/∂z?', options: ['a − y', 'σ(z)(1 − σ(z))', '−y/a', '(a − y)²'], correct: 0, explain: 'σ′ сокращается с производной логарифма.' },
      { q: 'Узел используется в двух местах графа. Его градиент…', options: ['сумма вкладов обоих путей', 'максимум из двух', 'произведение', 'берётся по первому пути'], correct: 0, explain: 'Многомерное цепное правило — сумма по всем путям.' },
      { q: 'Форма ∂L/∂W для W размера (64, 10)?', options: ['(64, 10)', '(10, 64)', '(B, 10)', '(64,)'], correct: 0, explain: 'Градиент по параметру всегда той же формы, что параметр.' },
    ],
    cheat: {
      know: ['Обратный проход: локальная производная × приходящий градиент; суммируем по путям.', r`$\partial L/\partial W = A^\top\delta$, $\delta_{\text{пред}} = (\delta W^\top)\odot f'(Z)$.`, 'Выход: δ = (ŷ − y)/B для согласованных пар.', 'Проверка — центральная разность.'],
      derive: ['Градиент одного нейрона с сигмоидой и BCE.'],
    },
    practice: ['neuron-grad', 'concept-b6'],
    exercises: ['two-layer-backprop'],
  },

  // ─────────────────────────────── 6.3 активации ───────────────────────────────
  {
    id: 'activations',
    block: 'b6',
    title: 'Функции активации и затухание градиента',
    tagline: 'Почему ReLU вытеснила сигмоиду в скрытых слоях',
    why: r`Выбор активации определяет, будет ли глубокая сеть вообще учиться. На собесе: «чем ReLU лучше сигмоиды», «что такое затухание градиента», «что такое мёртвые нейроны».`,
    essence: r`Градиент в глубокой сети — произведение производных активаций по всем слоям. У сигмоиды производная не больше 0,25: через 10 слоёв множитель меньше $0{,}25^{10} \approx 10^{-6}$, и первые слои почти не учатся — это **затухание градиента**. У ReLU производная равна 1 при $z > 0$, поэтому сигнал проходит без затухания (при правильной инициализации). Цена — «мёртвые» нейроны с $z < 0$ на всех объектах; Leaky ReLU и GELU это смягчают.`,
    sims: ['activations'],
    theory: [
      { type: 'h', text: 'Основные активации' },
      { type: 'formula', tex: r`\sigma(z) = \frac{1}{1 + e^{-z}},\ \ \sigma' = \sigma(1 - \sigma) \le \tfrac14;\qquad \tanh' = 1 - \tanh^2 \le 1`, caption: 'Обе насыщаются: при больших |z| производная почти 0. tanh центрирована вокруг нуля — обычно лучше сигмоиды в скрытых слоях.' },
      { type: 'formula', tex: r`\operatorname{ReLU}(z) = \max(0, z),\ \ \operatorname{ReLU}' = [z > 0];\qquad \text{Leaky: } \max(0{,}01z,\ z)`, caption: 'GELU, SiLU (Swish) — гладкие варианты ReLU, стандарт в трансформерах.' },
      { type: 'h', text: 'Затухание и взрыв' },
      { type: 'formula', tex: r`\Big\|\frac{\partial L}{\partial A^{(1)}}\Big\| \sim \prod_{l} \big\|W^{(l)}\big\|\cdot \max|f'|`, caption: 'Произведение по слоям: множители меньше 1 — затухание, больше 1 — взрыв. Лечение: ReLU-семейство, инициализация He/Xavier, нормализация (BatchNorm, LayerNorm), residual-связи, обрезка градиента (gradient clipping).' },
      { type: 'tip', kind: 'trap', text: 'Сигмоида и softmax по-прежнему нужны — на выходе, для вероятностей. «ReLU лучше» относится к скрытым слоям.' },
    ],
    code: [
      {
        caption: 'Нормы градиента по слоям в PyTorch (запусти локально)',
        src: `loss.backward()
for name, p in model.named_parameters():
    if p.grad is not None and "weight" in name:
        print(f"{name:20s} {p.grad.norm():.2e}")   # первые слои с сигмоидой — на порядки меньше

torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # против взрыва`,
      },
    ],
    fails: [
      { title: 'Сигмоида во всех скрытых слоях глубокой сети', text: 'Первые слои стоят на месте. Бери ReLU/GELU и He-инициализацию.' },
      { title: 'Большой learning rate с ReLU', text: 'Один крупный шаг — и часть нейронов уходит в z < 0 навсегда (мёртвые). Уменьши lr, попробуй Leaky ReLU.' },
      { title: 'ReLU на выходе регрессии с отрицательным таргетом', text: 'Модель физически не может предсказать отрицательное. Выход регрессии — линейный.' },
      { title: 'Сигмоида + MSE для классификации', text: 'Градиент (a − y)·σ′ затухает при уверенной ошибке. Сигмоида + BCE даёт просто a − y.' },
    ],
    quiz: [
      { q: 'Максимум производной сигмоиды?', options: ['0,25', '1', '0,5', '∞'], correct: 0, explain: 'σ(1 − σ) максимальна при σ = 0,5.' },
      { q: 'Производная ReLU при z = −2?', options: ['0', '1', '−2', '0,01'], correct: 0, explain: 'При z < 0 ReLU постоянна.' },
      { q: 'Что НЕ помогает от затухания градиента?', options: ['Замена ReLU на сигмоиду', 'Residual-связи', 'He-инициализация', 'BatchNorm/LayerNorm'], correct: 0, explain: 'Сигмоида как раз его вызывает.' },
    ],
    cheat: {
      know: [r`$\sigma' \le 0{,}25$, $\tanh' \le 1$, ReLU′ = [z > 0].`, 'Затухание — произведение малых множителей по слоям.', 'Лечение: ReLU/GELU, He/Xavier, нормализация, residual.', 'Мёртвые ReLU → Leaky ReLU, меньший lr.'],
      derive: ['Значение и производная σ, tanh, ReLU в точке.'],
    },
    practice: ['act-deriv', 'concept-b6'],
    exercises: ['two-layer-backprop'],
  },

  // ─────────────────────────────── 6.4 оптимизаторы ───────────────────────────────
  {
    id: 'optimizers',
    block: 'b6',
    title: 'Оптимизаторы: SGD, momentum, Adam',
    tagline: 'Как спускаться по оврагу, а не биться о его стенки',
    why: r`Adam — оптимизатор по умолчанию почти в любом коде на PyTorch, а learning rate — первый гиперпараметр, который крутят. На собесе: «чем Adam отличается от SGD», «зачем momentum», «что делать, если лосс NaN».`,
    essence: r`Поверхность лосса часто похожа на узкий овраг: поперёк — круто, вдоль — полого. Обычный градиентный спуск скачет от стенки к стенке и медленно ползёт вдоль дна. **Momentum** копит скорость: колебания поперёк гасятся, движение вдоль дна разгоняется. **Adam** вдобавок делит шаг каждого параметра на типичный размер его градиента, так что по крутым и пологим направлениям шаги становятся сравнимыми. Стохастичность (мини-батчи) добавляет шум, который часто даже помогает.`,
    sims: ['optimizers'],
    theory: [
      { type: 'h', text: 'Формулы' },
      { type: 'formula', tex: r`\text{SGD: } \theta \leftarrow \theta - \eta g;\qquad \text{Momentum: } v \leftarrow \mu v + g,\ \ \theta \leftarrow \theta - \eta v`, caption: r`$g$ — градиент на мини-батче. Momentum в форме PyTorch; sklearn пишет $v \leftarrow \mu v - \eta g$, $\theta \leftarrow \theta + v$ — траектория та же. Типично $\mu = 0{,}9$.` },
      { type: 'formula', tex: r`m \leftarrow \beta_1 m + (1-\beta_1) g,\quad v \leftarrow \beta_2 v + (1-\beta_2) g^2,\quad \theta \leftarrow \theta - \eta\,\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)} + \varepsilon}`, caption: r`Adam (Kingma & Ba, 2014): $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\varepsilon = 10^{-8}$. Деление на $1 - \beta^t$ — поправка на нулевой старт. Первый шаг по каждой координате ≈ $\eta$ независимо от масштаба градиента.` },
      { type: 'h', text: 'Learning rate' },
      { type: 'formula', tex: r`\text{квадратичная функция: GD сходится} \iff \eta < \frac{2}{\lambda_{\max}}`, caption: r`$\lambda_{\max}$ — наибольшее собственное значение гессиана (глава 1.2). Узкий овраг = большое отношение $\lambda_{\max}/\lambda_{\min}$: допустимый шаг мал, а вдоль пологого направления с ним ползти долго.` },
      { type: 'text', text: r`**AdamW** — Adam с «развязанным» weight decay (стандарт для трансформеров). **Расписания**: warmup в начале, затем косинусное или ступенчатое уменьшение $\eta$. **Батч**: больше батч — точнее градиент, но меньше шагов за эпоху; при увеличении батча часто увеличивают и $\eta$.` },
      { type: 'tip', kind: 'trap', text: 'Лосс → NaN: почти всегда слишком большой η или численно неустойчивый лосс (log от 0, exp от большого числа). Уменьши η в 3–10 раз и используй лосс по логитам.' },
    ],
    code: [
      {
        caption: 'Оптимизаторы и расписание в PyTorch (запусти локально)',
        src: `opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
for epoch in range(n_epochs):
    for xb, yb in loader:
        opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
    sched.step()`,
      },
      {
        caption: 'Шаг Adam на numpy',
        src: `def adam_step(p, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return p - lr * m_hat / (np.sqrt(v_hat) + eps), m, v`,
      },
    ],
    fails: [
      { title: 'lr «как в статье» без проверки', text: 'Оптимальный η зависит от модели, батча и нормализации. Быстрый поиск по лог-сетке (1e-4…1e-1) окупается.' },
      { title: 'Adam + L2 в лоссе вместо AdamW', text: 'В Adam L2-штраф масштабируется адаптивным шагом и работает не как weight decay. Для регуляризации — AdamW.' },
      { title: 'Сравнение оптимизаторов при одном η', text: 'У SGD и Adam разные «хорошие» η (у Adam обычно на порядок-два меньше). Сравнивай каждый при своём лучшем η.' },
      { title: 'Забытое расписание', text: 'Постоянный большой η мешает сойтись в конце, маленький — медленно стартует. Warmup + косинус — надёжный дефолт.' },
    ],
    quiz: [
      { q: 'Гессиан с λ = 20 и 2. При каком η GD расходится?', options: ['η > 0,1', 'η > 1', 'η > 0,01', 'никогда'], correct: 0, explain: 'η < 2/λ_max = 0,1.' },
      { q: 'Первый шаг Adam при g = 1000 и η = 0,01 (ε пренебречь)?', options: ['0,01', '10', '1000', '0,001'], correct: 0, explain: 'm̂/√v̂ = g/|g| = 1 на первом шаге.' },
      { q: 'Зачем momentum?', options: ['Гасит колебания поперёк оврага и разгоняет движение вдоль', 'Уменьшает переобучение', 'Заменяет learning rate', 'Ускоряет backprop'], correct: 0, explain: 'Это экспоненциальное среднее градиентов.' },
    ],
    cheat: {
      know: ['SGD: θ −= ηg; momentum: v = μv + g, θ −= ηv.', 'Adam: m, v, поправка 1 − βᵗ, шаг η·m̂/(√v̂ + ε).', 'Сходимость GD на квадратичной: η < 2/λ_max.', 'AdamW, warmup + cosine; NaN → уменьши η.'],
      derive: ['Два шага Adam и SGD с моментом руками.'],
    },
    practice: ['momentum-step', 'adam-step', 'concept-b6'],
    exercises: ['adam-step'],
  },

  // ─────────────────────────────── 6.5 softmax ───────────────────────────────
  {
    id: 'softmax',
    block: 'b6',
    title: 'Softmax и cross-entropy',
    tagline: 'Многоклассовая классификация: логиты → вероятности → лосс',
    why: r`Softmax и cross-entropy стоят на выходе почти любого классификатора — от распознавания цифр до языковых моделей, где «классов» — весь словарь. На собесе: «выведи градиент CE по логитам», «зачем вычитать максимум», «что делает температура».`,
    essence: r`Сеть выдаёт для каждого класса число — **логит**. Softmax превращает логиты в вероятности: экспонента делает всё положительным, деление на сумму — нормирует до 1. Чем больше логит, тем больше его доля. **Cross-entropy** штрафует за низкую вероятность правильного класса: $-\log p_y$. Её градиент по логитам — просто $p - \text{onehot}(y)$: поднять логит правильного класса, опустить остальные пропорционально их вероятностям.`,
    sims: ['softmax'],
    theory: [
      { type: 'h', text: 'Определения' },
      { type: 'formula', tex: r`p_i = \operatorname{softmax}(z)_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad \text{CE} = -\log p_y = \operatorname{logsumexp}(z) - z_y`, caption: r`$T$ — температура (по умолчанию 1): $T \to 0$ — почти argmax, $T \to \infty$ — равномерное распределение. При двух классах softmax сводится к сигмоиде от разности логитов.` },
      { type: 'formula', tex: r`\frac{\partial\,\text{CE}}{\partial z_i} = p_i - [i = y]`, caption: 'Простая формула — причина, по которой softmax и CE реализуют одним слоем (PyTorch `CrossEntropyLoss` принимает логиты).' },
      { type: 'h', text: 'Численная устойчивость' },
      { type: 'formula', tex: r`\operatorname{softmax}(z) = \operatorname{softmax}(z - c),\qquad c = \max_i z_i`, caption: r`$e^{1000}$ переполняется до inf, а $e^{z - \max} \le 1$. Так же $\operatorname{logsumexp}(z) = c + \log\sum e^{z_i - c}$ — без вычисления $p$ и \`log(0)\`.` },
      { type: 'tip', kind: 'idea', text: 'Cross-entropy — это log loss из главы 1.3 для многих классов и отрицательное правдоподобие категориального распределения. Минимизировать CE = максимизировать правдоподобие.' },
    ],
    code: [
      {
        caption: 'Устойчивые softmax и cross-entropy на numpy',
        src: `def softmax(Z):                               # Z: (n, C)
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def cross_entropy(Z, y):                      # средняя по объектам, по логитам
    Z = Z - Z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(Z).sum(axis=1))
    return np.mean(lse - Z[np.arange(len(y)), y])

grad = (softmax(Z) - np.eye(C)[y]) / len(y)   # ∂CE/∂Z`,
      },
    ],
    fails: [
      { title: 'Softmax перед CrossEntropyLoss', text: 'PyTorch CrossEntropyLoss ждёт логиты. Softmax перед ним — двойной softmax: обучение идёт, но хуже и медленнее.' },
      { title: 'exp без вычитания максимума', text: 'Большие логиты дают inf/inf = NaN.' },
      { title: 'log(softmax) вместо log_softmax', text: 'Маленькая вероятность округляется до 0, log(0) = −inf. Используй log_softmax / logsumexp.' },
      { title: 'Вероятности softmax как уверенность', text: 'Сети часто переуверены. Для честных вероятностей — калибровка (temperature scaling на валидации).' },
    ],
    quiz: [
      { q: 'softmax(z + 5) по сравнению с softmax(z)?', options: ['То же самое', 'Все вероятности больше', 'Ближе к равномерному', 'Ближе к one-hot'], correct: 0, explain: 'Сдвиг на константу сокращается.' },
      { q: 'p = (0,7; 0,2; 0,1), правильный класс 1. ∂CE/∂z₁?', options: ['−0,3', '0,7', '−0,7', '0,3'], correct: 0, explain: 'p₁ − 1 = −0,3.' },
      { q: 'Что делает температура T → 0?', options: ['Распределение стремится к one-hot на максимальном логите', 'Делает распределение равномерным', 'Ничего', 'Обнуляет вероятности'], correct: 0, explain: 'Разности логитов делятся на T и растут.' },
    ],
    cheat: {
      know: [r`$p = \operatorname{softmax}(z)$, CE $= \operatorname{logsumexp}(z) - z_y$.`, r`$\partial\text{CE}/\partial z = p - \text{onehot}(y)$.`, 'Вычитай max; CrossEntropyLoss — по логитам.', 'Температура T: делим логиты на T.'],
      derive: ['softmax трёх логитов, CE и её градиент.'],
    },
    practice: ['softmax-calc', 'ce-calc', 'concept-b6'],
    exercises: ['softmax-ce'],
  },
];
