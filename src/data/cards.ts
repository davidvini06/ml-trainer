/** Карточки Лейтнера: определения, формулы, вопросы с собеседований. Ответы — коротко, как отвечать вслух. */
import type { BlockId } from '../lib/types';

export interface Card {
  id: string;
  block: BlockId;
  chapter: string;
  kind: 'def' | 'formula' | 'interview';
  front: string;
  back: string;
}

/** String.raw, в котором \` превращается в обратный апостроф (для `кода` внутри формул-строк). */
const r = (s: TemplateStringsArray, ...v: unknown[]) => String.raw(s, ...v).replace(/\\`/g, '`');

export const CARDS: Card[] = [
  // Блок 0
  { id: 'c-broadcast', block: 'b0', chapter: 'numpy', kind: 'def', front: 'Правило broadcasting в numpy', back: 'Формы выравниваются по правому краю; на каждой оси размеры равны либо один из них 1 (растягивается). Недостающие слева оси считаются 1. Иначе `ValueError`.' },
  { id: 'c-vectorization', block: 'b0', chapter: 'numpy', kind: 'interview', front: 'Почему векторизованный код numpy быстрее цикла?', back: 'Операция выполняется одним вызовом в скомпилированном коде (C/BLAS) над непрерывным блоком памяти; в цикле на каждый элемент — накладные расходы интерпретатора: байткод, проверки типов, упаковка чисел в объекты.' },
  { id: 'c-view', block: 'b0', chapter: 'numpy', kind: 'def', front: 'View и copy в numpy', back: 'Базовый срез `a[1:3]` — view: общая память, изменения видны в исходном массиве. Fancy/boolean indexing (`a[[1,2]]`, `a[mask]`) возвращает копию. Явная копия — `.copy()`.' },
  { id: 'c-axis', block: 'b0', chapter: 'numpy', kind: 'def', front: 'Что делает `X.mean(axis=0)` для X формы (n, d)?', back: 'Усредняет по объектам: результат shape `(d,)` — среднее каждого признака. Ось, указанная в axis, исчезает.' },
  { id: 'c-bayes', block: 'b0', chapter: 'probability', kind: 'formula', front: 'Теорема Байеса', back: r`$P(A\mid B) = \dfrac{P(B\mid A)\,P(A)}{P(B)}$, $P(B) = P(B\mid A)P(A) + P(B\mid\bar A)P(\bar A)$. Prior, likelihood, posterior, evidence.` },
  { id: 'c-mle', block: 'b0', chapter: 'probability', kind: 'def', front: 'Что такое оценка максимального правдоподобия (MLE)?', back: r`Параметры, при которых наблюдённые данные наиболее вероятны: $\hat\theta = \arg\max_\theta \sum_i \ln p(x_i\mid\theta)$. Для Бернулли $\hat p = k/n$, для нормального $\hat\mu = \bar x$, $\hat\sigma^2 = \frac1n\sum(x_i-\bar x)^2$.` },
  { id: 'c-mse-from-mle', block: 'b0', chapter: 'probability', kind: 'interview', front: 'Откуда берутся MSE и log loss?', back: 'Это минус log-likelihood: MSE — при гауссовом шуме с постоянной дисперсией, log loss — для бинарного таргета с распределением Бернулли. Минимизация лосса = максимизация правдоподобия.' },
  { id: 'c-loglik-why', block: 'b0', chapter: 'probability', kind: 'interview', front: 'Зачем логарифм правдоподобия, а не само правдоподобие?', back: 'Логарифм монотонен — максимум тот же. Произведение превращается в сумму: нет underflow в float, производную брать проще.' },
  // Блок 1
  { id: 'c-mse', block: 'b1', chapter: 'linreg', kind: 'formula', front: 'MSE и его градиент по w и b', back: r`$\mathrm{MSE} = \frac1n\|Xw + b - y\|^2$; $\nabla_w = \frac2n X^\top(\hat y - y)$, $\partial_b = \frac2n\sum(\hat y_i - y_i)$.` },
  { id: 'c-normal-eq', block: 'b1', chapter: 'linreg', kind: 'formula', front: 'Нормальное уравнение', back: r`$A^\top A\,\theta = A^\top y$, $A = [\mathbf 1\mid X]$. Решать через \`lstsq\`/\`solve\`, а не \`inv\`.` },
  { id: 'c-ne-vs-gd', block: 'b1', chapter: 'linreg', kind: 'interview', front: 'Нормальное уравнение или градиентный спуск — когда что?', back: r`Нормальное уравнение: точно, без гиперпараметров, но $O(d^3)$ и нужна $X^\top X$ в памяти, плохо при мультиколлинеарности. GD/SGD: масштабируется на большие n и d, работает онлайн, но нужен learning rate и масштабирование признаков.` },
  { id: 'c-linreg-assumptions', block: 'b1', chapter: 'linreg', kind: 'interview', front: 'Что ломает интерпретацию весов линейной регрессии?', back: 'Разный масштаб признаков (сравнивать веса только после стандартизации), мультиколлинеарность (веса нестабильны, знаки могут «прыгать»), пропущенные важные признаки, нелинейные зависимости.' },
  { id: 'c-gd-step', block: 'b1', chapter: 'gd', kind: 'formula', front: 'Шаг градиентного спуска и условие сходимости на квадратичной функции', back: r`$\theta \leftarrow \theta - \eta\nabla L(\theta)$. Сходится при $0 < \eta < 2/\lambda_{\max}(H)$, $H$ — гессиан. Для $f = aw^2$: $\eta < 1/a$.` },
  { id: 'c-lr', block: 'b1', chapter: 'gd', kind: 'interview', front: 'Лосс прыгает и уходит в nan. Что делать?', back: 'Уменьшить learning rate (в 3–10 раз), масштабировать признаки, проверить данные на inf/nan, для сетей — gradient clipping.' },
  { id: 'c-sgd', block: 'b1', chapter: 'gd', kind: 'def', front: 'Batch GD, mini-batch, SGD, эпоха', back: 'Batch — градиент по всем объектам; SGD — по одному; mini-batch — по B объектам. Эпоха — один проход по всем данным. Стохастический градиент — несмещённая, но шумная оценка; у минимума уменьшают learning rate.' },
  { id: 'c-sigmoid', block: 'b1', chapter: 'logreg', kind: 'formula', front: 'Сигмоида и её производная', back: r`$\sigma(z) = \frac{1}{1+e^{-z}}$, $\sigma'(z) = \sigma(z)(1-\sigma(z))$, $\sigma(-z) = 1 - \sigma(z)$; логит $z = \ln\frac{p}{1-p}$.` },
  { id: 'c-logloss', block: 'b1', chapter: 'logreg', kind: 'formula', front: 'Log loss и его градиент', back: r`$L = -\frac1n\sum[y_i\ln p_i + (1-y_i)\ln(1-p_i)]$, $\nabla_w = \frac1nX^\top(p - y)$, $\partial_b = \frac1n\sum(p_i - y_i)$.` },
  { id: 'c-logreg-mse', block: 'b1', chapter: 'logreg', kind: 'interview', front: 'Почему в логистической регрессии не MSE?', back: r`MSE от сигмоиды невыпукла по весам, а её градиент содержит $\sigma'(z)$, который почти 0 при уверенной ошибке — модель перестаёт учиться. Log loss выпуклый, градиент $(p-y)x$, и это MLE для Бернулли.` },
  { id: 'c-boundary', block: 'b1', chapter: 'logreg', kind: 'def', front: 'Граница решений логистической регрессии', back: r`Гиперплоскость $w^\top x + b = \ln\frac{t}{1-t}$ (при $t = 0{,}5$: $w^\top x + b = 0$). Порог сдвигает её параллельно; форма всегда линейная.` },
  { id: 'c-l1-l2', block: 'b1', chapter: 'regularization', kind: 'interview', front: 'Чем L1 отличается от L2?', back: 'L2 (Ridge) — штраф Σw², сжимает веса плавно, не зануляет, устойчив к мультиколлинеарности. L1 (Lasso) — Σ|w|, зануляет часть весов (отбор признаков); геометрически — углы ромба на осях. Elastic Net — смесь.' },
  { id: 'c-scaling', block: 'b1', chapter: 'regularization', kind: 'interview', front: 'Зачем масштабировать признаки и где делать fit скейлера?', back: 'Штраф одинаков для всех весов, а величина веса зависит от единиц признака; GD быстрее сходится на «круглых» линиях уровня; kNN/SVM/PCA зависят от расстояний. fit — только на train (или внутри Pipeline в CV), иначе утечка.' },
  { id: 'c-soft-threshold', block: 'b1', chapter: 'regularization', kind: 'formula', front: 'Soft-thresholding (решение одномерного Lasso)', back: r`$S(\rho, \alpha) = \operatorname{sign}(\rho)\max(|\rho| - \alpha, 0)$; $w = S(\rho,\alpha)/z$, $\rho = \frac1n x^\top y$, $z = \frac1n x^\top x$.` },
  { id: 'c-ridge-closed', block: 'b1', chapter: 'regularization', kind: 'formula', front: 'Ridge в замкнутой форме', back: r`$w = (X_c^\top X_c + \alpha I)^{-1}X_c^\top y_c$, $b = \bar y - \bar x^\top w$ — на центрированных данных, свободный член не штрафуется.` },
  { id: 'c-overfit', block: 'b1', chapter: 'regularization', kind: 'interview', front: 'Train-лосс падает, val растёт. Что это и что делать?', back: 'Переобучение. Регуляризация (больше α, меньше C), ранняя остановка, упростить модель / убрать признаки, больше данных; проверить, что валидация честная.' },
  { id: 'c-leak', block: 'b1', chapter: 'regularization', kind: 'interview', front: 'Что такое утечка данных (data leakage)?', back: 'Когда при обучении модель (или предобработка) получает информацию, недоступную в момент реального прогноза: статистики теста в скейлере, признаки «из будущего», таргет в признаках. Метрики на валидации завышены, в проде — провал.' },
];
