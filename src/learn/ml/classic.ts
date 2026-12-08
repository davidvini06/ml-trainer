/**
 * Классика без деревьев: kNN, SVM (SMO как в libsvm), k-means, DBSCAN, PCA, кодирование категорий.
 * Сверяется с sklearn: KNeighborsClassifier, SVC, KMeans(init=…, n_init=1), DBSCAN, PCA, TargetEncoder.
 */
import { Rng } from '../../lib/random';
import { eigSym, type Mat, type Vec } from './linalg';

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

// ───────────────────────────── kNN ─────────────────────────────

export type Metric = 'l2' | 'l1';

export function distance(a: Vec, b: Vec, metric: Metric = 'l2'): number {
  let s = 0;
  if (metric === 'l1') { for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]); return s; }
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

/** Индексы k ближайших объектов train к точке q (по возрастанию расстояния; при равенстве — меньший индекс). */
export function kNearest(X: Mat, q: Vec, k: number, metric: Metric = 'l2'): number[] {
  return range(X.length)
    .map((i) => ({ i, d: distance(X[i], q, metric) }))
    .sort((a, b) => a.d - b.d || a.i - b.i)
    .slice(0, k)
    .map((o) => o.i);
}

/** Голосование большинством; при равенстве голосов — меньшая метка (как argmax в sklearn). */
export function knnPredict(X: Mat, y: number[], Q: Mat, k: number, metric: Metric = 'l2'): number[] {
  return Q.map((q) => {
    const votes = new Map<number, number>();
    for (const i of kNearest(X, q, k, metric)) votes.set(y[i], (votes.get(y[i]) ?? 0) + 1);
    let best = Infinity;
    let bestN = -1;
    for (const [c, n] of votes) if (n > bestN || (n === bestN && c < best)) { best = c; bestN = n; }
    return best;
  });
}

/** Доля голосов за класс 1 (predict_proba[:, 1] при uniform-весах). */
export function knnProba(X: Mat, y: number[], q: Vec, k: number, metric: Metric = 'l2'): number {
  const nb = kNearest(X, q, k, metric);
  return nb.filter((i) => y[i] === 1).length / nb.length;
}

export function knnRegress(X: Mat, y: number[], Q: Mat, k: number, metric: Metric = 'l2'): number[] {
  return Q.map((q) => { const nb = kNearest(X, q, k, metric); return nb.reduce((s, i) => s + y[i], 0) / nb.length; });
}

// ───────────────────────────── SVM ─────────────────────────────

export type Kernel = (a: Vec, b: Vec) => number;
export const linearKernel: Kernel = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
export const rbfKernel = (gamma: number): Kernel => (a, b) => Math.exp(-gamma * a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0));

export interface SvmModel {
  X: Mat;
  y: number[];          // ±1
  alpha: Vec;
  b: number;
  kernel: Kernel;
  C: number;
  iterations: number;
}

/**
 * Двойственная задача SVM: min ½αᵀQα − Σα, 0 ≤ α ≤ C, Σ yα = 0, Q_ij = y_i y_j K(x_i, x_j).
 * SMO с выбором «максимально нарушающей пары» (WSS1) и правилами обновления/обрезки как в libsvm. Метки y — ±1.
 */
export function svmFit(X: Mat, y: number[], C: number, kernel: Kernel = linearKernel, tol = 1e-3, maxIter = 100000): SvmModel {
  const n = X.length;
  const K = X.map((a) => X.map((b) => kernel(a, b)));
  const Q = (i: number, j: number) => y[i] * y[j] * K[i][j];
  const alpha = new Array(n).fill(0);
  const G = new Array(n).fill(-1);
  const up = (t: number) => (y[t] > 0 ? alpha[t] < C : alpha[t] > 0);
  const low = (t: number) => (y[t] > 0 ? alpha[t] > 0 : alpha[t] < C);
  let it = 0;
  for (; it < maxIter; it++) {
    let i = -1;
    let j = -1;
    let gmax = -Infinity;
    let gmin = Infinity;
    for (let t = 0; t < n; t++) {
      const v = -y[t] * G[t];
      if (up(t) && v > gmax) { gmax = v; i = t; }
      if (low(t) && v < gmin) { gmin = v; j = t; }
    }
    if (i < 0 || j < 0 || gmax - gmin < tol) break;
    const ai = alpha[i];
    const aj = alpha[j];
    if (y[i] !== y[j]) {
      let quad = K[i][i] + K[j][j] + 2 * Q(i, j);
      if (quad <= 0) quad = 1e-12;
      const delta = (-G[i] - G[j]) / quad;
      const diff = alpha[i] - alpha[j];
      alpha[i] += delta;
      alpha[j] += delta;
      if (diff > 0) { if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = diff; } } else if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = -diff; }
      if (diff > 0) { if (alpha[i] > C) { alpha[i] = C; alpha[j] = C - diff; } } else if (alpha[j] > C) { alpha[j] = C; alpha[i] = C + diff; }
    } else {
      let quad = K[i][i] + K[j][j] - 2 * Q(i, j);
      if (quad <= 0) quad = 1e-12;
      const delta = (G[i] - G[j]) / quad;
      const s = alpha[i] + alpha[j];
      alpha[i] -= delta;
      alpha[j] += delta;
      if (s > C) { if (alpha[i] > C) { alpha[i] = C; alpha[j] = s - C; } } else if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = s; }
      if (s > C) { if (alpha[j] > C) { alpha[j] = C; alpha[i] = s - C; } } else if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = s; }
    }
    const di = alpha[i] - ai;
    const dj = alpha[j] - aj;
    for (let t = 0; t < n; t++) G[t] += Q(t, i) * di + Q(t, j) * dj;
  }
  // ρ (b = −ρ): среднее y_t G_t по свободным α, иначе середина допустимого отрезка
  let sum = 0;
  let nFree = 0;
  let ub = Infinity;
  let lb = -Infinity;
  for (let t = 0; t < n; t++) {
    const yg = y[t] * G[t];
    if (alpha[t] > 0 && alpha[t] < C) { sum += yg; nFree++; } else if ((alpha[t] >= C) !== (y[t] > 0)) {
      // как calculate_rho в libsvm: α = C при y = −1 или α = 0 при y = +1 дают верхнюю границу
      ub = Math.min(ub, yg);
    } else lb = Math.max(lb, yg);
  }
  const rho = nFree > 0 ? sum / nFree : (ub + lb) / 2;
  return { X, y, alpha, b: -rho, kernel, C, iterations: it };
}

export function svmDecision(m: SvmModel, q: Vec): number {
  let s = m.b;
  for (let i = 0; i < m.X.length; i++) if (m.alpha[i] > 0) s += m.alpha[i] * m.y[i] * m.kernel(m.X[i], q);
  return s;
}

/** Веса линейной SVM: w = Σ α_i y_i x_i. */
export function svmWeights(m: SvmModel): Vec {
  const w = new Array(m.X[0].length).fill(0);
  m.X.forEach((x, i) => { if (m.alpha[i] > 0) x.forEach((v, j) => { w[j] += m.alpha[i] * m.y[i] * v; }); });
  return w;
}

export const supportIndices = (m: SvmModel, eps = 1e-9) => range(m.X.length).filter((i) => m.alpha[i] > eps);

/** Hinge loss max(0, 1 − y·f). */
export const hinge = (y: number, f: number) => Math.max(0, 1 - y * f);

/** Прямая задача: ½‖w‖² + C Σ hinge. */
export function svmPrimal(X: Mat, y: number[], w: Vec, b: number, C: number): number {
  const reg = 0.5 * w.reduce((s, v) => s + v * v, 0);
  return reg + C * X.reduce((s, x, i) => s + hinge(y[i], x.reduce((a, v, j) => a + v * w[j], b)), 0);
}

// ───────────────────────────── k-means ─────────────────────────────

const sq = (a: Vec, b: Vec) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0);

export function assign(X: Mat, centers: Mat): number[] {
  return X.map((x) => {
    let best = 0;
    let bd = Infinity;
    centers.forEach((c, j) => { const d = sq(x, c); if (d < bd) { bd = d; best = j; } });
    return best;
  });
}

/** Новые центры — средние своих точек; пустой кластер сохраняет старый центр. */
export function updateCenters(X: Mat, labels: number[], centers: Mat): Mat {
  return centers.map((c, j) => {
    const pts = X.filter((_, i) => labels[i] === j);
    if (!pts.length) return [...c];
    return c.map((_, d) => pts.reduce((s, p) => s + p[d], 0) / pts.length);
  });
}

export const inertia = (X: Mat, labels: number[], centers: Mat) => X.reduce((s, x, i) => s + sq(x, centers[labels[i]]), 0);

/** Один шаг Ллойда: назначение → пересчёт центров. */
export function kmeansStep(X: Mat, centers: Mat) {
  const labels = assign(X, centers);
  return { labels, centers: updateCenters(X, labels, centers) };
}

/** k-means до сходимости (метки перестали меняться). Возвращает историю центров для анимации. */
export function kmeans(X: Mat, init: Mat, maxIter = 300) {
  let centers = init.map((c) => [...c]);
  let labels = assign(X, centers);
  const history: Mat[] = [centers];
  for (let it = 0; it < maxIter; it++) {
    centers = updateCenters(X, labels, centers);
    history.push(centers);
    const next = assign(X, centers);
    const same = next.every((l, i) => l === labels[i]);
    labels = next;
    if (same) break;
  }
  return { labels, centers, inertia: inertia(X, labels, centers), history };
}

/** k-means++: первый центр случайно, следующие — с вероятностью ∝ квадрату расстояния до ближайшего центра. */
export function kmeansPlusPlus(X: Mat, k: number, rng: Rng): Mat {
  const centers: Mat = [X[Math.floor(rng.next() * X.length)]];
  while (centers.length < k) {
    const d = X.map((x) => Math.min(...centers.map((c) => sq(x, c))));
    const tot = d.reduce((a, v) => a + v, 0);
    let r = rng.next() * tot;
    let i = 0;
    while (i < X.length - 1 && r >= d[i]) { r -= d[i]; i++; }
    centers.push(X[i]);
  }
  return centers.map((c) => [...c]);
}

// ───────────────────────────── DBSCAN ─────────────────────────────

export type PointKind = 'core' | 'border' | 'noise';

/** DBSCAN как в sklearn: окрестность — расстояние ≤ eps, сама точка считается; кластеры нумеруются в порядке обхода. */
export function dbscan(X: Mat, eps: number, minSamples: number) {
  const n = X.length;
  const nb = X.map((a) => range(n).filter((j) => distance(a, X[j]) <= eps));
  const core = nb.map((s) => s.length >= minSamples);
  const labels = new Array(n).fill(-1);
  let cluster = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -1 || !core[i]) continue;
    const stack = [i];
    labels[i] = cluster;
    while (stack.length) {
      const p = stack.pop()!;
      if (!core[p]) continue;
      for (const q of nb[p]) if (labels[q] === -1) { labels[q] = cluster; stack.push(q); }
    }
    cluster++;
  }
  const kinds: PointKind[] = labels.map((l, i) => (core[i] ? 'core' : l >= 0 ? 'border' : 'noise'));
  return { labels, core, kinds, nClusters: cluster, neighbors: nb };
}

// ───────────────────────────── PCA ─────────────────────────────

export function covariance(X: Mat): { mean: Vec; cov: Mat } {
  const n = X.length;
  const d = X[0].length;
  const mean = range(d).map((j) => X.reduce((s, x) => s + x[j], 0) / n);
  const cov = range(d).map((a) => range(d).map((b) => X.reduce((s, x) => s + (x[a] - mean[a]) * (x[b] - mean[b]), 0) / (n - 1)));
  return { mean, cov };
}

export interface PcaModel {
  mean: Vec;
  /** строки — главные компоненты (как components_ в sklearn) */
  components: Mat;
  explainedVariance: Vec;
  explainedVarianceRatio: Vec;
}

/** PCA через собственные векторы ковариации (ddof = 1). Знак компоненты: наибольшая по модулю координата > 0 (как svd_flip в sklearn). */
export function pcaFit(X: Mat, nComponents = X[0].length): PcaModel {
  const { mean, cov } = covariance(X);
  const { values, vectors } = eigSym(cov);
  const total = values.reduce((a, v) => a + v, 0);
  const comps = range(nComponents).map((j) => vectors.map((r) => r[j]));
  return {
    mean,
    components: comps,
    explainedVariance: values.slice(0, nComponents),
    explainedVarianceRatio: values.slice(0, nComponents).map((v) => v / total),
  };
}

export const pcaTransform = (m: PcaModel, X: Mat): Mat =>
  X.map((x) => m.components.map((c) => c.reduce((s, v, j) => s + v * (x[j] - m.mean[j]), 0)));

export const pcaInverse = (m: PcaModel, Z: Mat): Mat =>
  Z.map((z) => m.mean.map((mu, j) => mu + z.reduce((s, v, k) => s + v * m.components[k][j], 0)));

/** Дисперсия проекции центрированных данных на единичное направление u (ddof = 1). */
export function projectedVariance(X: Mat, u: Vec): number {
  const { mean } = covariance(X);
  const nu = Math.hypot(...u);
  const p = X.map((x) => x.reduce((s, v, j) => s + (v - mean[j]) * u[j], 0) / nu);
  return p.reduce((s, v) => s + v * v, 0) / (X.length - 1);
}

/** Собственные значения симметричной 2×2 матрицы [[a, b], [b, c]] по формуле. */
export function eig2(a: number, b: number, c: number): [number, number] {
  const m = (a + c) / 2;
  const r = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  return [m + r, m - r];
}

// ───────────────────────────── кодирование категорий ─────────────────────────────

/** One-hot: категории по возрастанию (как OneHotEncoder). */
export function oneHot(cats: string[]): { categories: string[]; matrix: number[][] } {
  const categories = [...new Set(cats)].sort();
  return { categories, matrix: cats.map((c) => categories.map((k) => (k === c ? 1 : 0))) };
}

/** Таблица target encoding со сглаживанием: (Σy_c + m·prior) / (n_c + m); prior — среднее y по обучающим строкам. */
export function targetEncodingTable(cats: string[], y: number[], m: number, rows = range(cats.length)) {
  const prior = rows.reduce((s, i) => s + y[i], 0) / rows.length;
  const stat = new Map<string, { s: number; n: number }>();
  for (const i of rows) { const e = stat.get(cats[i]) ?? { s: 0, n: 0 }; e.s += y[i]; e.n++; stat.set(cats[i], e); }
  const table = new Map<string, number>();
  for (const [c, { s, n }] of stat) table.set(c, (s + m * prior) / (n + m));
  return { prior, table };
}

/** Применение: неизвестная категория → prior. */
export function targetEncode(cats: string[], y: number[], m: number, apply: string[] = cats): number[] {
  const { prior, table } = targetEncodingTable(cats, y, m);
  return apply.map((c) => table.get(c) ?? prior);
}

/** Out-of-fold: значение для строки считается по таблице, построенной без её фолда. */
export function targetEncodeOof(cats: string[], y: number[], m: number, folds: { train: number[]; val: number[] }[]): number[] {
  const out = new Array(cats.length).fill(NaN);
  for (const f of folds) {
    const { prior, table } = targetEncodingTable(cats, y, m, f.train);
    for (const i of f.val) out[i] = table.get(cats[i]) ?? prior;
  }
  return out;
}
