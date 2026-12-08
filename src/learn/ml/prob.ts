/**
 * Вероятность для ML и правила numpy-размерностей (Блок 0).
 * Эталоны — tests/fixtures/basics.json (scipy.stats, numpy.broadcast_shapes).
 */

/** P(A|B) по формуле Байеса для бинарного теста: prior = P(болен), sens = P(+|болен), spec = P(−|здоров). */
export function bayesPositive(prior: number, sens: number, spec: number): number {
  const tp = prior * sens;
  const fp = (1 - prior) * (1 - spec);
  return tp / (tp + fp);
}

export function normalPdf(x: number, mu: number, sigma: number): number {
  return Math.exp(-((x - mu) ** 2) / (2 * sigma * sigma)) / (sigma * Math.sqrt(2 * Math.PI));
}

/** Σ ln N(xᵢ | μ, σ²). */
export function normalLogLik(xs: number[], mu: number, sigma: number): number {
  const n = xs.length;
  let ss = 0;
  for (const x of xs) ss += (x - mu) ** 2;
  return -0.5 * n * Math.log(2 * Math.PI * sigma * sigma) - ss / (2 * sigma * sigma);
}

/** Σ ln Bernoulli(yᵢ | p). */
export function bernoulliLogLik(ys: number[], p: number): number {
  let s = 0;
  for (const y of ys) s += y ? Math.log(p) : Math.log(1 - p);
  return s;
}

/** MLE нормального распределения: μ̂ = среднее, σ̂² = смещённая дисперсия (делим на n). */
export function normalMle(xs: number[]): { mu: number; sigma: number } {
  const mu = xs.reduce((a, b) => a + b, 0) / xs.length;
  const v = xs.reduce((a, x) => a + (x - mu) ** 2, 0) / xs.length;
  return { mu, sigma: Math.sqrt(v) };
}

export function binomialPmf(k: number, n: number, p: number): number {
  let c = 1;
  for (let i = 1; i <= k; i++) c = (c * (n - k + i)) / i;
  return c * p ** k * (1 - p) ** (n - k);
}

export type Shape = number[];

/** Правило broadcasting numpy: выравниваем по правому краю, оси совпадают или одна из них равна 1. null — несовместимы. */
export function broadcastShape(a: Shape, b: Shape): Shape | null {
  const n = Math.max(a.length, b.length);
  const out: Shape = [];
  for (let i = 0; i < n; i++) {
    const x = a[a.length - n + i] ?? 1;
    const y = b[b.length - n + i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) return null;
    out.push(x === 1 ? y : x);
  }
  return out;
}

/** Форма результата a @ b (numpy.matmul) для массивов с ndim ≥ 1. null — несовместимы. */
export function matmulShape(a: Shape, b: Shape): Shape | null {
  if (!a.length || !b.length) return null;
  const A = a.length === 1 ? [1, a[0]] : a;
  const B = b.length === 1 ? [b[0], 1] : b;
  if (A[A.length - 1] !== B[B.length - 2]) return null;
  const batch = broadcastShape(A.slice(0, -2), B.slice(0, -2));
  if (!batch) return null;
  const out = [...batch, A[A.length - 2], B[B.length - 1]];
  if (b.length === 1) out.splice(out.length - 1, 1);
  if (a.length === 1) out.splice(out.length - (b.length === 1 ? 1 : 2), 1);
  return out;
}

/** Форма после sum(axis) (keepdims=False/True). */
export function reduceShape(a: Shape, axis: number, keepdims = false): Shape {
  const ax = axis < 0 ? a.length + axis : axis;
  return keepdims ? a.map((v, i) => (i === ax ? 1 : v)) : a.filter((_, i) => i !== ax);
}

export const shapeStr = (s: Shape | null): string => (s === null ? 'ошибка' : `(${s.join(', ')}${s.length === 1 ? ',' : ''})`);

/** erf по Абрамовицу–Стегуну 7.1.26 (абсолютная ошибка < 1,5·10⁻⁷) — для моделей учебника этого достаточно. */
export function erf(x: number): number {
  const s = Math.sign(x);
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

/** Функция распределения N(μ, σ²). */
export const normalCdf = (x: number, mu = 0, sigma = 1) => 0.5 * (1 + erf((x - mu) / (sigma * Math.SQRT2)));
