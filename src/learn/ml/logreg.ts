/**
 * Логистическая регрессия: p = σ(Xw + b), log loss = −(1/n)·Σ[yᵢ·ln pᵢ + (1 − yᵢ)·ln(1 − pᵢ)].
 * Градиент: ∂L/∂w = (1/n)·Xᵀ(p − y), ∂L/∂b = (1/n)·Σ(pᵢ − yᵢ).
 * Эталоны — tests/fixtures/logreg.json (sklearn.metrics.log_loss, scipy.special.expit).
 */
import { type Mat, type Vec, dot } from './linalg';
import type { LinModel } from './linreg';

/** Численно устойчивая сигмоида: для z < 0 считаем через e^z, чтобы не было exp(большое). */
export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/** ln(1 + e^z) без переполнения. */
export function softplus(z: number): number {
  return z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
}

export const logits = (X: Mat, m: LinModel): Vec => X.map((r) => dot(r, m.w) + m.b);
export const predictProba = (X: Mat, m: LinModel): Vec => logits(X, m).map(sigmoid);
export const predictClass = (X: Mat, m: LinModel, threshold = 0.5): number[] => predictProba(X, m).map((p) => (p >= threshold ? 1 : 0));

/** Log loss по вероятностям (с обрезкой p в [eps, 1 − eps], как это делают библиотеки). */
export function logLoss(y: Vec, p: Vec, eps = 1e-15): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) {
    const q = Math.min(1 - eps, Math.max(eps, p[i]));
    s -= y[i] * Math.log(q) + (1 - y[i]) * Math.log(1 - q);
  }
  return s / y.length;
}

/** Log loss по логитам: ℓ = softplus(z) − y·z — точно и без обрезки. */
export function logLossFromLogits(y: Vec, z: Vec): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += softplus(z[i]) - y[i] * z[i];
  return s / y.length;
}

/** Градиент log loss; sw — веса объектов (sample_weight / class_weight), лосс нормируется на Σ sw. */
export function logGrad(X: Mat, y: Vec, m: LinModel, sw?: Vec): { dw: Vec; db: number } {
  const n = X.length;
  const total = sw ? sw.reduce((a, v) => a + v, 0) : n;
  const r = predictProba(X, m).map((p, i) => (p - y[i]) * (sw ? sw[i] : 1));
  return {
    dw: m.w.map((_, j) => r.reduce((s, ri, i) => s + ri * X[i][j], 0) / total),
    db: r.reduce((s, ri) => s + ri, 0) / total,
  };
}

/** GD по log loss (+ необязательный L2-штраф (λ/2)·‖w‖², свободный член не штрафуется). */
export function logFit(X: Mat, y: Vec, lr: number, steps: number, l2 = 0, init?: LinModel, sw?: Vec): { model: LinModel; loss: number[] } {
  let m: LinModel = init ?? { w: X[0].map(() => 0), b: 0 };
  const loss: number[] = [];
  for (let t = 0; t < steps; t++) {
    const { dw, db } = logGrad(X, y, m, sw);
    m = { w: m.w.map((wj, j) => wj - lr * (dw[j] + l2 * wj)), b: m.b - lr * db };
    loss.push(logLossFromLogits(y, logits(X, m)));
  }
  return { model: m, loss };
}

/** Граница решений в 2D при пороге t: w₁x₁ + w₂x₂ + b = logit(t). Возвращает x₂(x₁) или null, если w₂ = 0. */
export function boundaryY(m: LinModel, x1: number, threshold = 0.5): number | null {
  const [w1, w2] = m.w;
  if (Math.abs(w2) < 1e-12) return null;
  const z = Math.log(threshold / (1 - threshold));
  return (z - m.b - w1 * x1) / w2;
}
