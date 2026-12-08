/** Синтетические датасеты для моделей учебника (детерминированные — один и тот же сид даёт те же точки). */
import { Rng } from '../../lib/random';

export function gaussian(rng: Rng): number {
  // Box–Muller
  const u = 1 - rng.next();
  const v = rng.next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** y = w·x + b + шум, x равномерно на [lo, hi]. */
export function line1d(seed: number, n: number, w: number, b: number, noise: number, lo = 0, hi = 10) {
  const rng = new Rng(seed);
  const x: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const xi = lo + (hi - lo) * rng.next();
    x.push(xi);
    y.push(w * xi + b + noise * gaussian(rng));
  }
  return { x, y };
}

/** Два гауссовых облака: класс 0 вокруг c0, класс 1 вокруг c1. */
export function blobs2(seed: number, nPerClass: number, c0: [number, number], c1: [number, number], spread: number) {
  const rng = new Rng(seed);
  const X: number[][] = [];
  const y: number[] = [];
  for (const [cls, c] of [[0, c0], [1, c1]] as const) {
    for (let i = 0; i < nPerClass; i++) {
      X.push([c[0] + spread * gaussian(rng), c[1] + spread * gaussian(rng)]);
      y.push(cls);
    }
  }
  return { X, y };
}

/** Выборка из N(mu, sigma²). */
export function normalSample(seed: number, n: number, mu: number, sigma: number): number[] {
  const rng = new Rng(seed);
  return Array.from({ length: n }, () => mu + sigma * gaussian(rng));
}

/**
 * Регрессия с d признаками: часть полезные, часть шум, пара коррелированных.
 * Возвращает уже стандартизованные X (удобно для путей регуляризации).
 */
export function regressionData(seed: number, n: number, trueW: number[], noise: number, corrPairs: [number, number, number][] = []) {
  const rng = new Rng(seed);
  const d = trueW.length;
  const X = Array.from({ length: n }, () => Array.from({ length: d }, () => gaussian(rng)));
  for (const [a, bIdx, rho] of corrPairs) for (const row of X) row[bIdx] = rho * row[a] + Math.sqrt(1 - rho * rho) * row[bIdx];
  const y = X.map((row) => row.reduce((s, v, j) => s + v * trueW[j], 0) + noise * gaussian(rng));
  return { X, y };
}
