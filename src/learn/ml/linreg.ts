/**
 * Линейная регрессия: ŷ = Xw + b, MSE = (1/n)·Σ(ŷᵢ − yᵢ)².
 * Градиент: ∂MSE/∂w = (2/n)·Xᵀ(ŷ − y), ∂MSE/∂b = (2/n)·Σ(ŷᵢ − yᵢ).
 * Эталоны — tests/fixtures/linreg.json (numpy.linalg.lstsq, sklearn.LinearRegression).
 */
import { type Mat, type Vec, col, dot, eigSym, matmul, matvec, mean, solve, transpose, withOnes } from './linalg';

export interface LinModel {
  w: Vec;
  b: number;
}

export const predict = (X: Mat, m: LinModel): Vec => X.map((r) => dot(r, m.w) + m.b);

export function mse(yTrue: Vec, yPred: Vec): number {
  let s = 0;
  for (let i = 0; i < yTrue.length; i++) s += (yPred[i] - yTrue[i]) ** 2;
  return s / yTrue.length;
}

export function mseGrad(X: Mat, y: Vec, m: LinModel): { dw: Vec; db: number } {
  const n = X.length;
  const r = predict(X, m).map((p, i) => p - y[i]);
  const dw = m.w.map((_, j) => (2 / n) * r.reduce((s, ri, i) => s + ri * X[i][j], 0));
  const db = (2 / n) * r.reduce((s, ri) => s + ri, 0);
  return { dw, db };
}

/** Один шаг градиентного спуска: θ ← θ − η·∇MSE. */
export function gdStep(X: Mat, y: Vec, m: LinModel, lr: number): LinModel {
  const { dw, db } = mseGrad(X, y, m);
  return { w: m.w.map((wj, j) => wj - lr * dw[j]), b: m.b - lr * db };
}

export interface GdRun {
  path: LinModel[];
  loss: number[];
  diverged: boolean;
}

/** steps шагов GD от init; останавливается, если потери улетели в бесконечность. */
export function gdFit(X: Mat, y: Vec, lr: number, steps: number, init?: LinModel): GdRun {
  let m: LinModel = init ?? { w: X[0].map(() => 0), b: 0 };
  const path = [m];
  const loss = [mse(y, predict(X, m))];
  for (let t = 0; t < steps; t++) {
    m = gdStep(X, y, m, lr);
    const l = mse(y, predict(X, m));
    path.push(m);
    loss.push(l);
    if (!Number.isFinite(l) || l > 1e12) return { path, loss, diverged: true };
  }
  return { path, loss, diverged: false };
}

/** Нормальное уравнение для [1 | X]: (AᵀA)θ = Aᵀy. На практике — lstsq/solve, а не явная обратная матрица. */
export function normalEquation(X: Mat, y: Vec): LinModel {
  const A = withOnes(X);
  const At = transpose(A);
  const theta = solve(matmul(At, A), matvec(At, y));
  return { b: theta[0], w: theta.slice(1) };
}

/**
 * Наибольший шаг, при котором GD на MSE ещё сходится: η < 2/λ_max(H), H = (2/n)·AᵀA (A = [1 | X]).
 */
export function maxStableLr(X: Mat): number {
  const A = withOnes(X);
  const H = matmul(transpose(A), A).map((r) => r.map((v) => (2 / X.length) * v));
  return 2 / eigSym(H).values[0];
}

export type GdRegime = 'monotone' | 'oscillating' | 'cycle' | 'diverge';

/**
 * Режим GD на параболе f(w) = a·(w − c)², a > 0: отклонение умножается на r = 1 − 2aη за шаг.
 * 0 ≤ r < 1 — плавно сходится, −1 < r < 0 — сходится, перескакивая минимум, r = −1 — вечные качели, |r| > 1 — расходится.
 */
export function quadRegime(a: number, lr: number): GdRegime {
  const r = 1 - 2 * a * lr;
  if (Math.abs(r + 1) < 1e-12) return 'cycle';
  if (Math.abs(r) > 1) return 'diverge';
  return r < 0 ? 'oscillating' : 'monotone';
}

/** Сетка MSE(w, b) для одного признака — поверхность потерь. */
export function lossGrid(x: Vec, y: Vec, wRange: [number, number], bRange: [number, number], n: number): number[][] {
  const X = x.map((v) => [v]);
  return Array.from({ length: n }, (_, i) => {
    const b = bRange[0] + ((bRange[1] - bRange[0]) * i) / (n - 1);
    return Array.from({ length: n }, (_, j) => {
      const w = wRange[0] + ((wRange[1] - wRange[0]) * j) / (n - 1);
      return mse(y, predict(X, { w: [w], b }));
    });
  });
}

/** StandardScaler: z = (x − μ)/σ, σ — смещённое (ddof = 0), как в sklearn. Нулевой σ заменяется на 1. */
export function standardize(X: Mat): { Z: Mat; mu: Vec; sigma: Vec } {
  const d = X[0].length;
  const mu: Vec = [];
  const sigma: Vec = [];
  for (let j = 0; j < d; j++) {
    const c = col(X, j);
    const m = mean(c);
    const s = Math.sqrt(mean(c.map((v) => (v - m) ** 2)));
    mu.push(m);
    sigma.push(s === 0 ? 1 : s);
  }
  return { Z: X.map((r) => r.map((v, j) => (v - mu[j]) / sigma[j])), mu, sigma };
}

/** Коэффициент детерминации R² = 1 − SS_res/SS_tot. */
export function r2(yTrue: Vec, yPred: Vec): number {
  const m = mean(yTrue);
  let res = 0;
  let tot = 0;
  for (let i = 0; i < yTrue.length; i++) {
    res += (yTrue[i] - yPred[i]) ** 2;
    tot += (yTrue[i] - m) ** 2;
  }
  return 1 - res / tot;
}
