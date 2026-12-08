/**
 * Регуляризация в параметризации sklearn (свободный член не штрафуется, считаем на центрированных данных):
 *   Ridge:      ‖y − Xw − b‖² + α‖w‖²
 *   Lasso:      (1/2n)‖y − Xw − b‖² + α‖w‖₁
 *   ElasticNet: (1/2n)‖y − Xw − b‖² + α·ρ‖w‖₁ + (α(1 − ρ)/2)‖w‖²,  ρ = l1_ratio
 * Эталоны — tests/fixtures/regularization.json (sklearn.linear_model.Ridge / Lasso / ElasticNet).
 */
import { type Mat, type Vec, col, dot, identity, matmul, matvec, mean, solve, transpose } from './linalg';
import type { LinModel } from './linreg';

/** Soft-thresholding: S(z, t) = sign(z)·max(|z| − t, 0) — именно он зануляет веса в L1. */
export function softThreshold(z: number, t: number): number {
  if (z > t) return z - t;
  if (z < -t) return z + t;
  return 0;
}

function center(X: Mat, y: Vec) {
  const d = X[0].length;
  const mx = Array.from({ length: d }, (_, j) => mean(col(X, j)));
  const my = mean(y);
  return { Xc: X.map((r) => r.map((v, j) => v - mx[j])), yc: y.map((v) => v - my), mx, my };
}

/** Ridge в замкнутой форме: w = (XcᵀXc + αI)⁻¹Xcᵀyc, b = ȳ − x̄ᵀw. */
export function ridge(X: Mat, y: Vec, alpha: number): LinModel {
  const { Xc, yc, mx, my } = center(X, y);
  const Xt = transpose(Xc);
  const A = matmul(Xt, Xc);
  const I = identity(A.length);
  const w = solve(A.map((r, i) => r.map((v, j) => v + alpha * I[i][j])), matvec(Xt, yc));
  return { w, b: my - dot(mx, w) };
}

/**
 * Elastic Net координатным спуском (Lasso — частный случай l1Ratio = 1).
 * Шаг по координате j: w_j = S(x_jᵀr_j/n, αρ) / (‖x_j‖²/n + α(1 − ρ)), r_j — остаток без вклада j-го признака.
 */
export function elasticNet(X: Mat, y: Vec, alpha: number, l1Ratio: number, opts: { tol?: number; maxIter?: number; init?: Vec } = {}): LinModel & { iters: number } {
  const { tol = 1e-10, maxIter = 10000, init } = opts;
  const { Xc, yc, mx, my } = center(X, y);
  const n = X.length;
  const d = X[0].length;
  const cols = Array.from({ length: d }, (_, j) => col(Xc, j));
  const sq = cols.map((c) => dot(c, c) / n);
  const w = init ? [...init] : Array.from({ length: d }, () => 0);
  const r = yc.map((v, i) => v - dot(Xc[i], w));
  const l1 = alpha * l1Ratio;
  const l2 = alpha * (1 - l1Ratio);
  let iters = 0;
  for (; iters < maxIter; iters++) {
    let maxDelta = 0;
    for (let j = 0; j < d; j++) {
      if (sq[j] === 0) continue;
      const c = cols[j];
      const old = w[j];
      let rho = 0;
      for (let i = 0; i < n; i++) rho += c[i] * (r[i] + c[i] * old);
      const next = softThreshold(rho / n, l1) / (sq[j] + l2);
      if (next !== old) {
        for (let i = 0; i < n; i++) r[i] -= c[i] * (next - old);
        w[j] = next;
        maxDelta = Math.max(maxDelta, Math.abs(next - old));
      }
    }
    if (maxDelta < tol) break;
  }
  return { w, b: my - dot(mx, w), iters };
}

export const lasso = (X: Mat, y: Vec, alpha: number) => elasticNet(X, y, alpha, 1);

export type Penalty = 'ridge' | 'lasso' | 'elastic';

/** Путь весов: для каждого α из списка — веса модели (с тёплым стартом для координатного спуска). */
export function weightPath(X: Mat, y: Vec, alphas: Vec, penalty: Penalty, l1Ratio = 0.5): Vec[] {
  let prev: Vec | undefined;
  return alphas.map((a) => {
    if (penalty === 'ridge') return ridge(X, y, a).w;
    const m = elasticNet(X, y, a, penalty === 'lasso' ? 1 : l1Ratio, { init: prev, tol: 1e-9 });
    prev = m.w;
    return m.w;
  });
}

/** Наименьшее α, при котором Lasso зануляет все веса: α_max = max_j |x_jᵀyc| / n. */
export function lassoAlphaMax(X: Mat, y: Vec): number {
  const { Xc, yc } = center(X, y);
  const n = X.length;
  return Math.max(...transpose(Xc).map((c) => Math.abs(dot(c, yc)) / n));
}

/** log-равномерная сетка от hi до lo (как в sklearn lasso_path — по убыванию). */
export function logspace(hi: number, lo: number, k: number): Vec {
  return Array.from({ length: k }, (_, i) => hi * (lo / hi) ** (i / (k - 1)));
}

/**
 * Минимум квадратичного лосса со штрафом в 2D-геометрии:
 *   (w − w*)ᵀA(w − w*) + λ·(ρ‖w‖₁ + (1 − ρ)/2·‖w‖²),  A — симметричная положительно определённая.
 * ρ = 0 — чистый L2 (решается системой), иначе координатный спуск с soft-thresholding.
 */
export function penalizedQuadratic(A: Mat, wStar: Vec, lambda: number, rho: number, iters = 2000): Vec {
  const d = wStar.length;
  const l1 = lambda * rho;
  const l2 = lambda * (1 - rho);
  // ∇ = 2A(w − w*) + l1·sign(w) + l2·w
  if (l1 === 0) {
    const M = A.map((r, i) => r.map((v, j) => 2 * v + (i === j ? l2 : 0)));
    return solve(M, matvec(A, wStar).map((v) => 2 * v));
  }
  const w = [...wStar];
  for (let t = 0; t < iters; t++) {
    let delta = 0;
    for (let j = 0; j < d; j++) {
      // часть градиента по w_j без диагонального члена: 2·Σ_{k≠j} A_jk(w_k − w*_k) − 2A_jj w*_j
      let c = -2 * A[j][j] * wStar[j];
      for (let k = 0; k < d; k++) if (k !== j) c += 2 * A[j][k] * (w[k] - wStar[k]);
      const next = softThreshold(-c, l1) / (2 * A[j][j] + l2);
      delta = Math.max(delta, Math.abs(next - w[j]));
      w[j] = next;
    }
    if (delta < 1e-12) break;
  }
  return w;
}
