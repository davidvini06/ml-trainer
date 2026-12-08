/**
 * Пропуски и мониторинг: SimpleImputer, MissingIndicator (как в sklearn), PSI и статистика Колмогорова–Смирнова для дрейфа.
 * Пропуск — null.
 */
type Cell = number | null;

export type ImputeStrategy = 'mean' | 'median' | 'most_frequent' | 'constant';

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Самое частое значение; при равенстве — наименьшее (как SimpleImputer(strategy="most_frequent")). */
export function mode(v: number[]): number {
  const c = new Map<number, number>();
  for (const x of v) c.set(x, (c.get(x) ?? 0) + 1);
  let best = Infinity;
  let bn = -1;
  for (const [x, n] of c) if (n > bn || (n === bn && x < best)) { best = x; bn = n; }
  return best;
}

/** Статистики по столбцам train (без пропусков). */
export function imputeFit(X: Cell[][], strategy: ImputeStrategy, fill = 0): number[] {
  return range(X[0].length).map((j) => {
    const v = X.map((r) => r[j]).filter((x): x is number => x !== null);
    if (strategy === 'constant') return fill;
    if (!v.length) return NaN;
    if (strategy === 'mean') return v.reduce((a, x) => a + x, 0) / v.length;
    if (strategy === 'median') return median(v);
    return mode(v);
  });
}

export const imputeTransform = (X: Cell[][], stats: number[]): number[][] => X.map((r) => r.map((x, j) => (x === null ? stats[j] : x)));

/** MissingIndicator(features="missing-only"): индексы столбцов, где в train были пропуски. */
export const missingColumns = (X: Cell[][]) => range(X[0].length).filter((j) => X.some((r) => r[j] === null));

export const missingIndicator = (X: Cell[][], cols: number[]) => X.map((r) => cols.map((j) => (r[j] === null ? 1 : 0)));

/** SimpleImputer(add_indicator=True): заполненные значения + индикаторы пропуска справа. */
export function imputeWithIndicator(Xtrain: Cell[][], X: Cell[][], strategy: ImputeStrategy) {
  const stats = imputeFit(Xtrain, strategy);
  const cols = missingColumns(Xtrain);
  const filled = imputeTransform(X, stats);
  const ind = missingIndicator(X, cols);
  return filled.map((r, i) => [...r, ...ind[i]]);
}

// ───────────────────────────── дрейф ─────────────────────────────

/** Квантиль с линейной интерполяцией (как np.quantile по умолчанию). */
export function quantile(v: number[], q: number): number {
  const s = [...v].sort((a, b) => a - b);
  const pos = q * (s.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

/** Внутренние границы бинов — квантили эталона k/B, k = 1..B−1 (крайние бины открыты). */
export const psiEdges = (ref: number[], bins = 10) => range(bins - 1).map((k) => quantile(ref, (k + 1) / bins));

/** Доли по бинам: бин i — (e_{i−1}, e_i], как np.searchsorted(edges, x, side="left"). */
export function binShares(x: number[], edges: number[]): number[] {
  const c = new Array(edges.length + 1).fill(0);
  for (const v of x) {
    let i = 0;
    while (i < edges.length && v > edges[i]) i++;
    c[i]++;
  }
  return c.map((n) => n / x.length);
}

/**
 * PSI = Σ (q_i − p_i)·ln(q_i/p_i): p — доли эталона, q — текущих данных по тем же бинам.
 * Доли ниже eps поднимаем до eps, чтобы пустой бин не давал бесконечность.
 */
export function psiFromShares(p: number[], q: number[], eps = 1e-4): number {
  return p.reduce((s, pi, i) => { const a = Math.max(pi, eps); const b = Math.max(q[i], eps); return s + (b - a) * Math.log(b / a); }, 0);
}

export function psi(ref: number[], cur: number[], bins = 10, eps = 1e-4): number {
  const e = psiEdges(ref, bins);
  return psiFromShares(binShares(ref, e), binShares(cur, e), eps);
}

/** Двухвыборочная статистика Колмогорова–Смирнова: max |F_a(x) − F_b(x)| (как scipy.stats.ks_2samp(...).statistic). */
export function ksStatistic(a: number[], b: number[]): number {
  const A = [...a].sort((x, y) => x - y);
  const B = [...b].sort((x, y) => x - y);
  let i = 0;
  let j = 0;
  let d = 0;
  while (i < A.length && j < B.length) {
    const v = Math.min(A[i], B[j]);
    while (i < A.length && A[i] <= v) i++;
    while (j < B.length && B[j] <= v) j++;
    d = Math.max(d, Math.abs(i / A.length - j / B.length));
  }
  return d;
}
