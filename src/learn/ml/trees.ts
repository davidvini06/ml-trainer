/**
 * Решающие деревья, бэггинг, случайный лес и градиентный бустинг — как в sklearn (CART, бинарные сплиты по порогу).
 * Порог — середина между соседними различными значениями признака; сплит выбирается по минимуму взвешенной impurity потомков,
 * при равенстве остаётся первый найденный (признаки по порядку, пороги по возрастанию).
 */
import { Rng } from '../../lib/random';

type Vec = number[];
type Mat = number[][];

export type Criterion = 'gini' | 'entropy' | 'mse';

// ───────────────────────── impurity ─────────────────────────

/** Gini по счётчикам классов: 1 − Σ p_k². */
export function gini(counts: Vec): number {
  const n = counts.reduce((a, v) => a + v, 0);
  if (n === 0) return 0;
  return 1 - counts.reduce((s, c) => s + (c / n) ** 2, 0);
}

/** Энтропия в битах: −Σ p_k log₂ p_k (0·log 0 = 0). */
export function entropy(counts: Vec): number {
  const n = counts.reduce((a, v) => a + v, 0);
  if (n === 0) return 0;
  return counts.reduce((s, c) => (c > 0 ? s - (c / n) * Math.log2(c / n) : s), 0);
}

/** Дисперсия (MSE относительно среднего) — impurity регрессионного узла. */
export function variance(y: Vec): number {
  if (!y.length) return 0;
  const m = y.reduce((a, v) => a + v, 0) / y.length;
  return y.reduce((s, v) => s + (v - m) ** 2, 0) / y.length;
}

export function classCounts(y: Vec, k: number): Vec {
  const c = new Array(k).fill(0);
  for (const v of y) c[v]++;
  return c;
}

/** Прирост информации: I(родитель) − (n_L/n)·I(L) − (n_R/n)·I(R). */
export function informationGain(parent: Vec, left: Vec, right: Vec, imp: (c: Vec) => number = entropy): number {
  const n = parent.reduce((a, v) => a + v, 0);
  const nl = left.reduce((a, v) => a + v, 0);
  const nr = right.reduce((a, v) => a + v, 0);
  return imp(parent) - (nl / n) * imp(left) - (nr / n) * imp(right);
}

// ───────────────────────── поиск сплита ─────────────────────────

export interface Split {
  feature: number;
  threshold: number;
  /** Взвешенная impurity потомков. */
  childImpurity: number;
  /** Impurity узла минус взвешенная impurity потомков. */
  gain: number;
}

export interface ThresholdScan {
  thresholds: number[];
  childImpurity: number[];
}

/** Перебор всех порогов одного признака: для графика «impurity от порога» и для поиска лучшего сплита. */
export function scanFeature(xs: Vec, y: Vec, criterion: Criterion, nClasses = 2): ThresholdScan {
  const idx = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const n = idx.length;
  const thresholds: number[] = [];
  const childImpurity: number[] = [];
  if (criterion === 'mse') {
    let sumL = 0;
    let sqL = 0;
    let sumT = 0;
    let sqT = 0;
    for (const i of idx) { sumT += y[i]; sqT += y[i] * y[i]; }
    for (let k = 0; k < n - 1; k++) {
      const v = y[idx[k]];
      sumL += v;
      sqL += v * v;
      const a = xs[idx[k]];
      const b = xs[idx[k + 1]];
      if (b <= a) continue;
      const nl = k + 1;
      const nr = n - nl;
      const sseL = sqL - (sumL * sumL) / nl;
      const sseR = sqT - sqL - ((sumT - sumL) ** 2) / nr;
      thresholds.push(midpoint(a, b));
      childImpurity.push((sseL + sseR) / n);
    }
  } else {
    const imp = criterion === 'gini' ? gini : entropy;
    const left = new Array(nClasses).fill(0);
    const total = classCounts(idx.map((i) => y[i]), nClasses);
    for (let k = 0; k < n - 1; k++) {
      left[y[idx[k]]]++;
      const a = xs[idx[k]];
      const b = xs[idx[k + 1]];
      if (b <= a) continue;
      const right = total.map((t, c) => t - left[c]);
      const nl = k + 1;
      childImpurity.push((nl / n) * imp(left) + ((n - nl) / n) * imp(right));
      thresholds.push(midpoint(a, b));
    }
  }
  return { thresholds, childImpurity };
}

/** Середина, как в sklearn: если из-за округления она совпала с правым значением — берём левое. */
const midpoint = (a: number, b: number) => {
  const m = a / 2 + b / 2;
  return m === b ? a : m;
};

export function nodeImpurity(y: Vec, criterion: Criterion, nClasses = 2): number {
  if (criterion === 'mse') return variance(y);
  const c = classCounts(y, nClasses);
  return criterion === 'gini' ? gini(c) : entropy(c);
}

/** Лучший сплит по признакам features (по умолчанию — все). null, если делить нечего. */
export function bestSplit(X: Mat, y: Vec, criterion: Criterion, nClasses = 2, features?: number[]): Split | null {
  const feats = features ?? X[0].map((_, j) => j);
  const parent = nodeImpurity(y, criterion, nClasses);
  let best: Split | null = null;
  for (const j of feats) {
    const s = scanFeature(X.map((r) => r[j]), y, criterion, nClasses);
    for (let k = 0; k < s.thresholds.length; k++) {
      if (!best || s.childImpurity[k] < best.childImpurity - 1e-12) {
        best = { feature: j, threshold: s.thresholds[k], childImpurity: s.childImpurity[k], gain: parent - s.childImpurity[k] };
      }
    }
  }
  return best;
}

// ───────────────────────── дерево ─────────────────────────

export type TreeNode =
  | { leaf: true; value: Vec; n: number; impurity: number; depth: number }
  | { leaf: false; feature: number; threshold: number; left: TreeNode; right: TreeNode; n: number; impurity: number; depth: number; value: Vec };

export interface TreeOptions {
  criterion: Criterion;
  maxDepth?: number;
  minSamplesLeaf?: number;
  nClasses?: number;
  /** Сколько случайных признаков рассматривать в каждом узле (случайный лес); по умолчанию все. */
  maxFeatures?: number;
  rng?: Rng;
}

/** value листа: для классификации — доли классов, для регрессии — [среднее]. */
function leafValue(y: Vec, o: TreeOptions): Vec {
  if (o.criterion === 'mse') return [y.reduce((a, v) => a + v, 0) / y.length];
  const c = classCounts(y, o.nClasses ?? 2);
  return c.map((v) => v / y.length);
}

export function fitTree(X: Mat, y: Vec, o: TreeOptions, depth = 0): TreeNode {
  const k = o.nClasses ?? 2;
  const impurity = nodeImpurity(y, o.criterion, k);
  const value = leafValue(y, o);
  const leaf = { leaf: true as const, value, n: y.length, impurity, depth };
  const minLeaf = o.minSamplesLeaf ?? 1;
  if (impurity <= 1e-12 || y.length < 2 * minLeaf || (o.maxDepth !== undefined && depth >= o.maxDepth)) return leaf;
  const d = X[0].length;
  let feats: number[] | undefined;
  if (o.maxFeatures !== undefined && o.maxFeatures < d) {
    const all = X[0].map((_, j) => j);
    for (let i = all.length - 1; i > 0; i--) {
      const r = Math.floor(o.rng!.next() * (i + 1));
      [all[i], all[r]] = [all[r], all[i]];
    }
    feats = all.slice(0, o.maxFeatures);
  }
  const s = bestSplit(X, y, o.criterion, k, feats);
  if (!s) return leaf;
  const L: number[] = [];
  const R: number[] = [];
  X.forEach((r, i) => (r[s.feature] <= s.threshold ? L : R).push(i));
  if (L.length < minLeaf || R.length < minLeaf) return leaf;
  return {
    leaf: false, feature: s.feature, threshold: s.threshold, n: y.length, impurity, depth, value,
    left: fitTree(L.map((i) => X[i]), L.map((i) => y[i]), o, depth + 1),
    right: fitTree(R.map((i) => X[i]), R.map((i) => y[i]), o, depth + 1),
  };
}

export function treeValue(t: TreeNode, x: Vec): Vec {
  let node = t;
  while (!node.leaf) node = x[node.feature] <= node.threshold ? node.left : node.right;
  return node.value;
}

/** Класс с наибольшей долей (при равенстве — меньший номер, как argmax в numpy). */
export const argmax = (v: Vec) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
export const predictTreeClass = (t: TreeNode, X: Mat) => X.map((x) => argmax(treeValue(t, x)));
export const predictTreeReg = (t: TreeNode, X: Mat) => X.map((x) => treeValue(t, x)[0]);

export function treeDepth(t: TreeNode): number {
  return t.leaf ? t.depth : Math.max(treeDepth(t.left), treeDepth(t.right));
}

export function treeLeaves(t: TreeNode): number {
  return t.leaf ? 1 : treeLeaves(t.left) + treeLeaves(t.right);
}

/** Прямоугольные области листьев внутри окна (для 2D-картинки). */
export function leafRegions(t: TreeNode, box: [number, number, number, number]): { box: [number, number, number, number]; value: Vec }[] {
  if (t.leaf) return [{ box, value: t.value }];
  const [x0, x1, y0, y1] = box;
  if (t.feature === 0) {
    return [
      ...leafRegions(t.left, [x0, Math.min(x1, t.threshold), y0, y1]),
      ...leafRegions(t.right, [Math.max(x0, t.threshold), x1, y0, y1]),
    ];
  }
  return [
    ...leafRegions(t.left, [x0, x1, y0, Math.min(y1, t.threshold)]),
    ...leafRegions(t.right, [x0, x1, Math.max(y0, t.threshold), y1]),
  ];
}

// ───────────────────────── бэггинг и лес ─────────────────────────

/** Бутстрэп: n индексов с возвращением. */
export function bootstrap(n: number, rng: Rng): number[] {
  return Array.from({ length: n }, () => Math.floor(rng.next() * n));
}

/** Доля объектов, не попавших в бутстрэп (out-of-bag). */
export function oobFraction(idx: number[], n: number): number {
  const seen = new Set(idx);
  return (n - seen.size) / n;
}

/** Вероятность, что объект не попадёт в бутстрэп размера n: (1 − 1/n)ⁿ → 1/e. */
export const oobProbability = (n: number) => (1 - 1 / n) ** n;

/** Дисперсия среднего B одинаково распределённых моделей с попарной корреляцией ρ: ρσ² + (1 − ρ)σ²/B. */
export const ensembleVariance = (sigma2: number, rho: number, B: number) => rho * sigma2 + ((1 - rho) * sigma2) / B;

export interface Forest {
  trees: TreeNode[];
  bags: number[][];
}

/** Случайный лес / бэггинг: бутстрэп + (необязательно) случайные признаки в каждом узле. */
export function fitForest(X: Mat, y: Vec, nTrees: number, o: TreeOptions & { seed: number; bootstrap?: boolean }): Forest {
  const rng = new Rng(o.seed);
  const trees: TreeNode[] = [];
  const bags: number[][] = [];
  for (let b = 0; b < nTrees; b++) {
    const idx = o.bootstrap === false ? X.map((_, i) => i) : bootstrap(X.length, rng);
    bags.push(idx);
    trees.push(fitTree(idx.map((i) => X[i]), idx.map((i) => y[i]), { ...o, rng }));
  }
  return { trees, bags };
}

/** Среднее value по деревьям: вероятности классов (soft voting, как predict_proba у sklearn) или среднее для регрессии. */
export function forestValue(f: Forest, x: Vec): Vec {
  const acc = treeValue(f.trees[0], x).map(() => 0);
  for (const t of f.trees) treeValue(t, x).forEach((v, i) => { acc[i] += v / f.trees.length; });
  return acc;
}

// ───────────────────────── градиентный бустинг (MSE) ─────────────────────────

export interface Boosting {
  init: number;
  lr: number;
  trees: TreeNode[];
}

/**
 * Градиентный бустинг для квадратичного лосса: F₀ = ȳ, Fₘ = Fₘ₋₁ + η·hₘ, где hₘ — дерево на остатках y − Fₘ₋₁
 * (для MSE антиградиент равен остатку). Совпадает с GradientBoostingRegressor(loss='squared_error', subsample=1).
 */
export function fitBoosting(X: Mat, y: Vec, nTrees: number, lr: number, maxDepth: number): Boosting {
  const init = y.reduce((a, v) => a + v, 0) / y.length;
  const F = y.map(() => init);
  const trees: TreeNode[] = [];
  for (let m = 0; m < nTrees; m++) {
    const r = y.map((v, i) => v - F[i]);
    const t = fitTree(X, r, { criterion: 'mse', maxDepth });
    trees.push(t);
    X.forEach((x, i) => { F[i] += lr * treeValue(t, x)[0]; });
  }
  return { init, lr, trees };
}

/** Предсказания после 0, 1, …, M деревьев (как staged_predict, плюс нулевой шаг F₀). */
export function stagedPredict(b: Boosting, X: Mat): Mat {
  const F = X.map(() => b.init);
  const out = [F.slice()];
  for (const t of b.trees) {
    X.forEach((x, i) => { F[i] += b.lr * treeValue(t, x)[0]; });
    out.push(F.slice());
  }
  return out;
}

export const predictBoosting = (b: Boosting, X: Mat) => stagedPredict(b, X).at(-1)!;

/** Номер шага с минимальным val-лоссом и шаг, на котором сработала бы ранняя остановка с терпением patience. */
export function earlyStopping(valLoss: Vec, patience: number): { best: number; stoppedAt: number } {
  let best = 0;
  for (let m = 1; m < valLoss.length; m++) {
    if (valLoss[m] < valLoss[best]) best = m;
    else if (m - best >= patience) return { best, stoppedAt: m };
  }
  return { best, stoppedAt: valLoss.length - 1 };
}
