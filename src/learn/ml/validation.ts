/**
 * Валидация и подбор: разбиения как в sklearn (KFold, StratifiedKFold, TimeSeriesSplit без перемешивания),
 * полиномиальная регрессия, иллюстрации поиска гиперпараметров и эксперимент с утечкой при отборе признаков.
 */
import { Rng } from '../../lib/random';
import { gaussian } from './datasets';
import { solve } from './linalg';

type Vec = number[];

export interface Fold {
  train: number[];
  val: number[];
}

const range = (a: number, b: number) => Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i);

/** KFold(n_splits=k, shuffle=False): первые n % k фолдов на один объект больше; val — подряд идущие индексы. */
export function kfold(n: number, k: number): Fold[] {
  const sizes = Array.from({ length: k }, (_, i) => Math.floor(n / k) + (i < n % k ? 1 : 0));
  const out: Fold[] = [];
  let start = 0;
  for (const s of sizes) {
    const val = range(start, start + s);
    out.push({ val, train: [...range(0, start), ...range(start + s, n)] });
    start += s;
  }
  return out;
}

/**
 * StratifiedKFold(n_splits=k, shuffle=False) — тот же алгоритм, что в sklearn:
 * классы кодируются в порядке первого появления, отсортированные метки раскладываются по фолдам «через k»,
 * и объекты каждого класса по порядку раздаются фолдам согласно этой раскладке.
 */
export function stratifiedKfold(y: Vec, k: number): Fold[] {
  const firstSeen: number[] = [];
  for (const v of y) if (!firstSeen.includes(v)) firstSeen.push(v);
  const enc = y.map((v) => firstSeen.indexOf(v));
  const C = firstSeen.length;
  const sorted = [...enc].sort((a, b) => a - b);
  const alloc = Array.from({ length: k }, (_, i) => {
    const c = new Array(C).fill(0);
    for (let j = i; j < sorted.length; j += k) c[sorted[j]]++;
    return c;
  });
  const testFold = new Array(y.length).fill(-1);
  for (let c = 0; c < C; c++) {
    const folds: number[] = [];
    for (let i = 0; i < k; i++) for (let r = 0; r < alloc[i][c]; r++) folds.push(i);
    let p = 0;
    enc.forEach((e, idx) => { if (e === c) testFold[idx] = folds[p++]; });
  }
  return range(0, k).map((i) => ({
    val: range(0, y.length).filter((j) => testFold[j] === i),
    train: range(0, y.length).filter((j) => testFold[j] !== i),
  }));
}

/** TimeSeriesSplit(n_splits=k): тест — блоки по n // (k + 1) в конце, train — всё, что раньше теста. */
export function timeSeriesSplit(n: number, k: number): Fold[] {
  const testSize = Math.floor(n / (k + 1));
  return range(0, k).map((i) => {
    const start = n - k * testSize + i * testSize;
    return { train: range(0, start), val: range(start, start + testSize) };
  });
}

// ───────────────────────── полиномиальная регрессия ─────────────────────────

export interface PolyModel {
  coef: Vec;
  /** x масштабируется в [−1, 1] по диапазону train — иначе степени 10+ дают плохо обусловленную систему. */
  lo: number;
  hi: number;
}

const scale = (m: { lo: number; hi: number }, x: number) => (m.hi === m.lo ? 0 : (2 * (x - m.lo)) / (m.hi - m.lo) - 1);

/** МНК-полином степени d (ridge — крошечная добавка к диагонали для устойчивости при больших d). */
export function polyFit(x: Vec, y: Vec, d: number, ridge = 1e-10): PolyModel {
  const lo = Math.min(...x);
  const hi = Math.max(...x);
  const m = { lo, hi };
  const V = x.map((v) => { const s = scale(m, v); return range(0, d + 1).map((p) => s ** p); });
  const A = range(0, d + 1).map((i) => range(0, d + 1).map((j) => V.reduce((acc, r) => acc + r[i] * r[j], 0) + (i === j ? ridge : 0)));
  const b = range(0, d + 1).map((i) => V.reduce((acc, r, t) => acc + r[i] * y[t], 0));
  return { coef: solve(A, b), lo, hi };
}

export function polyPredict(m: PolyModel, x: Vec): Vec {
  return x.map((v) => {
    const s = scale(m, v);
    let acc = 0;
    for (let p = m.coef.length - 1; p >= 0; p--) acc = acc * s + m.coef[p];
    return acc;
  });
}

/** Число признаков PolynomialFeatures(degree=d) от p исходных (со свободным членом): C(p + d, d). */
export function polyFeatureCount(p: number, d: number): number {
  let c = 1;
  for (let i = 1; i <= d; i++) c = (c * (p + i)) / i;
  return Math.round(c);
}

// ───────────────────────── поиск гиперпараметров (иллюстрация) ─────────────────────────

/** Синтетический «ландшафт» качества на [0, 1]²: широкий холм, узкий пик и пологая равнина. Не реальная модель. */
export function landscape(a: number, b: number): number {
  const bump = (x0: number, y0: number, sx: number, sy: number, h: number) => h * Math.exp(-(((a - x0) / sx) ** 2 + ((b - y0) / sy) ** 2) / 2);
  return 0.62 + bump(0.68, 0.32, 0.2, 0.09, 0.2) + bump(0.3, 0.75, 0.08, 0.22, 0.12) - 0.08 * a * b;
}

export type Trial = { a: number; b: number; score: number };

export function gridSearch(budget: number, f = landscape): Trial[] {
  const m = Math.max(1, Math.floor(Math.sqrt(budget)));
  const out: Trial[] = [];
  for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
    const a = (i + 0.5) / m;
    const b = (j + 0.5) / m;
    out.push({ a, b, score: f(a, b) });
  }
  return out;
}

export function randomSearch(budget: number, seed: number, f = landscape): Trial[] {
  const rng = new Rng(seed);
  return range(0, budget).map(() => { const a = rng.next(); const b = rng.next(); return { a, b, score: f(a, b) }; });
}

/**
 * Последовательный поиск в духе TPE — **упрощённая иллюстрация идеи, не реализация Optuna**:
 * после nStartup случайных точек делим испытания на «хорошие» (верхние γ) и «остальные», строим по ним
 * гауссовы смеси l(x) и g(x), генерируем кандидатов около хороших точек и берём кандидата с максимальным l(x)/g(x).
 */
export function sequentialSearch(budget: number, seed: number, f = landscape, nStartup = 6, gamma = 0.25): Trial[] {
  const rng = new Rng(seed);
  const out: Trial[] = [];
  const kde = (pts: Trial[], a: number, b: number, bw: number) =>
    pts.reduce((s, p) => s + Math.exp(-(((a - p.a) ** 2 + (b - p.b) ** 2) / (2 * bw * bw))), 0) / pts.length + 1e-12;
  for (let t = 0; t < budget; t++) {
    let a: number;
    let b: number;
    if (t < nStartup) {
      a = rng.next();
      b = rng.next();
    } else {
      const sorted = [...out].sort((p, q) => q.score - p.score);
      const nGood = Math.max(1, Math.ceil(gamma * sorted.length));
      const good = sorted.slice(0, nGood);
      const bad = sorted.slice(nGood);
      const bw = 0.15;
      let best = { a: 0, b: 0, r: -Infinity };
      for (let c = 0; c < 24; c++) {
        const g = good[Math.floor(rng.next() * good.length)];
        const ca = Math.min(1, Math.max(0, g.a + bw * gaussian(rng)));
        const cb = Math.min(1, Math.max(0, g.b + bw * gaussian(rng)));
        const ratio = kde(good, ca, cb, bw) / (bad.length ? kde(bad, ca, cb, bw) : 1);
        if (ratio > best.r) best = { a: ca, b: cb, r: ratio };
      }
      a = best.a;
      b = best.b;
    }
    out.push({ a, b, score: f(a, b) });
  }
  return out;
}

/** Лучший результат после каждого испытания (кривая «best so far»). */
export const bestSoFar = (trials: Trial[]) => trials.reduce<number[]>((acc, t) => [...acc, Math.max(acc.at(-1) ?? -Infinity, t.score)], []);

// ───────────────────────── утечка: отбор признаков до CV ─────────────────────────

function corrAbs(col: Vec, y: Vec): number {
  const n = y.length;
  const mx = col.reduce((a, v) => a + v, 0) / n;
  const my = y.reduce((a, v) => a + v, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) { sxy += (col[i] - mx) * (y[i] - my); sxx += (col[i] - mx) ** 2; syy += (y[i] - my) ** 2; }
  return Math.abs(sxy) / Math.sqrt(sxx * syy + 1e-300);
}

/** Индексы k признаков с наибольшей |корреляцией| с y на объектах rows. */
export function selectTopK(X: number[][], y: Vec, rows: number[], k: number): number[] {
  const d = X[0].length;
  const yr = rows.map((i) => y[i]);
  const scores = range(0, d).map((j) => corrAbs(rows.map((i) => X[i][j]), yr));
  return range(0, d).sort((a, b) => scores[b] - scores[a]).slice(0, k);
}

/** Классификатор «ближайший центроид» на выбранных признаках: accuracy на val. */
function centroidAccuracy(X: number[][], y: Vec, feats: number[], train: number[], val: number[]): number {
  const cent = [0, 1].map((c) => {
    const rows = train.filter((i) => y[i] === c);
    return feats.map((j) => rows.reduce((s, i) => s + X[i][j], 0) / Math.max(1, rows.length));
  });
  let ok = 0;
  for (const i of val) {
    const d = cent.map((m) => feats.reduce((s, j, t) => s + (X[i][j] - m[t]) ** 2, 0));
    if ((d[1] < d[0] ? 1 : 0) === y[i]) ok++;
  }
  return ok / val.length;
}

/**
 * Данные — чистый шум (метки случайны). «С утечкой»: отбираем k лучших признаков на всём датасете, потом CV.
 * «Честно»: отбор внутри каждого train-фолда (как в Pipeline). Возвращает средние accuracy по фолдам.
 */
export function leakageExperiment(seed: number, n: number, d: number, k: number, folds = 5) {
  const rng = new Rng(seed);
  const X = range(0, n).map(() => range(0, d).map(() => gaussian(rng)));
  const y = range(0, n).map((i) => i % 2);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [y[i], y[j]] = [y[j], y[i]]; }
  const cv = stratifiedKfold(y, folds);
  const all = range(0, n);
  const leakFeats = selectTopK(X, y, all, k);
  const leaky = cv.reduce((s, f) => s + centroidAccuracy(X, y, leakFeats, f.train, f.val), 0) / folds;
  const honest = cv.reduce((s, f) => s + centroidAccuracy(X, y, selectTopK(X, y, f.train, k), f.train, f.val), 0) / folds;
  return { leaky, honest };
}
