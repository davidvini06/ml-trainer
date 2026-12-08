/**
 * Метрики классификации и регрессии — как в sklearn.metrics (сверяются с фикстурами в tests/ml/block2.test.ts).
 * Классы бинарные: 1 — положительный, 0 — отрицательный. Деление 0/0 даёт 0 (zero_division=0, как предупреждает sklearn).
 */
import type { Rng } from '../../lib/random';

type Vec = number[];

export interface Confusion {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

const div = (a: number, b: number) => (b === 0 ? 0 : a / b);

export function confusion(y: Vec, yPred: Vec): Confusion {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  for (let i = 0; i < y.length; i++) {
    if (yPred[i] === 1) y[i] === 1 ? c.tp++ : c.fp++;
    else y[i] === 1 ? c.fn++ : c.tn++;
  }
  return c;
}

/** Класс 1, если скор ≥ порога (так же порог понимают roc_curve и precision_recall_curve). */
export const predictAt = (scores: Vec, t: number): number[] => scores.map((s) => (s >= t ? 1 : 0));

export const accuracy = (c: Confusion) => div(c.tp + c.tn, c.tp + c.fp + c.fn + c.tn);
export const precision = (c: Confusion) => div(c.tp, c.tp + c.fp);
export const recall = (c: Confusion) => div(c.tp, c.tp + c.fn);
export const specificity = (c: Confusion) => div(c.tn, c.tn + c.fp);
export const fpr = (c: Confusion) => div(c.fp, c.fp + c.tn);
/** Fβ = (1 + β²)·P·R / (β²·P + R); через счётчики: (1 + β²)TP / ((1 + β²)TP + β²FN + FP). */
export const fbeta = (c: Confusion, beta: number) => {
  const b2 = beta * beta;
  return div((1 + b2) * c.tp, (1 + b2) * c.tp + b2 * c.fn + c.fp);
};
export const f1 = (c: Confusion) => fbeta(c, 1);

/** Порог по убыванию различных скоров; на каждом — накопленные TP и FP (сердце ROC и PR). */
function cumulative(y: Vec, scores: Vec) {
  const idx = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const thresholds: number[] = [];
  const tps: number[] = [];
  const fps: number[] = [];
  let tp = 0;
  let fp = 0;
  for (let k = 0; k < idx.length; k++) {
    const i = idx[k];
    if (y[i] === 1) tp++;
    else fp++;
    // точку ставим, только когда следующий скор строго меньше (одинаковые скоры — одна точка)
    if (k === idx.length - 1 || scores[idx[k + 1]] < scores[i]) {
      thresholds.push(scores[i]);
      tps.push(tp);
      fps.push(fp);
    }
  }
  return { thresholds, tps, fps, P: tp, N: fp };
}

/** ROC-кривая как roc_curve(drop_intermediate=False): первая точка (0, 0) с порогом +∞. */
export function rocCurve(y: Vec, scores: Vec): { fpr: Vec; tpr: Vec; thresholds: Vec } {
  const { thresholds, tps, fps, P, N } = cumulative(y, scores);
  return {
    fpr: [0, ...fps.map((f) => div(f, N))],
    tpr: [0, ...tps.map((t) => div(t, P))],
    thresholds: [Infinity, ...thresholds],
  };
}

/** Площадь под ломаной методом трапеций. */
export function trapz(x: Vec, y: Vec): number {
  let s = 0;
  for (let i = 1; i < x.length; i++) s += ((x[i] - x[i - 1]) * (y[i] + y[i - 1])) / 2;
  return s;
}

export function rocAuc(y: Vec, scores: Vec): number {
  const r = rocCurve(y, scores);
  return trapz(r.fpr, r.tpr);
}

/**
 * AUC через пары (статистика Манна–Уитни): доля пар «позитив, негатив», где скор позитива выше; ничья — ½.
 * O(P·N), для учебных размеров достаточно; совпадает с площадью под ROC.
 */
export function aucPairs(y: Vec, scores: Vec): number {
  let wins = 0;
  let pairs = 0;
  for (let i = 0; i < y.length; i++) {
    if (y[i] !== 1) continue;
    for (let j = 0; j < y.length; j++) {
      if (y[j] !== 0) continue;
      pairs++;
      wins += scores[i] > scores[j] ? 1 : scores[i] === scores[j] ? 0.5 : 0;
    }
  }
  return div(wins, pairs);
}

/** Точки PR-кривой по убыванию порога: (recall, precision) на каждом различном скоре. */
export function prCurve(y: Vec, scores: Vec): { precision: Vec; recall: Vec; thresholds: Vec } {
  const { thresholds, tps, fps, P } = cumulative(y, scores);
  return {
    precision: tps.map((t, i) => div(t, t + fps[i])),
    recall: tps.map((t) => div(t, P)),
    thresholds,
  };
}

/** Average precision как в sklearn: AP = Σ (Rₖ − Rₖ₋₁)·Pₖ — ступеньки, без интерполяции и без трапеций. */
export function averagePrecision(y: Vec, scores: Vec): number {
  const { precision: p, recall: r } = prCurve(y, scores);
  let s = 0;
  let prev = 0;
  for (let k = 0; k < p.length; k++) {
    s += (r[k] - prev) * p[k];
    prev = r[k];
  }
  return s;
}

/** Матрица ошибок для каждого различного порога (по убыванию) — для подбора порога по F1 или по стоимости. */
export function thresholdSweep(y: Vec, scores: Vec): (Confusion & { t: number })[] {
  const { thresholds, tps, fps, P, N } = cumulative(y, scores);
  const out = [{ t: Infinity, tp: 0, fp: 0, fn: P, tn: N }];
  thresholds.forEach((t, i) => out.push({ t, tp: tps[i], fp: fps[i], fn: P - tps[i], tn: N - fps[i] }));
  return out;
}

/** Порог с максимальным F1 (при равенстве — более высокий порог). */
export function bestF1Threshold(y: Vec, scores: Vec): { t: number; f1: number } {
  let best = { t: Infinity, f1: -1 };
  for (const c of thresholdSweep(y, scores)) {
    const v = f1(c);
    if (v > best.f1) best = { t: c.t, f1: v };
  }
  return best;
}

/** Порог с минимальной стоимостью ошибок costFp·FP + costFn·FN. */
export function minCostThreshold(y: Vec, scores: Vec, costFp: number, costFn: number): { t: number; cost: number } {
  let best = { t: Infinity, cost: Infinity };
  for (const c of thresholdSweep(y, scores)) {
    const v = costFp * c.fp + costFn * c.fn;
    if (v < best.cost) best = { t: c.t, cost: v };
  }
  return best;
}

// ───────────────────────── дисбаланс ─────────────────────────

/** class_weight='balanced': w_c = n / (k · n_c). Ключи — метки классов по возрастанию. */
export function balancedWeights(y: Vec): Map<number, number> {
  const counts = new Map<number, number>();
  for (const v of y) counts.set(v, (counts.get(v) ?? 0) + 1);
  const k = counts.size;
  const out = new Map<number, number>();
  for (const c of [...counts.keys()].sort((a, b) => a - b)) out.set(c, y.length / (k * counts.get(c)!));
  return out;
}

/**
 * Сколько объектов класса 1 попадёт в тест при случайном разбиении.
 * stratify=false — случайная перестановка; stratify=true — от каждого класса берём round(доля·n_c),
 * как делает StratifiedShuffleSplit (с точностью до распределения остатка от округления).
 */
export function splitMinorityInTest(y: Vec, testFrac: number, rng: Rng, stratify: boolean): number {
  const n = y.length;
  const nTest = Math.round(testFrac * n);
  if (stratify) {
    const pos = y.filter((v) => v === 1).length;
    return Math.round((pos * nTest) / n);
  }
  const idx = y.map((_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  let c = 0;
  for (let k = 0; k < nTest; k++) c += y[idx[k]] === 1 ? 1 : 0;
  return c;
}

// ───────────────────────── регрессия ─────────────────────────

export const mae = (y: Vec, p: Vec) => y.reduce((s, v, i) => s + Math.abs(v - p[i]), 0) / y.length;
export const mseOf = (y: Vec, p: Vec) => y.reduce((s, v, i) => s + (v - p[i]) ** 2, 0) / y.length;
export const rmse = (y: Vec, p: Vec) => Math.sqrt(mseOf(y, p));
/** MAPE как в sklearn: доля (не проценты), знаменатель max(|y|, ε) — при y = 0 метрика взрывается, а не падает. */
export const mape = (y: Vec, p: Vec) => y.reduce((s, v, i) => s + Math.abs(v - p[i]) / Math.max(Math.abs(v), Number.EPSILON), 0) / y.length;
/** R² = 1 − SS_res / SS_tot; на тесте может быть < 0 (модель хуже константы ȳ). */
export function r2Score(y: Vec, p: Vec): number {
  const m = y.reduce((s, v) => s + v, 0) / y.length;
  const ssRes = y.reduce((s, v, i) => s + (v - p[i]) ** 2, 0);
  const ssTot = y.reduce((s, v) => s + (v - m) ** 2, 0);
  return ssTot === 0 ? (ssRes === 0 ? 1 : 0) : 1 - ssRes / ssTot;
}

export function regressionMetrics(y: Vec, p: Vec) {
  return { mae: mae(y, p), mse: mseOf(y, p), rmse: rmse(y, p), mape: mape(y, p), r2: r2Score(y, p) };
}
