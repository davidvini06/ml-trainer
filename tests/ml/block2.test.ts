import { describe, expect, it } from 'vitest';
import fx from '../fixtures/metrics.json';
import { Rng } from '../../src/lib/random';
import { normalCdf } from '../../src/learn/ml/prob';
import { logFit, logGrad } from '../../src/learn/ml/logreg';
import {
  accuracy, aucPairs, averagePrecision, balancedWeights, bestF1Threshold, confusion, f1, fbeta, mae, mape, minCostThreshold,
  mseOf, precision, predictAt, prCurve, recall, regressionMetrics, rmse, r2Score, rocAuc, rocCurve, splitMinorityInTest, thresholdSweep,
} from '../../src/learn/ml/metrics';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
const closeVec = (a: number[], b: number[], tol = 1e-9) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => close(v, b[i], tol));
};

describe('Блок 2: классификация против sklearn', () => {
  it('матрица ошибок и P/R/F1/Fβ/accuracy на трёх порогах', () => {
    for (const c of fx.cls) {
      const m = confusion(fx.y, predictAt(fx.scores, c.t));
      expect(m).toEqual({ tp: c.tp, fp: c.fp, fn: c.fn, tn: c.tn });
      close(accuracy(m), c.accuracy);
      close(precision(m), c.precision);
      close(recall(m), c.recall);
      close(f1(m), c.f1);
      close(fbeta(m, 2), c.f2);
      close(fbeta(m, 0.5), c.f05);
    }
  });
  it('roc_curve(drop_intermediate=False) с одинаковыми скорами', () => {
    const r = rocCurve(fx.y, fx.scores);
    expect(r.thresholds[0]).toBe(Infinity);
    closeVec(r.thresholds.slice(1), fx.roc.thresholds);
    closeVec(r.fpr, fx.roc.fpr);
    closeVec(r.tpr, fx.roc.tpr);
  });
  it('ROC-AUC: трапеции = подсчёт пар = roc_auc_score', () => {
    close(rocAuc(fx.y, fx.scores), fx.auc);
    close(aucPairs(fx.y, fx.scores), fx.auc);
  });
  it('average_precision_score', () => close(averagePrecision(fx.y, fx.scores), fx.ap));
  it('PR-кривая: recall не убывает, последняя точка — recall 1 и precision = доля позитивов', () => {
    const pr = prCurve(fx.y, fx.scores);
    for (let i = 1; i < pr.recall.length; i++) expect(pr.recall[i]).toBeGreaterThanOrEqual(pr.recall[i - 1]);
    close(pr.recall.at(-1)!, 1);
    close(pr.precision.at(-1)!, fx.y.filter((v) => v === 1).length / fx.y.length);
  });
  it('перебор порогов: лучший F1 и минимальная стоимость совпадают с полным перебором', () => {
    const sweep = thresholdSweep(fx.y, fx.scores);
    const brute = Math.max(...[...new Set(fx.scores)].map((t) => f1(confusion(fx.y, predictAt(fx.scores, t)))));
    close(bestF1Threshold(fx.y, fx.scores).f1, brute);
    const cost = (t: number) => { const c = confusion(fx.y, predictAt(fx.scores, t)); return c.fp + 10 * c.fn; };
    const best = minCostThreshold(fx.y, fx.scores, 1, 10);
    close(best.cost, Math.min(...sweep.map((c) => c.fp + 10 * c.fn)));
    if (Number.isFinite(best.t)) close(cost(best.t), best.cost);
  });
});

describe('Блок 2: дисбаланс', () => {
  it("class_weight='balanced' = compute_class_weight", () => {
    const w = balancedWeights(fx.imb.y);
    closeVec([w.get(0)!, w.get(1)!], fx.imb.weights);
  });
  it('взвешенный градиент равен нулю в решении sklearn (обычном и balanced)', () => {
    const w = balancedWeights(fx.imb.y);
    const sw = fx.imb.y.map((v) => w.get(v)!);
    for (const [model, weights] of [[fx.imb.plain, undefined], [fx.imb.balanced, sw]] as const) {
      const g = logGrad(fx.imb.X, fx.imb.y, model, weights as number[] | undefined);
      for (const v of [...g.dw, g.db]) expect(Math.abs(v)).toBeLessThan(1e-6);
    }
  });
  it('GD с весами сходится к решению sklearn balanced', () => {
    const w = balancedWeights(fx.imb.y);
    const sw = fx.imb.y.map((v) => w.get(v)!);
    const { model } = logFit(fx.imb.X, fx.imb.y, 1, 4000, 0, undefined, sw);
    closeVec(model.w, fx.imb.balanced.w, 1e-3);
    close(model.b, fx.imb.balanced.b, 1e-3);
  });
  it('стратификация сохраняет долю, случайное разбиение — только в среднем', () => {
    const y = Array.from({ length: 200 }, (_, i) => (i < 10 ? 1 : 0));
    expect(splitMinorityInTest(y, 0.2, new Rng(1), true)).toBe(2);
    const rng = new Rng(3);
    const runs = Array.from({ length: 2000 }, () => splitMinorityInTest(y, 0.2, rng, false));
    close(runs.reduce((a, v) => a + v, 0) / runs.length, 2, 0.05);
    expect(runs.some((v) => v === 0)).toBe(true);
  });
});

describe('Блок 2: регрессия против sklearn', () => {
  const r = fx.reg;
  it('MAE, MSE, RMSE, MAPE, R²', () => {
    close(mae(r.y, r.p), r.mae);
    close(mseOf(r.y, r.p), r.mse);
    close(rmse(r.y, r.p), r.rmse);
    close(mape(r.y, r.p), r.mape);
    close(r2Score(r.y, r.p), r.r2);
    const all = regressionMetrics(r.y, r.p);
    close(all.r2, r.r2);
  });
  it('R² < 0 у модели хуже константы', () => {
    close(r2Score(r.y, r.bad_p), r.bad_r2);
    expect(r.bad_r2).toBeLessThan(0);
  });
  it('MAPE при y = 0 взрывается так же, как в sklearn', () => close(mape(r.y0, r.p0), r.mape0, 1e-6));
});

describe('нормальная CDF (для модели порога)', () => {
  it('табличные значения scipy.stats.norm.cdf', () => {
    // norm.cdf(0) = 0,5; norm.cdf(1,96) = 0,9750021048517795; norm.cdf(−1) = 0,15865525393145707
    close(normalCdf(0), 0.5, 1e-7);
    close(normalCdf(1.96), 0.9750021048517795, 2e-7);
    close(normalCdf(-1), 0.15865525393145707, 2e-7);
    close(normalCdf(3, 1, 2), 0.8413447460685429, 2e-7);
  });
});
