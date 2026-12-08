import { describe, expect, it } from 'vitest';
import fx from '../fixtures/validation.json';
import {
  bestSoFar, gridSearch, kfold, landscape, leakageExperiment, polyFeatureCount, polyFit, polyPredict, randomSearch,
  sequentialSearch, stratifiedKfold, timeSeriesSplit,
} from '../../src/learn/ml/validation';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));

describe('Блок 4: разбиения против sklearn', () => {
  for (const c of fx.kfold) it(`KFold(${c.k}) на ${c.n} объектах`, () => expect(kfold(c.n, c.k)).toEqual(c.folds));
  fx.strat.forEach((c, i) => it(`StratifiedKFold(3), набор ${i + 1}`, () => expect(stratifiedKfold(c.y, c.k)).toEqual(c.folds)));
  for (const c of fx.tss) it(`TimeSeriesSplit(${c.k}) на ${c.n} объектах`, () => expect(timeSeriesSplit(c.n, c.k)).toEqual(c.folds));
  it('TimeSeriesSplit: train всегда строго раньше val', () => {
    for (const f of timeSeriesSplit(50, 6)) expect(Math.max(...f.train)).toBeLessThan(Math.min(...f.val));
  });
});

describe('Блок 4: полиномы', () => {
  for (const fit of fx.poly.fits) {
    it(`полином степени ${fit.d} = np.polyfit`, () => {
      const m = polyFit(fx.poly.x, fx.poly.y, fit.d);
      polyPredict(m, fx.poly.xt).forEach((v, i) => close(v, fit.pred[i], 1e-6));
    });
  }
  it('PolynomialFeatures: число признаков C(p + d, d)', () => {
    for (const c of fx.polyfeat) expect(polyFeatureCount(c.p, c.d)).toBe(c.n);
  });
});

describe('Блок 4: поиск гиперпараметров (иллюстрация)', () => {
  it('сетка: ⌊√budget⌋² точек в центрах ячеек', () => {
    const g = gridSearch(20);
    expect(g.length).toBe(16);
    close(g[0].a, 0.125);
  });
  it('лучшее-на-данный-момент не убывает', () => {
    const b = bestSoFar(randomSearch(30, 1));
    for (let i = 1; i < b.length; i++) expect(b[i]).toBeGreaterThanOrEqual(b[i - 1]);
  });
  it('последовательный поиск в среднем находит лучше случайного при том же бюджете', () => {
    let seq = 0;
    let rnd = 0;
    for (let s = 1; s <= 30; s++) {
      seq += Math.max(...sequentialSearch(25, s).map((t) => t.score));
      rnd += Math.max(...randomSearch(25, s + 1000).map((t) => t.score));
    }
    expect(seq).toBeGreaterThan(rnd);
    // максимум ландшафта ≈ 0,62 + 0,2 − 0,08·0,68·0,32 возле (0,68; 0,32)
    expect(landscape(0.68, 0.32)).toBeGreaterThan(landscape(0.3, 0.75));
  });
});

describe('Блок 4: утечка при отборе признаков', () => {
  it('на чистом шуме отбор до CV даёт «качество» выше случайного, внутри фолдов — около 0,5', () => {
    let leaky = 0;
    let honest = 0;
    const R = 6;
    for (let s = 1; s <= R; s++) {
      const r = leakageExperiment(s, 60, 1000, 20);
      leaky += r.leaky / R;
      honest += r.honest / R;
    }
    expect(leaky).toBeGreaterThan(0.75);
    expect(Math.abs(honest - 0.5)).toBeLessThan(0.12);
  });
});
