import { describe, expect, it } from 'vitest';
import fx from '../fixtures/trees.json';
import { Rng } from '../../src/lib/random';
import {
  bestSplit, bootstrap, earlyStopping, ensembleVariance, entropy, fitBoosting, fitForest, fitTree, forestValue, gini, informationGain,
  oobFraction, oobProbability, predictTreeClass, predictTreeReg, stagedPredict, treeDepth, treeValue,
} from '../../src/learn/ml/trees';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
const closeVec = (a: number[], b: number[], tol = 1e-9) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => close(v, b[i], tol));
};

describe('Блок 3: impurity', () => {
  it('Gini и энтропия (scipy.stats.entropy, base=2)', () => {
    for (const c of fx.imp) {
      close(gini(c.counts), c.gini);
      close(entropy(c.counts), c.entropy);
    }
  });
  it('прирост информации: идеальный сплит 50/50 даёт 1 бит', () => {
    close(informationGain([5, 5], [5, 0], [0, 5]), 1);
    close(informationGain([5, 5], [3, 3], [2, 2]), 0);
  });
});

describe('Блок 3: дерево против sklearn', () => {
  const { X, y, Xt, models } = fx.clf;
  for (const [key, m] of Object.entries(models)) {
    const [crit, depth] = key.split('-');
    it(`DecisionTreeClassifier(${crit}, max_depth=${depth}): корень и предсказания`, () => {
      const t = fitTree(X, y, { criterion: crit as 'gini' | 'entropy', maxDepth: Number(depth) });
      expect(t.leaf).toBe(false);
      if (!t.leaf) {
        expect(t.feature).toBe(m.root_feature);
        close(t.threshold, m.root_threshold, 1e-6); // sklearn хранит пороги во float32
      }
      expect(predictTreeClass(t, Xt)).toEqual(m.pred);
      closeVec(Xt.map((x) => treeValue(t, x)[1]), m.proba, 1e-12);
      expect(treeDepth(t)).toBeLessThanOrEqual(Number(depth));
    });
  }
  for (const [depth, m] of Object.entries(fx.reg.models)) {
    it(`DecisionTreeRegressor(max_depth=${depth})`, () => {
      const X1 = fx.reg.x.map((v) => [v]);
      const t = fitTree(X1, fx.reg.y, { criterion: 'mse', maxDepth: Number(depth) });
      if (!t.leaf) close(t.threshold, m.root_threshold, 1e-6);
      closeVec(predictTreeReg(t, fx.reg.xt.map((v) => [v])), m.pred, 1e-9);
    });
  }
  it('без ограничения глубины дерево запоминает train (accuracy 1)', () => {
    const t = fitTree(X, y, { criterion: 'gini' });
    expect(predictTreeClass(t, X)).toEqual(y);
  });
  it('bestSplit на 1D: порог — середина между классами', () => {
    const s = bestSplit([[1], [2], [3], [10], [11]], [0, 0, 0, 1, 1], 'gini')!;
    close(s.threshold, 6.5);
    close(s.gain, gini([3, 2]));
  });
});

describe('Блок 3: бустинг против GradientBoostingRegressor', () => {
  const X1 = fx.reg.x.map((v) => [v]);
  const Xt = fx.reg.xt.map((v) => [v]);
  const b = fitBoosting(X1, fx.reg.y, fx.gbr.n, fx.gbr.lr, fx.gbr.depth);
  const st = stagedPredict(b, Xt);
  it('F₀ = среднее', () => close(b.init, fx.gbr.init));
  it('staged_predict после 1, 5 и 30 деревьев', () => {
    closeVec(st[1], fx.gbr.stage1, 1e-9);
    closeVec(st[5], fx.gbr.stage5, 1e-9);
    closeVec(st[30], fx.gbr.stage30, 1e-9);
  });
  it('ранняя остановка: лучший шаг и момент остановки', () => {
    expect(earlyStopping([5, 4, 3, 3.5, 3.2, 3.1, 3.3], 3)).toEqual({ best: 2, stoppedAt: 5 });
    expect(earlyStopping([5, 4, 3, 2], 3)).toEqual({ best: 3, stoppedAt: 3 });
  });
});

describe('Блок 3: бэггинг и лес', () => {
  it('доля OOB ≈ (1 − 1/n)ⁿ ≈ 1/e', () => {
    close(oobProbability(1e6), Math.exp(-1), 1e-5);
    const rng = new Rng(9);
    const fr = Array.from({ length: 300 }, () => oobFraction(bootstrap(200, rng), 200));
    close(fr.reduce((a, v) => a + v, 0) / fr.length, oobProbability(200), 0.01);
  });
  it('дисперсия среднего: ρσ² + (1 − ρ)σ²/B', () => {
    close(ensembleVariance(4, 0, 10), 0.4);
    close(ensembleVariance(4, 1, 10), 4);
    close(ensembleVariance(4, 0.25, 4), 1 + 0.75);
  });
  it('лес: вероятности — среднее по деревьям, сумма = 1; на train точнее, чем случайно', () => {
    const { X, y } = fx.clf;
    const f = fitForest(X, y, 25, { criterion: 'gini', maxFeatures: 1, seed: 1 });
    const p = X.map((x) => forestValue(f, x));
    for (const v of p) close(v[0] + v[1], 1, 1e-12);
    const acc = p.filter((v, i) => (v[1] > 0.5 ? 1 : 0) === y[i]).length / y.length;
    expect(acc).toBeGreaterThan(0.9);
  });
});
