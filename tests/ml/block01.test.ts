import { describe, expect, it } from 'vitest';
import basics from '../fixtures/basics.json';
import lin from '../fixtures/linreg.json';
import logf from '../fixtures/logreg.json';
import reg from '../fixtures/regularization.json';
import { eigSym, solve } from '../../src/learn/ml/linalg';
import { gdFit, maxStableLr, mse, mseGrad, normalEquation, predict, quadRegime, r2, standardize } from '../../src/learn/ml/linreg';
import { logFit, logGrad, logLoss, logLossFromLogits, logits, predictProba, sigmoid } from '../../src/learn/ml/logreg';
import { elasticNet, lassoAlphaMax, penalizedQuadratic, ridge, softThreshold, weightPath } from '../../src/learn/ml/regularization';
import { bayesPositive, bernoulliLogLik, binomialPmf, broadcastShape, matmulShape, normalLogLik, normalMle, normalPdf, reduceShape, shapeStr } from '../../src/learn/ml/prob';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
const closeVec = (a: number[], b: number[], tol = 1e-9) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => close(v, b[i], tol));
};

describe('Блок 0: вероятность и размерности', () => {
  it('Байес', () => close(bayesPositive(basics.bayes.prior, basics.bayes.sens, basics.bayes.spec), basics.bayes.post));
  it('нормальное: pdf, log-likelihood, MLE', () => {
    const n = basics.normal;
    close(normalPdf(2.1, n.mu, n.sigma), n.pdf1);
    close(normalLogLik(n.xs, n.mu, n.sigma), n.loglik);
    const m = normalMle(n.xs);
    close(m.mu, n.mle_mu);
    close(m.sigma, n.mle_sigma);
  });
  it('Бернулли и биномиальное', () => {
    close(bernoulliLogLik(basics.bernoulli.ys, basics.bernoulli.p), basics.bernoulli.loglik);
    close(binomialPmf(basics.binom.k, basics.binom.n, basics.binom.p), basics.binom.pmf);
  });
  it('broadcasting совпадает с numpy.broadcast_shapes', () => {
    for (const c of basics.broadcast) expect(broadcastShape(c.a, c.b)).toEqual(c.out);
  });
  it('форма a @ b совпадает с numpy', () => {
    for (const c of basics.matmul) expect(matmulShape(c.a, c.b)).toEqual(c.out);
  });
  it('sum(axis) и запись формы', () => {
    expect(reduceShape([4, 3, 2], 1)).toEqual([4, 2]);
    expect(reduceShape([4, 3, 2], -1, true)).toEqual([4, 3, 1]);
    expect(shapeStr([5])).toBe('(5,)');
    expect(shapeStr([2, 3])).toBe('(2, 3)');
    expect(shapeStr(null)).toBe('ошибка');
  });
  it('eigSym совпадает с numpy.linalg.eigh', () => {
    const { values, vectors } = eigSym(basics.eig.S);
    closeVec(values, basics.eig.values, 1e-10);
    vectors.forEach((r, i) => closeVec(r, basics.eig.vectors[i], 1e-8));
  });
  it('solve', () => closeVec(solve([[2, 1], [1, 3]], [3, 5]), [0.8, 1.4], 1e-12));
});

describe('Блок 1: линейная регрессия', () => {
  const X = lin.X;
  const y = lin.y;
  const m0 = { w: lin.w0, b: lin.b0 };
  it('нормальное уравнение = sklearn LinearRegression = lstsq', () => {
    const m = normalEquation(X, y);
    closeVec(m.w, lin.normal.w, 1e-9);
    close(m.b, lin.normal.b, 1e-9);
    closeVec([m.b, ...m.w], lin.lstsq, 1e-9);
  });
  it('MSE и градиент', () => {
    close(mse(y, predict(X, m0)), lin.mse0);
    const g = mseGrad(X, y, m0);
    closeVec(g.dw, lin.grad_w);
    close(g.db, lin.grad_b);
  });
  it('100 шагов GD как в numpy', () => {
    const run = gdFit(X, y, lin.gd.lr, lin.gd.steps, m0);
    const last = run.path[run.path.length - 1];
    closeVec(last.w, lin.gd.w, 1e-9);
    close(last.b, lin.gd.b, 1e-9);
    expect(run.loss[run.loss.length - 1]).toBeLessThan(run.loss[0]);
  });
  it('граница устойчивости шага: чуть меньше — сходится, чуть больше — разлетается', () => {
    const lrMax = maxStableLr(X);
    close(lrMax, lin.max_stable_lr, 1e-9);
    expect(gdFit(X, y, lrMax * 0.95, 4000, m0).diverged).toBe(false);
    expect(gdFit(X, y, lrMax * 1.05, 4000, m0).diverged).toBe(true);
  });
  it('режимы GD на параболе', () => {
    expect(quadRegime(1, 0.2)).toBe('monotone');
    expect(quadRegime(1, 0.7)).toBe('oscillating');
    expect(quadRegime(1, 1)).toBe('cycle');
    expect(quadRegime(1, 1.2)).toBe('diverge');
  });
  it('StandardScaler и R²', () => {
    const s = standardize(X);
    closeVec(s.mu, lin.scaler.mu);
    closeVec(s.sigma, lin.scaler.sigma);
    closeVec(s.Z[0], lin.scaler.Z0);
    close(r2(y, predict(X, normalEquation(X, y))), lin.r2, 1e-9);
  });
});

describe('Блок 1: логистическая регрессия', () => {
  const m0 = { w: logf.w0, b: logf.b0 };
  it('сигмоида устойчива на краях и совпадает с scipy.expit', () => {
    logf.z_samples.forEach((z, i) => close(sigmoid(z), logf.sigmoid[i], 1e-12));
    expect(Number.isFinite(sigmoid(-1e5))).toBe(true);
  });
  it('log loss: по вероятностям и по логитам = sklearn', () => {
    close(logLoss(logf.y, predictProba(logf.X, m0)), logf.loss0, 1e-12);
    close(logLossFromLogits(logf.y, logits(logf.X, m0)), logf.loss0, 1e-12);
  });
  it('градиент', () => {
    const g = logGrad(logf.X, logf.y, m0);
    closeVec(g.dw, logf.grad_w, 1e-12);
    close(g.db, logf.grad_b, 1e-12);
  });
  it('GD с L2 сходится к sklearn LogisticRegression(C = 1/(nλ))', () => {
    const { model } = logFit(logf.X, logf.y, 0.5, 20000, logf.l2);
    closeVec(model.w, logf.sk.w, 1e-6);
    close(model.b, logf.sk.b, 1e-6);
  });
});

describe('Блок 1: регуляризация', () => {
  it('soft-thresholding', () => {
    expect(softThreshold(3, 1)).toBe(2);
    expect(softThreshold(-3, 1)).toBe(-2);
    expect(softThreshold(0.5, 1)).toBe(0);
  });
  it('Ridge = sklearn', () => {
    for (const r of reg.ridge) {
      const m = ridge(reg.X, reg.y, r.alpha);
      closeVec(m.w, r.w, 1e-9);
      close(m.b, r.b, 1e-9);
    }
  });
  it('Lasso = sklearn, и большие α дают точные нули', () => {
    for (const r of reg.lasso) {
      const m = elasticNet(reg.X, reg.y, r.alpha, 1, { tol: 1e-13, maxIter: 100000 });
      closeVec(m.w, r.w, 1e-7);
      close(m.b, r.b, 1e-7);
      r.w.forEach((v, i) => { if (v === 0) expect(m.w[i]).toBe(0); });
    }
  });
  it('Elastic Net = sklearn', () => {
    for (const r of reg.enet) {
      const m = elasticNet(reg.X, reg.y, r.alpha, r.l1_ratio, { tol: 1e-13, maxIter: 100000 });
      closeVec(m.w, r.w, 1e-7);
      close(m.b, r.b, 1e-7);
    }
  });
  it('α_max зануляет все веса Lasso, путь весов монотонно «сжимается» у Ridge', () => {
    const aMax = lassoAlphaMax(reg.X, reg.y);
    close(aMax, reg.alpha_max);
    expect(elasticNet(reg.X, reg.y, aMax * 1.001, 1).w.every((v) => v === 0)).toBe(true);
    const path = weightPath(reg.X, reg.y, [0.1, 1, 10, 100, 1000], 'ridge');
    const norms = path.map((w) => Math.hypot(...w));
    for (let i = 1; i < norms.length; i++) expect(norms[i]).toBeLessThan(norms[i - 1]);
  });
});

describe('Блок 1: геометрия штрафа (модель «ромб и круг»)', () => {
  it('penalizedQuadratic = scipy L-BFGS-B (L1, L2, Elastic Net)', () => {
    for (const c of reg.geo.cases) {
      const w = penalizedQuadratic(reg.geo.A, c.w_star, c.lambda, c.rho);
      closeVec(w, c.w, 1e-5);
    }
  });
  it('L1 при достаточно большом λ даёт ровно нулевую координату', () => {
    const w = penalizedQuadratic(reg.geo.A, [2, 0.3], 2, 1);
    expect(w.some((v) => v === 0)).toBe(true);
  });
});
