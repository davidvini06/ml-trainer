import { describe, expect, it } from 'vitest';
import fx from '../fixtures/classic.json';
import { Rng } from '../../src/lib/random';
import {
  dbscan, eig2, hinge, kmeans, kmeansPlusPlus, kmeansStep, knnPredict, knnRegress, linearKernel, oneHot, pcaFit, pcaInverse,
  pcaTransform, projectedVariance, rbfKernel, supportIndices, svmDecision, svmFit, svmPrimal, svmWeights, targetEncode,
  targetEncodeOof, covariance, inertia, type Metric,
} from '../../src/learn/ml/classic';
import { stratifiedKfold } from '../../src/learn/ml/validation';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));

describe('Блок 5: kNN против sklearn', () => {
  for (const c of fx.knn.cases) {
    it(`KNeighborsClassifier(k=${c.k}, ${c.metric})`, () => expect(knnPredict(fx.knn.X, fx.knn.y, fx.knn.Q, c.k, c.metric as Metric)).toEqual(c.pred));
  }
  it('KNeighborsRegressor(5) — среднее соседей', () => {
    knnRegress(fx.knn.X, fx.knn.yr, fx.knn.Q, 5).forEach((v, i) => close(v, fx.knn.reg5[i], 1e-12));
  });
});

describe('Блок 5: SVM (SMO) против SVC', () => {
  const pm = (y: number[]) => y.map((v) => (v === 1 ? 1 : -1));
  for (const c of fx.svm.cases) {
    it(`SVC(kernel=${c.kernel}, C=${c.C})`, () => {
      const X = c.kernel === 'linear' ? fx.svm.X : (c as { X: number[][] }).X;
      const y = pm(c.kernel === 'linear' ? fx.svm.y : (c as { y: number[] }).y);
      const m = svmFit(X, y, c.C, c.kernel === 'linear' ? linearKernel : rbfKernel((c as { gamma: number }).gamma), 1e-6);
      fx.svm.Q.forEach((q, i) => close(svmDecision(m, q), c.dec[i], 1e-4));
      expect(supportIndices(m).length).toBe(c.nsv);
      if (c.kernel === 'linear') {
        const w = svmWeights(m);
        const cw = (c as { w: number[] }).w;
        w.forEach((v, j) => close(v, cw[j], 1e-4));
        close(m.b, (c as { b: number }).b, 1e-4);
      }
    });
  }
  it('при больших C прямая задача не хуже, чем у сдвинутого решения; hinge = max(0, 1 − yf)', () => {
    const y = fx.svm.y.map((v) => (v === 1 ? 1 : -1));
    const m = svmFit(fx.svm.X, y, 1, linearKernel, 1e-6);
    const w = svmWeights(m);
    const base = svmPrimal(fx.svm.X, y, w, m.b, 1);
    expect(svmPrimal(fx.svm.X, y, w.map((v) => v * 1.05), m.b, 1)).toBeGreaterThan(base);
    expect(svmPrimal(fx.svm.X, y, w, m.b + 0.05, 1)).toBeGreaterThan(base);
    expect(hinge(1, 2)).toBe(0);
    expect(hinge(-1, 0.5)).toBe(1.5);
  });
});

describe('Блок 5: k-means и DBSCAN', () => {
  it('KMeans(init, n_init=1, lloyd): метки, центры, инерция', () => {
    const r = kmeans(fx.kmeans.X, fx.kmeans.init);
    expect(r.labels).toEqual(fx.kmeans.labels);
    r.centers.forEach((c, j) => c.forEach((v, d) => close(v, fx.kmeans.centers[j][d], 1e-9)));
    close(r.inertia, fx.kmeans.inertia, 1e-9);
  });
  it('шаг k-means не увеличивает инерцию', () => {
    let c = fx.kmeans.init;
    let prev = Infinity;
    for (let t = 0; t < 6; t++) {
      const s = kmeansStep(fx.kmeans.X, c);
      const cur = inertia(fx.kmeans.X, s.labels, s.centers);
      expect(cur).toBeLessThanOrEqual(prev + 1e-12);
      prev = cur;
      c = s.centers;
    }
  });
  it('k-means++ даёт k различных центров из данных', () => {
    const c = kmeansPlusPlus(fx.kmeans.X, 3, new Rng(1));
    expect(new Set(c.map((p) => p.join())).size).toBe(3);
  });
  for (const c of fx.dbscan.cases) {
    it(`DBSCAN(eps=${c.eps}, min_samples=${c.ms})`, () => {
      const r = dbscan(fx.dbscan.X, c.eps, c.ms);
      expect(r.labels).toEqual(c.labels);
      expect(r.core.map(Number)).toEqual(c.core);
    });
  }
});

describe('Блок 5: PCA', () => {
  it('компоненты, объяснённая дисперсия и проекции = sklearn.PCA', () => {
    const m = pcaFit(fx.pca.X);
    m.components.forEach((c, i) => c.forEach((v, j) => close(v, fx.pca.components[i][j], 1e-8)));
    m.explainedVariance.forEach((v, i) => close(v, fx.pca.var[i], 1e-9));
    m.explainedVarianceRatio.forEach((v, i) => close(v, fx.pca.ratio[i], 1e-9));
    pcaTransform(m, fx.pca.X).forEach((z, i) => z.forEach((v, j) => close(v, fx.pca.Z[i][j], 1e-8)));
  });
  it('все компоненты → обратное преобразование точно восстанавливает данные', () => {
    const m = pcaFit(fx.pca.X);
    pcaInverse(m, pcaTransform(m, fx.pca.X)).forEach((x, i) => x.forEach((v, j) => close(v, fx.pca.X[i][j], 1e-9)));
  });
  it('дисперсия проекции на PC1 = λ₁ и больше, чем на любое другое направление', () => {
    const m = pcaFit(fx.pca.X);
    close(projectedVariance(fx.pca.X, m.components[0]), m.explainedVariance[0], 1e-9);
    const rng = new Rng(4);
    for (let t = 0; t < 50; t++) {
      const u = [rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5];
      expect(projectedVariance(fx.pca.X, u)).toBeLessThanOrEqual(m.explainedVariance[0] + 1e-9);
    }
  });
  it('eig2 по формуле = eigSym', () => {
    const { cov } = covariance(fx.pca.X.map((r) => [r[0], r[1]]));
    const [l1, l2] = eig2(cov[0][0], cov[0][1], cov[1][1]);
    const m = pcaFit(fx.pca.X.map((r) => [r[0], r[1]]));
    close(l1, m.explainedVariance[0], 1e-10);
    close(l2, m.explainedVariance[1], 1e-10);
  });
});

describe('Блок 5: кодирование категорий', () => {
  it('one-hot: категории по алфавиту, одна единица в строке', () => {
    const r = oneHot(['b', 'a', 'c', 'a']);
    expect(r.categories).toEqual(['a', 'b', 'c']);
    expect(r.matrix).toEqual([[0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0]]);
  });
  it('target encoding со сглаживанием = TargetEncoder(smooth=4).fit().transform()', () => {
    targetEncode(fx.te.cats, fx.te.y, fx.te.smooth).forEach((v, i) => close(v, fx.te.enc[i], 1e-12));
  });
  it('out-of-fold = TargetEncoder(cv=5, shuffle=False).fit_transform() (StratifiedKFold)', () => {
    const folds = stratifiedKfold(fx.te.y, 5);
    targetEncodeOof(fx.te.cats, fx.te.y, fx.te.smooth, folds).forEach((v, i) => close(v, fx.te.oof[i], 1e-12));
  });
});
