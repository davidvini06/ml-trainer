import { describe, expect, it } from 'vitest';
import fx from '../fixtures/nn.json';
import {
  act, actDeriv, backward, ceGradLogits, contourSegments, crossEntropyLogits, flatten, flattenGrads, forward, initNet, layerGradNorms,
  logLoss, neuronGraph, netLoss, numericGrad, optimizePath, predictProba, softmax, trainNet, type Act, type Net, type OutAct,
} from '../../src/learn/ml/nn';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));

describe('Блок 6: softmax и cross-entropy', () => {
  for (const c of fx.softmax) it(`softmax(${c.z.map((v) => v.toFixed(1)).join(', ')}) = scipy`, () => softmax(c.z).forEach((p, i) => close(p, c.p[i], 1e-12)));
  it('log loss = sklearn.metrics.log_loss', () => close(logLoss(fx.ce.y, fx.ce.P), fx.ce.loss, 1e-12));
  it('CE по логитам = −log softmax; градиент = p − onehot (сверка численно)', () => {
    const z = [0.3, -1.2, 2.0, 0.5];
    close(crossEntropyLogits(z, 2), -Math.log(softmax(z)[2]), 1e-12);
    const g = ceGradLogits(z, 2);
    z.forEach((_, i) => {
      const a = [...z]; a[i] += 1e-6;
      const b = [...z]; b[i] -= 1e-6;
      close(g[i], (crossEntropyLogits(a, 2) - crossEntropyLogits(b, 2)) / 2e-6, 1e-6);
    });
  });
  it('температура: T → 0 даёт one-hot, T → ∞ — равномерное', () => {
    const z = [1, 2, 3];
    expect(softmax(z, 0.01)[2]).toBeGreaterThan(0.999);
    softmax(z, 1000).forEach((p) => close(p, 1 / 3, 1e-2));
  });
});

describe('Блок 6: активации', () => {
  for (const a of ['sigmoid', 'tanh', 'relu', 'leaky', 'identity'] as Act[]) {
    it(`производная ${a} = численной`, () => {
      for (const z of [-2.3, -0.4, 0.7, 3.1]) close(actDeriv(a, z), (act(a, z + 1e-6) - act(a, z - 1e-6)) / 2e-6, 1e-6);
    });
  }
});

describe('Блок 6: MLP против sklearn и численного градиента', () => {
  for (const c of fx.nets) {
    const net: Net = { W: c.W, b: c.b, act: c.act as Act, out: c.out as OutAct };
    it(`[${c.sizes.join('–')}] ${c.act}: forward = MLPClassifier.predict_proba`, () => {
      const P = predictProba(net, c.X);
      P.forEach((r, i) => {
        if (c.out === 'softmax') r.forEach((v, j) => close(v, c.proba[i][j], 1e-10));
        else close(r[0], c.proba[i][1], 1e-10);
      });
      close(netLoss(net, c.X, c.y), c.loss, 1e-10);
    });
    it(`[${c.sizes.join('–')}] ${c.act}: backprop = численный градиент (numpy)`, () => {
      flattenGrads(backward(net, c.X, c.y)).forEach((g, i) => close(g, c.grad[i], 1e-6));
    });
  }
  it('численный градиент в TS совпадает с backprop (сеть с MSE)', () => {
    const net = initNet([3, 4, 2], 'tanh', 'identity', 3);
    const X = [[0.1, -0.5, 1], [1.2, 0.3, -0.7], [-0.4, 0.8, 0.2]];
    const Y = [[1, 0], [0.5, -1], [0, 2]];
    const g = flattenGrads(backward(net, X, Y));
    numericGrad(net, X, Y).forEach((v, i) => close(g[i], v, 1e-6));
  });
  it('XOR: линейная модель не решает, MLP со скрытым слоем — решает', () => {
    const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
    const y = [0, 1, 1, 0];
    const lin = trainNet(initNet([2, 1], 'tanh', 'sigmoid', 1), X, y, 'adam', 0.1, 600);
    const mlp = trainNet(initNet([2, 4, 1], 'tanh', 'sigmoid', 1), X, y, 'adam', 0.05, 600);
    expect(lin.losses.at(-1)!).toBeGreaterThan(0.6);
    expect(mlp.losses.at(-1)!).toBeLessThan(0.05);
    expect(predictProba(mlp.net, X).map((r) => Math.round(r[0]))).toEqual(y);
  });
  it('затухание: у глубокой сигмоидной сети градиент первого слоя на порядки меньше последнего, у ReLU (He) — нет', () => {
    const X = Array.from({ length: 16 }, (_, i) => [Math.sin(i), Math.cos(i * 1.3), (i % 5) / 5 - 0.4]);
    const Y = X.map((r) => [r[0] - r[1]]);
    const sig = layerGradNorms(initNet([3, ...new Array(10).fill(16), 1], 'sigmoid', 'identity', 4), X, Y);
    const relu = layerGradNorms(initNet([3, ...new Array(10).fill(16), 1], 'relu', 'identity', 4), X, Y);
    expect(sig[0] / sig.at(-1)!).toBeLessThan(1e-3);
    expect(relu[0] / relu.at(-1)!).toBeGreaterThan(1e-2);
    expect(forward(initNet([3, 4, 1], 'relu', 'identity', 1), X).A.length).toBe(3);
    expect(flatten(initNet([3, 4, 1], 'relu', 'identity', 1)).length).toBe(3 * 4 + 4 * 1 + 4 + 1);
  });
});

describe('Блок 6: оптимизаторы', () => {
  const f = (p: number[]) => p[0] ** 2 + 10 * p[1] ** 2;
  const g = (p: number[]) => [2 * p[0], 20 * p[1]];
  it('Adam = форма Kingma & Ba (сверено с sklearn AdamOptimizer при ε = 0)', () => {
    optimizePath(f, g, [1.5, -2], 'adam', 0.1, 6).slice(1).forEach((p, t) => p.forEach((v, j) => close(v, fx.adam[t][j], 1e-12)));
  });
  it('momentum (как в PyTorch): v = μv + g, p −= ηv', () => {
    optimizePath(f, g, [1.5, -2], 'momentum', 0.02, 6, 0.9).slice(1).forEach((p, t) => p.forEach((v, j) => close(v, fx.momentum[t][j], 1e-12)));
  });
  it('SGD с η > 2/λ_max расходится, с меньшим — сходится', () => {
    expect(f(optimizePath(f, g, [1, 1], 'sgd', 0.11, 30).at(-1)!)).toBeGreaterThan(10);
    expect(f(optimizePath(f, g, [1, 1], 'sgd', 0.09, 200).at(-1)!)).toBeLessThan(1e-6);
  });
  it('первый шаг Adam по каждой координате ≈ η (не зависит от масштаба градиента)', () => {
    const p1 = optimizePath(f, g, [1.5, -2], 'adam', 0.1, 1)[1];
    close(Math.abs(p1[0] - 1.5), 0.1, 1e-6);
    close(Math.abs(p1[1] + 2), 0.1, 1e-6);
  });
});

describe('Блок 6: граф нейрона и изолинии', () => {
  it('∂L/∂w₁, ∂L/∂w₂, ∂L/∂b, ∂L/∂x₁ = численным', () => {
    const args = [0.5, -1.2, 0.8, 0.3, -0.1, 1] as const;
    const nodes = neuronGraph(...args);
    const L = (a: number[]) => neuronGraph(a[0], a[1], a[2], a[3], a[4], a[5]).find((n) => n.id === 'L')!.value;
    (['x1', 'x2', 'w1', 'w2', 'b', 'y'] as const).forEach((id, k) => {
      const a = [...args]; a[k] += 1e-6;
      const c = [...args]; c[k] -= 1e-6;
      close(nodes.find((n) => n.id === id)!.grad, (L(a) - L(c)) / 2e-6, 1e-6);
    });
  });
  it('изолинии окружности лежат на окружности', () => {
    const segs = contourSegments((x, y) => x * x + y * y, { xmin: -2, xmax: 2, ymin: -2, ymax: 2 }, [1]);
    expect(segs.length).toBeGreaterThan(20);
    for (const s of segs) for (const p of s) close(Math.hypot(p[0], p[1]), 1, 2e-3);
  });
});
