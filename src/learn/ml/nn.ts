/**
 * Нейросети с нуля: активации, softmax/cross-entropy, MLP (forward/backward), оптимизаторы, граф одного нейрона.
 * Соглашение как в sklearn: веса слоя W — матрица (вход × выход), Z = A·W + b.
 */
import { Rng } from '../../lib/random';
import { gaussian } from './datasets';

type Vec = number[];
type Mat = number[][];

// ───────────────────────────── активации ─────────────────────────────

export type Act = 'sigmoid' | 'tanh' | 'relu' | 'leaky' | 'identity';

export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

export function act(a: Act, z: number): number {
  switch (a) {
    case 'sigmoid': return sigmoid(z);
    case 'tanh': return Math.tanh(z);
    case 'relu': return z > 0 ? z : 0;
    case 'leaky': return z > 0 ? z : 0.01 * z;
    default: return z;
  }
}

/** Производная по z (в нуле для ReLU берём 0, как в sklearn/PyTorch). */
export function actDeriv(a: Act, z: number): number {
  switch (a) {
    case 'sigmoid': { const s = sigmoid(z); return s * (1 - s); }
    case 'tanh': { const t = Math.tanh(z); return 1 - t * t; }
    case 'relu': return z > 0 ? 1 : 0;
    case 'leaky': return z > 0 ? 1 : 0.01;
    default: return 1;
  }
}

// ───────────────────────────── softmax и cross-entropy ─────────────────────────────

/** Устойчивый softmax: вычитаем максимум, иначе exp переполняется. */
export function softmax(z: Vec, T = 1): Vec {
  const s = z.map((v) => v / T);
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  const tot = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / tot);
}

export const logSumExp = (z: Vec) => { const m = Math.max(...z); return m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0)); };

/** Cross-entropy для логитов z и правильного класса k: −log softmax(z)_k = logsumexp(z) − z_k. */
export const crossEntropyLogits = (z: Vec, k: number) => logSumExp(z) - z[k];

/** Градиент CE по логитам: p − onehot(k). */
export const ceGradLogits = (z: Vec, k: number) => softmax(z).map((p, i) => p - (i === k ? 1 : 0));

/** Средняя log loss по вероятностям (как sklearn.metrics.log_loss), probs — строки распределений. */
export function logLoss(y: number[], probs: Mat, eps = 1e-15): number {
  return -y.reduce((s, k, i) => s + Math.log(Math.min(1 - eps, Math.max(eps, probs[i][k]))), 0) / y.length;
}

// ───────────────────────────── MLP ─────────────────────────────

export type OutAct = 'sigmoid' | 'softmax' | 'identity';

export interface Net {
  W: Mat[];       // W[l]: (вход × выход)
  b: Vec[];
  act: Act;       // активация скрытых слоёв
  out: OutAct;    // sigmoid + BCE (1 выход), softmax + CE, identity + MSE/2
}

/** Инициализация Глоро (Xavier) для sigmoid/tanh и Хе для ReLU: N(0, 2/(in+out)) или N(0, 2/in). */
export function initNet(sizes: number[], a: Act, out: OutAct, seed: number): Net {
  const rng = new Rng(seed);
  const W: Mat[] = [];
  const b: Vec[] = [];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const [i, o] = [sizes[l], sizes[l + 1]];
    const sd = a === 'relu' || a === 'leaky' ? Math.sqrt(2 / i) : Math.sqrt(2 / (i + o));
    W.push(Array.from({ length: i }, () => Array.from({ length: o }, () => sd * gaussian(rng))));
    b.push(new Array(o).fill(0));
  }
  return { W, b, act: a, out };
}

const affine = (A: Mat, W: Mat, b: Vec): Mat => A.map((r) => b.map((bj, j) => r.reduce((s, v, k) => s + v * W[k][j], bj)));

export interface Cache { Z: Mat[]; A: Mat[] }

/** Прямой проход: A[0] = X, Z[l] = A[l]·W[l] + b[l], A[l+1] = f(Z[l]); последний слой — выходная активация. */
export function forward(net: Net, X: Mat): Cache {
  const A: Mat[] = [X];
  const Z: Mat[] = [];
  net.W.forEach((W, l) => {
    const z = affine(A[l], W, net.b[l]);
    Z.push(z);
    const last = l === net.W.length - 1;
    if (!last) A.push(z.map((r) => r.map((v) => act(net.act, v))));
    else if (net.out === 'softmax') A.push(z.map((r) => softmax(r)));
    else if (net.out === 'sigmoid') A.push(z.map((r) => r.map(sigmoid)));
    else A.push(z);
  });
  return { Z, A };
}

export const predictProba = (net: Net, X: Mat) => forward(net, X).A.at(-1)!;

/** Средний лосс: BCE (sigmoid, y ∈ {0,1}), CE (softmax, y — индекс класса), ½·MSE (identity, y — число или вектор). */
export function netLoss(net: Net, X: Mat, y: number[] | Mat): number {
  const out = predictProba(net, X);
  const n = X.length;
  const eps = 1e-15;
  if (net.out === 'softmax') return -(y as number[]).reduce((s, k, i) => s + Math.log(Math.max(eps, out[i][k])), 0) / n;
  if (net.out === 'sigmoid') {
    return -(y as number[]).reduce((s, t, i) => { const p = Math.min(1 - eps, Math.max(eps, out[i][0])); return s + t * Math.log(p) + (1 - t) * Math.log(1 - p); }, 0) / n;
  }
  return out.reduce((s, r, i) => s + r.reduce((a, v, j) => a + (v - targetRow(y, i, r.length)[j]) ** 2, 0), 0) / (2 * n);
}

function targetRow(y: number[] | Mat, i: number, k: number): Vec {
  const t = y[i];
  return Array.isArray(t) ? t : new Array(k).fill(t);
}

export interface Grads { dW: Mat[]; db: Vec[] }

/**
 * Обратный проход. Для всех трёх выходов градиент по логитам последнего слоя — (ŷ − y)/n
 * (это и есть причина пар sigmoid+BCE, softmax+CE, identity+MSE). Дальше — цепное правило по слоям.
 */
export function backward(net: Net, X: Mat, y: number[] | Mat, cache = forward(net, X)): Grads {
  const n = X.length;
  const L = net.W.length;
  const out = cache.A[L];
  let delta: Mat = out.map((r, i) => r.map((v, j) => {
    if (net.out === 'softmax') return (v - ((y as number[])[i] === j ? 1 : 0)) / n;
    if (net.out === 'sigmoid') return (v - (y as number[])[i]) / n;
    return (v - targetRow(y, i, r.length)[j]) / n;
  }));
  const dW: Mat[] = new Array(L);
  const db: Vec[] = new Array(L);
  for (let l = L - 1; l >= 0; l--) {
    const Ain = cache.A[l];
    dW[l] = net.W[l].map((_, k) => net.W[l][0].map((__, j) => Ain.reduce((s, r, i) => s + r[k] * delta[i][j], 0)));
    db[l] = net.b[l].map((_, j) => delta.reduce((s, r) => s + r[j], 0));
    if (l > 0) {
      const Zp = cache.Z[l - 1];
      delta = delta.map((r, i) => net.W[l].map((Wk, k) => Wk.reduce((s, w, j) => s + w * r[j], 0) * actDeriv(net.act, Zp[i][k])));
    }
  }
  return { dW, db };
}

/** Все параметры одной строкой (W по слоям построчно, затем b) — для оптимизаторов и проверки градиента. */
export function flatten(net: Net): Vec { return [...net.W.flatMap((W) => W.flat()), ...net.b.flat()]; }
export function flattenGrads(g: Grads): Vec { return [...g.dW.flatMap((W) => W.flat()), ...g.db.flat()]; }

export function unflatten(net: Net, p: Vec): Net {
  let k = 0;
  const W = net.W.map((M) => M.map((r) => r.map(() => p[k++])));
  const b = net.b.map((v) => v.map(() => p[k++]));
  return { ...net, W, b };
}

/** Численный градиент центральной разностью — проверка backprop. */
export function numericGrad(net: Net, X: Mat, y: number[] | Mat, h = 1e-5): Vec {
  const p = flatten(net);
  return p.map((_, i) => {
    const a = [...p]; a[i] += h;
    const c = [...p]; c[i] -= h;
    return (netLoss(unflatten(net, a), X, y) - netLoss(unflatten(net, c), X, y)) / (2 * h);
  });
}

/** Норма градиента весов каждого слоя — для демонстрации затухания градиента в глубокой сети. */
export function layerGradNorms(net: Net, X: Mat, y: number[] | Mat): number[] {
  return backward(net, X, y).dW.map((W) => Math.sqrt(W.flat().reduce((s, v) => s + v * v, 0) / W.flat().length));
}

// ───────────────────────────── оптимизаторы ─────────────────────────────

export type OptName = 'sgd' | 'momentum' | 'adam';

export interface OptState { name: OptName; lr: number; beta1: number; beta2: number; eps: number; t: number; m: Vec; v: Vec }

export function makeOptimizer(name: OptName, lr: number, dim: number, beta1 = 0.9, beta2 = 0.999, eps = 1e-8): OptState {
  return { name, lr, beta1, beta2, eps, t: 0, m: new Array(dim).fill(0), v: new Array(dim).fill(0) };
}

/**
 * Один шаг. SGD: p −= η g. Momentum (как в PyTorch): v = μv + g, p −= η v.
 * Adam (Kingma & Ba): m = β₁m + (1−β₁)g, v = β₂v + (1−β₂)g², m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ), p −= η m̂/(√v̂ + ε).
 */
export function optStep(s: OptState, p: Vec, g: Vec): { p: Vec; s: OptState } {
  if (s.name === 'sgd') return { p: p.map((v, i) => v - s.lr * g[i]), s };
  if (s.name === 'momentum') {
    const m = s.m.map((v, i) => s.beta1 * v + g[i]);
    return { p: p.map((v, i) => v - s.lr * m[i]), s: { ...s, m } };
  }
  const t = s.t + 1;
  const m = s.m.map((v, i) => s.beta1 * v + (1 - s.beta1) * g[i]);
  const v2 = s.v.map((v, i) => s.beta2 * v + (1 - s.beta2) * g[i] * g[i]);
  const c1 = 1 - s.beta1 ** t;
  const c2 = 1 - s.beta2 ** t;
  return { p: p.map((v, i) => v - (s.lr * (m[i] / c1)) / (Math.sqrt(v2[i] / c2) + s.eps)), s: { ...s, t, m, v: v2 } };
}

/** Траектория оптимизатора на функции двух переменных. */
export function optimizePath(f: (p: Vec) => number, grad: (p: Vec) => Vec, start: Vec, name: OptName, lr: number, steps: number, beta1?: number): Vec[] {
  let s = makeOptimizer(name, lr, start.length, beta1 ?? 0.9);
  let p = [...start];
  const path = [p];
  for (let t = 0; t < steps; t++) {
    const r = optStep(s, p, grad(p));
    p = r.p;
    s = r.s;
    path.push(p);
    if (!Number.isFinite(f(p)) || Math.abs(p[0]) > 1e6 || Math.abs(p[1]) > 1e6) break;
  }
  return path;
}

/** Обучение сети полным батчем; возвращает сеть и кривую лосса. */
export function trainNet(net: Net, X: Mat, y: number[] | Mat, name: OptName, lr: number, epochs: number) {
  let s = makeOptimizer(name, lr, flatten(net).length);
  let cur = net;
  const losses: number[] = [];
  for (let e = 0; e < epochs; e++) {
    const cache = forward(cur, X);
    const g = flattenGrads(backward(cur, X, y, cache));
    const r = optStep(s, flatten(cur), g);
    s = r.s;
    cur = unflatten(cur, r.p);
    losses.push(netLoss(cur, X, y));
  }
  return { net: cur, losses };
}

// ───────────────────────────── граф одного нейрона ─────────────────────────────

export interface GraphNode { id: string; label: string; value: number; grad: number; inputs: string[] }

/**
 * L = (σ(w₁x₁ + w₂x₂ + b) − y)²: значения вперёд и производные ∂L/∂узел назад по цепному правилу.
 * Порядок узлов — топологический (так их и обходит прямой проход).
 */
export function neuronGraph(x1: number, x2: number, w1: number, w2: number, b: number, y: number): GraphNode[] {
  const m1 = w1 * x1;
  const m2 = w2 * x2;
  const z = m1 + m2 + b;
  const a = sigmoid(z);
  const d = a - y;
  const L = d * d;
  const gL = 1;
  const gd = 2 * d * gL;
  const ga = gd;
  const gz = ga * a * (1 - a);
  return [
    { id: 'x1', label: 'x₁', value: x1, grad: gz * w1, inputs: [] },
    { id: 'w1', label: 'w₁', value: w1, grad: gz * x1, inputs: [] },
    { id: 'x2', label: 'x₂', value: x2, grad: gz * w2, inputs: [] },
    { id: 'w2', label: 'w₂', value: w2, grad: gz * x2, inputs: [] },
    { id: 'b', label: 'b', value: b, grad: gz, inputs: [] },
    { id: 'y', label: 'y', value: y, grad: -gd, inputs: [] },
    { id: 'm1', label: '×', value: m1, grad: gz, inputs: ['x1', 'w1'] },
    { id: 'm2', label: '×', value: m2, grad: gz, inputs: ['x2', 'w2'] },
    { id: 'z', label: '+', value: z, grad: gz, inputs: ['m1', 'm2', 'b'] },
    { id: 'a', label: 'σ', value: a, grad: ga, inputs: ['z'] },
    { id: 'd', label: '−', value: d, grad: gd, inputs: ['a', 'y'] },
    { id: 'L', label: '(·)²', value: L, grad: gL, inputs: ['d'] },
  ];
}

// ───────────────────────────── линии уровня ─────────────────────────────

/** Отрезки изолиний f = level на сетке (marching squares, без разрешения седловых случаев). */
export function contourSegments(f: (x: number, y: number) => number, v: { xmin: number; xmax: number; ymin: number; ymax: number }, levels: number[], nx = 80, ny = 60): number[][][] {
  const xs = Array.from({ length: nx + 1 }, (_, i) => v.xmin + ((v.xmax - v.xmin) * i) / nx);
  const ys = Array.from({ length: ny + 1 }, (_, j) => v.ymin + ((v.ymax - v.ymin) * j) / ny);
  const F = xs.map((x) => ys.map((y) => f(x, y)));
  const segs: number[][][] = [];
  const lerp = (a: number[], b: number[], fa: number, fb: number, L: number) => { const t = (L - fa) / (fb - fa); return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; };
  for (const L of levels) {
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const c = [[xs[i], ys[j]], [xs[i + 1], ys[j]], [xs[i + 1], ys[j + 1]], [xs[i], ys[j + 1]]];
      const fv = [F[i][j], F[i + 1][j], F[i + 1][j + 1], F[i][j + 1]];
      const pts: number[][] = [];
      for (let e = 0; e < 4; e++) {
        const a = fv[e];
        const b = fv[(e + 1) % 4];
        if ((a < L) !== (b < L)) pts.push(lerp(c[e], c[(e + 1) % 4], a, b, L));
      }
      if (pts.length === 2) segs.push(pts);
      else if (pts.length === 4) segs.push([pts[0], pts[1]], [pts[2], pts[3]]);
    }
  }
  return segs;
}
