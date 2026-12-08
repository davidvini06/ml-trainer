import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { eigSym, matmul, transpose } from '../ml/linalg';
import { gaussian } from '../ml/datasets';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';

const N = 200;

/** Данные: два центрированных признака, второй в масштабе s. y центрирован — свободный член не нужен. */
function makeData(scale: number) {
  const rng = new Rng(11);
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < N; i++) {
    const a = gaussian(rng);
    const b = 0.4 * a + gaussian(rng);
    X.push([a, b * scale]);
    y.push(1.5 * a - 1.0 * b + 0.5 * gaussian(rng));
  }
  const mean = (j: number) => X.reduce((s, r) => s + r[j], 0) / N;
  const m0 = mean(0);
  const m1 = mean(1);
  const my = y.reduce((s, v) => s + v, 0) / N;
  return { X: X.map((r) => [r[0] - m0, r[1] - m1]), y: y.map((v) => v - my) };
}

function lossOf(X: number[][], y: number[], w: number[]) {
  let s = 0;
  for (let i = 0; i < X.length; i++) s += (X[i][0] * w[0] + X[i][1] * w[1] - y[i]) ** 2;
  return s / X.length;
}

/** Линии уровня MSE(w₁, w₂) и траектории batch GD / mini-batch SGD; влияние масштаба признаков. */
export default function GdContourSim() {
  const [scale, setScale] = useState(4);
  const [lrRel, setLrRel] = useState(0.9);
  const [steps, setSteps] = useState(40);
  const [mode, setMode] = useState('batch');
  const [batch, setBatch] = useState(8);
  const data = useMemo(() => makeData(scale), [scale]);
  const { X, y } = data;
  // H = (2/n)XᵀX — гессиан MSE, w* — решение
  const XtX = useMemo(() => matmul(transpose(X), X), [X]);
  const H = XtX.map((r) => r.map((v) => (2 / N) * v));
  const eig = eigSym(H);
  const lrMax = 2 / eig.values[0];
  const lr = lrRel * lrMax;
  const Xty = [0, 1].map((j) => X.reduce((s, r, i) => s + r[j] * y[i], 0));
  const det = XtX[0][0] * XtX[1][1] - XtX[0][1] ** 2;
  const wStar = [(XtX[1][1] * Xty[0] - XtX[0][1] * Xty[1]) / det, (XtX[0][0] * Xty[1] - XtX[0][1] * Xty[0]) / det];
  const lMin = lossOf(X, y, wStar);

  const path = useMemo(() => {
    const rng = new Rng(5);
    const out: number[][] = [[-1.5, 1.5 / scale + 1.2]];
    let w = out[0];
    for (let t = 0; t < steps; t++) {
      let idx: number[];
      if (mode === 'batch') idx = Array.from({ length: N }, (_, i) => i);
      else idx = Array.from({ length: batch }, () => rng.int(0, N - 1));
      const g = [0, 0];
      for (const i of idx) {
        const r = X[i][0] * w[0] + X[i][1] * w[1] - y[i];
        g[0] += (2 / idx.length) * r * X[i][0];
        g[1] += (2 / idx.length) * r * X[i][1];
      }
      w = [w[0] - lr * g[0], w[1] - lr * g[1]];
      out.push(w);
      if (!Number.isFinite(w[0]) || Math.abs(w[0]) > 1e6) break;
    }
    return out;
  }, [X, y, lr, steps, mode, batch, scale]);

  // эллипсы уровня: (w − w*)ᵀ(H/2)(w − w*) = c − Lmin
  const span = Math.max(3, Math.abs(path[0][0] - wStar[0]) * 1.3, Math.abs(path[0][1] - wStar[1]) * 1.3);
  const view = { xmin: wStar[0] - span, xmax: wStar[0] + span, ymin: wStar[1] - span * 0.75, ymax: wStar[1] + span * 0.75 };
  const levels = [0.05, 0.2, 0.5, 1, 2, 4, 8, 16, 32];
  const ellipses = levels.map((dl) => {
    const pts: number[][] = [];
    for (let k = 0; k <= 96; k++) {
      const th = (2 * Math.PI * k) / 96;
      const u = [Math.cos(th) * Math.sqrt((2 * dl) / eig.values[0]), Math.sin(th) * Math.sqrt((2 * dl) / eig.values[1])];
      pts.push([wStar[0] + eig.vectors[0][0] * u[0] + eig.vectors[0][1] * u[1], wStar[1] + eig.vectors[1][0] * u[0] + eig.vectors[1][1] * u[1]]);
    }
    return pts;
  });
  const last = path[path.length - 1];
  const cond = eig.values[0] / eig.values[1];
  return (
    <SimFigure title="Линии уровня MSE: зигзаг, масштаб признаков, SGD" controls={
      <div className="sim-controls-col">
        <Slider label="масштаб 2-го признака" value={Math.log10(scale)} min={-0.3} max={1.3} step={0.01} onChange={(v) => setScale(10 ** v)} format={() => `×${fmt(scale, 3)}`} />
        <button type="button" className="btn small-btn" onClick={() => setScale(1)}>как после StandardScaler (×1)</button>
        <Slider label="η / η_max" value={lrRel} min={0.05} max={1.05} step={0.01} onChange={setLrRel} format={(v) => fmt(v, 3)} />
        <Slider label="шагов" value={steps} min={1} max={200} step={1} onChange={setSteps} />
        <Toggle options={[{ value: 'batch', label: 'batch GD' }, { value: 'sgd', label: 'mini-batch SGD' }]} value={mode} onChange={setMode} />
        {mode === 'sgd' && <Slider label="размер батча" value={batch} min={1} max={64} step={1} onChange={setBatch} />}
      </div>
    } readouts={<>
      <Readout label="λmax/λmin (обусловленность)" value={fmt(cond, 3)} />
      <Readout label="η_max = 2/λmax" value={fmt(lrMax, 3)} />
      <Readout label="MSE − минимум" value={fmt(lossOf(X, y, last) - lMin, 3)} />
    </>} hint="Чем вытянутее эллипсы, тем меньше допустимый η и тем медленнее движение вдоль «дна оврага». SGD дрожит вокруг минимума.">
      <Plot2D view={view} W={560} H={420} label="Линии уровня MSE и траектория" ticks xLabel="w₁" yLabel="w₂">
        {ellipses.map((pts, i) => <Polyline key={i} pts={pts} color="violet" width={1} opacity={0.45} />)}
        <Polyline pts={path} color="yellow" width={2} />
        {path.map((p, i) => (i % Math.max(1, Math.floor(path.length / 40)) === 0 ? <Dot key={i} p={p} r={2.5} color="yellow" /> : null))}
        <Dot p={wStar} r={6} color="green" label="w*" />
        <Dot p={path[0]} r={5} color="accent" label="старт" />
      </Plot2D>
    </SimFigure>
  );
}
