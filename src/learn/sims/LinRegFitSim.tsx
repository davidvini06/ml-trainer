import { useState } from 'react';
import { gdStep, mse, normalEquation, predict } from '../ml/linreg';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Handle, Plot2D, Poly, Polyline, SimFigure, usePlot } from './common2d';

const INIT: number[][] = [[1, 2.2], [2, 2.8], [3, 4.6], [4, 4.1], [5, 6.3], [6, 6.0], [7, 8.1], [8, 8.4]];

function Residuals({ pts, w, b, squares }: { pts: number[][]; w: number; b: number; squares: boolean }) {
  usePlot();
  return (
    <>
      {pts.map(([x, y], i) => {
        const yh = w * x + b;
        const r = yh - y;
        return (
          <g key={i}>
            {squares && <Poly pts={[[x, y], [x, yh], [x - r, yh], [x - r, y]]} color={r > 0 ? 'red' : 'violet'} opacity={0.12} />}
            <Polyline pts={[[x, y], [x, yh]]} color={r > 0 ? 'red' : 'violet'} width={2} dashed />
          </g>
        );
      })}
    </>
  );
}

/** Прямая через точки: тянешь точки и веса, видишь остатки и их квадраты (площадь квадратов = вклад в MSE). */
export default function LinRegFitSim() {
  const [pts, setPts] = useState(INIT);
  const [w, setW] = useState(0.4);
  const [b, setB] = useState(1);
  const [squares, setSquares] = useState('on');
  const X = pts.map((p) => [p[0]]);
  const y = pts.map((p) => p[1]);
  const loss = mse(y, predict(X, { w: [w], b }));
  const best = normalEquation(X, y);
  const bestLoss = mse(y, predict(X, best));
  const step = () => {
    const m = gdStep(X, y, { w: [w], b }, 0.02);
    setW(m.w[0]);
    setB(m.b);
  };
  return (
    <SimFigure title="Линейная регрессия: остатки и MSE" controls={
      <div className="sim-controls-col">
        <Slider label="вес w (наклон)" value={w} min={-1} max={2.5} step={0.01} onChange={setW} />
        <Slider label="сдвиг b" value={b} min={-4} max={6} step={0.01} onChange={setB} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={step}>шаг GD (η = 0,02)</button>
          <button type="button" className="btn small-btn primary" onClick={() => { setW(best.w[0]); setB(best.b); }}>Нормальное уравнение</button>
        </div>
        <Toggle options={[{ value: 'on', label: 'квадраты' }, { value: 'off', label: 'только остатки' }]} value={squares} onChange={setSquares} />
        <button type="button" className="btn small-btn" onClick={() => setPts(INIT)}>вернуть точки</button>
      </div>
    } readouts={<>
      <Readout label="MSE" value={fmt(loss, 4)} />
      <Readout label="минимум MSE" value={fmt(bestLoss, 4)} />
      <Readout label="МНК: w, b" value={`${fmt(best.w[0])}; ${fmt(best.b)}`} />
    </>} hint="Точки можно таскать мышью/трекпадом или стрелками (Tab до точки). MSE — средняя площадь квадратов.">
      <Plot2D view={{ xmin: 0, xmax: 9.5, ymin: -0.5, ymax: 10 }} W={540} H={597} label="Точки, прямая и остатки" ticks xLabel="x" yLabel="y">
        <Residuals pts={pts} w={w} b={b} squares={squares === 'on'} />
        <Polyline pts={[[0, b], [9.5, w * 9.5 + b]]} color="accent" width={3} />
        <Polyline pts={[[0, best.b], [9.5, best.w[0] * 9.5 + best.b]]} color="green" width={1.5} dashed opacity={0.6} />
        {pts.map((p, i) => (
          <Handle key={i} p={p} snap={0.1} color="yellow" label={`точка ${i + 1}`} onChange={(q) => setPts((arr) => arr.map((v, j) => (j === i ? [Math.max(0.1, Math.min(9.4, q[0])), Math.max(-0.4, Math.min(9.9, q[1]))] : v)))} />
        ))}
      </Plot2D>
    </SimFigure>
  );
}
