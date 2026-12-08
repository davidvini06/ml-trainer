import { useMemo, useState } from 'react';
import { line1d } from '../ml/datasets';
import { regressionMetrics } from '../ml/metrics';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Handle, Plot2D, Polyline, SimFigure, usePlot } from './common2d';

const BASE = line1d(8, 12, 0.8, 1, 0.5, 0.5, 9.5);
const IDX = 7; // точка, которую тащим

/** Одномерный МНК: w, b по формулам ковариации. */
function ols(x: number[], y: number[]) {
  const mx = x.reduce((a, v) => a + v, 0) / x.length;
  const my = y.reduce((a, v) => a + v, 0) / y.length;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < x.length; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  const w = sxy / sxx;
  return { w, b: my - w * mx };
}

function Residuals({ x, y, p }: { x: number[]; y: number[]; p: number[] }) {
  const { sx, sy } = usePlot();
  return <g>{x.map((xi, i) => <line key={i} x1={sx(xi)} x2={sx(xi)} y1={sy(y[i])} y2={sy(p[i])} className="stroke-red" strokeWidth={1.5} opacity={0.7} />)}</g>;
}

const fmtDelta = (now: number, base: number, d = 3) => `${fmt(base, d)} → ${fmt(now, d)}`;

/** Перетаскиваешь одну точку — видно, какие метрики чувствительны к выбросу; сдвиг цели к нулю ломает MAPE. */
export default function RegOutlierSim() {
  const [outY, setOutY] = useState(BASE.y[IDX]);
  const [shift, setShift] = useState(0);
  const [mode, setMode] = useState('fixed');
  const clean = BASE.y;
  const y = useMemo(() => clean.map((v, i) => (i === IDX ? outY : v) + shift), [clean, outY, shift]);
  const yClean = useMemo(() => clean.map((v) => v + shift), [clean, shift]);
  const fixed = useMemo(() => ols(BASE.x, clean), [clean]);
  const model = mode === 'fixed' ? { w: fixed.w, b: fixed.b + shift } : ols(BASE.x, y);
  const pred = BASE.x.map((x) => model.w * x + model.b);
  const predClean = BASE.x.map((x) => fixed.w * x + fixed.b + shift);
  const m = regressionMetrics(y, pred);
  const m0 = regressionMetrics(yClean, predClean);
  const top = Math.max(12, ...y) + 1;
  const bottom = Math.min(-2, ...y) - 1;
  return (
    <SimFigure title="Выброс и метрики регрессии" controls={
      <div className="sim-controls-col">
        <Toggle options={[{ value: 'fixed', label: 'модель фиксирована' }, { value: 'refit', label: 'МНК переобучается' }]} value={mode} onChange={setMode} />
        <Slider label="y выброса (или тащи жёлтую точку)" value={outY} min={-8} max={30} step={0.5} onChange={setOutY} />
        <Slider label="сдвиг всех y (уровень цели)" value={shift} min={-9} max={10} step={0.5} onChange={setShift} />
        <div className="muted small">
          Слева от стрелки — метрики без выброса, справа — с ним. RMSE растёт заметно быстрее MAE: ошибка входит в квадрате.
          Режим «МНК переобучается» — прямая тянется к выбросу, портя прогноз для остальных точек. Сдвиг цели не меняет MAE, RMSE и R², а MAPE при y около нуля взрывается.
        </div>
      </div>
    } readouts={<>
      <Readout label="MAE" value={fmtDelta(m.mae, m0.mae)} />
      <Readout label="RMSE" value={fmtDelta(m.rmse, m0.rmse)} />
      <Readout label="MAPE" value={fmtDelta(m.mape, m0.mape)} />
      <Readout label="R²" value={fmtDelta(m.r2, m0.r2)} />
    </>}>
      <Plot2D view={{ xmin: 0, xmax: 10, ymin: bottom, ymax: top }} W={560} H={380} label="Точки, предсказания модели и остатки" ticks xLabel="x" yLabel="y">
        <Residuals x={BASE.x} y={y} p={pred} />
        <Polyline pts={[[0, model.b], [10, model.w * 10 + model.b]]} color="accent" width={2.5} />
        {mode === 'refit' && <Polyline pts={[[0, fixed.b + shift], [10, fixed.w * 10 + fixed.b + shift]]} color="muted" width={1.5} dashed />}
        {BASE.x.map((x, i) => (i === IDX ? null : <Dot key={i} p={[x, y[i]]} r={4.5} color="violet" />))}
        <Handle p={[BASE.x[IDX], outY + shift]} onChange={([, py]) => setOutY(Math.max(-8, Math.min(30, py - shift)))} color="yellow" label="выброс" />
      </Plot2D>
    </SimFigure>
  );
}
