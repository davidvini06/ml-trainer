import { useMemo, useState } from 'react';
import { noisy1d } from '../ml/datasets';
import { fitBoosting, fitForest, fitTree, forestValue, predictBoosting, predictTreeReg } from '../ml/trees';
import { Readout, fmt } from './controls';
import { Dot, Plot2D, SimFigure, usePlot } from './common2d';

const f = (x: number) => Math.sin(x) + 0.2 * x;
const R = 25;               // сколько обучающих выборок
const XA = 2.2;             // две контрольные точки — координаты «дротика»
const XB = 6.8;
const GRID = Array.from({ length: 40 }, (_, i) => 0.25 + (9.5 * i) / 39);

type ModelId = 'tree' | 'stump' | 'forest' | 'boost';
const MODELS: { id: ModelId; title: string }[] = [
  { id: 'tree', title: 'глубокое дерево' },
  { id: 'stump', title: 'один пень' },
  { id: 'forest', title: 'лес (30 глубоких деревьев)' },
  { id: 'boost', title: 'бустинг (100 пней, η = 0,1)' },
];

function predictor(id: ModelId, x: number[], y: number[], seed: number): (q: number[]) => number[] {
  const X = x.map((v) => [v]);
  if (id === 'tree') { const t = fitTree(X, y, { criterion: 'mse' }); return (q) => predictTreeReg(t, q.map((v) => [v])); }
  if (id === 'stump') { const t = fitTree(X, y, { criterion: 'mse', maxDepth: 1 }); return (q) => predictTreeReg(t, q.map((v) => [v])); }
  if (id === 'forest') { const fo = fitForest(X, y, 30, { criterion: 'mse', seed }); return (q) => q.map((v) => forestValue(fo, [v])[0]); }
  const b = fitBoosting(X, y, 100, 0.1, 1);
  return (q) => predictBoosting(b, q.map((v) => [v]));
}

function Rings() {
  const { sx, sy } = usePlot();
  return <g>{[0.25, 0.5, 0.75].map((r) => <ellipse key={r} cx={sx(0)} cy={sy(0)} rx={sx(r) - sx(0)} ry={sy(0) - sy(r)} fill="none" className="stroke-muted" strokeWidth={1} opacity={0.5} />)}</g>;
}

/** «Мишень»: каждая обучающая выборка — дротик (ошибки в двух точках). Кучность — дисперсия, смещение центра — bias. */
export default function BiasVarianceSim() {
  const [seed, setSeed] = useState(1);
  const res = useMemo(() => MODELS.map((m) => {
    const darts: number[][] = [];
    const grid: number[][] = [];
    for (let r = 0; r < R; r++) {
      const d = noisy1d(seed * 1000 + r, 40, f, 0.4, 0, 10);
      const p = predictor(m.id, d.x, d.y, seed * 1000 + r);
      const [a, b] = p([XA, XB]);
      darts.push([a - f(XA), b - f(XB)]);
      grid.push(p(GRID));
    }
    // смещение² и дисперсия, усреднённые по сетке x
    let bias2 = 0;
    let vr = 0;
    GRID.forEach((x, j) => {
      const mean = grid.reduce((s, g) => s + g[j], 0) / R;
      bias2 += (mean - f(x)) ** 2 / GRID.length;
      vr += grid.reduce((s, g) => s + (g[j] - mean) ** 2, 0) / R / GRID.length;
    });
    return { ...m, darts, bias2, vr };
  }), [seed]);
  return (
    <SimFigure title="Смещение и дисперсия: мишень" controls={
      <div className="sim-controls-col">
        <button type="button" className="btn small-btn" onClick={() => setSeed((s) => s + 1)}>новые {R} выборок</button>
        <div className="muted small">
          Обучаем каждую модель на {R} разных выборках по 40 точек из одной и той же зависимости с шумом. Дротик — ошибки предсказания в двух точках
          (x = {String(XA).replace('.', ',')} по горизонтали, x = {String(XB).replace('.', ',')} по вертикали); центр мишени — истина.
          Глубокое дерево: центр верный, но дротики разбросаны (дисперсия). Пень: кучно, но мимо (смещение). Лес собирает дротики дерева в кучу,
          бустинг сдвигает кучу пней к центру.
        </div>
      </div>
    } readouts={<>
      {res.map((r) => <Readout key={r.id} label={`${r.title}: bias² / var`} value={`${fmt(r.bias2, 2)} / ${fmt(r.vr, 2)}`} />)}
    </>}>
      <div className="quad-plots">
        {res.map((r) => (
          <div key={r.id}>
            <div className="plot-caption">{r.title}</div>
            <Plot2D view={{ xmin: -1, xmax: 1, ymin: -1, ymax: 1 }} W={240} H={240} label={`Мишень: ${r.title}`} grid={false}>
              <Rings />
              <Dot p={[0, 0]} r={3} color="muted" />
              {r.darts.map((d, i) => <Dot key={i} p={[Math.max(-0.98, Math.min(0.98, d[0])), Math.max(-0.98, Math.min(0.98, d[1]))]} r={4} color="yellow" />)}
            </Plot2D>
          </div>
        ))}
      </div>
    </SimFigure>
  );
}
