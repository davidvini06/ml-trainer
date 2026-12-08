import { useState } from 'react';
import { penalizedQuadratic } from '../ml/regularization';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Handle, Plot2D, Polyline, SimFigure } from './common2d';

const A = [[2.0, 0.6], [0.6, 0.8]];
// собственные векторы/значения A для рисования эллипсов (2×2, считаем напрямую)
const tr = A[0][0] + A[1][1];
const det = A[0][0] * A[1][1] - A[0][1] ** 2;
const l1 = tr / 2 + Math.sqrt((tr * tr) / 4 - det);
const l2 = tr / 2 - Math.sqrt((tr * tr) / 4 - det);
const v1 = (() => { const v = [A[0][1], l1 - A[0][0]]; const n = Math.hypot(v[0], v[1]); return [v[0] / n, v[1] / n]; })();
const v2 = [-v1[1], v1[0]];

const lossAt = (w: number[], ws: number[]) => {
  const d = [w[0] - ws[0], w[1] - ws[1]];
  return d[0] * (A[0][0] * d[0] + A[0][1] * d[1]) + d[1] * (A[1][0] * d[0] + A[1][1] * d[1]);
};

function ellipse(ws: number[], level: number) {
  const pts: number[][] = [];
  for (let k = 0; k <= 120; k++) {
    const th = (2 * Math.PI * k) / 120;
    const a = Math.cos(th) * Math.sqrt(level / l1);
    const b = Math.sin(th) * Math.sqrt(level / l2);
    pts.push([ws[0] + v1[0] * a + v2[0] * b, ws[1] + v1[1] * a + v2[1] * b]);
  }
  return pts;
}

/** Граница «шара» штрафа ρ‖w‖₁ + (1 − ρ)/2·‖w‖² = c, проходящая через решение. */
function ball(rho: number, c: number) {
  const pts: number[][] = [];
  for (let k = 0; k <= 200; k++) {
    const th = (2 * Math.PI * k) / 200;
    const s = Math.abs(Math.cos(th)) + Math.abs(Math.sin(th));
    // ρ·s·r + (1 − ρ)/2·r² = c
    const a = (1 - rho) / 2;
    const r = a < 1e-9 ? c / (rho * s) : (-rho * s + Math.sqrt(rho * rho * s * s + 4 * a * c)) / (2 * a);
    pts.push([r * Math.cos(th), r * Math.sin(th)]);
  }
  return pts;
}

/** Ромб L1 против круга L2: решение — касание линии уровня лосса и «шара» штрафа. Тяни w* — оптимум без штрафа. */
export default function RegGeometrySim() {
  const [ws, setWs] = useState([2, 1.2]);
  const [lambda, setLambda] = useState(1.5);
  const [pen, setPen] = useState('l1');
  const rho = pen === 'l1' ? 1 : pen === 'l2' ? 0 : 0.5;
  const w = penalizedQuadratic(A, ws, lambda, rho);
  const c = rho * (Math.abs(w[0]) + Math.abs(w[1])) + ((1 - rho) / 2) * (w[0] ** 2 + w[1] ** 2);
  const level = lossAt(w, ws);
  const zero = w.map((v) => Math.abs(v) < 1e-9);
  return (
    <SimFigure title="Почему L1 зануляет веса: ромб против круга" controls={
      <div className="sim-controls-col">
        <Toggle options={[{ value: 'l1', label: 'L1 (Lasso)' }, { value: 'l2', label: 'L2 (Ridge)' }, { value: 'en', label: 'Elastic Net ρ = 0,5' }]} value={pen} onChange={setPen} />
        <Slider label="сила штрафа λ" value={lambda} min={0} max={6} step={0.01} onChange={setLambda} />
        <div className="muted small">Жёлтая точка w* — минимум лосса без штрафа (тяни её). Фиолетовые эллипсы — линии уровня лосса. Голубая фигура — «шар» штрафа, проходящий через решение. В решении они касаются. У ромба острые углы на осях — касание в углу даёт нулевую координату.</div>
      </div>
    } readouts={<>
      <Readout label="решение w" value={`(${fmt(w[0])}; ${fmt(w[1])})`} />
      <Readout label="нулевых весов" value={zero.filter(Boolean).length} />
      <Readout label="лосс в решении" value={fmt(level, 3)} />
    </>}>
      <Plot2D view={{ xmin: -3, xmax: 3.5, ymin: -2.5, ymax: 2.5 }} W={560} H={430} label="Линии уровня и область штрафа" ticks xLabel="w₁" yLabel="w₂">
        {[0.3, 1, 2.5, 5, 9].map((lv) => <Polyline key={lv} pts={ellipse(ws, lv)} color="violet" width={1} opacity={0.35} />)}
        {level > 1e-9 && <Polyline pts={ellipse(ws, level)} color="violet" width={2} />}
        {c > 1e-9 && <Polyline pts={ball(rho, c)} color="accent" width={2.5} />}
        <Dot p={w} r={7} color="green" label="решение" />
        <Handle p={ws} snap={0.05} color="yellow" label="минимум без штрафа w*" onChange={(p) => setWs([Math.max(-2.8, Math.min(3.3, p[0])), Math.max(-2.3, Math.min(2.3, p[1]))])} />
      </Plot2D>
    </SimFigure>
  );
}
