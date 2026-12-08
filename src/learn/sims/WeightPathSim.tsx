import { useMemo, useState } from 'react';
import { regressionData } from '../ml/datasets';
import { lassoAlphaMax, logspace, weightPath, type Penalty } from '../ml/regularization';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Plot2D, Polyline, SimFigure } from './common2d';

const TRUE_W = [3, -2, 1.5, 0, 0, 0.5];
const NAMES = ['x₁', 'x₂', 'x₃', 'x₄ (шум)', 'x₅ (шум)', 'x₆ ≈ x₁'];
const COLORS = ['accent', 'violet', 'green', 'muted', 'red', 'yellow'];
const K = 60;

/** Пути весов: как каждый вес меняется с ростом α у Ridge, Lasso и Elastic Net (параметризация sklearn). */
export default function WeightPathSim() {
  const data = useMemo(() => regressionData(17, 80, TRUE_W, 1.0, [[0, 5, 0.85]]), []);
  const [pen, setPen] = useState<Penalty>('lasso');
  const aMax = useMemo(() => lassoAlphaMax(data.X, data.y), [data]);
  const range: [number, number] = pen === 'ridge' ? [1e4, 1e-2] : [aMax * (pen === 'elastic' ? 2 : 1), aMax * 1e-3];
  const alphas = useMemo(() => logspace(range[0], range[1], K), [pen, aMax]); // eslint-disable-line react-hooks/exhaustive-deps
  const paths = useMemo(() => weightPath(data.X, data.y, alphas, pen, 0.5), [data, alphas, pen]);
  const [pos, setPos] = useState(0.5);
  const idx = Math.round(pos * (K - 1));
  const lx = alphas.map((a) => Math.log10(a));
  const cur = paths[idx];
  const yMax = Math.max(...paths.flat().map(Math.abs)) * 1.1;
  return (
    <SimFigure title="Пути весов: Ridge, Lasso, Elastic Net" controls={
      <div className="sim-controls-col">
        <Toggle options={[{ value: 'ridge', label: 'Ridge' }, { value: 'lasso', label: 'Lasso' }, { value: 'elastic', label: 'Elastic Net 0,5' }]} value={pen} onChange={(v) => setPen(v as Penalty)} />
        <Slider label="α" value={pos} min={0} max={1} step={1 / (K - 1)} onChange={setPos} format={() => fmt(alphas[idx], 3)} />
        <div className="weights-list">
          {cur.map((v, j) => (
            <div key={j} className="weight-row">
              <span className={`${COLORS[j]}-text`}>{NAMES[j]}</span>
              <span className={v === 0 ? 'muted' : ''}>{v === 0 ? '0 (выключен)' : fmt(v, 3)}</span>
            </div>
          ))}
        </div>
        <div className="muted small">Признаки стандартизованы. x₆ сильно коррелирует с x₁: Lasso оставляет один из пары, Elastic Net делит вес.</div>
      </div>
    } readouts={<>
      <Readout label="ненулевых весов" value={cur.filter((v) => v !== 0).length} />
      <Readout label="‖w‖₂" value={fmt(Math.hypot(...cur), 3)} />
      <Readout label="истинные веса" value={TRUE_W.map((v) => String(v).replace('.', ',')).join(' · ')} />
    </>}>
      <Plot2D view={{ xmin: Math.min(...lx), xmax: Math.max(...lx), ymin: -yMax, ymax: yMax }} W={560} H={360} label="Веса в зависимости от log10 α" ticks xLabel="log₁₀ α" yLabel="w">
        {TRUE_W.map((_, j) => <Polyline key={j} pts={paths.map((w, i) => [lx[i], w[j]])} color={COLORS[j]} width={2.2} />)}
        <Polyline pts={[[lx[idx], -yMax], [lx[idx], yMax]]} color="muted" width={1.5} dashed />
      </Plot2D>
    </SimFigure>
  );
}
