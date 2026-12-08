import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { moons } from '../ml/datasets';
import { dbscan, kmeans } from '../ml/classic';
import { Readout, Slider, fmt } from './controls';
import { Dot, Plot2D, SimFigure, usePlot } from './common2d';
import { CLUSTER_COLORS } from './KMeansSim';

const DATA = (() => {
  const m = moons(8, 200, 0.06).X;
  const rng = new Rng(9);
  for (let i = 0; i < 14; i++) m.push([-1.3 + 3.8 * rng.next(), -0.9 + 2.3 * rng.next()]);
  return m;
})();

function Circles({ eps, idx }: { eps: number; idx: number[] }) {
  const { sx, sy } = usePlot();
  const rx = sx(eps) - sx(0);
  const ry = sy(0) - sy(eps);
  return <g>{idx.map((i) => <ellipse key={i} cx={sx(DATA[i][0])} cy={sy(DATA[i][1])} rx={rx} ry={ry} className="stroke-accent" fill="none" strokeOpacity={0.35} strokeWidth={1} />)}</g>;
}

/** DBSCAN: ε и min_samples; ядра, граничные точки и шум; сравнение с k-means на «полумесяцах». */
export default function DbscanSim() {
  const [eps, setEps] = useState(0.25);
  const [ms, setMs] = useState(6);
  const [circles, setCircles] = useState(true);
  const [compare, setCompare] = useState(false);
  const r = useMemo(() => dbscan(DATA, eps, ms), [eps, ms]);
  const km = useMemo(() => kmeans(DATA, [DATA[0], DATA[1]]), []);
  const count = (k: string) => r.kinds.filter((v) => v === k).length;
  return (
    <SimFigure title="DBSCAN: кластеры по плотности" controls={
      <div className="sim-controls-col">
        <Slider label="радиус ε" value={eps} min={0.05} max={0.6} step={0.01} onChange={setEps} />
        <Slider label="min_samples" value={ms} min={2} max={15} step={1} onChange={setMs} />
        <div className="row">
          <button type="button" className={circles ? 'chip active' : 'chip'} onClick={() => setCircles((v) => !v)}>окрестности ядер</button>
          <button type="button" className={compare ? 'chip active' : 'chip'} onClick={() => setCompare((v) => !v)}>k-means (k = 2) для сравнения</button>
        </div>
        <div className="muted small">
          Ядро (крупная точка) — в круге радиуса ε вокруг него не меньше min_samples точек, включая его само. Граничная (мелкая с обводкой) — не ядро, но попала в круг ядра.
          Серые крестики — шум (метка −1). Малое ε — всё распадается на шум и мелкие кусочки, большое — всё сливается в один кластер.
          Включи k-means: он режет полумесяцы прямой линией и не умеет говорить «это выброс».
        </div>
      </div>
    } readouts={compare ? <Readout label="k-means, инерция" value={fmt(km.inertia, 4)} /> : <>
      <Readout label="кластеров" value={r.nClusters} />
      <Readout label="ядер / граничных / шум" value={`${count('core')} / ${count('border')} / ${count('noise')}`} />
    </>}>
      <Plot2D view={{ xmin: -1.5, xmax: 2.6, ymin: -1, ymax: 1.5 }} W={560} H={340} label="DBSCAN: ядра, граничные точки и шум" grid={false}>
        {circles && !compare && <Circles eps={eps} idx={DATA.map((_, i) => i).filter((i) => r.core[i])} />}
        {DATA.map((p, i) => {
          if (compare) return <Dot key={i} p={p} r={4} color={CLUSTER_COLORS[km.labels[i]]} />;
          const c = CLUSTER_COLORS[r.labels[i] % 5];
          if (r.kinds[i] === 'noise') return null;
          return r.kinds[i] === 'core' ? <Dot key={i} p={p} r={5} color={c} /> : <g key={i}><Dot p={p} r={5} color="muted" /><Dot p={p} r={3} color={c} /></g>;
        })}
        {!compare && DATA.map((p, i) => (r.kinds[i] === 'noise' ? <Cross key={`n${i}`} p={p} /> : null))}
      </Plot2D>
    </SimFigure>
  );
}

function Cross({ p }: { p: number[] }) {
  const { sx, sy } = usePlot();
  const x = sx(p[0]);
  const y = sy(p[1]);
  return <path d={`M${x - 4},${y - 4}L${x + 4},${y + 4}M${x - 4},${y + 4}L${x + 4},${y - 4}`} className="stroke-muted" strokeWidth={1.8} />;
}
