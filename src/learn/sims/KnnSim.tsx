import { useMemo, useState } from 'react';
import { moons } from '../ml/datasets';
import { distance, kNearest, knnPredict, knnProba, type Metric } from '../ml/classic';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Handle, Plot2D, Poly, Polyline, SimFigure, usePlot } from './common2d';
import { ProbaHeat } from './treeViz';

const VIEW = { xmin: -1.6, xmax: 2.6, ymin: -1.1, ymax: 1.6 };

function Neighborhood({ q, r, metric }: { q: number[]; r: number; metric: Metric }) {
  const { sx, sy } = usePlot();
  if (metric === 'l1') return <Poly pts={[[q[0] + r, q[1]], [q[0], q[1] + r], [q[0] - r, q[1]], [q[0], q[1] - r]]} color="yellow" opacity={0.12} dashed />;
  return <ellipse cx={sx(q[0])} cy={sy(q[1])} rx={sx(r) - sx(0)} ry={sy(0) - sy(r)} className="fill-yellow stroke-yellow" fillOpacity={0.1} strokeDasharray="6 5" />;
}

/** kNN: граница решений от «рваной» к гладкой; соседи перетаскиваемой точки и их окрестность в L1/L2. */
export default function KnnSim() {
  const [k, setK] = useState(5);
  const [metric, setMetric] = useState<Metric>('l2');
  const [q, setQ] = useState([0.5, 0.25]);
  const train = useMemo(() => moons(4, 90, 0.28), []);
  const val = useMemo(() => moons(5, 300, 0.28), []);
  const acc = (X: number[][], y: number[]) => { const p = knnPredict(train.X, train.y, X, k, metric); return p.filter((v, i) => v === y[i]).length / y.length; };
  const trAcc = useMemo(() => acc(train.X, train.y), [k, metric, train]);
  const vaAcc = useMemo(() => acc(val.X, val.y), [k, metric, val]);
  const nb = kNearest(train.X, q, k, metric);
  const r = distance(train.X[nb[nb.length - 1]], q, metric);
  const p1 = knnProba(train.X, train.y, q, k, metric);
  const heat = useMemo(() => <ProbaHeat proba={(x, y) => knnProba(train.X, train.y, [x, y], k, metric)} nx={56} ny={36} />, [k, metric, train]);
  return (
    <SimFigure title="kNN: соседи и граница решений" controls={
      <div className="sim-controls-col">
        <Slider label="соседей k" value={k} min={1} max={61} step={2} onChange={setK} />
        <Toggle value={metric} onChange={(v) => setMetric(v as Metric)} options={[{ value: 'l2', label: 'евклидова L2' }, { value: 'l1', label: 'манхэттен L1' }]} />
        <div className="muted small">
          Перетащи синюю точку: жёлтым обведены её k соседей, пунктир — окрестность до k-го соседа (круг в L2, ромб в L1). Фон — доля голосов за зелёный класс.
          k = 1: граница обходит каждую точку, train-точность 100%, на новых данных хуже. Большое k сглаживает «полумесяцы» до почти прямой — смещение.
        </div>
      </div>
    } readouts={<>
      <Readout label="голосов за зелёный" value={`${Math.round(p1 * k)} из ${k}`} />
      <Readout label="accuracy train" value={fmt(trAcc, 3)} />
      <Readout label="accuracy на новых данных" value={fmt(vaAcc, 3)} />
    </>}>
      <Plot2D view={VIEW} W={560} H={360} label={`kNN с k = ${k}: граница решений и соседи точки`} onPointerDown={(w) => setQ([Math.round(w[0] * 20) / 20, Math.round(w[1] * 20) / 20])}>
        {heat}
        <Neighborhood q={q} r={r} metric={metric} />
        {nb.map((i) => <Polyline key={i} pts={[q, train.X[i]]} color="yellow" width={1.2} opacity={0.8} />)}
        {train.X.map((p, i) => <Dot key={i} p={p} r={nb.includes(i) ? 5.5 : 3.5} color={train.y[i] ? 'green' : 'red'} />)}
        <Handle p={q} onChange={setQ} label="новая точка" snap={0.05} />
      </Plot2D>
    </SimFigure>
  );
}
