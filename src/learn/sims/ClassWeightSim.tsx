import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { boundaryY, logFit, predictProba } from '../ml/logreg';
import { balancedWeights, confusion, precision, recall } from '../ml/metrics';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';

const VIEW = { xmin: -3.5, xmax: 4.5, ymin: -3, ymax: 4 };
const N_NEG = 200;

function data(nPos: number) {
  const rng = new Rng(17);
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < N_NEG; i++) { X.push([gaussian(rng), gaussian(rng)]); y.push(0); }
  const rp = new Rng(41);
  for (let i = 0; i < nPos; i++) { X.push([1.8 + gaussian(rp), 1.2 + gaussian(rp)]); y.push(1); }
  return { X, y };
}

/** Логистическая регрессия на несбалансированных данных: без весов и с class_weight='balanced'. */
export default function ClassWeightSim() {
  const [nPos, setNPos] = useState(12);
  const [show, setShow] = useState('both');
  const { X, y } = useMemo(() => data(nPos), [nPos]);
  const w = useMemo(() => balancedWeights(y), [y]);
  const sw = useMemo(() => y.map((v) => w.get(v)!), [y, w]);
  const plain = useMemo(() => logFit(X, y, 1, 1500).model, [X, y]);
  const bal = useMemo(() => logFit(X, y, 1, 1500, 0, undefined, sw).model, [X, y, sw]);
  const stats = (m: typeof plain) => {
    const c = confusion(y, predictProba(X, m).map((p) => (p >= 0.5 ? 1 : 0)));
    return { r: recall(c), p: precision(c), fp: c.fp };
  };
  const sp = stats(plain);
  const sb = stats(bal);
  const line = (m: typeof plain) => [VIEW.xmin, VIEW.xmax].map((x) => [x, boundaryY(m, x) ?? NaN]);
  return (
    <SimFigure title="class_weight='balanced': куда уезжает граница" controls={
      <div className="sim-controls-col">
        <Slider label="объектов редкого класса" value={nPos} min={4} max={200} step={1} onChange={setNPos} />
        <Toggle options={[{ value: 'both', label: 'обе границы' }, { value: 'plain', label: 'без весов' }, { value: 'bal', label: 'balanced' }]} value={show} onChange={setShow} />
        <div className="muted small">
          Частых (красных) — {N_NEG}. Веса: w₀ = {fmt(w.get(0)!, 3)}, w₁ = {fmt(w.get(1)!, 3)}. Без весов модели выгоднее «пожертвовать» редким классом — граница прижимается к зелёным.
          С весами ошибка на зелёной точке стоит в w₁/w₀ раз дороже, и граница уезжает в сторону красных: recall растёт, precision падает. Сделай классы равными — границы совпадут.
        </div>
      </div>
    } readouts={<>
      <Readout label="без весов: recall / precision" value={`${fmt(sp.r, 3)} / ${fmt(sp.p, 3)}`} />
      <Readout label="balanced: recall / precision" value={`${fmt(sb.r, 3)} / ${fmt(sb.p, 3)}`} />
      <Readout label="ложных тревог: без / с весами" value={`${sp.fp} / ${sb.fp}`} />
      <Readout label="b: без / с весами" value={`${fmt(plain.b, 3)} / ${fmt(bal.b, 3)}`} />
    </>} hint="Пунктир — без весов, сплошная — balanced; обе при пороге 0,5.">
      <Plot2D view={VIEW} W={560} H={420} label="Несбалансированные классы и две границы решений" ticks xLabel="x₁" yLabel="x₂">
        {X.map((p, i) => <Dot key={i} p={p} r={y[i] ? 5 : 3.5} color={y[i] ? 'green' : 'red'} />)}
        {show !== 'bal' && <Polyline pts={line(plain)} color="muted" width={2.5} dashed />}
        {show !== 'plain' && <Polyline pts={line(bal)} color="yellow" width={3} />}
      </Plot2D>
    </SimFigure>
  );
}
