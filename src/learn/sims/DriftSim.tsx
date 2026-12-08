import { useMemo, useState } from 'react';
import { normalSample } from '../ml/datasets';
import { binShares, ksStatistic, psiEdges, psiFromShares } from '../ml/preprocess';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Poly, Polyline, SimFigure } from './common2d';

const REF = normalSample(5, 3000, 0, 1);
const EDGES = psiEdges(REF, 10);
const P = binShares(REF, EDGES);

/** Эталон (обучение) против данных из прода: доли по децильным бинам → PSI, ECDF → KS. */
export default function DriftSim() {
  const [shift, setShift] = useState(0.3);
  const [scale, setScale] = useState(1);
  const [n, setN] = useState(1000);
  const [bug, setBug] = useState('none');
  const cur = useMemo(() => {
    const c = normalSample(11, n, shift, scale);
    if (bug === 'units') return c.map((v, i) => (i % 3 === 0 ? v * 12 : v));      // треть данных пришла «в месяцах вместо лет»
    if (bug === 'fill') return c.map((v, i) => (i % 4 === 0 ? -1 : v));           // четверть — заглушка −1 вместо пропуска
    return c;
  }, [shift, scale, n, bug]);
  const Q = binShares(cur, EDGES);
  const psi = psiFromShares(P, Q);
  const ks = ksStatistic(REF, cur);
  const verdict = psi < 0.1 ? 'стабильно' : psi < 0.25 ? 'умеренный сдвиг' : 'сильный сдвиг';
  // ECDF
  const grid = Array.from({ length: 241 }, (_, i) => -6 + i * 0.05);
  const sR = [...REF].sort((a, b) => a - b);
  const sC = [...cur].sort((a, b) => a - b);
  const ecdf = (s: number[], t: number) => { let lo = 0; let hi = s.length; while (lo < hi) { const m = (lo + hi) >> 1; if (s[m] <= t) lo = m + 1; else hi = m; } return lo / s.length; };
  let best = grid[0];
  let bd = -1;
  for (const t of [...sR, ...sC]) { const d = Math.abs(ecdf(sR, t) - ecdf(sC, t)); if (d > bd) { bd = d; best = t; } }
  const bw = 0.38;
  const qmax = Math.max(0.3, ...Q) * 1.1;
  return (
    <SimFigure title="Дрейф признака: PSI и KS" controls={
      <div className="sim-controls-col">
        <Slider label="сдвиг среднего" value={shift} min={-2} max={2} step={0.05} onChange={setShift} />
        <Slider label="масштаб σ" value={scale} min={0.4} max={2.5} step={0.05} onChange={setScale} />
        <Slider label="объектов в проде" value={n} min={50} max={5000} step={50} onChange={setN} />
        <Toggle value={bug} onChange={setBug} options={[{ value: 'none', label: 'без бага' }, { value: 'units', label: 'баг: единицы' }, { value: 'fill', label: 'баг: заглушка −1' }]} />
        <div className="muted small">
          Бины — децили эталона, поэтому на обучении в каждом ровно 10 %. PSI суммирует (q − p)·ln(q/p) по бинам; пороги 0,1 и 0,25 — эмпирическое правило, а не закон.
          KS — максимальный зазор между функциями распределения (справа, отмечен точкой).
          Режимы «баг» показывают частую реальную причину дрейфа — сломанный источник данных, а не изменение мира.
        </div>
      </div>
    } readouts={<>
      <Readout label="PSI" value={`${fmt(psi, 3)} — ${verdict}`} />
      <Readout label="KS: D" value={fmt(ks, 3)} />
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">доли по бинам: <span className="text-accent">обучение</span> и <span className="text-yellow">прод</span></div>
          <Plot2D view={{ xmin: 0.3, xmax: 10.7, ymin: 0, ymax: qmax }} W={320} H={260} label="Доли по децильным бинам" ticks xLabel="бин">
            {P.map((p, i) => <Poly key={`p${i}`} pts={[[i + 1 - bw, 0], [i + 1, 0], [i + 1, p], [i + 1 - bw, p]]} color="accent" opacity={0.55} />)}
            {Q.map((q, i) => <Poly key={`q${i}`} pts={[[i + 1, 0], [i + 1 + bw, 0], [i + 1 + bw, q], [i + 1, q]]} color="yellow" opacity={0.55} />)}
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">эмпирические функции распределения</div>
          <Plot2D view={{ xmin: -6, xmax: 6, ymin: 0, ymax: 1.02 }} W={300} H={260} label="ECDF эталона и прода" ticks>
            <Polyline pts={grid.map((t) => [t, ecdf(sR, t)])} color="accent" width={2} />
            <Polyline pts={grid.map((t) => [t, ecdf(sC, t)])} color="yellow" width={2} />
            <Polyline pts={[[best, ecdf(sR, best)], [best, ecdf(sC, best)]]} color="red" width={2.5} />
            <Dot p={[best, (ecdf(sR, best) + ecdf(sC, best)) / 2]} r={4} color="red" label={`D = ${fmt(ks, 2)}`} />
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
