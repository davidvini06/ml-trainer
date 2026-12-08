import { useMemo, useState } from 'react';
import { normalSample } from '../ml/datasets';
import { normalLogLik, normalMle, normalPdf } from '../ml/prob';
import { Readout, Slider, fmt } from './controls';
import { Dot, FnPlot, Plot2D, Polyline, SimFigure } from './common2d';

/** Правдоподобие: двигаем μ и σ нормального распределения над выборкой — где сумма логарифмов плотностей максимальна. */
export default function LikelihoodSim() {
  const xs = useMemo(() => normalSample(7, 12, 3.2, 1.1).map((v) => Math.round(v * 100) / 100), []);
  const mle = useMemo(() => normalMle(xs), [xs]);
  const [mu, setMu] = useState(1.5);
  const [sigma, setSigma] = useState(1.5);
  const ll = normalLogLik(xs, mu, sigma);
  const curve = useMemo(() => Array.from({ length: 121 }, (_, i) => { const m = 0 + (6 * i) / 120; return [m, normalLogLik(xs, m, sigma)]; }), [xs, sigma]);
  const llMin = Math.min(...curve.map((p) => p[1]));
  const llMax = Math.max(...curve.map((p) => p[1]));
  return (
    <SimFigure title="Правдоподобие: подбери μ и σ под данные" controls={
      <div className="sim-controls-col">
        <Slider label="μ" value={mu} min={0} max={6} step={0.01} onChange={setMu} />
        <Slider label="σ" value={sigma} min={0.3} max={3} step={0.01} onChange={setSigma} />
        <button type="button" className="btn small-btn primary" onClick={() => { setMu(mle.mu); setSigma(mle.sigma); }}>Поставить MLE</button>
        <div className="muted small">Вертикальные отрезки — плотность в каждой точке. Правдоподобие — их произведение, log-likelihood — сумма логарифмов.</div>
      </div>
    } readouts={<>
      <Readout label="ln L(μ, σ)" value={fmt(ll, 4)} />
      <Readout label="MLE μ̂ = x̄" value={fmt(mle.mu, 4)} />
      <Readout label="MLE σ̂ (÷n)" value={fmt(mle.sigma, 4)} />
    </>}>
      <div className="stack">
        <Plot2D view={{ xmin: 0, xmax: 6.5, ymin: -0.05, ymax: 0.9 }} W={560} H={240} label="Плотность и выборка" ticks xLabel="x">
          <FnPlot f={(x) => normalPdf(x, mu, sigma)} color="violet" />
          {xs.map((x, i) => (
            <g key={i}>
              <Polyline pts={[[x, 0], [x, normalPdf(x, mu, sigma)]]} color="yellow" width={2} opacity={0.8} />
              <Dot p={[x, 0]} r={4} color="accent" />
            </g>
          ))}
        </Plot2D>
        <Plot2D view={{ xmin: 0, xmax: 6.5, ymin: llMin - 5, ymax: llMax + 5 }} W={560} H={150} label="Log-likelihood как функция μ" ticks xLabel="μ" yLabel={`ln L(μ), σ = ${fmt(sigma)}`}>
          <Polyline pts={curve} color="green" />
          <Dot p={[mu, ll]} r={6} color="yellow" />
        </Plot2D>
      </div>
    </SimFigure>
  );
}
