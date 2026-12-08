import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { pcaFit, projectedVariance } from '../ml/classic';
import { Readout, Slider, fmt } from './controls';
import { Arrow2D, Dot, Plot2D, Polyline, SimFigure } from './common2d';

const DATA = (() => {
  const rng = new Rng(12);
  return Array.from({ length: 70 }, () => {
    const a = 1.5 * gaussian(rng);
    const b = 0.5 * gaussian(rng);
    const t = 0.55;
    return [0.3 + a * Math.cos(t) - b * Math.sin(t), -0.2 + a * Math.sin(t) + b * Math.cos(t)];
  });
})();
const deg = (r: number) => (r * 180) / Math.PI;

/** PCA в 2D: вращаемая ось, проекции точек и дисперсия проекции — максимум ровно на PC1. */
export default function Pca2dSim() {
  const m = useMemo(() => pcaFit(DATA), []);
  const pc1Angle = (deg(Math.atan2(m.components[0][1], m.components[0][0])) + 180) % 180;
  const [angle, setAngle] = useState(120);
  const u = [Math.cos((angle * Math.PI) / 180), Math.sin((angle * Math.PI) / 180)];
  const v = projectedVariance(DATA, u);
  const mu = m.mean;
  const curve = useMemo(() => Array.from({ length: 181 }, (_, a) => [a, projectedVariance(DATA, [Math.cos((a * Math.PI) / 180), Math.sin((a * Math.PI) / 180)])]), []);
  const proj = DATA.map((x) => { const t = (x[0] - mu[0]) * u[0] + (x[1] - mu[1]) * u[1]; return [mu[0] + t * u[0], mu[1] + t * u[1]]; });
  const L = 6;
  return (
    <SimFigure title="PCA в 2D: ищем направление максимальной дисперсии" controls={
      <div className="sim-controls-col">
        <Slider label="угол оси, °" value={angle} min={0} max={180} step={1} onChange={setAngle} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setAngle(Math.round(pc1Angle))}>к PC1</button>
          <button type="button" className="btn small-btn" onClick={() => setAngle(Math.round((pc1Angle + 90) % 180))}>к PC2</button>
        </div>
        <div className="muted small">
          Крути ось: каждая точка проецируется на неё (тонкие отрезки), жёлтые точки на оси — проекции. Дисперсия проекций максимальна на PC1 и равна λ₁,
          минимальна на перпендикулярном направлении (PC2, λ₂). Одновременно на PC1 минимальна сумма квадратов длин отрезков — ошибка восстановления по одной компоненте.
          Стрелки — собственные векторы ковариации длиной 2√λ.
        </div>
      </div>
    } readouts={<>
      <Readout label="дисперсия проекции" value={fmt(v, 4)} />
      <Readout label="λ₁ / λ₂" value={`${fmt(m.explainedVariance[0], 4)} / ${fmt(m.explainedVariance[1], 4)}`} />
      <Readout label="доля PC1" value={fmt(m.explainedVarianceRatio[0], 3)} />
      <Readout label="угол PC1" value={`${fmt(pc1Angle, 3)}°`} />
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">точки и их проекции на ось</div>
          <Plot2D view={{ xmin: -4, xmax: 4.6, ymin: -3.4, ymax: 3.2 }} W={340} H={280} label={`Проекции на ось под углом ${angle}°`}>
            <Polyline pts={[[mu[0] - L * u[0], mu[1] - L * u[1]], [mu[0] + L * u[0], mu[1] + L * u[1]]]} color="yellow" width={2} />
            {DATA.map((x, i) => <Polyline key={i} pts={[x, proj[i]]} color="muted" width={1} opacity={0.6} />)}
            {DATA.map((x, i) => <Dot key={`d${i}`} p={x} r={3.5} color="accent" />)}
            {proj.map((p, i) => <Dot key={`p${i}`} p={p} r={2.5} color="yellow" />)}
            {m.components.map((c, j) => <Arrow2D key={j} from={mu} to={[mu[0] + 2 * Math.sqrt(m.explainedVariance[j]) * c[0], mu[1] + 2 * Math.sqrt(m.explainedVariance[j]) * c[1]]} color={j ? 'violet' : 'green'} label={`PC${j + 1}`} />)}
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">дисперсия проекции от угла</div>
          <Plot2D view={{ xmin: 0, xmax: 180, ymin: 0, ymax: m.explainedVariance[0] * 1.15 }} W={260} H={280} label="Дисперсия проекции в зависимости от угла оси" ticks xLabel="угол, °" yLabel="дисперсия">
            <Polyline pts={curve} color="accent" width={2} />
            <Dot p={[angle, v]} r={6} color="yellow" />
            <Dot p={[pc1Angle, m.explainedVariance[0]]} r={4} color="green" label="λ₁" />
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
