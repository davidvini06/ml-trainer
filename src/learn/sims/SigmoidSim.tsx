import { useState } from 'react';
import { sigmoid } from '../ml/logreg';
import { Readout, Slider, fmt } from './controls';
import { Dot, FnPlot, Plot2D, Polyline, SimFigure } from './common2d';

/** Сигмоида и log loss: сколько стоит ошибка в зависимости от уверенности модели. */
export default function SigmoidSim() {
  const [z, setZ] = useState(1.2);
  const p = sigmoid(z);
  return (
    <SimFigure title="Сигмоида и цена ошибки (log loss)" controls={
      <div className="sim-controls-col">
        <Slider label="логит z = wᵀx + b" value={z} min={-6} max={6} step={0.01} onChange={setZ} />
        <div className="muted small">Слева: p = σ(z). Справа: потери на объекте как функция p — для y = 1 это −ln p, для y = 0 это −ln(1 − p). Уверенная ошибка (p → 0 при y = 1) стоит бесконечно дорого.</div>
      </div>
    } readouts={<>
      <Readout label="p = σ(z)" value={fmt(p, 4)} />
      <Readout label="σ′(z) = p(1 − p)" value={fmt(p * (1 - p), 4)} />
      <Readout label="loss, если y = 1" value={fmt(-Math.log(p), 4)} />
      <Readout label="loss, если y = 0" value={fmt(-Math.log(1 - p), 4)} />
    </>}>
      <div className="two-plots">
        <Plot2D view={{ xmin: -6, xmax: 6, ymin: -0.1, ymax: 1.1 }} W={300} H={240} label="Сигмоида" ticks xLabel="z" yLabel="p">
          <Polyline pts={[[-6, 0.5], [6, 0.5]]} color="muted" width={1} dashed />
          <FnPlot f={sigmoid} color="accent" />
          <FnPlot f={(t) => sigmoid(t) * (1 - sigmoid(t))} color="violet" width={1.5} dashed />
          <Dot p={[z, p]} r={6} color="yellow" />
        </Plot2D>
        <Plot2D view={{ xmin: -0.05, xmax: 1.05, ymin: -0.2, ymax: 5 }} W={300} H={240} label="Log loss от p" ticks xLabel="p" yLabel="loss">
          <FnPlot f={(q) => -Math.log(q)} color="green" from={0.005} to={1} />
          <FnPlot f={(q) => -Math.log(1 - q)} color="red" from={0} to={0.995} />
          <Dot p={[p, Math.min(4.9, -Math.log(p))]} r={6} color="green" />
          <Dot p={[p, Math.min(4.9, -Math.log(1 - p))]} r={6} color="red" />
        </Plot2D>
      </div>
      <div className="legend-row small center"><span className="accent-text">— σ(z)</span><span className="violet-text">- - σ′(z)</span><span className="green-text">— y = 1</span><span className="red-text">— y = 0</span></div>
    </SimFigure>
  );
}
