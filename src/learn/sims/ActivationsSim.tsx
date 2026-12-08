import { useMemo, useState } from 'react';
import { act, actDeriv, initNet, layerGradNorms, type Act } from '../ml/nn';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, FnPlot, Plot2D, Polyline, SimFigure } from './common2d';

const X = Array.from({ length: 32 }, (_, i) => [Math.sin(i * 0.7), Math.cos(i * 1.3), ((i * 7) % 11) / 11 - 0.5]);
const Y = X.map((r) => [r[0] - 0.5 * r[1] + r[2]]);

/** Слева — активация и её производная, справа — норма градиента по слоям глубокой сети (лог-шкала). */
export default function ActivationsSim() {
  const [a, setA] = useState<Act>('sigmoid');
  const [z, setZ] = useState(1);
  const [depth, setDepth] = useState(10);
  const norms = useMemo(() => (['sigmoid', 'tanh', 'relu'] as Act[]).map((name) => {
    // среднее по 5 инициализациям, log10 нормы градиента весов каждого слоя
    const acc = new Array(depth + 1).fill(0);
    for (let s = 1; s <= 5; s++) layerGradNorms(initNet([3, ...new Array(depth).fill(16), 1], name, 'identity', s), X, Y).forEach((v, l) => { acc[l] += Math.log10(v + 1e-30) / 5; });
    return { name, log: acc };
  }), [depth]);
  const lo = Math.min(-8, ...norms.flatMap((n) => n.log));
  const hi = Math.max(0, ...norms.flatMap((n) => n.log));
  const colors: Record<string, string> = { sigmoid: 'red', tanh: 'yellow', relu: 'green' };
  return (
    <SimFigure title="Активации и затухание градиента" controls={
      <div className="sim-controls-col">
        <Toggle value={a} onChange={(v) => setA(v as Act)} options={[{ value: 'sigmoid', label: 'sigmoid' }, { value: 'tanh', label: 'tanh' }, { value: 'relu', label: 'ReLU' }, { value: 'leaky', label: 'Leaky ReLU' }]} />
        <Slider label="точка z" value={z} min={-5} max={5} step={0.1} onChange={setZ} />
        <Slider label="глубина сети (скрытых слоёв по 16 нейронов)" value={depth} min={2} max={20} step={1} onChange={setDepth} />
        <div className="muted small">
          Слева: функция (синяя) и производная (жёлтая). У сигмоиды производная не выше 0,25 и почти ноль при |z| &gt; 4 — насыщение.
          Справа: средняя норма градиента весов каждого слоя (log₁₀) в случайно инициализированной сети (Xavier для sigmoid/tanh, He для ReLU).
          У сигмоиды градиент первых слоёв на порядки меньше, чем у последних, — они почти не учатся. У tanh и ReLU (с правильной инициализацией) затухание слабое — в пределах порядка.
        </div>
      </div>
    } readouts={<>
      <Readout label={`${a}(${fmt(z, 2)})`} value={fmt(act(a, z), 3)} />
      <Readout label="производная" value={fmt(actDeriv(a, z), 3)} />
      {norms.map((n) => <Readout key={n.name} label={`${n.name}: слой 1 / последний`} value={`10^${fmt(n.log[0] - n.log[n.log.length - 1], 2)}`} />)}
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">функция и производная</div>
          <Plot2D view={{ xmin: -5, xmax: 5, ymin: -1.3, ymax: 2.2 }} W={300} H={280} label={`Активация ${a} и её производная`} ticks>
            <FnPlot f={(v) => act(a, v)} color="accent" />
            <FnPlot f={(v) => actDeriv(a, v)} color="yellow" width={2} />
            <Dot p={[z, act(a, z)]} r={5} color="accent" />
            <Dot p={[z, actDeriv(a, z)]} r={5} color="yellow" />
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">log₁₀ нормы градиента по слоям: <span className="text-red">sigmoid</span>, <span className="text-yellow">tanh</span>, <span className="text-green">ReLU</span></div>
          <Plot2D view={{ xmin: 0.5, xmax: depth + 1.5, ymin: lo - 0.5, ymax: hi + 0.5 }} W={300} H={280} label="Норма градиента по слоям" ticks xLabel="слой" yLabel="log₁₀">
            {norms.map((n) => <Polyline key={n.name} pts={n.log.map((v, l) => [l + 1, v])} color={colors[n.name]} width={2.2} />)}
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
