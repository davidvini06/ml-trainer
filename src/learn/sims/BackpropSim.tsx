import { useState } from 'react';
import { neuronGraph } from '../ml/nn';
import { Readout, Slider, fmt } from './controls';
import { SimFigure, Stepper } from './common2d';

const POS: Record<string, [number, number]> = {
  x1: [45, 35], w1: [45, 100], x2: [45, 170], w2: [45, 235], b: [45, 300], y: [450, 300],
  m1: [175, 68], m2: [175, 202], z: [305, 168], a: [420, 168], d: [535, 230], L: [635, 230],
};
const FWD = ['m1', 'm2', 'z', 'a', 'd', 'L'];
const BWD = ['L', 'd', 'a', 'z', 'm1', 'leaves'];
const LEAVES = ['x1', 'w1', 'x2', 'w2', 'b', 'y'];
const LABELS = [
  'Исходное состояние: известны только входы, веса и y.',
  'Прямой проход: w₁·x₁', 'Прямой проход: w₂·x₂', 'z = w₁x₁ + w₂x₂ + b', 'a = σ(z)', 'a − y', 'L = (a − y)²',
  'Назад: ∂L/∂L = 1', '∂L/∂(a − y) = 2(a − y)', '∂L/∂a = ∂L/∂(a − y)·1', '∂L/∂z = ∂L/∂a · σ(z)(1 − σ(z))',
  'Сложение раздаёт градиент всем входам без изменений', 'Умножение: ∂L/∂w = ∂L/∂(w·x) · x, ∂L/∂x = … · w',
];

/** Граф вычислений одного нейрона: значения текут вперёд, производные — назад (цепное правило). */
export default function BackpropSim() {
  const [x1, setX1] = useState(1.5);
  const [x2, setX2] = useState(-0.5);
  const [w1, setW1] = useState(0.8);
  const [w2, setW2] = useState(-1.2);
  const [b, setB] = useState(0.1);
  const [y, setY] = useState(0);
  const [step, setStep] = useState(12);
  const nodes = neuronGraph(x1, x2, w1, w2, b, y);
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const valueShown = (id: string) => LEAVES.includes(id) || FWD.indexOf(id) < step;
  const gradShown = (id: string) => {
    const k = step - 7;
    if (k < 0) return false;
    if (id === 'b') return k >= 4;
    if (LEAVES.includes(id)) return k >= 5;
    const i = BWD.indexOf(id === 'm2' ? 'm1' : id);
    return i >= 0 && i <= k;
  };
  const gd = () => { const g = (id: string) => byId[id].grad; setW1((v) => +(v - 0.5 * g('w1')).toFixed(3)); setW2((v) => +(v - 0.5 * g('w2')).toFixed(3)); setB((v) => +(v - 0.5 * g('b')).toFixed(3)); };
  return (
    <SimFigure title="Backprop на графе одного нейрона" controls={
      <div className="sim-controls-col">
        <Stepper step={step} count={13} onStep={setStep} labels={LABELS} />
        <div className="quad-sliders">
          <Slider label="x₁" value={x1} min={-2} max={2} step={0.1} onChange={setX1} />
          <Slider label="x₂" value={x2} min={-2} max={2} step={0.1} onChange={setX2} />
          <Slider label="w₁" value={w1} min={-2} max={2} step={0.05} onChange={setW1} />
          <Slider label="w₂" value={w2} min={-2} max={2} step={0.05} onChange={setW2} />
          <Slider label="b" value={b} min={-2} max={2} step={0.05} onChange={setB} />
          <Slider label="y" value={y} min={0} max={1} step={1} onChange={setY} />
        </div>
        <button type="button" className="btn small-btn" onClick={gd}>шаг градиентного спуска по w₁, w₂, b (η = 0,5)</button>
        <div className="muted small">
          Синие числа — значения (прямой проход), жёлтые — ∂L/∂узел (обратный). Каждый узел умножает пришедший сверху градиент на свою локальную производную.
          Сделай несколько шагов спуска: L падает, a приближается к y.
        </div>
      </div>
    } readouts={<>
      <Readout label="L" value={fmt(byId.L.value, 4)} />
      <Readout label="∂L/∂w₁" value={fmt(byId.w1.grad, 3)} />
      <Readout label="∂L/∂w₂" value={fmt(byId.w2.grad, 3)} />
      <Readout label="∂L/∂b" value={fmt(byId.b.grad, 3)} />
    </>}>
      <svg className="plot2d" viewBox="0 0 690 360" role="img" aria-label="Граф вычислений нейрона">
        {nodes.flatMap((n) => n.inputs.map((src) => {
          const [ax, ay] = POS[src];
          const [bx, by] = POS[n.id];
          return <line key={`${src}-${n.id}`} x1={ax + 28} y1={ay} x2={bx - 28} y2={by} className={gradShown(n.id) && gradShown(src) ? 'stroke-yellow' : 'stroke-muted'} strokeWidth={1.6} opacity={0.7} />;
        }))}
        {nodes.map((n) => {
          const [cx, cy] = POS[n.id];
          const op = !LEAVES.includes(n.id);
          return (
            <g key={n.id}>
              <rect x={cx - 30} y={cy - 24} width={60} height={48} rx={op ? 22 : 8} className={op ? 'fill-violet' : 'fill-accent'} fillOpacity={0.16} stroke="#8c97ad" strokeOpacity={0.5} />
              <text x={cx} y={cy - 4} textAnchor="middle" fill="#e6eaf2" style={{ font: '600 17px system-ui, sans-serif' }}>{n.label}</text>
              {valueShown(n.id) && <text x={cx} y={cy + 13} textAnchor="middle" className="fill-accent" style={{ font: '600 14px system-ui, sans-serif' }}>{fmt(n.value, 3)}</text>}
              {gradShown(n.id) && <text x={cx} y={cy + 42} textAnchor="middle" className="fill-yellow" style={{ font: '600 14px system-ui, sans-serif' }}>∂ {fmt(n.grad, 3)}</text>}
            </g>
          );
        })}
      </svg>
    </SimFigure>
  );
}
