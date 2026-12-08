import { useMemo, useState } from 'react';
import { blobs2, moons } from '../ml/datasets';
import { linearKernel, rbfKernel, supportIndices, svmDecision, svmFit, svmWeights } from '../ml/classic';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, LineABC, Plot2D, SimFigure, usePlot } from './common2d';

type Mode = 'linear' | 'rbf';
const LIN_VIEW = { xmin: -4, xmax: 4, ymin: -3.2, ymax: 3.2 };
const RBF_VIEW = { xmin: -1.6, xmax: 2.6, ymin: -1.1, ymax: 1.6 };

/** Знак и уровни f(x) для ядерной SVM: заливка по классу, контуры f = 0 и f = ±1 — как изолинии на сетке. */
function DecisionField({ f }: { f: (x: number, y: number) => number }) {
  const { sx, sy, view } = usePlot();
  const nx = 70;
  const ny = 46;
  const dx = (view.xmax - view.xmin) / nx;
  const dy = (view.ymax - view.ymin) / ny;
  const val = Array.from({ length: nx }, (_, i) => Array.from({ length: ny }, (_, j) => f(view.xmin + (i + 0.5) * dx, view.ymin + (j + 0.5) * dy)));
  const cells = [];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = view.xmin + (i + 0.5) * dx;
    const y = view.ymin + (j + 0.5) * dy;
    const v = val[i][j];
    const band = Math.abs(v) < 1;
    cells.push(<rect key={`${i}-${j}`} x={sx(x - dx / 2)} y={sy(y + dy / 2)} width={sx(dx) - sx(0) + 0.6} height={sy(0) - sy(dy) + 0.6}
      fill={v >= 0 ? '#3ecf8e' : '#ff6b6b'} fillOpacity={band ? 0.05 : 0.16} />);
    // граница f = 0 — там, где знак меняется у соседней клетки
    const edge = (i + 1 < nx && (val[i + 1][j] >= 0) !== (v >= 0)) || (j + 1 < ny && (val[i][j + 1] >= 0) !== (v >= 0));
    if (edge) cells.push(<circle key={`b${i}-${j}`} cx={sx(x)} cy={sy(y)} r={1.6} fill="#e6eaf2" fillOpacity={0.9} />);
  }
  return <g>{cells}</g>;
}

/** SVM: полоса зазора, опорные векторы, ползунок C (жёсткий/мягкий зазор); RBF-ядро — одной картинкой. */
export default function SvmSim() {
  const [mode, setMode] = useState<Mode>('linear');
  const [logC, setLogC] = useState(0);
  const [gamma, setGamma] = useState(2);
  const [overlap, setOverlap] = useState(1.0);
  const C = 10 ** logC;
  const data = useMemo(() => {
    if (mode === 'rbf') return moons(2, 70, 0.18);
    const b = blobs2(6, 25, [-1.3, -0.9], [1.3, 0.9], overlap);
    return b;
  }, [mode, overlap]);
  const y = data.y.map((v) => (v ? 1 : -1));
  const model = useMemo(() => svmFit(data.X, y, C, mode === 'linear' ? linearKernel : rbfKernel(gamma), 1e-3), [data, C, gamma, mode]);
  const sv = supportIndices(model);
  const w = mode === 'linear' ? svmWeights(model) : null;
  const errors = data.X.filter((x, i) => y[i] * svmDecision(model, x) < 0).length;
  const inside = data.X.filter((x, i) => { const m = y[i] * svmDecision(model, x); return m >= 0 && m < 1 - 1e-6; }).length;
  return (
    <SimFigure title="SVM: максимальный зазор и опорные векторы" controls={
      <div className="sim-controls-col">
        <Toggle value={mode} onChange={(v) => setMode(v as Mode)} options={[{ value: 'linear', label: 'линейная' }, { value: 'rbf', label: 'RBF-ядро' }]} />
        <Slider label="C (лог-шкала)" value={logC} min={-2} max={3} step={0.1} onChange={setLogC} format={(v) => fmt(10 ** v, 3)} />
        {mode === 'linear'
          ? <Slider label="разброс облаков" value={overlap} min={0.4} max={1.6} step={0.05} onChange={setOverlap} />
          : <Slider label="γ ядра" value={gamma} min={0.2} max={20} step={0.1} onChange={setGamma} />}
        <div className="muted small">
          {mode === 'linear'
            ? 'Сплошная линия — граница f(x) = 0, пунктиры — края полосы f(x) = ±1. Обведённые точки — опорные векторы (α > 0): на краю, внутри полосы или на чужой стороне. Только они задают решение. Маленький C — широкая полоса, много нарушений; большой — полоса сужается, чтобы обойти каждую точку.'
            : 'Белая кривая — граница f(x) = 0, бледная зона — полоса |f| < 1. RBF-ядро сравнивает точки по близости: маленькое γ — плавная граница, большое — каждая точка «огораживается», как kNN с k = 1. Это иллюстрация kernel trick без вывода.'}
        </div>
      </div>
    } readouts={<>
      <Readout label="опорных векторов" value={`${sv.length} из ${data.X.length}`} />
      {w && <Readout label="ширина полосы 2/‖w‖" value={fmt(2 / Math.hypot(w[0], w[1]), 3)} />}
      <Readout label="внутри полосы / ошибки" value={`${inside} / ${errors}`} />
    </>}>
      <Plot2D view={mode === 'linear' ? LIN_VIEW : RBF_VIEW} W={560} H={360} label="Граница SVM, полоса зазора и опорные векторы">
        {w ? <>
          <LineABC a={w[0]} b={w[1]} c={-model.b} color="accent" />
          <LineABC a={w[0]} b={w[1]} c={1 - model.b} color="green" width={1.5} dashed />
          <LineABC a={w[0]} b={w[1]} c={-1 - model.b} color="red" width={1.5} dashed />
        </> : <DecisionField f={(a, b) => svmDecision(model, [a, b])} />}
        {sv.map((i) => <Dot key={`s${i}`} p={data.X[i]} r={8.5} color="yellow" />)}
        {data.X.map((p, i) => <Dot key={i} p={p} r={4.5} color={data.y[i] ? 'green' : 'red'} />)}
      </Plot2D>
    </SimFigure>
  );
}
