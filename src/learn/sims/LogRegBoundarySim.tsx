import { useMemo, useState } from 'react';
import { blobs2 } from '../ml/datasets';
import { boundaryY, logFit, logLossFromLogits, logits, predictProba } from '../ml/logreg';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure, usePlot } from './common2d';

const VIEW = { xmin: -4, xmax: 4, ymin: -3, ymax: 3 };

function Heat({ w, b }: { w: number[]; b: number }) {
  const { sx, sy } = usePlot();
  const cells = [];
  const nx = 40;
  const ny = 30;
  const dx = (VIEW.xmax - VIEW.xmin) / nx;
  const dy = (VIEW.ymax - VIEW.ymin) / ny;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = VIEW.xmin + (i + 0.5) * dx;
    const y = VIEW.ymin + (j + 0.5) * dy;
    const p = 1 / (1 + Math.exp(-(w[0] * x + w[1] * y + b)));
    cells.push(<rect key={`${i}-${j}`} x={sx(x - dx / 2)} y={sy(y + dy / 2)} width={sx(dx) - sx(0) + 0.5} height={sy(0) - sy(dy) + 0.5} fill={p > 0.5 ? '#3ecf8e' : '#ff6b6b'} fillOpacity={Math.abs(p - 0.5) * 0.5} />);
  }
  return <g>{cells}</g>;
}

/** Логистическая регрессия на 2D-облаке: вероятность фоном, граница при пороге t, клик добавляет точку. */
export default function LogRegBoundarySim() {
  const base = useMemo(() => blobs2(4, 30, [-1.2, -0.6], [1.1, 0.8], 1.0), []);
  const [extra, setExtra] = useState<{ x: number[]; y: number }[]>([]);
  const [epochs, setEpochs] = useState(300);
  const [t, setT] = useState(0.5);
  const [cls, setCls] = useState('1');
  const X = [...base.X, ...extra.map((e) => e.x)];
  const y = [...base.y, ...extra.map((e) => e.y)];
  const { model } = useMemo(() => logFit(X, y, 0.5, epochs), [X.length, epochs]); // eslint-disable-line react-hooks/exhaustive-deps
  const proba = predictProba(X, model);
  const acc = proba.filter((p, i) => (p >= t ? 1 : 0) === y[i]).length / y.length;
  const loss = logLossFromLogits(y, logits(X, model));
  const line = (tt: number) => [VIEW.xmin, VIEW.xmax].map((x) => [x, boundaryY(model, x, tt) ?? NaN]);
  return (
    <SimFigure title="Граница решений логистической регрессии" controls={
      <div className="sim-controls-col">
        <Slider label="эпох GD (η = 0,5)" value={epochs} min={0} max={1000} step={10} onChange={setEpochs} />
        <Slider label="порог t" value={t} min={0.05} max={0.95} step={0.01} onChange={setT} />
        <div className="panel-title">Клик по полю добавляет точку класса</div>
        <Toggle options={[{ value: '1', label: 'класс 1 (зелёный)' }, { value: '0', label: 'класс 0 (красный)' }]} value={cls} onChange={setCls} />
        <button type="button" className="btn small-btn" onClick={() => setExtra([])}>убрать добавленные</button>
        <div className="muted small">Сплошная линия — граница при выбранном пороге, пунктир — при 0,5. Порог сдвигает границу параллельно, обучение её поворачивает.</div>
      </div>
    } readouts={<>
      <Readout label="w" value={`(${fmt(model.w[0])}; ${fmt(model.w[1])})`} />
      <Readout label="b" value={fmt(model.b)} />
      <Readout label="log loss (train)" value={fmt(loss, 4)} />
      <Readout label={`accuracy при t = ${fmt(t)}`} value={`${fmt(acc * 100, 3)} %`} />
    </>}>
      <Plot2D view={VIEW} W={560} H={420} label="Облако точек и граница решений" ticks xLabel="x₁" yLabel="x₂"
        onPointerDown={([px, py]) => setExtra((e) => [...e, { x: [Math.round(px * 10) / 10, Math.round(py * 10) / 10], y: Number(cls) }])}>
        <Heat w={model.w} b={model.b} />
        <Polyline pts={line(0.5)} color="muted" width={1.5} dashed />
        <Polyline pts={line(t)} color="yellow" width={3} />
        {X.map((p, i) => <Dot key={i} p={p} r={i >= base.X.length ? 6 : 4.5} color={y[i] ? 'green' : 'red'} />)}
      </Plot2D>
    </SimFigure>
  );
}
