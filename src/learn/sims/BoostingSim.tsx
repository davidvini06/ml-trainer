import { useMemo, useState } from 'react';
import { noisy1d } from '../ml/datasets';
import { fitBoosting, stagedPredict, treeValue } from '../ml/trees';
import { Readout, Slider, fmt } from './controls';
import { Dot, FnPlot, Plot2D, Polyline, SimFigure, usePlot } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

const f = (x: number) => Math.sin(x) + 0.2 * x;
const MAX_T = 150;
const GRID = Array.from({ length: 401 }, (_, i) => (10 * i) / 400);

const mse = (a: number[], b: number[]) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length;

function Segments({ x, a, b }: { x: number[]; a: number[]; b: number[] }) {
  const { sx, sy } = usePlot();
  return <g>{x.map((xi, i) => <line key={i} x1={sx(xi)} x2={sx(xi)} y1={sy(a[i])} y2={sy(b[i])} className="stroke-red" strokeWidth={1.3} opacity={0.65} />)}</g>;
}

/** Градиентный бустинг в 1D шаг за шагом: остатки → дерево на остатках → сумма; кривые train/val. */
export default function BoostingSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [lr, setLr] = useState(0.3);
  const [depth, setDepth] = useState(1);
  const [m, setM] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  const train = useMemo(() => noisy1d(12, 50, f, 0.35, 0, 10), []);
  const val = useMemo(() => noisy1d(57, 150, f, 0.35, 0, 10), []);
  const model = useMemo(() => fitBoosting(train.x.map((v) => [v]), train.y, MAX_T, lr, depth), [train, lr, depth]);
  const stTrain = useMemo(() => stagedPredict(model, train.x.map((v) => [v])), [model, train]);
  const stVal = useMemo(() => stagedPredict(model, val.x.map((v) => [v])), [model, val]);
  const stGrid = useMemo(() => stagedPredict(model, GRID.map((v) => [v])), [model]);
  const lossTr = useMemo(() => stTrain.map((p) => mse(train.y, p)), [stTrain, train]);
  const lossVa = useMemo(() => stVal.map((p) => mse(val.y, p)), [stVal, val]);
  useTicker(playing && m < MAX_T, visible, m < 10 ? 700 : 120, () => setM((v) => Math.min(MAX_T, v + 1)));
  const prev = stTrain[Math.max(0, m - 1)];
  const resid = train.y.map((v, i) => v - prev[i]);
  const tree = m > 0 ? model.trees[m - 1] : null;
  const best = lossVa.reduce((b, v, i) => (v < lossVa[b] ? i : b), 0);
  const maxLoss = Math.max(lossTr[0], lossVa[0]) * 1.05;
  return (
    <SimFigure title="Градиентный бустинг: дерево за деревом" controls={
      <div className="sim-controls-col" ref={ref}>
        <Slider label="learning rate η" value={lr} min={0.05} max={1} step={0.05} onChange={(v) => { setLr(v); setM(0); }} />
        <Slider label="глубина деревьев" value={depth} min={1} max={4} step={1} onChange={(v) => { setDepth(v); setM(0); }} />
        <Slider label="деревьев m" value={m} min={0} max={MAX_T} step={1} onChange={(v) => { setM(v); setPlaying(false); }} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => setM((v) => Math.min(MAX_T, v + 1))}>+1 дерево</button>
          <button type="button" className="btn small-btn" onClick={() => setM(0)}>↺</button>
        </div>
        <div className="plot-caption">MSE: train (зелёная), val (жёлтая)</div>
        <Plot2D view={{ xmin: 0, xmax: MAX_T, ymin: 0, ymax: maxLoss }} W={260} H={140} label="Train и val MSE от числа деревьев" ticks>
          <Polyline pts={lossTr.map((v, i) => [i, v])} color="green" width={2} />
          <Polyline pts={lossVa.map((v, i) => [i, v])} color="yellow" width={2} />
          <Polyline pts={[[m, 0], [m, maxLoss]]} color="muted" width={1} dashed />
        </Plot2D>
        <div className="muted small">Минимум val — на {best}-м дереве. Дальше train падает, а val растёт: бустинг подгоняет шум. Больше η — быстрее и раньше начинается переобучение.</div>
      </div>
    } readouts={<>
      <Readout label="train MSE" value={fmt(lossTr[m], 3)} />
      <Readout label="val MSE" value={fmt(lossVa[m], 3)} />
      <Readout label="F₀ = ȳ" value={fmt(model.init, 3)} />
    </>}>
      <div className="plot-caption">Модель F_m (жёлтая) и данные; пунктир — истинная функция</div>
      <Plot2D view={{ xmin: 0, xmax: 10, ymin: -1.5, ymax: 3.6 }} W={560} H={260} label="Предсказание бустинга" ticks xLabel="x" yLabel="y">
        <FnPlot f={f} color="muted" width={1.3} dashed />
        <Segments x={train.x} a={train.y} b={stTrain[m]} />
        {train.x.map((x, i) => <Dot key={i} p={[x, train.y[i]]} r={3.5} color="violet" />)}
        <Polyline pts={GRID.map((x, i) => [x, stGrid[m][i]])} color="yellow" width={2.5} />
      </Plot2D>
      <div className="plot-caption" style={{ marginTop: 6 }}>Остатки перед шагом m (точки) и дерево h_m, обученное на них (синяя ступенька)</div>
      <Plot2D view={{ xmin: 0, xmax: 10, ymin: -2, ymax: 2 }} W={560} H={150} label="Остатки и очередное дерево" ticks xLabel="x" yLabel="r">
        {train.x.map((x, i) => <Dot key={i} p={[x, resid[i]]} r={3} color="red" />)}
        {tree && <Polyline pts={GRID.map((x) => [x, treeValue(tree, [x])[0]])} color="accent" width={2.5} />}
      </Plot2D>
    </SimFigure>
  );
}
