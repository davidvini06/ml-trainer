import { useMemo, useState } from 'react';
import { moons } from '../ml/datasets';
import { fitForest, treeValue, type Forest } from '../ml/trees';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';
import { ProbaHeat } from './treeViz';

const VIEW = { xmin: -1.6, xmax: 2.6, ymin: -1.2, ymax: 1.7 };
const MAX_T = 60;

/** Среднее вероятностей первых k деревьев. */
function proba(f: Forest, k: number, x: number[]) {
  let s = 0;
  for (let b = 0; b < k; b++) s += treeValue(f.trees[b], x)[1];
  return s / k;
}

/** Случайный лес: деревья по одному добавляются к голосованию, граница сглаживается. */
export default function ForestSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [k, setK] = useState(1);
  const [mf, setMf] = useState('1');
  const [playing, setPlaying] = useState(!reduced);
  const train = useMemo(() => moons(5, 150, 0.32), []);
  const val = useMemo(() => moons(91, 300, 0.32), []);
  const forest = useMemo(() => fitForest(train.X, train.y, MAX_T, { criterion: 'gini', maxFeatures: Number(mf), seed: 7 }), [train, mf]);
  const bagSets = useMemo(() => forest.bags.map((b) => new Set(b)), [forest]);
  useTicker(playing && k < MAX_T, visible, 350, () => setK((v) => Math.min(MAX_T, v + 1)));
  const accOf = (X: number[][], y: number[], kk: number) => X.filter((x, i) => (proba(forest, kk, x) >= 0.5 ? 1 : 0) === y[i]).length / y.length;
  // OOB: для каждого объекта — только деревья (из первых k), которые его не видели
  let oobOk = 0;
  let oobN = 0;
  train.X.forEach((x, i) => {
    let s = 0;
    let c = 0;
    for (let b = 0; b < k; b++) if (!bagSets[b].has(i)) { s += treeValue(forest.trees[b], x)[1]; c++; }
    if (c) { oobN++; if ((s / c >= 0.5 ? 1 : 0) === train.y[i]) oobOk++; }
  });
  return (
    <SimFigure title="Случайный лес: голосование деревьев" controls={
      <div className="sim-controls-col" ref={ref}>
        <Slider label="деревьев в лесу" value={k} min={1} max={MAX_T} step={1} onChange={(v) => { setK(v); setPlaying(false); }} />
        <div className="panel-title">max_features (признаков на сплит)</div>
        <Toggle options={[{ value: '1', label: '1 — случайный лес' }, { value: '2', label: '2 — бэггинг' }]} value={mf} onChange={setMf} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => { setK(1); setPlaying(!reduced); }}>↺</button>
        </div>
        <div className="muted small">
          Каждое дерево глубокое (без ограничений) и обучено на своей бутстрэп-выборке. Одно дерево — рваные прямоугольники и «карманы» под шум.
          Усреднение вероятностей сглаживает границу, val accuracy растёт и выходит на плато — лишние деревья не вредят.
        </div>
      </div>
    } readouts={<>
      <Readout label="train accuracy" value={fmt(accOf(train.X, train.y, k), 3)} />
      <Readout label="val accuracy" value={fmt(accOf(val.X, val.y, k), 3)} />
      <Readout label="OOB accuracy" value={oobN ? `${fmt(oobOk / oobN, 3)} (по ${oobN} объектам)` : '—'} />
    </>}>
      <Plot2D view={VIEW} W={560} H={400} label="Вероятность класса 1 по лесу" ticks xLabel="x₁" yLabel="x₂">
        <ProbaHeat proba={(x, y) => proba(forest, k, [x, y])} />
        {train.X.map((p, i) => <Dot key={i} p={p} r={3.5} color={train.y[i] ? 'green' : 'red'} />)}
      </Plot2D>
    </SimFigure>
  );
}
