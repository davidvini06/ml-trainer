import { useMemo, useState } from 'react';
import { moons } from '../ml/datasets';
import { fitTree, predictTreeClass, treeLeaves } from '../ml/trees';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';
import { LeafBoxes } from './treeViz';

const VIEW = { xmin: -1.6, xmax: 2.6, ymin: -1.2, ymax: 1.7 };
const MAX_D = 12;

const acc = (p: number[], y: number[]) => p.filter((v, i) => v === y[i]).length / y.length;

/** max_depth: прямоугольные области и разрыв train/val — переобучение дерева. */
export default function TreeDepthSim() {
  const [depth, setDepth] = useState(3);
  const [show, setShow] = useState('train');
  const train = useMemo(() => moons(5, 120, 0.3), []);
  const val = useMemo(() => moons(77, 200, 0.3), []);
  const curves = useMemo(() => Array.from({ length: MAX_D }, (_, i) => {
    const t = fitTree(train.X, train.y, { criterion: 'gini', maxDepth: i + 1 });
    return { t, tr: acc(predictTreeClass(t, train.X), train.y), va: acc(predictTreeClass(t, val.X), val.y) };
  }), [train, val]);
  const cur = curves[depth - 1];
  const pts = show === 'train' ? train : val;
  const bestD = curves.reduce((b, c, i) => (c.va > curves[b].va ? i : b), 0) + 1;
  return (
    <SimFigure title="Глубина дерева и переобучение" controls={
      <div className="sim-controls-col">
        <Slider label="max_depth" value={depth} min={1} max={MAX_D} step={1} onChange={setDepth} />
        <Toggle options={[{ value: 'train', label: 'точки train' }, { value: 'val', label: 'точки val' }]} value={show} onChange={setShow} />
        <div className="plot-caption">accuracy от глубины: train (зелёная), val (жёлтая)</div>
        <Plot2D view={{ xmin: 0.5, xmax: MAX_D + 0.5, ymin: 0.6, ymax: 1.02 }} W={260} H={150} label="Train и val accuracy от глубины" ticks>
          <Polyline pts={curves.map((c, i) => [i + 1, c.tr])} color="green" width={2} />
          <Polyline pts={curves.map((c, i) => [i + 1, c.va])} color="yellow" width={2} />
          <Polyline pts={[[depth, 0.6], [depth, 1.02]]} color="muted" width={1} dashed />
        </Plot2D>
        <div className="muted small">С ростом глубины train accuracy стремится к 1 — дерево вырезает «карманы» под отдельные шумные точки. На val лучше всего глубина {bestD}, дальше хуже.</div>
      </div>
    } readouts={<>
      <Readout label="train accuracy" value={fmt(cur.tr, 3)} />
      <Readout label="val accuracy" value={fmt(cur.va, 3)} />
      <Readout label="листьев" value={treeLeaves(cur.t)} />
    </>}>
      <Plot2D view={VIEW} W={560} H={400} label="Области листьев дерева" ticks xLabel="x₁" yLabel="x₂">
        <LeafBoxes tree={cur.t} view={VIEW} />
        {pts.X.map((p, i) => <Dot key={i} p={p} r={3.5} color={pts.y[i] ? 'green' : 'red'} />)}
      </Plot2D>
    </SimFigure>
  );
}
