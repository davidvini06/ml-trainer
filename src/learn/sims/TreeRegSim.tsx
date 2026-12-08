import { useMemo, useState } from 'react';
import { noisy1d } from '../ml/datasets';
import { fitTree, predictTreeReg, treeLeaves } from '../ml/trees';
import { Readout, Slider, fmt } from './controls';
import { Dot, FnPlot, Plot2D, Polyline, SimFigure } from './common2d';

const f = (x: number) => Math.sin(x) + 0.15 * x;

/** Регрессионное дерево — ступенчатая функция; глубина = число ступенек. */
export default function TreeRegSim() {
  const [depth, setDepth] = useState(2);
  const data = useMemo(() => noisy1d(4, 60, f, 0.3, 0, 10), []);
  const X = useMemo(() => data.x.map((v) => [v]), [data]);
  const t = useMemo(() => fitTree(X, data.y, { criterion: 'mse', maxDepth: depth }), [X, data, depth]);
  const grid = Array.from({ length: 601 }, (_, i) => -1 + (12 * i) / 600);
  const pred = predictTreeReg(t, grid.map((v) => [v]));
  const trainPred = predictTreeReg(t, X);
  const mse = data.y.reduce((s, v, i) => s + (v - trainPred[i]) ** 2, 0) / data.y.length;
  const truthMse = data.x.reduce((s, x, i) => s + (data.y[i] - f(x)) ** 2, 0) / data.y.length;
  return (
    <SimFigure title="Регрессионное дерево — ступенька" controls={
      <div className="sim-controls-col">
        <Slider label="max_depth" value={depth} min={1} max={9} step={1} onChange={setDepth} />
        <div className="muted small">
          Каждый лист предсказывает среднее своих точек, поэтому модель — кусочно-постоянная. Глубина d даёт до 2^d ступенек.
          Пунктир — истинная функция. Обрати внимание на края: за пределами данных (x &lt; 0 и x &gt; 10) дерево держит значение крайнего листа — экстраполировать оно не умеет.
        </div>
      </div>
    } readouts={<>
      <Readout label="листьев" value={treeLeaves(t)} />
      <Readout label="train MSE" value={fmt(mse, 3)} />
      <Readout label="MSE истинной функции (шум)" value={fmt(truthMse, 3)} />
    </>}>
      <Plot2D view={{ xmin: -1, xmax: 11, ymin: -1.5, ymax: 3.2 }} W={560} H={360} label="Точки и ступенчатое предсказание дерева" ticks xLabel="x" yLabel="y">
        <FnPlot f={f} color="muted" width={1.5} dashed />
        {data.x.map((x, i) => <Dot key={i} p={[x, data.y[i]]} r={3.5} color="violet" />)}
        <Polyline pts={grid.map((x, i) => [x, pred[i]])} color="yellow" width={2.5} />
      </Plot2D>
    </SimFigure>
  );
}
