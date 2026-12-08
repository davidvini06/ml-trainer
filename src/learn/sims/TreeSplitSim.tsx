import { useMemo, useState } from 'react';
import { blobs2 } from '../ml/datasets';
import { fitTree, scanFeature, type TreeNode } from '../ml/trees';
import { Readout, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure, Stepper, usePlot } from './common2d';

const VIEW = { xmin: -3.5, xmax: 3.5, ymin: -3, ymax: 3 };
type Box = [number, number, number, number];

interface Node {
  tree: TreeNode;
  box: Box;
  idx: number[];
  children?: [Node, Node];
}

/** Дерево → узлы с прямоугольниками и индексами точек; внутренние узлы в порядке обхода в ширину. */
function layout(t: TreeNode, X: number[][]) {
  const root: Node = { tree: t, box: [VIEW.xmin, VIEW.xmax, VIEW.ymin, VIEW.ymax], idx: X.map((_, i) => i) };
  const order: Node[] = [];
  const queue = [root];
  while (queue.length) {
    const n = queue.shift()!;
    if (n.tree.leaf) continue;
    const { feature: f, threshold: th } = n.tree;
    const [x0, x1, y0, y1] = n.box;
    const lb: Box = f === 0 ? [x0, th, y0, y1] : [x0, x1, y0, th];
    const rb: Box = f === 0 ? [th, x1, y0, y1] : [x0, x1, th, y1];
    n.children = [
      { tree: n.tree.left, box: lb, idx: n.idx.filter((i) => X[i][f] <= th) },
      { tree: n.tree.right, box: rb, idx: n.idx.filter((i) => X[i][f] > th) },
    ];
    order.push(n);
    queue.push(...n.children);
  }
  return { root, order };
}

function BoxRect({ box, y, idx, highlight }: { box: Box; y: number[]; idx: number[]; highlight?: boolean }) {
  const { sx, sy } = usePlot();
  const p1 = idx.length ? idx.filter((i) => y[i] === 1).length / idx.length : 0.5;
  const [x0, x1, y0, y1] = box;
  return (
    <rect x={sx(x0)} y={sy(y1)} width={sx(x1) - sx(x0)} height={sy(y0) - sy(y1)}
      fill={p1 >= 0.5 ? '#3ecf8e' : '#ff6b6b'} fillOpacity={0.06 + Math.abs(p1 - 0.5) * 0.4}
      stroke={highlight ? '#f5b942' : '#8c97ad'} strokeOpacity={highlight ? 1 : 0.4} strokeWidth={highlight ? 3 : 1} />
  );
}

/** Пошаговое построение дерева: на каждом шаге — перебор порогов и график взвешенной impurity от порога. */
export default function TreeSplitSim() {
  const [crit, setCrit] = useState<'gini' | 'entropy'>('gini');
  const [step, setStep] = useState(0);
  const { X, y } = useMemo(() => blobs2(21, 30, [-0.9, -0.5], [0.9, 0.7], 1.0), []);
  const { order } = useMemo(() => layout(fitTree(X, y, { criterion: crit, maxDepth: 3 }), X), [X, y, crit]);
  const S = order.length;
  const k = Math.min(step, S);
  // листья частичного дерева: раскрываем первые k узлов
  const frontier: Node[] = [];
  const opened = new Set(order.slice(0, k));
  const walk = (n: Node) => { if (opened.has(n) && n.children) n.children.forEach(walk); else frontier.push(n); };
  if (order.length) walk(order[0]); else frontier.push({ tree: { leaf: true, value: [], n: 0, impurity: 0, depth: 0 }, box: [VIEW.xmin, VIEW.xmax, VIEW.ymin, VIEW.ymax], idx: X.map((_, i) => i) });
  const cur = k < S ? order[k] : null;
  const scans = cur ? [0, 1].map((f) => scanFeature(cur.idx.map((i) => X[i][f]), cur.idx.map((i) => y[i]), crit)) : [];
  const chosen = cur && !cur.tree.leaf ? cur.tree : null;
  const yMax = crit === 'gini' ? 0.55 : 1.05;
  return (
    <SimFigure title="Как дерево выбирает сплит" controls={
      <div className="sim-controls-col">
        <Toggle options={[{ value: 'gini', label: 'Gini' }, { value: 'entropy', label: 'энтропия' }]} value={crit} onChange={(v) => { setCrit(v as 'gini' | 'entropy'); setStep(0); }} />
        <Stepper step={k} count={S + 1} onStep={setStep} labels={Array.from({ length: S + 1 }, (_, i) => (i < S ? `сплит ${i + 1} из ${S}` : 'готово: глубина 3'))} />
        <div className="muted small">
          Жёлтая рамка — узел, который делим сейчас. Внизу — взвешенная impurity детей для каждого порога по x₁ (синяя) и x₂ (фиолетовая).
          Дерево берёт минимум (жёлтая точка) — жадно, без заглядывания вперёд. Цвет области — класс большинства, насыщенность — чистота.
        </div>
      </div>
    } readouts={<>
      <Readout label="объектов в узле" value={cur ? cur.idx.length : '—'} />
      <Readout label="impurity узла" value={cur ? fmt(cur.tree.impurity, 3) : '—'} />
      <Readout label="лучший сплит" value={chosen ? `x${chosen.feature === 0 ? '₁' : '₂'} ≤ ${fmt(chosen.threshold, 3)}` : '—'} />
      <Readout label="листьев сейчас" value={frontier.length} />
    </>}>
      <Plot2D view={VIEW} W={560} H={360} label="Разбиение плоскости деревом" ticks xLabel="x₁" yLabel="x₂">
        {frontier.map((n, i) => <BoxRect key={i} box={n.box} y={y} idx={n.idx} highlight={n === cur} />)}
        {X.map((p, i) => <Dot key={i} p={p} r={4} color={y[i] ? 'green' : 'red'} />)}
      </Plot2D>
      <div className="plot-caption" style={{ marginTop: 8 }}>Взвешенная impurity детей в зависимости от порога</div>
      <Plot2D view={{ xmin: VIEW.xmin, xmax: VIEW.xmax, ymin: 0, ymax: yMax }} W={560} H={150} label="Impurity от порога" ticks xLabel="порог t">
        {scans.map((s, f) => <Polyline key={f} pts={s.thresholds.map((t, j) => [t, s.childImpurity[j]])} color={f === 0 ? 'accent' : 'violet'} width={2} />)}
        {chosen && <Dot p={[chosen.threshold, scans[chosen.feature].childImpurity[scans[chosen.feature].thresholds.findIndex((t) => Math.abs(t - chosen.threshold) < 1e-12)] ?? 0]} r={6} color="yellow" />}
        {cur && <Polyline pts={[[VIEW.xmin, cur.tree.impurity], [VIEW.xmax, cur.tree.impurity]]} color="muted" width={1} dashed />}
      </Plot2D>
    </SimFigure>
  );
}
