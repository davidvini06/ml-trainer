import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { assign, inertia, kmeans, kmeansPlusPlus, updateCenters } from '../ml/classic';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

export const CLUSTER_COLORS = ['accent', 'green', 'violet', 'yellow', 'red', 'muted'];
const CENTERS = [[-2.2, 1.6], [2, 2], [0.3, -1.8], [2.8, -0.6]];
const DATA = (() => {
  const rng = new Rng(17);
  const X: number[][] = [];
  CENTERS.forEach((c, j) => { for (let i = 0; i < 30 + 8 * j; i++) X.push([c[0] + 0.75 * gaussian(rng), c[1] + 0.75 * gaussian(rng)]); });
  return X;
})();

type Phase = 'assign' | 'update';

/** k-means по шагам: назначение → пересчёт центров; следы центров, инерция и «локоть». */
export default function KMeansSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [k, setK] = useState(4);
  const [init, setInit] = useState<'random' | 'pp'>('random');
  const [seed, setSeed] = useState(3);
  const [playing, setPlaying] = useState(!reduced);
  const start = useMemo(() => {
    const rng = new Rng(seed * 31 + k);
    if (init === 'pp') return kmeansPlusPlus(DATA, k, rng);
    // «плохой» случайный старт: k случайных точек данных
    return Array.from({ length: k }, () => [...DATA[Math.floor(rng.next() * DATA.length)]]);
  }, [k, init, seed]);
  const [state, setState] = useState<{ centers: number[][]; labels: number[] | null; trail: number[][][]; phase: Phase; it: number; done: boolean }>(
    () => ({ centers: start, labels: null, trail: start.map((c) => [c]), phase: 'assign', it: 0, done: false }));
  const [startKey, setStartKey] = useState(start);
  if (startKey !== start) { setStartKey(start); setState({ centers: start, labels: null, trail: start.map((c) => [c]), phase: 'assign', it: 0, done: false }); }

  const step = () => setState((s) => {
    if (s.done) return { centers: start, labels: null, trail: start.map((c) => [c]), phase: 'assign', it: 0, done: false };
    if (s.phase === 'assign') {
      const labels = assign(DATA, s.centers);
      const same = s.labels !== null && labels.every((l, i) => l === s.labels![i]);
      return { ...s, labels, phase: 'update', done: same };
    }
    const centers = updateCenters(DATA, s.labels!, s.centers);
    return { ...s, centers, trail: s.trail.map((t, j) => [...t, centers[j]]), phase: 'assign', it: s.it + 1 };
  });
  useTicker(playing, visible, state.done ? 2200 : 700, step);
  const elbow = useMemo(() => Array.from({ length: 8 }, (_, i) => {
    const kk = i + 1;
    let best = Infinity;
    for (let r = 0; r < 5; r++) best = Math.min(best, kmeans(DATA, kmeansPlusPlus(DATA, kk, new Rng(100 + r))).inertia);
    return best;
  }), []);
  const J = state.labels ? inertia(DATA, state.labels, state.centers) : NaN;
  return (
    <SimFigure title="k-means по шагам" controls={
      <div className="sim-controls-col" ref={ref}>
        <Slider label="кластеров k" value={k} min={2} max={6} step={1} onChange={setK} />
        <Toggle value={init} onChange={(v) => setInit(v as 'random' | 'pp')} options={[{ value: 'random', label: 'случайный старт' }, { value: 'pp', label: 'k-means++' }]} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={step}>шаг →</button>
          <button type="button" className="btn small-btn" onClick={() => setSeed((s) => s + 1)}>новый старт</button>
        </div>
        <div className="muted small">
          Чередуются два шага: <b>назначение</b> (точка красится в цвет ближайшего центра) и <b>пересчёт</b> (крестик-центр переезжает в среднее своих точек, линия — его путь).
          Инерция не растёт ни на одном шаге. Попробуй несколько случайных стартов: иногда два центра делят одно облако, а два облака достаются одному центру — это локальный минимум.
          k-means++ разносит стартовые центры и ошибается реже. Справа — «локоть»: инерция падает с ростом k всегда, но излом виден на настоящем числе облаков (4).
        </div>
      </div>
    } readouts={<>
      <Readout label="итерация" value={state.it} />
      <Readout label="следующий шаг" value={state.done ? 'сошлось ✓' : state.phase === 'assign' ? 'назначение' : 'пересчёт центров'} />
      <Readout label="инерция" value={fmt(J, 4)} />
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">данные и центры</div>
          <Plot2D view={{ xmin: -4.5, xmax: 5, ymin: -4, ymax: 4 }} W={340} H={290} label="k-means: точки, центры и их пути" grid={false}>
            {DATA.map((p, i) => <Dot key={i} p={p} r={3.5} color={state.labels ? CLUSTER_COLORS[state.labels[i] % 6] : 'muted'} />)}
            {state.trail.map((t, j) => <Polyline key={j} pts={t} color={CLUSTER_COLORS[j % 6]} width={2} />)}
            {state.centers.map((c, j) => <g key={`c${j}`}><Dot p={c} r={9} color="muted" /><Dot p={c} r={6.5} color={CLUSTER_COLORS[j % 6]} /></g>)}
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">«локоть»: лучшая инерция от k</div>
          <Plot2D view={{ xmin: 0.5, xmax: 8.5, ymin: 0, ymax: elbow[0] * 1.05 }} W={260} H={290} label="Инерция в зависимости от числа кластеров" ticks xLabel="k" yLabel="инерция">
            <Polyline pts={elbow.map((v, i) => [i + 1, v])} color="accent" width={2} />
            {elbow.map((v, i) => <Dot key={i} p={[i + 1, v]} r={i + 1 === k ? 6 : 3.5} color={i + 1 === k ? 'yellow' : 'accent'} />)}
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
