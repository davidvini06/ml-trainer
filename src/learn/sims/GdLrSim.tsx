import { useEffect, useState } from 'react';
import { quadRegime } from '../ml/linreg';
import { Readout, Slider, fmt } from './controls';
import { Arrow2D, Dot, FnPlot, Plot2D, SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

const A = 1; // f(w) = a·w²
const W0 = 2.6;
const MAX_STEPS = 25;

const REGIME_TEXT = {
  monotone: ['green', 'плавно сходится'],
  oscillating: ['yellow', 'сходится, перепрыгивая минимум'],
  cycle: ['violet', 'вечные качели'],
  diverge: ['red', 'расходится'],
} as const;

/** Ползунок learning rate на параболе: все четыре режима градиентного спуска. */
export default function GdLrSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [lr, setLr] = useState(0.15);
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  useEffect(() => { setShown(0); }, [lr]);
  useTicker(playing, visible, 450, () => setShown((s) => (s >= MAX_STEPS ? 0 : s + 1)));
  const path: number[] = [W0];
  for (let t = 0; t < MAX_STEPS; t++) path.push(path[t] - lr * 2 * A * path[t]);
  const regime = quadRegime(A, lr);
  const [color, text] = REGIME_TEXT[regime];
  const q = 1 - 2 * A * lr;
  const f = (w: number) => A * w * w;
  const vis = path.slice(0, shown + 1);
  return (
    <SimFigure title="Learning rate: сходимость, качели, разлёт" controls={
      <div className="sim-controls-col" ref={ref}>
        <Slider label="learning rate η" value={lr} min={0.01} max={1.15} step={0.01} onChange={setLr} />
        <div className="preset-row">
          {[0.05, 0.25, 0.5, 0.8, 1, 1.05].map((v) => <button key={v} type="button" className="chip" onClick={() => setLr(v)}>{String(v).replace('.', ',')}</button>)}
        </div>
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => setShown((s) => Math.min(MAX_STEPS, s + 1))}>шаг →</button>
          <button type="button" className="btn small-btn" onClick={() => setShown(0)}>↺</button>
        </div>
        <div className={`regime ${color}-text`}>{text}</div>
        <div className="muted small">f(w) = w², f′(w) = 2w. Шаг: w ← (1 − 2η)·w. Границы: η = 0,5 — минимум за один шаг, η = 1 — качели, η &gt; 1 — разлёт.</div>
      </div>
    } readouts={<>
      <Readout label="множитель q = 1 − 2η" value={fmt(q, 3)} />
      <Readout label={`шаг ${shown}: w`} value={fmt(path[shown], 4)} />
      <Readout label="f(w)" value={fmt(f(path[shown]), 4)} />
    </>}>
      <Plot2D view={{ xmin: -4, xmax: 4, ymin: -0.6, ymax: 10 }} W={560} H={360} label="Парабола и шаги градиентного спуска" ticks xLabel="w" yLabel="f(w)">
        <FnPlot f={f} color="violet" />
        {vis.slice(1).map((w, i) => {
          const a = vis[i];
          const inView = Math.abs(a) < 4.5 && Math.abs(w) < 4.5;
          return inView ? <Arrow2D key={i} from={[a, Math.min(f(a), 9.8)]} to={[w, Math.min(f(w), 9.8)]} color="yellow" width={1.8} /> : null;
        })}
        {vis.map((w, i) => (Math.abs(w) < 4.5 ? <Dot key={i} p={[w, Math.min(f(w), 9.8)]} r={i === shown ? 7 : 4} color={i === shown ? 'yellow' : 'accent'} /> : null))}
      </Plot2D>
    </SimFigure>
  );
}
