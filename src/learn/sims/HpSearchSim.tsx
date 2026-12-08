import { useMemo, useState } from 'react';
import { gridSearch, landscape, randomSearch, sequentialSearch, type Trial } from '../ml/validation';
import { Readout, Slider, fmt } from './controls';
import { Dot, Plot2D, SimFigure, usePlot } from './common2d';

const CELLS = 24;
const HEAT = (() => {
  const out: { x: number; y: number; s: number }[] = [];
  for (let i = 0; i < CELLS; i++) for (let j = 0; j < CELLS; j++) out.push({ x: i / CELLS, y: j / CELLS, s: landscape((i + 0.5) / CELLS, (j + 0.5) / CELLS) });
  return out;
})();
const SMIN = Math.min(...HEAT.map((h) => h.s));
const SMAX = Math.max(...HEAT.map((h) => h.s));

function Heat() {
  const { sx, sy } = usePlot();
  const w = sx(1 / CELLS) - sx(0) + 0.5;
  const h = sy(0) - sy(1 / CELLS) + 0.5;
  return <g>{HEAT.map((c, k) => (
    <rect key={k} x={sx(c.x)} y={sy(c.y + 1 / CELLS)} width={w} height={h} className="fill-accent" opacity={0.04 + 0.6 * ((c.s - SMIN) / (SMAX - SMIN)) ** 2} />
  ))}</g>;
}

function Panel({ title, trials }: { title: string; trials: Trial[] }) {
  const best = trials.reduce((b, t) => (t.score > b.score ? t : b), trials[0]);
  return (
    <div>
      <div className="plot-caption">{title}</div>
      <Plot2D view={{ xmin: 0, xmax: 1, ymin: 0, ymax: 1 }} W={210} H={210} label={`${title}: ${trials.length} испытаний`} grid={false}>
        <Heat />
        {trials.map((t, i) => <Dot key={i} p={[t.a, t.b]} r={3} color={i >= trials.length - 1 ? 'red' : 'yellow'} />)}
        <Dot p={[best.a, best.b]} r={6} color="green" />
      </Plot2D>
    </div>
  );
}

/** Сетка, случайный поиск и последовательный поиск в духе TPE на синтетической «карте качества». */
export default function HpSearchSim() {
  const [budget, setBudget] = useState(16);
  const [seed, setSeed] = useState(1);
  const runs = useMemo(() => [
    { title: 'сетка', trials: gridSearch(budget) },
    { title: 'случайный поиск', trials: randomSearch(budget, seed) },
    { title: 'последовательный (идея TPE)', trials: sequentialSearch(budget, seed + 500) },
  ], [budget, seed]);
  // средний лучший результат по 40 запускам — чтобы сравнение не зависело от одного сида
  const avg = useMemo(() => {
    const R = 40;
    const m = (ts: Trial[]) => Math.max(...ts.map((t) => t.score));
    let r = 0;
    let s = 0;
    for (let i = 0; i < R; i++) { r += m(randomSearch(budget, 100 + i)) / R; s += m(sequentialSearch(budget, 700 + i)) / R; }
    return { grid: m(gridSearch(budget)), r, s };
  }, [budget]);
  return (
    <SimFigure title="Поиск гиперпараметров: сетка, случайный, последовательный" controls={
      <div className="sim-controls-col">
        <Slider label="бюджет (испытаний)" value={budget} min={4} max={64} step={1} onChange={setBudget} />
        <button type="button" className="btn small-btn" onClick={() => setSeed((s) => s + 1)}>новый запуск</button>
        <div className="muted small">
          Фон — синтетическая «карта качества» по двум гиперпараметрам (ярче — лучше): узкий высокий пик и широкий холм пониже. Это не реальная модель.
          Сетка берёт ⌊√бюджет⌋² точек и легко проскакивает узкий пик; случайный поиск пробует больше разных значений каждой оси;
          последовательный сначала делает несколько случайных проб, а потом чаще пробует рядом с лучшими. Зелёная точка — лучшая найденная,
          красная — последнее испытание. Правая панель — <b>упрощённая иллюстрация идеи TPE, не реализация Optuna</b>.
        </div>
      </div>
    } readouts={<>
      <Readout label="максимум карты" value={fmt(SMAX, 3)} />
      {runs.map((r) => <Readout key={r.title} label={`${r.title}: лучшее`} value={fmt(Math.max(...r.trials.map((t) => t.score)), 3)} />)}
      <Readout label="в среднем по 40 запускам: случайный / последовательный" value={`${fmt(avg.r, 3)} / ${fmt(avg.s, 3)}`} />
    </>}>
      <div className="hp-grid">
        {runs.map((r) => <Panel key={r.title} title={r.title} trials={r.trials} />)}
      </div>
    </SimFigure>
  );
}
