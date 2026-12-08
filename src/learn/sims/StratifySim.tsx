import { useEffect, useMemo, useRef, useState } from 'react';
import { Rng } from '../../lib/random';
import { splitMinorityInTest } from '../ml/metrics';
import { Readout, Slider, fmt } from './controls';
import { SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

const TEST_FRAC = 0.2;
const MAX_RUNS = 600;
const PER_TICK = 6;

function Histogram({ counts, expected, color, title }: { counts: number[]; expected: number; color: string; title: string }) {
  const max = Math.max(1, ...counts);
  return (
    <div className="hist">
      <div className="plot-caption">{title}</div>
      <div className="hist-bars" role="img" aria-label={title}>
        {counts.map((c, k) => (
          <div key={k} className="hist-col">
            <div className={`hist-bar ${color} ${k === expected ? 'expected' : ''}`} style={{ height: `${(c / max) * 100}%` }} title={`${k}: ${c}`} />
            <div className="hist-x">{k}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Много разбиений train/test: сколько редкого класса попадает в тест без стратификации и с ней. */
export default function StratifySim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [n, setN] = useState(200);
  const [pi, setPi] = useState(0.05);
  const [playing, setPlaying] = useState(!reduced);
  const [runs, setRuns] = useState<{ plain: number[]; strat: number[] }>({ plain: [], strat: [] });
  const rng = useRef(new Rng(5));
  const y = useMemo(() => {
    const pos = Math.max(1, Math.round(n * pi));
    return Array.from({ length: n }, (_, i) => (i < pos ? 1 : 0));
  }, [n, pi]);
  const pos = y.filter((v) => v === 1).length;
  const expected = Math.round(pos * TEST_FRAC);
  useEffect(() => { setRuns({ plain: [], strat: [] }); rng.current = new Rng(5); }, [y]);
  const addRuns = (k: number) => setRuns((r) => {
    if (r.plain.length >= MAX_RUNS) return r;
    const plain = [...r.plain];
    const strat = [...r.strat];
    for (let i = 0; i < k && plain.length < MAX_RUNS; i++) {
      plain.push(splitMinorityInTest(y, TEST_FRAC, rng.current, false));
      strat.push(splitMinorityInTest(y, TEST_FRAC, rng.current, true));
    }
    return { plain, strat };
  });
  useTicker(playing && runs.plain.length < MAX_RUNS, visible, 60, () => addRuns(PER_TICK));
  const maxK = Math.max(expected * 2 + 2, ...runs.plain, 4);
  const hist = (arr: number[]) => Array.from({ length: maxK + 1 }, (_, k) => arr.filter((v) => v === k).length);
  const zero = runs.plain.filter((v) => v === 0).length;
  const lo = runs.plain.length ? Math.min(...runs.plain) : NaN;
  const hi = runs.plain.length ? Math.max(...runs.plain) : NaN;
  return (
    <SimFigure title="train_test_split: со stratify и без" controls={
      <div className="sim-controls-col" ref={ref}>
        <Slider label="объектов n" value={n} min={60} max={1000} step={20} onChange={setN} />
        <Slider label="доля редкого класса" value={pi} min={0.01} max={0.3} step={0.01} onChange={setPi} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => addRuns(1)}>+1 разбиение</button>
          <button type="button" className="btn small-btn" onClick={() => { setRuns({ plain: [], strat: [] }); rng.current = new Rng(5); }}>↺</button>
        </div>
        <div className="muted small">
          Тест — 20%. Каждый прогон — новое случайное разбиение. Без stratify число редких объектов в тесте гуляет (гипергеометрическое распределение),
          со stratify оно всегда равно round(0,2·{pos}) = {expected}. Подсвечен «правильный» столбик.
        </div>
      </div>
    } readouts={<>
      <Readout label="редких в данных" value={`${pos} из ${n}`} />
      <Readout label="прогонов" value={runs.plain.length} />
      <Readout label="без stratify: от … до" value={runs.plain.length ? `${lo} … ${hi}` : '—'} />
      <Readout label="тестов без единого редкого" value={runs.plain.length ? `${fmt((zero / runs.plain.length) * 100, 3)} %` : '—'} />
    </>}>
      <div className="twin-plots">
        <Histogram counts={hist(runs.plain)} expected={expected} color="bad" title="без stratify: редких в тесте" />
        <Histogram counts={hist(runs.strat)} expected={expected} color="ok" title="stratify=y: редких в тесте" />
      </div>
    </SimFigure>
  );
}
