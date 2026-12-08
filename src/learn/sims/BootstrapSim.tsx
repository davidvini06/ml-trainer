import { useRef, useState } from 'react';
import { Rng } from '../../lib/random';
import { bootstrap, oobFraction, oobProbability } from '../ml/trees';
import { Readout, Slider, fmt } from './controls';
import { SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

/** Бутстрэп по шагам: n выборов с возвращением, повторы и объекты out-of-bag. */
export default function BootstrapSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [n, setN] = useState(20);
  const rng = useRef(new Rng(3));
  const [draws, setDraws] = useState<number[]>([]);
  const [playing, setPlaying] = useState(!reduced);
  const [history, setHistory] = useState<number[]>([]);
  const done = draws.length >= n;
  const restart = () => setDraws([]);
  useTicker(playing, visible, done ? 1400 : 220, () => {
    if (done) {
      setHistory((h) => [...h, oobFraction(draws, n)].slice(-2000));
      restart();
    } else setDraws((d) => [...d, Math.floor(rng.current.next() * n)]);
  });
  const counts = Array.from({ length: n }, (_, i) => draws.filter((d) => d === i).length);
  const many = () => {
    const fr = Array.from({ length: 1000 }, () => oobFraction(bootstrap(n, rng.current), n));
    setHistory((h) => [...h, ...fr].slice(-2000));
  };
  const avg = history.length ? history.reduce((a, v) => a + v, 0) / history.length : NaN;
  return (
    <SimFigure title="Бутстрэп: выборка с возвращением" controls={
      <div className="sim-controls-col" ref={ref}>
        <Slider label="объектов n" value={n} min={5} max={40} step={1} onChange={(v) => { setN(v); setDraws([]); setHistory([]); }} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => setDraws((d) => (d.length >= n ? [] : [...d, Math.floor(rng.current.next() * n)]))}>выбор →</button>
          <button type="button" className="btn small-btn" onClick={many}>+1000 выборок</button>
        </div>
        <div className="muted small">
          Каждый шаг — случайный объект из n, с возвращением: один и тот же может выпасть несколько раз (число в клетке), а какие-то — ни разу.
          Не выпавшие (серые с пунктиром) — out-of-bag для этого дерева. Их доля в среднем (1 − 1/n)ⁿ ≈ 1/e ≈ 0,368.
        </div>
      </div>
    } readouts={<>
      <Readout label="выбрано" value={`${draws.length} из ${n}`} />
      <Readout label="различных" value={counts.filter((c) => c > 0).length} />
      <Readout label="OOB в этой выборке" value={done ? fmt(oobFraction(draws, n), 3) : '…'} />
      <Readout label={`средняя доля OOB (${history.length} выборок)`} value={fmt(avg, 3)} />
      <Readout label="теория (1 − 1/n)ⁿ" value={fmt(oobProbability(n), 4)} />
    </>}>
      <div className="boot-grid">
        {counts.map((c, i) => (
          <div key={i} className={`boot-cell ${c === 0 ? (done ? 'oob' : '') : 'in'} ${draws.at(-1) === i && !done ? 'last' : ''}`}>
            <span className="boot-id">#{i + 1}</span>
            <span className="boot-count">{c > 0 ? `×${c}` : done ? 'OOB' : ''}</span>
          </div>
        ))}
      </div>
    </SimFigure>
  );
}
