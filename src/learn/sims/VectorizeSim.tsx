import { useState } from 'react';
import { Slider, fmt } from './controls';
import { SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

const R = 8;
const C = 5;

/**
 * Цикл против векторизации: слева интерпретатор проходит элементы по одному, справа одна операция на весь массив.
 * Время не меряем (оно зависит от машины) — показываем, сколько раз Python-интерпретатору приходится «вмешаться».
 */
export default function VectorizeSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [playing, setPlaying] = useState(!reduced);
  const [t, setT] = useState(0);
  const [logN, setLogN] = useState(5);
  const [d, setD] = useState(20);
  useTicker(playing, visible, 160, () => setT((v) => (v + 1) % (R * C + 6)));
  const n = Math.round(10 ** logN);
  const loopIdx = Math.min(t, R * C);
  const vecDone = t >= 1;
  return (
    <SimFigure title="Цикл for против векторизации" controls={
      <div className="sim-controls-col">
        <Slider label="объектов n" value={logN} min={2} max={7} step={0.5} onChange={setLogN} format={() => n.toLocaleString('ru-RU')} />
        <Slider label="признаков d" value={d} min={1} max={500} step={1} onChange={setD} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => setT((v) => (v + 1) % (R * C + 6))}>шаг →</button>
        </div>
      </div>
    } readouts={<>
      <div className="readout"><span className="readout-label">Python-итераций в цикле</span><span className="readout-value">{fmt(n * d, 3)}</span></div>
      <div className="readout"><span className="readout-label">вызовов numpy</span><span className="readout-value">1</span></div>
      <div className="readout"><span className="readout-label">умножений (одинаково)</span><span className="readout-value">{fmt(n * d, 3)}</span></div>
    </>} hint="Каждая итерация цикла — разбор байткода, проверка типов, упаковка float в объект. numpy делает тот же объём арифметики в одном вызове скомпилированного кода.">
      <div className="vec-wrap" ref={ref}>
        <div>
          <div className="muted small">for i, j: y[i] += X[i, j] * w[j]</div>
          <div className="vec-grid" style={{ gridTemplateColumns: `repeat(${C}, 20px)` }}>
            {Array.from({ length: R * C }, (_, k) => <div key={k} className={`vec-cell ${k < loopIdx ? 'done' : ''} ${k === loopIdx ? 'cur' : ''}`} />)}
          </div>
          <div className="muted small">{Math.min(loopIdx, R * C)} / {R * C} элементов</div>
        </div>
        <div>
          <div className="muted small">y = X @ w</div>
          <div className="vec-grid" style={{ gridTemplateColumns: `repeat(${C}, 20px)` }}>
            {Array.from({ length: R * C }, (_, k) => <div key={k} className={`vec-cell ${vecDone ? 'done vec' : ''}`} />)}
          </div>
          <div className="muted small">{vecDone ? 'готово за один вызов' : '…'}</div>
        </div>
      </div>
    </SimFigure>
  );
}
