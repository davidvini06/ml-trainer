import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { normalEquation, standardize } from '../ml/linreg';
import { ridge } from '../ml/regularization';
import { Readout, Slider, fmt } from './controls';
import { SimFigure } from './common2d';

const N = 60;
const ALPHA = 30;

/** Одни и те же данные, но признак «площадь» в разных единицах: Ridge без скейлера меняет решение, со скейлером — нет. */
export default function ScalingSim() {
  const base = useMemo(() => {
    const rng = new Rng(9);
    const X: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < N; i++) {
      const area = gaussian(rng);
      const rooms = 0.5 * area + gaussian(rng);
      X.push([area, rooms]);
      y.push(2 * area + 1 * rooms + 0.5 * gaussian(rng));
    }
    return { X, y };
  }, []);
  const [logK, setLogK] = useState(0);
  const k = 10 ** logK;
  const X = base.X.map((r) => [r[0] * k, r[1]]);
  const sd = standardize(X).sigma;
  // «вклад» признака = |w|·σ: насколько меняется прогноз при изменении признака на одно стандартное отклонение
  const ols = normalEquation(X, base.y).w.map((w, j) => w * sd[j]);
  const raw = ridge(X, base.y, ALPHA).w.map((w, j) => w * sd[j]);
  const Z = standardize(X).Z;
  const scaled = ridge(Z, base.y, ALPHA).w;
  const max = Math.max(...ols.map(Math.abs), ...raw.map(Math.abs), ...scaled.map(Math.abs)) * 1.05;
  const bars = (vals: number[], title: string, cls: string) => (
    <div className="bars-group">
      <div className="panel-title">{title}</div>
      {vals.map((v, j) => (
        <div key={j} className="bar-row">
          <span className="bar-name">{j === 0 ? 'площадь' : 'комнаты'}</span>
          <div className="hbar"><div className={`hbar-fill ${cls}`} style={{ width: `${(Math.abs(v) / max) * 100}%` }} /></div>
          <span className="bar-val">{fmt(v, 3)}</span>
        </div>
      ))}
    </div>
  );
  return (
    <SimFigure title="Масштабирование: Ridge без StandardScaler работает криво" controls={
      <div className="sim-controls-col">
        <Slider label="единицы «площади» (множитель)" value={logK} min={-3} max={3} step={0.05} onChange={setLogK} format={() => `×${fmt(k, 3)}`} />
        <div className="preset-row">
          <button type="button" className="chip" onClick={() => setLogK(-3)}>×0,001</button>
          <button type="button" className="chip" onClick={() => setLogK(0)}>×1</button>
          <button type="button" className="chip" onClick={() => setLogK(3)}>×1000</button>
        </div>
        <div className="muted small">Это те же самые данные — меняется только единица измерения площади (например, м² → см² — это ×10 000). Полоски — вклад признака в прогноз: |w|·σ, то есть на сколько меняется ответ при изменении признака на одно стандартное отклонение. α = {ALPHA} у обоих Ridge.</div>
      </div>
    } readouts={<>
      <Readout label="σ площади" value={fmt(sd[0], 3)} />
      <Readout label="w площади без скейлера" value={fmt(raw[0] / sd[0], 3)} />
    </>}>
      <div className="bars">
        {bars(ols, 'Без штрафа (МНК) — не зависит от единиц', 'c-ols')}
        {bars(raw, 'Ridge на сырых признаках — зависит!', 'c-raw')}
        {bars(scaled, 'StandardScaler → Ridge — не зависит', 'c-scaled')}
      </div>
    </SimFigure>
  );
}
