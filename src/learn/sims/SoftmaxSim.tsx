import { useState } from 'react';
import { ceGradLogits, crossEntropyLogits, softmax } from '../ml/nn';
import { Readout, Slider, fmt } from './controls';
import { SimFigure } from './common2d';

const NAMES = ['кошка', 'собака', 'лиса', 'енот'];

/** Логиты → softmax(z/T) → cross-entropy и её градиент p − onehot; шаг градиента двигает логиты. */
export default function SoftmaxSim() {
  const [z, setZ] = useState([2, 1, 0.2, -1]);
  const [T, setT] = useState(1);
  const [k, setK] = useState(1);
  const p = softmax(z, T);
  const zt = z.map((v) => v / T);
  const ce = crossEntropyLogits(zt, k);
  const g = ceGradLogits(zt, k);
  const step = () => setZ((cur) => { const gg = ceGradLogits(cur.map((v) => v / T), k); return cur.map((v, i) => +(v - (1.5 * gg[i]) / T).toFixed(3)); });
  return (
    <SimFigure title="Softmax и cross-entropy" controls={
      <div className="sim-controls-col">
        {z.map((v, i) => <Slider key={i} label={`логит «${NAMES[i]}»`} value={v} min={-5} max={5} step={0.1} onChange={(x) => setZ((c) => c.map((u, j) => (j === i ? x : u)))} />)}
        <Slider label="температура T" value={T} min={0.1} max={5} step={0.05} onChange={setT} />
        <div className="row">
          {NAMES.map((n, i) => <button key={n} type="button" className={k === i ? 'chip active' : 'chip'} onClick={() => setK(i)}>верно: {n}</button>)}
        </div>
        <button type="button" className="btn small-btn" onClick={step}>шаг градиентного спуска по логитам (η = 1,5)</button>
        <div className="muted small">
          Прибавь ко всем логитам одно и то же — вероятности не изменятся. Малая T делает распределение «острым» (почти argmax), большая — плоским.
          Градиент CE по логитам — p − onehot: логит правильного класса тянется вверх, остальные — вниз пропорционально своим вероятностям.
        </div>
      </div>
    } readouts={<>
      <Readout label={`CE = −log p(«${NAMES[k]}»)`} value={fmt(ce, 3)} />
      <Readout label="сумма вероятностей" value={fmt(p.reduce((a, v) => a + v, 0), 4)} />
    </>}>
      <div className="sm-bars">
        <div className="sm-row muted small"><span>класс</span><span>вероятность p</span><span>∂CE/∂z = p − onehot</span></div>
        {NAMES.map((n, i) => (
          <div key={n} className="sm-row">
            <span className={i === k ? 'text-green' : ''}>{n}{i === k ? ' ✓' : ''}</span>
            <div className="sm-bar"><div style={{ left: 0, width: `${p[i] * 100}%`, background: i === k ? 'var(--ok)' : 'var(--accent)' }} /><span>{fmt(p[i], 3)}</span></div>
            <div className="sm-bar">
              <div style={{ left: g[i] < 0 ? `${50 + g[i] * 50}%` : '50%', width: `${Math.abs(g[i]) * 50}%`, background: g[i] < 0 ? 'var(--ok)' : 'var(--bad)' }} />
              <div style={{ left: '50%', width: 0, borderLeft: '1px dashed var(--muted)' }} />
              <span>{fmt(g[i], 3)}</span>
            </div>
          </div>
        ))}
      </div>
    </SimFigure>
  );
}
