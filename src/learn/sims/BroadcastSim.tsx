import { useState } from 'react';
import { broadcastShape, shapeStr } from '../ml/prob';
import { SimFigure } from './common2d';

const PRESETS: [number[], number[], string][] = [
  [[3, 1], [1, 4], 'столбец + строка'],
  [[4, 3], [3], 'матрица + вектор признаков'],
  [[4, 3], [4], 'частая ошибка'],
  [[4, 1], [4], 'баг (n,1) − (n,)'],
  [[2, 3, 1], [3, 4], '3D + 2D'],
  [[4, 3], [], 'матрица + скаляр'],
];

function Grid({ shape, stretched, color }: { shape: number[]; stretched?: boolean[]; color: string }) {
  if (shape.length > 2) return <div className="bc-3d muted small">{shapeStr(shape)} — {shape[0]} слоя по {shapeStr(shape.slice(1))}</div>;
  const [r, c] = shape.length === 2 ? shape : shape.length === 1 ? [1, shape[0]] : [1, 1];
  const cells = [];
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
    const ghost = (stretched?.[0] && i > 0) || (stretched?.[1] && j > 0);
    cells.push(<div key={`${i}-${j}`} className={`bc-cell ${color} ${ghost ? 'ghost' : ''}`} />);
  }
  return <div className="bc-grid" style={{ gridTemplateColumns: `repeat(${c}, 22px)` }}>{cells}</div>;
}

/** Конструктор broadcasting: формы выравниваются по правому краю, единичные оси растягиваются. */
export default function BroadcastSim() {
  const [a, setA] = useState<number[]>([3, 1]);
  const [b, setB] = useState<number[]>([1, 4]);
  const out = broadcastShape(a, b);
  const n = Math.max(a.length, b.length, 1);
  const pad = (s: number[]) => [...Array(n - s.length).fill(null), ...s] as (number | null)[];
  const pa = pad(a);
  const pb = pad(b);
  const verdicts = pa.map((x, i) => {
    const y = pb[i];
    const xx = x ?? 1;
    const yy = y ?? 1;
    if (xx === yy) return { ok: true, text: x === null || y === null ? 'нет оси → 1' : 'равны' };
    if (xx === 1 || yy === 1) return { ok: true, text: `1 → ${Math.max(xx, yy)}` };
    return { ok: false, text: `${xx} ≠ ${yy}` };
  });
  // растяжение для визуализации 2D: какие оси a/b растянуты до размера результата
  const as2 = (s: number[]) => (s.length === 2 ? s : s.length === 1 ? [1, s[0]] : [1, 1]);
  const vis = out && out.length <= 2 && a.length <= 2 && b.length <= 2;
  const o2 = out ? as2(out) : [1, 1];
  const stretchOf = (s: number[]) => { const t = as2(s); return [t[0] === 1 && o2[0] > 1, t[1] === 1 && o2[1] > 1]; };

  const editor = (label: string, s: number[], set: (v: number[]) => void) => (
    <div className="bc-editor">
      <span className="bc-name">{label}.shape =</span>
      {s.map((d, i) => (
        <select key={i} className="select bc-dim" value={d} aria-label={`${label}: ось ${i}`} onChange={(e) => set(s.map((x, j) => (j === i ? Number(e.target.value) : x)))}>
          {[1, 2, 3, 4, 5, 6].map((v) => <option key={v} value={v}>{v}</option>)}
        </select>
      ))}
      <button type="button" className="btn small-btn" disabled={s.length >= 3} onClick={() => set([1, ...s])} title="добавить ось слева">+ось</button>
      <button type="button" className="btn small-btn" disabled={s.length === 0} onClick={() => set(s.slice(1))} title="убрать левую ось">−ось</button>
    </div>
  );

  return (
    <SimFigure title="Broadcasting: как numpy дотягивает формы" controls={
      <div className="sim-controls-col">
        {editor('a', a, setA)}
        {editor('b', b, setB)}
        <div className="panel-title">Примеры</div>
        <div className="preset-row">
          {PRESETS.map(([x, y, name]) => (
            <button key={name} type="button" className="chip" onClick={() => { setA(x); setB(y); }}>{name}</button>
          ))}
        </div>
      </div>
    } hint="Оси сравниваются справа налево. Полупрозрачные клетки — «растянутые» копии, в памяти их нет.">
      <div className="bc-wrap">
        <table className="bc-table">
          <tbody>
            <tr><th>a</th>{pa.map((x, i) => <td key={i}>{x ?? '·'}</td>)}</tr>
            <tr><th>b</th>{pb.map((x, i) => <td key={i}>{x ?? '·'}</td>)}</tr>
            <tr className="bc-verdict"><th /> {verdicts.map((v, i) => <td key={i} className={v.ok ? 'ok-text' : 'bad-text'}>{v.text}</td>)}</tr>
          </tbody>
        </table>
        <div className={`bc-result ${out ? 'ok-text' : 'bad-text'}`}>
          {out ? <>a + b → <code>{shapeStr(out)}</code></> : <>ValueError: operands could not be broadcast together</>}
        </div>
        {vis && (
          <div className="bc-grids">
            <div><div className="muted small">a {shapeStr(a)}</div><Grid shape={o2} stretched={stretchOf(a)} color="c-a" /></div>
            <div className="bc-op">+</div>
            <div><div className="muted small">b {shapeStr(b)}</div><Grid shape={o2} stretched={stretchOf(b)} color="c-b" /></div>
            <div className="bc-op">=</div>
            <div><div className="muted small">результат</div><Grid shape={o2} color="c-r" /></div>
          </div>
        )}
      </div>
    </SimFigure>
  );
}
