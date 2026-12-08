import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { oneHot, targetEncodingTable, targetEncodeOof } from '../ml/classic';
import { rocAuc } from '../ml/metrics';
import { stratifiedKfold } from '../ml/validation';
import { Readout, Slider, fmt } from './controls';
import { SimFigure } from './common2d';

const NCAT = 120;

/** Синтетика: 120 категорий с частотами по закону Ципфа (много редких), слабый настоящий эффект категории. */
function makeData(seed: number, n: number) {
  const rng = new Rng(seed);
  const w = Array.from({ length: NCAT }, (_, i) => 1 / (i + 1));
  const tot = w.reduce((a, v) => a + v, 0);
  const effect = Array.from({ length: NCAT }, (_, i) => 0.3 + 0.25 * Math.sin(i * 1.7));   // истинная P(y=1 | категория)
  const cats: string[] = [];
  const y: number[] = [];
  for (let k = 0; k < n; k++) {
    let r = rng.next() * tot;
    let c = 0;
    while (r > w[c] && c < NCAT - 1) { r -= w[c]; c++; }
    cats.push(`c${c}`);
    y.push(rng.next() < effect[c] ? 1 : 0);
  }
  return { cats, y };
}

const TRAIN = makeData(1, 400);
const VAL = makeData(2, 2000);

function Bars({ rows }: { rows: { label: string; tr: number; va: number }[] }) {
  return (
    <div className="leak-bars">
      {rows.map((r) => (
        <div key={r.label}>
          <div className="row" style={{ justifyContent: 'space-between' }}><span>{r.label}</span><span className="muted small">train <b>{fmt(r.tr, 3)}</b> · val <b>{fmt(r.va, 3)}</b></span></div>
          {[['tr', r.tr, 'var(--bad)'], ['va', r.va, 'var(--ok)']].map(([k, v, c]) => (
            <div key={k as string} style={{ position: 'relative', height: 10, marginTop: 3, background: 'var(--bg-2)', borderRadius: 4, overflow: 'hidden' }}>
              <div style={{ width: `${(v as number) * 100}%`, height: '100%', background: c as string, opacity: 0.8 }} />
              <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, borderLeft: '2px dashed var(--muted)' }} />
            </div>
          ))}
        </div>
      ))}
      <div className="muted small">Красная полоса — ROC-AUC признака на train, зелёная — на новых данных. Пунктир — 0,5 (случайно).</div>
    </div>
  );
}

/** Target encoding «в лоб» против сглаживания и out-of-fold; маленькая one-hot таблица для сравнения. */
export default function TargetEncodingSim() {
  const [m, setM] = useState(10);
  const res = useMemo(() => {
    const enc = (mm: number) => {
      const { prior, table } = targetEncodingTable(TRAIN.cats, TRAIN.y, mm);
      const f = (c: string) => table.get(c) ?? prior;
      return { tr: rocAuc(TRAIN.y, TRAIN.cats.map(f)), va: rocAuc(VAL.y, VAL.cats.map(f)), table, prior };
    };
    const naive = enc(0);
    const smooth = enc(m);
    const oof = targetEncodeOof(TRAIN.cats, TRAIN.y, m, stratifiedKfold(TRAIN.y, 5));
    return { naive, smooth, oof: { tr: rocAuc(TRAIN.y, oof), va: smooth.va } };
  }, [m]);
  const counts = useMemo(() => {
    const c = new Map<string, { n: number; s: number }>();
    TRAIN.cats.forEach((k, i) => { const e = c.get(k) ?? { n: 0, s: 0 }; e.n++; e.s += TRAIN.y[i]; c.set(k, e); });
    return c;
  }, []);
  const rare = [...counts.entries()].filter(([, v]) => v.n <= 2).length;
  const sample = ['c0', 'c1', 'c7', [...counts.entries()].find(([, v]) => v.n === 1 && v.s === 1)?.[0] ?? 'c50'];
  const oh = oneHot(['c0', 'c1', 'c0', 'c7', 'c1']);
  return (
    <SimFigure title="Target encoding: утечка на редких категориях" controls={
      <div className="sim-controls-col">
        <Slider label="сглаживание m" value={m} min={0} max={50} step={1} onChange={setM} />
        <div className="muted small">
          Признак — категория из {NCAT} значений, частоты убывают по закону Ципфа: в train из {TRAIN.y.length} строк {rare} категорий встречаются 1–2 раза.
          Реальная связь с таргетом слабая. «В лоб» (m = 0, fit и transform на одном train): редкая категория получает собственный таргет — на train признак выглядит заметно сильнее, чем есть,
          на новых данных — нет. Сглаживание тянет редкие категории к prior, а out-of-fold считает значение строки без её фолда — оценка на train становится честной.
        </div>
        <table className="mini-table">
          <thead><tr><th>строка</th>{oh.categories.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{oh.matrix.map((r, i) => <tr key={i}><td>{['c0', 'c1', 'c0', 'c7', 'c1'][i]}</td>{r.map((v, j) => <td key={j}>{v}</td>)}</tr>)}</tbody>
        </table>
        <div className="muted small">One-hot тех же категорий: по столбцу на значение — для 120 категорий это 120 почти пустых столбцов.</div>
      </div>
    } readouts={<>
      {sample.map((c) => {
        const st = counts.get(c) ?? { n: 0, s: 0 };
        return <Readout key={c} label={`${c}: n = ${st.n}, Σy = ${st.s}`} value={`${fmt(st.n ? st.s / st.n : NaN, 3)} → ${fmt(res.smooth.table.get(c) ?? res.smooth.prior, 3)}`} />;
      })}
    </>}>
      <Bars rows={[
        { label: 'в лоб (m = 0)', tr: res.naive.tr, va: res.naive.va },
        { label: `сглаживание (m = ${m})`, tr: res.smooth.tr, va: res.smooth.va },
        { label: `сглаживание + out-of-fold на train`, tr: res.oof.tr, va: res.oof.va },
      ]} />
    </SimFigure>
  );
}
