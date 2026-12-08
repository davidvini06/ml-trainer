import { useState } from 'react';
import { accuracy, f1, precision, recall, type Confusion } from '../ml/metrics';
import { normalCdf, normalPdf } from '../ml/prob';
import { Readout, Slider, fmt } from './controls';
import { FnPlot, Plot2D, Poly, SimFigure, usePlot } from './common2d';

const POP = 10000;
const SIGMA = 0.13;

interface Preset {
  id: string;
  label: string;
  pi: number;
  sep: number;
  cfp: number;
  cfn: number;
  note: string;
}

const PRESETS: Preset[] = [
  { id: 'spam', label: 'спам', pi: 0.3, sep: 0.4, cfp: 10, cfn: 1, note: 'Важное письмо в спаме (FP) обходится намного дороже пропущенной рекламы (FN). Порог — высоко, следим за precision.' },
  { id: 'disease', label: 'диагностика болезни', pi: 0.02, sep: 0.35, cfp: 1, cfn: 50, note: 'Пропущенный больной (FN) несравнимо дороже лишнего дообследования (FP). Порог — низко, важен recall.' },
  { id: 'fraud', label: 'антифрод', pi: 0.005, sep: 0.45, cfp: 2, cfn: 30, note: 'Фрода мало, пропуск дорогой, но каждая ложная тревога — звонок клиенту. Precision при таком дисбалансе падает очень быстро.' },
];

/** Отрезок кривой плотности от a до b, залитый до оси: площадь — число объектов в клетке матрицы. */
function Area({ mu, scale, a, b, color }: { mu: number; scale: number; a: number; b: number; color: string }) {
  if (b <= a) return null;
  const pts: number[][] = [[a, 0]];
  for (let i = 0; i <= 60; i++) {
    const x = a + ((b - a) * i) / 60;
    pts.push([x, scale * normalPdf(x, mu, SIGMA)]);
  }
  pts.push([b, 0]);
  return <Poly pts={pts} color={color} opacity={0.35} />;
}

function Cell({ label, value, kind }: { label: string; value: number; kind: string }) {
  return <div className={`cm-cell ${kind}`}><span className="cm-label">{label}</span><span className="cm-value">{Math.round(value).toLocaleString('ru-RU')}</span></div>;
}

/** Два «колокола» скоров классов и порог: живая матрица ошибок, precision / recall / F1 и стоимость ошибок. */
export default function ThresholdSim() {
  const [preset, setPreset] = useState<Preset>(PRESETS[0]);
  const [t, setT] = useState(0.5);
  const [pi, setPi] = useState(PRESETS[0].pi);
  const [sep, setSep] = useState(PRESETS[0].sep);
  const mu0 = 0.5 - sep / 2;
  const mu1 = 0.5 + sep / 2;
  const P = POP * pi;
  const N = POP - P;
  const cm = (tt: number): Confusion => {
    const tp = P * (1 - normalCdf(tt, mu1, SIGMA));
    const fp = N * (1 - normalCdf(tt, mu0, SIGMA));
    return { tp, fp, fn: P - tp, tn: N - fp };
  };
  const c = cm(t);
  const cost = (x: Confusion) => preset.cfp * x.fp + preset.cfn * x.fn;
  let best = { t: 0.5, cost: Infinity };
  for (let k = 0; k <= 200; k++) {
    const tt = -0.25 + (1.5 * k) / 200;
    const v = cost(cm(tt));
    if (v < best.cost) best = { t: tt, cost: v };
  }
  // плотности масштабируем числом объектов, чтобы редкий класс и выглядел редким; потолок — по самому высокому колоколу
  const peak = Math.max(P, N) * normalPdf(0, 0, SIGMA);
  const sP = P / peak;
  const sN = N / peak;
  const apply = (p: Preset) => { setPreset(p); setPi(p.pi); setSep(p.sep); };
  return (
    <SimFigure title="Порог, матрица ошибок и цена ошибок" controls={
      <div className="sim-controls-col">
        <div className="preset-row">
          {PRESETS.map((p) => <button key={p.id} type="button" className={`chip ${preset.id === p.id ? 'active' : ''}`} onClick={() => apply(p)}>{p.label}</button>)}
        </div>
        <div className="muted small">{preset.note} Цена: FP = {preset.cfp}, FN = {preset.cfn}.</div>
        <Slider label="порог t" value={t} min={0} max={1} step={0.01} onChange={setT} />
        <Slider label="доля позитивов π" value={pi} min={0.005} max={0.5} step={0.005} onChange={setPi} />
        <Slider label="разделимость классов" value={sep} min={0} max={0.7} step={0.01} onChange={setSep} />
        <button type="button" className="btn small-btn" onClick={() => setT(Math.round(best.t * 100) / 100)}>поставить порог с минимальной ценой</button>
        <div className="cm-grid" aria-label="Матрица ошибок на 10 000 объектов">
          <span />
          <span className="cm-head">ŷ = 1</span>
          <span className="cm-head">ŷ = 0</span>
          <span className="cm-head">y = 1</span>
          <Cell label="TP" value={c.tp} kind="ok" />
          <Cell label="FN" value={c.fn} kind="bad" />
          <span className="cm-head">y = 0</span>
          <Cell label="FP" value={c.fp} kind="bad" />
          <Cell label="TN" value={c.tn} kind="muted" />
        </div>
      </div>
    } readouts={<>
      <Readout label="precision" value={fmt(precision(c), 3)} />
      <Readout label="recall" value={fmt(recall(c), 3)} />
      <Readout label="F1" value={fmt(f1(c), 3)} />
      <Readout label="accuracy" value={fmt(accuracy(c), 3)} />
      <Readout label="цена ошибок" value={Math.round(cost(c)).toLocaleString('ru-RU')} />
    </>} hint="Площади: зелёная — TP, красная справа от порога — FP, жёлтая слева — FN. Высота колокола пропорциональна числу объектов: при π = 0,5 % позитивы почти не видны — ровно так их «видит» accuracy.">
      <Plot2D view={{ xmin: -0.1, xmax: 1.1, ymin: -0.05, ymax: 1.08 }} W={560} H={330} label="Распределения скоров двух классов и порог" ticks xLabel="скор s" yLabel="объектов">
        <Area mu={mu0} scale={sN} a={-0.1} b={t} color="muted" />
        <Area mu={mu0} scale={sN} a={t} b={1.1} color="red" />
        <Area mu={mu1} scale={sP} a={-0.1} b={t} color="yellow" />
        <Area mu={mu1} scale={sP} a={t} b={1.1} color="green" />
        <FnPlot f={(x) => sN * normalPdf(x, mu0, SIGMA)} color="red" width={2} />
        <FnPlot f={(x) => sP * normalPdf(x, mu1, SIGMA)} color="green" width={2} />
        <ThresholdLine t={t} label={`t = ${fmt(t, 2)}`} />
        <ThresholdLine t={best.t} label="мин. цена" dashed />
      </Plot2D>
    </SimFigure>
  );
}

function ThresholdLine({ t, label, dashed }: { t: number; label: string; dashed?: boolean }) {
  const { sx, sy } = usePlot();
  return (
    <g>
      <line x1={sx(t)} x2={sx(t)} y1={sy(-0.05)} y2={sy(1.05)} className={dashed ? 'stroke-violet' : 'stroke-yellow'} strokeWidth={dashed ? 1.5 : 2.5} strokeDasharray={dashed ? '6 5' : undefined} />
      <text x={sx(t) + 5} y={sy(dashed ? 0.9 : 1.0)} className={`${dashed ? 'fill-violet' : 'fill-yellow'} svg-label`}>{label}</text>
    </g>
  );
}
