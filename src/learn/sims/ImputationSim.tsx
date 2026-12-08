import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { imputeFit, type ImputeStrategy } from '../ml/preprocess';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Plot2D, Poly, Polyline, SimFigure } from './common2d';

type Mech = 'mcar' | 'mar' | 'mnar';
const N = 600;

/** Генерируем «доход» x (лог-нормальный, с хвостом), возраст z и отклик y, зависящий от x. */
function makeData() {
  const rng = new Rng(17);
  const z = Array.from({ length: N }, () => 20 + 45 * rng.next());
  const x = z.map((a) => Math.exp(3.6 + 0.012 * (a - 40) + 0.45 * gaussian(rng)));
  const y = x.map((v) => (rng.next() < 1 / (1 + Math.exp(-(v - 45) / 12)) ? 1 : 0));
  const u = Array.from({ length: N }, () => rng.next());
  return { x, z, y, u };
}

const sigm = (t: number) => 1 / (1 + Math.exp(-t));

/** Механизмы пропусков и стратегии заполнения: что происходит с распределением и где прячется сигнал. */
export default function ImputationSim() {
  const D = useMemo(makeData, []);
  const [mech, setMech] = useState<Mech>('mnar');
  const [frac, setFrac] = useState(0.3);
  const [strategy, setStrategy] = useState<ImputeStrategy>('mean');
  const { miss, stats } = useMemo(() => {
    // вероятность пропуска: MCAR — константа; MAR — растёт с возрастом z (он наблюдается); MNAR — растёт с самим x
    const score = D.x.map((v, i) => (mech === 'mcar' ? 0 : mech === 'mar' ? (D.z[i] - 42) / 6 : (v - 45) / 10));
    // подбираем сдвиг, чтобы средняя доля пропусков была frac
    let lo = -20;
    let hi = 20;
    for (let k = 0; k < 50; k++) { const m = (lo + hi) / 2; const f = score.reduce((s, v) => s + sigm(v + m), 0) / N; if (f < frac) lo = m; else hi = m; }
    const shift = (lo + hi) / 2;
    const miss = D.u.map((u, i) => (mech === 'mcar' ? u < frac : u < sigm(score[i] + shift)));
    const stats = imputeFit(D.x.map((v, i) => [miss[i] ? null : v]), strategy)[0];
    return { miss, stats };
  }, [D, mech, frac, strategy]);
  const filled = D.x.map((v, i) => (miss[i] ? stats : v));
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const sd = (a: number[]) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
  const nMiss = miss.filter(Boolean).length;
  const yMiss = nMiss ? mean(D.y.filter((_, i) => miss[i])) : NaN;
  const yObs = mean(D.y.filter((_, i) => !miss[i]));
  // гистограммы: истинные значения и после заполнения
  const W = 5;
  const XMAX = 150;
  const bins = Math.ceil(XMAX / W);
  const hist = (a: number[]) => { const h = new Array(bins).fill(0); for (const v of a) h[Math.min(bins - 1, Math.floor(v / W))]++; return h; };
  const hTrue = hist(D.x);
  const hFill = hist(filled);
  const ymax = Math.max(...hFill, ...hTrue) * 1.08;
  return (
    <SimFigure title="Пропуски: механизм × стратегия заполнения" controls={
      <div className="sim-controls-col">
        <Toggle value={mech} onChange={(v) => setMech(v as Mech)} options={[{ value: 'mcar', label: 'MCAR' }, { value: 'mar', label: 'MAR' }, { value: 'mnar', label: 'MNAR' }]} />
        <Slider label="доля пропусков" value={frac} min={0.05} max={0.6} step={0.01} onChange={setFrac} format={(v) => `${Math.round(v * 100)}%`} />
        <Toggle value={strategy} onChange={(v) => setStrategy(v as ImputeStrategy)} options={[{ value: 'mean', label: 'среднее' }, { value: 'median', label: 'медиана' }]} />
        <div className="muted small">
          Признак — «доход» с длинным хвостом, таргет y чаще 1 у высоких доходов.
          <b> MCAR</b> — пропуск случаен. <b>MAR</b> — зависит от другого наблюдаемого признака (возраста). <b>MNAR</b> — от самого дохода: высокие доходы чаще не указывают.
          Синий контур — настоящее распределение, жёлтое — после заполнения: пик в одной точке и сжатый разброс.
          При MNAR среднее наблюдённых занижено, а доля y = 1 среди пропусков сильно выше — индикатор пропуска несёт сигнал.
        </div>
      </div>
    } readouts={<>
      <Readout label="пропущено" value={`${nMiss} из ${N}`} />
      <Readout label="настоящее среднее / заполняем" value={`${fmt(mean(D.x), 3)} / ${fmt(stats, 3)}`} />
      <Readout label="σ настоящая / после заполнения" value={`${fmt(sd(D.x), 3)} / ${fmt(sd(filled), 3)}`} />
      <Readout label="доля y = 1: пропуски / остальные" value={`${fmt(yMiss, 2)} / ${fmt(yObs, 2)}`} />
    </>}>
      <Plot2D view={{ xmin: 0, xmax: XMAX, ymin: 0, ymax }} W={600} H={280} label="Гистограмма признака до и после заполнения" ticks xLabel="доход">
        {hFill.map((c, b) => c > 0 && <Poly key={`f${b}`} pts={[[b * W, 0], [(b + 1) * W, 0], [(b + 1) * W, c], [b * W, c]]} color="yellow" opacity={0.45} />)}
        <Polyline pts={hTrue.flatMap((c, b) => [[b * W, c], [(b + 1) * W, c]])} color="accent" width={2} />
      </Plot2D>
    </SimFigure>
  );
}
