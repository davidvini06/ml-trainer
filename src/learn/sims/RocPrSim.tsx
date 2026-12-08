import { useMemo, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { averagePrecision, confusion, fpr, precision, predictAt, prCurve, recall, rocAuc, rocCurve } from '../ml/metrics';
import { Readout, Slider, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';

const N_NEG = 600;
const VIEW = { xmin: 0, xmax: 1, ymin: 0, ymax: 1.02 };

/** Скоры из двух нормальных распределений; один и тот же сид — меняется только число позитивов. */
function makeData(pi: number, sep: number) {
  const nPos = Math.max(3, Math.round((N_NEG * pi) / (1 - pi)));
  const rngN = new Rng(11);
  const rngP = new Rng(29);
  const y: number[] = [];
  const s: number[] = [];
  for (let i = 0; i < N_NEG; i++) { y.push(0); s.push(gaussian(rngN)); }
  for (let i = 0; i < nPos; i++) { y.push(1); s.push(sep + gaussian(rngP)); }
  // в «вероятности» через сигмоиду: монотонно, AUC не меняется
  return { y, s: s.map((v) => 1 / (1 + Math.exp(-(v - sep / 2) * 1.6))), nPos };
}

/** ROC и PR синхронно с порогом; доля позитивов меняет PR, но почти не меняет ROC. */
export default function RocPrSim() {
  const [pi, setPi] = useState(0.3);
  const [sep, setSep] = useState(1.5);
  const [t, setT] = useState(0.5);
  const { y, s, nPos } = useMemo(() => makeData(pi, sep), [pi, sep]);
  const roc = useMemo(() => rocCurve(y, s), [y, s]);
  const pr = useMemo(() => prCurve(y, s), [y, s]);
  const auc = useMemo(() => rocAuc(y, s), [y, s]);
  const ap = useMemo(() => averagePrecision(y, s), [y, s]);
  const c = confusion(y, predictAt(s, t));
  const prPts = [[0, pr.precision[0] ?? 1], ...pr.recall.map((r, i) => [r, pr.precision[i]])];
  const base = nPos / y.length;
  return (
    <SimFigure title="ROC- и PR-кривые: одна модель, два взгляда" controls={
      <div className="sim-controls-col">
        <Slider label="порог t" value={t} min={0.01} max={0.99} step={0.01} onChange={setT} />
        <Slider label="доля позитивов π" value={pi} min={0.01} max={0.5} step={0.01} onChange={setPi} />
        <Slider label="разделимость (сдвиг среднего позитивов)" value={sep} min={0} max={3} step={0.05} onChange={setSep} />
        <div className="muted small">
          Негативов всегда {N_NEG}, позитивов сейчас {nPos}; распределения скоров не меняются. Двигай π: ROC почти стоит на месте, а PR проседает —
          при редком классе каждая доля процента FPR превращается в толпу ложных тревог. Пунктир на PR — уровень случайной модели (π).
        </div>
      </div>
    } readouts={<>
      <Readout label="ROC-AUC" value={fmt(auc, 3)} />
      <Readout label="AP (PR-AUC)" value={fmt(ap, 3)} />
      <Readout label={`TPR = recall при t`} value={fmt(recall(c), 3)} />
      <Readout label="FPR при t" value={fmt(fpr(c), 3)} />
      <Readout label="precision при t" value={fmt(precision(c), 3)} />
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">ROC: TPR против FPR</div>
          <Plot2D view={VIEW} W={300} H={300} label="ROC-кривая" ticks xLabel="FPR" yLabel="TPR">
            <Polyline pts={[[0, 0], [1, 1]]} color="muted" width={1.2} dashed />
            <Polyline pts={roc.fpr.map((f, i) => [f, roc.tpr[i]])} color="accent" width={2.5} />
            <Dot p={[fpr(c), recall(c)]} r={7} color="yellow" />
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">PR: precision против recall</div>
          <Plot2D view={VIEW} W={300} H={300} label="PR-кривая" ticks xLabel="recall" yLabel="precision">
            <Polyline pts={[[0, base], [1, base]]} color="muted" width={1.2} dashed />
            <Polyline pts={prPts} color="violet" width={2.5} />
            <Dot p={[recall(c), precision(c)]} r={7} color="yellow" />
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
