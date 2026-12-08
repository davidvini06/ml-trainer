import { useState } from 'react';
import { bayesPositive } from '../ml/prob';
import { Readout, Slider, Toggle, fmt } from './controls';
import { SimFigure } from './common2d';

const PRESETS = {
  disease: { prior: 0.01, sens: 0.95, spec: 0.9, who: 'больных', pos: 'тест +' },
  spam: { prior: 0.3, sens: 0.98, spec: 0.97, who: 'спам', pos: 'фильтр: спам' },
  fraud: { prior: 0.002, sens: 0.9, spec: 0.99, who: 'фрод', pos: 'тревога' },
} as const;

const N = 1000;

/** Байес на 1000 «человечках»: TP, FN, FP, TN — и почему при редком событии большинство срабатываний ложные. */
export default function BayesSim() {
  const [preset, setPreset] = useState<keyof typeof PRESETS>('disease');
  const [prior, setPrior] = useState<number>(PRESETS.disease.prior);
  const [sens, setSens] = useState<number>(PRESETS.disease.sens);
  const [spec, setSpec] = useState<number>(PRESETS.disease.spec);
  const p = PRESETS[preset];
  const pick = (k: string) => {
    const key = k as keyof typeof PRESETS;
    setPreset(key);
    setPrior(PRESETS[key].prior);
    setSens(PRESETS[key].sens);
    setSpec(PRESETS[key].spec);
  };
  const pos = Math.round(N * prior);
  const tp = Math.round(pos * sens);
  const fn = pos - tp;
  const neg = N - pos;
  const fp = Math.round(neg * (1 - spec));
  const tn = neg - fp;
  const post = bayesPositive(prior, sens, spec);
  const cells = [...Array(tp).fill('tp'), ...Array(fn).fill('fn'), ...Array(fp).fill('fp'), ...Array(tn).fill('tn')];
  return (
    <SimFigure title="Теорема Байеса на 1000 объектах" controls={
      <div className="sim-controls-col">
        <Toggle options={[{ value: 'disease', label: 'болезнь' }, { value: 'spam', label: 'спам' }, { value: 'fraud', label: 'антифрод' }]} value={preset} onChange={pick} />
        <Slider label={`доля «${p.who}» (prior)`} value={Math.log10(prior)} min={-3} max={-0.3} step={0.05} onChange={(v) => setPrior(10 ** v)} format={() => `${fmt(prior * 100, 3)} %`} />
        <Slider label="чувствительность P(+|A)" value={sens} min={0.5} max={0.999} step={0.001} onChange={setSens} />
        <Slider label="специфичность P(−|не A)" value={spec} min={0.5} max={0.999} step={0.001} onChange={setSpec} />
        <div className="legend-row small">
          <span><i className="lg tp" /> TP</span><span><i className="lg fn" /> FN</span><span><i className="lg fp" /> FP</span><span><i className="lg tn" /> TN</span>
        </div>
      </div>
    } readouts={<>
      <Readout label={`P(A | ${p.pos})`} value={`${fmt(post * 100, 3)} %`} />
      <Readout label="истинных срабатываний (TP)" value={tp} />
      <Readout label="ложных срабатываний (FP)" value={fp} />
      <Readout label="пропущено (FN)" value={fn} />
    </>} hint="Каждая клетка — один объект из 1000 (числа округлены). Posterior = TP / (TP + FP): среди всех «сработавших» доля настоящих.">
      <div className="bayes-grid" role="img" aria-label={`TP ${tp}, FN ${fn}, FP ${fp}, TN ${tn}`}>
        {cells.map((c, i) => <i key={i} className={`bc ${c}`} />)}
      </div>
    </SimFigure>
  );
}
