import { useMemo, useState } from 'react';
import { leakageExperiment } from '../ml/validation';
import { Readout, Slider, fmt } from './controls';
import { SimFigure } from './common2d';

const N = 60;
const R = 5;

function Bar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div>
      <div className="row" style={{ justifyContent: 'space-between' }}><span>{label}</span><b>{fmt(value, 3)}</b></div>
      <div style={{ position: 'relative', height: 18, background: 'var(--bg-2)', borderRadius: 6, overflow: 'hidden' }}>
        <div style={{ width: `${value * 100}%`, height: '100%', background: color, opacity: 0.8 }} />
        <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, borderLeft: '2px dashed var(--muted)' }} title="случайное угадывание" />
      </div>
    </div>
  );
}

/** Отбор признаков на чистом шуме: до CV («утечка») против внутри каждого фолда (как в Pipeline). */
export default function LeakageSim() {
  const [d, setD] = useState(1000);
  const [k, setK] = useState(20);
  const [seed, setSeed] = useState(1);
  const res = useMemo(() => {
    let leaky = 0;
    let honest = 0;
    for (let r = 0; r < R; r++) {
      const e = leakageExperiment(seed * 100 + r, N, d, Math.min(k, d));
      leaky += e.leaky / R;
      honest += e.honest / R;
    }
    return { leaky, honest };
  }, [d, k, seed]);
  return (
    <SimFigure title="Утечка: отбор признаков до кросс-валидации" controls={
      <div className="sim-controls-col">
        <Slider label="признаков-шума d" value={d} min={20} max={2000} step={20} onChange={setD} />
        <Slider label="отбираем лучших k" value={k} min={2} max={50} step={1} onChange={setK} />
        <button type="button" className="btn small-btn" onClick={() => setSeed((s) => s + 1)}>новые данные</button>
        <div className="muted small">
          {N} объектов, d признаков — чистый гауссов шум, метки случайны: настоящая точность любой модели — 0,5.
          Модель — «ближайший центроид» на k признаках с наибольшей |корреляцией| с меткой, 5-кратная стратифицированная CV.
          <b> С утечкой:</b> признаки отбираются один раз по всем {N} объектам, потом CV. <b>Честно:</b> отбор заново внутри каждого train-фолда — так делает Pipeline.
          Чем больше шумовых признаков, тем «лучше» выглядит утечка: среди тысяч шумов всегда найдутся случайно похожие на метку — включая будущие val-фолды.
        </div>
      </div>
    } readouts={<>
      <Readout label="CV accuracy с утечкой" value={fmt(res.leaky, 3)} />
      <Readout label="CV accuracy честно (Pipeline)" value={fmt(res.honest, 3)} />
      <Readout label="истинная точность" value="0,5" />
    </>}>
      <div className="leak-bars">
        <Bar label="отбор на всех данных → CV" value={res.leaky} color="var(--bad)" />
        <Bar label="Pipeline: отбор внутри фолда" value={res.honest} color="var(--ok)" />
        <div className="muted small">Пунктир — 0,5, случайное угадывание. Среднее по {R} наборам данных.</div>
      </div>
    </SimFigure>
  );
}
