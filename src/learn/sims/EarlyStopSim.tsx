import { useMemo, useState } from 'react';
import { noisy1d } from '../ml/datasets';
import { earlyStopping, fitBoosting, stagedPredict } from '../ml/trees';
import { Readout, Slider, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';

const f = (x: number) => Math.sin(1.3 * x) + 0.2 * x;
const MAX_T = 300;
const mse = (a: number[], b: number[]) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length;

/** Кривая val-лосса и ранняя остановка с терпением (как early_stopping_rounds в CatBoost). */
export default function EarlyStopSim() {
  const [lr, setLr] = useState(0.2);
  const [patience, setPatience] = useState(30);
  const train = useMemo(() => noisy1d(31, 60, f, 0.45, 0, 8), []);
  const val = useMemo(() => noisy1d(32, 60, f, 0.45, 0, 8), []);
  const { lt, lv } = useMemo(() => {
    const b = fitBoosting(train.x.map((v) => [v]), train.y, MAX_T, lr, 3);
    return {
      lt: stagedPredict(b, train.x.map((v) => [v])).map((p) => mse(train.y, p)),
      lv: stagedPredict(b, val.x.map((v) => [v])).map((p) => mse(val.y, p)),
    };
  }, [train, val, lr]);
  const { best, stoppedAt } = earlyStopping(lv, patience);
  const top = Math.max(...lv.slice(0, 3), lt[0]) * 1.05;
  return (
    <SimFigure title="Ранняя остановка по валидации" controls={
      <div className="sim-controls-col">
        <Slider label="learning rate η" value={lr} min={0.02} max={0.8} step={0.02} onChange={setLr} />
        <Slider label="терпение (early_stopping_rounds)" value={patience} min={1} max={100} step={1} onChange={setPatience} />
        <div className="muted small">
          Деревья глубины 3, до {MAX_T} штук. Обучение идёт, пока val-лосс не перестанет улучшаться {patience} итераций подряд;
          модель обрезается до лучшей итерации (use_best_model). Маленькое терпение рискует остановиться на случайной «ступеньке» шума,
          большое — дольше учится, зато не пропустит более поздний минимум.
        </div>
      </div>
    } readouts={<>
      <Readout label="лучшая итерация" value={best} />
      <Readout label="остановились на" value={stoppedAt === MAX_T ? `${MAX_T} (не сработало)` : stoppedAt} />
      <Readout label="val MSE: лучшая / в конце" value={`${fmt(lv[best], 3)} / ${fmt(lv[MAX_T], 3)}`} />
    </>}>
      <Plot2D view={{ xmin: 0, xmax: MAX_T, ymin: 0, ymax: top }} W={560} H={330} label="Кривые train и val MSE с ранней остановкой" ticks xLabel="деревьев" yLabel="MSE">
        <Polyline pts={lt.map((v, i) => [i, v])} color="green" width={2} />
        <Polyline pts={lv.slice(0, stoppedAt + 1).map((v, i) => [i, v])} color="yellow" width={2.5} />
        <Polyline pts={lv.slice(stoppedAt).map((v, i) => [i + stoppedAt, v])} color="yellow" width={1.5} opacity={0.35} />
        <Polyline pts={[[stoppedAt, 0], [stoppedAt, top]]} color="red" width={1.5} dashed />
        <Dot p={[best, lv[best]]} r={6} color="accent" label="лучшая" />
      </Plot2D>
    </SimFigure>
  );
}
