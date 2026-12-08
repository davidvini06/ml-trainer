import { useMemo, useState } from 'react';
import { noisy1d } from '../ml/datasets';
import { polyFit, polyPredict } from '../ml/validation';
import { Readout, Slider, fmt } from './controls';
import { Dot, FnPlot, Plot2D, Polyline, SimFigure } from './common2d';

const f = (x: number) => Math.sin(1.6 * x);
const NOISE = 0.25;
const MAXD = 15;
const GRID = Array.from({ length: 161 }, (_, i) => -2 + (4 * i) / 160);
const mse = (a: number[], b: number[]) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length;
const clampY = (v: number) => Math.max(-2.4, Math.min(2.4, v));

/** Степень полинома: подгонка, кривые train/val от степени и «веер» моделей с разных выборок. */
export default function PolyDegreeSim() {
  const [d, setD] = useState(3);
  const [n, setN] = useState(20);
  const [seed, setSeed] = useState(1);
  const [fan, setFan] = useState(false);
  const train = useMemo(() => noisy1d(seed, n, f, NOISE, -2, 2), [seed, n]);
  const val = useMemo(() => noisy1d(9000 + seed, 200, f, NOISE, -2, 2), [seed]);
  const curves = useMemo(() => Array.from({ length: MAXD + 1 }, (_, deg) => {
    const m = polyFit(train.x, train.y, deg);
    return { tr: mse(train.y, polyPredict(m, train.x)), va: mse(val.y, polyPredict(m, val.x)) };
  }), [train, val]);
  const fit = useMemo(() => polyPredict(polyFit(train.x, train.y, d), GRID), [train, d]);
  const fanFits = useMemo(() => (fan ? Array.from({ length: 10 }, (_, r) => {
    const s = noisy1d(500 + 37 * r + seed, n, f, NOISE, -2, 2);
    return polyPredict(polyFit(s.x, s.y, d), GRID);
  }) : []), [fan, d, n, seed]);
  const best = curves.reduce((bi, c, i) => (c.va < curves[bi].va ? i : bi), 0);
  const ymax = 0.6;
  const cl = (v: number) => Math.min(ymax, v);
  return (
    <SimFigure title="Степень полинома: недообучение и переобучение" controls={
      <div className="sim-controls-col">
        <Slider label="степень d" value={d} min={0} max={MAXD} step={1} onChange={setD} />
        <Slider label="точек в train" value={n} min={10} max={80} step={1} onChange={setN} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setSeed((s) => s + 1)}>новая выборка</button>
          <button type="button" className={fan ? 'chip active' : 'chip'} onClick={() => setFan((v) => !v)}>веер: 10 выборок</button>
        </div>
        <div className="muted small">
          Истина — синусоида (пунктир), шум σ = {fmt(NOISE, 2)}. Малая степень не может её повторить: ошибка высокая и на train, и на val (смещение).
          Большая проходит через шумные точки: train-ошибка падает к нулю, val растёт (дисперсия). «Веер» показывает модели той же степени, обученные на 10 разных выборках:
          чем сильнее разброс, тем больше дисперсия. Добавь точек — и высокие степени станут спокойнее.
        </div>
      </div>
    } readouts={<>
      <Readout label="train MSE" value={fmt(curves[d].tr, 3)} />
      <Readout label="val MSE" value={fmt(curves[d].va, 3)} />
      <Readout label="шум σ² (нижняя граница val)" value={fmt(NOISE ** 2, 3)} />
      <Readout label="лучшая степень по val" value={best} />
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">модель степени {d}</div>
          <Plot2D view={{ xmin: -2, xmax: 2, ymin: -2.4, ymax: 2.4 }} W={300} H={260} label={`Полином степени ${d} по обучающим точкам`}>
            <FnPlot f={f} color="muted" width={1.5} dashed />
            {fanFits.map((p, i) => <Polyline key={i} pts={GRID.map((x, j) => [x, clampY(p[j])])} color="violet" width={1.2} opacity={0.45} />)}
            <Polyline pts={GRID.map((x, j) => [x, clampY(fit[j])])} color="accent" width={2.5} />
            {train.x.map((x, i) => <Dot key={i} p={[x, train.y[i]]} r={3.5} color="yellow" />)}
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">ошибка от степени: train (зелёная), val (жёлтая)</div>
          <Plot2D view={{ xmin: 0, xmax: MAXD, ymin: 0, ymax }} W={300} H={260} label="MSE на train и val в зависимости от степени" ticks xLabel="степень" yLabel="MSE">
            <Polyline pts={[[0, NOISE ** 2], [MAXD, NOISE ** 2]]} color="muted" width={1} dashed />
            <Polyline pts={curves.map((c, i) => [i, cl(c.tr)])} color="green" width={2} />
            <Polyline pts={curves.map((c, i) => [i, cl(c.va)])} color="yellow" width={2.5} />
            <Dot p={[d, cl(curves[d].va)]} r={6} color="accent" />
            <Dot p={[best, cl(curves[best].va)]} r={4} color="green" label="мин val" />
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
