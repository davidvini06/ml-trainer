import { useMemo, useState } from 'react';
import { contourSegments, optimizePath, type OptName } from '../ml/nn';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, Plot2D, Polyline, SimFigure } from './common2d';

type FnId = 'ravine' | 'rosen';
const FNS: Record<FnId, { f: (p: number[]) => number; g: (p: number[]) => number[]; view: { xmin: number; xmax: number; ymin: number; ymax: number }; start: number[]; min: number[]; levels: number[]; title: string }> = {
  ravine: {
    f: (p) => 0.05 * p[0] ** 2 + 2 * p[1] ** 2,
    g: (p) => [0.1 * p[0], 4 * p[1]],
    view: { xmin: -5, xmax: 5, ymin: -2.2, ymax: 2.2 },
    start: [-4.5, 1.6],
    min: [0, 0],
    levels: [0.02, 0.1, 0.3, 0.7, 1.5, 3, 5, 8],
    title: 'овраг f = 0,05x² + 2y²',
  },
  rosen: {
    f: (p) => (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2,
    g: (p) => [-2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0] ** 2), 200 * (p[1] - p[0] ** 2)],
    view: { xmin: -2, xmax: 2, ymin: -1, ymax: 3 },
    start: [-1.5, 2.5],
    min: [1, 1],
    levels: [0.5, 2, 6, 15, 40, 100, 250, 600],
    title: 'функция Розенброка',
  },
};
const OPTS: { id: OptName; title: string; color: string }[] = [
  { id: 'sgd', title: 'GD', color: 'red' },
  { id: 'momentum', title: 'momentum (μ = 0,9, η·0,1)', color: 'yellow' },
  { id: 'adam', title: 'Adam', color: 'green' },
];

/** Траектории GD, momentum и Adam рядом на линиях уровня «оврага» и функции Розенброка. */
export default function OptimizersSim() {
  const [fn, setFn] = useState<FnId>('ravine');
  const F = FNS[fn];
  const [logLr, setLogLr] = useState(-0.35);
  const [logAdam, setLogAdam] = useState(-1);
  const [steps, setSteps] = useState(80);
  const lrGd = 10 ** logLr * (fn === 'rosen' ? 0.004 : 1);
  const lrAdam = 10 ** logAdam;
  const contours = useMemo(() => contourSegments((x, y) => F.f([x, y]), F.view, F.levels, 90, 70), [fn]);
  const paths = OPTS.map((o) => {
    const path = optimizePath(F.f, F.g, F.start, o.id, o.id === 'adam' ? lrAdam : o.id === 'momentum' ? lrGd * 0.1 : lrGd, steps);
    return { ...o, path, end: F.f(path.at(-1)!) };
  });
  const clip = (p: number[]) => [Math.max(F.view.xmin - 1, Math.min(F.view.xmax + 1, p[0])), Math.max(F.view.ymin - 1, Math.min(F.view.ymax + 1, p[1]))];
  return (
    <SimFigure title="Оптимизаторы: GD, momentum, Adam" controls={
      <div className="sim-controls-col">
        <Toggle value={fn} onChange={(v) => setFn(v as FnId)} options={[{ value: 'ravine', label: 'овраг' }, { value: 'rosen', label: 'Розенброк' }]} />
        <Slider label="η для GD и momentum" value={logLr} min={-2} max={0} step={0.05} onChange={setLogLr} format={(v) => fmt(10 ** v * (fn === 'rosen' ? 0.004 : 1), 2)} />
        <Slider label="η для Adam" value={logAdam} min={-2.5} max={0} step={0.05} onChange={setLogAdam} format={(v) => fmt(10 ** v, 2)} />
        <Slider label="шагов" value={steps} min={5} max={400} step={5} onChange={setSteps} />
        <div className="muted small">
          На овраге поперёк круто (λ = 4), вдоль полого (λ = 0,1): GD с η близким к 2/4 = 0,5 скачет от стенки к стенке и еле ползёт вдоль дна, с большим η — улетает.
          Momentum (μ = 0,9) берёт η·(1 − μ): накопленная скорость v ≈ g/(1 − μ), так что шаг сравним с GD. Он гасит колебания поперёк и разгоняется вдоль дна, а при большом η перелетает и возвращается. Adam нормирует шаг по каждой координате — идёт почти прямо.
          Розенброк — узкий изогнутый овраг с минимумом в (1, 1): классический тест оптимизаторов.
        </div>
      </div>
    } readouts={<>
      {paths.map((p) => <Readout key={p.id} label={`${p.title}: f в конце`} value={Number.isFinite(p.end) && p.end < 1e8 ? fmt(p.end, 3) : 'разошёлся'} />)}
    </>}>
      <Plot2D view={F.view} W={600} H={fn === 'rosen' ? 380 : 280} label={`Линии уровня: ${F.title}, траектории оптимизаторов`}>
        {contours.map((s, i) => <Polyline key={i} pts={s} color="muted" width={1} opacity={0.55} />)}
        <Dot p={F.min} r={5} color="accent" label="минимум" />
        {paths.map((p) => <Polyline key={p.id} pts={p.path.map(clip)} color={p.color} width={2} />)}
        {paths.map((p) => <Dot key={`e${p.id}`} p={clip(p.path.at(-1)!)} r={5} color={p.color} />)}
        <Dot p={F.start} r={5} color="violet" label="старт" />
      </Plot2D>
      <div className="muted small cv-legend"><span className="text-red">— GD</span> <span className="text-yellow">— momentum</span> <span className="text-green">— Adam</span></div>
    </SimFigure>
  );
}
