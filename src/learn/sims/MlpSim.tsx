import { useMemo, useRef, useState } from 'react';
import { Rng } from '../../lib/random';
import { gaussian, moons } from '../ml/datasets';
import { backward, flatten, flattenGrads, forward, initNet, makeOptimizer, netLoss, optStep, predictProba, unflatten, type Act, type Net, type OptState } from '../ml/nn';
import { Readout, Slider, Toggle, fmt } from './controls';
import { Dot, LineABC, Plot2D, Polyline, SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';
import { ProbaHeat } from './treeViz';

type DataId = 'xor' | 'circles' | 'moons';

function makeData(id: DataId) {
  const rng = new Rng(21);
  const X: number[][] = [];
  const y: number[] = [];
  if (id === 'xor') {
    for (const [cx, cy] of [[-1, -1], [1, 1], [-1, 1], [1, -1]]) for (let i = 0; i < 25; i++) { X.push([cx + 0.35 * gaussian(rng), cy + 0.35 * gaussian(rng)]); y.push(cx * cy > 0 ? 0 : 1); }
  } else if (id === 'circles') {
    for (let i = 0; i < 120; i++) { const inner = i % 2; const r = inner ? 0.7 : 1.6; const t = 2 * Math.PI * rng.next(); X.push([r * Math.cos(t) + 0.15 * gaussian(rng), r * Math.sin(t) + 0.15 * gaussian(rng)]); y.push(inner); }
  } else {
    const m = moons(3, 120, 0.15);
    m.X.forEach((p, i) => { X.push([1.6 * (p[0] - 0.5), 1.6 * (p[1] - 0.25)]); y.push(m.y[i]); });
  }
  return { X, y };
}

const VIEW = { xmin: -2.4, xmax: 2.4, ymin: -2.2, ymax: 2.2 };

/** Песочница MLP: число скрытых нейронов (0 — логрегрессия), активация, обучение Adam в реальном времени. */
export default function MlpSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [data, setData] = useState<DataId>('xor');
  const [hidden, setHidden] = useState(4);
  const [actName, setAct] = useState<Act>('tanh');
  const [seed, setSeed] = useState(1);
  const [playing, setPlaying] = useState(!reduced);
  const D = useMemo(() => makeData(data), [data]);
  const fresh = (): { net: Net; opt: OptState; losses: number[]; epoch: number } => {
    const net = initNet(hidden ? [2, hidden, 1] : [2, 1], actName, 'sigmoid', seed);
    return { net, opt: makeOptimizer('adam', 0.03, flatten(net).length), losses: [netLoss(net, D.X, D.y)], epoch: 0 };
  };
  const [st, setSt] = useState(fresh);
  const key = `${data}|${hidden}|${actName}|${seed}`;
  const keyRef = useRef(key);
  if (keyRef.current !== key) { keyRef.current = key; setSt(fresh()); }
  useTicker(playing, visible, 60, () => setSt((s) => {
    if (s.epoch >= 3000) return s;
    let { net, opt } = s;
    const losses = [...s.losses];
    for (let k = 0; k < 10; k++) {
      const g = flattenGrads(backward(net, D.X, D.y, forward(net, D.X)));
      const r = optStep(opt, flatten(net), g);
      opt = r.s;
      net = unflatten(net, r.p);
    }
    losses.push(netLoss(net, D.X, D.y));
    return { net, opt, losses, epoch: s.epoch + 10 };
  }));
  const P = predictProba(st.net, D.X);
  const acc = P.filter((r, i) => (r[0] > 0.5 ? 1 : 0) === D.y[i]).length / D.y.length;
  const heat = useMemo(() => <ProbaHeat proba={(a, b) => predictProba(st.net, [[a, b]])[0][0]} nx={48} ny={40} />, [st.net]);
  const lines = hidden > 0 && hidden <= 8 ? st.net.W[0][0].map((_, j) => [st.net.W[0][0][j], st.net.W[0][1][j], -st.net.b[0][j]]) : [];
  const lmax = Math.max(0.8, ...st.losses.slice(0, 3));
  return (
    <SimFigure title="MLP: скрытый слой строит новые признаки" controls={
      <div className="sim-controls-col" ref={ref}>
        <Toggle value={data} onChange={(v) => setData(v as DataId)} options={[{ value: 'xor', label: 'XOR' }, { value: 'circles', label: 'кольца' }, { value: 'moons', label: 'полумесяцы' }]} />
        <Slider label="нейронов в скрытом слое (0 — логрегрессия)" value={hidden} min={0} max={16} step={1} onChange={setHidden} />
        <Toggle value={actName} onChange={(v) => setAct(v as Act)} options={[{ value: 'tanh', label: 'tanh' }, { value: 'relu', label: 'ReLU' }, { value: 'sigmoid', label: 'sigmoid' }]} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Обучать'}</button>
          <button type="button" className="btn small-btn" onClick={() => setSeed((s) => s + 1)}>↺ новые веса</button>
        </div>
        <div className="muted small">
          Обучение — Adam (η = 0,03), полный батч. Фон — вероятность зелёного класса. При 0 нейронов это логистическая регрессия: одна прямая, XOR и кольца не решаются.
          Пунктиры — прямые w·x + b = 0 нейронов скрытого слоя (до 8): каждый нейрон «режет» плоскость, а выходной нейрон комбинирует эти разрезы.
          Иногда обучение застревает в локальном минимуме — нажми «новые веса».
        </div>
      </div>
    } readouts={<>
      <Readout label="эпоха" value={st.epoch} />
      <Readout label="лосс (BCE)" value={fmt(st.losses.at(-1)!, 3)} />
      <Readout label="accuracy" value={fmt(acc, 3)} />
      <Readout label="параметров" value={flatten(st.net).length} />
    </>}>
      <div className="twin-plots">
        <div>
          <div className="plot-caption">граница решений</div>
          <Plot2D view={VIEW} W={360} H={330} label="Граница решений MLP" grid={false}>
            {heat}
            {lines.map(([a, b, c], j) => <LineABC key={j} a={a} b={b} c={c} color="muted" width={1.2} dashed />)}
            {D.X.map((p, i) => <Dot key={i} p={p} r={3.5} color={D.y[i] ? 'green' : 'red'} />)}
          </Plot2D>
        </div>
        <div>
          <div className="plot-caption">лосс по эпохам</div>
          <Plot2D view={{ xmin: 0, xmax: 3000, ymin: 0, ymax: lmax }} W={240} H={330} label="Кривая лосса" ticks xLabel="эпоха">
            <Polyline pts={st.losses.map((v, i) => [i * 10, v])} color="yellow" width={2} />
          </Plot2D>
        </div>
      </div>
    </SimFigure>
  );
}
