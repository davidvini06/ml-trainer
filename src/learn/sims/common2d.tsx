import { createContext, useContext, useEffect, useRef, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { Formula } from '../../components/RichText';

/** Рамка 2D/HTML-модели: заголовок, сцена, панель управления, показания. */
export function SimFigure({ title, badge = '2D', children, controls, readouts, hint }: {
  title: string;
  badge?: string;
  children: ReactNode;
  controls?: ReactNode;
  readouts?: ReactNode;
  hint?: string;
}) {
  return (
    <figure className="sim">
      <figcaption className="sim-title"><span className="sim-badge">{badge}</span> {title}</figcaption>
      <div className={`sim-body ${controls ? '' : 'single'}`}>
        <div className="sim-canvas-wrap">
          <div className="sim-2d">{children}</div>
          {hint && <div className="muted small sim-hint2">{hint}</div>}
          {readouts && <div className="sim-readouts">{readouts}</div>}
        </div>
        {controls && <div className="sim-controls">{controls}</div>}
      </div>
    </figure>
  );
}

export interface View {
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
}

interface PlotCtx {
  sx: (x: number) => number;
  sy: (y: number) => number;
  view: View;
  W: number;
  H: number;
  toWorld: (clientX: number, clientY: number) => [number, number];
}

const Ctx = createContext<PlotCtx | null>(null);
export const usePlot = () => useContext(Ctx)!;

/** «Красивый» шаг сетки: 1, 2 или 5 × 10^k, чтобы линий было не больше ~maxLines. */
export function niceStep(range: number, maxLines = 12): number {
  const raw = range / maxLines;
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

const tickText = (v: number) => {
  const r = Math.abs(v) < 1e-9 ? 0 : Number(v.toPrecision(4));
  return String(r).replace('.', ',').replace('-', '−');
};

/**
 * Декартова плоскость в SVG: сетка, оси, подписи делений. Дети рисуют в мировых координатах через usePlot().
 * ticks — подписывать деления (по краям области), xLabel/yLabel — названия осей.
 */
export function Plot2D({ view, W = 560, H = 380, children, grid = true, label, ticks = false, xLabel, yLabel, onPointerDown }: {
  view: View; W?: number; H?: number; children: ReactNode; grid?: boolean; label: string; ticks?: boolean; xLabel?: string; yLabel?: string;
  onPointerDown?: (world: [number, number], e: PointerEvent<SVGSVGElement>) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const sx = (x: number) => ((x - view.xmin) / (view.xmax - view.xmin)) * W;
  const sy = (y: number) => H - ((y - view.ymin) / (view.ymax - view.ymin)) * H;
  const toWorld = (cx: number, cy: number): [number, number] => {
    const r = svg.current!.getBoundingClientRect();
    const px = ((cx - r.left) / r.width) * W;
    const py = ((cy - r.top) / r.height) * H;
    return [view.xmin + (px / W) * (view.xmax - view.xmin), view.ymin + ((H - py) / H) * (view.ymax - view.ymin)];
  };
  const lines: ReactNode[] = [];
  const labels: ReactNode[] = [];
  const stepX = niceStep(view.xmax - view.xmin);
  const stepY = niceStep(view.ymax - view.ymin, 10);
  if (grid) {
    for (let k = Math.ceil(view.xmin / stepX); k * stepX <= view.xmax + 1e-9; k++) {
      const x = k * stepX;
      lines.push(<line key={`x${k}`} x1={sx(x)} x2={sx(x)} y1={0} y2={H} className={k === 0 ? 'axis' : 'gridline'} />);
      if (ticks) labels.push(<text key={`tx${k}`} x={sx(x) + 3} y={H - 4} className="tick-label">{tickText(x)}</text>);
    }
    for (let k = Math.ceil(view.ymin / stepY); k * stepY <= view.ymax + 1e-9; k++) {
      const y = k * stepY;
      lines.push(<line key={`y${k}`} y1={sy(y)} y2={sy(y)} x1={0} x2={W} className={k === 0 ? 'axis' : 'gridline'} />);
      if (ticks && k * stepY > view.ymin + stepY * 0.3) labels.push(<text key={`ty${k}`} x={4} y={sy(y) - 3} className="tick-label">{tickText(y)}</text>);
    }
  }
  return (
    <svg ref={svg} className="plot2d" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}
      onPointerDown={onPointerDown ? (e) => { if ((e.target as Element).classList.contains('handle')) return; onPointerDown(toWorld(e.clientX, e.clientY), e); } : undefined}>
      <defs>
        {['accent', 'violet', 'red', 'green', 'yellow', 'muted'].map((c) => (
          <marker key={c} id={`arrow-${c}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className={`fill-${c}`} />
          </marker>
        ))}
      </defs>
      {lines}
      {labels}
      {xLabel && <text x={W - 6} y={H - 18} textAnchor="end" className="axis-label">{xLabel}</text>}
      {yLabel && <text x={8} y={16} className="axis-label">{yLabel}</text>}
      <Ctx.Provider value={{ sx, sy, view, W, H, toWorld }}>{children}</Ctx.Provider>
    </svg>
  );
}

/** Ломаная по точкам (мировые координаты); точки вне окна по y обрезаются клипом SVG. */
export function Polyline({ pts, color = 'accent', width = 2.5, dashed, opacity = 1 }: { pts: number[][]; color?: string; width?: number; dashed?: boolean; opacity?: number }) {
  const { sx, sy } = usePlot();
  const d = pts.filter((p) => Number.isFinite(p[1])).map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join('');
  return <path d={d} fill="none" className={`stroke-${color}`} strokeWidth={width} strokeDasharray={dashed ? '7 5' : undefined} opacity={opacity} strokeLinejoin="round" />;
}

/** График функции y = f(x) по окну. */
export function FnPlot({ f, color = 'accent', width = 2.5, samples = 240, dashed, from, to }: { f: (x: number) => number; color?: string; width?: number; samples?: number; dashed?: boolean; from?: number; to?: number }) {
  const { view } = usePlot();
  const a = from ?? view.xmin;
  const b = to ?? view.xmax;
  const span = view.ymax - view.ymin;
  const pts: number[][] = [];
  for (let i = 0; i <= samples; i++) {
    const x = a + ((b - a) * i) / samples;
    const y = f(x);
    pts.push([x, Number.isFinite(y) ? Math.max(view.ymin - span, Math.min(view.ymax + span, y)) : NaN]);
  }
  return <Polyline pts={pts} color={color} width={width} dashed={dashed} />;
}

export function Arrow2D({ from = [0, 0], to, color = 'accent', label, width = 2.5 }: { from?: number[]; to: number[]; color?: string; label?: string; width?: number }) {
  const { sx, sy } = usePlot();
  return (
    <g>
      <line x1={sx(from[0])} y1={sy(from[1])} x2={sx(to[0])} y2={sy(to[1])} className={`stroke-${color}`} strokeWidth={width} markerEnd={`url(#arrow-${color})`} />
      {label && <text x={sx(to[0]) + 8} y={sy(to[1]) - 8} className={`fill-${color} svg-label`}>{label}</text>}
    </g>
  );
}

export function Poly({ pts, color = 'accent', opacity = 0.25, dashed }: { pts: number[][]; color?: string; opacity?: number; dashed?: boolean }) {
  const { sx, sy } = usePlot();
  return <polygon points={pts.map((p) => `${sx(p[0])},${sy(p[1])}`).join(' ')} className={`fill-${color} stroke-${color}`} fillOpacity={opacity} strokeWidth={1.5} strokeDasharray={dashed ? '6 4' : undefined} />;
}

/** Прямая a·x + b·y = c, обрезанная по окну. */
export function LineABC({ a, b, c, color = 'accent', width = 2.5, dashed }: { a: number; b: number; c: number; color?: string; width?: number; dashed?: boolean }) {
  const { sx, sy, view } = usePlot();
  let p1: number[];
  let p2: number[];
  if (Math.abs(b) > Math.abs(a)) {
    p1 = [view.xmin, (c - a * view.xmin) / b];
    p2 = [view.xmax, (c - a * view.xmax) / b];
  } else if (Math.abs(a) > 1e-12) {
    p1 = [(c - b * view.ymin) / a, view.ymin];
    p2 = [(c - b * view.ymax) / a, view.ymax];
  } else return null;
  return <line x1={sx(p1[0])} y1={sy(p1[1])} x2={sx(p2[0])} y2={sy(p2[1])} className={`stroke-${color}`} strokeWidth={width} strokeDasharray={dashed ? '8 6' : undefined} />;
}

export function Dot({ p, color = 'yellow', r = 5, label }: { p: number[]; color?: string; r?: number; label?: string }) {
  const { sx, sy } = usePlot();
  return (
    <g>
      <circle cx={sx(p[0])} cy={sy(p[1])} r={r} className={`fill-${color}`} />
      {label && <text x={sx(p[0]) + 9} y={sy(p[1]) - 9} className={`fill-${color} svg-label`}>{label}</text>}
    </g>
  );
}

/**
 * Перетаскиваемая точка: мышь/трекпад (pointer events) или клавиатура (Tab до точки, стрелки — шаг 0,5; с Shift — 0,1).
 * snap — шаг привязки при перетаскивании.
 */
export function Handle({ p, onChange, color = 'accent', label, snap = 0.5 }: { p: number[]; onChange: (p: number[]) => void; color?: string; label: string; snap?: number }) {
  const { sx, sy, toWorld } = usePlot();
  const dragging = useRef(false);
  const round = (v: number) => Math.round(v / snap) * snap;
  const onDown = (e: PointerEvent<SVGCircleElement>) => {
    dragging.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onMove = (e: PointerEvent<SVGCircleElement>) => {
    if (!dragging.current) return;
    const [x, y] = toWorld(e.clientX, e.clientY);
    onChange([round(x), round(y)]);
  };
  const onKey = (e: KeyboardEvent<SVGCircleElement>) => {
    const step = e.shiftKey ? 0.1 : 0.5;
    const d: Record<string, number[]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    const v = d[e.key];
    if (!v) return;
    e.preventDefault();
    onChange([Math.round((p[0] + v[0]) * 10) / 10, Math.round((p[1] + v[1]) * 10) / 10]);
  };
  return (
    <circle
      cx={sx(p[0])} cy={sy(p[1])} r={9}
      className={`handle fill-${color}`}
      tabIndex={0}
      role="slider"
      aria-label={`${label}: перетащите или двигайте стрелками`}
      aria-valuetext={`(${p[0]}; ${p[1]})`}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={() => { dragging.current = false; }}
      onKeyDown={onKey}
    />
  );
}

/** Матрица в KaTeX. */
export function MatrixTex({ tex }: { tex: string }) {
  return <Formula tex={tex} display={false} />;
}

/** Кнопки «шаг назад / вперёд» + клавиши ← → (когда фокус внутри модели). */
export function Stepper({ step, count, onStep, labels }: { step: number; count: number; onStep: (s: number) => void; labels?: string[] }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current?.closest('figure');
    if (!el) return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return;
      if (e.key === 'ArrowRight' && step < count - 1) { e.preventDefault(); onStep(step + 1); }
      if (e.key === 'ArrowLeft' && step > 0) { e.preventDefault(); onStep(step - 1); }
    };
    el.addEventListener('keydown', onKey);
    return () => el.removeEventListener('keydown', onKey);
  }, [step, count, onStep]);
  return (
    <div className="stepper" ref={ref}>
      <button type="button" className="btn small-btn" disabled={step === 0} onClick={() => onStep(step - 1)}>← шаг назад</button>
      <span className="stepper-pos">{step + 1} / {count}{labels?.[step] ? ` · ${labels[step]}` : ''}</span>
      <button type="button" className="btn small-btn primary" disabled={step >= count - 1} onClick={() => onStep(step + 1)}>шаг вперёд →</button>
      <button type="button" className="btn small-btn" disabled={step === 0} onClick={() => onStep(0)}>↺</button>
    </div>
  );
}

/** Ползунок для числа с шагом (компактный, для элементов матрицы). */
export function NumSlider({ label, value, min, max, step, onChange }: { label: ReactNode; value: number; min: number; max: number; step: number; onChange: (v: number) => void }) {
  return (
    <label className="slider">
      <span className="slider-top"><span className="slider-label">{label}</span><span className="slider-value">{Number(value.toFixed(2)).toString().replace('.', ',').replace('-', '−')}</span></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}
