import { useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { line1d } from '../ml/datasets';
import { gdStep, maxStableLr, mse, normalEquation, predict, type LinModel } from '../ml/linreg';
import { SimFrame, Readout, Slider, fmt, useLatest } from '../three/SimFrame';
import { COLORS, mat, makeAxes, makeLabel, v3 } from '../three/stage';

const W_RANGE: [number, number] = [-1.5, 3.5];
const B_RANGE: [number, number] = [-3, 5];
const GRID = 60;
const Z_SCALE = 3.2;

/** 🧊 Поверхность MSE(w, b) — «чаша» — и шаги градиентного спуска по ней; кнопка «нормальное уравнение» прыгает сразу в дно. */
export default function LossSurfaceSim() {
  const data = useMemo(() => line1d(21, 25, 1.2, 1.0, 0.8, -2, 3), []);
  const X = useMemo(() => data.x.map((v) => [v]), [data]);
  const best = useMemo(() => normalEquation(X, data.y), [X, data.y]);
  const lrMax = useMemo(() => maxStableLr(X), [X]);
  const loss = (w: number, b: number) => mse(data.y, predict(X, { w: [w], b }));
  const zMax = Math.max(loss(W_RANGE[0], B_RANGE[0]), loss(W_RANGE[1], B_RANGE[0]), loss(W_RANGE[0], B_RANGE[1]), loss(W_RANGE[1], B_RANGE[1]));
  // мировые координаты сцены: центр — минимум
  const toScene = (w: number, b: number, l: number) => v3([(w - best.w[0]) * 1.4, (b - best.b) * 0.6, Math.min(l / zMax, 1.2) * Z_SCALE - 1.6]);

  const [lrRel, setLrRel] = useState(0.6);
  const [path, setPath] = useState<LinModel[]>([{ w: [-1.2], b: 4.5 }]);
  const [playing, setPlaying] = useState(false);
  const pathRef = useLatest(path);
  const playRef = useLatest(playing);
  const lrRef = useLatest(lrRel * lrMax);
  const acc = useRef(0);
  const cur = path[path.length - 1];

  const setup = (stage: { scene: THREE.Scene }) => {
    // поверхность
    const geo = new THREE.PlaneGeometry(1, 1, GRID, GRID);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors: number[] = [];
    const c = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const u = pos.getX(i) + 0.5;
      const v = pos.getY(i) + 0.5;
      const w = W_RANGE[0] + (W_RANGE[1] - W_RANGE[0]) * u;
      const b = B_RANGE[0] + (B_RANGE[1] - B_RANGE[0]) * v;
      const l = loss(w, b);
      const p = toScene(w, b, l);
      pos.setXYZ(i, p.x, p.y, p.z);
      c.setHSL(0.62 - 0.55 * Math.min(1, Math.sqrt(l / zMax)), 0.75, 0.5);
      colors.push(c.r, c.g, c.b);
    }
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    const surf = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.7, transparent: true, opacity: 0.88 }));
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ color: 0x0f1420, transparent: true, opacity: 0.18 }));
    stage.scene.add(surf, wire);
    const axes = makeAxes(0.01);
    axes.visible = false;
    const lw = makeLabel('w', '#8d98b3', 0.35);
    lw.position.copy(toScene(W_RANGE[1] + 0.3, best.b, 0).setY(-1.6));
    const lb = makeLabel('b', '#8d98b3', 0.35);
    lb.position.copy(toScene(best.w[0], B_RANGE[1] + 0.6, 0).setY(-1.6));
    stage.scene.add(axes, lw, lb);
    // минимум
    const minDot = new THREE.Mesh(new THREE.SphereGeometry(0.09, 20, 14), mat(COLORS.green, { emissive: COLORS.green, emissiveIntensity: 0.5 }));
    minDot.position.copy(toScene(best.w[0], best.b, loss(best.w[0], best.b)));
    stage.scene.add(minDot);
    // траектория
    const lineGeo = new THREE.BufferGeometry();
    const line = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: COLORS.yellow }));
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.11, 20, 14), mat(COLORS.yellow, { emissive: COLORS.yellow, emissiveIntensity: 0.6 }));
    const dots = new THREE.Group();
    stage.scene.add(line, ball, dots);
    let lastRef: LinModel[] | null = null;
    const dotGeo = new THREE.SphereGeometry(0.045, 10, 8);
    const dotMat = mat(COLORS.yellow);
    const redraw = () => {
      const p = pathRef.current;
      const pts = p.map((m) => toScene(m.w[0], m.b, loss(m.w[0], m.b)).add(new THREE.Vector3(0, 0.03, 0)));
      lineGeo.setFromPoints(pts);
      dots.clear();
      pts.forEach((q) => { const d = new THREE.Mesh(dotGeo, dotMat); d.position.copy(q); dots.add(d); });
      ball.position.copy(pts[pts.length - 1]);
    };
    return {
      frame: (dt: number) => {
        if (playRef.current) {
          acc.current += dt;
          if (acc.current > 0.35) {
            acc.current = 0;
            const p = pathRef.current;
            const last = p[p.length - 1];
            if (p.length < 80 && Math.abs(last.w[0]) < 50) setPath([...p, gdStep(X, data.y, last, lrRef.current)]);
            else setPlaying(false);
          }
        }
        if (pathRef.current !== lastRef) { lastRef = pathRef.current; redraw(); }
      },
    };
  };
  const l = loss(cur.w[0], cur.b);
  return (
    <SimFrame title="Поверхность потерь MSE(w, b) и градиентный спуск" stage={{ cameraPosition: [5.5, 4.2, 6.5], target: [0, -0.6, 0] }} setup={setup} animated height={400}
      controls={
        <div className="sim-controls-col">
          <Slider label="η / η_max" value={lrRel} min={0.05} max={1.1} step={0.01} onChange={setLrRel} format={(v) => fmt(v, 3)} />
          <div className="row">
            <button type="button" className="btn small-btn primary" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ стоп' : '▶ спуск'}</button>
            <button type="button" className="btn small-btn" onClick={() => setPath((p) => [...p, gdStep(X, data.y, p[p.length - 1], lrRel * lrMax)])}>шаг</button>
            <button type="button" className="btn small-btn" onClick={() => { setPlaying(false); setPath([{ w: [-1.2], b: 4.5 }]); }}>↺</button>
          </div>
          <button type="button" className="btn small-btn" onClick={() => { setPlaying(false); setPath((p) => [...p, best]); }}>Нормальное уравнение: сразу в минимум</button>
          <div className="muted small">Цвет — высота (MSE). Чаша вытянута: по w склон круче, чем по b. Поставь η/η_max ближе к 1 — траектория начнёт качаться поперёк оврага; больше 1 — улетит.</div>
        </div>
      }
      readouts={<>
        <Readout label="шаг" value={path.length - 1} />
        <Readout label="w, b" value={`${fmt(cur.w[0])}; ${fmt(cur.b)}`} />
        <Readout label="MSE" value={fmt(l, 4)} />
        <Readout label="минимум MSE" value={fmt(loss(best.w[0], best.b), 4)} />
      </>}
    />
  );
}
