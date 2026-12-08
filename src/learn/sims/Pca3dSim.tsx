import { useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { Rng } from '../../lib/random';
import { gaussian } from '../ml/datasets';
import { pcaFit, type PcaModel } from '../ml/classic';
import { SimFrame, Readout, Slider, fmt, useLatest } from '../three/SimFrame';
import { Arrow, COLORS, makeLabel, makePlane, mat, setPlane, v3 } from '../three/stage';

const N = 160;
// латентные координаты и фиксированный поворот — облако «лепёшкой», наклонённое к осям
const LATENT = (() => {
  const rng = new Rng(7);
  return Array.from({ length: N }, () => [gaussian(rng), gaussian(rng), gaussian(rng)]);
})();
const R = (() => {
  const a = 0.6;
  const b = -0.45;
  const c = 0.35;
  const Rz = [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]];
  const Rx = [[1, 0, 0], [0, Math.cos(b), -Math.sin(b)], [0, Math.sin(b), Math.cos(b)]];
  const Ry = [[Math.cos(c), 0, Math.sin(c)], [0, 1, 0], [-Math.sin(c), 0, Math.cos(c)]];
  const mul = (A: number[][], B: number[][]) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
  return mul(mul(Rz, Rx), Ry);
})();

function makeData(s3: number) {
  const s = [1.5, 0.85, s3];
  return LATENT.map((z) => R.map((row) => row.reduce((acc, v, k) => acc + v * s[k] * z[k], 0)));
}

/** Стартовый ракурс: смотрим на «лепёшку» сверху-сбоку, а не с ребра. */
const CAMERA = (() => {
  const { components: [c1, c2, c3] } = pcaFit(makeData(0.3));
  const d = v3(c3.map((v, j) => 0.5 * v + 0.7 * c2[j] + 0.4 * c1[j])).normalize().multiplyScalar(8);
  if (d.y < 0) d.multiplyScalar(-1);
  return [d.x, d.y, d.z] as [number, number, number];
})();

/** 🧊 PCA в 3D: облако, оси главных компонент (длина 2√λ) и проекция на плоскость PC1–PC2. */
export default function Pca3dSim() {
  const [s3, setS3] = useState(0.3);
  const [project, setProject] = useState(false);
  const X = useMemo(() => makeData(s3), [s3]);
  const model = useMemo(() => pcaFit(X), [X]);
  const dataRef = useLatest({ X, model });
  const projRef = useLatest(project);
  const t = useRef(0);

  const setup = (stage: { scene: THREE.Scene }) => {
    const geo = new THREE.SphereGeometry(0.05, 10, 8);
    const dots = new THREE.InstancedMesh(geo, mat(COLORS.accent, { emissive: COLORS.accent, emissiveIntensity: 0.25 }), N);
    const arrows = [COLORS.green, COLORS.violet, COLORS.red].map((c) => new Arrow(c, 0.035));
    const labels = ['PC1', 'PC2', 'PC3'].map((s, i) => makeLabel(s, ['#3ecf8e', '#8f7cff', '#ff6b6b'][i], 0.32));
    const plane = makePlane(COLORS.yellow, 7, 0.14);
    stage.scene.add(dots, plane, ...arrows, ...labels);
    const m4 = new THREE.Matrix4();
    let last: { X: number[][]; model: PcaModel } | null = null;
    let lastT = -1;
    return {
      frame: (dt: number) => {
        const target = projRef.current ? 1 : 0;
        t.current += Math.sign(target - t.current) * Math.min(Math.abs(target - t.current), dt * 0.8);
        const d = dataRef.current;
        if (d === last && t.current === lastT) return;
        last = d;
        lastT = t.current;
        const { mean, components, explainedVariance } = d.model;
        const n3 = components[2];
        d.X.forEach((x, i) => {
          const c = x.map((v, j) => v - mean[j]);
          const h = c.reduce((s, v, j) => s + v * n3[j], 0) * t.current;
          m4.setPosition(v3(c.map((v, j) => v - h * n3[j])));
          dots.setMatrixAt(i, m4);
        });
        dots.instanceMatrix.needsUpdate = true;
        components.forEach((c, j) => {
          const len = 2 * Math.sqrt(explainedVariance[j]);
          arrows[j].setVector(v3(c).multiplyScalar(len));
          labels[j].position.copy(v3(c).multiplyScalar(len + 0.35));
        });
        setPlane(plane, n3, 0);
      },
    };
  };
  const evr = model.explainedVarianceRatio;
  return (
    <SimFrame title="PCA в 3D: главные оси облака" stage={{ cameraPosition: CAMERA, target: [0, 0, 0] }} setup={setup} animated height={400}
      controls={
        <div className="sim-controls-col">
          <Slider label="толщина облака по третьей оси" value={s3} min={0.05} max={1.2} step={0.01} onChange={setS3} />
          <button type="button" className={project ? 'btn small-btn primary' : 'btn small-btn'} onClick={() => setProject((p) => !p)}>
            {project ? '↺ вернуть в 3D' : 'спроецировать на PC1–PC2'}
          </button>
          <div className="muted small">
            Покрути облако мышью или трекпадом. Стрелки — собственные векторы ковариации, длина 2√λ: PC1 вдоль самого вытянутого направления, PC3 — поперёк «лепёшки».
            Проекция на плоскость PC1–PC2 убирает только разброс вдоль PC3 — его доля и есть потерянная информация. Сделай облако толще — потеря вырастет, и третья компонента станет нужна.
          </div>
        </div>
      }
      readouts={<>
        <Readout label="доли PC1 / PC2 / PC3" value={`${fmt(evr[0], 3)} / ${fmt(evr[1], 3)} / ${fmt(evr[2], 3)}`} />
        <Readout label="сохранено двумя компонентами" value={`${fmt((evr[0] + evr[1]) * 100, 3)}%`} />
      </>}
    />
  );
}
