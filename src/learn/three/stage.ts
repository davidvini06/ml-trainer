import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export interface StageOptions {
  cameraPosition: [number, number, number];
  target?: [number, number, number];
  fov?: number;
  grid?: boolean;
}

export interface Stage {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
  resetView: () => void;
  dispose: () => void;
}

export const COLORS = {
  accent: 0x6ea8fe,
  violet: 0x8f7cff,
  red: 0xff6b6b,
  green: 0x3ecf8e,
  yellow: 0xf5b942,
  metal: 0xb8c2d6,
  dim: 0x2c3850,
  text: 0xe6eaf2,
};

/** Создаёт сцену с камерой, светом, сеткой и управлением мышью/пальцем. */
export function createStage(container: HTMLElement, opts: StageOptions): Stage {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(opts.fov ?? 40, 1, 0.01, 200);
  const target = new THREE.Vector3(...(opts.target ?? [0, 0, 0]));
  const home = new THREE.Vector3(...opts.cameraPosition);
  camera.position.copy(home);

  scene.add(new THREE.HemisphereLight(0xdde6ff, 0x1a2233, 1.4));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(4, 8, 6);
  scene.add(sun);

  if (opts.grid !== false) {
    const grid = new THREE.GridHelper(20, 40, COLORS.dim, 0x1c2536);
    grid.position.y = -2;
    scene.add(grid);
  }

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(target);
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.minDistance = 2;
  controls.maxDistance = 30;
  controls.update();

  const resize = () => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (w === 0 || h === 0) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // сцены скомпонованы под широкий кадр (≈1,6:1); на узком экране расширяем угол,
    // чтобы по горизонтали влезало столько же, а не обрезались края
    const baseFov = opts.fov ?? 40;
    const halfH = Math.atan(Math.tan((baseFov * Math.PI) / 360) * 1.6);
    const needed = (2 * Math.atan(Math.tan(halfH) / camera.aspect) * 180) / Math.PI;
    camera.fov = Math.min(80, Math.max(baseFov, needed));
    camera.updateProjectionMatrix();
  };
  const ro = new ResizeObserver(resize);
  ro.observe(container);
  resize();

  return {
    scene,
    camera,
    renderer,
    controls,
    resetView: () => {
      camera.position.copy(home);
      controls.target.copy(target);
      controls.update();
    },
    dispose: () => {
      ro.disconnect();
      controls.dispose();
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        mesh.geometry?.dispose();
        const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else mat?.dispose();
      });
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}

// ---------- примитивы ----------

export function mat(color: number, opts: Partial<THREE.MeshStandardMaterialParameters> = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.15, ...opts });
}

/** Пружина вдоль оси X длиной 1 (растягивается через scale.x — витки растягиваются вместе с ней). */
export function makeSpring(turns = 14, radius = 0.18, wire = 0.025, color = COLORS.metal): THREE.Mesh {
  const pts: THREE.Vector3[] = [];
  const n = turns * 24;
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const a = t * turns * Math.PI * 2;
    pts.push(new THREE.Vector3(t, Math.cos(a) * radius, Math.sin(a) * radius));
  }
  const geo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), n, wire, 6, false);
  return new THREE.Mesh(geo, mat(color, { metalness: 0.6, roughness: 0.3 }));
}

/** Стрелка из цилиндра и конуса; длину и направление меняет setVector. */
export class Arrow extends THREE.Group {
  private shaft: THREE.Mesh;
  private head: THREE.Mesh;
  private headLen: number;

  constructor(color: number, thickness = 0.03) {
    super();
    this.headLen = thickness * 4;
    this.shaft = new THREE.Mesh(new THREE.CylinderGeometry(thickness, thickness, 1, 10), mat(color, { emissive: color, emissiveIntensity: 0.25 }));
    this.head = new THREE.Mesh(new THREE.ConeGeometry(thickness * 2.4, this.headLen, 14), mat(color, { emissive: color, emissiveIntensity: 0.25 }));
    this.add(this.shaft, this.head);
  }

  /** Вектор v из начала группы. */
  setVector(v: THREE.Vector3) {
    const len = v.length();
    this.visible = len > 1e-4;
    if (!this.visible) return;
    const head = Math.min(this.headLen, len * 0.5);
    const shaftLen = len - head;
    this.shaft.scale.set(1, Math.max(shaftLen, 1e-4), 1);
    this.shaft.position.set(0, shaftLen / 2, 0);
    this.head.scale.set(1, head / this.headLen, 1);
    this.head.position.set(0, shaftLen + head / 2, 0);
    this.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.clone().normalize());
  }
}

/** Плоская текстовая подпись (спрайт). */
export function makeLabel(text: string, color = '#e6eaf2', scale = 0.5): THREE.Sprite {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  const font = '600 48px system-ui, sans-serif';
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  canvas.width = w;
  canvas.height = 64;
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 8, 34);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  sprite.scale.set((scale * w) / 64, scale, 1);
  sprite.renderOrder = 10;
  return sprite;
}

// ---------- математические примитивы (координаты задачи: z вверх) ----------

/** Точка задачи (x, y, z) → сцена three.js (y вверх). Ориентация сохраняется (правая тройка). */
export function v3(p: readonly number[]): THREE.Vector3 {
  return new THREE.Vector3(p[0], p[2] ?? 0, -p[1]);
}

/** Тонкий цилиндр между двумя точками (виден лучше, чем THREE.Line толщиной 1px). */
export class Rod extends THREE.Mesh {
  constructor(color: number, radius = 0.025, opts: Partial<THREE.MeshStandardMaterialParameters> = {}) {
    super(new THREE.CylinderGeometry(radius, radius, 1, 10), mat(color, { emissive: color, emissiveIntensity: 0.3, ...opts }));
  }

  set(a: THREE.Vector3, b: THREE.Vector3) {
    const d = b.clone().sub(a);
    const len = d.length();
    this.visible = len > 1e-6;
    if (!this.visible) return;
    this.scale.set(1, len, 1);
    this.position.copy(a).add(b).multiplyScalar(0.5);
    this.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
  }
}

/** Оси координат задачи с подписями x, y, z. */
export function makeAxes(len = 3): THREE.Group {
  const g = new THREE.Group();
  const dirs: [string, number[]][] = [['x', [1, 0, 0]], ['y', [0, 1, 0]], ['z', [0, 0, 1]]];
  for (const [name, d] of dirs) {
    const rod = new Rod(0x5b6884, 0.012, { emissiveIntensity: 0.1 });
    rod.set(v3(d.map((x) => -x * len)), v3(d.map((x) => x * len)));
    const label = makeLabel(name, '#8d98b3', 0.32);
    label.position.copy(v3(d.map((x) => x * (len + 0.3))));
    g.add(rod, label);
  }
  return g;
}

/** Полупрозрачная плоскость; положение задаёт setPlane. */
export function makePlane(color: number, size = 7, opacity = 0.32): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.PlaneGeometry(size, size),
    new THREE.MeshStandardMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false, roughness: 0.8, emissive: color, emissiveIntensity: 0.15 }),
  );
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 }));
  m.add(edges);
  return m;
}

/** Ставит плоскость n·x = d (координаты задачи). */
export function setPlane(mesh: THREE.Object3D, n: readonly number[], d: number) {
  const nn = v3(n);
  const len2 = nn.lengthSq();
  mesh.visible = len2 > 1e-9;
  if (!mesh.visible) return;
  mesh.position.copy(nn.clone().multiplyScalar(d / len2));
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), nn.normalize());
}
