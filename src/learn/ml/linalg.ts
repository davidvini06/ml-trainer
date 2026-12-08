/**
 * Минимальная линейная алгебра на обычных массивах: матрица — number[][] (строки), вектор — number[].
 * Без внешних зависимостей; размеры маленькие (учебные модели), поэтому O(n³) нас устраивает.
 */
export type Vec = number[];
export type Mat = number[][];

export const zeros = (n: number): Vec => Array.from({ length: n }, () => 0);

export function dot(a: Vec, b: Vec): number {
  if (a.length !== b.length) throw new Error(`dot: длины ${a.length} и ${b.length}`);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function transpose(A: Mat): Mat {
  if (A.length === 0) return [];
  return A[0].map((_, j) => A.map((row) => row[j]));
}

/** A (n×k) · B (k×m). */
export function matmul(A: Mat, B: Mat): Mat {
  const k = B.length;
  if (A.length && A[0].length !== k) throw new Error(`matmul: (${A.length}×${A[0].length}) @ (${k}×…)`);
  const m = k ? B[0].length : 0;
  return A.map((row) => {
    const out = zeros(m);
    for (let t = 0; t < k; t++) {
      const a = row[t];
      if (a === 0) continue;
      const b = B[t];
      for (let j = 0; j < m; j++) out[j] += a * b[j];
    }
    return out;
  });
}

/** A (n×k) · v (k). */
export function matvec(A: Mat, v: Vec): Vec {
  return A.map((row) => dot(row, v));
}

export const add = (a: Vec, b: Vec): Vec => a.map((x, i) => x + b[i]);
export const sub = (a: Vec, b: Vec): Vec => a.map((x, i) => x - b[i]);
export const scale = (a: Vec, k: number): Vec => a.map((x) => x * k);
export const norm = (a: Vec): number => Math.sqrt(dot(a, a));
export const sum = (a: Vec): number => a.reduce((s, x) => s + x, 0);
export const mean = (a: Vec): number => sum(a) / a.length;

/** Столбец j матрицы. */
export const col = (A: Mat, j: number): Vec => A.map((r) => r[j]);

/** Добавляет столбец единиц слева (для свободного члена). */
export const withOnes = (X: Mat): Mat => X.map((r) => [1, ...r]);

export function identity(n: number): Mat {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
}

/** Решает A x = b методом Гаусса с выбором главного элемента. Бросает ошибку для вырожденной матрицы. */
export function solve(A: Mat, b: Vec): Vec {
  const n = A.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) throw new Error('solve: матрица вырождена');
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      if (f === 0) continue;
      for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

/**
 * Собственные значения и векторы симметричной матрицы (метод вращений Якоби).
 * Значения по убыванию; векторы — столбцы в том же порядке, нормированы, знак: наибольшая по модулю компонента > 0.
 */
export function eigSym(S: Mat, tol = 1e-12, maxSweeps = 100): { values: Vec; vectors: Mat } {
  const n = S.length;
  const A = S.map((r) => [...r]);
  const V = identity(n);
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2;
    if (off < tol * tol) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k];
          const aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[b][b] - A[a][a]);
  const values = order.map((i) => A[i][i]);
  const vectors = V.map((r) => order.map((i) => r[i]));
  for (let j = 0; j < n; j++) {
    let big = 0;
    for (let i = 0; i < n; i++) if (Math.abs(vectors[i][j]) > Math.abs(vectors[big][j])) big = i;
    if (vectors[big][j] < 0) for (let i = 0; i < n; i++) vectors[i][j] = -vectors[i][j];
  }
  return { values, vectors };
}
