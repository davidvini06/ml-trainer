/** Версия Pyodide закреплена: в ней проверены пакеты numpy 2.4, scipy 1.18, scikit-learn 1.8 (CatBoost и Optuna в Pyodide нет). */
export const PYODIDE_VERSION = '314.0.8';
export const PYODIDE_INDEX = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

export interface TestResult {
  name: string;
  ok: boolean;
  message: string;
}

export interface RunResult {
  error: string | null;
  tests: TestResult[];
  stdout: string;
}

export type Stage = 'loading' | 'packages' | 'running';

export interface WorkerRequest {
  id: number;
  code: string;
  tests: string;
  packages: string[];
}

export type WorkerResponse =
  | { id: number; type: 'status'; stage: Stage }
  | { id: number; type: 'result'; result: RunResult }
  | { id: number; type: 'fail'; stage: Stage; message: string };
