/// <reference lib="webworker" />
/**
 * Python в отдельном потоке: интерфейс не замирает, а зависший код можно убить (terminate) по таймауту.
 * Pyodide грузится с CDN при первом запуске; файлы версионированы, повторные загрузки берутся из HTTP-кэша браузера.
 */
import harness from './harness.py?raw';
import { PYODIDE_INDEX, type WorkerRequest, type WorkerResponse } from './protocol';

interface PyodideApi {
  loadPackage(names: string[]): Promise<void>;
  runPython(code: string): unknown;
  globals: { get(name: string): (...args: unknown[]) => string };
}

let pyodide: Promise<PyodideApi> | null = null;
let harnessReady = false;

const post = (m: WorkerResponse) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m);

async function getPyodide(id: number): Promise<PyodideApi> {
  if (!pyodide) {
    post({ id, type: 'status', stage: 'loading' });
    pyodide = (async () => {
      const mod = (await import(/* @vite-ignore */ `${PYODIDE_INDEX}pyodide.mjs`)) as { loadPyodide(o: { indexURL: string }): Promise<PyodideApi> };
      return mod.loadPyodide({ indexURL: PYODIDE_INDEX });
    })();
    pyodide.catch(() => { pyodide = null; });
  }
  return pyodide;
}

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const { id, code, tests, packages } = e.data;
  let stage: 'loading' | 'packages' | 'running' = 'loading';
  try {
    const py = await getPyodide(id);
    stage = 'packages';
    post({ id, type: 'status', stage });
    await py.loadPackage(packages);
    if (!harnessReady) {
      py.runPython(harness);
      harnessReady = true;
    }
    stage = 'running';
    post({ id, type: 'status', stage });
    const json = py.globals.get('run_exercise')(code, tests);
    post({ id, type: 'result', result: JSON.parse(json) });
  } catch (err) {
    post({ id, type: 'fail', stage, message: err instanceof Error ? err.message : String(err) });
  }
};
