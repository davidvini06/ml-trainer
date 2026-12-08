/**
 * Клиент воркера Python. Один воркер на всё приложение; создаётся при первом запуске кода.
 * Если код завис дольше RUN_TIMEOUT_MS — воркер убивается (Pyodide придётся грузить заново, но из кэша это быстро).
 */
import type { RunResult, Stage, WorkerRequest, WorkerResponse } from './protocol';

export const RUN_TIMEOUT_MS = 20_000;

export type RunOutcome =
  | { kind: 'result'; result: RunResult }
  | { kind: 'offline'; message: string }
  | { kind: 'timeout' }
  | { kind: 'error'; message: string };

let worker: Worker | null = null;
let nextId = 1;

function getWorker(): Worker {
  if (!worker) worker = new Worker(new URL('./py.worker.ts', import.meta.url), { type: 'module' });
  return worker;
}

function kill() {
  worker?.terminate();
  worker = null;
}

const OFFLINE_HINT = 'Python (Pyodide) грузится из интернета при первом запуске — около 10–30 МБ. Проверь соединение и попробуй ещё раз. Учебник, практика и карточки работают без сети.';

export function runPython(req: Omit<WorkerRequest, 'id'>, onStage: (s: Stage) => void): Promise<RunOutcome> {
  if (typeof navigator !== 'undefined' && navigator.onLine === false && !worker) {
    return Promise.resolve({ kind: 'offline', message: OFFLINE_HINT });
  }
  const w = getWorker();
  const id = nextId++;
  return new Promise((resolve) => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const done = (o: RunOutcome) => {
      if (timer) clearTimeout(timer);
      w.removeEventListener('message', onMsg);
      w.removeEventListener('error', onErr);
      resolve(o);
    };
    const onMsg = (e: MessageEvent<WorkerResponse>) => {
      const m = e.data;
      if (m.id !== id) return;
      if (m.type === 'status') {
        onStage(m.stage);
        if (m.stage === 'running') {
          timer = setTimeout(() => { kill(); done({ kind: 'timeout' }); }, RUN_TIMEOUT_MS);
        }
      } else if (m.type === 'result') done({ kind: 'result', result: m.result });
      else if (m.stage === 'running') done({ kind: 'error', message: m.message });
      else {
        kill();
        done({ kind: 'offline', message: `${OFFLINE_HINT}\n\nТехнические детали: ${m.message}` });
      }
    };
    const onErr = (e: ErrorEvent) => {
      kill();
      done({ kind: 'offline', message: `${OFFLINE_HINT}\n\nТехнические детали: ${e.message || 'воркер не запустился'}` });
    };
    w.addEventListener('message', onMsg);
    w.addEventListener('error', onErr);
    w.postMessage({ id, ...req } satisfies WorkerRequest);
  });
}
