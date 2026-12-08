/**
 * Упражнения «Кода» прогоняются в CPython тем же харнессом, что и в браузере:
 * эталон проходит все тесты, заготовка — нет. Нужен Python с numpy и scikit-learn
 * (.venv локально, на CI — шаг setup-python); без него тест пропускается с предупреждением.
 */
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { EXERCISES } from '../src/code/exercises';

const candidates = [process.env.PYTHON, '.venv/bin/python', 'python3'].filter(Boolean) as string[];
const python = candidates.find((p) => (p.includes('/') ? existsSync(p) : true) && spawnSync(p, ['-c', 'import numpy, sklearn'], { encoding: 'utf8' }).status === 0);

const RUNNER = `
import json, sys
sys.path.insert(0, 'src/code')
from harness import run_exercise
data = json.load(sys.stdin)
print(run_exercise(data['code'], data['tests']))
`;

interface Result { error: string | null; tests: { name: string; ok: boolean; message: string }[] }

function run(code: string, tests: string): Result {
  const r = spawnSync(python!, ['-c', RUNNER], { input: JSON.stringify({ code, tests }), encoding: 'utf8', timeout: 120_000 });
  if (r.status !== 0) throw new Error(r.stderr);
  return JSON.parse(r.stdout.trim().split('\n').pop()!);
}

describe.skipIf(!python)('упражнения «Код» (CPython)', () => {
  it('id уникальны, у каждого ≥ 3 подсказок и ≥ 2 тестов', () => {
    expect(new Set(EXERCISES.map((e) => e.id)).size).toBe(EXERCISES.length);
    for (const e of EXERCISES) {
      expect(e.hints.length, e.id).toBeGreaterThanOrEqual(3);
      expect((e.tests.match(/^def test_/gm) ?? []).length, e.id).toBeGreaterThanOrEqual(2);
    }
  });
  for (const ex of EXERCISES) {
    it(`${ex.id}: эталон проходит все тесты`, () => {
      const r = run(ex.solution, ex.tests);
      expect(r.error).toBeNull();
      const failed = r.tests.filter((t) => !t.ok);
      expect(failed, JSON.stringify(failed)).toEqual([]);
      expect(r.tests.length).toBeGreaterThanOrEqual(2);
    });
    it(`${ex.id}: заготовка не проходит`, () => {
      const r = run(ex.starter, ex.tests);
      expect(r.error === null && r.tests.every((t) => t.ok)).toBe(false);
    });
  }
});

if (!python) console.warn('⚠ Python с numpy/sklearn не найден — упражнения «Кода» не проверены');
