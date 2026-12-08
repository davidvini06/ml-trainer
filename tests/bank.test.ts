/** Банк задач: структура, ссылки на типы и главы, разнообразие, формулы компилируются, эталон принимается проверкой. */
import { readFileSync, readdirSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { TASK_LIST, TASK_TYPES } from '../src/data/taskTypes';
import { CHAPTERS } from '../src/learn/chapters';
import { checkAnswer, formatAnswer } from '../src/lib/check';
import type { Problem } from '../src/lib/types';
import { texErrors } from './texErrors';

const dir = new URL('../src/data/bank/', import.meta.url);
const files = readdirSync(dir).filter((f) => f.endsWith('.json'));
const bank: Problem[] = files.flatMap((f) => JSON.parse(readFileSync(new URL(f, dir), 'utf8')));

describe('банк задач', () => {
  it('файлы на месте, id уникальны', () => {
    expect(files.length).toBeGreaterThan(0);
    expect(new Set(bank.map((p) => p.id)).size).toBe(bank.length);
  });
  it('каждый тип из каталога есть в банке и наоборот', () => {
    const types = new Set(bank.map((p) => p.type));
    for (const t of types) expect(TASK_TYPES[t], t).toBeDefined();
    for (const t of TASK_LIST) expect(types.has(t.id), t.id).toBe(true);
  });
  it('у каждой задачи есть подсказка, шаги, ответы и глава', () => {
    for (const p of bank) {
      expect(p.answers.length, p.id).toBeGreaterThan(0);
      expect(p.steps.length, p.id).toBeGreaterThan(0);
      expect(p.hint.length, p.id).toBeGreaterThan(5);
      expect(CHAPTERS.some((c) => c.id === p.chapter), p.id).toBe(true);
    }
  });
  it('числовые типы: ≥ 30 разных вариантов', () => {
    for (const t of TASK_LIST.filter((x) => x.kind === 'calc')) {
      const n = bank.filter((p) => p.type === t.id).length;
      expect(n, t.id).toBeGreaterThanOrEqual(30);
    }
  });
  it('эталонный ответ (в том виде, как его показываем) принимается проверкой', () => {
    for (const p of bank) {
      for (const a of p.answers) {
        const input = a.kind === 'choice' ? a.correct : a.kind === 'number' ? String(a.value) : formatAnswer(a);
        expect(checkAnswer(a, input), `${p.id} ${formatAnswer(a)}`).toBe('ok');
        if (a.kind === 'number') expect(checkAnswer(a, formatAnswer(a)), `${p.id}: округлённый ответ ${formatAnswer(a)}`).toBe('ok');
      }
    }
  });
  it('формулы во всех условиях, подсказках и решениях компилируются', () => {
    const errs: string[] = [];
    for (const p of bank) {
      errs.push(...texErrors(p.statement, p.id), ...texErrors(p.hint, p.id), ...p.steps.flatMap((s) => texErrors(s, p.id)));
      for (const a of p.answers) if (a.kind === 'choice') errs.push(...a.options.flatMap((o) => texErrors(o, p.id)), ...texErrors(a.explain, p.id));
    }
    expect(errs.slice(0, 10)).toEqual([]);
  });
});
