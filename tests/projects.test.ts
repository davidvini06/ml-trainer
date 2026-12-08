import { describe, expect, it } from 'vitest';
import { ALL_STEP_KEYS, PROJECTS } from '../src/data/projects';
import { CHAPTERS } from '../src/learn/chapters';

describe('Проекты', () => {
  it('три проекта, у каждого ≥ 5 шагов с непустыми «что сделать» и «готово, если»', () => {
    expect(PROJECTS.length).toBe(3);
    for (const p of PROJECTS) {
      expect(p.steps.length).toBeGreaterThanOrEqual(5);
      for (const s of p.steps) {
        expect(s.what.length).toBeGreaterThan(30);
        expect(s.done.length).toBeGreaterThan(20);
      }
    }
  });
  it('ключи шагов уникальны', () => expect(new Set(ALL_STEP_KEYS).size).toBe(ALL_STEP_KEYS.length));
  it('ссылки ведут на существующие главы', () => {
    const ids = new Set(CHAPTERS.map((c) => c.id));
    for (const p of PROJECTS) for (const s of p.steps) for (const c of s.chapters ?? []) expect(ids.has(c), `${p.id}/${s.id} → ${c}`).toBe(true);
  });
});
