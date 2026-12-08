/** Контент: у каждой главы все обязательные секции, ссылки на задачи/упражнения/модели существуют, все формулы компилируются KaTeX. */
import katex from 'katex';
import { texErrors } from './texErrors';
import { describe, expect, it } from 'vitest';
import { EXERCISES } from '../src/code/exercises';
import { CARDS } from '../src/data/cards';
import { TASK_LIST, TASK_TYPES } from '../src/data/taskTypes';
import { CHAPTERS } from '../src/learn/chapters';

describe('главы учебника', () => {
  it('id уникальны', () => expect(new Set(CHAPTERS.map((c) => c.id)).size).toBe(CHAPTERS.length));
  for (const c of CHAPTERS) {
    it(`${c.id}: все секции на месте`, () => {
      expect(c.why.length, 'Зачем это вообще').toBeGreaterThan(80);
      expect(c.essence.length, 'Суть за 30 секунд').toBeGreaterThan(80);
      expect(c.sims.length, 'интерактивная модель').toBeGreaterThan(0);
      expect(c.theory.filter((b) => b.type === 'formula').length, 'формулы').toBeGreaterThan(0);
      expect(c.code.length, 'код').toBeGreaterThan(0);
      expect(c.fails.length, 'факапы').toBeGreaterThanOrEqual(3);
      expect(c.quiz.length, 'мини-проверка').toBeGreaterThanOrEqual(3);
      expect(c.cheat.know.length).toBeGreaterThan(0);
      expect(c.cheat.derive.length).toBeGreaterThan(0);
      for (const q of c.quiz) expect(q.correct).toBeLessThan(q.options.length);
      for (const t of c.practice) expect(TASK_TYPES[t], `тип задачи ${t}`).toBeDefined();
      for (const e of c.exercises) expect(EXERCISES.some((x) => x.id === e), `упражнение ${e}`).toBe(true);
    });
    it(`${c.id}: формулы компилируются`, () => {
      const errs: string[] = [];
      const texts = [c.why, c.essence, ...c.fails.flatMap((f) => [f.title, f.text]), ...c.cheat.know, ...c.cheat.derive,
        ...c.quiz.flatMap((q) => [q.q, q.explain, ...q.options])];
      texts.forEach((t, i) => errs.push(...texErrors(t, `${c.id}#${i}`)));
      for (const b of c.theory) {
        if (b.type === 'formula') {
          try { katex.renderToString(b.tex, { throwOnError: true, displayMode: true }); } catch (e) { errs.push(`${c.id}: ${b.tex} — ${(e as Error).message}`); }
          if (b.caption) errs.push(...texErrors(b.caption, `${c.id} caption`));
        } else if (b.type !== 'h') errs.push(...texErrors(b.text, `${c.id} theory`));
      }
      expect(errs).toEqual([]);
    });
  }
  it('каждая глава встречается в каталоге задач и наоборот', () => {
    for (const t of TASK_LIST) expect(CHAPTERS.some((c) => c.id === t.chapter), t.id).toBe(true);
  });
});

describe('карточки и упражнения', () => {
  it('карточки: id уникальны, главы существуют, формулы компилируются', () => {
    expect(new Set(CARDS.map((c) => c.id)).size).toBe(CARDS.length);
    const errs: string[] = [];
    for (const c of CARDS) {
      expect(CHAPTERS.some((ch) => ch.id === c.chapter), c.id).toBe(true);
      errs.push(...texErrors(c.front, c.id), ...texErrors(c.back, c.id));
    }
    expect(errs).toEqual([]);
  });
  it('упражнения: главы существуют, формулы в условиях и подсказках компилируются', () => {
    const errs: string[] = [];
    for (const e of EXERCISES) {
      expect(CHAPTERS.some((ch) => ch.id === e.chapter), e.id).toBe(true);
      errs.push(...texErrors(e.task, e.id), ...e.hints.flatMap((h) => texErrors(h, e.id)));
    }
    expect(errs).toEqual([]);
  });
});
