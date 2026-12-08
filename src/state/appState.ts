import type { Deck } from '../lib/leitner';

export interface TypeStat {
  attempts: number;
  correct: number;
  /** Подряд верных (сбрасывается ошибкой) — для «слабых мест». */
  streak: number;
  lastAt: number;
}

export interface CodeStat {
  /** Все автотесты прошли хотя бы раз. */
  passed: boolean;
  runs: number;
  /** Максимальный открытый уровень подсказки (0 — не открывал). */
  hints: number;
  /** Смотрел эталон до того, как прошёл сам. */
  peeked: boolean;
}

export interface AppState {
  version: 1;
  stats: Record<string, TypeStat>;
  recent: Record<string, string[]>;
  deck: Deck;
  learnDone: string[];
  code: Record<string, CodeStat>;
  /** Сохранённый код упражнений (id → текст). */
  drafts: Record<string, string>;
  /** Отмеченные пункты чеклиста проектов. */
  projects: string[];
}

export const STORAGE_KEY = 'ml-trainer:v1';
export const RECENT_LIMIT = 40;

export function emptyState(): AppState {
  return { version: 1, stats: {}, recent: {}, deck: {}, learnDone: [], code: {}, drafts: {}, projects: [] };
}

const obj = <T,>(v: unknown, fallback: T): T => (v && typeof v === 'object' && !Array.isArray(v) ? (v as T) : fallback);
const strs = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);

/** Объединяет сохранённое состояние с пустым — на случай старых или повреждённых данных. */
export function restoreState(saved: unknown): AppState {
  const base = emptyState();
  if (!saved || typeof saved !== 'object' || (saved as AppState).version !== 1) return base;
  const s = saved as Partial<AppState>;
  return {
    version: 1,
    stats: obj(s.stats, base.stats),
    recent: obj(s.recent, base.recent),
    deck: obj(s.deck, base.deck),
    learnDone: strs(s.learnDone),
    code: obj(s.code, base.code),
    drafts: obj(s.drafts, base.drafts),
    projects: strs(s.projects),
  };
}

export function recordAttempt(s: AppState, typeId: string, correct: boolean, at = Date.now()): AppState {
  const prev = s.stats[typeId] ?? { attempts: 0, correct: 0, streak: 0, lastAt: 0 };
  return {
    ...s,
    stats: {
      ...s.stats,
      [typeId]: { attempts: prev.attempts + 1, correct: prev.correct + (correct ? 1 : 0), streak: correct ? prev.streak + 1 : 0, lastAt: at },
    },
  };
}

export function rememberSeen(s: AppState, typeId: string, problemId: string): AppState {
  const list = (s.recent[typeId] ?? []).filter((x) => x !== problemId);
  return { ...s, recent: { ...s.recent, [typeId]: [...list, problemId].slice(-RECENT_LIMIT) } };
}

export function recordCode(s: AppState, id: string, patch: (c: CodeStat) => CodeStat): AppState {
  const prev = s.code[id] ?? { passed: false, runs: 0, hints: 0, peeked: false };
  return { ...s, code: { ...s.code, [id]: patch(prev) } };
}
