/**
 * Выбор следующей задачи. Слабые места выпадают чаще: вес типа = 1 + 3·(доля ошибок) + бонус за непройденный тип,
 * плюс штраф за серию верных подряд. Внутри типа — не повторяем недавно показанные.
 */
import type { TypeStat } from '../state/appState';
import type { Problem } from './types';

export function typeWeight(st: TypeStat | undefined): number {
  if (!st || st.attempts === 0) return 2;
  const errRate = 1 - st.correct / st.attempts;
  const streakDamp = 1 / (1 + 0.3 * Math.min(st.streak, 10));
  return (1 + 3 * errRate) * (0.4 + 0.6 * streakDamp);
}

export function weightedPick<T>(items: readonly T[], weight: (t: T) => number, random: () => number): T | undefined {
  if (!items.length) return undefined;
  const ws = items.map(weight);
  const total = ws.reduce((a, b) => a + b, 0);
  let r = random() * total;
  for (let i = 0; i < items.length; i++) {
    r -= ws[i];
    if (r < 0) return items[i];
  }
  return items[items.length - 1];
}

export function pickProblem(pool: readonly Problem[], recent: readonly string[], random: () => number, exclude?: string): Problem | undefined {
  const fresh = pool.filter((p) => !recent.includes(p.id) && p.id !== exclude);
  const from = fresh.length ? fresh : pool.filter((p) => p.id !== exclude);
  const list = from.length ? from : pool;
  return list[Math.floor(random() * list.length)];
}

/** Тип считается слабым, если по нему ≥ 3 попыток и точность < 70% либо последняя попытка — ошибка. */
export function isWeak(st: TypeStat | undefined): boolean {
  if (!st || st.attempts < 3) return false;
  return st.correct / st.attempts < 0.7 || st.streak === 0;
}
