/**
 * Система Лейтнера из 5 коробок.
 * «не знал» → коробка 1, «знал» → следующая коробка (максимум 5).
 * Карточка из коробки b выпадает с весом 2^(5−b): из первой в 16 раз чаще, чем из пятой.
 */
export const BOX_COUNT = 5;
export const LEARNED_BOX = 5;

export interface CardState {
  box: number;
  reviews: number;
}

export type Deck = Record<string, CardState>;

export function boxOf(deck: Deck, id: string): number {
  return deck[id]?.box ?? 1;
}

export function review(deck: Deck, id: string, knew: boolean): Deck {
  const prev = deck[id] ?? { box: 1, reviews: 0 };
  const box = knew ? Math.min(BOX_COUNT, prev.box + 1) : 1;
  return { ...deck, [id]: { box, reviews: prev.reviews + 1 } };
}

export function weightOf(box: number): number {
  return 2 ** (BOX_COUNT - box);
}

/** Выбирает следующую карточку; не повторяет только что показанную, если есть из чего выбрать. */
export function pickNext(ids: readonly string[], deck: Deck, random: () => number, lastId?: string): string | undefined {
  const pool = ids.length > 1 && lastId ? ids.filter((id) => id !== lastId) : [...ids];
  if (pool.length === 0) return undefined;
  const weights = pool.map((id) => weightOf(boxOf(deck, id)));
  const total = weights.reduce((a, b) => a + b, 0);
  let r = random() * total;
  for (let i = 0; i < pool.length; i++) {
    r -= weights[i];
    if (r < 0) return pool[i];
  }
  return pool[pool.length - 1];
}

export function countLearned(ids: readonly string[], deck: Deck): number {
  return ids.filter((id) => boxOf(deck, id) >= LEARNED_BOX).length;
}

/** Сколько карточек в каждой коробке (индекс 0 — коробка 1). */
export function boxHistogram(ids: readonly string[], deck: Deck): number[] {
  const hist = Array.from({ length: BOX_COUNT }, () => 0);
  for (const id of ids) hist[boxOf(deck, id) - 1]++;
  return hist;
}
