import { describe, expect, it } from 'vitest';
import { boxHistogram, boxOf, countLearned, pickNext, review, weightOf } from '../src/lib/leitner';
import { Rng } from '../src/lib/random';

describe('система Лейтнера', () => {
  it('«знал» двигает в следующую коробку, «не знал» возвращает в первую', () => {
    let deck = {};
    expect(boxOf(deck, 'a')).toBe(1);
    for (let i = 0; i < 6; i++) deck = review(deck, 'a', true);
    expect(boxOf(deck, 'a')).toBe(5); // не больше пятой
    deck = review(deck, 'a', false);
    expect(boxOf(deck, 'a')).toBe(1);
  });

  it('невыученные карточки выпадают чаще', () => {
    let deck = {};
    for (let i = 0; i < 4; i++) deck = review(deck, 'learned', true);
    const rng = new Rng(1);
    const counts: Record<string, number> = { learned: 0, fresh: 0 };
    for (let i = 0; i < 5000; i++) counts[pickNext(['learned', 'fresh'], deck, () => rng.next())!]++;
    expect(counts.fresh).toBeGreaterThan(counts.learned * 8);
    expect(weightOf(1)).toBe(16);
    expect(weightOf(5)).toBe(1);
  });

  it('не показывает ту же карточку подряд', () => {
    const rng = new Rng(2);
    for (let i = 0; i < 100; i++) expect(pickNext(['a', 'b'], {}, () => rng.next(), 'a')).toBe('b');
    expect(pickNext(['a'], {}, () => rng.next(), 'a')).toBe('a');
  });

  it('статистика коробок', () => {
    let deck = {};
    deck = review(deck, 'a', true);
    for (let i = 0; i < 4; i++) deck = review(deck, 'b', true);
    expect(boxHistogram(['a', 'b', 'c'], deck)).toEqual([1, 1, 0, 0, 1]);
    expect(countLearned(['a', 'b', 'c'], deck)).toBe(1);
  });
});
