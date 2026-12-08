/** Детерминированный генератор (mulberry32) — чтобы тесты были воспроизводимыми. */
export class Rng {
  private state: number;

  constructor(seed = Date.now()) {
    this.state = seed >>> 0;
  }

  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Целое из [min, max]. */
  int(min: number, max: number): number {
    return min + Math.floor(this.next() * (max - min + 1));
  }

  pick<T>(items: readonly T[]): T {
    return items[Math.floor(this.next() * items.length)];
  }

  /** «Красивое» число из [min, max] с шагом step (без хвостов 0,30000000004). */
  step(min: number, max: number, step: number): number {
    const n = Math.round((max - min) / step);
    const v = min + this.int(0, n) * step;
    const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return Number(v.toFixed(decimals));
  }

  shuffle<T>(items: readonly T[]): T[] {
    const a = [...items];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
}
