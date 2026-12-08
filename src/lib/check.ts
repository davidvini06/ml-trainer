/**
 * Проверка ответов. Число: «1,5», «-1.5», «−1,5», «3/2», «1e-3», «.5». Shape: «(3, 4)», «3,4», «(5,)», «5», «3x4», «()»,
 * «ошибка» / «error». undefined — ввод не распознан (не засчитываем как ошибку, просим поправить).
 */
import type { AnswerSpec } from './types';

export function parseNumber(raw: string): number | undefined {
  const s = raw.trim().replace(/\s+/g, '').replace(/[−–]/g, '-').replace(/,/g, '.');
  if (!s) return undefined;
  const frac = /^([-+]?\d*\.?\d+)\/([-+]?\d*\.?\d+)$/.exec(s);
  if (frac) {
    const d = Number(frac[2]);
    return d === 0 ? undefined : Number(frac[1]) / d;
  }
  if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s)) return undefined;
  return Number(s);
}

export function parseShape(raw: string): number[] | null | undefined {
  const s = raw.trim().toLowerCase();
  if (!s) return undefined;
  if (/^(ошибка|error|err|valueerror|нельзя|упадёт|упадет)$/.test(s)) return null;
  const inner = s.replace(/^[([]/, '').replace(/[)\]]$/, '').trim();
  if (inner === '') return [];
  const parts = inner.split(/\s*[,x×*;\s]\s*/).filter((p) => p !== '');
  if (!parts.every((p) => /^\d+$/.test(p))) return undefined;
  return parts.map(Number);
}

export type Verdict = 'ok' | 'bad' | 'invalid';

/** Ответ на одно поле: строка для number/shape, номер варианта для choice. */
export function checkAnswer(spec: AnswerSpec, input: string | number | null): Verdict {
  if (spec.kind === 'choice') {
    if (typeof input !== 'number') return 'invalid';
    return input === spec.correct ? 'ok' : 'bad';
  }
  if (typeof input !== 'string') return 'invalid';
  if (spec.kind === 'number') {
    const v = parseNumber(input);
    if (v === undefined) return 'invalid';
    return Math.abs(v - spec.value) <= spec.tol + 1e-9 ? 'ok' : 'bad';
  }
  const v = parseShape(input);
  if (v === undefined) return 'invalid';
  if (v === null || spec.value === null) return v === spec.value ? 'ok' : 'bad';
  return v.length === spec.value.length && v.every((x, i) => x === spec.value![i]) ? 'ok' : 'bad';
}

/** Эталонный ответ для показа. */
export function formatAnswer(spec: AnswerSpec): string {
  if (spec.kind === 'choice') return spec.options[spec.correct];
  if (spec.kind === 'shape') return spec.value === null ? 'ошибка' : `(${spec.value.join(', ')}${spec.value.length === 1 ? ',' : ''})`;
  const r = Math.round(spec.value * 1e4) / 1e4;
  return String(Object.is(r, -0) ? 0 : r).replace('.', ',');
}
