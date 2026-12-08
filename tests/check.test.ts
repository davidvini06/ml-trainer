import { describe, expect, it } from 'vitest';
import { checkAnswer, formatAnswer, parseNumber, parseShape } from '../src/lib/check';
import type { AnswerSpec } from '../src/lib/types';

describe('разбор чисел', () => {
  it.each([
    ['1,5', 1.5], ['-1.5', -1.5], ['−1,5', -1.5], ['3/2', 1.5], ['-3/4', -0.75], ['1e-3', 0.001], ['.5', 0.5], [' 2 ', 2], ['1 000', 1000],
  ])('%s → %d', (s, v) => expect(parseNumber(s)).toBeCloseTo(v, 12));
  it.each(['', 'abc', '1/0', '1,2,3', '--1'])('%s — не число', (s) => expect(parseNumber(s)).toBeUndefined());
});

describe('разбор shape', () => {
  it.each([
    ['(3, 4)', [3, 4]], ['3,4', [3, 4]], ['(5,)', [5]], ['5', [5]], ['3x4', [3, 4]], ['3 × 4', [3, 4]], ['[2, 3, 4]', [2, 3, 4]], ['()', []],
  ])('%s', (s, v) => expect(parseShape(s)).toEqual(v));
  it.each(['ошибка', 'Error', 'ValueError'])('%s → ошибка', (s) => expect(parseShape(s)).toBeNull());
  it('мусор не распознаётся', () => expect(parseShape('три')).toBeUndefined());
});

describe('проверка ответа', () => {
  const num: AnswerSpec = { kind: 'number', label: 'x', value: 0.50777, tol: 1e-3 };
  const shape: AnswerSpec = { kind: 'shape', label: 's', value: [3, 4] };
  const err: AnswerSpec = { kind: 'shape', label: 's', value: null };
  const ch: AnswerSpec = { kind: 'choice', options: ['a', 'b'], correct: 1, explain: '' };
  it('число с допуском', () => {
    expect(checkAnswer(num, '0,508')).toBe('ok');
    expect(checkAnswer(num, '0,507')).toBe('ok');
    expect(checkAnswer(num, '0,51')).toBe('bad');
    expect(checkAnswer(num, 'xx')).toBe('invalid');
  });
  it('shape и «ошибка»', () => {
    expect(checkAnswer(shape, '(3,4)')).toBe('ok');
    expect(checkAnswer(shape, '(4, 3)')).toBe('bad');
    expect(checkAnswer(shape, 'ошибка')).toBe('bad');
    expect(checkAnswer(err, 'ошибка')).toBe('ok');
    expect(checkAnswer(err, '(3, 4)')).toBe('bad');
  });
  it('выбор', () => {
    expect(checkAnswer(ch, 1)).toBe('ok');
    expect(checkAnswer(ch, 0)).toBe('bad');
    expect(checkAnswer(ch, null)).toBe('invalid');
  });
  it('формат эталона', () => {
    expect(formatAnswer(num)).toBe('0,5078');
    expect(formatAnswer(shape)).toBe('(3, 4)');
    expect(formatAnswer({ kind: 'shape', label: '', value: [5] })).toBe('(5,)');
    expect(formatAnswer(err)).toBe('ошибка');
  });
});
