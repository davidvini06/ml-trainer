/**
 * Валидация запроса к /predict — та же схема, что `Client` в examples/fastapi_service/app.py,
 * и те же коды/сообщения ошибок, что у pydantic v2 в lax-режиме (сверено с фикстурой tests/fixtures/serving.json).
 */
export interface FieldError { type: string; loc: string[]; msg: string }
export type ValidateResult = { ok: true; value: Record<string, unknown> } | { ok: false; errors: FieldError[] };

type Check = (v: unknown) => { value: unknown } | { type: string; msg: string };

const NUM_RE = /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/;
const INT_RE = /^[+-]?\d+(\.0*)?$/;

function toFloat(v: unknown) {
  if (typeof v === 'boolean') return { value: v ? 1 : 0 };
  if (typeof v === 'number') return { value: v };
  if (typeof v === 'string') return NUM_RE.test(v.trim()) ? { value: parseFloat(v) } : { type: 'float_parsing', msg: 'Input should be a valid number, unable to parse string as a number' };
  return { type: 'float_type', msg: 'Input should be a valid number' };
}

function toInt(v: unknown) {
  if (typeof v === 'boolean') return { value: v ? 1 : 0 };
  if (typeof v === 'number') return Number.isInteger(v) ? { value: v } : { type: 'int_from_float', msg: 'Input should be a valid integer, got a number with a fractional part' };
  if (typeof v === 'string') return INT_RE.test(v.trim()) ? { value: parseInt(v, 10) } : { type: 'int_parsing', msg: 'Input should be a valid integer, unable to parse string as an integer' };
  return { type: 'int_type', msg: 'Input should be a valid integer' };
}

const bounded = (conv: (v: unknown) => { value?: unknown; type?: string; msg?: string }, ge?: number, le?: number): Check => (v) => {
  const r = conv(v);
  if (r.type) return { type: r.type, msg: r.msg! };
  const x = r.value as number;
  if (ge !== undefined && !(x >= ge)) return { type: 'greater_than_equal', msg: `Input should be greater than or equal to ${ge}` };
  if (le !== undefined && !(x <= le)) return { type: 'less_than_equal', msg: `Input should be less than or equal to ${le}` };
  return { value: x };
};

const nullable = (c: Check): Check => (v) => (v === null ? { value: null } : c(v));

const literal = (opts: string[]): Check => (v) => (typeof v === 'string' && opts.includes(v) ? { value: v }
  : { type: 'literal_error', msg: `Input should be ${opts.slice(0, -1).map((o) => `'${o}'`).join(', ')} or '${opts.at(-1)}'` });

const str = (min: number, max: number): Check => (v) => {
  if (typeof v !== 'string') return { type: 'string_type', msg: 'Input should be a valid string' };
  const n = [...v].length;
  if (n < min) return { type: 'string_too_short', msg: `String should have at least ${min} character${min === 1 ? '' : 's'}` };
  if (n > max) return { type: 'string_too_long', msg: `String should have at most ${max} character${max === 1 ? '' : 's'}` };
  return { value: v };
};

export const CLIENT_SCHEMA: { name: string; check: Check; default?: unknown; doc: string }[] = [
  { name: 'tenure_months', check: bounded(toFloat, 0, 600), doc: 'float, 0 ≤ x ≤ 600' },
  { name: 'monthly_fee', check: nullable(bounded(toFloat, 0)), default: null, doc: 'float ≥ 0 или null (по умолчанию null)' },
  { name: 'support_calls', check: bounded(toInt, 0, 1000), doc: 'int, 0 ≤ x ≤ 1000' },
  { name: 'tariff', check: literal(['basic', 'standard', 'premium']), doc: "'basic' | 'standard' | 'premium'" },
  { name: 'region', check: str(1, 40), doc: 'строка, 1–40 символов' },
];

export function validateClient(payload: unknown): ValidateResult {
  if (typeof payload !== 'object' || payload === null || Array.isArray(payload)) {
    return { ok: false, errors: [{ type: 'model_type', loc: [], msg: 'Input should be a valid dictionary or instance of Client' }] };
  }
  const p = payload as Record<string, unknown>;
  const errors: FieldError[] = [];
  const value: Record<string, unknown> = {};
  for (const f of CLIENT_SCHEMA) {
    if (!(f.name in p)) {
      if ('default' in f) value[f.name] = f.default;
      else errors.push({ type: 'missing', loc: [f.name], msg: 'Field required' });
      continue;
    }
    const r = f.check(p[f.name]);
    if ('type' in r) errors.push({ type: r.type, loc: [f.name], msg: r.msg });
    else value[f.name] = r.value;
  }
  for (const k of Object.keys(p)) if (!CLIENT_SCHEMA.some((f) => f.name === k)) errors.push({ type: 'extra_forbidden', loc: [k], msg: 'Extra inputs are not permitted' });
  return errors.length ? { ok: false, errors } : { ok: true, value };
}
