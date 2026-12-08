import { describe, expect, it } from 'vitest';
import fx from '../fixtures/preprocess.json';
import sv from '../fixtures/serving.json';
import { validateClient } from '../../src/learn/ml/serving';
import {
  binShares, imputeFit, imputeWithIndicator, ksStatistic, missingColumns, psi, psiEdges, psiFromShares, type ImputeStrategy,
} from '../../src/learn/ml/preprocess';

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
const X = fx.X as (number | null)[][];
const Xq = fx.Xq as (number | null)[][];

describe('Блок 7: SimpleImputer и MissingIndicator', () => {
  for (const s of ['mean', 'median', 'most_frequent'] as ImputeStrategy[]) {
    const ref = fx.imp[s as keyof typeof fx.imp];
    it(`SimpleImputer(strategy="${s}"): statistics_`, () => imputeFit(X, s).forEach((v, j) => close(v, ref.stats[j], 1e-12)));
    it(`SimpleImputer(strategy="${s}", add_indicator=True).transform`, () => {
      imputeWithIndicator(X, Xq, s).forEach((r, i) => { expect(r.length).toBe(ref.out[i].length); r.forEach((v, j) => close(v, ref.out[i][j], 1e-12)); });
    });
  }
  it('MissingIndicator: только столбцы с пропусками в train', () => expect(missingColumns(X)).toEqual(fx.micols));
});

describe('Блок 7: дрейф', () => {
  fx.drift.forEach((d, i) => {
    it(`PSI и KS, сценарий ${i + 1} (PSI ${d.psi.toFixed(3)})`, () => {
      const e = psiEdges(fx.ref);
      binShares(fx.ref, e).forEach((v, k) => close(v, d.p[k], 1e-12));
      binShares(d.cur, e).forEach((v, k) => close(v, d.q[k], 1e-12));
      close(psi(fx.ref, d.cur), d.psi, 1e-10);
      close(ksStatistic(fx.ref, d.cur), d.ks, 1e-12);
    });
  });
  it('KS с совпадающими значениями (ties) = scipy', () => close(ksStatistic(fx.ties.a, fx.ties.b), fx.ties.ks, 1e-12));
  it('PSI симметричен, ≥ 0 и = 0 на одинаковых долях', () => {
    const p = [0.1, 0.2, 0.3, 0.4];
    const q = [0.25, 0.25, 0.25, 0.25];
    close(psiFromShares(p, q), psiFromShares(q, p), 1e-12);
    expect(psiFromShares(p, q)).toBeGreaterThan(0);
    expect(psiFromShares(p, p)).toBe(0);
  });
  it('дрейф растёт со сдвигом', () => {
    const v = fx.drift.map((d) => d.psi);
    expect(v[0]).toBeLessThan(0.1);
    expect(v[3]).toBeGreaterThan(0.25);
  });
});

describe('Блок 7: валидация запроса = pydantic', () => {
  for (const c of sv.cases) {
    it(JSON.stringify(c.payload).slice(0, 90), () => {
      const r = validateClient(c.payload);
      if (c.ok) expect(r).toEqual({ ok: true, value: c.value });
      else expect(r).toEqual({ ok: false, errors: c.errors });
    });
  }
});
