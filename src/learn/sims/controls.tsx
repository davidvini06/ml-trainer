/** Общие элементы управления моделей (без three.js, чтобы 2D-модели не тянули его в свой чанк). */
import { useRef, type ReactNode } from 'react';

/** Ползунок с подписью и значением. */
export function Slider({ label, value, min, max, step, onChange, unit, format }: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  unit?: string;
  format?: (v: number) => string;
}) {
  return (
    <label className="slider">
      <span className="slider-top">
        <span className="slider-label">{label}</span>
        <span className="slider-value">{format ? format(value) : fmt(value)}{unit ? ` ${unit}` : ''}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export function Toggle({ options, value, onChange }: {
  options: { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className="seg" role="radiogroup">
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} className={value === o.value ? 'seg-btn active' : 'seg-btn'} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Readout({ label, value }: { label: ReactNode; value: ReactNode }) {
  return (
    <div className="readout">
      <span className="readout-label">{label}</span>
      <span className="readout-value">{value}</span>
    </div>
  );
}

/** Короткая запись числа с запятой. */
export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—';
  const abs = Math.abs(v);
  const s = abs !== 0 && (abs >= 1e4 || abs < 1e-2) ? v.toExponential(digits - 1).replace('e', '·10^') : Number(v.toPrecision(digits)).toString();
  return s.replace('.', ',');
}

/** ref, который всегда содержит последнее значение (модель читает параметры из него каждый кадр). */
export function useLatest<T>(value: T) {
  const ref = useRef(value);
  ref.current = value;
  return ref;
}
