import { useEffect, type ReactNode } from 'react';
import { BOX_COUNT } from '../lib/leitner';

/** Общая карточка Лейтнера: лицевая сторона, «показать», «знал / не знал». Клавиши: пробел — перевернуть, → знал, ← не знал. */
export function Flashcard({ front, back, flipped, onFlip, onAnswer, box, revealLabel = 'Показать формулу', knowLabels = ['Не знал', 'Знал'] }: {
  front: ReactNode;
  back: ReactNode;
  flipped: boolean;
  onFlip: () => void;
  onAnswer: (knew: boolean) => void;
  box: number;
  revealLabel?: string;
  knowLabels?: [string, string];
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if ((e.key === ' ' || e.key === 'Enter') && !flipped) { e.preventDefault(); onFlip(); }
      else if (flipped && e.key === 'ArrowRight') onAnswer(true);
      else if (flipped && e.key === 'ArrowLeft') onAnswer(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [flipped, onFlip, onAnswer]);

  return (
    <div className="flashcard">
      <div className="box-badge" title="Коробка Лейтнера">коробка {box} / {BOX_COUNT}</div>
      <div className="card-front">{front}</div>
      {flipped ? (
        <>
          <div className="card-back">{back}</div>
          <div className="row actions center">
            <button type="button" className="btn bad big" onClick={() => onAnswer(false)}>✗ {knowLabels[0]}</button>
            <button type="button" className="btn ok big" onClick={() => onAnswer(true)}>✓ {knowLabels[1]}</button>
          </div>
        </>
      ) : (
        <div className="row actions center">
          <button type="button" className="btn primary big" onClick={onFlip}>{revealLabel}</button>
        </div>
      )}
      <div className="muted small center kbd-hint">Пробел — перевернуть, ← не знал, → знал</div>
    </div>
  );
}

export function BoxHistogram({ hist }: { hist: number[] }) {
  const max = Math.max(1, ...hist);
  return (
    <div className="histogram" aria-label="Распределение по коробкам">
      {hist.map((n, i) => (
        <div key={i} className="hist-col" title={`Коробка ${i + 1}: ${n}`}>
          <div className="hist-bar-wrap"><div className={`hist-bar b${i + 1}`} style={{ height: `${(n / max) * 100}%` }} /></div>
          <div className="hist-n">{n}</div>
          <div className="hist-label">{i + 1}</div>
        </div>
      ))}
    </div>
  );
}
