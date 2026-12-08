import { useState } from 'react';
import { kfold, stratifiedKfold, timeSeriesSplit, type Fold } from '../ml/validation';
import { Readout, Slider, Toggle, fmt } from './controls';
import { SimFigure } from './common2d';
import { useInView, useReducedMotion, useTicker } from './hooks';

type Mode = 'kfold' | 'strat' | 'tss';
const N = 24;
/** Данные отсортированы по классу (так часто бывает после выгрузки): 18 объектов класса 0, затем 6 класса 1. */
const Y = Array.from({ length: N }, (_, i) => (i < 18 ? 0 : 1));

function folds(mode: Mode, k: number): Fold[] {
  if (mode === 'kfold') return kfold(N, k);
  if (mode === 'strat') return stratifiedKfold(Y, k);
  return timeSeriesSplit(N, k);
}

/** Полоса данных: строки — итерации CV, клетки — объекты; train / val / не используется. */
export default function CvFoldsSim() {
  const reduced = useReducedMotion();
  const [ref, visible] = useInView<HTMLDivElement>();
  const [mode, setMode] = useState<Mode>('kfold');
  const [k, setK] = useState(4);
  const [cur, setCur] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  const fs = folds(mode, k);
  const step = cur % fs.length;
  useTicker(playing, visible, 1100, () => setCur((c) => (c + 1) % fs.length));
  const f = fs[step];
  const share = (idx: number[]) => (idx.length ? idx.filter((i) => Y[i] === 1).length / idx.length : NaN);
  const tss = mode === 'tss';
  return (
    <SimFigure title="Кросс-валидация: как режутся фолды" controls={
      <div className="sim-controls-col" ref={ref}>
        <Toggle value={mode} onChange={(v) => { setMode(v as Mode); setCur(0); }} options={[
          { value: 'kfold', label: 'KFold' }, { value: 'strat', label: 'StratifiedKFold' }, { value: 'tss', label: 'TimeSeriesSplit' },
        ]} />
        <Slider label="число разбиений k" value={k} min={2} max={6} step={1} onChange={(v) => { setK(v); setCur(0); }} />
        <div className="row">
          <button type="button" className="btn small-btn" onClick={() => setPlaying((p) => !p)}>{playing ? '❚❚ Пауза' : '▶ Пуск'}</button>
          <button type="button" className="btn small-btn" onClick={() => setCur((c) => (c + 1) % fs.length)}>шаг →</button>
        </div>
        <div className="muted small">
          {tss
            ? 'Индекс — время. Валидация всегда позже обучения, окно train растёт; серые объекты на этом шаге не используются. Заглянуть в будущее нельзя.'
            : 'Данные отсортированы по классу: сначала 18 объектов класса 0, потом 6 класса 1 (красные точки). KFold без перемешивания режет подряд — в некоторых фолдах класса 1 нет вовсе, в одном — только он. StratifiedKFold держит долю класса 1 в каждом фолде близкой к 25%.'}
        </div>
      </div>
    } readouts={<>
      <Readout label="итерация" value={`${step + 1} из ${fs.length}`} />
      <Readout label="train / val" value={`${f.train.length} / ${f.val.length}`} />
      {!tss && <Readout label="класс 1 в train / val" value={`${fmt(share(f.train) * 100, 3)}% / ${fmt(share(f.val) * 100, 3)}%`} />}
      {tss && <Readout label="train: индексы" value={`0…${f.train.length - 1}`} />}
    </>}>
      <div className="cv-grid" style={{ gridTemplateColumns: `auto repeat(${N}, 1fr)` }}>
        {fs.map((fo, r) => {
          const val = new Set(fo.val);
          const tr = new Set(fo.train);
          return [
            <div key={`l${r}`} className={`cv-label ${r === step ? 'active' : ''}`}>{r + 1}</div>,
            ...Array.from({ length: N }, (_, i) => (
              <div key={`${r}-${i}`} className={`cv-cell ${val.has(i) ? 'val' : tr.has(i) ? 'train' : 'off'} ${r === step ? 'active' : ''}`}>
                {!tss && <span className={`cv-dot ${Y[i] ? 'c1' : 'c0'}`} />}
              </div>
            )),
          ];
        })}
      </div>
      <div className="muted small cv-legend"><span className="cv-sw train" /> train <span className="cv-sw val" /> val {tss && <><span className="cv-sw off" /> не используется</>} {tss && '· время →'}</div>
    </SimFigure>
  );
}
