import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HotkeyBar, useOptionHotkeys } from '../components/Hotkeys';
import { RichText } from '../components/RichText';
import { BANK_BLOCKS, loadBlock } from '../data/bank';
import { BLOCK_TITLES, TASK_LIST, TASK_TYPES } from '../data/taskTypes';
import { checkAnswer, formatAnswer, type Verdict } from '../lib/check';
import { navigate } from '../lib/router';
import { isWeak, pickProblem, typeWeight, weightedPick } from '../lib/select';
import type { Problem } from '../lib/types';
import { recordAttempt, rememberSeen } from '../state/appState';
import { useAppState } from '../state/AppStateContext';

const MIX = 'mix';

function useBank(): Problem[] | null {
  const [bank, setBank] = useState<Problem[] | null>(null);
  useEffect(() => {
    let alive = true;
    Promise.all(BANK_BLOCKS.map(loadBlock)).then((parts) => { if (alive) setBank(parts.flat()); });
    return () => { alive = false; };
  }, []);
  return bank;
}

function Solver({ problem, onNext }: { problem: Problem; onNext: () => void }) {
  const { update } = useAppState();
  const [inputs, setInputs] = useState<(string | number | null)[]>(() => problem.answers.map((a) => (a.kind === 'choice' ? null : '')));
  const [verdicts, setVerdicts] = useState<Verdict[] | null>(null);
  const [showHint, setShowHint] = useState(false);
  const [showSteps, setShowSteps] = useState(false);
  const [recorded, setRecorded] = useState(false);
  const firstInput = useRef<HTMLInputElement>(null);
  const type = TASK_TYPES[problem.type];
  const allOk = verdicts?.every((v) => v === 'ok') ?? false;

  useEffect(() => { firstInput.current?.focus(); }, []);

  const check = useCallback(() => {
    if (allOk) { onNext(); return; }
    const v = problem.answers.map((a, i) => checkAnswer(a, inputs[i]));
    setVerdicts(v);
    if (v.some((x) => x === 'invalid')) return;
    const ok = v.every((x) => x === 'ok');
    // засчитываем только первую полноценную попытку и только если решение не подсмотрено
    if (!recorded) {
      setRecorded(true);
      update((s) => recordAttempt(rememberSeen(s, problem.type, problem.id), problem.type, ok && !showSteps));
    }
  }, [allOk, inputs, onNext, problem, recorded, showSteps, update]);

  const reveal = () => {
    if (!recorded) {
      setRecorded(true);
      update((s) => recordAttempt(rememberSeen(s, problem.type, problem.id), problem.type, false));
    }
    setShowSteps(true);
  };

  useOptionHotkeys({
    KeyN: onNext,
    KeyH: () => setShowHint((h) => !h),
    KeyS: reveal,
    KeyL: () => navigate('learn', problem.chapter),
  });

  const setInput = (i: number, v: string | number) => {
    setInputs((arr) => arr.map((x, j) => (j === i ? v : x)));
    setVerdicts(null);
  };

  // в вопросах с выбором цифры 1–4 выбирают вариант (перехватываем раньше глобального переключения режимов), Enter — проверить
  const choiceIdx = problem.answers.findIndex((a) => a.kind === 'choice');
  useEffect(() => {
    if (choiceIdx < 0) return;
    const spec = problem.answers[choiceIdx];
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest('input, textarea')) return;
      const k = Number(e.key);
      if (spec.kind === 'choice' && Number.isInteger(k) && k >= 1 && k <= spec.options.length) {
        e.preventDefault();
        e.stopImmediatePropagation();
        setInput(choiceIdx, k - 1);
      } else if (e.key === 'Enter' && !(e.target as HTMLElement).closest('button')) {
        e.preventDefault();
        check();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [choiceIdx, problem, check]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="solver-grid">
      <div className="solver-main card">
        <div className="problem-head">
          <span className="problem-type">{type?.title ?? problem.type}</span>
          <span className="muted small problem-id">{problem.id}</span>
        </div>
        <RichText className="statement" text={problem.statement} block />
        <form className="answer-fields" onSubmit={(e) => { e.preventDefault(); check(); }}>
          {problem.answers.map((a, i) => {
            const v = verdicts?.[i];
            const cls = v === 'ok' ? 'ok' : v === 'bad' ? 'bad' : '';
            if (a.kind === 'choice') {
              return (
                <div key={i} className="choice" role="radiogroup">
                  {a.options.map((o, oi) => {
                    const picked = inputs[i] === oi;
                    const st = verdicts ? (oi === a.correct && (allOk || showSteps) ? 'ok' : picked && v === 'bad' ? 'bad' : '') : '';
                    return (
                      <button key={oi} type="button" className={`choice-opt ${picked ? 'active' : ''} ${st}`} aria-pressed={picked}
                        onClick={() => setInput(i, oi)}>
                        <span className="choice-key">{oi + 1}</span> <RichText text={o} />
                      </button>
                    );
                  })}
                </div>
              );
            }
            return (
              <label key={i} className="answer-row">
                <span className="answer-label">{a.label}</span>
                <span className={`answer-input ${cls}`}>
                  <input ref={i === 0 ? firstInput : undefined} value={String(inputs[i] ?? '')} onChange={(e) => setInput(i, e.target.value)}
                    inputMode={a.kind === 'number' ? 'decimal' : 'text'} autoComplete="off" spellCheck={false}
                    placeholder={a.kind === 'shape' ? '(3, 4) или «ошибка»' : 'число: 1,25 или 5/4'} aria-invalid={v === 'bad'} />
                </span>
                {v === 'invalid' && <span className="field-msg bad">не понял ввод</span>}
              </label>
            );
          })}
          <div className="row actions">
            <button type="submit" className="btn primary">{allOk ? 'Дальше →' : 'Проверить'}</button>
            <button type="button" className="btn" onClick={onNext}>Другая задача</button>
          </div>
        </form>
        {verdicts && !verdicts.includes('invalid') && (
          <div className={`verdict ${allOk ? 'ok' : 'bad'}`}>
            {allOk ? '✓ Верно!' : '✗ Пока нет. Попробуй ещё или открой подсказку.'}
          </div>
        )}
        {allOk && problem.answers[0].kind === 'choice' && <div className="panel solution"><RichText text={problem.answers[0].explain} block /></div>}
      </div>
      <aside className="solver-side">
        <button type="button" className={`side-toggle ${showHint ? 'open' : ''}`} onClick={() => setShowHint((h) => !h)}>💡 Подсказка <kbd>⌥H</kbd></button>
        {showHint && <div className="panel hint"><RichText text={problem.hint} block /></div>}
        <button type="button" className={`side-toggle ${showSteps ? 'open' : ''}`} onClick={reveal}>📖 Решение <kbd>⌥S</kbd></button>
        {showSteps && (
          <div className="panel solution">
            <ol className="steps">{problem.steps.map((s, i) => <li key={i}><RichText text={s} /></li>)}</ol>
            <div className="final-answer">
              <span className="muted">Ответ:</span>
              {problem.answers.map((a, i) => (
                <span key={i} className="answer-chip">{a.kind !== 'choice' ? `${a.label} = ` : ''}<RichText text={formatAnswer(a)} /></span>
              ))}
            </div>
          </div>
        )}
        <button type="button" className="side-toggle" onClick={() => navigate('learn', problem.chapter)}>§ Глава учебника <kbd>⌥L</kbd></button>
      </aside>
    </div>
  );
}

export function PracticeMode({ arg }: { arg: string | null }) {
  const { state, update } = useAppState();
  const bank = useBank();
  const selected = arg && (TASK_TYPES[arg] || arg in BLOCK_TITLES) ? arg : MIX;
  const [problem, setProblem] = useState<Problem | null>(null);
  const [counter, setCounter] = useState(0);
  const typesInBank = useMemo(() => new Set(bank?.map((p) => p.type) ?? []), [bank]);

  const next = useCallback(() => {
    if (!bank) return;
    let typeId: string | undefined;
    if (TASK_TYPES[selected]) typeId = selected;
    else {
      const pool = TASK_LIST.filter((t) => typesInBank.has(t.id) && (selected === MIX || t.block === selected));
      typeId = weightedPick(pool, (t) => typeWeight(state.stats[t.id]), Math.random)?.id;
    }
    if (!typeId) return;
    const pool = bank.filter((p) => p.type === typeId);
    const p = pickProblem(pool, state.recent[typeId] ?? [], Math.random, problem?.id);
    if (p) {
      setProblem(p);
      setCounter((c) => c + 1);
      update((s) => rememberSeen(s, p.type, p.id));
    }
  }, [bank, selected, state.stats, state.recent, typesInBank, problem?.id, update]);

  // новая задача при смене фильтра или загрузке банка
  useEffect(() => { next(); }, [bank, selected]); // eslint-disable-line react-hooks/exhaustive-deps

  const blocks = [...new Set(TASK_LIST.filter((t) => typesInBank.has(t.id)).map((t) => t.block))];
  const stat = (id: string) => state.stats[id];

  return (
    <section className="practice">
      <header className="mode-head">
        <h2>Практика</h2>
        <p className="muted">Числовые задачи с точной проверкой и вопросы на понимание. В режиме «Вперемешку» слабые типы выпадают чаще.</p>
      </header>
      <div className="practice-layout">
        <nav className="type-nav" aria-label="Типы задач">
          <button type="button" className={`type-chip ${selected === MIX ? 'active' : ''}`} onClick={() => navigate('practice', MIX)}>🎲 Вперемешку (слабые чаще)</button>
          {blocks.map((b) => (
            <div key={b} className="type-group">
              <button type="button" className={`type-group-title ${selected === b ? 'active' : ''}`} onClick={() => navigate('practice', b)}>{BLOCK_TITLES[b]}</button>
              {TASK_LIST.filter((t) => t.block === b && typesInBank.has(t.id)).map((t) => {
                const st = stat(t.id);
                return (
                  <button key={t.id} type="button" className={`type-chip ${selected === t.id ? 'active' : ''}`} onClick={() => navigate('practice', t.id)}>
                    <span>{t.title}</span>
                    {st && <span className={`type-stat ${isWeak(st) ? 'bad-text' : 'muted'}`}>{st.correct}/{st.attempts}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>
        <div>
          {!bank && <div className="muted loading">Загружаю банк задач…</div>}
          {problem && <Solver key={`${problem.id}-${counter}`} problem={problem} onNext={next} />}
        </div>
      </div>
      <HotkeyBar items={[['Enter', 'проверить / дальше'], ['⌥N', 'другая'], ['⌥H', 'подсказка'], ['⌥S', 'решение'], ['⌥L', 'глава']]} />
    </section>
  );
}
