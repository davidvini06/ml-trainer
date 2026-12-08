import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { CodeBlock } from '../components/CodeBlock';
import { RichText } from '../components/RichText';
import { EXERCISES, exerciseById, type Exercise } from '../code/exercises';
import type { RunResult, Stage } from '../code/protocol';
import { runPython, type RunOutcome } from '../code/runner';
import { BLOCK_TITLES } from '../data/taskTypes';
import { navigate } from '../lib/router';
import { recordCode } from '../state/appState';
import { useAppState } from '../state/AppStateContext';

const STAGE_TEXT: Record<Stage, string> = {
  loading: 'Загружаю Python (Pyodide) — при первом запуске это 10–30 секунд…',
  packages: 'Подключаю numpy / scikit-learn…',
  running: 'Выполняю тесты…',
};

/** Редактор на textarea: Tab — 4 пробела, Shift+Tab — снять отступ, Enter сохраняет отступ, ⌘Enter — запуск. */
function Editor({ value, onChange, onRun }: { value: string; onChange: (v: string) => void; onRun: () => void }) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const edit = (el: HTMLTextAreaElement, text: string, start: number, end: number, caret: number) => {
    const v = el.value.slice(0, start) + text + el.value.slice(end);
    onChange(v);
    requestAnimationFrame(() => { el.selectionStart = el.selectionEnd = caret; });
  };
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    const el = e.currentTarget;
    const { selectionStart: s, selectionEnd: t, value: v } = el;
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); onRun(); return; }
    if (e.key === 'Tab' && !e.shiftKey && s === t) { e.preventDefault(); edit(el, '    ', s, t, s + 4); return; }
    if (e.key === 'Tab' && e.shiftKey) {
      e.preventDefault();
      const lineStart = v.lastIndexOf('\n', s - 1) + 1;
      const m = /^ {1,4}/.exec(v.slice(lineStart));
      if (m) edit(el, '', lineStart, lineStart + m[0].length, Math.max(lineStart, s - m[0].length));
      return;
    }
    if (e.key === 'Enter' && !e.shiftKey && s === t) {
      e.preventDefault();
      const lineStart = v.lastIndexOf('\n', s - 1) + 1;
      const line = v.slice(lineStart, s);
      let indent = /^\s*/.exec(line)![0];
      if (/:\s*$/.test(line)) indent += '    ';
      edit(el, `\n${indent}`, s, t, s + 1 + indent.length);
    }
  };
  const lines = value.split('\n').length;
  return (
    <div className="editor">
      <div className="editor-gutter" aria-hidden>{Array.from({ length: lines }, (_, i) => <div key={i}>{i + 1}</div>)}</div>
      <textarea ref={ref} className="editor-area" value={value} spellCheck={false} autoCapitalize="off" autoCorrect="off"
        onChange={(e) => onChange(e.target.value)} onKeyDown={onKey} rows={Math.max(14, lines + 1)} aria-label="Код на Python" />
    </div>
  );
}

function Results({ outcome, stage }: { outcome: RunOutcome | null; stage: Stage | null }) {
  if (stage) return <div className="panel run-status"><span className="spinner" aria-hidden /> {STAGE_TEXT[stage]}</div>;
  if (!outcome) return <div className="panel muted">Нажми «Запустить тесты» или <kbd>⌘</kbd><kbd>Enter</kbd>.</div>;
  if (outcome.kind === 'offline') return <div className="panel warning-panel"><b>Python не загрузился.</b><RichText text={outcome.message} block /></div>;
  if (outcome.kind === 'timeout') return <div className="panel bad-panel"><b>Код работал дольше 20 секунд и был остановлен.</b> Похоже на бесконечный цикл или слишком много итераций.</div>;
  if (outcome.kind === 'error') return <div className="panel bad-panel"><b>Ошибка среды:</b> <pre className="tb">{outcome.message}</pre></div>;
  const r: RunResult = outcome.result;
  const passed = r.tests.filter((t) => t.ok).length;
  return (
    <div className="panel results">
      {r.error ? (
        <div className="bad-text"><b>Код упал до запуска тестов:</b><pre className="tb">{r.error}</pre></div>
      ) : (
        <>
          <div className={`results-head ${passed === r.tests.length ? 'ok-text' : 'bad-text'}`}>
            {passed === r.tests.length ? `✓ Все тесты пройдены (${passed})` : `Пройдено ${passed} из ${r.tests.length}`}
          </div>
          <ul className="test-list">
            {r.tests.map((t, i) => (
              <li key={i} className={t.ok ? 'ok' : 'bad'}>
                <span>{t.ok ? '✓' : '✗'}</span>
                <div><div>{t.name}</div>{!t.ok && <pre className="tb">{t.message}</pre>}</div>
              </li>
            ))}
          </ul>
        </>
      )}
      {r.stdout && <details className="stdout" open><summary>print-вывод</summary><pre>{r.stdout}</pre></details>}
    </div>
  );
}

function ExerciseView({ ex }: { ex: Exercise }) {
  const { state, update } = useAppState();
  const stat = state.code[ex.id];
  const [code, setCode] = useState(() => state.drafts[ex.id] ?? ex.starter);
  const [outcome, setOutcome] = useState<RunOutcome | null>(null);
  const [stage, setStage] = useState<Stage | null>(null);
  const [hints, setHints] = useState(stat?.hints ?? 0);
  const [showSolution, setShowSolution] = useState(false);
  // сброс без confirm(): диалоги браузера блокируют страницу — просим второй клик
  const [armed, setArmed] = useState(false);

  // черновик сохраняется с небольшой задержкой
  useEffect(() => {
    const id = setTimeout(() => update((s) => (s.drafts[ex.id] === code ? s : { ...s, drafts: { ...s.drafts, [ex.id]: code } })), 400);
    return () => clearTimeout(id);
  }, [code, ex.id, update]);

  const run = useCallback(async () => {
    if (stage) return;
    setOutcome(null);
    setStage('loading');
    const o = await runPython({ code, tests: ex.tests, packages: ex.packages }, setStage);
    setStage(null);
    setOutcome(o);
    if (o.kind === 'result') {
      const ok = !o.result.error && o.result.tests.length > 0 && o.result.tests.every((t) => t.ok);
      update((s) => recordCode(s, ex.id, (c) => ({ ...c, runs: c.runs + 1, passed: c.passed || ok })));
    }
  }, [code, ex, stage, update]);

  const openHint = () => {
    const n = Math.min(ex.hints.length, hints + 1);
    setHints(n);
    update((s) => recordCode(s, ex.id, (c) => ({ ...c, hints: Math.max(c.hints, n) })));
  };
  const openSolution = () => {
    setShowSolution(true);
    update((s) => recordCode(s, ex.id, (c) => ({ ...c, peeked: c.peeked || !c.passed })));
  };

  return (
    <div className="code-layout">
      <div className="code-main">
        <div className="card">
          <div className="problem-head">
            <span className="problem-type">{BLOCK_TITLES[ex.block]}</span>
            {stat?.passed && <span className="tag ok-text">✓ решено</span>}
            <button type="button" className="link-btn push-right" onClick={() => navigate('learn', ex.chapter)}>§ глава учебника</button>
          </div>
          <h3 className="code-title">{ex.title}</h3>
          <RichText className="statement" text={ex.task} block />
        </div>
        <Editor value={code} onChange={setCode} onRun={run} />
        <div className="row">
          <button type="button" className="btn primary" onClick={run} disabled={!!stage}>▶ Запустить тесты <kbd>⌘↵</kbd></button>
          <button type="button" className={`btn ${armed ? 'bad' : ''}`} onClick={() => { if (armed) { setCode(ex.starter); setArmed(false); } else { setArmed(true); setTimeout(() => setArmed(false), 3000); } }}>
            {armed ? 'Точно сбросить? Нажми ещё раз' : 'Сбросить к заготовке'}
          </button>
        </div>
      </div>
      <aside className="code-side">
        <Results outcome={outcome} stage={stage} />
        <div className="panel hint">
          <div className="panel-title">Подсказки ({hints}/{ex.hints.length})</div>
          {ex.hints.slice(0, hints).map((h, i) => <div key={i} className="hint-level"><span className="muted small">уровень {i + 1}</span><RichText text={h} block /></div>)}
          {hints < ex.hints.length && <button type="button" className="btn small-btn" onClick={openHint}>Открыть подсказку {hints + 1}</button>}
        </div>
        <div className="panel solution">
          {showSolution ? <CodeBlock src={ex.solution} caption="Эталонное решение" /> : (
            <button type="button" className="btn small-btn" onClick={openSolution}>Показать эталон</button>
          )}
        </div>
      </aside>
    </div>
  );
}

export function CodeMode({ arg }: { arg: string | null }) {
  const { state } = useAppState();
  const ex = (arg && exerciseById(arg)) || null;
  const blocks = [...new Set(EXERCISES.map((e) => e.block))];
  if (!ex) {
    return (
      <section>
        <header className="mode-head">
          <h2>Код</h2>
          <p className="muted">Допиши функцию — автотесты проверят её прямо в браузере (Python через Pyodide, грузится при первом запуске; нужен интернет). Решено: {EXERCISES.filter((e) => state.code[e.id]?.passed).length} из {EXERCISES.length}.</p>
        </header>
        {blocks.map((b) => (
          <div key={b} className="exercise-group">
            <h3 className="learn-h">{BLOCK_TITLES[b]}</h3>
            <div className="exercise-grid">
              {EXERCISES.filter((e) => e.block === b).map((e) => {
                const st = state.code[e.id];
                return (
                  <button key={e.id} type="button" className={`exercise-card ${st?.passed ? 'done' : ''}`} onClick={() => navigate('code', e.id)}>
                    <div className="exercise-title">{st?.passed ? '✓ ' : ''}{e.title}</div>
                    <div className="muted small">{e.packages.includes('scikit-learn') ? 'numpy + sklearn' : 'numpy'}{st ? ` · запусков: ${st.runs}` : ''}</div>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
        <div className="panel muted small">CatBoost и Optuna в Pyodide недоступны — для них в Блоках 3–4 будут готовые скрипты «запусти локально».</div>
      </section>
    );
  }
  const i = EXERCISES.indexOf(ex);
  return (
    <section>
      <div className="row code-nav">
        <button type="button" className="btn small-btn" onClick={() => navigate('code')}>← все упражнения</button>
        <button type="button" className="btn small-btn" disabled={i === 0} onClick={() => navigate('code', EXERCISES[i - 1].id)}>‹ пред.</button>
        <button type="button" className="btn small-btn" disabled={i === EXERCISES.length - 1} onClick={() => navigate('code', EXERCISES[i + 1].id)}>след. ›</button>
        <span className="muted small">{i + 1} / {EXERCISES.length}</span>
      </div>
      <ExerciseView key={ex.id} ex={ex} />
    </section>
  );
}
