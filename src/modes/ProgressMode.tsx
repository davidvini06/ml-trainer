import { useState } from 'react';
import { EXERCISES } from '../code/exercises';
import { CARDS } from '../data/cards';
import { ALL_STEP_KEYS, PROJECTS, stepKey } from '../data/projects';
import { BLOCK_TITLES, TASK_LIST } from '../data/taskTypes';
import { CHAPTERS } from '../learn/chapters';
import { countLearned } from '../lib/leitner';
import { navigate } from '../lib/router';
import { isWeak } from '../lib/select';
import type { BlockId } from '../lib/types';
import { useAppState } from '../state/AppStateContext';

function Bar({ value, total }: { value: number; total: number }) {
  const pct = total ? Math.round((value / total) * 100) : 0;
  return (
    <div className="bar" title={`${value} из ${total}`}>
      <div className="bar-fill" style={{ width: `${pct}%` }} />
      <span className="bar-text">{value}/{total}</span>
    </div>
  );
}

export function ProgressMode() {
  const { state, reset } = useAppState();
  const [armed, setArmed] = useState(false);
  const blocks = [...new Set([...CHAPTERS.map((c) => c.block), ...TASK_LIST.map((t) => t.block)])] as BlockId[];
  const weak = TASK_LIST.filter((t) => isWeak(state.stats[t.id]));
  const totalAttempts = Object.values(state.stats).reduce((s, x) => s + x.attempts, 0);
  const totalCorrect = Object.values(state.stats).reduce((s, x) => s + x.correct, 0);
  return (
    <section>
      <header className="mode-head">
        <h2>Прогресс</h2>
        <p className="muted">Всё хранится только в этом браузере (localStorage). Слабые места — типы задач с точностью ниже 70% или с ошибкой в последней попытке; в «Практике → Вперемешку» они выпадают чаще.</p>
      </header>
      <div className="summary-cards">
        <div className="card stat-card"><div className="stat-big">{state.learnDone.length}/{CHAPTERS.length}</div><div className="muted">глав разобрано</div></div>
        <div className="card stat-card"><div className="stat-big">{totalAttempts ? Math.round((totalCorrect / totalAttempts) * 100) : 0}%</div><div className="muted">верных из {totalAttempts} задач</div></div>
        <div className="card stat-card"><div className="stat-big">{EXERCISES.filter((e) => state.code[e.id]?.passed).length}/{EXERCISES.length}</div><div className="muted">упражнений «Код»</div></div>
        <div className="card stat-card"><div className="stat-big">{countLearned(CARDS.map((c) => c.id), state.deck)}/{CARDS.length}</div><div className="muted">карточек выучено</div></div>
        <div className="card stat-card"><div className="stat-big">{ALL_STEP_KEYS.filter((k) => state.projects.includes(k)).length}/{ALL_STEP_KEYS.length}</div><div className="muted">шагов проектов</div></div>
      </div>

      <div className="card">
        <div className="panel-title">Проекты</div>
        <div className="progress-grid">
          {PROJECTS.map((p) => [
            <button key={`l${p.id}`} type="button" className="link-btn" onClick={() => navigate('projects')}>{p.title}</button>,
            <Bar key={`b${p.id}`} value={p.steps.filter((s) => state.projects.includes(stepKey(p.id, s.id))).length} total={p.steps.length} />,
          ])}
        </div>
      </div>

      {weak.length > 0 && (
        <div className="card border-bad">
          <div className="panel-title">Слабые места</div>
          <div className="row">
            {weak.map((t) => <button key={t.id} type="button" className="btn small-btn bad" onClick={() => navigate('practice', t.id)}>{t.title} · {state.stats[t.id].correct}/{state.stats[t.id].attempts}</button>)}
          </div>
        </div>
      )}

      {blocks.map((b) => {
        const chapters = CHAPTERS.filter((c) => c.block === b);
        const types = TASK_LIST.filter((t) => t.block === b);
        const ex = EXERCISES.filter((e) => e.block === b);
        return (
          <div key={b} className="card">
            <h3 className="learn-h">{BLOCK_TITLES[b]}</h3>
            <div className="progress-grid">
              <span className="muted">Главы</span><Bar value={chapters.filter((c) => state.learnDone.includes(c.id)).length} total={chapters.length} />
              <span className="muted">Код</span><Bar value={ex.filter((e) => state.code[e.id]?.passed).length} total={ex.length} />
            </div>
            <div className="table-wrap">
              <table className="progress-table">
                <thead><tr><th>Тип задач</th><th>Попыток</th><th>Верно</th><th>Серия</th><th /></tr></thead>
                <tbody>
                  {types.map((t) => {
                    const st = state.stats[t.id];
                    return (
                      <tr key={t.id} className={isWeak(st) ? 'weak' : ''}>
                        <td>{t.title}</td>
                        <td className="num">{st?.attempts ?? 0}</td>
                        <td className="num">{st ? `${Math.round((st.correct / st.attempts) * 100)}%` : '—'}</td>
                        <td className="num">{st?.streak ?? 0}</td>
                        <td><button type="button" className="link-btn" onClick={() => navigate('practice', t.id)}>решать →</button></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        );
      })}
      <div className="row">
        <button type="button" className={`btn ${armed ? 'bad' : ''}`} onClick={() => { if (armed) { reset(); setArmed(false); } else { setArmed(true); setTimeout(() => setArmed(false), 3000); } }}>
          {armed ? 'Точно стереть весь прогресс? Нажми ещё раз' : 'Сбросить прогресс'}
        </button>
      </div>
    </section>
  );
}
