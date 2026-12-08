import { Suspense, useEffect, useRef, useState, type ReactNode } from 'react';
import { CodeBlock } from '../components/CodeBlock';
import { Formula, RichText } from '../components/RichText';
import { exerciseById } from '../code/exercises';
import { BLOCK_TITLES, TASK_TYPES } from '../data/taskTypes';
import { CHAPTERS, type Block, type Chapter, type QuizItem } from '../learn/chapters';
import { SIMS } from '../learn/sims';
import { navigate } from '../lib/router';
import { useAppState } from '../state/AppStateContext';

const LAST_KEY = 'ml-trainer:learn-chapter';

const TIP_META = {
  hack: { icon: '💡', title: 'Лайфхак' },
  trap: { icon: '⚠️', title: 'Ловушка' },
  idea: { icon: '🧠', title: 'Фишка' },
} as const;

function BlockView({ block }: { block: Block }) {
  switch (block.type) {
    case 'h':
      return <h4 className="learn-h4">{block.text}</h4>;
    case 'text':
      return <RichText className="learn-text" text={block.text} block />;
    case 'formula':
      return (
        <div className="learn-formula">
          <Formula tex={block.tex} />
          {block.caption && <RichText className="learn-caption" text={block.caption} block />}
        </div>
      );
    case 'tip': {
      const meta = TIP_META[block.kind];
      return (
        <aside className={`learn-tip ${block.kind}`}>
          <span className="tip-icon" aria-hidden>{meta.icon}</span>
          <div><div className="tip-title">{meta.title}</div><RichText text={block.text} block /></div>
        </aside>
      );
    }
  }
}

function Quiz({ items }: { items: QuizItem[] }) {
  const [picked, setPicked] = useState<(number | null)[]>(() => items.map(() => null));
  return (
    <div className="quiz">
      {items.map((it, qi) => {
        const p = picked[qi];
        return (
          <div className="quiz-item" key={qi}>
            <div className="quiz-q"><span className="quiz-n">{qi + 1}.</span> <RichText text={it.q} /></div>
            <div className="quiz-options" role="radiogroup">
              {it.options.map((o, oi) => {
                const state = p === null ? '' : oi === it.correct ? 'ok' : oi === p ? 'bad' : 'dim';
                return (
                  <button key={oi} type="button" className={`quiz-opt ${state}`} aria-pressed={p === oi}
                    onClick={() => setPicked((arr) => arr.map((x, i) => (i === qi ? oi : x)))}>
                    <RichText text={o} />
                  </button>
                );
              })}
            </div>
            {p !== null && (
              <div className={`quiz-explain ${p === it.correct ? 'ok-text' : 'bad-text'}`}>
                {p === it.correct ? '✓ Верно. ' : '✗ Не совсем. '}<RichText text={it.explain} />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function Section({ title, children, className = '' }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={`learn-section ${className}`} data-section>
      <h3 className="learn-h">{title}</h3>
      {children}
    </section>
  );
}

/** J / K — к следующей / предыдущей секции главы. */
function useSectionKeys() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if ((e.target as HTMLElement).closest('input, textarea, select')) return;
      if (e.key !== 'j' && e.key !== 'k' && e.key !== 'о' && e.key !== 'л') return;
      const down = e.key === 'j' || e.key === 'о';
      const secs = [...document.querySelectorAll<HTMLElement>('[data-section]')];
      const y = 90;
      const tops = secs.map((s) => s.getBoundingClientRect().top);
      const target = down ? secs[tops.findIndex((t) => t > y + 4)] : secs[tops.map((t) => t < y - 4).lastIndexOf(true)];
      if (target) {
        e.preventDefault();
        window.scrollTo({ top: window.scrollY + target.getBoundingClientRect().top - y + 10, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}

function ChapterView({ chapter, index, onGo }: { chapter: Chapter; index: number; onGo: (id: string) => void }) {
  const { state, update } = useAppState();
  const done = state.learnDone.includes(chapter.id);
  const prev = CHAPTERS[index - 1];
  const next = CHAPTERS[index + 1];
  const toggleDone = () => update((s) => ({ ...s, learnDone: done ? s.learnDone.filter((x) => x !== chapter.id) : [...s.learnDone, chapter.id] }));

  return (
    <article className="chapter">
      <header className="chapter-head">
        <div className="card-topic">{BLOCK_TITLES[chapter.block]} · глава {index + 1}</div>
        <h2>{chapter.title}</h2>
        <p className="chapter-tagline">{chapter.tagline}</p>
      </header>

      <Section title="Зачем это вообще"><RichText className="learn-text" text={chapter.why} block /></Section>
      <Section title="Суть за 30 секунд" className="essence"><RichText className="learn-text" text={chapter.essence} block /></Section>
      <Section title="Покрути сам">
        {chapter.sims.map((id) => {
          const Sim = SIMS[id];
          return (
            <Suspense key={id} fallback={<div className="sim sim-loading muted">Загружаю модель…</div>}>
              <Sim />
            </Suspense>
          );
        })}
      </Section>
      <Section title="Формулы">{chapter.theory.map((b, i) => <BlockView key={i} block={b} />)}</Section>
      <Section title="Как это выглядит в коде">
        {chapter.code.map((c, i) => <CodeBlock key={i} src={c.src} caption={c.caption} />)}
      </Section>
      <Section title="Типичные факапы">
        <div className="fails">
          {chapter.fails.map((f, i) => (
            <div key={i} className="fail"><div className="fail-title">⚠️ <RichText text={f.title} /></div><RichText text={f.text} block /></div>
          ))}
        </div>
      </Section>
      <Section title="Мини-проверка"><Quiz items={chapter.quiz} /></Section>
      <Section title="Шпаргалка">
        <div className="cheat">
          <div><div className="panel-title">Знать</div><ul>{chapter.cheat.know.map((s, i) => <li key={i}><RichText text={s} /></li>)}</ul></div>
          <div><div className="panel-title">Уметь вывести</div><ul>{chapter.cheat.derive.map((s, i) => <li key={i}><RichText text={s} /></li>)}</ul></div>
        </div>
      </Section>

      <div className="chapter-end">
        <div className="row">
          <span className="muted">Решить такое:</span>
          {chapter.practice.filter((t) => TASK_TYPES[t]).map((t) => (
            <button key={t} type="button" className="btn small-btn" onClick={() => navigate('practice', t)}>{TASK_TYPES[t].title}</button>
          ))}
        </div>
        <div className="row">
          <span className="muted">Написать самому:</span>
          {chapter.exercises.map((id) => exerciseById(id)).filter(Boolean).map((ex) => (
            <button key={ex!.id} type="button" className="btn small-btn" onClick={() => navigate('code', ex!.id)}>
              {state.code[ex!.id]?.passed ? '✓ ' : '⌨ '}{ex!.title}
            </button>
          ))}
        </div>
        <button type="button" className={`btn big ${done ? 'ok' : 'primary'}`} onClick={toggleDone}>
          {done ? '✓ Глава разобрана' : 'Я разобрался — отметить главу'}
        </button>
        <div className="row nav-row">
          <button type="button" className="btn" disabled={!prev} onClick={() => prev && onGo(prev.id)}>← {prev ? prev.title : ''}</button>
          <button type="button" className="btn" disabled={!next} onClick={() => next && onGo(next.id)}>{next ? next.title : ''} →</button>
        </div>
      </div>
    </article>
  );
}

function readLast(): string {
  try {
    const id = localStorage.getItem(LAST_KEY);
    return CHAPTERS.some((c) => c.id === id) ? id! : CHAPTERS[0].id;
  } catch {
    return CHAPTERS[0].id;
  }
}

export function LearnMode({ arg }: { arg: string | null }) {
  const { state } = useAppState();
  const current = arg && CHAPTERS.some((c) => c.id === arg) ? arg : readLast();
  const index = CHAPTERS.findIndex((c) => c.id === current);
  const chapter = CHAPTERS[index];
  const go = (id: string) => navigate('learn', id);
  const tocRef = useRef<HTMLElement>(null);
  useSectionKeys();

  useEffect(() => {
    try { localStorage.setItem(LAST_KEY, current); } catch { /* не критично */ }
    document.title = `${chapter.title} — ML с нуля`;
    return () => { document.title = 'ML с нуля: учебник, практика, код'; };
  }, [current, chapter.title]);

  const blocks = [...new Set(CHAPTERS.map((c) => c.block))];
  const doneCount = state.learnDone.filter((id) => CHAPTERS.some((c) => c.id === id)).length;
  return (
    <section className="learn learn-layout">
      <nav className="toc" ref={tocRef} aria-label="Оглавление">
        <div className="toc-head">Оглавление <span className="muted small">{doneCount}/{CHAPTERS.length}</span></div>
        {blocks.map((b) => (
          <div key={b} className="toc-block">
            <div className="toc-block-title">{BLOCK_TITLES[b]}</div>
            {CHAPTERS.filter((c) => c.block === b).map((c) => {
              const i = CHAPTERS.indexOf(c);
              const isDone = state.learnDone.includes(c.id);
              return (
                <button type="button" key={c.id} className={`toc-item ${c.id === current ? 'active' : ''} ${isDone ? 'done' : ''}`} aria-current={c.id === current} onClick={() => go(c.id)}>
                  <span className="toc-num">{isDone ? '✓' : i + 1}</span>
                  <span>{c.title}</span>
                </button>
              );
            })}
          </div>
        ))}
        <div className="toc-keys muted small"><kbd>J</kbd>/<kbd>K</kbd> — по секциям, <kbd>1</kbd>–<kbd>5</kbd> — режимы</div>
      </nav>
      <ChapterView key={chapter.id} chapter={chapter} index={index} onGo={go} />
    </section>
  );
}
