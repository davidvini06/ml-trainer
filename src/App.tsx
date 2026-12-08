import { lazy, Suspense, useEffect } from 'react';
import { LearnMode } from './modes/LearnMode';
import { navigate, useRoute } from './lib/router';
import { useAppState } from './state/AppStateContext';

const PracticeMode = lazy(() => import('./modes/PracticeMode').then((m) => ({ default: m.PracticeMode })));
const CodeMode = lazy(() => import('./modes/CodeMode').then((m) => ({ default: m.CodeMode })));
const CardsMode = lazy(() => import('./modes/CardsMode').then((m) => ({ default: m.CardsMode })));
const ProjectsMode = lazy(() => import('./modes/ProjectsMode').then((m) => ({ default: m.ProjectsMode })));
const ProgressMode = lazy(() => import('./modes/ProgressMode').then((m) => ({ default: m.ProgressMode })));

export const MODES = [
  { id: 'learn', label: 'Учебник', icon: '§' },
  { id: 'practice', label: 'Практика', icon: '✎' },
  { id: 'code', label: 'Код', icon: '⌨' },
  { id: 'cards', label: 'Карточки', icon: '⧉' },
  { id: 'projects', label: 'Проекты', icon: '◆' },
  { id: 'progress', label: 'Прогресс', icon: '▤' },
] as const;

/** Цифры 1–6 переключают режимы (когда фокус не в поле ввода). */
function useModeDigits() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const t = e.target as HTMLElement;
      if (t.closest('input, textarea, select, [contenteditable="true"]')) return;
      const i = Number(e.key) - 1;
      if (Number.isInteger(i) && i >= 0 && i < MODES.length) navigate(MODES[i].id);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}

export function App() {
  const route = useRoute();
  const { saveFailed } = useAppState();
  const mode = MODES.some((m) => m.id === route.mode) ? route.mode : 'learn';
  useModeDigits();

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden>∇</span>
          <div>
            <div className="brand-title">ML с нуля</div>
            <div className="brand-sub">учебник · практика · код</div>
          </div>
        </div>
        <nav className="tabs" aria-label="Режимы">
          {MODES.map((m, i) => (
            <button key={m.id} type="button" className={`tab ${mode === m.id ? 'active' : ''}`} aria-current={mode === m.id ? 'page' : undefined} onClick={() => navigate(m.id)} title={`${m.label} (${i + 1})`}>
              <span className="tab-icon" aria-hidden>{m.icon}</span>
              <span className="tab-label">{m.label}</span>
            </button>
          ))}
        </nav>
      </header>
      {saveFailed && <div className="warning save-warning">Браузер не даёт сохранить прогресс (приватный режим или переполнено хранилище) — он пропадёт после закрытия вкладки.</div>}
      <main className={`content mode-${mode}`}>
        <Suspense fallback={<div className="muted loading">Загрузка…</div>}>
          {mode === 'learn' && <LearnMode arg={route.arg} />}
          {mode === 'practice' && <PracticeMode arg={route.arg} />}
          {mode === 'code' && <CodeMode arg={route.arg} />}
          {mode === 'cards' && <CardsMode />}
          {mode === 'projects' && <ProjectsMode />}
          {mode === 'progress' && <ProgressMode />}
        </Suspense>
      </main>
    </div>
  );
}
