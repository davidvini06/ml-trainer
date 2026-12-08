import { RichText } from '../components/RichText';
import { PROJECTS, stepKey } from '../data/projects';
import { CHAPTERS } from '../learn/chapters';
import { navigate } from '../lib/router';
import { useAppState } from '../state/AppStateContext';

/** Портфолио из трёх проектов: шаги с критериями «готово» и отметками (сохраняются в прогрессе). */
export function ProjectsMode() {
  const { state, update } = useAppState();
  const toggle = (key: string) => update((s) => ({ ...s, projects: s.projects.includes(key) ? s.projects.filter((k) => k !== key) : [...s.projects, key] }));
  return (
    <section>
      <header className="mode-head">
        <h2>Проекты</h2>
        <p className="muted">
          Три проекта для портфолио. У каждого шага — проверяемый критерий «готово»: отмечай шаг, когда критерий выполнен, а не когда «примерно разобрался».
          Проекты делаются у себя (локально, в своём репозитории); здесь — план и чеклист. Отметки сохраняются в этом браузере и видны в «Прогрессе».
        </p>
      </header>
      {PROJECTS.map((p) => {
        const done = p.steps.filter((s) => state.projects.includes(stepKey(p.id, s.id))).length;
        return (
          <article key={p.id} className="card project-card">
            <div className="project-head">
              <h3 className="learn-h">{p.title}</h3>
              <span className={`chip ${done === p.steps.length ? 'active' : ''}`}>{done}/{p.steps.length}</span>
            </div>
            <RichText text={p.goal} block />
            <div className="project-steps">
              {p.steps.map((s, i) => {
                const key = stepKey(p.id, s.id);
                const checked = state.projects.includes(key);
                return (
                  <div key={s.id} className={`project-step ${checked ? 'done' : ''}`}>
                    <label className="project-check">
                      <input type="checkbox" checked={checked} onChange={() => toggle(key)} />
                      <span className="project-step-title">{i + 1}. {s.title}</span>
                    </label>
                    <div className="project-body">
                      <RichText text={s.what} block />
                      <div className="project-done"><b>Готово, если:</b> <RichText text={s.done} /></div>
                      {s.chapters && (
                        <div className="row">
                          {s.chapters.map((c) => {
                            const ch = CHAPTERS.find((x) => x.id === c);
                            return ch ? <button key={c} type="button" className="link-btn" onClick={() => navigate('learn', c)}>§ {ch.title}</button> : null;
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="project-deliverable"><b>Результат:</b> <RichText text={p.deliverable} /></div>
          </article>
        );
      })}
    </section>
  );
}
