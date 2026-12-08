import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useReducedMotion } from '../sims/hooks';
import { createStage, type Stage, type StageOptions } from './stage';

export interface SimLoop {
  /** Вызывается каждый кадр; dt — секунды реального времени (уже умноженные на скорость). */
  frame: (dt: number) => void;
  dispose?: () => void;
}

/**
 * Обёртка 3D-модели: холст, кнопки «пауза / скорость / вернуть вид», панель ползунков и графики.
 * setup вызывается один раз; параметры модель читает из ref, поэтому ползунки не пересоздают сцену.
 */
export function SimFrame({ title, stage: stageOpts, setup, controls, below, readouts, height = 360, animated = false }: {
  title: string;
  stage: StageOptions;
  setup: (stage: Stage) => SimLoop;
  controls: ReactNode;
  readouts?: ReactNode;
  below?: ReactNode;
  height?: number;
  /** Есть ли в модели движение во времени (тогда показываем «пауза / скорость»). */
  animated?: boolean;
}) {
  const holder = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  // prefers-reduced-motion: анимация стартует на паузе, запускается кнопкой
  const reduced = useReducedMotion();
  const [paused, setPaused] = useState(reduced);
  const [speed, setSpeed] = useState(1);
  const [failed, setFailed] = useState(false);
  const pausedRef = useRef(paused);
  const speedRef = useRef(speed);
  pausedRef.current = paused;
  speedRef.current = speed;
  const setupRef = useRef(setup);

  useEffect(() => {
    const el = holder.current;
    if (!el) return;
    let stage: Stage;
    try {
      stage = createStage(el, stageOpts);
    } catch {
      setFailed(true);
      return;
    }
    stageRef.current = stage;
    const loop = setupRef.current(stage);
    let raf = 0;
    let last = performance.now();
    let visible = true;
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
    io.observe(el);
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!visible) return;
      if (!pausedRef.current) loop.frame(dt * speedRef.current);
      stage.controls.update();
      stage.renderer.render(stage.scene, stage.camera);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
      loop.dispose?.();
      stage.dispose();
      stageRef.current = null;
    };
    // сцена создаётся один раз на модель
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <figure className="sim">
      <figcaption className="sim-title">
        <span className="sim-badge">3D</span> {title}
      </figcaption>
      <div className="sim-body">
        <div className="sim-canvas-wrap">
          {failed ? (
            <div className="sim-fallback">Браузер не дал включить WebGL — 3D-модель не запустится. Формулы и графики ниже работают.</div>
          ) : (
            <div ref={holder} className="sim-canvas" style={{ height }} />
          )}
          <div className="sim-toolbar">
            {animated && (
              <>
                <button type="button" className="btn small-btn" onClick={() => setPaused((p) => !p)}>{paused ? '▶ Пуск' : '❚❚ Пауза'}</button>
                <button type="button" className="btn small-btn" onClick={() => setSpeed((s) => (s === 1 ? 0.25 : s === 0.25 ? 0.5 : 1))} title="Скорость времени">
                  ×{speed}
                </button>
              </>
            )}
            <button type="button" className="btn small-btn" onClick={() => stageRef.current?.resetView()}>⟲ Вид</button>
            <span className="muted small sim-hint">тяни мышью или трекпадом — вращение, щипок / колесо — зум</span>
          </div>
          {readouts && <div className="sim-readouts">{readouts}</div>}
        </div>
        <div className="sim-controls">{controls}</div>
      </div>
      {below}
    </figure>
  );
}

export { Slider, Toggle, Readout, fmt, useLatest } from '../sims/controls';
