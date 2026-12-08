import { useEffect, useRef, useState, type RefObject } from 'react';

/** Пользователь попросил меньше анимации (системная настройка). */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches);
  useEffect(() => {
    const mq = matchMedia('(prefers-reduced-motion: reduce)');
    const on = () => setReduced(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return reduced;
}

/** Элемент виден на экране (анимации вне экрана ставим на паузу). */
export function useInView<T extends Element>(): [RefObject<T | null>, boolean] {
  const ref = useRef<T>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting), { rootMargin: '40px' });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return [ref, visible];
}

/**
 * Пошаговый «плеер»: tick вызывается раз в intervalMs, пока playing и элемент виден.
 * При prefers-reduced-motion автопроигрывание не стартует само — только по кнопке.
 */
export function useTicker(playing: boolean, visible: boolean, intervalMs: number, tick: () => void) {
  const fn = useRef(tick);
  fn.current = tick;
  useEffect(() => {
    if (!playing || !visible) return;
    const id = setInterval(() => fn.current(), intervalMs);
    return () => clearInterval(id);
  }, [playing, visible, intervalMs]);
}
