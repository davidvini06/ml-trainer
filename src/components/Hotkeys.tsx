import { useEffect, useRef } from 'react';

/**
 * Сочетания с ⌥ (Option). Cmd+H в macOS прячет окно, Cmd+S сохраняет страницу, Cmd+→ в поле ввода
 * переводит курсор в конец строки — поэтому используем ⌥. Ловим по event.code: на Mac ⌥H печатает «˙»,
 * а нам нужна сама клавиша.
 */
export type HotkeyMap = Partial<Record<'KeyH' | 'KeyS' | 'KeyN' | 'KeyL' | 'KeyR', () => void>>;

export function useOptionHotkeys(map: HotkeyMap) {
  const ref = useRef(map);
  ref.current = map;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!e.altKey || e.metaKey || e.ctrlKey) return;
      const fn = ref.current[e.code as keyof HotkeyMap];
      if (fn) {
        e.preventDefault();
        fn();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}

/** Подсказка по клавишам внизу экрана. */
export function HotkeyBar({ items }: { items: [string, string][] }) {
  return (
    <footer className="hotkey-bar" aria-label="Клавиши">
      {items.map(([k, label]) => (
        <span key={k} className="hotkey"><kbd>{k}</kbd> {label}</span>
      ))}
    </footer>
  );
}
