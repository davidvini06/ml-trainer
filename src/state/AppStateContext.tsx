import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react';
import { readJson, writeJson } from '../lib/storage';
import { type AppState, STORAGE_KEY, emptyState, restoreState } from './appState';

interface Ctx {
  state: AppState;
  update: (fn: (s: AppState) => AppState) => void;
  reset: () => void;
  saveFailed: boolean;
}

const AppStateContext = createContext<Ctx | null>(null);

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AppState>(() => restoreState(readJson(STORAGE_KEY)));
  const [saveFailed, setSaveFailed] = useState(false);

  useEffect(() => {
    setSaveFailed(!writeJson(STORAGE_KEY, state));
  }, [state]);

  const update = useCallback((fn: (s: AppState) => AppState) => setState(fn), []);
  const reset = useCallback(() => setState(emptyState()), []);

  return <AppStateContext.Provider value={{ state, update, reset, saveFailed }}>{children}</AppStateContext.Provider>;
}

export function useAppState(): Ctx {
  const ctx = useContext(AppStateContext);
  if (!ctx) throw new Error('useAppState вне AppStateProvider');
  return ctx;
}
