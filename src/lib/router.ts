import { useEffect, useState } from 'react';

/** Маршрут в hash: #mode или #mode/arg (например, #practice/gauss, #learn/rank). */
export interface Route {
  mode: string;
  arg: string | null;
}

export function parseHash(hash = window.location.hash): Route {
  const h = decodeURIComponent(hash.replace(/^#/, ''));
  const [mode, ...rest] = h.split('/');
  return { mode: mode || '', arg: rest.length ? rest.join('/') : null };
}

/** replaceState — чтобы в офлайн-файле (file://) переходы не плодили историю; событие шлём сами. */
export function navigate(mode: string, arg?: string | null) {
  const h = arg ? `#${mode}/${arg}` : `#${mode}`;
  try {
    window.history.replaceState(null, '', h);
  } catch {
    window.location.hash = h;
  }
  window.dispatchEvent(new HashChangeEvent('hashchange'));
  window.scrollTo(0, 0);
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseHash());
  useEffect(() => {
    const on = () => setRoute(parseHash());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return route;
}
