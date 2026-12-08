import katex from 'katex';
import { useMemo } from 'react';

const TEX_RE = /\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g;

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** Обычный текст: экранирование + **жирный**. */
function plainHtml(s: string): string {
  return escapeHtml(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\n\n/g, '<br><br>');
}

/** Текст с формулами: $…$ — в строке, $$…$$ — отдельной строкой. */
export function renderRich(text: string): string {
  let html = '';
  let last = 0;
  for (const m of text.matchAll(TEX_RE)) {
    html += plainHtml(text.slice(last, m.index));
    const display = m[1] !== undefined;
    html += katex.renderToString(display ? m[1] : m[2], { throwOnError: false, displayMode: display });
    last = m.index! + m[0].length;
  }
  return html + plainHtml(text.slice(last));
}

export function RichText({ text, className, block = false }: { text: string; className?: string; block?: boolean }) {
  const html = useMemo(() => renderRich(text), [text]);
  const Tag = block ? 'div' : 'span';
  return <Tag className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}

export function Formula({ tex, display = true }: { tex: string; display?: boolean }) {
  const html = useMemo(() => katex.renderToString(tex, { throwOnError: false, displayMode: display }), [tex, display]);
  return <div className="formula" dangerouslySetInnerHTML={{ __html: html }} />;
}
