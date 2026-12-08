import { useMemo, useState } from 'react';
import { highlightPython } from '../lib/pyhl';

/** Сниппет Python с подсветкой и кнопкой «скопировать». */
export function CodeBlock({ src, caption }: { src: string; caption?: string }) {
  const html = useMemo(() => highlightPython(src), [src]);
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard?.writeText(src).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    }, () => {});
  };
  return (
    <figure className="code-block">
      {caption && <figcaption className="code-caption">{caption}</figcaption>}
      <button type="button" className="btn small-btn code-copy" onClick={copy}>{copied ? '✓ скопировано' : 'копировать'}</button>
      <pre><code dangerouslySetInnerHTML={{ __html: html }} /></pre>
    </figure>
  );
}
