import katex from 'katex';

const TEX_RE = /\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g;

/** Проверяет, что все $…$ в тексте компилируются (throwOnError). Возвращает список ошибок. */
export function texErrors(text: string, where: string): string[] {
  const errs: string[] = [];
  const dollars = (text.match(/\$/g) ?? []).length;
  if (dollars % 2) errs.push(`${where}: нечётное число $`);
  for (const m of text.matchAll(TEX_RE)) {
    try {
      katex.renderToString(m[1] ?? m[2], { throwOnError: true, displayMode: m[1] !== undefined });
    } catch (e) {
      errs.push(`${where}: ${(e as Error).message}`);
    }
  }
  return errs;
}

