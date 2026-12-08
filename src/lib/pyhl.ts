/** Минимальная подсветка Python для сниппетов учебника: ключевые слова, строки, комментарии, числа, вызовы. */
const KW = new Set('and as assert break class continue def del elif else except finally for from global if import in is lambda None nonlocal not or pass raise return True False try while with yield'.split(' '));

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const TOKEN = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|f?"(?:\\.|[^"\\\n])*"|f?'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)(?=\s*\()|([A-Za-z_][A-Za-z0-9_]*)/g;

export function highlightPython(src: string): string {
  let out = '';
  let last = 0;
  for (const m of src.matchAll(TOKEN)) {
    out += esc(src.slice(last, m.index));
    const [tok, com, str, num, call, word] = m;
    if (com) out += `<span class="hl-com">${esc(tok)}</span>`;
    else if (str) out += `<span class="hl-str">${esc(tok)}</span>`;
    else if (num) out += `<span class="hl-num">${tok}</span>`;
    else if (call) out += KW.has(call) ? `<span class="hl-kw">${call}</span>` : `<span class="hl-fn">${call}</span>`;
    else if (word) out += KW.has(word) ? `<span class="hl-kw">${word}</span>` : word;
    last = m.index! + tok.length;
  }
  return out + esc(src.slice(last));
}
