// Reading the question and checking the written answer. The same rules as src/legmap/rag.py.

/** The search knows only English. True when a fifth of the letters are from another script. */
export function foreign(q) {
  const letters = q.match(/\p{L}/gu) ?? [];
  return letters.length > 0 && letters.filter((c) => !/[\u0000-\u024f\u2000-\u206f]/.test(c)).length / letters.length >= 0.2;
}
const ABBREVIATED = /(?:\b(?:H\.R|S|Sen|Rep|Res|Con|J|Inc|Corp|Co|Ltd|L\.L\.C|Jr|Sr|Dr|Mr|Ms|Mrs|St|No|Nos|Pub|U\.S|U\.S\.A|vs|e\.g|i\.e|etc|Gov|Dept|Sec|Art|Fig)|\b[A-Z])\.$/;
export function sentences(text) {
  return text.split("\n").flatMap((line) => {
    const parts = [];
    for (const p of line.replace(/\*\*|__|^\s*(?:[-*+]|\d+[.)]|#+)\s+/g, "").trim().split(/(?<=[.!?])\s+(?=[A-Z"'“(*])/)) parts.length && ABBREVIATED.test(parts.at(-1)) ? (parts[parts.length - 1] += ` ${p}`) : parts.push(p);
    return parts.map((p) => p.trim()).filter(Boolean);
  });
}
/** Source numbers that do not exist, and sentences that name no source. */
export function check(text, n) {
  const cited = [...new Set([...text.matchAll(/\[S(\d+)\]/g)].map((m) => +m[1]))];
  return { cited: cited.filter((c) => c >= 1 && c <= n), unknown: cited.filter((c) => c < 1 || c > n), uncited: sentences(text).filter((s) => s.length > 40 && !/\[S\d+\]/.test(s) && !s.endsWith(":")) };
}
