// The Ask tab's search, as in src/legmap/rag.py: keyword (BM25) and meaning (sentence vectors) rankings,
// merged by rank, with bills and firms named in the question put first.
import { base, bill, billNo, core, docs, fnv, keyOf, loadBills, once, z } from "./data.js";
import { loadLinks } from "./graph.js";

const RRF_K = 60, POOL = 200, ROUTE_MAX = 6, FIRM_MAX = 8, PER_REF = 2;
const PREFIX = "Represent this sentence for searching relevant passages: ";
const REF = String.raw`\b(h\.?\s?r|s|h\.?\s?res|s\.?\s?res|h\.?\s?j\.?\s?res|s\.?\s?j\.?\s?res|h\.?\s?con\.?\s?res|s\.?\s?con\.?\s?res)\.?\s?(\d+)\b`;
const STOP = new Set("a an and are as at be by for from has have in is it its of on or that the this to was were which with what who whom how did do does".split(" "));
const token = (type, n) => type.replace(/[.\s]/g, "").toLowerCase() + n;

export const tokenize = (text) => (text.replace(new RegExp(REF, "gi"), (_, type, n) => token(type, n)).toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((t) => !STOP.has(t));

/** Bill numbers in the question and the Congresses it points to. */
export function billMentions(q) {
  const tokens = new Set(), congresses = new Set();
  for (const m of q.matchAll(new RegExp(REF, "gi"))) { tokens.add(token(m[1], m[2])); const c = q.slice(m.index + m[0].length).match(/^\s*-\s*(1[01]\d)\b/); if (c) congresses.add(+c[1]); }
  for (const [, y] of q.matchAll(/\b(20[0-3]\d)\b/g)) congresses.add(((y - 1789) >> 1) + 1);
  for (const m of q.matchAll(/\b(1[01]\d)(?:st|nd|rd|th)?\s+congress\b|\bcongress\s+(1[01]\d)\b/gi)) congresses.add(+(m[1] ?? m[2]));
  return [[...tokens], congresses];
}

const SUFFIX = new Set("inc incorporated corp corporation co company companies llc lp plc ltd limited holdings holding group the and of services sa nv ag de".split(" "));
// Firm names that are also everyday words or members' surnames: found by their longer name only
const AMBIGUOUS = new Set("apache ball bed block bowman carrier delta enact fox global harrison ignite kelly kirby lindsay liquidity marcus mosaic news oasis orion post premier republic rev sleep southern stem stride triumph universal williams".split(" "));
export function firmKey(name) {
  const words = name.toLowerCase().replace(/\(.*?\)|,.*$/g, " ").match(/[a-z0-9&'.-]+/g) ?? [], bare = (w) => w.replace(/^\.+|\.+$/g, "");
  while (words.length && SUFFIX.has(bare(words.at(-1)))) words.pop();
  while (words[0] === "the") words.shift();
  return words.join(" ").replace(/^[ .]+|[ .]+$/g, "");
}
/** Firms the question names. A one-word name must start with a capital ("Visa", "Target"). */
export function firmMentions(q, names) {
  const keys = new Map(), low = q.toLowerCase(), found = [];
  names.forEach((name, no) => { const k = firmKey(name); if (k.replaceAll(" ", "").length >= 3 && !AMBIGUOUS.has(k) && !keys.has(k)) keys.set(k, no); });
  for (const [key, no] of keys) {
    for (let at = low.indexOf(key); at >= 0; at = low.indexOf(key, at + 1)) {
      if (/[a-z0-9]/.test(low[at - 1] ?? "") || /[a-z0-9]/.test(low[at + key.length] ?? "")) continue;
      if (key.includes(" ") || /\p{Lu}/u.test(q[at])) found.push([key, no]);
      break;
    }
  }
  return found.filter(([k]) => !found.some(([o]) => o !== k && o.includes(k))).map(([, no]) => no);
}

// ---- the index
const loadMeta = () => once("search meta", async () => {
  const buffer = await z("search/meta.z"), n = core.search.docs;
  await loadBills();
  return { owner: new Uint32Array(buffer, 0, n), length: new Uint16Array(buffer, 4 * n, n), year: new Uint8Array(buffer, 6 * n, n), issue: new Uint8Array(buffer, 7 * n, n), bill: new Uint8Array(buffer, 8 * n, n) };
});
const loadVectors = () => once("search vectors", async () => {
  const at = await base(), [codes, books] = await Promise.all(["pq.bin", "pq.books"].map(async (f) => { const r = await fetch(`${at}search/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.arrayBuffer(); }));
  return { codes: new Uint8Array(codes), books: new Float32Array(books) };
});
const shard = (i) => once(`terms ${i}`, async () => { const b = await z(`search/t/${i}.z`), n = new DataView(b).getUint32(0, true); return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))), body: new Uint8Array(b, 4 + n) }; });

export async function keywordScores(q, meta) {
  const { docs: n, termShards, k1, b, meanLength } = core.search, terms = tokenize(q), scores = new Float64Array(n);
  const shards = await Promise.all(terms.map((t) => shard(fnv(t) % termShards)));
  terms.forEach((t, i) => {
    const { head, body } = shards[i];
    if (!Object.hasOwn(head, t)) return;
    const [idf, count, from] = head[t];
    let at = from, doc = 0;
    const read = () => { let v = 0, s = 0, c; do { c = body[at++]; v |= (c & 127) << s; s += 7; } while (c > 127); return v; };
    for (let k = 0; k < count; k++) { doc += read(); const f = read(); scores[doc] += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * meta.length[doc] / meanLength)); }
  });
  return scores;
}
/** Cosine of the question with every document, from the compressed vectors. */
export function meaningScores(v, { codes, books }) {
  const { docs: n, codes: m, dims } = core.search, look = new Float32Array(m * 256), out = new Float32Array(n);
  for (let j = 0; j < m; j++) for (let c = 0; c < 256; c++) { let s = 0; for (let d = 0; d < dims; d++) s += v[j * dims + d] * books[(j * 256 + c) * dims + d]; look[j * 256 + c] = s; }
  for (let i = 0, at = 0; i < n; i++) { let s = 0; for (let j = 0; j < m; j++) s += look[(j << 8) | codes[at++]]; out[i] = s; }
  return out;
}

function ranks(scores, ok, pool, floor = -Infinity) {
  const all = [];
  for (let i = 0; i < scores.length; i++) if (ok(i) && scores[i] > floor) all.push(i);
  return new Map(all.sort((a, b) => scores[b] - scores[a] || a - b).slice(0, pool).map((i, r) => [i, r + 1]));
}
function fuse(a, b) {
  const s = new Map();
  for (const r of [a, b]) for (const [i, n] of r) s.set(i, (s.get(i) ?? 0) + 1 / (RRF_K + n));
  return [...s].sort((p, q) => q[1] - p[1] || p[0] - q[0]).map(([i]) => i);
}

/** Numbers of the best documents. Without a vector only the keyword ranking counts. */
export async function search(q, vector, { k = 20, years = [2017, 2024], kinds = ["bill", "lobby"], issue = -1 } = {}) {
  const meta = await loadMeta(), words = await keywordScores(q, meta), meaning = vector && meaningScores(vector, await loadVectors());
  const ok = (i) => { const y = meta.year[i] + 2000; return y >= years[0] && y <= years[1] && kinds.includes(meta.bill[i] ? "bill" : "lobby") && (issue < 0 || meta.bill[i] === 1 || meta.issue[i] === issue); };
  const rank = (test, pool) => fuse(meaning ? ranks(meaning, test, pool) : new Map(), ranks(words, test, pool, 0));

  // Bills named by number, the newest Congress first
  const [tokens, congresses] = billMentions(q), routed = [];
  if (tokens.length) {
    let hits = [];
    for (let i = 0; i < meta.bill.length && meta.bill[i]; i++) if (ok(i)) { const b = bill(meta.owner[i]); if (tokens.includes(b.id.split("-")[0])) hits.push([b.congress, i]); }
    if (hits.some(([c]) => congresses.has(c))) hits = hits.filter(([c]) => congresses.has(c));
    routed.push(...hits.sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, ROUTE_MAX).map(([, i]) => i));
  }
  // Firms named in the question, their reports of the year asked about if there are any
  const firms = new Set(firmMentions(q, core.search.firms));
  if (firms.size) {
    const asked = new Set([...q.matchAll(/\b(20[0-3]\d)\b/g)].map((m) => +m[1])), own = (i) => !meta.bill[i] && firms.has(meta.owner[i]) && ok(i), then = (i) => own(i) && asked.has(meta.year[i] + 2000);
    const any = asked.size && meta.year.some((_, i) => then(i));
    routed.push(...rank(any ? then : own, FIRM_MAX * 4).filter((i) => !routed.includes(i)).slice(0, FIRM_MAX));
  }
  const seen = new Map(), first = new Set(routed), out = [];
  for (const i of [...routed, ...rank(ok, POOL).filter((i) => !first.has(i))]) {
    const group = `${meta.bill[i]}|${meta.owner[i]}|${meta.year[i]}`, n = seen.get(group) ?? 0;
    seen.set(group, n + 1);
    if (first.has(i) || n < PER_REF) out.push(i);
  }
  return out.slice(0, k);
}

/** Numbered sources: the documents found, then who sponsored and who lobbied on the bills in them. */
export async function sources(found, years) {
  const [meta, links, texts] = await Promise.all([loadMeta(), loadLinks(), docs(found)]);
  const out = found.map((i, n) => ({ kind: meta.bill[i] ? "bill" : "lobby", year: meta.year[i] + 2000, text: texts[n][0], bills: texts[n][1].split(",").filter(Boolean), owner: meta.owner[i] }));
  for (const id of [...new Set(out.flatMap((s) => s.bills))].slice(0, 12)) {
    const no = billNo(id);
    if (no < 0) continue;
    const b = bill(no), sponsor = links.around({ kind: "bill", no }, [2017, 2024], ["sponsored"]).map((l) => core.legislators[l.no][1]).join(", ");
    const firms = links.around({ kind: "bill", no }, years, ["lobbied"]).sort((p, q) => q.weight - p.weight || (keyOf("firm", p.no) < keyOf("firm", q.no) ? -1 : 1));
    const named = firms.slice(0, 8).map((l) => `${core.firms[l.no][1]} (${[...new Set(l.years)].sort().join(", ")})`).join("; ");
    out.push({ kind: "graph", year: null, bills: [id], owner: no, text: `Knowledge graph, ${id} (${b.title ? `${id}: ${b.title}` : id}). Sponsor: ${sponsor || "unknown"}. ${firms.length ? `Firms in the sample that lobbied on it: ${named}${firms.length > 8 ? ` and ${firms.length - 8} more.` : "."}` : "No firm in the sample lobbied on it."}` });
  }
  return out;
}

// ---- the encoder, in a worker so the page stays quick
let worker, turn = 0, listen = () => {};
const waiting = new Map();
async function call(text, tell) {
  if (tell) listen = tell;
  if (!worker) {
    const setup = { base: await base(), ...core.model };
    worker ??= Object.assign(new Worker(new URL("./encoder.js", import.meta.url), { type: "module" }), { setup });
    worker.onmessage = ({ data }) => { if ("loaded" in data) return listen(data.loaded); const w = waiting.get(data.id); waiting.delete(data.id); data.error ? w.no(new Error(data.error)) : w.yes(data.vector); };
    worker.onerror = () => { for (const w of waiting.values()) w.no(new Error("encoder")); waiting.clear(); worker = null; };
  }
  return new Promise((yes, no) => { const id = ++turn; waiting.set(id, { yes, no }); worker.postMessage({ id, text, setup: worker.setup }); });
}
/** The question as a vector. The first call downloads the model; tell(0..1) reports how far it is. */
export const encode = async (q, tell) => (await Promise.all([call(PREFIX + q, tell), loadVectors()]))[0];
