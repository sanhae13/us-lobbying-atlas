// Loads the files baked by web/export.py and names the things in them.

export const KINDS = ["bill", "firm", "legislator"];
export const KIND_NAME = { bill: "Bills", firm: "Firms", legislator: "Legislators", issue: "Issue codes", area: "Policy areas" };
export const ONE = { bill: "Bill", firm: "Firm", legislator: "Legislator", issue: "Issue code", area: "Policy area" };

const kept = new Map();
/** Runs a loader once per name. A failed load is forgotten, so the next visit tries again. */
export function once(name, load) {
  if (!kept.has(name)) kept.set(name, load().catch((e) => { kept.delete(name); throw e; }));
  return kept.get(name);
}

async function get(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r;
}
const version = () => once("version", async () => (await (await get(new URL("data/version.json", document.baseURI))).json()).version);
export const base = async () => new URL(`data/${await version()}/`, document.baseURI).href;
export const json = (path) => once(path, async () => (await get(await base() + path)).json());
/** A gzip file, unpacked. */
export const unzip = async (path) => new Response((await get(await base() + path)).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
export const z = (path) => once(path, () => unzip(path));

/** FNV-1a: which shard holds a word. The same function is in web/export.py. */
export function fnv(text) {
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(text)) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return h;
}

export let core;
export const loadCore = async () => (core ??= await json("core.json"));

// ---- bills, one file per Congress, numbered across all of them
const books = new Map();
export const loadCongress = async (c) => { if (!books.has(c)) books.set(c, await json(`bills/${c}.json`)); };
export const loadBills = () => Promise.all(core.congresses.map(([c]) => loadCongress(c)));
export const congressOf = (year) => 115 + ((year - 2017) >> 1);

const PRINTED = { hr: "H.R.", s: "S.", hres: "H.Res.", sres: "S.Res.", hjres: "H.J.Res.", sjres: "S.J.Res.", hconres: "H.Con.Res.", sconres: "S.Con.Res." };
const PAGE = { hr: "house-bill", s: "senate-bill", hres: "house-resolution", sres: "senate-resolution", hjres: "house-joint-resolution", sjres: "senate-joint-resolution", hconres: "house-concurrent-resolution", sconres: "senate-concurrent-resolution" };
const split = (id) => id.match(/^([a-z]+)(\d+)$/).slice(1);

/** One bill by number, or null while its Congress is not loaded. */
export function bill(no) {
  const [c, from] = core.congresses.findLast(([, start]) => start <= no), book = books.get(c), i = no - from;
  if (!book) return null;
  const id = book.id[i], [type, n] = split(id);
  return { no, id: `${id}-${c}`, title: book.title[i], area: book.area[i], doc: book.doc[i], docs: book.docs[i], short: `${PRINTED[type]} ${n}`, congress: c };
}
export function billUrl(id) {
  const [head, congress] = id.split("-"), [type, n] = split(head);
  return `https://www.congress.gov/bill/${congress}th-congress/${PAGE[type]}/${n}`;
}
export function billNo(id) {
  const [head, c] = id.split("-"), span = core.congresses.find(([k]) => k === +c), i = span ? books.get(+c)?.id.indexOf(head) ?? -1 : -1;
  return i < 0 ? -1 : span[1] + i;
}

// ---- one name for everything: "firm:F0187", "legislator:P000197", "bill:hr748-116", "issue:TAX", "area:3"
export const keyOf = (kind, no) => `${kind}:${kind === "bill" ? bill(no)?.id : kind === "area" ? no : { firm: core.firms, legislator: core.legislators, issue: core.issues }[kind][no][0]}`;
export function find(key) {
  const at = key.indexOf(":"), kind = key.slice(0, at), id = key.slice(at + 1);
  const list = { firm: core.firms, legislator: core.legislators, issue: core.issues }[kind];
  const no = kind === "bill" ? billNo(id) : kind === "area" ? (core.areas[id] ? +id : -1) : list ? list.findIndex((x) => x[0] === id) : -1;
  return no < 0 ? null : { kind, no };
}
const nth = (c) => `${c}th Congress`;
/** What to print about a thing: name, a short form for labels, its group, one more detail and its page. */
export function about(kind, no) {
  if (kind === "bill") {
    const b = bill(no);
    if (!b) return { name: "…", short: "…", group: "" };
    return { name: b.title || b.short, short: b.short, group: b.area < 0 ? "No policy area" : core.areas[b.area], detail: `${b.short}, ${nth(b.congress)}`, url: billUrl(b.id) };
  }
  if (kind === "firm") { const [, name, group, detail] = core.firms[no]; return { name, short: name, group, detail }; }
  if (kind === "legislator") { const [id, name, group, detail] = core.legislators[no]; return { name, short: name.replace(/ \[.*/, ""), group, detail, url: `https://www.congress.gov/member/${id}` }; }
  if (kind === "issue") { const [code, name] = core.issues[no]; return { name: `${name} (${code})`, short: name, group: "Lobbying issue code" }; }
  return { name: core.areas[no], short: core.areas[no], group: "Policy area of bills" };
}

const BILL_REF = /\b(h\.?\s?r|s|h\.?\s?res|s\.?\s?res|h\.?\s?j\.?\s?res|s\.?\s?j\.?\s?res|h\.?\s?con\.?\s?res|s\.?\s?con\.?\s?res)\.?\s?(\d+)(?:-(1[01]\d))?\b/i;
/** Things whose name contains the text, best match first. */
export function lookup(text, kinds, most = 40) {
  const t = text.trim().toLowerCase(), out = [];
  if (!t) return out;
  const ref = text.match(BILL_REF), number = ref && ref[1].replace(/[.\s]/g, "").toLowerCase() + ref[2];
  for (const kind of ["firm", "legislator", "issue", "area"]) {
    if (!kinds.includes(kind)) continue;
    const list = { firm: core.firms, legislator: core.legislators, issue: core.issues, area: core.areas }[kind], hits = [];
    list.forEach((x, no) => {
      const name = (kind === "area" ? x : kind === "issue" ? `${x[0]} ${x[1]}` : x[1]).toLowerCase(), at = name.indexOf(t);
      if (at >= 0) hits.push([at && /[a-z0-9]/.test(name[at - 1]) ? 2 : at ? 1 : 0, no]);
    });
    out.push(...hits.sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, most).map(([, no]) => ({ kind, no })));
  }
  if (kinds.includes("bill")) {
    const hits = [];
    for (const [c, from] of [...core.congresses].reverse()) {
      const book = books.get(c);
      if (!book) continue;
      if (number) { const i = ref[3] && +ref[3] !== c ? -1 : book.id.indexOf(number); if (i >= 0) hits.push({ kind: "bill", no: from + i }); }
      else for (let i = 0; i < book.id.length && hits.length < most; i++) if (book.title[i].toLowerCase().includes(t)) hits.push({ kind: "bill", no: from + i });
    }
    number ? out.unshift(...hits) : out.push(...hits);
  }
  return out.slice(0, most);
}

/** Documents by number: [text, bill ids]. */
export async function docs(numbers) {
  const per = core.search.perFile, files = new Map(await Promise.all([...new Set(numbers.map((n) => (n / per) | 0))].map(async (f) => [f, await json(`search/d/${f}.json`)])));
  return numbers.map((n) => files.get((n / per) | 0)[n % per]);
}
/** The CRS summary of a bill, put together from its pieces. */
export async function summary(no) {
  const b = bill(no);
  if (!b || b.doc < 0) return "";
  const parts = await docs(Array.from({ length: b.docs }, (_, i) => b.doc + i));
  return parts.map(([text]) => text.slice(text.indexOf("\n") + 1 || text.length)).join(" ").trim();
}

export const num = (n) => n.toLocaleString("en-US");
