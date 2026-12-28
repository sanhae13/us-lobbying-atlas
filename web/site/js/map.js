// One year's bills, firms and legislators, drawn as a map with policy areas for place names.
import { KINDS, KIND_NAME, about, congressOf, core, find, json, keyOf, loadBills, loadCongress, num, summary, z } from "./data.js";
import { choice, el, hideTip, palette, picker, select, showTip } from "./ui.js";

// A group keeps its colour in every year. Groups without one stay grey and are named on the map.
export const COLORS = {
  bill: { "Health": "c1", "Armed forces and national security": "c2", "Taxation": "c3", "Government operations and politics": "c4", "Crime and law enforcement": "c5", "Public lands and natural resources": "c6", "International affairs": "c7" },
  firm: { "Mfg: Chemicals & pharma": "c1", "Software & business services": "c2", "Utilities": "c3", "Mfg: Instruments & medical devices": "c4", "Mfg: Electronics": "c5", "Finance & insurance": "c6", "Mfg: Machinery & computers": "c7" },
  legislator: { "Democrat": "c1", "Republican": "c8", "Independent": "c7" },
};
const TYPE_COLOR = { bill: "soft", firm: "c2", legislator: "c1" };
const COLOR_BY = [["bill", "Policy area of bills"], ["firm", "Industry of firms"], ["legislator", "Party of legislators"], ["type", "Type"]];
const EXAMPLES = [["firm", "THE BOEING COMPANY", 2020], ["firm", "ABBVIE INC.", 2019], ["legislator", "Warren, Elizabeth", 2022], ["bill", "hr748-116", 2019]];
const NAMES = { "THE BOEING COMPANY": "Boeing in 2020", "ABBVIE INC.": "AbbVie in 2019", "Warren, Elizabeth": "Elizabeth Warren in 2022", "hr748-116": "The CARES Act" };
const DIM = 300, STEP = 5;

/** The k nearest of each kind, by cosine in the 300-d space rather than by distance on the map. */
export async function nearest(year, row, k) {
  const m = await json(`map/${year}.json`), v = new Int8Array(await z(`map/${year}.z`)), total = m.ref.length;
  const dot = (i) => { let s = 0; for (let d = 0, a = i * DIM, b = row * DIM; d < DIM; d++) s += v[a + d] * v[b + d]; return s; };
  const size = (i) => { let s = 0; for (let d = i * DIM, e = d + DIM; d < e; d++) s += v[d] * v[d]; return Math.sqrt(s); };
  const own = size(row), out = {};
  for (let kind = 0, from = 0; kind < 3; from += m.n[kind++]) {
    const all = [];
    for (let i = from; i < from + m.n[kind]; i++) if (i !== row) all.push([dot(i) / (own * size(i)), i]);
    out[KINDS[kind]] = all.sort((a, b) => b[0] - a[0]).slice(0, k).map(([cosine, i]) => ({ cosine, row: i, no: m.ref[i] }));
  }
  if (total * DIM !== v.length) throw new Error("vectors do not fit the map");
  return out;
}

export default function open(page) {
  let year = 2020, colorBy = "bill", hidden = new Set(), map = null, points = [], places = [], chosen = -1, near = null, hover = -1, most = STEP, colors = palette(), turn = 0;
  let frame = [0, 1, 0, 1], scale = 1, left = 0, top = 0, width = 0, height = 0, queued = false;
  const canvas = el("canvas", { tabIndex: 0, role: "img" }), ctx = canvas.getContext("2d");
  const side = el("aside", { ariaLabel: "Details" }), key = el("div.key");
  const years = choice("Year", core.years.map((y) => [y, String(y)]), year, (y) => go(chosen >= 0 ? keyOf(points[chosen].kind, points[chosen].no) : "", y));
  years.classList.add("years");
  const kindOf = (row) => (row < map.n[0] ? 0 : row < map.n[0] + map.n[1] ? 1 : 2);
  const go = (id, y = year) => { const q = new URLSearchParams({ year: y }); if (id) q.set("id", id); location.hash = `map?${q}`; };
  const zoom = (f, x = width / 2, y = height / 2) => { const s = Math.max(0.6, Math.min(40, scale * f)); left = x - (x - left) * (s / scale); top = y - (y - top) * (s / scale); scale = s; draw(); };
  const fit = () => { scale = 1; left = top = 0; draw(); };

  page.append(
    el("h1.hidden", {}, "Issue map"),
    el("div.stage", {}, canvas,
      el("div.over", {}, picker({ label: "Find a firm, legislator or bill on the map", placeholder: "Find a firm, legislator or bill", kinds: ["firm", "legislator", "bill"], pick: (hit) => jump(hit) }), select("Color by", COLOR_BY, colorBy, (v) => { colorBy = v; prepare(); }), key),
      el("div.zoom", {}, el("button", { type: "button", ariaLabel: "Zoom in", onclick: () => zoom(1.6) }, "+"), el("button", { type: "button", ariaLabel: "Zoom out", onclick: () => zoom(1 / 1.6) }, "−"), el("button.wide", { type: "button", onclick: fit }, "Whole map")),
      years),
    side);

  /** Something found by name may be missing in this year. Then show the nearest year that has it. */
  async function jump({ kind, no }) {
    const order = [...core.years].sort((a, b) => Math.abs(a - year) - Math.abs(b - year));
    for (const y of order) {
      const m = await json(`map/${y}.json`), k = KINDS.indexOf(kind), from = m.n.slice(0, k).reduce((a, b) => a + b, 0);
      const at = m.ref.indexOf(no, from);
      if (at >= 0 && at < from + m.n[k]) return go(keyOf(kind, no), y);
    }
    const a = about(kind, no);
    side.replaceChildren(el("h2", {}, a.name), el("p.soft", {}, "This one is not on any map: the maps hold House and Senate bills with text, and firms and members with text in that year."), el("a.main", { href: `#graph?id=${encodeURIComponent(keyOf(kind, no))}` }, "See its links"));
    side.scrollTop = 0;
  }

  function prepare() {
    const legend = core.legends;
    points = map.ref.map((no, i) => { const kind = KINDS[kindOf(i)], group = legend[kind][map.group[i]]; return { kind, no, group, x: map.x[i] / 65535, y: 1 - map.y[i] / 65535 }; });
    // A few marks lie far out. They stay on the map but do not decide its size
    const edge = (axis, f) => points.map((p) => p[axis]).sort((a, b) => a - b)[Math.floor(f * (points.length - 1))];
    frame = [edge("x", 0.005), edge("x", 0.995), edge("y", 0.005), edge("y", 0.995)];
    const colored = colorBy === "type" ? null : colorBy, groups = new Map();
    for (const p of points) {
      p.color = colored === null ? TYPE_COLOR[p.kind] : p.kind === colored ? COLORS[colored][p.group] ?? "rest" : "rest";
      p.faint = colored !== null && p.kind !== colored;
      const named = colored === "legislator" || colored === null ? p.kind === "bill" : p.kind === colored;
      if (named && !/^(\(no|Other|No )/.test(p.group)) (groups.get(p.group) ?? groups.set(p.group, []).get(p.group)).push(p);
    }
    // A place name goes where its bills are densest, not at their average, which often falls in open space
    places = [...groups].filter(([, ps]) => ps.length >= (colored === "firm" ? 10 : 25)).map(([name, ps]) => {
      const cells = new Map();
      for (const p of ps) { const c = ((p.x * 16) | 0) * 100 + ((p.y * 16) | 0); (cells.get(c) ?? cells.set(c, []).get(c)).push(p); }
      const best = [...cells.values()].sort((a, b) => b.length - a.length)[0];
      return { name: name.replace(/^Mfg: /, ""), n: ps.length, x: best.reduce((t, p) => t + p.x, 0) / best.length, y: best.reduce((t, p) => t + p.y, 0) / best.length };
    }).sort((a, b) => b.n - a.n);
    const named = colored === null ? KINDS.map((k) => [TYPE_COLOR[k], KIND_NAME[k]]) : [...Object.entries(COLORS[colored]).map(([g, c]) => [c, g.replace(/^Mfg: /, "")]), ...(colored === "legislator" ? [] : [["rest", colored === "bill" ? "Other areas, named on the map" : "Other industries"]])];
    key.replaceChildren(
      el("details", { open: canvas.clientWidth > 900 }, el("summary", {}, "Colors and types"), el("ul", {}, named.map(([c, text]) => el("li", {}, el("i", { style: { background: `var(--${c})` } }), text))),
        el("div.types", {}, KINDS.map((k) => el("label", {}, el("input", { type: "checkbox", checked: !hidden.has(k), onchange: (e) => { e.target.checked ? hidden.delete(k) : hidden.add(k); draw(); } }), el("i.shape", { className: `shape ${k}` }), KIND_NAME[k])))));
    canvas.setAttribute("aria-label", `Map of ${year}: ${num(map.n[0])} bills, ${num(map.n[1])} firms and ${num(map.n[2])} legislators. Use the search box to pick one and read its nearest neighbors.`);
    draw();
  }

  // Room for the map beside the controls: [left, right, top, bottom]
  const room = () => (width > 900 ? [340, width - 60, 40, height - 100] : [28, width - 28, 150, height - 90]);
  let unit = 1, midX = 0, midY = 0;
  function place() {
    const [a, b, c, d] = room(), [x0, x1, y0, y1] = frame;
    unit = Math.min((b - a) / (x1 - x0), (d - c) / (y1 - y0));
    midX = (a + b) / 2 - unit * (x0 + x1) / 2; midY = (c + d) / 2 - unit * (y0 + y1) / 2;
  }
  const sx = (p) => left + scale * (midX + p.x * unit), sy = (p) => top + scale * (midY + p.y * unit);
  /** Moves in until the chosen mark and its neighbours fill the free space. */
  function focus() {
    const all = [points[chosen], ...KINDS.flatMap((k) => near[k].slice(0, STEP).map((n) => points[n.row]))], [a, b, c, d] = room();
    const xs = all.map((p) => midX + p.x * unit), ys = all.map((p) => midY + p.y * unit), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    scale = Math.max(1, Math.min(9, 0.8 * (b - a) / (x1 - x0 || 1), 0.8 * (d - c) / (y1 - y0 || 1)));
    left = (a + b) / 2 - scale * (x0 + x1) / 2; top = (c + d) / 2 - scale * (y0 + y1) / 2;
  }
  function shape(p, x, y, r) {
    ctx.beginPath();
    if (p.kind === "bill") ctx.arc(x, y, r, 0, 7);
    else if (p.kind === "firm") ctx.rect(x - r, y - r, 2 * r, 2 * r);
    else { ctx.moveTo(x, y - r * 1.3); ctx.lineTo(x + r * 1.2, y + r); ctx.lineTo(x - r * 1.2, y + r); ctx.closePath(); }
  }
  function draw() { if (!queued) { queued = true; requestAnimationFrame(paint); } }
  function paint() {
    queued = false;
    if (!map || !width) return;
    place();
    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const r = Math.min(5, 1.5 + 0.7 * Math.sqrt(scale)) * (width < 600 ? 0.8 : 1), dim = near ? 0.35 : 1;
    const order = colorBy === "type" || colorBy === "bill" ? points : [...points.filter((p) => p.faint), ...points.filter((p) => !p.faint)];
    for (const p of order) {
      if (hidden.has(p.kind)) continue;
      const x = sx(p), y = sy(p);
      if (x < -9 || y < -9 || x > width + 9 || y > height + 9) continue;
      ctx.globalAlpha = (p.faint ? 0.4 : p.color === "rest" ? 0.6 : 0.85) * dim;
      ctx.fillStyle = colors[p.color];
      shape(p, x, y, p.kind === "bill" ? r : r * 1.15);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    const taken = [], free = (b) => !taken.some((t) => b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1]);
    const write = (text, x, y, size, weight, color, force) => {
      ctx.font = `${weight} ${size}px "Public Sans", system-ui, sans-serif`;
      const w = ctx.measureText(text).width, cx = force ? Math.max(w / 2 + 6, Math.min(width - w / 2 - 6, x)) : x, box = [cx - w / 2 - 6, y - size, cx + w / 2 + 6, y + 5];
      if (!free(box) || (!force && (box[0] < 0 || box[2] > width || box[1] < 0 || box[3] > height))) return false;
      taken.push(box);
      ctx.textAlign = "center"; ctx.lineWidth = 4; ctx.lineJoin = "round"; ctx.strokeStyle = colors.bg; ctx.fillStyle = color;
      ctx.strokeText(text, cx, y); ctx.fillText(text, cx, y);
      return true;
    };
    if (near && chosen >= 0) {
      const c = points[chosen];
      for (const kind of KINDS) for (const n of near[kind].slice(0, most)) {
        const p = points[n.row], x = sx(p), y = sy(p);
        ctx.lineWidth = 1; ctx.strokeStyle = colors.ink; ctx.globalAlpha = 0.25; ctx.beginPath(); ctx.moveTo(sx(c), sy(c)); ctx.lineTo(x, y); ctx.stroke();
        ctx.globalAlpha = 1; ctx.fillStyle = colors[p.color === "rest" ? "soft" : p.color]; ctx.strokeStyle = colors.bg; ctx.lineWidth = 2; shape(p, x, y, 6); ctx.stroke(); ctx.fill();
      }
      const x = sx(c), y = sy(c);
      ctx.fillStyle = colors.accent; ctx.strokeStyle = colors.bg; ctx.lineWidth = 3; shape(c, x, y, 9); ctx.stroke(); ctx.fill();
      write(short(c), x, y - 16, 14, 700, colors.ink, true);
      for (const kind of ["firm", "legislator", "bill"]) for (const n of near[kind].slice(0, most)) { const p = points[n.row]; write(short(p), sx(p), sy(p) - 11, 12, 500, colors.ink); }
    } else {
      for (const p of places) write(p.name, sx(p), sy(p), Math.min(17, 11 + Math.sqrt(p.n) / 4), 650, colors.ink);
      if (scale > 3.5) for (const p of points) if (p.kind !== "bill" && !hidden.has(p.kind) && !p.faint) { const x = sx(p), y = sy(p); if (x > 0 && x < width && y > 0 && y < height) write(short(p), x, y - 9, 11, 450, colors.soft); }
    }
    if (hover >= 0) { const p = points[hover]; ctx.strokeStyle = colors.ink; ctx.lineWidth = 2; shape(p, sx(p), sy(p), 7); ctx.stroke(); }
  }
  const short = (p) => { const s = about(p.kind, p.no).short; return s.length > 34 ? `${s.slice(0, 32)}…` : s; };

  function at(x, y, reach) {
    let best = -1, d = reach * reach;
    points.forEach((p, i) => { if (hidden.has(p.kind)) return; const a = sx(p) - x, b = sy(p) - y, q = a * a + b * b; if (q <= d) { d = q; best = i; } });
    return best;
  }
  // Pointers: one drags, two pinch, a still press picks
  const down = new Map();
  let travelled = 0;
  const spot = (e) => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); down.set(e.pointerId, spot(e)); if (down.size === 1) travelled = 0; });
  canvas.addEventListener("pointermove", (e) => {
    const [x, y] = spot(e), old = down.get(e.pointerId);
    if (!old) {
      const i = e.pointerType === "touch" ? -1 : at(x, y, 10);
      if (i !== hover) { hover = i; canvas.style.cursor = i < 0 ? "" : "pointer"; draw(); }
      if (i >= 0) { const p = points[i], a = about(p.kind, p.no); showTip(e.clientX, e.clientY, a.name, p.kind === "bill" ? a.detail : null, p.group); } else hideTip();
      return;
    }
    if (down.size === 2) {
      const other = [...down].find(([id]) => id !== e.pointerId)[1], was = Math.hypot(old[0] - other[0], old[1] - other[1]), is = Math.hypot(x - other[0], y - other[1]);
      travelled = 99;
      if (was > 0) zoom(is / was, (x + other[0]) / 2, (y + other[1]) / 2);
    } else { travelled += Math.hypot(x - old[0], y - old[1]); if (travelled > 4) { left += x - old[0]; top += y - old[1]; hideTip(); draw(); } }
    down.set(e.pointerId, [x, y]);
  });
  const up = (e) => {
    const was = down.delete(e.pointerId);
    if (was && e.type === "pointerup" && !down.size && travelled <= 4) { const i = at(...spot(e), e.pointerType === "touch" ? 22 : 10); if (i >= 0) go(keyOf(points[i].kind, points[i].no)); else if (chosen >= 0) go(""); }
  };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", () => { hover = -1; hideTip(); draw(); });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); hideTip(); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0016)), ...spot(e)); }, { passive: false });
  canvas.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }[e.key];
    if (step) { left += step[0]; top += step[1]; draw(); } else if (e.key === "+" || e.key === "=") zoom(1.4); else if (e.key === "-") zoom(1 / 1.4); else if (e.key === "0") fit(); else return;
    e.preventDefault();
  });
  new ResizeObserver(() => { width = canvas.clientWidth; height = canvas.clientHeight; canvas.width = width * devicePixelRatio; canvas.height = height * devicePixelRatio; paint(); }).observe(canvas);
  matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => { colors = palette(); draw(); });
  document.fonts.ready.then(draw);

  function intro() {
    const words = { bill: "bills", firm: "firms", legislator: "legislators" };
    side.replaceChildren(
      el("h2", {}, "What companies lobby on, seen among the bills of that year"),
      el("p", {}, "Each mark is a bill, a company that lobbied, or a member of Congress, placed by the words in its text. Marks that lie close deal with similar things."),
      el("p.soft", {}, `${year}: ${KINDS.map((k, i) => `${num(map.n[i])} ${words[k]}`).join(", ")}.`),
      el("h3", {}, "Start with"),
      el("div.starts", {}, EXAMPLES.map(([kind, name, y]) => el("button", { type: "button", onclick: async () => { await loadCongress(116); const no = kind === "bill" ? find(`bill:${name}`).no : { firm: core.firms, legislator: core.legislators }[kind].findIndex((x) => x[1].includes(name)); go(keyOf(kind, no), y); } }, NAMES[name]))),
      el("p.soft", {}, "Every year has its own layout, so compare places only within one year. Closeness is about text. It is not evidence of contact or influence."));
  }

  async function detail(mine) {
    const p = points[chosen], a = about(p.kind, p.no), lists = el("div.lists", {}, el("p.soft", { role: "status" }, "Finding its nearest neighbors…"));
    const text = el("div");
    side.replaceChildren(
      el("button.back", { type: "button", onclick: () => { fit(); go(""); } }, "Whole map"),
      el("h2", {}, a.name), el("p.soft", {}, [...new Set([a.detail, p.group])].filter(Boolean).join(" · ")),
      el("p.acts", {}, el("a.main", { href: `#graph?id=${encodeURIComponent(keyOf(p.kind, p.no))}` }, "See its links"), a.url && el("a", { href: a.url, target: "_blank", rel: "noopener" }, "Congress.gov")),
      text, lists);
    side.scrollTop = 0;
    if (p.kind === "bill") summary(p.no).then((s) => s && mine === turn && text.replaceChildren(el("details", {}, el("summary", {}, "Summary by the Congressional Research Service"), el("p.summary", {}, s)))).catch(() => {});
    near = await nearest(year, chosen, 30);
    if (mine !== turn) return;
    const fill = () => {
      lists.replaceChildren(...["bill", "firm", "legislator"].flatMap((kind) => [el("h3", {}, `Nearest ${KIND_NAME[kind].toLowerCase()} in ${year}`), el("ol.near", {}, near[kind].slice(0, most).map((n) => {
        const b = about(kind, n.no);
        return el("li", {}, el("button", { type: "button", onpointerenter: () => { hover = n.row; draw(); }, onpointerleave: () => { hover = -1; draw(); }, onclick: () => go(keyOf(kind, n.no)) }, el("span", {}, b.name), el("small", {}, kind === "bill" ? b.detail : points[n.row].group)), el("span.score", { title: "Cosine similarity of the two texts" }, n.cosine.toFixed(2)));
      }))]), most < 30 && el("button.more", { type: "button", onclick: () => { most = most === STEP ? 10 : 30; fill(); draw(); } }, `Show ${most === STEP ? 10 : 30} of each`), el("p.soft", {}, "The number is the cosine similarity of the two texts in 300 dimensions. The flat map is only a rough guide to it."));
    };
    fill();
    focus();
    draw();
  }

  return async ({ year: y, id }) => {
    const mine = ++turn, want = core.years.includes(+y) ? +y : year, fresh = want !== year || !map;
    const [m] = await Promise.all([json(`map/${want}.json`), id?.startsWith("bill:") ? loadCongress(+id.split("-")[1]) : null]);
    if (mine !== turn) return;
    year = want; map = m; hover = -1; near = null; most = STEP;
    years.show(year);
    if (fresh) { prepare(); scale = 1; left = top = 0; }
    const hit = id ? find(id) : null;
    chosen = hit ? points.findIndex((p) => p.kind === hit.kind && p.no === hit.no) : -1;
    // A bill is on the map of one year only, so go there. A firm or member without text in this year is told so
    if (hit?.kind === "bill" && chosen < 0) return jump(hit);
    if (hit && chosen < 0) { side.replaceChildren(el("h2", {}, about(hit.kind, hit.no).name), el("p", {}, `It has no text in ${year}, so it is not on this map.`), el("button.main", { type: "button", onclick: () => jump(hit) }, "Go to the nearest year that has it")); draw(); }
    else if (chosen < 0) { intro(); draw(); }
    // Titles arrive after the drawing, so the map does not wait for them
    await loadCongress(congressOf(year)).then(() => { if (mine === turn) return chosen >= 0 ? detail(mine) : draw(); });
    loadBills();
  };
}
