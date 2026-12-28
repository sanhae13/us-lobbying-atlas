// The links around one firm, bill, legislator, issue code or policy area.
import { KIND_NAME, ONE, about, core, find, keyOf, loadBills } from "./data.js";
import { RELS, loadLinks, settle } from "./graph.js";
import { choice, el, hideTip, picker, select, showTip } from "./ui.js";

const PARTY = { Democrat: "c1", Republican: "c8", Independent: "c7" }, COLOR = { firm: "c2", bill: "soft", issue: "c6", area: "c7", legislator: "c1" };
const SIZE = { firm: 8, legislator: 8, bill: 6, issue: 7, area: 7 };
const STARTS = [["firm", "THE BOEING COMPANY", "Boeing"], ["firm", "VERTEX", "Vertex Pharmaceuticals"], ["bill", "hr4346-117", "CHIPS and Science Act"], ["legislator", "Wyden, Ron", "Ron Wyden"]];
const ORDER = ["bill", "firm", "legislator", "issue", "area"];
const href = (kind, no) => `#graph?id=${encodeURIComponent(keyOf(kind, no))}`;
const mark = (kind, x, y, r) => (kind === "firm" ? `M${x - r} ${y - r}h${2 * r}v${2 * r}h${-2 * r}z` : kind === "legislator" ? `M${x} ${y - r * 1.25}L${x + r * 1.15} ${y + r}H${x - r * 1.15}z` : kind === "bill" ? `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0z` : `M${x} ${y - r * 1.3}L${x + r * 1.3} ${y}L${x} ${y + r * 1.3}L${x - r * 1.3} ${y}z`);

/** el() makes HTML links. Inside a drawing a link has to be an SVG one. */
function svgLink({ onpointermove, onpointerleave, ...names }, ...children) {
  const a = document.createElementNS("http://www.w3.org/2000/svg", "a");
  for (const [k, v] of Object.entries(names)) a.setAttribute(k, v);
  a.addEventListener("pointermove", onpointermove); a.addEventListener("pointerleave", onpointerleave);
  a.append(...children);
  return a;
}

export default function open(page) {
  let center = null, depth = 1, from = 2017, to = 2024, perKind = 10, links, drawn = null, other = null;
  const rels = new Set(["lobbied", "sponsored", "issue", "linked"]);
  const go = ({ kind, no }) => { location.hash = href(kind, no).slice(1); };
  const figure = el("div.figure"), side = el("aside", { ariaLabel: "Details" }), chain = el("div", { role: "status" });
  const years = core.years.map((y) => [y, String(y)]);
  const tools = el("div.tools", {},
    choice("How far to look", [[1, "Direct links"], [2, "Two steps"]], depth, (v) => { depth = v; draw(); }),
    select("From", years, from, (v) => { from = v; if (to < v) { to = v; tools.querySelectorAll("select")[1].value = String(v); } draw(); }),
    select("To", years, to, (v) => { to = v; if (from > v) { from = v; tools.querySelectorAll("select")[0].value = String(v); } draw(); }),
    select("Most per type", [5, 10, 20, 30].map((n) => [n, String(n)]), perKind, (v) => { perKind = v; draw(); }),
    el("fieldset.rels", {}, el("legend", {}, "Links"), Object.entries(RELS).map(([r, text]) => el("label", {}, el("input", { type: "checkbox", checked: rels.has(r), onchange: (e) => { e.target.checked ? rels.add(r) : rels.delete(r); draw(); } }), text[0].toUpperCase() + text.slice(1)))));
  page.append(el("h1.hidden", {}, "Links"),
    el("div.stage", {}, el("div.bar", {}, picker({ label: "Center the drawing on", placeholder: "Center on a firm, legislator, bill, issue or policy area", kinds: ORDER, pick: go }), tools), figure), side);

  function start() {
    figure.replaceChildren(el("div.empty", {}, el("h2", {}, "Who is connected to whom, through which bills"), el("p", {}, "Pick anything above, or start with one of these."),
      el("div.starts", {}, STARTS.map(([kind, name, text]) => el("button", { type: "button", onclick: () => go(kind === "bill" ? find(`bill:${name}`) : { kind, no: core[`${kind}s`].findIndex((x) => x[1].includes(name)) }) }, text)))));
    tools.hidden = true;
    side.hidden = true;
  }

  function draw() {
    hideTip();
    const use = center.kind === "area" ? new Set([...rels, "area"]) : rels;
    drawn = links.hood(center, { depth, years: [from, to], perKind, rels: [...use] });
    drawn.spots = settle(drawn.nodes, drawn.edges);
    paint();
    list();
  }

  function paint() {
    if (!drawn || !figure.clientWidth) return;
    if (drawn.nodes.length < 2) { figure.replaceChildren(el("div.empty", {}, el("p", {}, "No links of these kinds in these years. Widen the years or switch on more links."))); return; }
    const w = figure.clientWidth, h = figure.clientHeight - (figure.clientWidth < 560 ? 64 : 0), side = 84, xs = drawn.spots.map((s) => s.x), ys = drawn.spots.map((s) => s.y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const X = (v) => side + (v - x0) / (x1 - x0 || 1) * (w - 2 * side), Y = (v) => 44 + (v - y0) / (y1 - y0 || 1) * (h - 88);
    const spots = new Map(drawn.spots.map((s) => [s.id, { ...s, px: X(s.x), py: Y(s.y) }]));
    const lines = drawn.edges.map((e) => { const a = spots.get(e.from), b = spots.get(e.to); return el(`line.link.${e.rel}`, { x1: a.px, y1: a.py, x2: b.px, y2: b.py, "stroke-width": Math.min(3, 0.8 + Math.log2(e.weight) * 0.35), "data-a": e.from, "data-b": e.to }); });
    // Labels nearest the centre are placed first and the rest only where there is room; every mark names itself on hover
    const taken = [];
    const label = (s, first) => {
      const text = about(s.kind, s.no).short, t = text.length > 26 ? `${text.slice(0, 24)}…` : text, tw = t.length * 6.7 + 8, r = SIZE[s.kind];
      for (const [dx, dy, anchor] of [[0, -r - 7, "middle"], [0, r + 16, "middle"], [r + 6, 4, "start"], [-r - 6, 4, "end"]]) {
        const lx = s.px + dx, ly = s.py + dy, x = anchor === "middle" ? lx - tw / 2 : anchor === "start" ? lx : lx - tw, box = [x, ly - 12, x + tw, ly + 4];
        if (x < 0 || x + tw > w || (!first && taken.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1]))) continue;
        taken.push(box);
        return el(first ? "text.name.first" : "text.name", { x: lx, y: ly, "text-anchor": anchor }, t);
      }
    };
    for (const s of spots.values()) taken.push([s.px - 5, s.py - 5, s.px + 5, s.py + 5]);
    const marks = [...spots.values()].reverse().map((s) => {
      const a = about(s.kind, s.no), first = s.hop === 0, r = first ? 13 : s.hop === 2 ? SIZE[s.kind] - 2 : SIZE[s.kind], color = s.kind === "legislator" ? PARTY[a.group] ?? "rest" : COLOR[s.kind];
      const show = (e) => { showTip(e.clientX, e.clientY, a.name, s.kind === "bill" ? a.detail : ONE[s.kind], a.group); svg.classList.add("picked"); lines.forEach((l) => l.classList.toggle("on", l.dataset.a === s.id || l.dataset.b === s.id)); };
      return svgLink({ href: href(s.kind, s.no), "aria-label": a.name, onpointermove: show, onpointerleave: () => { hideTip(); svg.classList.remove("picked"); } }, el("circle.reach", { cx: s.px, cy: s.py, r: 14 }), el(first ? "path.mark.first" : "path.mark", { d: mark(s.kind, s.px, s.py, r), style: { "--k": `var(--${first ? "accent" : color})` } }));
    });
    const list = [...spots.values()], names = [list[0] && label(list[0], true), ...list.slice(1).map((s) => label(s))];
    const kinds = ORDER.filter((k) => list.some((s) => s.kind === k));
    const svg = el("svg", { width: w, height: h, role: "group", "aria-label": `Links around ${about(center.kind, center.no).name}` }, lines, marks, names);
    figure.replaceChildren(svg, el("div.legend", {}, kinds.flatMap((k) => (k === "legislator" ? [["c1", "Democrat"], ["c8", "Republican"]].map(([c, t]) => [k, c, t]) : [[k, COLOR[k], KIND_NAME[k]]])).map(([k, c, t]) => el("span", {}, el("svg", { width: 14, height: 14 }, el("path", { d: mark(k, 7, 7, 4.5), fill: `var(--${c})` })), t))));
  }
  function list() {
    const a = about(center.kind, center.no), id = `${center.kind}${center.no}`, direct = drawn.edges.filter((e) => e.from === id || e.to === id);
    const span = (e) => (e.years?.length ? (e.years.length > 1 ? `${Math.min(...e.years)}-${Math.max(...e.years)}` : e.years[0]) : "");
    const say = (e) => [
      e.rel === "linked" ? `${e.weight} ${e.weight === 1 ? "bill" : "bills"} in common` : e.rel === "lobbied" ? `named ${e.weight} ${e.weight === 1 ? "time" : "times"}` : e.rel === "issue" ? `${e.weight} ${e.weight === 1 ? "entry" : "entries"}` : RELS[e.rel],
      span(e), e.rel === "linked" && e.detail > -2 ? `similarity ${e.detail.toFixed(2)}` : e.rel === "lobbied" && e.detail].filter(Boolean).join(" · ");
    side.hidden = tools.hidden = false;
    side.replaceChildren(
      el("p.soft", {}, ONE[center.kind]), el("h2", {}, a.name), el("p.soft", {}, [a.detail, a.group].filter((x, i, all) => x && all.indexOf(x) === i).join(" · ")),
      el("p.acts", {}, ["firm", "legislator", "bill"].includes(center.kind) && el("a.main", { href: `#map?year=${center.kind === "bill" ? yearOf() : to}&id=${encodeURIComponent(keyOf(center.kind, center.no))}` }, "See it on the map"), a.url && el("a", { href: a.url, target: "_blank", rel: "noopener" }, "Congress.gov")),
      ["firm", "legislator"].includes(center.kind) && el("div.chain", {}, el("h3", {}, "How is it connected to…"), picker({ label: "Another firm or legislator", placeholder: "Another firm or legislator", kinds: ["firm", "legislator"], allow: (h) => h.kind !== center.kind || h.no !== center.no, pick: (hit) => { other = hit; connect(); } }), chain),
      ...ORDER.flatMap((kind) => {
        const here = direct.filter((e) => e.kind === kind || (e.to === id && e.from.startsWith(kind)));
        return here.length ? [el("h3", {}, KIND_NAME[kind]), el("ol.near", {}, here.map((e) => { const n = drawn.nodes.find((d) => `${d.kind}${d.no}` === (e.from === id ? e.to : e.from)), b = about(n.kind, n.no); return el("li", {}, el("a", { href: href(n.kind, n.no) }, el("span", {}, b.name), el("small", {}, [kind === "bill" && b.short, say(e)].filter(Boolean).join(" · ")))); }))] : [];
      }),
      el("p.soft", {}, "Only the strongest links of each type are shown. A firm and a legislator are linked when the member sponsored or cosponsored a bill the firm named in a report. That is not evidence of contact or influence."));
    side.scrollTop = 0;
    connect();
  }
  /** A bill's year on the map is not stored with it, so guess the first year of its Congress; the map moves on if it is not there. */
  const yearOf = () => 2017 + 2 * (+keyOf(center.kind, center.no).split("-")[1] - 115);

  function connect() {
    if (!other) return chain.replaceChildren();
    const way = links.path(center, other);
    chain.replaceChildren(way.length ? el("ol.way", {}, way.map((n) => el("li", {}, el("a", { href: href(n.kind, n.no) }, about(n.kind, n.no).name), n.kind === "bill" && el("small", {}, about(n.kind, n.no).detail)))) : el("p", {}, `No chain of lobbied and sponsored bills leads to ${about(other.kind, other.no).name} in this sample.`));
  }
  new ResizeObserver(paint).observe(figure);

  return async ({ id }) => {
    if (!center) figure.replaceChildren(el("p.loading", { role: "status" }, "Loading the links…"));
    [links] = await Promise.all([loadLinks(), loadBills()]);
    const hit = id ? find(id) : center;
    if (!hit) { center = null; return start(); }
    if (center && hit.kind === center.kind && hit.no === center.no && drawn) return;
    center = hit; other = null;
    draw();
  };
}
