// The links between firms, bills, legislators, issue codes and policy areas. The same rules as src/legmap/graph.py.
import { bill, core, keyOf, loadBills, once, unzip } from "./data.js";

export const RELS = { lobbied: "lobbied on", sponsored: "sponsored", issue: "lobbied under", linked: "linked via bills", area: "policy area" };
const ENDS = { lobbied: ["firm", "bill"], sponsored: ["legislator", "bill"], issue: ["firm", "issue"], linked: ["firm", "legislator"] };
const YEAR0 = 2017;

const idOf = (kind, no) => kind + no;
/** The name the Python code sorts ties by. */
const tie = (kind, no) => (kind === "area" ? `area:${core.areas[no].toLowerCase()}` : keyOf(kind, no).replace(/^legislator:/, "leg:"));

class Links {
  constructor(buffer) {
    const { sizes } = core.graph, rels = Object.keys(sizes);
    let at = 0;
    const column = (Type, name) => { for (const r of rels) { this[r][name] = new Type(buffer, at, sizes[r]); at += this[r][name].byteLength; } };
    for (const r of rels) this[r] = {};
    column(Uint32Array, "b"); column(Uint16Array, "a"); column(Int16Array, "x"); column(Uint8Array, "y"); column(Uint8Array, "w");
    for (const r of rels) {
      const t = this[r], n = sizes[r];
      t.fromA = new Map(); t.fromB = new Map();
      for (let i = 0; i < n; i++) {
        if (!i || t.a[i] !== t.a[i - 1]) t.fromA.set(t.a[i], i);
        (t.fromB.get(t.b[i]) ?? t.fromB.set(t.b[i], []).get(t.b[i])).push(i);
      }
    }
    this.byArea = new Map();
    for (const [, from, n] of core.congresses) for (let no = from; no < from + n; no++) { const a = bill(no).area; if (a >= 0) (this.byArea.get(a) ?? this.byArea.set(a, []).get(a)).push(no); }
  }

  /** Links touching one thing, one per neighbour and relation, with the years joined and the weights added. */
  around({ kind, no }, years = [2017, 2024], rels = Object.keys(RELS)) {
    const out = [];
    for (const rel of rels) {
      if (rel === "area") {
        if (kind === "bill") { const a = bill(no).area; if (a >= 0) out.push({ kind: "area", no: a, rel, weight: 1, detail: "" }); }
        if (kind === "area") for (const b of this.byArea.get(no) ?? []) out.push({ kind: "bill", no: b, rel, weight: 1, detail: "" });
        continue;
      }
      const t = this[rel], [a, b] = ENDS[rel], found = new Map();
      const add = (i, other, k) => {
        const y = t.y[i] + YEAR0;
        if (y < years[0] || y > years[1]) return;
        const old = found.get(other), detail = rel === "linked" ? t.x[i] / 1000 : core.graph.details[t.x[i]];
        if (old) { old.weight += t.w[i]; old.years.push(y); old.detail = detail; } else found.set(other, { kind: k, no: other, rel, weight: t.w[i], years: [y], detail });
      };
      if (kind === a) for (let i = t.fromA.get(no) ?? Infinity; i < t.a.length && t.a[i] === no; i++) add(i, t.b[i], b);
      else if (kind === b) for (const i of t.fromB.get(no) ?? []) add(i, t.a[i], a);
      out.push(...found.values());
    }
    return out;
  }

  /** The strongest links within one or two steps: at most perKind of each kind around every node. */
  hood(center, { depth = 1, years, perKind = 10, most = 150, rels }) {
    const nodes = new Map([[idOf(center.kind, center.no), { ...center, hop: 0 }]]), edges = new Map();
    let edge = [center];
    for (let hop = 1; hop <= depth; hop++) {
      const next = [];
      for (const n of edge) {
        // A policy area or an issue code would pull in thousands of bills
        if (hop === 2 && (n.kind === "issue" || n.kind === "area")) continue;
        const near = this.around(n, years, rels), room = {};
        for (const l of near) l.cos = l.rel === "linked" ? l.detail : -2;
        near.sort((p, q) => q.weight - p.weight || q.cos - p.cos || (tie(p.kind, p.no) < tie(q.kind, q.no) ? -1 : 1));
        for (const l of near) {
          room[l.kind] = (room[l.kind] ?? 0) + 1;
          if (room[l.kind] > perKind) continue;
          const id = idOf(l.kind, l.no), from = idOf(n.kind, n.no);
          if (!nodes.has(id)) { if (nodes.size >= most) continue; const node = { kind: l.kind, no: l.no, hop }; nodes.set(id, node); next.push(node); }
          const pair = [from, id].sort().join("|") + l.rel;
          if (!edges.has(pair)) edges.set(pair, { ...l, from, to: id });
        }
      }
      edge = next;
    }
    return { nodes: [...nodes.values()], edges: [...edges.values()] };
  }

  /** The shortest chain between two things through lobbied and sponsored bills, or []. */
  path(start, end) {
    const goal = idOf(end.kind, end.no), came = new Map([[idOf(start.kind, start.no), null]]);
    let edge = [start];
    while (edge.length) {
      const next = [];
      for (const n of edge) {
        if (idOf(n.kind, n.no) === goal) { const out = []; for (let at = n; at; at = came.get(idOf(at.kind, at.no))) out.unshift({ kind: at.kind, no: at.no }); return out; }
        for (const rel of ["lobbied", "sponsored"]) {
          const t = this[rel], [a, b] = ENDS[rel];
          const visit = (kind, no) => { const id = idOf(kind, no); if (!came.has(id)) { came.set(id, n); next.push({ kind, no }); } };
          if (n.kind === a) for (let i = t.fromA.get(n.no) ?? Infinity; i < t.a.length && t.a[i] === n.no; i++) visit(b, t.b[i]);
          else if (n.kind === b) for (const i of t.fromB.get(n.no) ?? []) visit(a, t.a[i]);
        }
      }
      edge = next;
    }
    return [];
  }
}

export const loadLinks = () => once("links", async () => { const [buffer] = await Promise.all([unzip("graph.z"), loadBills()]); return new Links(buffer); });

/** Positions for a small drawing: nodes push apart, links pull together, the centre stays at 0,0. */
export function settle(nodes, edges, wide = 1.4) {
  const n = nodes.length, at = new Map(nodes.map((d, i) => [idOf(d.kind, d.no), i])), k = 1 / Math.sqrt(n);
  const x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 1; i < n; i++) { const a = i * 2.399963, r = 0.25 + 0.75 * nodes[i].hop / 2 * Math.sqrt(i / n); x[i] = r * Math.cos(a) * wide; y[i] = r * Math.sin(a); }
  const pull = edges.map((e) => [at.get(e.from), at.get(e.to)]);
  for (let round = 0, heat = 0.12; round < 260; round++, heat *= 0.982) {
    const fx = new Float64Array(n), fy = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const dx = (x[i] - x[j]) / wide || 1e-4, dy = y[i] - y[j] || 1e-4, f = (k * k) / (dx * dx + dy * dy);
      fx[i] += dx * f; fy[i] += dy * f; fx[j] -= dx * f; fy[j] -= dy * f;
    }
    for (const [i, j] of pull) { const dx = x[i] - x[j], dy = y[i] - y[j], f = Math.hypot(dx, dy) / k * 0.35; fx[i] -= dx * f; fy[i] -= dy * f; fx[j] += dx * f; fy[j] += dy * f; }
    for (let i = 1; i < n; i++) { const d = Math.hypot(fx[i], fy[i]) || 1, s = Math.min(d, heat) / d; x[i] += fx[i] * s; y[i] += fy[i] * s; }
  }
  return nodes.map((d, i) => ({ ...d, id: idOf(d.kind, d.no), x: x[i], y: y[i] }));
}
