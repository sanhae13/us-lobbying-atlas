// Small pieces every view uses.
import { KIND_NAME, about, lookup } from "./data.js";

/** el("a.big", { href: "#" }, "text", child). Text is always set as text, never as HTML. */
export function el(what, props = {}, ...children) {
  const [tag, ...classes] = what.split("."), svg = ["svg", "g", "path", "line", "circle", "rect", "text", "polyline"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag || "div");
  if (classes.length) node.setAttribute("class", classes.join(" "));
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") for (const [a, b] of Object.entries(v)) node.style.setProperty(a, b);
    else if (k in node && !svg && k !== "list") node[k] = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
/** Colours as the browser resolves them, because a canvas cannot read CSS variables. */
export function palette() {
  const probe = document.body.appendChild(el("i", { hidden: true })), out = {};
  for (const name of ["bg", "ink", "soft", "line", "accent", "card", "rest", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]) { probe.style.color = `var(--${name})`; out[name] = getComputedStyle(probe).color; }
  probe.remove();
  return out;
}

/** A row of buttons where one is on. */
export function choice(label, options, now, pick) {
  const box = el("div.choice", { role: "group", ariaLabel: label });
  const draw = (v) => box.replaceChildren(...options.map(([value, text]) => el("button", { type: "button", ariaPressed: String(value === v), onclick: () => { draw(value); pick(value); } }, text)));
  draw(now);
  box.show = draw;
  return box;
}

export function select(label, options, now, pick) {
  const s = el("select", { onchange: () => pick(options[s.selectedIndex][0]) }, options.map(([v, text]) => el("option", { selected: v === now }, text)));
  return el("label.field", {}, el("span", {}, label), s);
}

let ids = 0;
/** A search box that suggests firms, legislators, bills and so on. */
export function picker({ label, placeholder, kinds, pick, allow = () => true }) {
  const id = `list${++ids}`, list = el("ul.names", { id, role: "listbox", hidden: true });
  let found = [], at = -1;
  const input = el("input", { type: "search", placeholder, ariaLabel: label, autocomplete: "off", spellcheck: false, role: "combobox", ariaAutoComplete: "list", ariaExpanded: "false" });
  input.setAttribute("aria-controls", id);
  const close = () => { list.hidden = true; input.ariaExpanded = "false"; input.removeAttribute("aria-activedescendant"); at = -1; };
  const take = (hit) => { close(); input.value = ""; input.blur(); pick(hit); };
  const mark = (i) => { at = i; [...list.children].forEach((li, n) => li.setAttribute("aria-selected", String(n === i))); if (found[i]) { input.setAttribute("aria-activedescendant", `${id}-${i}`); list.children[i].scrollIntoView({ block: "nearest" }); } };
  const suggest = () => {
    found = lookup(input.value, kinds, 200).filter(allow).slice(0, 30);
    list.replaceChildren(...(found.length ? found.map((hit, i) => { const a = about(hit.kind, hit.no); return el("li", { id: `${id}-${i}`, role: "option", onpointerdown: (e) => { e.preventDefault(); take(hit); } }, el("span", {}, a.name), el("small", {}, hit.kind === "bill" ? a.detail : KIND_NAME[hit.kind].replace(/s$/, ""))); }) : [el("li.none", {}, "Nothing here has that name.")]));
    list.hidden = !input.value.trim();
    input.ariaExpanded = String(!list.hidden);
    mark(found.length ? 0 : -1);
  };
  input.addEventListener("input", suggest);
  input.addEventListener("focus", () => input.value && suggest());
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (found.length) mark((at + (e.key === "ArrowDown" ? 1 : -1) + found.length) % found.length); }
    else if (e.key === "Enter" && found[at]) { e.preventDefault(); take(found[at]); }
    else if (e.key === "Escape") close();
  });
  return el("div.picker", {}, input, list);
}

/** A table that scrolls sideways on its own. columns: [title, isNumber]. */
export const table = (columns, rows) => el("div.scroll", { tabIndex: 0, role: "region", ariaLabel: "Table" }, el("table", {},
  el("thead", {}, el("tr", {}, columns.map(([t, n]) => el(n ? "th.n" : "th", { scope: "col" }, t)))),
  el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c, i) => el(columns[i][1] ? "td.n" : "td", {}, c ?? "")))))));

/** One label that follows the pointer. */
const tip = document.body.appendChild(el("div.tip", { hidden: true }));
export function showTip(x, y, title, ...lines) {
  tip.replaceChildren(el("b", {}, title), ...lines.filter(Boolean).map((l) => el("span", {}, l)));
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, x + 14))}px`;
  tip.style.top = `${y + h + 22 > innerHeight ? y - h - 12 : y + 16}px`;
}
export const hideTip = () => { tip.hidden = true; };

/** Lines over years: series = [{ name, color, values }]. Gaps stay gaps. */
export function lines(labels, series, { min, max, digits = 2, height = 260, label }) {
  const box = el("div.chart");
  const draw = () => {
    const w = box.clientWidth, h = height, left = 40, right = 24, top = 12, bottom = 28;
    if (!w) return;
    const x = (i) => left + (w - left - right) * (labels.length > 1 ? i / (labels.length - 1) : 0.5), y = (v) => top + (h - top - bottom) * (1 - (v - min) / (max - min));
    const every = Math.ceil(labels.length / ((w - left) / 58));
    const cursor = el("line.cursor", { y1: top, y2: h - bottom, visibility: "hidden" });
    const svg = el("svg", { width: w, height: h, role: "img", "aria-label": label },
      [0, 0.5, 1].map((f) => { const v = min + (max - min) * f; return el("g", {}, el("line.grid", { x1: left, x2: w - right, y1: y(v), y2: y(v) }), el("text.tick", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(digits))); }),
      labels.map((l, i) => i % every === 0 && el("text.tick", { x: x(i), y: h - 8, "text-anchor": "middle" }, String(l))), cursor,
      series.map((s) => el("g", { style: { "--k": `var(--${s.color})` } }, el("path.series", { d: s.values.map((v, i) => (v === null ? "" : `${i && s.values[i - 1] !== null ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`)).join("") }), s.values.map((v, i) => v !== null && el("circle.dot", { cx: x(i), cy: y(v), r: 4 })))));
    const move = (e) => {
      const i = Math.max(0, Math.min(labels.length - 1, Math.round((e.clientX - box.getBoundingClientRect().left - left) / (w - left - right) * (labels.length - 1))));
      cursor.setAttribute("x1", x(i)); cursor.setAttribute("x2", x(i)); cursor.setAttribute("visibility", "visible");
      showTip(e.clientX, e.clientY, String(labels[i]), ...series.map((s) => `${s.name}: ${s.values[i] === null ? "no data" : s.values[i].toFixed(digits + 1)}`));
    };
    svg.addEventListener("pointermove", move); svg.addEventListener("pointerdown", move);
    svg.addEventListener("pointerleave", () => { hideTip(); cursor.setAttribute("visibility", "hidden"); });
    box.replaceChildren(svg);
  };
  new ResizeObserver(draw).observe(box);
  return el("figure", {}, series.length > 1 && el("div.legend", {}, series.map((s) => el("span", {}, el("i", { style: { background: `var(--${s.color})` } }), s.name))), box);
}
