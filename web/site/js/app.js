// Which view is on. The address after # holds everything needed to come back: #map?year=2020&id=firm:F0187
import { loadCore } from "./data.js";
import { el, hideTip } from "./ui.js";

const VIEWS = { map: () => import("./map.js"), words: () => import("./words.js"), graph: () => import("./graph-view.js"), ask: () => import("./ask.js"), analysis: () => import("./analysis.js"), about: () => import("./about.js") };
const TITLE = { map: "Map", words: "Words", graph: "Links", ask: "Ask", analysis: "Analysis", about: "About" };
const view = document.querySelector("#view"), pages = new Map();
let on = "";

export function parse(hash = location.hash) {
  const [name, query = ""] = hash.replace(/^#/, "").split("?");
  return [name in VIEWS ? name : "map", Object.fromEntries(new URLSearchParams(query))];
}

async function show() {
  const [name, params] = parse();
  hideTip();
  for (const a of document.querySelectorAll("nav a")) a.getAttribute("href") === `#${name}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  document.title = name === "map" ? "US Lobbying Atlas" : `${TITLE[name]} · US Lobbying Atlas`;
  document.body.dataset.view = name;
  const moved = on && on !== name;
  on = name;
  try {
    await loadCore();
    if (!pages.has(name)) {
      view.replaceChildren(el("p.loading", { role: "status" }, "Loading…"));
      const { default: open } = await VIEWS[name]();
      const page = el(`section.${name}`, {});
      // Views are kept once opened, so an answer or a drawing is still there on return
      pages.set(name, { page, update: open(page) });
    }
    if (on !== name) return;
    const { page, update } = pages.get(name);
    if (page.parentNode !== view) view.replaceChildren(page);
    if (moved) scrollTo(0, 0);
    await update?.(params);
  } catch (e) {
    console.error(e);
    pages.delete(name);
    if (on === name) view.replaceChildren(el("div.loading", { role: "alert" }, el("p", {}, "This part of the atlas could not be loaded. Check your connection and try again."), el("button.main", { type: "button", onclick: show }, "Try again")));
  }
}
addEventListener("hashchange", show);
show();
