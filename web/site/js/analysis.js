// Three descriptive analyses: issues over time, closeness by industry, party of linked legislators.
import { about, core, json, keyOf, loadBills, num } from "./data.js";
import { choice, el, hideTip, lines, select, showTip, table } from "./ui.js";

export default function open(page) {
  let data, y0 = 2019, y1 = 2020, measure = "ave_cosim";
  const years = core.years, options = years.map((y) => [y, String(y)]), change = el("div"), bills = el("div"), heat = el("div");

  function issues() {
    const at = (y) => years.indexOf(y), rows = data.issues.map(([code, name, n]) => ({ code, name, a: n[at(y0)], b: n[at(y1)], d: n[at(y1)] - n[at(y0)] })).sort((p, q) => q.d - p.d);
    const shown = [...rows.slice(0, 8).filter((r) => r.d > 0), ...rows.slice(-8).filter((r) => r.d < 0)], most = Math.max(1, ...shown.map((r) => Math.abs(r.d)));
    change.replaceChildren(shown.length ? el("div.bars", {}, shown.map((r) => el("a.row", { href: `#graph?id=issue:${r.code}`, onpointermove: (e) => showTip(e.clientX, e.clientY, r.name, `${y0}: ${r.a} firms`, `${y1}: ${r.b} firms`), onpointerleave: hideTip }, el("span.what", {}, r.name), el("span.track", {}, el(r.d > 0 ? "i.up" : "i.down", { style: { width: `${Math.abs(r.d) / most * 38}%` } }), el("b", { className: r.d > 0 ? "up" : "down", style: { "--at": `${Math.abs(r.d) / most * 38}%` } }, r.d > 0 ? `+${r.d}` : `−${-r.d}`))))) : el("p.note", {}, "Pick two different years."));
    bills.replaceChildren(el("h3", {}, `Bills named by the most firms in ${y1}`), table([["Bill"], ["Policy area"], ["Firms", 1], ["Mentions", 1]], data.topBills[y1].map(([no, firms, mentions]) => { const a = about("bill", no); return [el("a", { href: `#graph?id=${encodeURIComponent(keyOf("bill", no))}` }, `${a.short}: ${a.name}`), a.group, num(firms), num(mentions)]; })));
  }

  function industries() {
    const rows = data.industries[measure].map(([name, v]) => ({ name: name.replace(/^Mfg: (.*)/, "$1 (manufacturing)"), v, mean: v.filter((x) => x !== null).reduce((a, b) => a + b, 0) / v.filter((x) => x !== null).length })).sort((a, b) => b.mean - a.mean);
    const all = rows.flatMap((r) => r.v).filter((x) => x !== null), sorted = [...all].sort((a, b) => a - b), at = (f) => sorted[Math.round(f * (sorted.length - 1))], print = (v) => (measure === "legislators_median" ? num(Math.round(v)) : v.toFixed(2));
    // One extreme industry would wash out the rest, so the color runs between the 3rd and 97th percentile
    const share = (v) => Math.max(0, Math.min(1, (v - at(0.03)) / (at(0.97) - at(0.03))));
    heat.replaceChildren(el("div.scroll", { tabIndex: 0, role: "region", ariaLabel: "Closeness by industry and year" }, el("table.heat", {}, el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Industry"), years.map((y) => el("th.n", { scope: "col" }, String(y))))), el("tbody", {}, rows.map((r) => el("tr", {}, el("th", { scope: "row" }, r.name), r.v.map((v) => (v === null ? el("td.none", { title: "Fewer than five firms" }, "") : el(`td.${share(v) > 0.55 ? "strong" : "pale"}`, { style: { "--f": `${Math.round(share(v) * 100)}%` } }, print(v))))))))));
  }

  return async () => {
    if (data) return;
    page.replaceChildren(el("p.loading", { role: "status" }, "Loading the analyses…"));
    [data] = await Promise.all([json("analysis.json"), loadBills()]);
    const party = data.party.rows, line = (name) => years.map((y) => party.find((r) => r[0] === y && r[1] === name)?.[4] ?? null), [n, r] = data.partyCorrelation;
    page.replaceChildren(el("div.wrap", {},
      el("h1", {}, "What the filings show"),
      el("p.lead", {}, "Descriptive only. Similarity measures how close two texts are, not contact or influence. How single words changed is under ", el("a", { href: "#words" }, "Words"), "."),
      el("section", {}, el("h2", {}, "What firms began and stopped lobbying on"), el("p.lead", {}, "Change in the number of sample firms that reported each issue."),
        el("div.line", {}, select("From", options, y0, (v) => { y0 = v; issues(); }), select("To", options, y1, (v) => { y1 = v; issues(); })), change, bills),
      el("section", {}, el("h2", {}, "How close firms are to the legislators they are linked to"), el("p.lead", {}, "For each firm and year, the similarity between its lobbying text and the bills of every member linked to it, averaged by industry. Industries with fewer than five firms in a year are left blank."),
        choice("Measure", [["ave_cosim", "Mean similarity"], ["wave_cosim", "Weighted by shared bills"], ["legislators_median", "Linked legislators, median"]], measure, (v) => { measure = v; industries(); }), heat),
      el("section", {}, el("h2", {}, "Party of the linked legislators"), el("p.lead", {}, "Mean similarity of a firm's text to the bills of linked Democrats and Republicans. The two stay within about 0.01 of each other."),
        lines(years, [{ name: "Democrats", color: "c1", values: line("Democrat") }, { name: "Republicans", color: "c8", values: line("Republican") }], { min: 0.7, max: 0.9, digits: 2, label: "Mean similarity by party and year" }),
        el("p.soft", {}, "The scale runs from 0.70 to 0.90, which makes small gaps look large."),
        el("details", {}, el("summary", {}, "The same as a table"), table([["Year"], ["Party"], ["Links", 1], ["Firms", 1], ["Mean similarity", 1], ["Weighted by shared bills", 1]], party.map((x) => [String(x[0]), x[1], num(x[2]), num(x[3]), x[4].toFixed(3), x[5].toFixed(3)]))),
        el("p.soft", {}, `The number of links follows which party sponsors the bills firms name, so it moves with the majority in each chamber. Across ${num(n)} firm-years, the correlation between the Republican share of a firm's linked legislators and its mean similarity is ${r.toFixed(2)}.`))));
    issues(); industries();
  };
}
