// What a word keeps company with, year by year or quarter by quarter.
import { core, fnv, json, num } from "./data.js";
import { choice, el, lines, select, table } from "./ui.js";

export default function open(page) {
  let word = "", every = "year", most = 10, vocab;
  const input = el("input", { type: "search", ariaLabel: "Word", placeholder: "Type a word", autocomplete: "off", spellcheck: false, list: "vocab" });
  input.setAttribute("list", "vocab");
  const options = el("datalist", { id: "vocab" }), out = el("div", { role: "status" }), top = el("details.frequent", {}, el("summary", {}, "Most frequent words of a period"));
  const go = (w) => { location.hash = `words?w=${encodeURIComponent(w.trim().toLowerCase())}`; };
  input.addEventListener("input", () => { const t = input.value.trim().toLowerCase(); options.replaceChildren(...(t.length < 2 || !vocab ? [] : vocab.words.filter((w) => w.startsWith(t)).slice(0, 12).map((w) => el("option", { value: w })))); });
  page.append(el("div.wrap", {},
    el("h1", {}, "The company a word keeps"),
    el("p.lead", {}, "The nearest words to a word in the bill texts of each period. When events change what Congress writes about, a word's neighbors change with them."),
    el("form.line", { onsubmit: (e) => { e.preventDefault(); if (input.value.trim()) go(input.value); } }, input, options, el("button.main", {}, "Show"),
      choice("Period", [["year", "Years"], ["quarter", "Quarters"]], every, (v) => { every = v; draw(); })),
    el("div.starts", {}, Object.keys(core.words.notes).map((w) => el("button", { type: "button", onclick: () => go(w) }, w))),
    out, top));

  async function draw() {
    const mine = word, all = (await json(`words/${fnv(word) % core.words.shards}.json`))[word];
    if (mine !== word) return;
    const periods = core.words.periods.filter((p) => p.includes("q") === (every === "quarter")), have = periods.filter((p) => all?.[p]);
    const title = (p) => p.replace("q", " Q");
    if (!have.length) {
      out.replaceChildren(el("p.note", {}, all ? `“${word}” is too rare in single quarters (a word needs 30 uses). The yearly view has it.` : `“${word}” is not in the vocabulary. A word needs at least five uses in a year's bills, and most words are stored as written, so try its singular or plural.`));
      return;
    }
    let before = null;
    const cards = periods.map((p) => {
      const d = all[p];
      if (!d) { return el("li.gone", {}, el("h3", {}, title(p)), el("p.soft", {}, "too rare")); }
      const near = d[3].slice(0, most), was = before;
      before = new Set(near);
      return el("li", {}, el("h3", {}, title(p)), el("p.soft", {}, `${num(d[0])} uses`), el("ol", {}, near.map((i, n) => el(was && !was.has(i) ? "li.new" : "li", {}, el("button", { type: "button", onclick: () => go(vocab.words[i]), title: `Cosine ${(d[4][n] / 1000).toFixed(2)}` }, vocab.words[i])))));
    });
    const column = (i) => periods.map((p) => all[p]?.[i] ?? null);
    out.replaceChildren(
      el("h2", {}, word), core.words.notes[word] && el("p.lead", {}, core.words.notes[word]), el("p.soft", {}, "Bold words are new since the period before."),
      el(every === "year" ? "ol.periods" : "ol.periods.quarters", { tabIndex: 0, ariaLabel: "Nearest words by period" }, cards),
      most < 25 ? el("button.more", { type: "button", onclick: () => { most = 25; draw(); } }, "Show 25 words each") : el("button.more", { type: "button", onclick: () => { most = 10; draw(); } }, "Show 10 words each"),
      el("h2", {}, "How far its meaning moved"), el("p.lead", {}, "1 means the word is used exactly as before. A dip means bills began to use it in a new context."),
      lines(periods.map(title), [{ name: "Compared with the period before", color: "c1", values: column(1) }, { name: "Compared with its first period", color: "c2", values: column(2) }], { min: 0, max: 1, digits: 1, label: `Similarity of “${word}” to its earlier use` }),
      el("details", {}, el("summary", {}, "The same as a table"), table([["Period"], ["Uses", 1], ["Similarity to the period before", 1], ["Similarity to the first period", 1], ["Nearest words"]], have.map((p) => [title(p), num(all[p][0]), all[p][1]?.toFixed(2) ?? "", all[p][2].toFixed(2), all[p][3].slice(0, 8).map((i) => vocab.words[i]).join(", ")]))),
      el("p.soft", {}, every === "year" ? "Every year has its own word space, trained on that year's bills and rotated onto the 2022 space so that years can be compared." : "Each quarter's space is trained on only 663 to 3,601 bills, so rare words have noisy neighbors."));
  }

  return async ({ w }) => {
    if (!vocab) {
      vocab = await json("words/vocab.json");
      const box = el("div"), show = (p) => box.replaceChildren(el("p.cloud", {}, vocab.top[p].map(([i, n]) => el("button", { type: "button", title: `${num(n)} uses`, onclick: () => { go(vocab.words[i]); scrollTo(0, 0); } }, vocab.words[i]))));
      top.append(select("Period", core.words.periods.map((p) => [p, p.replace("q", " Q")]), "2024", show), box);
      show("2024");
    }
    const want = w || word || "pandemic";
    if (want === word) return;
    word = want; input.value = want;
    await draw();
  };
}
