// What is in the data, how the atlas is made, and how well its search works.
import { core, json, num } from "./data.js";
import { el, table } from "./ui.js";

const baked = (t) => table(t.head.map((h, i) => [h, t.rows.every((r) => r[i] === null || typeof r[i] === "number")]), t.rows.map((r) => r.map((v) => (typeof v === "number" && !Number.isInteger(v) ? String(+v.toFixed(3)) : v))));

export default function open(page) {
  let done = false;
  return async () => {
    if (done) return;
    const { eval: e } = await json("analysis.json");
    done = true;
    page.replaceChildren(el("div.wrap.text", {},
      el("h1", {}, "About the atlas"),
      el("p.lead", {}, "U.S. bills, corporate lobbying and members of Congress from 2017 to 2024 (115th to 118th Congress), placed by the words in their text and linked by the bills they share."),
      el("dl.counts", {}, Object.entries(core.counts).map(([k, v]) => el("div", {}, el("dd", {}, num(v)), el("dt", {}, k)))),
      el("section", {}, el("h2", {}, "What a link does not mean"),
        el("p", {}, "A link or a high similarity does not show a relationship, contact or influence between a firm and a legislator. It shows that a firm's lobbying reports, the bills of that time and the members who sponsored them deal with the same things."),
        el("p", {}, "The 1,156 firms are a sample, mostly listed companies. They are not all lobbying clients, so counts here are not totals for the United States.")),
      el("section", {}, el("h2", {}, "How it is made"), el("ol.steps", {},
        el("li", {}, "A word model is trained on the bill texts of each year, and one more on each quarter."),
        el("li", {}, "A bill is the average of its words. A firm is the average of its lobbying descriptions that year. A legislator is the average of the bills they sponsored or cosponsored that year."),
        el("li", {}, "Bills are laid out on a flat map (UMAP). A firm or a legislator sits at the center of its 10 most similar bills. Lists of neighbors use the full 300 dimensions."),
        el("li", {}, "A firm is linked to a bill when a report names it, and to a legislator who sponsored or cosponsored that bill."))),
      el("section", {}, el("h2", {}, "Where it comes from"), el("p", {}, "Bill texts and records are from govinfo.gov, lobbying reports from LDA.gov, members of Congress from congress.gov, and industries from SEC EDGAR (SIC codes). Bill summaries are written by the Congressional Research Service.")),
      el("section", {}, el("h2", {}, "How well the search works"),
        el("p", {}, "The search behind Ask was tested on 172 questions with known answers. It counts how often a correct document was among those found. It does not judge the written answers."),
        el("p", {}, "This site stores the index in compressed form so that it fits in a browser. For the questions with one known answer, it finds a correct document in the top 20 for 90% of them. The uncompressed search finds one for 91%, a difference within the noise. The tables below come from the earlier index of 2017 to 2022."),
        el("details", {}, el("summary", {}, "The test questions"), baked(e.questions)),
        el("details", {}, el("summary", {}, "Results by kind of question (found in the top 5)"), baked(e.groups)),
        el("details", {}, el("summary", {}, "Every setting that was tried"), el("p.soft", {}, "Measured on 110,070 documents. Differences under about 0.05 are noise."), baked(e.settings)),
        el("details", {}, el("summary", {}, "How many documents to pass on"), baked(e.k)),
        el("details", {}, el("summary", {}, "Other embedding models"), el("p.soft", {}, "Measured on a smaller set of documents, so compare rows with each other only."), baked(e.models)),
        el("details", {}, el("summary", {}, "Length of the prompt (median tokens)"), baked(e.context)),
        el("details", {}, el("summary", {}, "Links between firms and legislators"), table([["Measure"], ["Value", 1]], [
          ["Pairs of a firm and a legislator, all years", num(e.graph.firm_legislator_pairs)],
          ["Pairs that share 2, 3 or 5 bills or more", ["2", "3", "5"].map((t) => `${Math.round(e.graph.share_pairs_weight_ge[t] * 100)}%`).join(" / ")],
          ["Firms with more than 10 linked legislators", num(e.graph.firms_with_more_than_10_legislators)],
          ["Of these, tenth place is a tie of five or more", `${Math.round(e.graph.share_where_10th_slot_ties_with_5_or_more * 100)}%`]])))));
  };
}
