// Questions answered from the documents. The search runs in this browser. Only a written answer needs the
// visitor's own Claude key, which goes straight to Anthropic and is never stored.
import { about, bill, billNo, billUrl, core, keyOf } from "./data.js";
import { check, foreign } from "./ask-text.js";
import { encode, search, sources } from "./search.js";
import { el, select } from "./ui.js";

const MODELS = [["claude-sonnet-5-5", "Claude Sonnet 5.5"], ["claude-haiku-5-5", "Claude Haiku 5.5 (cheaper)"]];
const PRICE = { "claude-sonnet-5-5": [2, 10], "claude-sonnet-5": [2, 10], "claude-haiku-5-5": [0.1, 0.5] }; // dollars per million tokens
const EXAMPLES = ["Which firms lobbied on telehealth bills in 2020?", "What did pharmaceutical companies lobby for on drug pricing in 2019?", "Who sponsored bills on biosimilars, and which firms lobbied on them?", "How did lobbying about tariffs on Chinese imports change between 2018 and 2019?"];
const SYSTEM = `You answer questions about U.S. bills (115th-118th Congress) and corporate lobbying reports filed in 2017-2024, using only the numbered sources given to you.

Rules:
- Use only facts stated in the sources. If they do not answer the question, say so plainly.
- End every sentence that states a fact with the source numbers it relies on, like [S3] or [S2][S7].
- Name bills by their id as written in the sources (for example hr41-115).
- The sources are a sample: about 1,150 firms (mostly large listed companies), not all lobbying. Do not describe totals as complete counts.
- The sources are the top search results, not every document. When something is not in them, say the sources shown do not mention it; never conclude that it does not exist or that a firm did not lobby on it.
- Answer in the language of the question. Be concise: a short paragraph or a few bullets.`;
const TRANSLATE = "Rewrite the question as one short English search query for U.S. bill summaries and corporate lobbying reports. Keep bill numbers, names, years and Congress numbers. Reply with the query only.";

const prompt = (question, srcs) => `<sources>\n${srcs.map((s, i) => `[S${i + 1}] (${s.kind}${s.year ? `, ${s.year}` : ""}) ${s.text}`).join("\n\n")}\n</sources>\n\nQuestion: ${question}`;

async function client(key) {
  const { default: Anthropic } = await import("../vendor/anthropic.js");
  return new Anthropic({ apiKey: key, baseURL: "https://api.anthropic.com", dangerouslyAllowBrowser: true, maxRetries: 1, timeout: 120_000, logLevel: "off" });
}
const said = (reply) => reply.content.filter((b) => b.type === "text").map((b) => b.text).join("");
const cost = ({ model, usage }) => { const [i, o] = PRICE[Object.keys(PRICE).sort((a, b) => b.length - a.length).find((m) => model.startsWith(m))] ?? [0, 0]; return (usage.input_tokens * i + usage.output_tokens * o) / 1e6; };

function explain({ status, message = "" }) {
  if (status === 401) return /CORS/.test(message) ? "This key's organization does not allow calls from a browser." : "The key was not accepted. Check it and try again.";
  if (/credit/i.test(message)) return "This key's account has no credit left.";
  if (status === 403 || status === 404) return "This key cannot use this model.";
  if (status === 429) return "Too many requests with this key right now. Try again in a moment.";
  return status ? `Claude did not answer (error ${status}). Try again in a moment.` : "Claude could not be reached. Check your connection and try again.";
}

export default function open(page) {
  let from = 2017, to = 2024, where = "both", issue = -1, model = MODELS[0][0], turn = 0, ready = false;
  const box = el("textarea", { rows: 2, ariaLabel: "Question", placeholder: EXAMPLES[0], onkeydown: (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); } } });
  const key = el("input", { type: "password", autocomplete: "off", spellcheck: false, placeholder: "sk-ant-…" }), out = el("div.result"), years = core.years.map((y) => [y, String(y)]);
  page.append(el("div.wrap", {},
    el("h1", {}, "Ask about bills and lobbying"),
    el("p.lead", {}, "Search 67,000 bills and 81,000 lobbying descriptions from 2017 to 2024 by meaning and by word. With your own Claude key you also get a written answer that cites them."),
    el("form.ask", { onsubmit: (e) => { e.preventDefault(); ask(); } }, box, el("button.main", {}, "Ask"),
      el("details", {}, el("summary", {}, "Write the answer with your Claude API key"), el("div.line", {}, el("label.field.grow", {}, el("span", {}, "Your key"), key), select("Model", MODELS, model, (v) => { model = v; })),
        el("p.soft", {}, "The key goes from your browser straight to Anthropic, only when you ask. It is not saved, and it is gone when you close or reload this page. One answer costs about $0.02 with Sonnet or $0.001 with Haiku, billed to your account. Without a key you see the sources only.")),
      el("details", {}, el("summary", {}, "Narrow the search"), el("div.line", {}, select("From", years, from, (v) => { from = v; }), select("To", years, to, (v) => { to = v; }), select("Search in", [["both", "Bills and lobbying"], ["bill", "Bill summaries"], ["lobby", "Lobbying reports"]], where, (v) => { where = v; }), select("Lobbying issue", [[-1, "Any"], ...core.issues.map(([, name], i) => [i, name])], issue, (v) => { issue = v; })))),
    el("div.starts", {}, EXAMPLES.map((q) => el("button", { type: "button", onclick: () => { box.value = q; ask(); } }, q))),
    out));

  async function ask() {
    const q = box.value.trim(), mine = ++turn, secret = key.value.trim(), chosen = model;
    if (!q) return box.focus();
    const span = [Math.min(from, to), Math.max(from, to)], options = { years: span, kinds: where === "both" ? ["bill", "lobby"] : [where], issue };
    const status = el("p.status", { role: "status" }), answer = el("div"), list = el("div"), old = () => mine !== turn;
    out.replaceChildren(status, answer, list);
    const say = (text) => { status.textContent = text; status.hidden = !text; };
    let query = q, spent = 0, srcs = [], claude = null, meaning = true;
    try {
      if (secret) claude = await client(secret);
      if (foreign(q)) {
        if (!claude) return say("The search works in English. Ask in English, or add your Claude key above to have the question translated.");
        say("Translating the question…");
        const reply = await claude.messages.create({ model: "claude-haiku-5-5", max_tokens: 1000, output_config: { effort: "low" }, system: TRANSLATE, messages: [{ role: "user", content: q }] });
        spent += cost(reply); query = said(reply).trim().replace(/^"|"$/g, "") || q;
      }
      if (old()) return;
      say("Searching…");
      if (!ready) {
        // The first search shows what the words alone find while the model for meaning is on its way
        const found = await search(query, null, options);
        if (old()) return;
        if (found.length) list.replaceChildren(show(await sources(found, span)));
      }
      let vector = null;
      try {
        vector = await encode(query, (f) => !old() && !ready && say(`These match your words. Loading the model that also matches meaning, first time only (about 60 MB): ${Math.round(f * 100)}%`));
        ready = true;
      } catch (e) { console.error(e); meaning = false; }
      if (old()) return;
      srcs = await sources(await search(query, vector, options), span);
      if (old()) return;
    } catch (e) {
      if (old()) return;
      if (!e.status && !foreign(q)) console.error(e);
      return say(foreign(q) ? `The question could not be translated. ${explain(e)}` : "The search could not be loaded. Check your connection and try again.");
    }
    if (!srcs.length) { list.replaceChildren(); return say("Nothing matched. Try other words or a wider range of years."); }
    list.replaceChildren(query !== q && el("p.soft", {}, `Searched in English as “${query}”.`) || "", show(srcs));
    const weak = meaning ? "" : "The model for meaning could not be loaded, so these match your words only. ";
    if (!claude) return say(`${weak}These are the sources. For a written answer, add your Claude key above.`);
    say(`${weak}Writing the answer with ${MODELS.find(([m]) => m === chosen)[1].replace(" (cheaper)", "")}…`);
    try {
      const request = { model: chosen, max_tokens: 4000, system: SYSTEM, output_config: { effort: "medium" }, messages: [{ role: "user", content: prompt(q, srcs) }] };
      // Sonnet 5.5 can pass a declined request on to another model
      const reply = chosen === "claude-sonnet-5-5" ? await claude.beta.messages.create({ ...request, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default" }) : await claude.messages.create(request);
      if (old()) return;
      say(weak);
      answer.replaceChildren(write(reply, srcs, spent + cost(reply)));
    } catch (e) { if (!old()) say(`${explain(e)} The sources below are complete.`); }
  }

  function write(reply, srcs, spent) {
    const text = said(reply), { cited, unknown, uncited } = check(text, srcs.length);
    const inline = (s) => s.split(/(\*\*[^*]+\*\*|\[S\d+\])/).map((p) => {
      const c = p.match(/^\[S(\d+)\]$/);
      if (c) return srcs[c[1] - 1] ? el("button.cite", { type: "button", ariaLabel: `Source ${c[1]}`, onclick: () => { const li = out.querySelector(`#s${c[1]}`); out.querySelectorAll(".on").forEach((x) => x.classList.remove("on")); li.classList.add("on"); li.scrollIntoView({ block: "center", behavior: "smooth" }); } }, c[1]) : el("b", {}, `[S${c[1]}?]`);
      return p.startsWith("**") && p.endsWith("**") && p.length > 4 ? el("b", {}, p.slice(2, -2)) : p;
    });
    const prose = el("div.prose");
    for (const line of text.split("\n")) {
      const item = line.match(/^\s*(?:[-*+]|\d+[.)])\s+(.*)/);
      if (item) { if (prose.lastChild?.tagName !== "UL") prose.append(el("ul")); prose.lastChild.append(el("li", {}, inline(item[1]))); }
      else if (line.trim()) prose.append(el("p", {}, inline(line.replace(/^#+\s*/, ""))));
    }
    return el("div", {}, reply.stop_reason === "refusal" && el("p.note", {}, "The model declined to answer this question."), prose,
      reply.stop_reason === "max_tokens" && el("p.note", {}, "The answer was cut off at its length limit."),
      unknown.length > 0 && el("p.note", {}, `It cites sources that do not exist: ${unknown.map((c) => `S${c}`).join(", ")}.`),
      uncited.length > 0 && el("details", {}, el("summary", {}, uncited.length === 1 ? "1 sentence names no source. Check it." : `${uncited.length} sentences name no source. Check them.`), el("ul", {}, uncited.map((s) => el("li", {}, s)))),
      el("p.soft", {}, `${reply.model} · about $${spent.toFixed(spent < 0.01 ? 4 : 3)} · cites ${cited.length} of ${srcs.length} sources`));
  }

  function show(srcs) {
    const line = (s, i) => {
      const cut = s.text.indexOf(s.kind === "bill" ? "\n" : "): "), a = s.kind === "lobby" ? null : about("bill", s.owner), body = s.kind === "graph" ? s.text.slice(s.text.indexOf("). Sponsor:") + 3) : cut < 0 ? "" : s.text.slice(cut + (s.kind === "bill" ? 1 : 3));
      const head = s.kind === "lobby" ? core.firms[s.owner][1] : `${a.short}: ${a.name}`, what = s.kind === "lobby" ? `Lobbying report, ${s.year}, ${s.text.slice(0, cut).split(", ").slice(1).join(", ").replace(/^[A-Z]{3} /, "").split(", ").at(-1).replace(/^[A-Z]{3} /, "")}` : s.kind === "bill" ? `Bill, ${s.year}` : "Sponsor and firms";
      const text = el("p.text", {}, body), long = body.length > 320;
      if (long) text.textContent = `${body.slice(0, 300)}… `;
      if (long) text.append(el("button.more", { type: "button", onclick: () => { text.textContent = body; } }, "Read all"));
      return el("li", { id: `s${i + 1}` }, el("b.no", {}, String(i + 1)), el("div", {}, el("h3", {}, el("a", { href: `#graph?id=${encodeURIComponent(keyOf(s.kind === "lobby" ? "firm" : "bill", s.owner))}` }, head)), el("p.soft", {}, what), text,
        s.kind !== "graph" && s.bills.length > 0 && el("p.links", {}, s.bills.slice(0, 6).map((id) => el("a", { href: billUrl(id), target: "_blank", rel: "noopener" }, s.kind === "bill" ? "Congress.gov" : billNo(id) >= 0 ? bill(billNo(id)).short : id)), s.bills.length > 6 && el("span.soft", {}, `and ${s.bills.length - 6} more bills`))));
    };
    return el("section", {}, el("h2", {}, "Sources"), el("ol.sources", {}, srcs.map(line)));
  }
  return () => {};
}
