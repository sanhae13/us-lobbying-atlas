// Runs the site's own code outside a browser and prints what tests/test_web.py compares with the Python code.
// node web_check.mjs <address of web/site, or ""> < {"texts": [...], "firms": [...], "vectors": [...], ...}
import { check } from "../web/site/js/ask-text.js";
import { billMentions, firmKey, firmMentions, search, sources, tokenize } from "../web/site/js/search.js";
import * as data from "../web/site/js/data.js";
import { loadLinks } from "../web/site/js/graph.js";

const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const input = JSON.parse(Buffer.concat(chunks)), site = process.argv[2], out = {};
if (input.texts) {
  out.tokens = input.texts.map(tokenize);
  out.bills = input.texts.map((t) => { const [b, c] = billMentions(t); return [b, [...c].sort()]; });
  out.keys = input.firms.map(firmKey);
  out.firms = input.texts.map((t) => firmMentions(t, input.firms).map((i) => input.firms[i]).sort());
  out.hashes = input.firms.map(data.fnv);
  out.checks = input.answers.map((t) => check(t, 3));
}
if (site) {
  globalThis.document = { baseURI: site };
  await data.loadCore(); await data.loadBills();
  const links = await loadLinks(), key = ({ kind, no }) => data.keyOf(kind, no);
  out.hoods = input.centers.map(([id, depth, years, perKind]) => { const h = links.hood(data.find(id), { depth, years, perKind, rels: ["lobbied", "sponsored", "issue", "linked"] }); return [h.nodes.map(key).sort(), h.edges.length]; });
  out.paths = input.pairs.map(([a, b]) => links.path(data.find(a), data.find(b)).length);
  out.found = [];
  for (const [q, vector] of input.questions) out.found.push(await search(q, vector && Float32Array.from(vector)));
  out.sources = await sources(out.found[0], [2017, 2024]);
}
process.stdout.write(JSON.stringify(out));
