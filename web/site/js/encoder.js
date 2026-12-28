// Worker: turns a question into the vector bge-small-en-v1.5 gives it. Nothing leaves the browser.
let ready;
const post = (m, move) => self.postMessage(m, move);

async function load({ base, parts, runtime }) {
  const total = parts.reduce((a, b) => a + b, 0) + runtime, got = {}, tell = (name, n) => { got[name] = n; post({ loaded: Math.min(1, Object.values(got).reduce((a, b) => a + b, 0) / total) }); };
  const read = async (name) => {
    const r = await fetch(`${base}model/${name}`);
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    const pieces = [], reader = r.body.getReader();
    for (let n = 0; ;) { const { done, value } = await reader.read(); if (done) break; pieces.push(value); n += value.length; tell(name, n); }
    return pieces;
  };
  const ort = await import(`${base}model/ort.wasm.min.mjs`);
  const [vocab, wasm, ...model] = await Promise.all([(await fetch(`${base}model/vocab.txt`)).text(), read("ort-wasm-simd-threaded.wasm"), ...parts.map((_, i) => read(`encoder.${i}.bin`))]);
  ort.env.wasm.numThreads = 1; // threads need headers that would break the link to the Claude API
  ort.env.wasm.wasmPaths = `${base}model/`;
  ort.env.wasm.wasmBinary = await new Blob(wasm).arrayBuffer();
  const session = await ort.InferenceSession.create(new Uint8Array(await new Blob(model.flat()).arrayBuffer()), { executionProviders: ["wasm"] });
  return { ort, session, ids: new Map(vocab.trimEnd().split("\n").map((w, i) => [w, i])) };
}

/** BERT's uncased WordPiece. */
export function pieces(text, ids) {
  const words = text.normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase().replace(/([\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff])/g, " $1 ").replace(/[\p{P}$+<=>^`|~]/gu, " $& ").split(/\s+/).filter(Boolean);
  const out = [];
  for (const w of words) {
    const chars = [...w], mine = [];
    for (let i = 0; i < chars.length;) {
      let j = chars.length, id;
      for (; j > i; j--) { id = ids.get((i ? "##" : "") + chars.slice(i, j).join("")); if (id !== undefined) break; }
      if (id === undefined || chars.length > 100) { mine.length = 0; mine.push(ids.get("[UNK]")); break; }
      mine.push(id); i = j;
    }
    out.push(...mine);
  }
  return [ids.get("[CLS]"), ...out.slice(0, 510), ids.get("[SEP]")];
}

if (typeof self !== "undefined" && typeof WorkerGlobalScope !== "undefined") self.onmessage = async ({ data: { id, text, setup } }) => {
  try {
    const { ort, session, ids } = await (ready ??= load(setup).catch((e) => { ready = null; throw e; }));
    if (text === undefined) return post({ id });
    const input = pieces(text, ids), whole = (v) => new ort.Tensor("int64", BigInt64Array.from(input, (x) => BigInt(v ?? x)), [1, input.length]);
    const { last_hidden_state: out } = await session.run({ input_ids: whole(), attention_mask: whole(1), token_type_ids: whole(0) });
    const v = out.data.slice(0, out.dims[2]), size = Math.hypot(...v);
    const vector = Float32Array.from(v, (x) => x / size);
    post({ id, vector }, [vector.buffer]);
  } catch (e) { post({ id, error: String(e?.message ?? e) }); }
};
