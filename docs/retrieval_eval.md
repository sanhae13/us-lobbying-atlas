# How well does the Ask tab find things? Retrieval and graph settings, tested

This note lists every setting behind the Ask tab (RAG) and the Graph tab, says why it was
chosen, and reports experiments that vary the settings most likely to matter. Everything here
measures **retrieval** (did the right documents reach the answer step?), not the answers Claude
writes. That keeps the evaluation free to run: no API calls. Code and labelled questions are in
[`eval/`](../eval); raw numbers in [`eval/results/`](../eval/results).

## 1. Current settings and why

### Search index (`scripts/10_rag_index.py`)

| Setting | Value | Why |
| --- | --- | --- |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dims | Small enough for a free CPU host (Streamlit Community Cloud), English retrieval model, one model for all years so scores compare across years |
| Query prefix | bge's "Represent this sentence for searching relevant passages: " | Recommended usage for bge retrieval |
| Bill documents | `bill_id: title [policy area]` + CRS summary, 47,985 bills → 48,795 docs | Title and summary are what a question is likely to match |
| Chunking | Summaries over 1,800 characters split at sentence ends, title repeated per chunk | Keep each chunk under the model's 512-token limit |
| Lobbying documents | one issue description per doc, prefixed with firm, year, issue code (61,275 docs) | Short, self-contained units; the prefix lets a firm name or year match |

### Search (`legmap.rag.search`)

| Setting | Value | Why |
| --- | --- | --- |
| Rankings | dense (cosine) + BM25 (keyword) | Dense finds paraphrases, BM25 finds names and bill numbers |
| Bill-number tokens | "H.R. 41", "hr41-115" → `hr41` | So BM25 matches bill numbers however they are written |
| Fusion | Reciprocal rank fusion, k = 60, equal weights | Merges two scores on different scales without tuning; 60 is the common default |
| Pool | top 200 from each ranking | Enough candidates for fusion |
| Cap per source | at most 2 docs of the same bill or firm-year (`per_ref`) | Stops one firm's quarterly near-duplicates filling the list |
| Documents passed to Claude | k = 20 | Balance between recall and prompt length |

### Graph expansion and answer (`legmap.rag.expand`, `answer`)

| Setting | Value | Why |
| --- | --- | --- |
| Bills expanded | first 12 bills among the hits | Adds facts the text does not hold: sponsor, firms that lobbied on the bill |
| Firms per bill | top 8 by mentions in lobbying reports | Keeps the fact short; the count of the rest is stated |
| Answer model | Claude Sonnet 5.5 (Haiku 5.5 optional), effort medium | Uses the visitor's own key |
| Citations | every factual sentence must end in [S#]; `check_citations` flags those that do not | Lets readers check each claim |

### Knowledge graph (`scripts/09_graph.py`, `legmap.graph`)

Nodes: 1,156 firms, 882 legislators, 47,985 bills, 79 LDA issue codes, 33 policy areas.
Edges: lobbied (firm→bill, weight = mentions), sponsored (legislator→bill), issue (firm→issue code,
weight = reports), area (bill→policy area), linked (firm–legislator in a year, weight = bills that
connect them, cosine of the two word vectors in `detail`).

No edge is dropped by a threshold. Limits apply only when drawing: per node, the strongest
**10 neighbours of each kind** (adjustable 3-30), 1 or 2 hops, at most 150 nodes, and the second
hop does not expand issue codes or policy areas (they are hubs that link to thousands of bills).
Shortest paths use lobbied and sponsored edges only, for the same reason.

## 2. Evaluation set

172 questions in five groups, written for this test (`eval/queries.jsonl`, built by
`eval/build_queries.py`):

| Group | n | Example | Relevant = |
| --- | --- | --- | --- |
| A. Bill number | 40 | "What is H.R. 2420 (2021) about?" | that bill (random sample) |
| B. Bill, paraphrased | 45 | "posthumous congressional honor for the Queen of Soul singer" | that bill and its same-titled reintroductions |
| C. Lobbying, paraphrased | 25 | "soft drink company lobbying on GILTI, global minimum tax and OECD negotiations" | that firm's descriptions for that year and issue code |
| D. Firm + issue + year | 40 | "What did Skywater Technology Foundry lobby on about manufacturing in 2019?" | that firm-year-issue group |
| E. Topic | 22 | "forever chemicals contaminating drinking water" | any doc matching a regex of the topic's key terms (`pfas\|perfluoro\|polyfluoro`) |

B and C questions were written by reading the target document and avoiding its title words, so
they test whether search understands meaning, not just matching words. E uses "silver" labels:
a regex match is a stand-in for relevance, and the question avoids the regex terms so BM25 gets
no free match. A document that is on topic but uses other words counts as a miss, so E
precision is a lower bound.

Metrics: for A-D, **hit@k** (share of questions with a relevant doc in the top k) and **MRR**
(1 / rank of the first relevant doc, within the top 20). For E, **precision@10/20**. With 25-45
questions per group, differences under about 0.05 are within noise.

## 3. Results

### 3.1 Search settings (full index, 110,070 docs, bge-small)

"Known-item avg" is the mean over groups A-D.

| Setting | A hit@5 | B hit@5 | C hit@5 | D hit@5 | Known-item avg hit@5 / hit@20 / MRR | E P@10 |
| --- | --- | --- | --- | --- | --- | --- |
| **Current** (RRF k=60, 1:1) | 0.68 | 0.73 | 0.52 | 1.00 | 0.73 / 0.86 / 0.56 | 0.61 |
| Dense only | 0.00 | 0.82 | 0.36 | 0.80 | 0.50 / 0.64 / 0.41 | **0.69** |
| BM25 only | 0.78 | 0.60 | 0.56 | 0.93 | 0.72 / 0.82 / 0.59 | 0.44 |
| No bge query prefix | 0.70 | 0.73 | 0.40 | 1.00 | 0.71 / 0.86 / 0.56 | 0.60 |
| RRF k=20 | 0.73 | 0.76 | 0.56 | 0.98 | 0.75 / 0.85 / 0.58 | 0.63 |
| RRF k=5 | 0.73 | 0.80 | 0.52 | 0.98 | 0.76 / 0.86 / 0.59 | 0.60 |
| RRF k=120 | 0.63 | 0.71 | 0.52 | 1.00 | 0.71 / 0.85 / 0.56 | 0.61 |
| Weights dense:BM25 = 2:1 | 0.00 | 0.80 | 0.56 | 1.00 | 0.59 / 0.66 / 0.48 | 0.64 |
| Weights dense:BM25 = 1:2 | 0.78 | 0.69 | 0.52 | 0.95 | 0.73 / 0.87 / 0.62 | 0.53 |
| per_ref 1 / 3 / off | | | | | 0.75 / 0.72 / 0.72 (hit@5) | 0.60-0.62 |
| Pool 50 / 1000 | | | | | 0.73 / 0.73 (hit@5) | 0.62 / 0.61 |
| **Current + bill-number routing** | **1.00** | 0.73 | 0.52 | 1.00 | **0.81 / 0.91 / 0.73** | 0.61 |
| RRF k=20 + bill-number routing | 1.00 | 0.76 | 0.56 | 0.98 | 0.82 / 0.90 / 0.74 | 0.63 |

How many documents to pass on (current settings, known-item hit@k):
k=5 0.73, k=10 0.81, **k=20 0.86**, k=30 0.89, k=50 0.94. Recall keeps rising past 20.

What this shows

1. **Hybrid search is the right call.** Dense alone never finds a bill by number (A = 0) and
   BM25 alone misses paraphrases (B hit@20 0.76 vs 1.00 dense). Their fusion is the only setting
   that is good on every group.
2. **Bill-number questions are the weak spot, and the cause is simple.** The same number exists
   in each Congress (H.R. 2420 of the 115th, 116th and 117th), and neither the year nor the
   Congress number is in the document text, so the right one ranks first only 13% of the time.
   Dense search also dilutes the exact match. A small rule (if the question names a bill,
   put that bill first, using a year or "117th" in the question to choose the Congress) moves
   A from 0.68 to 1.00 hit@5 and the known-item average from 0.73 to 0.81 without touching any
   other group. The app now does this (`legmap.rag.route`); the eval harness calls the same function.
3. **RRF k, pool size, per-source cap and the query prefix barely matter.** All changes are
   within ±0.03, i.e. noise at this sample size. RRF k=20 is marginally better on most groups;
   not worth changing alone.
4. **Shifting weight to either side trades one group for another.** 2:1 toward dense wins topical
   precision (E 0.64) but loses bill numbers entirely; 1:2 toward BM25 does the reverse. Equal
   weights stay.
5. **k is a recall/cost trade-off, and 30 is a reasonable step up.** Going from 20 to 30 documents
   finds the answer for 3% more questions (0.86 → 0.89) for about 1,000 more prompt tokens; 50
   reaches 0.94 for about 3,000 more. Longer prompts also give the model more to sift through,
   which this test does not measure.
6. **Lobbying paraphrases (C) are hardest** for every setting (hit@20 ≈ 0.7). Lobbying text is
   mostly lists of bill numbers and program names; when the question names the industry rather
   than the firm, there is little to match. Filtering by firm or issue code in the app helps here.

### 3.2 Embedding models (subset: 25,000 random docs + all relevant ones)

Re-embedding 110k documents per model takes 0.5-2 hours on a CPU, so models were compared on a
subset. Numbers are higher than in 3.1 because there are fewer distractors; compare rows with
each other, not with 3.1.

| Model | Dims | Encode time (s / 1,000 docs, 4 CPU cores) | Dense only: known-item hit@5 | Hybrid: A / B / C / D hit@5 | Hybrid: known-item hit@5 / hit@20 / MRR | Hybrid: E P@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 only (no model) | | | | | 0.83 / 0.95 / 0.73 | 0.37 |
| **bge-small-en-v1.5 (current)** | 384 | 15 | 0.66 | 0.73 / 0.91 / 0.68 / 1.00 | 0.83 / 0.95 / 0.70 | 0.49 |
| all-MiniLM-L6-v2 | 384 | 7 | 0.55 | 0.75 / 0.91 / 0.52 / 0.98 | 0.79 / 0.93 / 0.64 | 0.48 |
| e5-small-v2 | 384 | 16 | 0.69 | 0.70 / 0.93 / **0.88** / 1.00 | **0.88** / 0.96 / 0.71 | 0.50 |
| bge-base-en-v1.5 | 768 | 53 | 0.60 | 0.78 / 0.91 / 0.76 / 0.98 | 0.86 / 0.96 / 0.69 | 0.51 |

(25,394 documents. With RRF k=20 every model gains about 0.02-0.03, same order.)

- **e5-small-v2 is the only clear improvement**, and it comes almost entirely from lobbying
  paraphrases (C: 0.68 → 0.88 hit@5, i.e. 5 more of 25 questions). Same size and speed as
  bge-small. But the deployed app embeds queries with fastembed (ONNX, no torch), whose built-in
  list has bge-small/base and MiniLM but not e5-small-v2: switching needs a custom ONNX export
  plus a 30-minute index rebuild. Worth doing only if lobbying questions turn out to matter most.
- **bge-base is not worth it**: within noise of bge-small, 3.5× slower to embed, and the index
  doubles (768 dims).
- **MiniLM is worse** on lobbying text (C 0.52) despite being twice as fast.
- Topical precision (E) is flat across models (0.48-0.51): the fusion with BM25, not the model,
  decides it.

### 3.3 Index v2 (2017-2024)

Index v2 adds the 118th Congress: 67,300 bills → 68,115 chunks, 81,336 lobbying documents.
The same 172 questions, app settings, raw numbers in `eval/results/fusion_v2.json`
(`fusion.json` stays the v1 record):

| | v1 | v2 |
| --- | --- | --- |
| A. bill number, hit@5, fusion only | 0.675 | 0.425 |
| A. bill number, hit@5, with routing (as shipped) | 1.000 | 1.000 |
| B. bill paraphrase, MRR | 0.632 | 0.666 |
| C. lobbying paraphrase, hit@20 | 0.72 | 0.72 |
| D. firm-year-issue, MRR | 0.875 | 0.860 |
| E. topic, P@10 | 0.609 | 0.568 |
| known-item average, hit@20, with routing | 0.913 | 0.913 |

Without routing, bill-number questions drop because the 118th Congress reuses numbers
(H.R. 2420 exists in 2021 and 2023); routing on the year in the question removes the drop.
The question set has no 2023-2024 questions yet.

## 4. Prompt size: k and graph expansion

Approximate tokens of the prompt sent to Claude (system prompt + sources, 4 characters ≈ 1 token),
over the 172 questions:

| | no expansion | expand 6 bills | expand 12 bills (current) |
| --- | --- | --- | --- |
| k = 10 | 1,100 (p90 2,400) | 1,600 | 1,850 |
| **k = 20 (current)** | 2,030 (p90 4,420) | 2,540 | **3,020 (p90 5,160)** |
| k = 30 | 3,070 | 3,560 | 4,050 |

Graph expansion adds 9 facts per question on average at the current cap (about +1,000 tokens).
Prompts stay around 3,000 tokens, which is small for a single question, so cutting k or the
expansion to save cost would give up recall for little saving; raising k to 30 costs about a third more.

## 5. Knowledge graph checks

| Measure | Value |
| --- | --- |
| Firm–legislator pairs (all years) | 190,929 |
| Share with ≥2 / ≥3 / ≥5 connecting bills | 0.65 / 0.44 / 0.25 |
| Firms with more than 10 linked legislators | 594 of 671 |
| …of which the 10th place is a tie among ≥5 legislators | **88%** (median 13 tied) |
| Firms per bill (lobbied) | median 1, mean 3.7, max 272; 7.8% of bills have more than 8 |
| Correlation of link weight with vector cosine | 0.27 |

The useful finding is the tie. The Graph tab keeps "the strongest 10 legislators" per firm, but
for 88% of firms many legislators share the same weight at the cut-off, so which of them appear
is decided by row order, not by anything meaningful. Breaking ties by the cosine similarity
already stored on the edge (`detail`), then by id, makes the picture deterministic and
favours members whose bill portfolio is closest to the firm's lobbying. A minimum-weight
threshold is not needed for drawing (the top-10 cap already hides weak links), but a weight ≥2
filter would remove a third of the pairs if the edges are ever used for statistics.

The 8-firm cap in RAG expansion only bites on 8% of bills, and the total count is still stated.

## 6. Recommendations

| Change | Effect measured | Status |
| --- | --- | --- |
| Route questions that name a bill straight to that bill (year/Congress picks the version) | Known-item hit@5 0.73 → 0.81, bill numbers 0.68 → 1.00 | **Done**: `rag.route`, used by `rag.search` |
| Tie-break graph neighbours by cosine, then id | Deterministic top-10 for 88% of firms | **Done**: `graph._strongest`, used by `graph.neighborhood` |
| Add "Congress 117 (2021-22)" to bill document text | Same goal as routing, but needs an index rebuild | Optional |
| Switch to e5-small-v2 | Known-item hit@5 0.83 → 0.88 on the subset, all from lobbying questions | Optional; needs a custom fastembed (ONNX) model and an index rebuild |
| Switch to bge-base / MiniLM | no gain / worse | Keep bge-small |
| Raise k from 20 to 30 | Known-item recall 0.86 → 0.89, about +1,000 prompt tokens | Optional |
| RRF k, weights, pool, per_ref, query prefix | within noise | Keep |

## 7. Limits

- Labels were written for this test by the same team (with an AI assistant) that built the
  system; paraphrases may still share words with the target. E uses regex labels.
- Small groups (22-45 questions); treat differences under 0.05 as noise.
- Answer quality (faithfulness, citation accuracy) was not measured; it needs API calls.

## Reproduce

```
pip install -r requirements-rag.txt
python scripts/10_rag_index.py --out .          # or download the prebuilt index
python eval/build_queries.py                    # only if you edit the .tsv question files
python eval/run_experiments.py fusion context graph
python eval/run_experiments.py models           # ~45 min on 4 CPU cores
```
