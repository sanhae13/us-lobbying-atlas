"""Step 17: quarterly word embeddings (24 models, 2017Q1-2022Q4; 2023Q1-2024Q4 are trained by scripts/26_models_118.py).

  python scripts/17_quarterly_w2v.py --src <original folder> --out .

Trained here on the bill texts introduced in each quarter (Data/bill_text.csv
or .zip, `tokenized` column), with the settings of the yearly models:
gensim Word2Vec, skip-gram, 300d, window 10, min_count 5, 5 epochs,
negative 5, sample 1e-3, seed 42. A quarter has 663-3,300 bills, so rare words
are unstable; only words seen at least KEEP_MIN times are written out.

Writes data/embeddings/quarterly/w2v_bill_{year}q{quarter}.parquet: word, count, vector (float16).
"""
import ast
import os

from common import *
from gensim.models import Word2Vec

KEEP_MIN = 30

src, out = args()
bt = pd.read_csv(csv_or_zip(src / "Data/bill_text.csv"), usecols=["year", "quarter", "tokenized"])
(out / "data/embeddings/quarterly").mkdir(parents=True, exist_ok=True)
for (y, q), g in bt.groupby(["year", "quarter"]):
    if y not in YEARS:
        continue
    t0 = time.time()
    sents = [s for tok in g.tokenized for s in ast.literal_eval(tok)]
    m = Word2Vec(sents, vector_size=DIM, window=10, min_count=5, sg=1, epochs=5, negative=5,
                 sample=1e-3, seed=42, workers=max(1, (os.cpu_count() or 2) - 2))
    words = [w for w in m.wv.index_to_key if m.wv.get_vecattr(w, "count") >= KEEP_MIN]
    df = pd.DataFrame({"word": words, "count": [m.wv.get_vecattr(w, "count") for w in words]})
    p = out / f"data/embeddings/quarterly/w2v_bill_{y}q{q}.parquet"
    write_parquet(df, p, {"vector": m.wv[words]})
    log(out, "17_quarterly_w2v", output=p.relative_to(out), rows=len(df), bills=len(g), sentences=len(sents),
        vocab=len(m.wv), params=dict(sg=1, window=10, min_count=5, epochs=5, seed=42, keep_min=KEEP_MIN),
        seconds=round(time.time() - t0), size_mb=size_mb(p))
    print(y, q, len(g), "bills", len(df), "words", round(time.time() - t0), "s", flush=True)
