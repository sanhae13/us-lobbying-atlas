"""Step 2: yearly word embeddings.

Source: Data/wv_bill_{year}.model (gensim Word2Vec, skip-gram, 300d,
window 10, min_count 5) trained on bill texts introduced that year.
Only the input word vectors are kept (training weights syn1neg dropped),
stored as float16. One parquet per year: word, count, vector.
"""
from common import *
from gensim.models import Word2Vec

src, out = args()
for y in YEARS:
    m = Word2Vec.load(str(src / f"Data/wv_bill_{y}.model"))
    words = list(m.wv.index_to_key)
    counts = [m.wv.get_vecattr(w, "count") for w in words]
    df = pd.DataFrame({"word": words, "count": counts})
    p = out / f"data/embeddings/w2v_bill_{y}.parquet"
    write_parquet(df, p, {"vector": m.wv.vectors})
    log(out, "02_embeddings", output=p.relative_to(out), rows=len(df),
        inputs=[f"Data/wv_bill_{y}.model"], params=dict(sg=m.sg, window=m.window,
        min_count=m.min_count, epochs=m.epochs), dtype="float16", size_mb=size_mb(p))
