"""Step 5: bill vectors.

Bill vector = mean of the word vectors (that year's model) over the bill's
preprocessed tokens - the same rule used for firm and legislator vectors.
Source tokens come from Data/bill_text.csv (or its .zip); raw text and
token lists are not written out.
"""
import ast

from common import *
from gensim.models import Word2Vec

src, out = args()
bt = pd.read_csv(csv_or_zip(src / "Data/bill_text.csv"), usecols=["year", "quarter", "bill", "tokenized"])
models = {y: Word2Vec.load(str(src / f"Data/wv_bill_{y}.model")).wv for y in YEARS}

ids, years, ntok, vecs = [], [], [], []
for y, q, bill, tok in bt.itertuples(index=False):
    sents = ast.literal_eval(tok)
    wv = models[y]
    words = [w for s in sents for w in s if w in wv.key_to_index]
    if not words:
        continue
    ids.append(f"{bill.lower()}-{(y - 1787) // 2}")
    years.append(y)
    ntok.append(len(words))
    vecs.append(wv[words].mean(0))

df = pd.DataFrame({"bill_id": ids, "year": years, "n_tokens": ntok})
dup = df.duplicated("bill_id", keep="first")
df, V = df[~dup], np.stack(vecs)[~dup.values]
p = out / "data/vectors/bill.parquet"
write_parquet(df, p, {"vector": V})
log(out, "05_bill_vectors", output=p.relative_to(out), rows=len(df), source_rows=len(bt),
    dropped_duplicates=int(dup.sum()), inputs=["Data/bill_text.csv (zip)", "Data/wv_bill_{year}.model"],
    dropped_columns=["text", "tokenized"], size_mb=size_mb(p))
