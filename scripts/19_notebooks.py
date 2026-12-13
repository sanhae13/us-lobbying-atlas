"""Step 19: build and run the four analysis notebooks (notebooks/0*.ipynb).

  pip install -r requirements-dev.txt
  python scripts/19_notebooks.py

The notebooks only call legmap.analysis / legmap.align, so the Analysis tab and
the notebooks show the same numbers. Figures are matplotlib PNGs so GitHub can
render them. docs/analysis.md summarises the results.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import matplotlib.pyplot as plt
import pandas as pd
from legmap import align, analysis, load
pd.set_option("display.max_colwidth", 90)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})"""

NOTE = ("Descriptive analysis. Cosine similarity measures how close two texts are in a word-vector space; "
        "it is not evidence of contact or influence between a firm and a legislator.")

NOTEBOOKS = {
    "01_word_shift.ipynb": [
        ("md", "# 1. How the context of event words changes, 2017-2024\n\n"
               "Each year and each quarter has its own Word2Vec space trained on that period's bill texts. "
               "`scripts/18_align.py` rotates every space onto the 2022 space (orthogonal Procrustes on the "
               "5,000 most frequent shared words), so a word's vector can be compared across periods. "
               "`cos_prev` is the cosine with the previous period, `cos_first` with the first period the word "
               "appears in. A drop means bills started using the word in a different context.\n\n" + NOTE),
        ("code", SETUP),
        ("code", "for w in analysis.WORDS:\n    print(w, '-', analysis.WORD_NOTES[w])"),
        ("code", "fig, ax = plt.subplots(figsize=(8, 4))\n"
                 "for w in analysis.WORDS:\n"
                 "    t = analysis.word_shift(w)\n"
                 "    ax.plot(t.period, t.cos_prev, marker='o', label=w)\n"
                 "ax.set_ylabel('cosine with previous year (aligned)'); ax.set_ylim(0, 1); ax.legend(ncol=3)\n"
                 "plt.show()"),
        ("md", "Nearest words per year (in that year's own space):"),
        ("code", "for w in analysis.WORDS:\n    print('\\n##', w)\n"
                 "    display(analysis.word_shift(w)[['period', 'count', 'cos_prev', 'neighbors']].round(2))"),
        ("md", "Quarterly spaces show when the change happened. They are trained on 663-3,601 bills each and "
               "keep only words used 30+ times in the quarter, so rare words (huawei, semiconductor) are mostly "
               "missing there."),
        ("code", "for w in ['pandemic', 'ukraine']:\n    t = analysis.word_shift(w, quarterly=True, k=6)\n"
                 "    print('\\n##', w)\n    display(t[t['count'] > 0].round(2))"),
    ],
    "02_proximity_by_industry.ipynb": [
        ("md", "# 2. Text proximity between firms and their linked legislators, by industry\n\n"
               "A firm and a legislator are linked in a year when the firm's LDA report names a bill the "
               "legislator sponsored or cosponsored. `ave_cosim` is the firm-year mean cosine between the "
               "firm vector (its lobbying text) and the vectors of its linked legislators (their sponsored bills); "
               "`wave_cosim` weights each link by the number of bills behind it. Industries are SEC SIC groups.\n\n"
               + NOTE),
        ("code", SETUP),
        ("code", "ind = analysis.proximity_by_industry()\n"
                 "piv = ind.pivot_table(index='industry', columns='year', values='ave_cosim')\n"
                 "piv = piv.loc[piv.mean(axis=1).sort_values().index]\n"
                 "fig, ax = plt.subplots(figsize=(8, 7))\n"
                 "im = ax.imshow(piv, aspect='auto', cmap='Blues')\n"
                 "ax.set_yticks(range(len(piv)), piv.index); ax.set_xticks(range(piv.shape[1]), piv.columns)\n"
                 "fig.colorbar(im, label='mean cosine'); plt.show()"),
        ("code", "display(piv.round(3))"),
        ("code", "display(ind.groupby('year')[['ave_cosim', 'wave_cosim', 'legislators_median']].mean().round(3))"),
    ],
    "03_issue_shift.ipynb": [
        ("md", "# 3. What the sample firms lobbied on\n\nCounts of sample firms reporting each LDA issue code, "
               "and the bills named by the most firms each year. The sample is about 1,150 mostly large listed "
               "companies, not all lobbying clients."),
        ("code", SETUP),
        ("code", "for y0, y1 in [(2017, 2018), (2019, 2020), (2021, 2022), (2023, 2024)]:\n"
                 "    print(f'\\n## {y0} -> {y1}')\n    display(analysis.issue_change(y0, y1, n=6))"),
        ("code", "for y in load.YEARS:\n    print('\\n##', y)\n"
                 "    display(analysis.top_bills(y, 5)[['bill_id', 'firms', 'mentions', 'title']])"),
        ("code", "iss = analysis.issue_shift()\n"
                 "top = iss.groupby('issue_code').firms.sum().nlargest(8).index\n"
                 "p = iss[iss.issue_code.isin(top)].pivot_table(index='year', columns='issue', values='firms')\n"
                 "p.plot(figsize=(8, 4), marker='o').legend(fontsize=7, ncol=2); plt.ylabel('firms'); plt.show()"),
    ],
    "04_party.ipynb": [
        ("md", "# 4. Party of the linked legislators\n\nMean cosine of firm-legislator links by the legislator's "
               "party, and whether firms whose linked legislators are mostly Republican (or Democratic) have "
               "closer texts. Link counts follow which party sponsors the bills firms name, so they move with "
               "the House and Senate majority (Republican 2017-2018, split 2019-2020, Democratic 2021-2022, split 2023-2024).\n\n"
               + NOTE),
        ("code", SETUP),
        ("code", "par = analysis.proximity_by_party()\ndisplay(par)"),
        ("code", "fig, ax = plt.subplots(figsize=(7, 3.5))\n"
                 "for p, c in [('Democrat', '#3b6fb6'), ('Republican', '#c0392b')]:\n"
                 "    d = par[par.party == p]\n    ax.plot(d.year, d.mean_cos, marker='o', color=c, label=p)\n"
                 "ax.set_ylabel('mean cosine'); ax.legend(); plt.show()"),
        ("code", "share = analysis.party_share_vs_proximity()\n"
                 "print('correlation, Republican share vs ave_cosim:', "
                 "round(analysis.correlation(share, 'republican_share', 'ave_cosim'), 3), 'n =', len(share))\n"
                 "fig, ax = plt.subplots(figsize=(6, 4))\n"
                 "ax.scatter(share.republican_share, share.ave_cosim, s=6, alpha=.3)\n"
                 "ax.set_xlabel('Republican share of linked legislators'); ax.set_ylabel('ave_cosim'); plt.show()"),
    ],
}


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbformat.v4.new_notebook()
        nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                    for kind, src in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(out)}}).execute()
        for c in nb.cells:
            c.metadata.pop("execution", None)
        nbformat.write(nb, out / name)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    sys.exit(main())
