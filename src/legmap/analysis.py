"""Tables behind the four analyses (Analysis tab, notebooks/ and docs/analysis.md).

1. word_shift        how the neighbors of a word move across years or quarters (legmap.align)
2. proximity_by_industry   firm-legislator text proximity by SEC industry and year
3. issue_shift / top_bills  which issues and bills the sample firms lobbied on, by year
4. proximity_by_party       proximity of firms to Democratic vs Republican legislators linked to them

Everything here is descriptive. Proximity is the cosine between a firm's lobbying
text and the bills a legislator sponsored or cosponsored; it is not evidence of contact or influence.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from legmap import align, load
from legmap.issue_map import PARTY, industry

WORDS = ("semiconductor", "huawei", "fentanyl", "tariff", "ukraine", "pandemic")
WORD_NOTES = {
    "semiconductor": "Economy: CHIPS for America Act (2020) and CHIPS and Science Act (2022)",
    "huawei": "Security: bans on Huawei/ZTE equipment (FY2019 NDAA sec. 889, Secure Networks Act)",
    "fentanyl": "Society: fentanyl analogue scheduling and the opioid crisis (SUPPORT Act 2018)",
    "tariff": "Economy: 2018-2019 Section 232/301 tariffs and the trade war",
    "ukraine": "Security: from Crimea (2014) to the 2022 invasion",
    "pandemic": "Society: COVID-19 from 2020",
}


def word_shift(word: str, quarterly: bool = False, k: int = 8) -> pd.DataFrame:
    return align.trajectory(word, quarterly=quarterly, k=k)


@lru_cache(maxsize=1)
def _firms() -> pd.DataFrame:
    f = load.firms()
    return f.assign(industry=[industry(s) for s in f.sic])


def proximity_by_industry(min_firms: int = 5) -> pd.DataFrame:
    """Per industry and year: firms, median linked legislators, mean ave_cosim and wave_cosim."""
    c = load.connectedness().merge(_firms()[["firm_id", "industry"]], on="firm_id")
    g = (c.groupby(["industry", "year"])
         .agg(firms=("firm_id", "nunique"), legislators_median=("n_legislators", "median"),
              ave_cosim=("ave_cosim", "mean"), wave_cosim=("wave_cosim", "mean"))
         .reset_index())
    return g[g.firms >= min_firms].round(4)


def issue_shift() -> pd.DataFrame:
    """Per issue code and year: firms lobbying on it and reports filed (de-duplicated texts)."""
    li = load.lobbying_issues()
    g = (li.groupby(["issue_code", "year"])
         .agg(firms=("firm_id", "nunique"), reports=("n_reports", "sum")).reset_index())
    codes = load.issue_codes().set_index("code").description
    g["issue"] = g.issue_code.map(codes).fillna(g.issue_code)
    return g


def issue_change(y0: int = 2019, y1: int = 2020, n: int = 10) -> pd.DataFrame:
    """Issues whose number of lobbying firms changed most between two years."""
    p = issue_shift().pivot_table(index=["issue_code", "issue"], columns="year", values="firms", fill_value=0)
    d = (p[y1] - p[y0]).rename("change")
    out = pd.concat([p[[y0, y1]], d], axis=1).reset_index()
    return pd.concat([out.nlargest(n, "change"), out.nsmallest(n, "change")]).drop_duplicates("issue_code")


def top_bills(year: int, n: int = 10) -> pd.DataFrame:
    """Bills named by the most sample firms in a year."""
    fb = load.edges("firm_bill")
    g = (fb[fb.year == year].groupby("bill_id")
         .agg(firms=("firm_id", "nunique"), mentions=("n_mentions", "sum")).reset_index()
         .nlargest(n, ["firms", "mentions"]))
    b = load.bills().set_index("bill_id")
    g["title"] = b.title.reindex(g.bill_id).to_numpy()
    g["policy_area"] = b.policy_area.reindex(g.bill_id).str.capitalize().to_numpy()
    return g


@lru_cache(maxsize=1)
def _party() -> pd.Series:
    leg = pd.concat([load.legislators(), pd.read_csv(load.data_dir() / "meta" / "legislators_other.csv")])
    return leg.drop_duplicates("bioguide_id", keep="first").set_index("bioguide_id").party


def proximity_by_party() -> pd.DataFrame:
    """Per year and legislator party: links, mean cosine, and mean cosine weighted by linking bills."""
    e = pd.read_parquet(load.data_dir() / "analysis" / "firm_legislator_cosine.parquet")
    e = e.dropna(subset=["cos_sim"])
    e["party"] = e.bioguide_id.map(_party()).map(PARTY).fillna("Other")
    e["w"] = e.cos_sim * e.n_bills
    g = (e.groupby(["year", "party"])
         .agg(links=("cos_sim", "size"), firms=("firm_id", "nunique"), mean_cos=("cos_sim", "mean"),
              w=("w", "sum"), n=("n_bills", "sum"))
         .reset_index())
    g["weighted_cos"] = g.w / g.n
    return g.drop(columns=["w", "n"]).round(4)


def party_share_vs_proximity() -> pd.DataFrame:
    """Per firm-year: share of linked legislators who are Republican, and ave_cosim."""
    e = pd.read_parquet(load.data_dir() / "analysis" / "firm_legislator_cosine.parquet")
    e["rep"] = e.bioguide_id.map(_party()).eq("R")
    s = e.groupby(["firm_id", "year"]).rep.mean().rename("republican_share").reset_index()
    c = load.connectedness().merge(s, on=["firm_id", "year"])
    c = c.merge(_firms()[["firm_id", "name", "industry"]], on="firm_id")
    return c[["firm_id", "name", "industry", "year", "n_legislators", "republican_share", "ave_cosim"]]


def correlation(df: pd.DataFrame, a: str, b: str) -> float:
    x = df[[a, b]].dropna()
    return float(np.corrcoef(x[a], x[b])[0, 1]) if len(x) > 2 else float("nan")
