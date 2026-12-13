"""Helpers for the LDA.gov re-collection: bill numbers in lobbying text, firm names.

Bill numbers. Lobbying descriptions name bills in free text ("H.R. 3266",
"HR 1644; S 682", "S.J.Res. 10"). extract_bills() turns those into bill ids
like "hr3266-115", using the Congress in session in the filing year
(2017-18 -> 115th, 2019-20 -> 116th, 2021-22 -> 117th, 2023-24 -> 118th). A number written
for an earlier Congress is assigned to the current one, so callers should
keep only ids that exist in the bill list.

Firm names. norm_name() reduces a client name to a key for grouping LDA
client records of the same company: upper case, punctuation removed, legal
suffixes and "(formerly ...)" / "on behalf of ..." parts dropped.
"""
from __future__ import annotations

import re
import unicodedata

_TYPES = [  # longest first, so "H.Con.Res." is not read as "H."
    ("hconres", r"H\.?\s?Con\.?\s?Res"), ("sconres", r"S\.?\s?Con\.?\s?Res"),
    ("hjres", r"H\.?\s?J\.?\s?Res"), ("sjres", r"S\.?\s?J\.?\s?Res"),
    ("hres", r"H\.?\s?Res"), ("sres", r"S\.?\s?Res"),
    ("hr", r"H\.?\s?R"), ("s", r"S"),
]
_BILL = re.compile(
    r"(?<![A-Za-z0-9.])(?:" + "|".join(f"(?P<{k}>{p})" for k, p in _TYPES) + r")\.?\s{0,2}(?P<num>\d{1,5})(?![\d,]*\d)",
)
_NOT_S = re.compile(r"(?:Sec(?:tion)?|Title|Part|Schedule|Form|Rule|U\.?S\.?C?|Stat|Pub|P\.?L)\.?\s*$", re.I)


def congress_of(year: int) -> int:
    return (year - 1789) // 2 + 1


def extract_bills(text: str, year: int) -> list[str]:
    """Bill ids mentioned in text, in order of first mention, without duplicates."""
    if not text:
        return []
    cong = congress_of(year)
    out = []
    for m in _BILL.finditer(text):
        kind = next(k for k, _ in _TYPES if m.group(k))
        raw = m.group(kind)
        if kind == "s":
            # bare "S 5" only when written in capitals and not part of "Sec. 5", "U.S.C. 5" etc.
            if raw != "S" or _NOT_S.search(text[max(0, m.start() - 12):m.start()]):
                continue
        elif not raw[0].isupper():
            continue
        num = int(m.group("num"))
        if num == 0:
            continue
        bid = f"{kind}{num}-{cong}"
        if bid not in out:
            out.append(bid)
    return out


_SUFFIX = re.compile(
    r"\b(INCORPORATED|INC|CORPORATION|CORP|COMPANY|CO|LLC|L L C|LP|LLP|LTD|LIMITED|PLC|NA|N A|SA|AG|NV|SE|"
    r"HOLDINGS?|GROUP|THE|AND AFFILIATES|AND ITS AFFILIATES|AND SUBSIDIARIES|AFFILIATES)\b")
_PAREN = re.compile(r"\(.*?\)|\[.*?\]")
_TAIL = re.compile(r"\b(F K A|FKA|FORMERLY|D B A|DBA|AS SUCCESSOR TO)\b.*$")
_OBO = re.compile(r"\b(?:ON BEHALF OF|O ?B ?O)\b\s*(.+?)\)?\s*$", re.I)


def client_of(name: str) -> str:
    """The actual client in "FIRM X (ON BEHALF OF CLIENT Y)" style names, else the name."""
    m = _OBO.search(name or "")
    return m.group(1) if m else (name or "")


def norm_name(name: str) -> str:
    s = client_of(name).upper().replace("&AMP;", "&").replace("&", " AND ")
    s = _PAREN.sub(" ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = _TAIL.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    prev = None
    while prev != s:  # strip suffixes repeatedly: "FOO HOLDINGS INC" -> "FOO"
        prev = s
        s = re.sub(r"\s+", " ", _SUFFIX.sub(" ", s)).strip()
    return s or re.sub(r"[^A-Z0-9]", "", (name or "").upper())


# ---- tokens for firm vectors: the preprocessing used for the bill vectors (gensim
# simple_preprocess: letters only, 2-15 characters, accents removed) minus English
# stopwords (NLTK list) and a few words every lobbying report repeats.
NLTK_STOP = frozenset("""i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself
yourselves he him his himself she she's her hers herself it it's its itself they them their theirs themselves what
which who whom this that that'll these those am is are was were be been being have has had having do does did doing a
an the and but if or because as until while of at by for with about against between into through during before after
above below to from up down in out on off over under again further then once here there when where why how all any
both each few more most other some such no nor not only own same so than too very s t can will just don don't should
should've now d ll m o re ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't haven
haven't isn isn't ma mightn mightn't mustn mustn't needn needn't shan shan't shouldn shouldn't wasn wasn't weren
weren't won won't wouldn wouldn't""".split())
EXTRA_STOP = frozenset({"issues", "issue", "act", "related", "relating", "title"})


_WORD = re.compile(r"((?:(?!\d)\w)+)", re.UNICODE)


def tokens(text: str) -> list[str]:
    """Same output as gensim simple_preprocess(text, deacc=True, min_len=2, max_len=15), minus stopwords."""
    t = unicodedata.normalize("NFD", (text or "").lower())
    t = unicodedata.normalize("NFC", "".join(c for c in t if unicodedata.category(c) != "Mn"))
    return [w for w in _WORD.findall(t) if 2 <= len(w) <= 15 and not w.startswith("_")
            and w not in NLTK_STOP and w not in EXTRA_STOP]



def resolve_congress(bill_id: str, text: str, bills: dict) -> str | None:
    """Pick the Congress a mentioned bill number belongs to.

    extract_bills() assumes the Congress of the filing year. Reports filed early in
    a Congress sometimes still name a bill of the previous one (e.g. the CARES Act,
    S. 3548 of the 116th, in 2021 reports). The previous Congress is chosen only when
    the text spells out that bill's title and not the title of the filing-year bill
    with the same number. bills maps bill_id -> lowercased title. Returns None when
    neither candidate is in bills.
    """
    head, cong = bill_id.rsplit("-", 1)
    prev = f"{head}-{int(cong) - 1}"
    low = (text or "").lower()
    if prev in bills and len(bills[prev]) >= 12 and bills[prev] in low:
        if bill_id not in bills or bills[bill_id] not in low:
            return prev
    return bill_id if bill_id in bills else None
