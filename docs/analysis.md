# Analyses, 2017-2024

Four descriptive analyses on the atlas data. The numbers come from `src/legmap/analysis.py`;
the same tables and charts are in the app's **Analysis** tab and in `notebooks/01-04`
(rebuilt with `python scripts/19_notebooks.py`).

Cosine similarity here measures how close two texts are in a word-vector space. It is not
evidence that a firm and a legislator met, coordinated or influenced each other.

## 1. How the context of event words changes

Each year has its own Word2Vec space, and so does each quarter (32 models trained here by
`scripts/17_quarterly_w2v.py` with the yearly settings). Separately trained spaces have
unrelated axes: the 5,000 most frequent shared words have a mean cosine of about 0.05 between
a year and 2022 before alignment. `scripts/18_align.py` rotates every space onto the 2022 space
with orthogonal Procrustes; after rotation the same anchors have a mean cosine of about 0.62
(yearly) and 0.58-0.72 (quarterly). Rotation does not change any similarity inside a period.

Six words tied to specific events (counts are uses in that year's bill texts):

| Word | Event | Years present | What changes |
| --- | --- | --- | --- |
| semiconductor | CHIPS for America Act (2020), CHIPS and Science Act (2022) | 2019-2022 | 2019: 9 uses, tariff-schedule neighbors. 2020: *reshoring, microelectronic, chips*. 2022: *polysilicon, huawei, node* |
| huawei | Bans on Huawei/ZTE equipment (FY2019 NDAA sec. 889) | 2018-2022 | Always next to *zte*; 2018 with *fbi*, 2020 with *hypersonics, microprocessing*, 2021 with *hikvision* (other Chinese firms under sanctions) |
| fentanyl | Fentanyl analogue scheduling, SUPPORT Act (2018) | all | 2017 *heroin, overdoses*; 2018-2021 *analogues, precursor*; 2022 *counterfeit, precursors* |
| tariff | Section 232/301 tariffs, USMCA | all | Mostly tariff-schedule language (*harmonized, subheading*); 2018 adds *nontariff, photovoltaic*, 2019 *usmca, antidumping* |
| ukraine | Crimea (2014) to the 2022 invasion | all | 2017-2019 *minsk, crimea, separatists*; 2022 *invasion, unprovoked*, with uses rising from 214 to 1,588 |
| pandemic | COVID-19 | all | 2017-2019 *influenza, ebola, countermeasures*; 2020 *covid, coronavirus*. Cosine with the previous year drops to 0.38 in 2020, the lowest of the six |

The quarterly spaces locate the change in time (for example *pandemic* first sits next to
*covid* in 2020 Q1, and *ukraine* next to *invasion* in 2022 Q1). Each quarter has only
663-3,601 bills and keeps words used 30+ times, so huawei and semiconductor are mostly
absent and neighbors of rare words are noisy.

## 2. Text proximity by industry

`ave_cosim` is a firm-year's mean cosine between its lobbying text and the bills of every
legislator linked to it (the legislator sponsored or cosponsored a bill the firm named).
Averaged over 2017-2022, retail (0.83), food manufacturing (0.82) and real estate (0.81) are
highest, fabricated metal (0.72) and construction (0.76) lowest. The yearly mean falls
from 0.80 in 2017 to 0.78 in 2021-2022, and is 0.77 and 0.78 in 2023 and 2024. One possible reason (not tested): firms named more omnibus bills (CARES Act,
appropriations, Inflation Reduction Act) whose sponsors' bills cover many topics.

## 3. What the sample firms lobbied on

Counts of sample firms (about 1,150 mostly listed companies, not all LDA clients) per issue code:

- 2017 to 2018: trade (+34 firms) and tariffs (+20) rise, tax falls (-35) after the 2017 tax law.
- 2019 to 2020: budget/appropriations (+57), health (+52), disaster/emergencies (+40), manufacturing (+31) and small business (+26) rise with COVID relief.
- 2021 to 2022: financial institutions (+16) and energy/nuclear (+15) rise; disaster/emergencies (-12) falls.
- 2023 to 2024: health (-26), energy/nuclear (-11) and telecommunications (-10) fall; foreign relations (+7) rises.

Most-named bills: the 2017 tax law (H.R. 1, 209 firms), CARES Act (H.R. 748, 234 firms in 2020),
and H.R. 5376 (245 firms in 2021 and 242 in 2022). H.R. 5376 was Build Back Better in 2021 and
became the Inflation Reduction Act in 2022; the table shows its latest title. In 2023 the most-named
bills were the FY2024 defense authorization (H.R. 2670, 99 firms; S. 2226, 86), and in 2024 the Tax
Relief for American Families and Workers Act (H.R. 7024, 108 firms).

## 4. Party of the linked legislators

Mean cosine of links to Democratic and Republican legislators differs by at most 0.013 in any
year (Republicans slightly lower in 2017-2018, 2020 and 2023-2024, slightly higher in 2019 and 2021-2022). Link counts
follow which party sponsors the bills firms name, so they move with the majority: in 2017
Republicans held 65% of links, in 2021 Democrats held 74%, and in 2023-2024 (Republican House,
Democratic Senate) the split is about even (49% Republican). Across the 2,505 firm-years of
2017-2022 the correlation between the Republican share of a firm's linked legislators and its
`ave_cosim` is 0.12 (0.14 across all 3,331 firm-years of 2017-2024). On this measure firms' lobbying texts are not closer to one party.

## 5. 2023-2024 and a correction to the 2025 legislator vectors

**New years.** 2023-2024 (118th Congress) use the same steps: bill texts tokenized with the 2025
rules (`scripts/23`; for 2022 the result equals the 2025 tokens for 5,236 of 5,238 bills), yearly
and quarterly Word2Vec with the same settings, rotated onto the 2022 space. After rotation the
anchor words have a mean cosine of 0.67 (2023) and 0.65 (2024) with 2022, against 0.61-0.63 for
2017-2021, and 0.60-0.65 for the eight new quarters. Only the existing 1,156 sample firms are
followed (860 filed in 2023-2024); no firms were added.

**Correction.** The 2025 code built a legislator's vector from the bills they sponsored or
cosponsored, but it looked each bill's tokens up by number without the Congress
(`bill_text.bill == "HR123"`, first row). That returns the earliest bill with that number, so from
2019 on most lookups returned a 115th- or 116th-Congress bill that happened to share the number.
This repository rebuilds 2017-2022 with the Congress-aware lookup (`scripts/28`). The same code
with the old lookup reproduces the published 2025 vectors in every year, and 2017-2018, where
numbers do not repeat, are unchanged.

| Year | lookups that hit another Congress's bill | legislator vectors, cosine old vs new (median / min) | firm-legislator cosine, correlation old vs new | mean `ave_cosim` old → new | `ave_cosim` correlation (Pearson / Spearman) | firm-years whose rank moves > 10 / > 20 percentiles |
| --- | --- | --- | --- | --- | --- | --- |
| 2017 | 0% | 1.000 / 0.985 | 1.000 | 0.803 → 0.803 | 1.000 / 1.000 | 0 / 0 of 366 |
| 2018 | 0% | 1.000 / 0.969 | 1.000 | 0.792 → 0.792 | 1.000 / 1.000 | 0 / 0 of 373 |
| 2019 | 99% | 0.993 / 0.899 | 0.969 | 0.789 → 0.784 | 0.991 / 0.986 | 16 / 0 of 360 |
| 2020 | 56% | 0.995 / 0.893 | 0.981 | 0.790 → 0.791 | 0.998 / 0.998 | 1 / 0 of 459 |
| 2021 | 100% | 0.992 / 0.871 | 0.976 | 0.778 → 0.778 | 0.994 / 0.991 | 8 / 0 of 468 |
| 2022 | 90% | 0.986 / 0.766 | 0.943 | 0.786 → 0.781 | 0.989 / 0.984 | 22 / 4 of 479 |

Firm-year averages barely move, because a legislator's bills and the bills with the same numbers
in other Congresses cover similar topics on average. Single firm-legislator cosines move more
(mean absolute change 0.008-0.015 in 2019-2022). Three statements above changed with the
correction: the party direction in 2019, the party-share correlation (0.09 → 0.12) and the
lowest industry after fabricated metal (health services → construction).
