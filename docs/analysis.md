# Analyses, 2017-2022

Four descriptive analyses on the atlas data. The numbers come from `src/legmap/analysis.py`;
the same tables and charts are in the app's **Analysis** tab and in `notebooks/01-04`
(rebuilt with `python scripts/19_notebooks.py`).

Cosine similarity here measures how close two texts are in a word-vector space. It is not
evidence that a firm and a legislator met, coordinated or influenced each other.

## 1. How the context of event words changes

Each year has its own Word2Vec space, and so does each quarter (24 models trained here by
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
663-3,300 bills and keeps words used 30+ times, so huawei and semiconductor are mostly
absent and neighbors of rare words are noisy.

## 2. Text proximity by industry

`ave_cosim` is a firm-year's mean cosine between its lobbying text and the bills of every
legislator linked to it (the legislator sponsored or cosponsored a bill the firm named).
Averaged over 2017-2022, retail (0.83), food manufacturing (0.83) and real estate (0.81) are
highest, fabricated metal (0.72) and health services (0.76) lowest. The yearly mean falls
from 0.81 in 2017 to 0.78 in 2021-2022. One possible reason (not tested): firms named more omnibus bills (CARES Act,
appropriations, Inflation Reduction Act) whose sponsors' bills cover many topics.

## 3. What the sample firms lobbied on

Counts of sample firms (about 1,150 mostly listed companies, not all LDA clients) per issue code:

- 2017 to 2018: trade (+34 firms) and tariffs (+20) rise, tax falls (-35) after the 2017 tax law.
- 2019 to 2020: budget/appropriations (+57), health (+52), disaster/emergencies (+40), manufacturing (+31) and small business (+26) rise with COVID relief.
- 2021 to 2022: financial institutions (+16) and energy/nuclear (+15) rise; disaster/emergencies (-12) falls.

Most-named bills: the 2017 tax law (H.R. 1, 209 firms), CARES Act (H.R. 748, 234 firms in 2020),
and H.R. 5376 (245 firms in 2021 and 242 in 2022). H.R. 5376 was Build Back Better in 2021 and
became the Inflation Reduction Act in 2022; the table shows its latest title.

## 4. Party of the linked legislators

Mean cosine of links to Democratic and Republican legislators differs by at most 0.013 in any
year (Republicans slightly lower in 2017-2020, slightly higher in 2021-2022). Link counts
follow which party sponsors the bills firms name, so they move with the majority: in 2017
Republicans held 65% of links, in 2021 Democrats held 74%. Across 2,505 firm-years the
correlation between the Republican share of a firm's linked legislators and its `ave_cosim`
is 0.09. On this measure firms' lobbying texts are not closer to one party.
