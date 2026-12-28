# US Lobbying Atlas (2017–2024)

**[아틀라스 열기](https://lobby-atlas.xsellem.com/)** · [English](README.md)

어떤 기업의 로비는 어떤 정책 이슈에 가까울까요? 그 기업이 로비한 법안을 같이 다루는 의원은 누구일까요? 이 아틀라스는 **미국 법안, 로비 기업, 의원을 연도별 지도 하나에 함께 놓고**(2017–2024년, 115–118대 의회) 지식 그래프로 연결해, 수천 건의 공시를 읽지 않고도 이런 질문을 둘러볼 수 있게 만든 것입니다.

모두 공개 자료로 만들었습니다. 법안 원문과 법안 정보는 govinfo, 로비 공시는 LDA.gov, 의원 명단은 의회 자료, 산업 코드는 SEC EDGAR에서 가져왔습니다. 화면은 영어입니다.

## 무엇을 하나요

### 이슈 맵: 한 기업의 로비가 그해 법안들 사이 어디에 있는지

![2020년 이슈 맵, 정책분야별 색, Boeing과 가까운 항목을 확대](docs/screenshots/issue_map.jpg)

점 하나하나가 법안, 기업, 의원이며 텍스트에 쓰인 단어를 기준으로 배치됩니다. 같은 주제의 법안끼리 모입니다(위 그림에서 국제 문제는 보라, 국방은 주황). 기업·의원·법안 하나를 고르면 지도에 가장 가까운 항목을 표시하고, 가까운 법안·기업·의원 목록을 보여줍니다. 2020년 Boeing의 로비 텍스트는 국방수권법과 인도·태평양 안보 법안 옆에 있고, 가장 가까운 기업은 Textron, Lockheed Martin, Huntington Ingalls입니다.

### Links(지식 그래프): 누가 어떤 법안을 통해 누구와 연결되는지

![Lockheed Martin에서 두 단계까지 펼친 연결: 로비한 법안, 이슈 코드, 연결된 의원](docs/screenshots/graph.jpg)

기업·의원·법안·이슈 코드·정책분야 하나를 중심에 놓고 연결을 봅니다. 기업이 로비한 법안, 보고한 이슈 코드, 그 법안을 발의한 의원, 의원이 발의한 법안이 이어집니다. 한 단계나 두 단계까지 펼치고, 연도와 연결 종류로 거르고, 노드를 클릭해 중심을 옮기고, 두 기업이나 의원 사이의 가장 짧은 연결 경로를 찾을 수 있습니다.

### 다른 화면

| 화면 | 할 수 있는 것 |
| --- | --- |
| **Words** | 연도나 분기별로 한 단어와 가장 가까운 단어 보기. 예: *pandemic*의 이웃이 *influenza, ebola*에서 2020년 *covid*로 바뀜 |
| **Ask** | 영어로 질문하면 법안 요약, 로비 설명문, 그래프 연결에서 자료를 찾아 번호 붙은 출처와 함께 답함. API 키가 없으면 찾은 자료만 보여줌 |
| **Analysis** | 짧은 분석 네 가지: 사건 관련 단어의 맥락 변화, 산업별 텍스트 근접도, 연도별 로비 이슈, 연결된 의원의 정당([요약](docs/analysis.md)) |
| **About** | 데이터 규모, 연결을 만든 방법, Ask 검색이 맞는 출처를 얼마나 잘 찾는지 |

## 무엇을 알아볼 수 있나요

- **기업이 언제 무엇을 로비했는지.** 예: 2020년 CARES Act(표본 기업 234곳이 언급), 2022년 인플레이션 감축법에 몰린 기업들.
- **기업이 로비한 법안을 같이 다루는 의원**, 그리고 그 의원의 법안 텍스트가 기업의 로비 텍스트와 얼마나 가까운지.
- **비슷하게 로비하는 기업.** 지도에서 가까운 기업은 같은 이슈를 다루며, 같은 산업인 경우가 많습니다.
- **사건에 따라 의회 언어가 바뀌는 모습.** *ukraine*은 2022년 *crimea, minsk*에서 *invasion, unprovoked*로, *semiconductor*는 2020년 *reshoring, chips* 쪽으로 이동합니다.
- **해마다 로비 이슈가 어디로 옮겨갔는지.** 2018년 무역·관세, 2020년 예산·보건·재난 지원.

> **연결의 의미에 대한 주의.** 연결이나 높은 유사도는 기업과 의원 사이의 접촉, 협력, 영향력을 보여주지 않습니다. 두 텍스트가 같은 법안과 단어를 다룬다는 뜻입니다. 기업 1,156곳은 주로 상장사로 이뤄진 표본이며 전체 로비 고객을 대표하지 않습니다.

## 어떻게 만들었나요

1. **연도별 단어 벡터.** 해마다 그해 법안 텍스트로 Word2Vec(300차원)을 학습하고, 분기별 모델도 따로 학습했습니다.
2. **항목마다 벡터 하나.** 법안은 본문 단어 벡터의 평균, 기업은 그해 로비 설명문의 평균, 의원은 그해 발의·공동발의한 법안의 평균입니다. 유사도는 두 벡터의 코사인입니다.
3. **연결.** 기업의 로비 보고서가 어떤 법안을 언급하면 기업과 법안을 잇고, 그 법안을 발의하거나 공동발의한 의원과 기업을 잇습니다.
4. **지도와 검색.** 법안은 UMAP으로 2D에 배치하고, 기업과 의원은 가장 비슷한 법안 10개의 중심에 놓습니다. Ask 화면은 법안 요약과 로비 문장 약 15만 개를 의미와 키워드로 검색한 뒤, 찾은 자료만으로 Claude가 답하게 합니다.

연도마다 벡터 공간이 따로라서 비교는 **같은 연도 안에서만** 하세요.

## 사용하기

가장 빠른 방법은 [라이브 사이트](https://lobby-atlas.xsellem.com/)입니다. 브라우저에서 바로 돌아가므로 설치할 것이 없습니다. 같은 사이트를 내 컴퓨터에서 만들려면 이렇게 합니다.

```bash
sh web/build.sh                          # 2~5분, 약 220MB
python -m http.server 8123 -d web/site   # http://localhost:8123
```

Ask 화면에서 글로 된 답을 받으려면 자기 Claude API 키를 넣으세요. 키는 브라우저에서 Anthropic으로 바로 가며 저장되지 않습니다. 답 하나에 Claude Sonnet 5.5는 약 $0.02, Haiku 5.5는 약 $0.001입니다. 직접 배포하려면 [docs/DEPLOY.md](docs/DEPLOY.md)를 보세요.

### 이전 Python 앱

첫 버전은 Streamlit 앱이었습니다. 지금도 내 컴퓨터에서 돌릴 수 있으며 Python 3.11 이상이 필요합니다.

**1. 설치**

```bash
git clone https://github.com/sanhae13/us-lobbying-atlas.git
cd us-lobbying-atlas
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. 실행**

```bash
streamlit run app/streamlit_app.py
```

지도, 그래프, Words, Analysis, Data 탭은 바로 됩니다. 필요한 데이터가 저장소에 들어 있습니다.

**3. 선택: Ask 탭**

Ask 탭은 검색 인덱스(약 120MB)가 필요합니다. 가장 쉬운 방법은 미리 만든 인덱스를 앱이 내려받게 하는 것입니다.

```bash
pip install -r app/requirements.txt
export LEGMAP_INDEX_URL=https://github.com/sanhae13/us-lobbying-atlas/releases/download/rag-index-v2/rag-index-v2.zip
export LEGMAP_INDEX_SHA256=b0abb3a35536ce46771056719992d361b4aed99858419e945e88b8a39b6c2bdb
streamlit run app/streamlit_app.py
```

Windows PowerShell에서는 `export` 대신 `$env:LEGMAP_INDEX_URL="..."`를 씁니다. 직접 만들 수도 있습니다(`pip install -r requirements-rag.txt` 후 `python scripts/10_rag_index.py --out .`, 노트북 CPU로 30~60분).

이 앱도 자기 Claude API 키를 받으며, 그 세션에서만 씁니다.

## 데이터

`data/`의 파일은 모두 공개 자료에서 가공한 것이며 원문 텍스트는 넣지 않았습니다([출처](DATA_SOURCES.md)).

| 내용 | 규모 | 파일 |
| --- | --- | --- |
| 115–118대 의회 법안: 제목, 정책분야, 발의자, CRS 요약 | 67,300 | `data/meta/bills.parquet` |
| 기업(로비 고객, SEC 산업 코드 포함) | 1,156 | `data/meta/firms.csv`, `firm_sec.csv` |
| 의원(투표권 있는 의원, 정당·주) | 2,266 | `data/meta/legislators.csv` |
| 로비 공시와 활동, 2017–2024 | 공시 66,210 / 활동 164,250 | `data/lda/` |
| 벡터: 법안, 기업-연도, 의원-연도 | 56,269 / 6,132 / 4,349 | `data/vectors/` |
| Word2Vec 모델: 연도 8개, 분기 32개, 정렬 행렬 | 40 | `data/embeddings/` |
| 그래프 연결: 기업-법안, 의원-법안, 기업-의원 | 3.5만 / 87.5만 / 52.2만 | `data/graph/` |

키: `firm_id`(예: `F0187`), `bioguide_id`(의원 ID), `bill_id`(`{종류}{번호}-{회기}`, 예: `hr748-116`). 벡터는 300차원 float16입니다. 전체 파일 목록과 열 설명은 [docs/DATA.md](docs/DATA.md)에 있습니다.

```python
import numpy as np, pyarrow.parquet as pq
t = pq.read_table("data/vectors/firm_year.parquet")
V = np.stack(t.column("vector").to_numpy(zero_copy_only=False)).astype("float32")
```

## 저장소 구성

| 폴더 | 내용 |
| --- | --- |
| `web/` | 사이트 화면과, 데이터를 작은 파일로 나누는 빌드 |
| `app/` | 이전 Streamlit 앱 |
| `src/legmap/` | 라이브러리: 불러오기, 벡터, 지도, 그래프, 검색, 분석 |
| `data/`, `build/` | 공개 데이터, 미리 만든 지도 좌표와 그래프 |
| `scripts/` | 번호 붙은 빌드 단계([다시 만드는 방법](docs/REBUILD.md)) |
| `notebooks/`, `docs/` | 분석 노트북, 분석 요약, 검색 평가, 배포 |
| `tests/` | `pip install -r requirements-dev.txt` 후 `pytest` |

## 배경

2025년 기업 로비와 의원 연결에 관한 개인 연구 프로젝트에서 출발했습니다. 그중 텍스트와 네트워크 부분을 공개하고 2024년까지 늘렸으며, 2025년 코드가 2019–22년 의원 법안을 찾던 방식의 오류도 바로잡았습니다([자세히](docs/analysis.md#5-2023-2024-and-a-correction-to-the-2025-legislator-vectors)). 원래 연구의 기업 재무 자료는 라이선스 데이터라 넣지 않았습니다.

## 인용

데이터나 앱을 쓰셨다면 [CITATION.cff](CITATION.cff)로 인용해 주세요(GitHub의 "Cite this repository" 버튼에서 APA, BibTeX 형식을 볼 수 있습니다).

## 라이선스

코드: [MIT](LICENSE). `data/`의 데이터: CC BY 4.0. 로비 데이터는 LDA.gov에서 가져왔으며, 미 상원 공공기록실(Senate Office of Public Records)은 이를 가공한 데이터나 분석을 보증하지 않습니다.
