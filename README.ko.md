# US Lobbying Atlas (2017–2024)

[English](README.md)

미국 의회 법안 텍스트(115–118대 의회)와 기업 로비 공시로 만든 단어 임베딩 이슈 맵, 지식 그래프, 검색용 데이터입니다. 기업·의원·법안을 같은 연도별 단어 벡터 공간에 놓아, 어떤 기업의 로비가 어떤 정책 이슈에 가까운지, 어떤 의원과 연결되는지 살펴볼 수 있습니다.

2025년 수업 프로젝트 "Lobbying for Connection"에서 출발했습니다. 가공·임베딩한 결과물만 담았고, 출처는 `DATA_SOURCES.md`에 있습니다.

## 앱 실행

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Issue map** 탭은 연도별 법안·기업·의원을 한 2D 지도에 놓고 유형·정책분야·산업·정당별로 색을 바꿀 수 있으며, 항목을 클릭하거나 검색하면 300차원 코사인 기준으로 가장 가까운 법안·기업·의원을 보여줍니다. **Graph** 탭은 기업·의원·법안·이슈 코드·정책분야 하나를 골라 주변 연결을 한 단계 또는 두 단계까지 그리고(연도·연결 종류로 거르기, 노드를 클릭하면 그 노드로 중심 이동), 본문이 비슷한 항목과 두 기업·의원 사이를 로비·발의 법안으로 잇는 가장 짧은 경로를 보여줍니다. **Ask** 탭은 법안 요약, 로비 설명문, 그래프 연결에서 관련 자료를 찾아 출처([S#])를 단 답을 보여줍니다. **Words** 탭은 연도나 분기별로 한 단어와 가장 가까운 단어들을 보여줍니다. **Analysis** 탭은 네 가지 기술적 분석(사건 관련 단어의 맥락 변화, 산업별 근접도, 로비 이슈 변화, 연결된 의원의 정당)을 보여줍니다. 결과 요약은 `docs/analysis.md`, 노트북은 `notebooks/`에 있습니다. 앱 화면은 영어입니다.

지도 좌표는 `build/map_coords.parquet`에 미리 만들어 두었습니다(다시 만들려면 `scripts/08_map_coords.py`). 법안은 UMAP으로 배치하고, 기업과 의원은 가장 비슷한 법안 10개의 중심에 놓습니다. 기업 로비 문장과 법안 본문은 문체 차이가 커서, 유형별 평균 벡터를 뺀 뒤 비교합니다.

지식 그래프는 `build/graph/`에 미리 만들어 두었습니다(다시 만들려면 `scripts/09_graph.py`). `data/meta/legislators.csv`에 없는 의원·비투표 대의원 151명은 공개 데이터 [unitedstates/congress-legislators](https://github.com/unitedstates/congress-legislators)로 채워 `data/meta/legislators_other.csv`에 저장했습니다.

**Ask** 탭은 로컬 검색 인덱스(약 140MB, git에 넣지 않음)가 필요합니다. `pip install -r requirements-rag.txt` 후 `python scripts/10_rag_index.py --out .`로 만듭니다(노트북 CPU로 30~60분, API 호출 없음). 문서 약 15만 개를 `BAAI/bge-small-en-v1.5`로 임베딩해 의미 검색과 키워드 검색(BM25)을 함께 하고, 두 순위를 RRF로 합칩니다. 찾은 법안에는 그래프에서 발의자와 로비 기업을 덧붙입니다. 답변을 받으려면 사용자가 탭에 자기 Claude API 키를 직접 넣어야 하며, 앱은 `.env`, 환경 변수, 로컬 로그인에서 키를 읽지 않고 키를 저장하지도 않습니다. 키가 없으면 검색 결과만 보여줍니다. 질문 하나에 Claude Sonnet 5.5는 약 $0.03, Haiku 5.5는 약 $0.002입니다.

인덱스를 직접 만들지 않고, 환경 변수 `LEGMAP_INDEX_URL`, `LEGMAP_INDEX_SHA256`에 미리 만든 인덱스 zip 주소를 넣으면 처음 쓸 때 내려받습니다. `fastembed`가 설치되어 있으면 PyTorch 없이 질문을 임베딩합니다. 배포 방법은 `docs/DEPLOY.md`를 보세요.

테스트: `pip install -r requirements-dev.txt` 후 `pytest`.

## 데이터

파일 목록과 열 설명은 [README.md](README.md#data)의 표를 보세요. 주의할 점:

- 벡터는 연도마다 따로 학습한 공간에 있습니다. 기업·의원·법안은 **같은 연도 안에서만** 비교하세요. 연도·분기를 넘어 단어를 비교할 때는 `data/embeddings/alignment.npz`의 회전 행렬(Procrustes, 2022년 공간 기준)을 적용합니다(`legmap.align`).
- 분기별 Word2Vec 32개는 연도 모델과 같은 설정으로 여기서 새로 학습했습니다(`scripts/17_quarterly_w2v.py`, 2023–24는 `scripts/26_models_118.py`). 2023–24 연도 모델도 같은 설정으로 여기서 학습했습니다. 분기마다 법안이 663~3,300개라 드문 단어는 이웃이 불안정하고, 분기에 30번 이상 나온 단어만 저장했습니다.
- 기업 1,156개는 원래 프로젝트의 로비 상장사 표본을 LDA.gov 공시로 다시 모은 것으로, 전체 로비 고객을 대표하지 않습니다. 기업 ID(`firm_id`)는 LDA 고객 기록을 이름으로 묶어 직접 만들었고(`scripts/12_lda_firms.py`), 산업은 SEC EDGAR의 SIC 코드입니다(1,032곳 매칭).
- 2023–24년(118대 의회)은 govinfo 법안 원문·BILLSTATUS·BILLSUM, LDA.gov 2023·2024 공시, congress-legislators로 추가했습니다(`scripts/20`–`29`). 기업은 기존 1,156개 표본만 이어서 모았고(공시가 있는 곳 860개), 새 기업은 넣지 않았습니다. 2022년 법안으로 토크나이저가 2025년 결과와 같은지 확인했습니다(5,238건 중 5,236건 동일).
- 의원 벡터는 의원이 그해 발의하거나 공동발의한 H.R./S. 법안의 단어 벡터 평균입니다(비투표 대의원 제외). 2025년 코드는 법안 본문을 회기 없이 번호로만 찾아 2019–22년에 다른 회기 법안 본문을 썼기 때문에, 이 저장소의 2019–22년 의원 벡터와 기업–의원 코사인은 회기를 맞춰 다시 계산한 값입니다(`scripts/28_legislators_corrected.py`, 비교는 `docs/analysis.md`).
- 법안 정보(제목, 정책분야, 발의·공동발의, CRS 요약)는 govinfo BILLSTATUS에서, 로비 설명문과 기업–법안 연결은 LDA.gov 공시에서 가져왔습니다. 기업–의원 연결은 기업이 로비한 법안을 그 의원이 발의하거나 공동발의한 경우입니다.

## 라이선스

코드는 MIT(`LICENSE`), 데이터 라이선스는 `DATA_SOURCES.md`를 보세요.
