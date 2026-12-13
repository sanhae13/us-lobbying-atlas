# 정리 과정 기록 (CLEANUP_LOG)

원본 폴더(2025 Spring 수업 프로젝트)는 읽기만 했고, 아래 결과물은 모두 `scripts/`의 스크립트로 만들었다. 기계용 기록은 `build_log.jsonl`에 있다.

## 원칙

- 원본 파일은 수정·이동·삭제하지 않음
- Orbis 재무자료와 Z''-score 값은 포함하지 않음 (라이선스)
- 텍스트 원문(법안 XML, 의회기록, 로비 보고서 원본)은 포함하지 않음. 법안 제목·CRS 요약과 표본 기업의 로비 활동 설명문만 포함
- 2026-12-10부터 LobbyView 유래 파일은 저장소에 없음. 기업·로비·법안 정보는 LDA.gov, govinfo, SEC EDGAR 공개 자료에서 다시 만듦 (아래 "LDA 교체")
- 벡터는 float16, 파일당 50MB 미만
- 400MB가 넘는 원본 3개(`bill_text.csv`, `network.csv`, `bills.csv`)는 zip으로 압축한 사본에서 읽음

## 단계별 기록

원래 프로젝트 폴더에서 만든 단계 (01, 04, 06과 03의 기업 벡터는 LDA 교체로 없앰):

| 단계 | 결과물 | 행 수 | 크기(MB) | 입력 | 뺀 것 / 비고 |
| --- | --- | --- | --- | --- | --- |
| 02_embeddings | `data/embeddings/w2v_bill_2017.parquet` | 15,937 | 9.15 | Data/wv_bill_2017.model | 학습 설정: sg=1, window=10, min_count=5, epochs=5 |
| 02_embeddings | `data/embeddings/w2v_bill_2018.parquet` | 13,339 | 7.67 | Data/wv_bill_2018.model | 학습 설정: sg=1, window=10, min_count=5, epochs=5 |
| 02_embeddings | `data/embeddings/w2v_bill_2019.parquet` | 16,899 | 9.7 | Data/wv_bill_2019.model | 학습 설정: sg=1, window=10, min_count=5, epochs=5 |
| 02_embeddings | `data/embeddings/w2v_bill_2020.parquet` | 15,051 | 8.64 | Data/wv_bill_2020.model | 학습 설정: sg=1, window=10, min_count=5, epochs=5 |
| 02_embeddings | `data/embeddings/w2v_bill_2021.parquet` | 18,696 | 10.73 | Data/wv_bill_2021.model | 학습 설정: sg=1, window=10, min_count=5, epochs=5 |
| 02_embeddings | `data/embeddings/w2v_bill_2022.parquet` | 14,789 | 8.49 | Data/wv_bill_2022.model | 학습 설정: sg=1, window=10, min_count=5, epochs=5 |
| 03_vectors | `data/meta/legislators.csv` | 1,718 | 0.11 | Data/congress/*_legislator.csv |  |
| 03_vectors | `data/vectors/legislator_year.parquet` | 3,261 | 1.89 | Data/[Vector]politician_year_notoken.csv | 뺀 열: vector_b; 0벡터 27행 제외 |
| 05_bill_vectors | `data/vectors/bill.parquet` | 40,071 | 22.89 | Data/bill_text.csv (zip), Data/wv_bill_{year}.model | 뺀 열: text, tokenized; 원본 40,085행에서 |

## LDA 교체 (2026-12-10)

LobbyView에서 가져온 기업 목록, 로비 설명문, 기업–법안·기업–의원 연결, 법안 표를 공개 자료로 다시 만들었다. 바꾸기 전 파일은 `raw/audit/lobbyview_before/`(gitignore)에 두고, LobbyView와의 대조 결과도 `raw/audit/`에만 둔다.

| 단계 | 결과물 | 행 수 | 입력 | 비고 |
| --- | --- | --- | --- | --- |
| 11_lda_parse | `data/lda/filings.parquet`, `activities.parquet`, `data/meta/issue_codes.csv` | 46,798 / 119,753 / 79 | LDA.gov API 공시 (2026-12-09~10 수집) | 로비스트 이름·연락처는 뺌 |
| 12_lda_firms | `data/meta/firms.csv`, `data/lda/client_firm.csv`, `filing_firm.csv` | 1,156 / 3,585 / 46,798 | 이전 단계 결과 | LDA 고객 기록을 이름 규칙으로 묶음. 소유 관계(자회사·인수)는 추정하지 않음 |
| 15_bills_govinfo | `data/meta/bills.parquet`, `data/graph/edges_legislator_bill.csv`, `edges_legislator_bill_cosponsor.csv`, `data/meta/sponsors_govinfo.csv` | 47,985 / 47,974 / 601,506 / 736 | govinfo BILLSTATUS 115~117대 (2026-12-10) | 요약은 발의 시점 CRS 요약(없으면 가장 이른 것), HTML 태그 제거. 철회한 공동발의는 뺌 |
| 13_lda_links | `data/lda/activity_bills.csv`, `data/text/lobbying_issues.parquet`, `data/graph/edges_firm_bill.csv` | 103,668 / 61,275 / 27,248 | 이전 단계 결과 | 법안 번호를 정규식으로 찾고(`legmap.lda.extract_bills`), 신고 연도의 의회 회기로 붙임. 본문에 이전 회기 같은 번호 법안의 제목이 적혀 있으면 이전 회기로(1,406건). 법안 표에 있는 것만 남김 |
| 14_sec_sic | `data/meta/firm_sec.csv` | 1,156 (매칭 1,032, SIC 980) | SEC EDGAR company_tickers, cik-lookup-data, submissions | 이름이 같은 CIK(괄호 안 이름, "A SUBSIDIARY OF" 뒤 모회사, 단어 순서가 바뀐 EDGAR 이름 포함) 중 SIC 있는 것, 상장된 것, 최근 공시 순. 없으면 상장사 중 이름 앞부분이 하나만 맞는 곳(`match`에 prefix / first word로 표시, 62곳 손으로 확인, 흔한 단어 4개는 제외). 공시 건수 기준 97% |
| 16_lda_vectors | `data/vectors/firm_year.parquet`, `data/graph/edges_firm_legislator.csv`, `data/analysis/firm_legislator_cosine.parquet`, `firm_year_connectedness.csv` | 4,593 / 427,495 / 427,495 / 2,505 | 이전 단계 결과, 연도별 Word2Vec 모델 | 아래 참고 |

- **법안 번호 추출**: 같은 활동을 LobbyView 연결(84,332개)과 비교하면 93.9%를 찾음. 못 찾은 6.1%는 LobbyView가 같은 번호를 옛 회기에도 중복으로 붙인 것 3.3%(114대 이전은 범위 밖), 이전 회기 법안인데 제목이 적혀 있지 않아 신고 연도 회기로 붙인 것 약 1.5%, 특이 표기·오타 0.7%. 우리가 찾은 연결 중 LobbyView에 없는 것은 대부분 117대 법안과 결의안(예: H.R. 5376, S.Con.Res. 14)
- **기업 묶기**: LobbyView 기업 941개와 비교하면 공시의 대부분이 1:1로 대응. LobbyView 한 기업이 여러 개로 나뉜 경우는 대부분 자회사·인수 관계라 일부러 합치지 않음
- **기업 벡터**: 그 해 기업의 로비 설명문과 이슈 코드 이름을 토큰화해(gensim `simple_preprocess`, 2~15자, NLTK 불용어와 issue/act/related 등 제거) 그 해 법안 Word2Vec 모델의 단어 벡터 평균. 이 규칙은 원래 프로젝트의 토큰 목록을 거의 그대로 재현함(자카드 0.999). 다만 원래 기업 벡터는 이 모델들의 평균과 일치하지 않아(코사인 0.4~0.7, 원 계산에 쓴 모델이 원본 폴더에 없음), 새 벡터는 의원·법안 벡터와 같은 모델로 계산함
- **기업–의원 연결**: 그 해 기업이 로비한 법안을 의원이 발의하거나 공동발의함. 같은 기업–법안 연결에 적용하면 LobbyView 네트워크의 99%를 재현
- **원래 결과와 비교** (1:1로 대응하는 기업-연도 1,300개): 연결된 의원 수 순위상관 0.98, 평균 유사도 0.39, 가중 평균 유사도 0.57. 기업 벡터 계산 방식이 달라져 유사도 지표는 원래 값과 다름

### 09_graph (M2 지식 그래프, LDA 교체 후 다시 만듦)

- 결과물: `build/graph/nodes.parquet` (법안 47,985, 기업 1,156, 의원 882, 이슈 코드 79, 정책분야 33), `build/graph/edges.parquet` (linked 427,495, sponsored 47,974, area 47,787, lobbied 27,248, issue 19,528). 끊어진 연결 0
- linked(기업–의원)는 공동발의까지 포함하지만, 그래프에 공동발의 법안 연결 자체(60만 개)는 넣지 않음
- 의원 목록에 없던 의원 150명은 congress-legislators 공개 데이터(bioguide_id 기준)로 채운 `data/meta/legislators_other.csv`를 그대로 씀

### 10_rag_index (M3 검색 인덱스, LDA 교체 후 다시 만듦)

- 결과물: `build/rag/` (gitignore, 101.1MB). 법안 47,985개를 48,795개 조각으로(제목+정책분야+CRS 요약, 1,800자 단위), 로비 설명문 61,275개. `BAAI/bge-small-en-v1.5` 384차원, CPU 32.2분
- 07_verify는 `build/rag/`를 검사에서 제외(커밋하지 않음)

## M4 분석 (2026-12-11)

- `17_quarterly_w2v`: 원본 분기별 모델 대신 `Data/bill_text`의 분기별 법안(663~3,300개)으로 Word2Vec 24개를 새로 학습. 연도 모델과 같은 설정(skip-gram, 300d, window 10, min_count 5, epochs 5, negative 5, sample 1e-3), seed 42. 분기에 30번 이상 나온 단어만 저장(2,458~5,998개). 합계 약 53MB
- `18_align`: 연도 6개와 분기 24개를 2022년 연도 공간으로 직교 Procrustes 회전. 공통 빈도 상위 5,000개 단어 기준. 정렬 전 앵커 평균 코사인 약 0.05, 정렬 후 연도 0.61~0.63, 분기 0.58~0.72
- `19_notebooks`: 분석 4개 노트북 실행(`notebooks/`), 요약은 `docs/analysis.md`, 앱 Analysis 탭
- 분석 단어: semiconductor, huawei, fentanyl, tariff, ukraine, pandemic. climate, opioid는 맥락이 넓어 뺌. ppp는 2020~21년에만 있어 뺌

## 검증 (07_verify, LDA 교체 후)

- 공개 대상 83개 파일, 합계 159.7MB. 모든 파일 50MB 미만
- 민감정보 패턴(API 키, 로컬 사용자 경로, 드라이브 경로, Orbis 계정 ID, 이메일, 비공개 이름 목록) 검색: 없음. `.env`는 검사·커밋 대상에서 제외
- Orbis 유래 열 이름(zscore, ebit, bvdid 등): 없음
- 의원 벡터를 원본 CSV와 대조: 최대 오차 1.2e-4 (float16 범위). 기업 벡터는 LDA 자료로 새로 계산하므로 원본과 대조하지 않음 (위 "LDA 교체" 참고)

## 118대 의회(2023~24) 추가와 의원 벡터 수정 (2026-12-13)

원자료는 gitignore된 `source/118/`에 두고(govinfo BILLS 117-2·118, BILLSTATUS·BILLSUM 118, LDA 2023·2024 공시, SEC 거래소 목록, congress-legislators, 모두 2026-12-12 수집), 결과만 `data/`에 합침.

| 단계 | 결과물 | 행 수 | 비고 |
| --- | --- | --- | --- |
| 23_tokenize_bills / 24_check_tokenizer_2022 | `source/118/tokens_118.parquet` (커밋 안 함) | 16,198 법안 | 2025년 노트북의 전처리를 그대로 옮김(XML `text/header/official-title/quoted-block`의 `elem.text`, `simple_preprocess(deacc=True)`, NLTK+11단어 불용어). 2022년으로 대조: 5,238건 중 5,236건 토큰 순서까지 동일. 다른 2건은 원본 버그(S7에 S700 본문)와 117-1 묶음에 있는 ih 파일 |
| 25_link_118 | 2023~24 공시·활동·법안 언급·기업–법안·발의/공동발의·기업–의원 연결 | 공시 19,412, 활동 44,497, 기업–법안 8,025, 기업–의원 94,202 | 기존 기업 1,156개만(LDA client id 15,735건, 정규화 이름 일치 3,677건). 정규식 언급 30,932개 중 30,919개 유지, 1,622개는 117대로 |
| 26_models_118 | `w2v_bill_2023/2024`, 분기 8개, 회전 10개 | 어휘 17,901 / 15,590 | 연도 모델은 원본과 같은 설정(gensim 4.4로 새로 학습). 2022 공간으로 정렬 후 앵커 코사인 0.668 / 0.653, 분기 0.599~0.646 |
| 27_vectors_118 | 기업·의원·법안 벡터, 코사인, connectedness (2023~24) | 기업-연도 1,539, 의원-연도 1,088, 법안 16,198 | 기업 벡터는 16번과 같은 코드. 의원 벡터는 회기를 맞춘 법안 본문, 비투표 대의원 제외 |
| 28_legislators_corrected | 2017~22 의원 벡터 재계산 | 3,261 | 아래 참고 |
| 29_merge_118 | `data/` 전체에 합침 | | 2017~22 의원 벡터·코사인·connectedness는 교체, 나머지는 2023~24 추가. 118대 의원 명단은 congress-legislators에서(투표권 있는 의원 548명), 요약 없는 118대 법안 82건은 BILLSUM으로 채움 |

- **2025년 의원 벡터 버그**: 원본은 의원이 발의·공동발의한 법안의 토큰을 회기 없이 번호로만 찾아(`bill_text.bill == "HR123"`의 첫 행), 2019~22년에는 대부분 같은 번호의 115·116대 법안 본문을 썼음(2019 99%, 2020 56%, 2021 100%, 2022 90%). 같은 코드에 원래 방식을 넣으면 공개된 벡터를 모든 연도에서 그대로 재현. 회기를 맞춰 다시 계산한 결과는 2017~18년 기존과 같고, 2019~22년 의원 벡터 코사인 중앙값 0.986~0.995, 기업-연도 ave_cosim 상관 0.99 이상. 비교표는 `docs/analysis.md` 5절
- **대의원**: 원본 의원 명단에는 비투표 대의원(DC, PR, GU, VI, AS, MP)이 없으므로 새 의원 벡터에서도 뺌. 연결은 남지만 코사인은 없음
- **07_verify**: 의원 벡터 원본 대조는 2017~18년만(2019~22년은 일부러 다름). 공동발의 명단 차이로 몇 명이 조금 달라 "98% 이상이 1e-2 이내"로 바꿈(98.8%). 전체 크기 한도 300MB → 350MB(2023~24 추가 후 301MB)
- **지도·그래프**: `08_map_coords` 다시 실행(법안·기업 좌표는 2017~22 그대로, 의원 좌표만 바뀜). `09_graph`: 법안 67,300, 의원 974, linked 521,697
- **검색 인덱스 v2**: `10_rag_index` 다시 실행(37분). 법안 67,300건 → 청크 68,115, 로비 설명문 81,336, 384차원, 133MB. `--pack --version v2`로 `dist/rag-index-v2.zip`(120.5MB). v1 릴리스는 그대로 둠. `rag-eval` 브랜치의 평가(172문항)로 v1 대비: 알려진 항목 hit@20 0.867 → 0.851, 법안 번호 질문 hit@5 0.675 → 0.425(118대에 같은 번호 법안이 생김; 번호 라우팅을 쓰면 v1·v2 모두 1.0)

## 원본에서 일부러 뺀 것

- `Data/orbis/`, `[Final] IV-zscore_*`, `zscore_*`, `[Final] controls.csv`, `[Final] Analyzing.csv`
- `[general]` 모델(1B Word 기반, 연도당 약 1.3GB), GoogleNews 벡터, 원본 분기별 모델 24개 (M4에서 같은 설정으로 새로 학습, 아래 참고)
- 토큰 목록이 든 대용량 CSV, `[Final] DV-Cosine_firm_politician_year.*`
- 원본 노트북과 R 코드 (API 키·로컬 경로가 있어 새 스크립트로 대체), GMM 회귀 코드와 결과
- 논문, 발표자료, 작업 로그, 참고문헌 PDF
