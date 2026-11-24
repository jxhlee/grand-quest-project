# 항체를 설계하고 적응 면역계를 이해하는 AI를 만들 수 있을까?

SNU 그랜드퀘스트 탐구 과제 저장소.

## 그랜드퀘스트 질문

> 항체를 설계하고 적응 면역계를 이해하는 AI를 만들 수 있을까?

## 나의 탐구 질문

1. 항체 아미노산 서열에는 위치별 보존성·다양성 같은 규칙성이 존재하는가?
2. 아미노산 서열을 수치화하면 항원 결합 특성을 분류할 수 있는가?
3. 돌연변이와 선택을 반복하는 시뮬레이션에서 항체 친화도(모델 예측 점수)는 몇 세대 만에 향상되는가?

## 저장소 구조

```
notebooks/   Google Colab 노트북 (단계별 분석 코드)
data/        입력 서열 데이터 (출처는 data/README.md에 기록)
results/     분석 결과 CSV·그래프
docs/        탐구일지, AI 사용 기록
```

## 실행 방법

### Google Colab (권장)

1. `notebooks/GrandQuest_Stage1_Antibody_Sequence_Analysis.ipynb` 를 Colab에서 연다.
2. 0번 셀에서 `biopython` 을 설치한다.
3. 1번 셀을 실행하고 **정렬된(aligned) FASTA 파일**을 업로드한다.
   - 서열 길이가 모두 같아야 한다(MSA를 먼저 수행해야 함).
   - VH끼리, VL끼리 따로 분석한다.
4. 2~5번 셀을 순서대로 실행하면 결과 CSV 4개가 저장·다운로드된다.

### 로컬 실행

```powershell
python -m pip install numpy pandas matplotlib biopython scikit-learn
```

Colab 전용 코드(`google.colab.files`)는 로컬에서 동작하지 않으므로, 로컬 실행 시에는
파일 업로드 셀을 직접 경로를 지정하는 코드로 바꿔야 한다.

## 데이터 수집

```powershell
python scripts/collect_pdb_antibodies_v1.py   # RCSB PDB에서 중쇄 서열 + 항원 정보 수집
python scripts/prepare_vh_v1.py               # VH 구간 추출 + 기준 좌표 정렬
```

| 파일 | 내용 |
|---|---|
| `data/raw/rcsb_entries.jsonl` | API 응답 원본 (12MB, git 제외 — 스크립트로 재생성) |
| `data/processed/antibody_dataset_v1.csv` | 중쇄 6,615개 + 항원 정보 |
| `data/processed/vh_aligned_v1.fasta` | 정렬된 고유 VH 3,765개 (길이 120) — 1단계 노트북 입력 |
| `data/processed/vh_metadata_v1.csv` | 서열별 항원 라벨 등 메타데이터 |

데이터베이스, URL, 수집 날짜, 필터 기준과 **데이터 소스를 바꾼 이유**는
[`data/README.md`](data/README.md) 에 기록했다.

## 진행 상황

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 항체 서열의 특징 분석 (조성·보존도·엔트로피·유사도) | 데이터 수집·전처리 완료 (고유 VH 3,765개), 노트북 실행 남음 |
| 2 | 언어 모델 학습 원리를 적용한 서열 학습 | 예정 |
| 3 | 단백질 구조 정보 활용 | 예정 |
| 4 | 돌연변이·선택 적응 시뮬레이션 | 예정 |
| 5 | 새로운 항원에 대한 지속적 학습 | 예정 |
| 6 | 통합 모델 및 성능 평가 | 예정 |

## 생성형 AI 사용 기록

`docs/AI_사용기록.md` 참고.
