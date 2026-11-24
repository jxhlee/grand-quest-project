# 데이터 출처 기록

## 사용한 데이터 (2026-11-24 수집)

| 항목 | 내용 |
|---|---|
| 데이터베이스 | RCSB PDB (Protein Data Bank) |
| 접근 방법 | RCSB Search API v2 (`search.rcsb.org/rcsbsearch/v2/query`) + RCSB Data GraphQL API (`data.rcsb.org/graphql`) |
| 수집 스크립트 | `scripts/collect_pdb_antibodies_v1.py` |
| 수집 날짜 | 2026-11-24 |
| 검색 조건 | 전문 검색 `antibody` AND 단백질 polymer entity AND 서열 길이 110~260 AND entity 설명에 `heavy chain` 포함, 실험 구조만 |
| 원본 파일 | `data/raw/rcsb_entries.jsonl` (API 응답 원본, 수정하지 않음) |
| 정리한 파일 | `data/processed/antibody_dataset_v1.csv` |
| 라이선스 | PDB 데이터는 공개 도메인 (CC0) |

### 정리한 CSV 열 설명

| 열 | 내용 |
|---|---|
| `pdb_id` | PDB entry ID (예: 7K43) — 3단계에서 구조 파일을 받을 때 사용 |
| `heavy_entity` | 중쇄 polymer entity ID |
| `heavy_desc` | PDB에 적힌 사슬 설명 (중쇄 판정 근거) |
| `heavy_len`, `heavy_seq` | 중쇄 아미노산 길이와 서열 |
| `light_seq` | 같은 구조에 있는 경쇄 서열 (없으면 빈 칸) |
| `heavy_organism` | 중쇄의 유래 생물종 |
| `antigen_desc` | 같은 구조에서 중쇄·경쇄가 아닌 가장 긴 단백질 사슬의 이름 = **항원 라벨** |
| `antigen_len`, `antigen_organism` | 항원 길이와 유래 생물종 |
| `has_antigen` | 항원 사슬이 함께 있는 구조인지 (`False`면 항체 단독 구조) |
| `entry_title`, `release_date`, `method` | 구조의 제목, 공개일, 실험 방법 |

## 왜 이 데이터를 골랐는가 (시행착오 기록)

1. **처음 계획: CoV-AbDab, OAS (옥스퍼드 OPIG)**
   - 항체 서열과 결합 항원 라벨이 함께 있어서 가장 적합하다고 판단했다.
   - 2026-11-24 접속 시 두 사이트 모두 **HTTP 503** 을 돌려주어 다운로드하지 못했다.
     ```
     https://opig.stats.ox.ac.uk/webapps/covabdab/  -> 503
     https://opig.stats.ox.ac.uk/webapps/oas/       -> 503
     ```
2. **대안 탐색: UniProt, NCBI Entrez, RCSB PDB 접속 확인 (모두 200)**
   - UniProt / NCBI 는 서열은 많지만 "이 항체가 어떤 항원에 결합하는가"라는 라벨이 없다.
   - RCSB PDB 는 **항체–항원 복합체 구조**가 등록되어 있어서, 같은 구조 안에 있는
     다른 단백질 사슬을 항원 라벨로 쓸 수 있다.
3. **RCSB PDB 선택 이유**
   - 1단계: 중쇄 서열 → 위치별 보존도·엔트로피 분석
   - 2단계: 항원 이름 → 결합 대상 분류 문제의 라벨
   - 3단계: PDB ID → 3차원 구조 정보로 그대로 연결
   - 세 단계가 하나의 데이터셋으로 이어진다.

### 이 데이터의 한계

- 구조로 풀린 항체만 들어 있어서, 실제 항체 레퍼토리 전체를 대표하지 않는다
  (연구자들이 관심을 가진 항원에 치우쳐 있다 — SARS-CoV-2, HIV, 인플루엔자 등).
- `has_antigen=True` 라도 "결합한다"만 알 수 있고 **친화도(Kd) 수치는 없다**.
  따라서 4단계 시뮬레이션의 점수는 모델 예측값이며 실제 친화도가 아니다.
- 항원 라벨을 "중쇄·경쇄가 아닌 가장 긴 사슬"로 자동 판정했기 때문에,
  항원이 여러 사슬인 경우나 설명이 특이한 경우 잘못 붙을 수 있다. 수동 확인이 필요하다.
- 같은 항체가 여러 PDB 구조로 중복 등록되어 있을 수 있다 → 서열 중복 제거가 필요하다.

## 후보 데이터베이스 (앞으로 쓸 수 있는 것)

- **OAS (Observed Antibody Space)** — 대규모 항체 레퍼토리 (현재 접속 불가)
- **CoV-AbDab** — 코로나바이러스 결합 항체 + 라벨 (현재 접속 불가)
- **SAbDab** — 구조가 알려진 항체 전용 DB
- **IMGT** — 항체 번호 체계(CDR 경계 판정)와 생식세포계열 서열
