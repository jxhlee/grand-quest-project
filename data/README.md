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

## v4 — 항원 서열 (2026-11-25 추가)

v1 수집 때 저장한 `data/raw/rcsb_entries.jsonl` 안에 **항원 서열이 이미 들어 있었다.**
v1 의 전처리(`prepare_vh_v1.py`)가 항원의 이름(`pdbx_description`)과 길이만 쓰고
서열(`pdbx_seq_one_letter_code_can`)은 버리고 있었던 것이다.
따라서 v4 를 위해 RCSB 에 다시 요청하지 않았고, 같은 원본 파일에서 다시 뽑아 썼다.

| 파일 | 내용 |
|---|---|
| `data/processed/pairs_v4.csv` | (항체 VH, 항원) 결합 쌍 3,474개 — 원본 CDR1/2/3 포함 |
| `data/processed/antigens_v4.csv` | 고유 항원 서열 2,110개 + 4-mer 유사도 묶음 번호 |

만드는 규칙:
- 항체 사슬 판별: 설명에 heavy chain / vhh / nanobody 가 있으면 중쇄,
  light chain / kappa / lambda 면 경쇄, 그 밖에 항체를 뜻하는 말이 있으면 제외
- 항원: 위에 걸리지 않고 길이 50 이상인 사슬 중 **가장 긴 것** (여러 개면 하나만)
  서열은 앞쪽 1,500 잔기까지만 쓴다
- 중복 제거: 같은 (VH 서열, 항원 서열) 조합은 한 번만 — PDB 에 같은 복합체가
  여러 구조로 올라와 있어 그대로 두면 학습/시험 양쪽에 같은 쌍이 들어간다
- 항원 묶음: 4-mer TF-IDF 코사인 유사도 0.7 이상을 같은 묶음으로 (872 묶음).
  항원 길이가 51~3,423 으로 제각각이라 쌍별 정렬을 쓸 수 없어 택한 방법이다

재생성:

```powershell
python scripts/prepare_pairs_v4.py
```

## 트랙 B — PDB 구조 파일 (2026-11-25 추가)

| 항목 | 내용 |
|---|---|
| 출처 | RCSB PDB `https://files.rcsb.org/download/{pdb_id}.cif.gz` |
| 내려받은 날 | 2026-11-25 |
| 대상 | 결합 쌍 데이터에서 항원 클래스가 고루 섞이게 뽑은 300개 (성공 290개 / 고유 구조 280개) |
| 저장 위치 | `data/raw/structures/*.cif` — **git 제외** (용량이 크고 스크립트로 재생성 가능) |
| 라이선스 | PDB 데이터는 CC0 (공공 도메인) |

- 첫 실행에서 122개가 `URLError` 로 실패했다. 연속 요청에 대한 서버 측 제한으로 보인다.
  스크립트가 이미 받은 파일을 건너뛰도록 만들어 뒀으므로, 같은 명령을 다시 실행하면
  실패한 것만 재시도된다. 두 번 실행해 290개를 확보했다.
- 요청 사이에 0.3초를 쉬고, 25MB 를 넘는 파일은 건너뛴다.

재생성:

```powershell
python scripts/stage3_contacts_v1.py --limit 300
```

## 트랙 C — 새 정렬 (v3)

`vh_aligned_v3.fasta` 는 **새로 받은 데이터가 아니다.** `antibody_dataset_v1.csv` 의
원본 `heavy_seq` 를 다시 토막 내어 정렬한 것이다. 외부 다운로드가 없다.

- 출처: v1 과 동일 (RCSB PDB)
- 만든 스크립트: `scripts/stage1_realign_v3.py`
- `vh_aligned_v1.fasta` 는 **그대로 둔다.** 다른 트랙이 전부 v1 좌표를 쓰므로
  덮어쓰면 재현이 깨진다. v3 는 별도 파일·별도 영역 경계로 둔다.
- 영역 경계는 `vh_aligned_v3_regions.csv` 에 있다 (정렬 길이가 186 이라
  `common.REGIONS` 의 1~120 좌표를 쓸 수 없다).
- 서열 수는 3,612 개로 v1(3,765)보다 적다. 보존 잔기 기준점을 찾지 못한
  153 개(4.1%)를 제외했고, 그 내역은 `results/trackC_realign_log_v1.txt` 에 있다.
  **v3 는 더 정확한 정렬이지만 더 포괄적인 정렬은 아니다.**

## 15단계 — 생식세포계열 배정 (외부 다운로드 없음)

`results/trackK_germline_assignment_v10.csv` 는 각 항체의 V 유전자 배정 결과다.

- 참조 데이터 출처: **IMGT 생식세포계열 V 서열**, `anarci` 파이썬 패키지가 함께
  배포하는 `anarci.germlines.all_germlines` 에서 꺼냈다 (중쇄 H, 8종, 544개 유전자).
  IMGT 웹사이트에서 직접 내려받은 것이 아니라 패키지에 포함된 사본이다.
- ANARCI 본체는 쓰지 못했다 — `dat/HMMs/ALL.hmm` 은 있으나 `hmmscan` 바이너리가
  없어 실행이 실패했다 (Windows). 그래서 서열만 꺼내 Biopython 으로 직접 정렬했다.
  **따라서 배정 알고리즘은 ANARCI 가 아니라 이 저장소의 코드다** (참조 서열만 IMGT).
- 배정 방법: VH 의 V 영역(CDR3 앞까지)을 4-mer 코사인으로 후보 12개 추린 뒤
  BLOSUM62 전역 정렬로 1위를 고른다. 1위-2위 점수차를 `margin` 에 기록한다.
- 대립유전자(`*01` 등)는 유전자 단위로 합쳤다. 동점(margin 0) 비율 20.9%.
- 캐시 파일이므로 지우고 다시 실행하면 재생성된다 (몇 분 걸림).


## 17~18단계 — 표면·기하 특징 캐시 (외부 다운로드 없음)

`results/trackM_surface_v12*.csv` 와 `results/trackN_geometry_v13.csv` 는
**이미 받아둔** `data/raw/structures/*.cif` 300개에서 계산한 파생 파일이다.
새로 내려받은 데이터가 아니다.

- 계산 내용: 항원 사슬만 떼어낸 구조에서의 SASA(Biopython ShrakeRupley),
  상대 노출도, 공간 이웃 성질(6·10·14 Å), CA 거리 기반 2차구조 대리지표, 곡률
- **항원 단독 기준이다.** 복합체에서 재면 에피토프가 항체에 덮여 있어
  정답을 베끼는 순환 논리가 된다.
- 합계 약 70MB 라서 `.gitignore` 처리했다. 스크립트를 실행하면 재생성된다
  (구조 290개, 몇 분 소요).
