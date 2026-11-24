# 트랙 B — 3단계: 구조에서 "진짜 항원과 닿는 자리"를 찾아라

## 먼저 읽을 것

1. [`docs/연구설계.md`](../연구설계.md) — 전체 연구 질문과 가설
2. [`docs/작업분담.md`](../작업분담.md) — 공용 규격 (경로, 라벨, 분할, 파일 이름)

**`scripts/common.py` 와 `data/processed/` 의 파일은 고치지 않는다.**

## 이 트랙이 답할 질문

1단계에서 우리는 **서열의 다양성만 보고** "CDR이 항원과 닿는 부위일 것"이라고 가정했다.
엔트로피 봉우리가 CDR1/2/3에 있었으니 그럴듯하지만, **직접 확인한 것은 아니다.**

> ## 3차원 구조에서 실제로 항원과 닿는 잔기는 어디인가?
> ## 그 자리가 우리가 CDR이라고 정한 38자리와 얼마나 겹치는가?

이것이 중요한 이유: 트랙 A와 D는 모두 "CDR 38자리"라는 가정 위에서 돌아간다.
그 가정이 틀렸다면 두 트랙의 결론이 흔들린다. **트랙 B는 그 가정의 검증이다.**

## 배경 (간단히)

항체가 항원을 붙잡을 때 실제로 맞닿는 잔기를 **파라토프(paratope)** 라고 한다.
PDB 구조 파일에는 모든 원자의 3차원 좌표가 들어 있으므로,
"항체 원자와 항원 원자의 거리가 4.5 Å 이내"인 잔기를 세면 파라토프를 찾을 수 있다.

## 할 일

### 1. 대상 고르기

`data/processed/antibody_dataset_v1.csv` 에서 `has_antigen == True` 인 구조를 쓴다.
(4,416개가 있지만 전부 받을 필요는 없다. **200~400개면 충분하다.**
 항원 클래스가 고루 섞이게 뽑을 것 — `common.canonical_antigen_class()` 로 라벨을 얻는다.)

### 2. 구조 파일 내려받기

```
https://files.rcsb.org/download/{pdb_id}.cif
```

- `data/raw/structures/` 에 저장한다 (이 폴더는 `.gitignore` 에 걸려 있다).
- 요청 사이에 0.3초쯤 쉰다.
- mmCIF 파싱은 `Bio.PDB.MMCIFParser` 를 쓴다 (biopython 설치되어 있음).

### 3. 접촉 잔기 찾기

각 구조에서:
- **항체 사슬**: `antibody_dataset_v1.csv` 의 `heavy_entity` 에 해당하는 사슬
- **항원 사슬**: 중쇄·경쇄가 아닌 사슬 (`antigen_desc` 로 확인)
- 두 사슬의 **원자 사이 거리가 4.5 Å 이내**면 그 잔기 쌍을 접촉으로 센다
- 중쇄 쪽 접촉 잔기의 **서열 위치**(0-based 또는 1-based, 어느 쪽인지 기록할 것)를 모은다

> 구현 힌트: `Bio.PDB.NeighborSearch` 를 쓰면 모든 원자 쌍을 다 재지 않아도 된다.
> 전수 비교는 느리다.

### 4. 정렬 좌표로 옮기기 ★ 가장 중요한 단계

접촉 잔기의 위치는 **원본 서열 좌표**다. 이것을 우리가 쓰는 **정렬 좌표(1~120)** 로
옮겨야 1단계·트랙 A의 결과와 비교할 수 있다.

방법: `scripts/prepare_vh_v1.py` 의 `align_to_reference()` 와 같은 방식으로
해당 중쇄를 기준 서열에 정렬하고, 원본 위치 → 정렬 위치 대응표를 만든다.
(그 함수를 복사해 써도 되고, import 해도 된다. **원본 파일은 고치지 말 것.**)

### 5. 분석

| 확인할 것 | 어떻게 |
|---|---|
| 접촉 빈도가 높은 정렬 위치 상위 40개는 어디인가 | 위치별 접촉 횟수 집계 |
| 그중 몇 %가 우리가 정한 CDR 38자리 안에 있는가 | `common.region_mask(CDR_REGIONS)` 와 비교 |
| 접촉 빈도와 1단계 엔트로피 사이에 상관이 있는가 | `results/position_conservation_entropy_v2.csv` 의 `entropy_bits` 와 상관계수 |
| 항원 종류에 따라 접촉 패턴이 다른가 | 클래스별로 나눠 비교 |

**가장 중요한 숫자: "실제 접촉 잔기 중 CDR 안에 든 비율".**
이것이 70~80% 이상이면 우리 CDR 가정이 타당하다. 50% 근처면 가정을 다시 봐야 한다.

## 산출물

```
scripts/stage3_contacts_v1.py              구조 내려받기 + 접촉 계산
results/trackB_contact_residues_v1.csv     sequence_id, 정렬위치, 접촉횟수
results/trackB_position_summary_v1.csv     정렬위치별 접촉 빈도 + region + 엔트로피
results/trackB_fig1_contact_profile_v1.png 위치별 접촉 빈도 (CDR 음영 표시)
results/trackB_fig2_entropy_vs_contact_v1.png  엔트로피 vs 접촉 빈도 산점도
results/trackB_report_v1.txt               수치 요약
docs/탐구일지.md 에 "트랙B" 항목 추가
```

CSV 첫 열은 반드시 `sequence_id` (`7K43_2|VH` 형식)로 한다.
그림의 축 라벨·제목은 **영어**, 주석과 문서는 **한국어**.

## 주의

- **구조가 있는 항체만 쓴다** → 전체 항체를 대표하지 않는다. 이 한계를 보고서에 적을 것.
- 4.5 Å 은 흔히 쓰는 기준이지만 임의의 선택이다. **4.0 / 5.0 Å 으로도 돌려보고
  결론이 바뀌는지 확인하면 좋다** (기준값에 따라 결과가 흔들리는지가 중요하다).
- 구조에 빠진 잔기(disordered)가 있어서 서열 번호와 구조 번호가 어긋날 수 있다.
  어긋남을 어떻게 처리했는지 반드시 기록한다.
- **결과가 가정과 달라도 그대로 쓴다.** "CDR 가정이 틀렸다"는 것도 훌륭한 결과다.

## git

```powershell
git checkout -b track-b-structure
git add scripts/stage3_*.py results/trackB_* docs/탐구일지.md
git commit -m "트랙B: 항원 접촉 잔기 추출과 CDR 가정 검증"
git push -u origin track-b-structure
```
