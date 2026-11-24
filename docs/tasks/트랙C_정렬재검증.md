# 트랙 C — 1단계′: 정렬이 결과를 왜곡했는지 확인하라

## 먼저 읽을 것

1. [`docs/연구설계.md`](../연구설계.md)
2. [`docs/작업분담.md`](../작업분담.md)
3. [`docs/탐구일지.md`](../탐구일지.md) 의 2026-11-24 (3) 항목 — 1단계 결과와 한계

**`scripts/common.py` 와 `data/processed/` 의 기존 파일은 고치지 않는다.**
(새 정렬 파일은 **새 이름**으로 만든다. 예: `vh_aligned_v2.fasta`)

## 이 트랙이 답할 질문

1단계에서 "CDR 엔트로피가 Framework의 2.40배"라는 결론을 냈다.
그런데 그 결론은 **우리가 만든 정렬 위에서 계산한 것**이고, 그 정렬에는 알려진 결함이 있다.

현재 정렬 방식(`scripts/prepare_vh_v1.py`):
기준 서열 하나(10EN, 길이 120)를 정해 모든 서열을 거기에 쌍별 정렬한 뒤
기준 좌표에 투영했다. **기준 서열에 없는 삽입 구간은 버린다.**

이미 확인된 피해:
- 정렬은 CDR3에 **12칸**만 준다
- 원본 서열에서 직접 센 CDR-H3 길이는 평균 **14.0**, 최대 **40**
- **57.7%의 항체가 12칸을 넘는다** → 과반수의 CDR3가 잘려 있다
- CDR3 구간의 갭 비율이 9.1%로 다른 영역(0.0~2.5%)보다 훨씬 높다

> ## 정렬을 제대로 하면 "CDR이 FR의 2.40배"라는 결론이 유지되는가?
> ## 아니면 그 숫자 자체가 정렬의 부작용인가?

## 할 일

### 1. 원본 CDR3 길이 분포 확인 (가장 빠르고 확실한 것)

`data/processed/antibody_dataset_v1.csv` 의 `heavy_seq`(정렬 전 원본)에서
CDR-H3를 직접 잘라 길이 분포를 구한다.

자르는 방법 (Kabat 정의에 가까운 근사):
- 끝: FR4 모티프 `W[GA][QKRHEA]G` 의 마지막 출현 위치 직전
- 시작: 그 앞에서 가장 가까운 `C`(보존 Cys) 바로 다음
- 길이가 1~40 범위를 벗어나면 실패로 센다

> 이 코드는 `scripts/stage2_classify_v2.py` 의 `extract_cdr3()` 에 이미 있다.
> **import 해서 쓰거나 복사해서 쓴다.** 같은 정의를 쓰는 것이 중요하다.

확인할 것: 길이 분포, 중앙값, 12를 넘는 비율, 항원 클래스별로 길이가 다른가.

### 2. 더 나은 정렬 만들기 (아래 중 **하나 이상**)

**방법 A — 영역을 나눠 따로 정렬 (권장, 도구 설치 불필요)**
1. 보존 모티프로 서열을 FR1 / CDR1 / FR2 / CDR2 / FR3 / CDR3 / FR4 토막으로 나눈다
2. Framework 토막은 길이가 거의 같으니 그대로 쌓는다
3. CDR 토막은 **각 CDR에서 가장 긴 것에 맞춰** 칸을 넉넉히 주고,
   짧은 것은 가운데에 갭을 넣는다 (IMGT가 쓰는 방식과 비슷하다)
4. 결과적으로 정렬 길이가 120보다 길어진다 (CDR3가 40칸까지 늘어날 수 있다)

**방법 B — MSA 도구 쓰기**
`pip install pymsa` 또는 MAFFT/Clustal Omega 바이너리를 구할 수 있으면 쓴다.
3,765개 전체가 느리면 **무작위로 500개만** 뽑아서 해도 된다
(그 경우 v1도 같은 500개로 다시 계산해서 공정하게 비교할 것).

**방법 C — ANARCI 등 항체 번호 체계 도구**
`pip install anarci` 가 되면 IMGT 번호를 직접 붙일 수 있다. 가장 정확하지만
설치가 까다로울 수 있다. 실패하면 실패했다고 기록하고 A로 간다.

### 3. 같은 분석을 새 정렬에서 다시 돌리기

`scripts/stage1_analysis_v2.py` 와 **같은 계산**을 새 정렬에 적용한다.
(그 스크립트를 복사해 `stage1_analysis_v3.py` 로 만들고 입력 경로와 영역 경계만 바꾼다)

### 4. v2 vs v3 비교 ★ 핵심 산출물

| 지표 | v2 (기존 정렬) | v3 (새 정렬) |
|---|---|---|
| CDR1 평균 엔트로피 | 2.09 | ? |
| CDR2 평균 엔트로피 | 2.43 | ? |
| CDR3 평균 엔트로피 | 3.12 | ? |
| FR 전체 평균 엔트로피 | 1.069 | ? |
| **CDR / FR 비율** | **2.40배** | **?** |
| CDR3 갭 비율 | 0.091 | ? |

**예상:** CDR3를 제대로 펼치면 CDR3 엔트로피가 더 **올라가고**, 비율도 2.40보다 커질 것이다.
하지만 반대로 나올 수도 있다 (갭이 늘면 비교 가능한 서열 수가 줄어 엔트로피가 내려갈 수 있다).
**예상과 다르게 나오면 그대로 쓰고 원인을 따진다.**

## 산출물

```
scripts/stage1_realign_v3.py               새 정렬 만들기
scripts/stage1_analysis_v3.py              새 정렬에서 같은 분석
data/processed/vh_aligned_v3.fasta         새 정렬 결과 (기존 파일 덮어쓰지 말 것)
results/trackC_cdr3_length_v1.csv          원본 CDR3 길이 분포
results/trackC_alignment_comparison_v1.csv v2 vs v3 지표 비교표
results/trackC_fig1_cdr3_length_v1.png
results/trackC_fig2_entropy_v2_vs_v3_v1.png  두 정렬의 위치별 엔트로피 겹쳐 그리기
results/trackC_report_v1.txt
docs/탐구일지.md 에 "트랙C" 항목 추가
```

## 주의

- **새 정렬을 `vh_aligned_v1.fasta` 에 덮어쓰면 다른 트랙이 전부 깨진다.** 절대 금지.
- 정렬 길이가 바뀌면 `common.REGIONS`(1~120 기준)를 그대로 쓸 수 없다.
  새 좌표의 영역 경계를 **새 스크립트 안에서 따로 정의**한다. `common.py` 는 건드리지 않는다.
- 두 정렬을 비교할 때는 **같은 서열 집합**에 대해 비교해야 공정하다.
- 엔트로피는 서열 수가 적은 위치에서 낮게 나오는 편향이 있다(유한 표본 편향).
  새 정렬은 갭이 많아져 위치별 서열 수가 줄 수 있으니, **위치별 관측 서열 수를 꼭 함께 기록**한다.

## git

```powershell
git checkout -b track-c-realign
git add scripts/stage1_*v3*.py data/processed/vh_aligned_v3.fasta results/trackC_* docs/탐구일지.md
git commit -m "트랙C: 정렬 재검증, CDR3 절단이 결론에 준 영향"
git push -u origin track-c-realign
```
