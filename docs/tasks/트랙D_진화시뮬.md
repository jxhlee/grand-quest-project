# 트랙 D — 4단계: 돌연변이와 선택으로 항체를 "진화"시켜라

## 먼저 읽을 것

1. [`docs/연구설계.md`](../연구설계.md)
2. [`docs/작업분담.md`](../작업분담.md) — 특히 §3.5 점수 함수 규약

**`scripts/common.py` 와 `data/processed/` 의 파일은 고치지 않는다.**

## 이 트랙이 답할 질문

실제 면역계에서 항체는 **체세포 과돌연변이(somatic hypermutation)** 와
**선택**을 반복하며 항원에 더 잘 붙도록 다듬어진다. 이것을 컴퓨터로 흉내 내본다.

> ## 변이를 CDR 38자리에만 줄 때와 전체 120자리에 줄 때,
> ## 점수가 오르는 속도가 다른가?

1단계에서 자연의 항체는 CDR에서만 심하게 변한다는 것을 확인했다(엔트로피 2.40배).
**자연이 그렇게 하는 데에는 이유가 있을까?** 그걸 시뮬레이션으로 확인한다.

## ★ 가장 중요한 경고

**모델이 내는 숫자는 "예측 점수"이지 "항체 친화도(Kd)"가 아니다.**

- 보고서에 "친화도가 올랐다"고 쓰면 **틀린 것**이다
- "모델 점수가 올랐다"고 써야 한다
- 점수가 오르는 것은 당연하다 — 점수가 높은 것만 골라 남겼으니까.
  **진짜 질문은 "얼마나 빨리, 어떤 조건에서 더 빨리 오르는가"다**
- 안내문 평가 항목에도 "근거를 갖춘 해석"이 있다. 이 구분이 바로 그것이다

## 할 일

### 1. 점수 함수 붙이기 (트랙 A를 기다리지 말 것)

`common.py` 에 이미 두 개가 있다:

```python
from common import ConservationScoringModel, RandomScoringModel, load_dataset

scorer = ConservationScoringModel()        # 위치별 빈도 기반 기준선
scores = scorer.score(["EVQLVESGGG...", ...])   # (n,) float, 클수록 좋음
```

- `RandomScoringModel` — 배관 점검용. 이걸로 돌렸을 때 점수가 안 오르는 것이 **정상**이다.
  (무작위 점수인데도 점수가 오른다면 코드에 버그가 있다는 뜻 → 꼭 확인할 것)
- `ConservationScoringModel` — "전형적인 항체처럼 보이는 정도"를 로그 확률로 매긴다.
  진짜 결합 예측이 아니다. 기준선이다.
- 트랙 A가 `scripts/stage2_scoring_model.py` 를 내놓으면 그때 바꿔 끼운다.
  **`ScoringModel` 인터페이스만 맞추면 코드를 안 고쳐도 된다.**

### 2. 진화 루프 만들기

```
1. 시작 집단: 실제 항체 서열 N개 (예: N=50)
2. 매 세대:
   a. 각 서열에 무작위 변이를 M개 준다 (변이 위치는 설정에 따라 다름)
   b. 자식까지 합쳐 점수를 매긴다
   c. 점수 상위 N개만 남긴다 (선택)
   d. 세대별 최고점·평균점·다양성을 기록한다
3. G세대 반복 (예: G=100)
```

구현 주의:
- 변이는 **갭(`-`)이 아닌 위치에만** 준다
- 서열 길이 120을 유지한다 (삽입·결실은 넣지 않는다 — 한계로 기록)
- **난수 시드를 고정**하고 **여러 시드로 반복**한다 (한 번 돌린 결과는 못 믿는다.
  최소 5회 반복해서 평균과 범위를 함께 그린다)

### 3. 비교할 조건 ★ 이게 실험의 핵심

| 조건 | 변이를 줄 위치 | 확인하려는 것 |
|---|---|---|
| `all` | 120자리 전체 | 기준 |
| `cdr-only` | CDR 38자리만 | **자연의 전략** |
| `fr-only` | Framework 82자리만 | 대조군 (오르면 안 됨) |
| `cdr3-only` | CDR3 12자리만 | 가장 좁은 범위 |
| `random-scorer` | 전체 (무작위 점수) | **버그 점검용 음성 대조군** |

`common.region_mask(["CDR1","CDR2","CDR3"])` 로 변이 가능 위치 마스크를 얻는다.

추가로 바꿔볼 변수 (시간이 되면):
- 세대당 변이 수 M (1, 3, 5, 10)
- 집단 크기 N (20, 50, 200)
- 선택 강도 (상위 몇 %를 남기는가)

### 4. 측정할 값

| 값 | 왜 |
|---|---|
| 세대별 최고 점수 | 얼마나 올랐나 |
| 세대별 평균 점수 | 집단 전체가 올랐나, 한 놈만 좋아졌나 |
| **점수가 특정 수준에 도달한 세대 수** | "몇 세대 만에 오르는가"에 대한 직접적인 답 |
| 집단 내 서열 다양성 (평균 쌍별 동일성) | 다양성이 빨리 사라지면 조기 수렴 |
| 변이 중 실제로 살아남은 위치 분포 | 선택이 어디를 고르는가 |

**마지막 항목이 특히 재미있다.** 변이를 전체에 줬는데 살아남은 변이가 CDR에 몰린다면,
"선택만으로도 자연의 CDR 집중이 재현된다"는 뜻이다. 이건 아주 좋은 결과다.

## 산출물

```
scripts/stage4_evolve_v1.py                진화 시뮬레이션
results/trackD_generations_v1.csv          세대별 점수 (조건, 시드, 세대, 최고, 평균, 다양성)
results/trackD_summary_v1.csv              조건별 요약 (도달 세대, 최종 점수)
results/trackD_surviving_mutations_v1.csv  살아남은 변이의 위치 분포
results/trackD_fig1_score_curves_v1.png    세대별 점수 곡선 (조건별, 시드 범위 음영)
results/trackD_fig2_mutation_positions_v1.png  살아남은 변이 위치 (CDR 음영 표시)
results/trackD_report_v1.txt
docs/탐구일지.md 에 "트랙D" 항목 추가
```

> **실제로 나온 파일 이름은 위 계획과 다르다** (계획은 그대로 남겨 둔다).
> 실제: `trackD_evolution_v1.csv` · `trackD_evolution_summary_v1.csv` ·
> `trackD_fig1_evolution_v1.png` · `trackD_fig2_plausibility_v1.png` ·
> `trackD_report_v1.txt`, 스크립트는 `scripts/stage9_evolution_v1.py`
> (계획의 `stage4_evolve_v1.py` 가 아니다). 살아남은 변이의 위치 분포는 별도 csv 없이
> `trackD_fig2_plausibility_v1.png` 과 보고 txt 안에 들어갔다.

## 반드시 보고서에 적을 한계

- 점수는 모델 예측값이고 실제 친화도가 아니다 (**가장 중요**)
- 점수 함수가 틀렸다면 시뮬레이션 전체가 틀린 방향으로 간다
- 실제 체세포 과돌연변이는 위치마다 확률이 다르다(hotspot). 우리는 균등 확률로 했다
- 삽입·결실을 넣지 않았다. 실제 CDR3는 길이가 변한다
- 항체가 실제로 만들어질 수 있는지(발현, 안정성, 응집)는 전혀 고려하지 않았다
- 세대 수와 실제 면역 반응의 시간을 대응시킬 근거가 없다

## git

```powershell
git checkout -b track-d-evolution
git add scripts/stage4_*.py results/trackD_* docs/탐구일지.md
git commit -m "트랙D: 돌연변이-선택 시뮬레이션, 변이 범위에 따른 점수 상승 비교"
git push -u origin track-d-evolution
```
