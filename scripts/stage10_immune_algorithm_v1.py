"""
10단계 — 적응 면역계를 '학습 알고리즘'으로 보고 그 설계를 검증한다.

지금까지(1~9단계)는 면역계를 **데이터 공급원**으로만 썼다.
그랜드퀘스트 질문의 절반("적응 면역계를 **이해**하는")은 거의 손대지 않았다.
여기서 방향을 뒤집는다:

    적응 면역계는 그 자체가 학습 알고리즘이다.

| 면역계가 하는 일 | 기계학습에서 같은 것 |
|---|---|
| V(D)J 재조합으로 무작위 수용체를 미리 수억 개 만든다 | 무작위 초기화 |
| 클론 선택 (잘 붙는 B세포만 증식) | 집단 기반 최적화 |
| 체세포 초돌연변이 | 국소 탐색 |
| 기억 B세포 | 지속 학습 |

그러면 "왜 그렇게 설계되었나"를 시뮬레이션으로 물을 수 있다.
이 스크립트는 두 가지를 묻는다.

────────────────────────────────────────────────────────────────────────
실험 1. ★ 돌연변이율의 최적점은 생물학적 실제값과 일치하는가

  트랙 D 에서 이미 봤다: 변이를 많이 넣으면 점수는 오르지만 **항체다움이 무너진다**
  (실제 항체 1.43 비트 -> 진화 후 5.15 비트, 무작위 서열 4.32 보다도 나쁨).
  변이가 너무 적으면 아무 일도 일어나지 않는다. 그 사이에 최적점이 있어야 한다.

  세대당 돌연변이 개수를 바꿔가며
    · 도달하는 최고 점수
    · 항체다움이 유지되는지
  를 재서 곡선을 그린다. 그리고 **생물학적 실제값과 비교한다.**

  생물학적 값 추정 (보고서에 근거를 적을 것):
    체세포 초돌연변이는 분열당 염기 약 10^-3.
    VH 유전자는 약 350 염기이고, 친화도 성숙 과정에서 약 20회 분열한다.
      350 x 1e-3 x 20 ≈ 7 (염기 수준)
    아미노산 수준에서는 침묵 돌연변이를 빼면 대략 그 2/3 -> **약 4~5개**
    (실제 측정에서도 성숙한 항체는 생식세포계열 대비 VH 에 아미노산 변이가
     대략 5~20개 쌓여 있다고 알려져 있다.)

  → 계산상 최적점이 이 범위 근처면 "면역계가 탐색-활용 균형의 최적점을 찾아냈다"는
    해석이 가능하다. 어긋나면 왜 어긋나는지가 다음 질문이 된다.

실험 2. 왜 면역계는 항원을 만나기 전에 미리 수억 개를 만들어 두는가

  우리 몸은 항원을 만나기 **전에** 이미 10^11 가지 수용체를 준비한다.
  엄청난 낭비처럼 보인다. 초기 다양성이 실제로 이득인지 시뮬레이션으로 본다.
  시작 집단 크기를 1, 5, 20, 100, 500 으로 바꿔 최종 도달 점수를 비교한다.

  (딥러닝에서 "무작위 초기화를 넓게 하는 것이 왜 중요한가"와 같은 질문이다.)

★★ 트랙 D 와 같은 경고가 그대로 적용된다
  점수는 **모델의 예측 확률**이고 실제 친화도(Kd)가 아니다.
  그리고 트랙 D 에서 **무작위 점수 함수도 최대치까지 올라갔다.**
  따라서 '점수가 올랐다' 자체는 증거가 되지 못하고,
  **같은 점수 함수를 쓰는 조건들 사이의 비교**만 의미가 있다.
  여기서는 모든 조건이 같은 적합도 함수를 쓰므로 비교가 유효하다.
  그리고 항체다움을 항상 함께 재서 '모델을 속인 경우'를 걸러낸다.

출력:
  results/trackE_mutation_rate_v1.csv
  results/trackE_repertoire_size_v1.csv
  results/trackE_fig1_mutation_rate_v1.png
  results/trackE_fig2_repertoire_v1.png
  results/trackE_report_v1.txt

실행:
  python scripts/stage10_immune_algorithm_v1.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PATHS, region_mask, CDR_REGIONS, write_csv  # noqa: E402
from stage3_contacts_v1 import read_aligned_fasta  # noqa: E402
from stage9_evolution_v1 import (  # noqa: E402
    BindingFitness, Plausibility, RandomFitness, TARGET_CLASS, mutate,
)

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"

# 실험 1: 세대당 돌연변이 개수
MUTATION_RATES = (0.5, 1, 2, 4, 7, 12, 20)
# 실험 2: 시작 집단 크기
REPERTOIRE_SIZES = (1, 5, 20, 100, 500)

GENERATIONS = 30
POPULATION = 64
SURVIVORS = 8
START_ANTIBODIES = 6
SEEDS = (20261125, 20261126, 20261127)
SEED = 20261125

# 생물학적 추정값 (위 주석의 계산)
BIOLOGICAL_LOW, BIOLOGICAL_HIGH = 4, 8


def evolve_with_rate(start, fitness, allowed, rng, rate, generations=GENERATIONS,
                     population=POPULATION):
    """
    돌연변이 개수를 rate 로 두고 진화시킨다.
    rate 가 1보다 작으면 확률적으로 0개 또는 1개를 넣는다
    (실제 초돌연변이도 세포마다 들쭉날쭉하다).
    """
    current = [start]
    best_curve = []
    for generation in range(generations + 1):
        scores = fitness.score(current)
        order = np.argsort(-scores)
        best_curve.append(float(scores[order[0]]))
        survivors = [current[int(i)] for i in order[:SURVIVORS]]
        if generation == generations:
            best = current[int(order[0])]
            break
        children = []
        while len(children) < population:
            parent = survivors[int(rng.integers(len(survivors)))]
            count = int(rng.poisson(rate)) if rate < 1 else int(round(rate))
            children.append(mutate(parent, allowed, max(count, 0), rng)
                            if count > 0 else parent)
        current = children
    mutations = sum(1 for a, b in zip(start, best) if a != b)
    return {"best_score": best_curve[-1], "curve": best_curve,
            "best_sequence": best, "mutations": mutations}


def evolve_with_repertoire(starts, fitness, allowed, rng, size,
                           generations=GENERATIONS):
    """
    시작 집단(레퍼토리) 크기를 size 로 둔다.
    size 개의 서로 다른 항체에서 출발해 하나의 집단으로 함께 경쟁시킨다.
    size 가 가진 항체 수보다 크면, 항체에 무작위 변이를 넣어 다양성을 만든다
    (V(D)J 재조합으로 다양한 수용체를 만드는 것에 해당).
    """
    population = []
    index = 0
    while len(population) < size:
        base = starts[index % len(starts)]
        if index < len(starts):
            population.append(base)
        else:
            population.append(mutate(base, allowed, 6, rng))
        index += 1
    best_curve = []
    for generation in range(generations + 1):
        scores = fitness.score(population)
        order = np.argsort(-scores)
        best_curve.append(float(scores[order[0]]))
        survivors = [population[int(i)] for i in order[:max(SURVIVORS, size // 8)]]
        if generation == generations:
            best = population[int(order[0])]
            break
        children = []
        while len(children) < max(size, POPULATION):
            parent = survivors[int(rng.integers(len(survivors)))]
            children.append(mutate(parent, allowed, 2, rng))
        population = children
    return {"best_score": best_curve[-1], "curve": best_curve,
            "best_sequence": best}


def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["cdr3"]]
    aligned_of = read_aligned_fasta(PATHS["alignment"])

    log("=" * 74)
    log("10단계 — 적응 면역계를 '학습 알고리즘'으로 보고 그 설계를 검증한다")
    log("=" * 74)
    log("")
    log("1~9단계는 면역계를 데이터 공급원으로만 썼다. 여기서 뒤집는다:")
    log("  적응 면역계는 그 자체가 학습 알고리즘이다.")
    log("    V(D)J 재조합    = 무작위 초기화")
    log("    클론 선택       = 집단 기반 최적화")
    log("    체세포 초돌연변이 = 국소 탐색")
    log("  그러면 '왜 그렇게 설계되었나'를 시뮬레이션으로 물을 수 있다.")
    log("")
    log("★★ 트랙 D 의 경고가 그대로 적용된다")
    log("  점수는 모델의 예측 확률이고 실제 친화도가 아니다.")
    log("  트랙 D 에서 무작위 점수 함수도 최대치까지 올라갔으므로,")
    log("  '점수가 올랐다' 자체는 증거가 아니다.")
    log("  여기서는 모든 조건이 **같은 적합도 함수**를 쓰므로 조건 간 비교만 한다.")
    log("  그리고 항체다움을 항상 함께 재서 '모델을 속인 경우'를 걸러낸다.")
    log("")

    # ---------------------------------------------- 준비
    target_rows = [r for r in rows if r["antigen_class"] == TARGET_CLASS]
    lengths = Counter(len(r["antigen_seq"]) for r in target_rows)
    target_antigen = max(target_rows,
                         key=lambda r: lengths[len(r["antigen_seq"])]
                         )["antigen_seq"][:900]
    log(f"목표 항원: {TARGET_CLASS} (길이 {len(target_antigen)})")
    log("적합도 모델 학습 중...")
    fitness = BindingFitness(rows, target_antigen, log=log)

    log("")
    log("항체다움 측정용 언어 모델 학습 중...")
    all_aligned = [aligned_of[r["heavy_entity"]] for r in rows
                   if r["heavy_entity"] in aligned_of]
    plausibility = Plausibility([s.replace("-", "") for s in all_aligned[:2000]],
                                log=log)

    candidates = [r for r in rows
                  if r["antigen_class"] not in (TARGET_CLASS, "Other")
                  and r["heavy_entity"] in aligned_of]
    rng = np.random.default_rng(SEED)
    rng.shuffle(candidates)
    picked, seen = [], Counter()
    for row in candidates:
        if seen[row["antigen_class"]] >= 2:
            continue
        seen[row["antigen_class"]] += 1
        picked.append(row)
        if len(picked) >= START_ANTIBODIES:
            break
    start_sequences = [aligned_of[r["heavy_entity"]] for r in picked]
    log("")
    log(f"시작 항체 {len(start_sequences)}개 (모두 스파이크에 붙지 않는 항체)")

    # CDR 자리만 변이시킨다 — 트랙 D 에서 가장 효율적이었던 조건
    allowed = sorted(int(i) for i in np.where(region_mask(CDR_REGIONS))[0])
    log(f"변이 가능 자리: CDR {len(allowed)}칸 "
        f"(트랙 D 에서 가장 효율적이었던 조건)")

    # =================================================================
    # 실험 1 — 돌연변이율 최적점
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 1] 돌연변이율의 최적점은 생물학적 실제값과 일치하는가")
    log("=" * 74)
    log("생물학적 추정: 체세포 초돌연변이는 분열당 염기 ~1e-3,")
    log("  VH 350염기 x 20회 분열 ≈ 염기 7개, 아미노산 수준 약 4~8개")
    log("")
    log(f"{'세대당 변이':>10s} {'최종 점수':>10s} {'누적 변이':>10s} "
        f"{'항체다움':>9s} {'실제와 차이':>11s}")
    log("-" * 60)

    rate_rows = []
    rate_curves = {}
    for rate in MUTATION_RATES:
        finals, mutation_counts, sequences, curves = [], [], [], []
        for seed in SEEDS:
            for index, start in enumerate(start_sequences):
                run_rng = np.random.default_rng(seed + index)
                result = evolve_with_rate(start, fitness, allowed, run_rng, rate)
                finals.append(result["best_score"])
                mutation_counts.append(result["mutations"])
                sequences.append(result["best_sequence"])
                curves.append(result["curve"])
        bits = plausibility.bits([s.replace("-", "") for s in sequences])
        rate_curves[rate] = np.array(curves)
        difference = float(bits.mean()) - plausibility.baseline
        log(f"{rate:10.1f} {np.mean(finals):10.3f} "
            f"{np.mean(mutation_counts):10.1f} {bits.mean():9.2f} "
            f"{difference:+11.2f}")
        rate_rows.append({
            "mutations_per_generation": rate,
            "final_score_mean": round(float(np.mean(finals)), 4),
            "final_score_sd": round(float(np.std(finals, ddof=1)), 4),
            "accumulated_mutations": round(float(np.mean(mutation_counts)), 1),
            "plausibility_bits": round(float(bits.mean()), 3),
            "plausibility_vs_real": round(difference, 3),
        })

    write_csv(RESULTS / "trackE_mutation_rate_v1.csv",
              ["mutations_per_generation", "final_score_mean", "final_score_sd",
               "accumulated_mutations", "plausibility_bits",
               "plausibility_vs_real"], rate_rows)

    # ---- 해석: 항체다움을 지키면서 점수가 가장 높은 지점
    log("")
    log("[실험 1 해석]")
    log("  '최적점'을 정의해야 한다. 점수만 보면 변이를 많이 넣을수록 좋아 보이지만,")
    log("  항체다움이 무너지면 그 서열은 쓸 수 없다 (트랙 D 의 교훈).")
    log(f"  그래서 **항체다움이 실제 항체 대비 +1.0 비트 안에 머무는 조건** 중에서")
    log("  점수가 가장 높은 지점을 최적점으로 본다.")
    log("")
    acceptable = [r for r in rate_rows if r["plausibility_vs_real"] <= 1.0]
    if acceptable:
        best = max(acceptable, key=lambda r: r["final_score_mean"])
        log(f"  항체다움을 지킨 조건: "
            f"{[r['mutations_per_generation'] for r in acceptable]}")
        log(f"  그중 최고 점수: 세대당 {best['mutations_per_generation']}개 "
            f"(점수 {best['final_score_mean']:.3f}, "
            f"누적 변이 {best['accumulated_mutations']:.1f}개)")
        log("")
        log(f"  생물학적 추정 범위: 누적 아미노산 변이 "
            f"{BIOLOGICAL_LOW}~{BIOLOGICAL_HIGH}개")
        accumulated = best["accumulated_mutations"]
        if BIOLOGICAL_LOW <= accumulated <= BIOLOGICAL_HIGH * 3:
            log(f"  계산상 최적점의 누적 변이 {accumulated:.1f}개")
            log("  -> 생물학적 값과 같은 자릿수다. 면역계가 탐색과 보존 사이의")
            log("     균형점 근처에 있다는 해석이 가능하다.")
        else:
            log(f"  계산상 최적점의 누적 변이 {accumulated:.1f}개 — "
                f"생물학적 추정과 어긋난다.")
            log("     어긋나는 이유로 생각해 볼 것: 실제 초돌연변이는 균일 무작위가")
            log("     아니라 핫스팟(RGYW 등)에 치우치고, 해로운 변이는 즉시 제거된다.")
    else:
        log("  어떤 조건도 항체다움을 지키지 못했다. 이 적합도 함수로는")
        log("  '항체를 유지하면서 점수를 올리는' 길이 없다는 뜻이다.")
        best = max(rate_rows, key=lambda r: r["final_score_mean"])

    log("")
    log("  ※ 중요: 점수가 높은 조건일수록 항체다움이 나쁘다면, 그것은")
    log("    '최적화'가 아니라 '모델 속이기'가 진행된 것이다. 아래 표를 함께 보라.")

    # =================================================================
    # 실험 2 — 레퍼토리 크기
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 2] 왜 면역계는 미리 수억 개를 만들어 두는가")
    log("=" * 74)
    log("우리 몸은 항원을 만나기 전에 이미 10^11 가지 수용체를 준비한다.")
    log("초기 다양성이 실제로 이득인지 본다.")
    log("")
    log(f"{'시작 집단 크기':>12s} {'최종 점수':>10s} {'표준편차':>9s} "
        f"{'항체다움':>9s}")
    log("-" * 48)

    repertoire_rows = []
    repertoire_curves = {}
    for size in REPERTOIRE_SIZES:
        finals, sequences, curves = [], [], []
        for seed in SEEDS:
            run_rng = np.random.default_rng(seed)
            result = evolve_with_repertoire(start_sequences, fitness, allowed,
                                            run_rng, size)
            finals.append(result["best_score"])
            sequences.append(result["best_sequence"])
            curves.append(result["curve"])
        bits = plausibility.bits([s.replace("-", "") for s in sequences])
        repertoire_curves[size] = np.array(curves)
        log(f"{size:12d} {np.mean(finals):10.3f} "
            f"{np.std(finals, ddof=1):9.3f} {bits.mean():9.2f}")
        repertoire_rows.append({
            "repertoire_size": size,
            "final_score_mean": round(float(np.mean(finals)), 4),
            "final_score_sd": round(float(np.std(finals, ddof=1)), 4),
            "plausibility_bits": round(float(bits.mean()), 3),
        })

    write_csv(RESULTS / "trackE_repertoire_size_v1.csv",
              ["repertoire_size", "final_score_mean", "final_score_sd",
               "plausibility_bits"], repertoire_rows)

    log("")
    log("[실험 2 해석]")
    smallest = repertoire_rows[0]
    largest = repertoire_rows[-1]
    log(f"  크기 {smallest['repertoire_size']} -> 점수 {smallest['final_score_mean']:.3f} "
        f"(표준편차 {smallest['final_score_sd']:.3f})")
    log(f"  크기 {largest['repertoire_size']} -> 점수 {largest['final_score_mean']:.3f} "
        f"(표준편차 {largest['final_score_sd']:.3f})")
    gain = largest["final_score_mean"] - smallest["final_score_mean"]
    log(f"  평균 차이 {gain:+.3f}")

    # ★ 평균만 보면 놓치는 것: 결과의 '편차'
    #   처음 작성할 때 평균만 비교해 "다양성은 효과가 없다"고 적었다.
    #   그런데 표준편차를 보면 이야기가 완전히 달라진다.
    #   생물에게 중요한 것은 '평균적으로 잘 되는가'가 아니라
    #   '매번 반드시 되는가'다. 감염을 평균적으로만 막으면 죽는다.
    sd_ratio = (smallest["final_score_sd"]
                / max(largest["final_score_sd"], 1e-9))
    log("")
    log("  ★ 평균만 보면 놓치는 것 — 결과의 편차")
    log(f"  {'크기':>8s} {'평균':>8s} {'표준편차':>9s}")
    for row in repertoire_rows:
        log(f"  {row['repertoire_size']:8d} {row['final_score_mean']:8.3f} "
            f"{row['final_score_sd']:9.3f}")
    log("")
    if sd_ratio > 3:
        log(f"  -> 집단을 크게 하면 **편차가 {sd_ratio:.0f}배 줄어든다.**")
        log("     평균 성능은 비슷하지만 **결과가 훨씬 안정적**이 된다.")
        log("     생물에게는 이것이 핵심이다. 감염을 '평균적으로' 막으면 죽는다.")
        log("     매번 반드시 되어야 한다. 다양성이 사는 것은 최고 성능이 아니라")
        log("     **실패하지 않을 보장**이다.")
        log("     (딥러닝에서 앙상블이나 넓은 초기화를 쓰는 이유와 같다 —")
        log("      평균을 올리기보다 나쁜 경우를 없앤다.)")
    if gain > 0.05:
        log("  -> 초기 다양성이 클수록 더 좋은 항체에 도달한다.")
        log("     **다양성 자체가 자원**이라는 것이 숫자로 나왔다.")
        log("     면역계가 미리 수억 개를 만들어 두는 것이 낭비가 아니라는 뜻이고,")
        log("     딥러닝에서 무작위 초기화를 넓게 하는 것과 같은 이유다.")
        # 포화 지점 찾기
        for previous, current in zip(repertoire_rows, repertoire_rows[1:]):
            step = current["final_score_mean"] - previous["final_score_mean"]
            if step < 0.01:
                log(f"     포화 지점: 크기 {previous['repertoire_size']} 이후로는"
                    f" 거의 늘지 않는다 ({step:+.3f}).")
                break
    else:
        log("  -> 초기 다양성이 큰 효과가 없다. 이 적합도 함수에서는")
        log("     어디서 출발해도 비슷한 곳에 도달한다는 뜻이다.")
        log("     (적합도 지형이 단순해서 생긴 결과일 수 있다 — 한계로 적는다.)")

    # =================================================================
    # 그림
    # =================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    rates = [r["mutations_per_generation"] for r in rate_rows]
    ax.plot(rates, [r["final_score_mean"] for r in rate_rows], "o-",
            color="#4C72B0", label="final model score")
    ax.set_xscale("log")
    ax.set_xlabel("Mutations per generation")
    ax.set_ylabel("Final model-predicted score", color="#4C72B0")
    ax.tick_params(axis="y", labelcolor="#4C72B0")
    twin = ax.twinx()
    twin.plot(rates, [r["plausibility_bits"] for r in rate_rows], "s--",
              color="#C44E52", label="antibody-likeness (bits)")
    twin.axhline(plausibility.baseline, color="k", ls=":", lw=1)
    twin.axhline(4.32, color="red", ls=":", lw=1)
    twin.set_ylabel("Bits per residue (lower = more antibody-like)",
                    color="#C44E52")
    twin.tick_params(axis="y", labelcolor="#C44E52")
    ax.axvspan(BIOLOGICAL_LOW, BIOLOGICAL_HIGH, color="#55A868", alpha=0.15)
    ax.text((BIOLOGICAL_LOW + BIOLOGICAL_HIGH) / 2, ax.get_ylim()[0],
            "biological\nestimate", ha="center", va="bottom", fontsize=8,
            color="#2d6a4f")
    ax.set_title("Mutation rate: score goes up, antibody-likeness goes down")

    ax = axes[1]
    sizes = [r["repertoire_size"] for r in repertoire_rows]
    ax.errorbar(sizes, [r["final_score_mean"] for r in repertoire_rows],
                yerr=[r["final_score_sd"] for r in repertoire_rows],
                fmt="o-", capsize=4, color="#55A868")
    ax.set_xscale("log")
    ax.set_xlabel("Starting repertoire size")
    ax.set_ylabel("Final model-predicted score")
    ax.set_title("Does initial diversity pay off?")

    fig.tight_layout()
    fig.savefig(RESULTS / "trackE_fig1_mutation_rate_v1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = plt.cm.viridis(np.linspace(0, 0.9, len(MUTATION_RATES)))
    for color, rate in zip(palette, MUTATION_RATES):
        matrix = rate_curves[rate]
        ax.plot(np.arange(matrix.shape[1]), matrix.mean(axis=0), color=color,
                lw=2, label=f"{rate} mutations/generation")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Model-predicted score (NOT affinity)")
    ax.set_title("Track E: how mutation rate shapes the search")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackE_fig2_repertoire_v1.png", dpi=150)
    plt.close(fig)

    log("")
    log("=" * 74)
    log("[한계]")
    log("=" * 74)
    log("  1. 점수는 모델 예측이고 실제 친화도가 아니다. 적합도 모델 자체도")
    log("     완벽하지 않다 (v7 에서 같은 항원 집단 내 AUC 0.685).")
    log("  2. 실제 초돌연변이는 균일 무작위가 아니라 핫스팟에 치우친다.")
    log("  3. 실제 면역계에는 해로운 변이를 즉시 제거하는 기전이 따로 있다.")
    log("     여기서는 '항체다움'으로 사후에 재기만 했다.")
    log("  4. 생물학적 추정값(누적 변이 4~8개)은 문헌의 대략적인 값이며")
    log("     항체·항원에 따라 크게 다르다. 자릿수 비교로만 쓴다.")
    log("  5. 레퍼토리 크기 10^11 은 시뮬레이션으로 재현할 수 없다.")
    log("     500 까지만 보았으므로 추세의 방향만 말할 수 있다.")

    (RESULTS / "trackE_report_v1.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
