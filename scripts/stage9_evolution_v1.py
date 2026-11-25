"""
트랙 D / 9단계 — 돌연변이와 선택을 반복하면 모델 점수가 오르는가 (진화 시뮬레이션).

계획서 4단계에 해당한다. 항체가 몸속에서 실제로 하는 일을 흉내낸다:
  B세포는 항원을 만나면 CDR 위주로 돌연변이를 일으키고, 더 잘 붙는 것만 살아남는다
  (체세포 초돌연변이 + 친화도 성숙). 그것을 컴퓨터로 반복한다.

    1세대: 시작 항체에 무작위 돌연변이 -> 점수 매김 -> 상위만 남김
    2세대: 살아남은 것에 또 돌연변이 -> ... (반복)

★★ 가장 중요한 주의 (보고서에 반드시 적을 것)
  여기서 '점수'는 **내가 만든 모델이 예측한 확률**이고 **실제 친화도(Kd)가 아니다.**
  "친화도가 올랐다"고 쓰면 틀린 것이고 "모델 점수가 올랐다"고 써야 한다.
  그리고 점수가 오르는 것은 **당연하다** — 점수를 올리도록 고르고 있으니까.
  따라서 "점수가 올랐다"는 것 자체는 발견이 아니다.

진짜로 답할 질문 세 가지:

  (1) **무작위 점수 함수로도 점수가 오르는가?** (음성 대조)
     점수를 무작위로 주는 함수로 같은 과정을 돌린다. 여기서도 '점수가 오르면'
     그것은 최적화가 아니라 **선택 편향**일 뿐이다. 이 대조가 없으면
     "AI가 항체를 개량했다"는 착각을 하게 된다.

  (2) **어디를 변이시키는 것이 효율적인가?** — 가설 H3 를 생성 과제에서 다시 묻는다
     조건: 전체 / CDR만 / 접촉 자리만(트랙B 실측) / Framework만
     v3·v6 에서 H3 는 '분류' 과제에서 두 번 기각됐다.
     생성·최적화 과제에서는 다를 수 있다. 같은 질문, 다른 과제.

  (3) ★ **진화한 서열이 아직 '항체처럼' 생겼는가?**
     점수만 올리면 모델을 속이는 괴상한 서열이 나온다(적대적 예시).
     그래서 v6-A 언어 모델로 **서열이 얼마나 항체다운지**(비트/잔기)를 함께 잰다.
     점수는 오르는데 항체다움이 무너진다면, 그 결과는 쓸 수 없다.
     이 점검을 넣지 않으면 '성공'처럼 보이는 쓰레기를 얻는다.

적합도(점수) 함수:
  v7 의 결합 예측 모델을 그대로 쓴다 — (항체, 목표 항원) 쌍이 결합할 확률.
  목표 항원은 SARS-CoV-2 스파이크로 한다 (데이터가 가장 많아 모델이 가장 믿을 만하다).
  시작 항체는 **스파이크에 붙지 않는 항체들**(독감·HIV·라이소자임 등)로 한다.
  즉 "다른 것에 붙는 항체를 스파이크에 붙게 개량할 수 있나"를 묻는 셈이다.

  ※ v7 에서 이 모델은 같은 항원 집단 내 AUC 0.685 였고, 처음 보는 집단에는 0.52 였다.
    스파이크는 학습에 많이 들어 있으므로 '아는 집단'에 해당한다. 그래도 0.685 는
    완벽과 거리가 멀다. 점수를 절대적으로 믿을 수 없다는 뜻이고, 이것도 한계로 적는다.

출력:
  results/trackD_evolution_v1.csv          세대별 점수·항체다움
  results/trackD_evolution_summary_v1.csv  조건별 최종 요약
  results/trackD_fig1_evolution_v1.png
  results/trackD_fig2_plausibility_v1.png
  results/trackD_report_v1.txt

실행:
  python scripts/stage9_evolution_v1.py
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CDR_REGIONS, FR_REGIONS, PATHS, region_mask, write_csv,
)
from stage2_lm_v5a_ngram import NgramLM, cdr_spans  # noqa: E402
from stage3_contacts_v1 import column_map, read_aligned_fasta  # noqa: E402
from stage4_binding_v4 import (  # noqa: E402
    composition, cross_product, make_negatives, physchem, reduced_composition,
)
from stage7_binding_v7 import (  # noqa: E402
    PATCH, complementarity_features, patch_profiles, property_profile,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
CONTACT_SUMMARY = RESULTS / "trackB_position_summary_v1.csv"

TARGET_CLASS = "SARS-CoV-2_Spike"
POPULATION = 64              # 세대마다 유지하는 후보 수
SURVIVORS = 8                # 상위 몇 개를 남겨 다음 세대의 부모로 쓸지
GENERATIONS = 30
MUTATIONS_PER_CHILD = 2      # 자식 하나에 넣는 돌연변이 개수
START_ANTIBODIES = 6         # 시작 항체 개수 (서로 독립적으로 진화시킨다)
SEEDS = (20261125, 20261126, 20261127)
TOP_CONTACT_K = 38
AA20 = "ACDEFGHIKLMNPQRSTVWY"
SEED = 20261125


# ===================================================================== 적합도

class BindingFitness:
    """
    v7 의 결합 예측 모델을 적합도 함수로 쓴다.
    score(서열) = 이 서열이 목표 항원에 결합할 확률 (0~1, 클수록 좋음).

    ★ 이 숫자는 모델의 예측이고 실제 친화도가 아니다.
    """

    name = "binding_probability"

    def __init__(self, rows, target_antigen, log=print):
        self.target_antigen = target_antigen
        self.target_patches = patch_profiles(target_antigen)
        self.target_physchem = np.hstack([physchem(target_antigen),
                                          composition(target_antigen)])
        self.target_small = np.hstack([reduced_composition(target_antigen),
                                       physchem(target_antigen)])

        cdr3 = [r["cdr3"] for r in rows]
        cdr1 = [r["cdr1"] for r in rows]
        cdr2 = [r["cdr2"] for r in rows]
        vh = [r["vh_seq"] for r in rows]
        antigens = [r["antigen_seq"][:900] for r in rows]
        cluster = np.array([int(r["antigen_cluster"]) for r in rows])
        classes = np.array([r["antigen_class"] for r in rows])

        ab = np.vstack([self._antibody_block(v, c3, c1, c2)
                        for v, c3, c1, c2 in zip(vh, cdr3, cdr1, cdr2)])
        ab_small = np.vstack([np.hstack([reduced_composition(c), physchem(c)])
                              for c in cdr3])
        ag = np.vstack([np.hstack([physchem(s), composition(s)])
                        for s in antigens])
        ag_small = np.vstack([np.hstack([reduced_composition(s), physchem(s)])
                              for s in antigens])
        cdr3_property = np.vstack([property_profile(c).mean(axis=0) for c in cdr3])
        patches = [patch_profiles(s) for s in antigens]

        rng = np.random.default_rng(SEED)
        features, targets = [], []
        for stage in range(4):                       # 양성 1 + 음성 3
            if stage == 0:
                index = np.arange(len(rows))
            else:
                partner, _ = make_negatives(cluster, classes, rng)
                index = partner
            complementarity = np.vstack([
                complementarity_features(cdr3_property[i], patches[j])
                for i, j in zip(range(len(rows)), index)])
            features.append(np.hstack([ab, ag[index],
                                       cross_product(ab_small, ag_small[index]),
                                       complementarity]))
            targets.append(np.ones(len(rows)) if stage == 0
                           else np.zeros(len(rows)))
        x = np.vstack(features)
        y = np.concatenate(targets)

        self.scaler = StandardScaler().fit(x)
        self.model = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.08, random_state=SEED)
        self.model.fit(self.scaler.transform(x), y)
        log(f"  적합도 모델 학습 완료 (학습 표본 {len(y):,}개, "
            f"특징 {x.shape[1]}차원)")

    @staticmethod
    def _antibody_block(vh, cdr3, cdr1, cdr2):
        return np.hstack([physchem(cdr3), physchem(cdr1), physchem(cdr2),
                          composition(vh)])

    def _features(self, sequences):
        rows = []
        for sequence in sequences:
            ungapped = sequence.replace("-", "")
            spans = cdr_spans(ungapped)
            cdr3 = (ungapped[spans["CDR3"][0]:spans["CDR3"][1]]
                    if "CDR3" in spans else "")
            cdr1 = (ungapped[spans["CDR1"][0]:spans["CDR1"][1]]
                    if "CDR1" in spans else "")
            cdr2 = (ungapped[spans["CDR2"][0]:spans["CDR2"][1]]
                    if "CDR2" in spans else "")
            ab = self._antibody_block(ungapped, cdr3, cdr1, cdr2)
            ab_small = np.hstack([reduced_composition(cdr3), physchem(cdr3)])
            cdr3_property = property_profile(cdr3).mean(axis=0) if cdr3 \
                else np.zeros(5, dtype=np.float32)
            complementarity = complementarity_features(cdr3_property,
                                                       self.target_patches)
            rows.append(np.hstack([ab, self.target_physchem,
                                   cross_product(ab_small[None, :],
                                                 self.target_small[None, :])[0],
                                   complementarity]))
        return np.vstack(rows)

    def score(self, sequences):
        features = self.scaler.transform(self._features(sequences))
        return self.model.predict_proba(features)[:, 1]


class RandomFitness:
    """
    ★ 음성 대조. 서열과 **무관한** 점수를 준다.

    ☆ 첫 판에서 저지른 실수 (기록용):
      처음에는 호출마다 새 난수를 돌려줬다(`rng.random(n)`).
      그러면 같은 서열도 매번 점수가 달라지므로 '진화'가 아무 의미가 없고,
      64개 중 최대값을 고르는 것이 되어 점수가 저절로 0.98 근처까지 올라간다.
      실제로 그렇게 나왔고(최종 0.983), 진짜 모델(0.823)보다 높아서
      비교가 불가능했다.

      음성 대조는 **같은 서열에 항상 같은 점수**를 주면서 그 점수가 결합과
      무관해야 한다. 그래서 '서열을 고정된 무작위 방향으로 투영한 값'을 쓴다.
      서열이 바뀌면 점수가 바뀌지만 그 관계는 아무 의미가 없다 —
      이것이 올바른 음성 대조다.
    """

    name = "random_fixed"

    def __init__(self, seed=SEED):
        rng = np.random.default_rng(seed)
        # 120자리 x 21종에 고정된 무작위 가중치를 둔다
        self.weights = rng.normal(size=(120, 21)).astype(np.float32)
        self.index = {aa: i for i, aa in enumerate(AA20)}

    def score(self, sequences):
        out = np.zeros(len(sequences), dtype=float)
        for row, sequence in enumerate(sequences):
            total = 0.0
            for position, char in enumerate(sequence[:120]):
                total += self.weights[position, self.index.get(char, 20)]
            out[row] = total
        # 0~1 로 눌러 담는다 (점수 크기를 실제 모델과 비슷한 범위로)
        return 1.0 / (1.0 + np.exp(-out / 10.0))


# ===================================================================== 항체다움

class Plausibility:
    """
    v5-A 의 n-gram 언어 모델로 '이 서열이 얼마나 항체다운지'를 잰다.
    비트/잔기가 낮을수록 항체답다. 점수만 올리다 괴상해지는 것을 잡아내는 장치다.
    """

    def __init__(self, sequences, log=print):
        self.model = NgramLM(3).fit(sequences)
        baseline, _ = self.model.bits_per_residue(sequences[:300])
        self.baseline = baseline
        log(f"  항체다움 기준: 실제 항체 {baseline:.3f} 비트/잔기 "
            f"(무작위는 4.32)")

    def bits(self, sequences):
        return np.array([self.model.bits_per_residue([s])[0]
                         for s in sequences])


# ===================================================================== 진화

def mutate(sequence, allowed_positions, count, rng):
    """허용된 자리 중 count 군데를 무작위 아미노산으로 바꾼다."""
    chars = list(sequence)
    usable = [p for p in allowed_positions if p < len(chars) and chars[p] != "-"]
    if not usable:
        return sequence
    for position in rng.choice(usable, size=min(count, len(usable)),
                               replace=False):
        chars[int(position)] = AA20[rng.integers(20)]
    return "".join(chars)


def evolve(start, fitness, allowed_positions, rng, generations=GENERATIONS):
    """
    돌연변이 -> 점수 -> 상위 선택을 반복한다.
    돌려주는 값: 세대별 기록 리스트
    """
    population = [start]
    history = []
    for generation in range(generations + 1):
        scores = fitness.score(population)
        order = np.argsort(-scores)
        survivors = [population[int(i)] for i in order[:SURVIVORS]]
        history.append({
            "generation": generation,
            "best_score": float(scores[order[0]]),
            "mean_score": float(scores.mean()),
            "best_sequence": population[int(order[0])],
            "mutations_from_start": sum(1 for a, b
                                        in zip(start, population[int(order[0])])
                                        if a != b),
        })
        if generation == generations:
            break
        children = []
        while len(children) < POPULATION:
            parent = survivors[int(rng.integers(len(survivors)))]
            children.append(mutate(parent, allowed_positions,
                                   MUTATIONS_PER_CHILD, rng))
        population = children
    return history


# ===================================================================== main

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
    log("트랙 D / 9단계 — 돌연변이와 선택으로 모델 점수가 오르는가")
    log("=" * 74)
    log("")
    log("★★ 먼저 못 박아 둘 것")
    log("  여기서 '점수'는 내가 만든 모델의 예측 확률이고 실제 친화도(Kd)가 아니다.")
    log("  그리고 점수가 오르는 것은 당연하다 — 점수를 올리도록 고르고 있으니까.")
    log("  '점수가 올랐다'는 것 자체는 발견이 아니다. 그래서 세 가지를 함께 본다:")
    log("    (1) 무작위 점수 함수로도 오르는가 (음성 대조)")
    log("    (2) 어디를 변이시키는 것이 효율적인가 (가설 H3 재검증)")
    log("    (3) 진화한 서열이 아직 항체처럼 생겼는가 (적대적 예시 점검)")
    log("")

    # ---------------------------------------------- 목표 항원
    target_rows = [r for r in rows if r["antigen_class"] == TARGET_CLASS]
    lengths = Counter(len(r["antigen_seq"]) for r in target_rows)
    target_antigen = max(target_rows,
                         key=lambda r: lengths[len(r["antigen_seq"])]
                         )["antigen_seq"][:900]
    log(f"목표 항원: {TARGET_CLASS} (길이 {len(target_antigen)}, "
        f"데이터에 {len(target_rows)}쌍)")

    # ---------------------------------------------- 적합도 모델
    log("")
    log("적합도 모델 학습 중 (v7 의 결합 예측 모델)...")
    fitness = BindingFitness(rows, target_antigen, log=log)
    random_fitness = RandomFitness()

    # ---------------------------------------------- 항체다움 모델
    log("")
    log("항체다움 측정용 언어 모델 학습 중 (v5-A n-gram)...")
    all_aligned = [aligned_of[r["heavy_entity"]] for r in rows
                   if r["heavy_entity"] in aligned_of]
    plausibility = Plausibility([s.replace("-", "") for s in all_aligned[:2000]],
                               log=log)

    # ---------------------------------------------- 시작 항체: 스파이크에 안 붙는 것
    candidates = [r for r in rows
                  if r["antigen_class"] not in (TARGET_CLASS, "Other")
                  and r["heavy_entity"] in aligned_of]
    rng = np.random.default_rng(SEED)
    picked, seen_classes = [], Counter()
    rng.shuffle(candidates)
    for row in candidates:
        label = row["antigen_class"]
        if seen_classes[label] >= 2:
            continue
        seen_classes[label] += 1
        picked.append(row)
        if len(picked) >= START_ANTIBODIES:
            break
    log("")
    log(f"시작 항체 {len(picked)}개 — 모두 **스파이크에 붙지 않는** 항체다:")
    for row in picked:
        log(f"  {row['heavy_entity']:10s} ({row['antigen_class']})")
    log("  => '다른 것에 붙는 항체를 스파이크에 붙게 개량할 수 있나'를 묻는 셈이다.")

    start_sequences = [aligned_of[r["heavy_entity"]] for r in picked]
    start_scores = fitness.score(start_sequences)
    log(f"  시작 점수 평균 {start_scores.mean():.3f}")

    # ---------------------------------------------- 변이 허용 자리
    contact_counts = np.zeros(120, dtype=float)
    with CONTACT_SUMMARY.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            contact_counts[int(row["alignment_position"]) - 1] = float(
                row["contacts_4p5A"])
    contact_positions = sorted(int(i) for i in np.argsort(-contact_counts)[:TOP_CONTACT_K])

    CONDITIONS = [
        ("전체 변이", list(range(120)), "binding"),
        ("CDR만 변이", sorted(int(i) for i in np.where(region_mask(CDR_REGIONS))[0]),
         "binding"),
        ("접촉 자리만 변이", contact_positions, "binding"),
        ("Framework만 변이",
         sorted(int(i) for i in np.where(region_mask(FR_REGIONS))[0]), "binding"),
        ("★ 무작위 점수 (대조)", list(range(120)), "random"),
    ]
    log("")
    log("조건:")
    for name, positions, kind in CONDITIONS:
        log(f"  {name:22s} 변이 가능 자리 {len(positions):3d}개  "
            f"점수 함수 {kind}")

    # ---------------------------------------------- 실행
    log("")
    log("=" * 74)
    log(f"[실행] 조건 {len(CONDITIONS)}개 x 시작 항체 {len(picked)}개 x "
        f"seed {len(SEEDS)}개, {GENERATIONS}세대")
    log("=" * 74)

    detail_rows, summary_rows = [], []
    curves = defaultdict(list)
    final_sequences = defaultdict(list)

    for name, positions, kind in CONDITIONS:
        engine = fitness if kind == "binding" else random_fitness
        all_final, all_gain, all_mutations = [], [], []
        for seed in SEEDS:
            for start_index, start in enumerate(start_sequences):
                run_rng = np.random.default_rng(seed + start_index)
                history = evolve(start, engine, positions, run_rng)
                curve = [h["best_score"] for h in history]
                curves[name].append(curve)
                final = history[-1]
                all_final.append(final["best_score"])
                all_gain.append(final["best_score"] - history[0]["best_score"])
                all_mutations.append(final["mutations_from_start"])
                final_sequences[name].append(final["best_sequence"])
                for h in history:
                    detail_rows.append({
                        "condition": name, "seed": seed,
                        "start_antibody": picked[start_index]["heavy_entity"],
                        "generation": h["generation"],
                        "best_score": round(h["best_score"], 4),
                        "mean_score": round(h["mean_score"], 4),
                        "mutations_from_start": h["mutations_from_start"],
                    })

        # 항체다움: 진화 끝난 서열들을 실제 항체와 비교
        bits = plausibility.bits([s.replace("-", "")
                                  for s in final_sequences[name]])
        log(f"  {name:22s} 최종 점수 {np.mean(all_final):.3f} "
            f"(시작 대비 {np.mean(all_gain):+.3f}), "
            f"변이 {np.mean(all_mutations):.1f}군데, "
            f"항체다움 {bits.mean():.2f} 비트")
        summary_rows.append({
            "condition": name,
            "n_mutable_positions": len(positions),
            "fitness_function": kind,
            "final_score_mean": round(float(np.mean(all_final)), 4),
            "score_gain_mean": round(float(np.mean(all_gain)), 4),
            "mutations_mean": round(float(np.mean(all_mutations)), 1),
            "gain_per_mutation": round(float(np.mean(all_gain)
                                             / max(np.mean(all_mutations), 1)), 5),
            "plausibility_bits": round(float(bits.mean()), 3),
        })

    write_csv(RESULTS / "trackD_evolution_v1.csv",
              ["condition", "seed", "start_antibody", "generation",
               "best_score", "mean_score", "mutations_from_start"], detail_rows)
    write_csv(RESULTS / "trackD_evolution_summary_v1.csv",
              ["condition", "n_mutable_positions", "fitness_function",
               "final_score_mean", "score_gain_mean", "mutations_mean",
               "gain_per_mutation", "plausibility_bits"], summary_rows)

    # ---------------------------------------------- 해석
    by_name = {r["condition"]: r for r in summary_rows}
    log("")
    log("=" * 74)
    log("[해석]")
    log("=" * 74)

    log("")
    log("(1) 음성 대조 — 무작위 점수 함수로도 오르는가")
    control = by_name["★ 무작위 점수 (대조)"]
    whole = by_name["전체 변이"]
    log(f"  {'':22s} {'최종 점수':>10s} {'상승폭':>9s} {'항체다움':>9s}")
    log(f"  {'실제 결합 모델':22s} {whole['final_score_mean']:10.3f} "
        f"{whole['score_gain_mean']:+9.3f} {whole['plausibility_bits']:9.2f}")
    log(f"  {'무작위 점수 (대조)':22s} {control['final_score_mean']:10.3f} "
        f"{control['score_gain_mean']:+9.3f} {control['plausibility_bits']:9.2f}")
    log("")
    log("  ★ 해석에 주의할 점 — 두 점수는 서로 다른 함수의 출력이므로")
    log("    **최종값도 상승폭도 직접 비교할 수 없다.** 범위와 분포가 다르다.")
    log("    비교할 수 있는 것은 '최적화가 얼마나 쉽게 되었나'와 '서열이 얼마나")
    log("    망가졌나'뿐이다.")
    log("")
    if control["final_score_mean"] >= 0.95:
        log(f"  -> 무작위 점수 함수도 최대치({control['final_score_mean']:.3f})까지")
        log("     쉽게 끌어올려졌다. 즉 **돌연변이와 선택은 아무 의미 없는 함수도")
        log("     최대로 만든다.** 따라서 '점수가 올랐다'는 사실 자체는")
        log("     결합을 향한 최적화의 증거가 전혀 되지 못한다.")
        log("     게다가 대조의 항체다움도 "
            f"{control['plausibility_bits']:.2f} 비트로 실제 모델 조건"
            f"({whole['plausibility_bits']:.2f})과 똑같이 망가졌다.")
        log("     => 이 시뮬레이션에서 의미 있는 비교는 **실제 모델 조건들 사이**")
        log("        (전체 / CDR / 접촉 / Framework)뿐이다.")
    elif whole["score_gain_mean"] > control["score_gain_mean"] + 0.05:
        log("  -> 무작위 쪽은 잘 오르지 않았고 실제 모델 쪽만 올랐다.")
        log("     최적화가 일어났다고 말할 수 있다.")
    else:
        log("  -> 실제 모델 쪽이 무작위와 비슷하다. '개량'이 아니라 선택 편향이다.")

    log("")
    log("(2) 가설 H3 재검증 — 어디를 변이시키는 것이 효율적인가")
    log(f"  {'조건':22s} {'변이 가능':>9s} {'최종 점수':>10s} "
        f"{'변이당 이득':>12s}")
    log("  " + "-" * 60)
    for name in ("전체 변이", "CDR만 변이", "접촉 자리만 변이", "Framework만 변이"):
        row = by_name[name]
        log(f"  {name:22s} {row['n_mutable_positions']:9d} "
            f"{row['final_score_mean']:10.3f} {row['gain_per_mutation']:12.5f}")
    best_region = max(("CDR만 변이", "접촉 자리만 변이", "Framework만 변이"),
                      key=lambda n: by_name[n]["final_score_mean"])
    log("")
    if by_name[best_region]["final_score_mean"] > whole["final_score_mean"] + 0.02:
        log(f"  -> {best_region} 가 전체 변이보다 낫다. **생성 과제에서는 H3 가 성립한다.**")
        log("     분류 과제에서 두 번 기각됐던 H3 가 여기서는 다르게 나왔다는 뜻이고,")
        log("     '영역 정보는 예측이 아니라 설계에 쓸모가 있다'로 해석할 수 있다.")
    else:
        log(f"  -> 영역을 제한해도 전체 변이보다 낫지 않다 "
            f"({by_name[best_region]['final_score_mean']:.3f} vs "
            f"{whole['final_score_mean']:.3f}).")
        log("     H3 는 생성 과제에서도 성립하지 않는다. 세 번째 기각이다.")
    log("  단 Framework만 변이가 CDR만 변이와 비슷하다면, 그것은 적합도 모델이")
    log("  결합이 아닌 다른 것을 보고 있다는 신호이므로 함께 살펴야 한다.")

    log("")
    log("(3) ★ 적대적 예시 점검 — 진화한 서열이 아직 항체처럼 생겼는가")
    log(f"  실제 항체의 항체다움: {plausibility.baseline:.2f} 비트/잔기 "
        f"(무작위 서열은 4.32)")
    log(f"  {'조건':22s} {'항체다움':>10s} {'실제와 차이':>12s}")
    log("  " + "-" * 50)
    broken = []
    for row in summary_rows:
        difference = row["plausibility_bits"] - plausibility.baseline
        log(f"  {row['condition']:22s} {row['plausibility_bits']:10.2f} "
            f"{difference:+12.2f}")
        if difference > 0.5:
            broken.append(row["condition"])
    log("")
    if broken:
        log(f"  -> {', '.join(broken)} 에서 항체다움이 크게 나빠졌다.")
        log("     **점수는 올랐지만 서열이 항체에서 멀어졌다** = 모델을 속인 것이다.")
        log("     이 조건의 결과를 '항체 개량'으로 보고하면 안 된다.")
    else:
        log("  -> 모든 조건에서 항체다움이 크게 나빠지지 않았다.")
        log("     점수를 올리면서도 서열이 항체 범위에 머물렀다는 뜻이다.")
    log("")
    log("  ※ 이 점검이 없으면 '성공처럼 보이는 쓰레기'를 얻는다.")
    log("    모델은 자기가 본 적 없는 괴상한 서열에 높은 점수를 줄 수 있다.")

    log("")
    log("=" * 74)
    log("[반드시 함께 적을 한계]")
    log("=" * 74)
    log("  1. 점수는 모델의 예측 확률이고 실제 친화도(Kd)가 아니다.")
    log("     '친화도가 올랐다'가 아니라 '모델 점수가 올랐다'고만 쓸 수 있다.")
    log("  2. 적합도 모델 자체가 완벽하지 않다. v7 에서 같은 항원 집단 내")
    log("     AUC 0.685 였다. 즉 점수가 틀릴 여지가 상당히 있다.")
    log("  3. 실제 체세포 초돌연변이는 무작위가 아니라 특정 핫스팟에 치우친다.")
    log("     여기서는 균일 무작위로 넣었으므로 실제 과정과 다르다.")
    log("  4. 실제로 만들어 실험한 것이 아니다. 전부 컴퓨터 안의 계산이다.")

    # ---------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels_en = {"전체 변이": "mutate anywhere", "CDR만 변이": "CDR only",
                 "접촉 자리만 변이": "contact positions only",
                 "Framework만 변이": "framework only",
                 "★ 무작위 점수 (대조)": "random scorer (control)"}
    palette = ["#4C72B0", "#C44E52", "#55A868", "#DD8452", "#8C8C8C"]
    for index, (name, _, _) in enumerate(CONDITIONS):
        matrix = np.array(curves[name])
        mean = matrix.mean(axis=0)
        sd = matrix.std(axis=0)
        generations = np.arange(len(mean))
        ax.plot(generations, mean, color=palette[index], lw=2,
                label=labels_en[name])
        ax.fill_between(generations, mean - sd, mean + sd,
                        color=palette[index], alpha=0.15)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Model-predicted binding probability (NOT affinity)")
    ax.set_title("Track D: mutation and selection under different constraints")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackD_fig1_evolution_v1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    names = [r["condition"] for r in summary_rows]
    x = np.arange(len(names))
    ax.bar(x, [r["plausibility_bits"] for r in summary_rows],
           color=[palette[i] for i in range(len(names))])
    ax.axhline(plausibility.baseline, color="k", ls="--", lw=1.5,
               label=f"real antibodies ({plausibility.baseline:.2f} bits)")
    ax.axhline(4.32, color="red", ls=":", lw=1.5,
               label="random sequence (4.32 bits)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels_en[n] for n in names], rotation=22, ha="right",
                       fontsize=8)
    ax.set_ylabel("Bits per residue (lower = more antibody-like)")
    ax.set_title("Did the evolved sequences stay antibody-like?")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackD_fig2_plausibility_v1.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackD_report_v1.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
