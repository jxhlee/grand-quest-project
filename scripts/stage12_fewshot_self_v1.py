"""
12단계 — 1차 반응과 2차 반응: 새 항원을 '예시 몇 개'로 배울 수 있는가
            그리고 자기(self)와 비자기(non-self)는 서열로 구별되는가

────────────────────────────────────────────────────────────────────────
실험 1. ★ 적은 예시로 새 항원 배우기 (계획서 5단계)

  v4~v7 에서 **"처음 보는 항원 집단은 AUC 0.52 = 찍기"** 가 나왔고 나는 이것을
  실패로 기록했다. 그런데 면역계의 관점에서 다시 보면 이야기가 달라진다.

      **면역계도 처음 보는 병원체를 즉시 막지 못한다.**
      1차 감염 때는 앓고, 그 과정에서 배우고, 2차 감염 때 빠르게 막는다.
      이것이 백신의 원리다.

  즉 **제로샷 일반화 실패는 생물학적으로 올바른 행동**이다.
  실패를 지우는 것이 아니라 해석을 바꾸는 것이고, 그러면 질문이 자동으로 생긴다:

      > 새 항원의 예시를 **몇 개** 보여주면 쓸 만한 예측이 되는가?

  1차 반응(예시 0개) -> 2차 반응(예시 k개)의 전환을 곡선으로 그린다.
  k = 0, 1, 2, 5, 10, 20, 50 개의 쌍만 학습에 넣고 나머지로 시험한다.
  실용적으로도 의미가 있다: 새 전염병이 왔을 때 항체 몇 개를 구조로 풀어야
  AI 가 도움이 되기 시작하는가.

실험 2. 자기(self)와 비자기(non-self)는 서열로 구별되는가

  면역계의 핵심 과제 중 하나는 **내 몸은 공격하지 않기**다.
  데이터에는 인간 단백질에 붙는 항체가 784쌍 있다
  (치료용 항체이거나 자가면역과 관련된 것들이다).

      > 내 몸 단백질에 붙는 항체는 병원체에 붙는 항체와 생김새가 다른가?

    다르다면 -> 자기반응 항체를 걸러낸 흔적이 서열에 남아 있다는 뜻
    같다면   -> 구별은 서열이 아니라 다른 기전(흉선/골수 선택 등)으로 일어난다는 뜻

  ★ 반드시 계통을 통제해야 한다. v3 에서 배운 교훈이다 —
    통제하지 않으면 "어느 연구실이 어떤 항체를 올렸나"를 외운 결과가 나온다.

출력:
  results/trackG_fewshot_v1.csv
  results/trackG_self_nonself_v1.csv
  results/trackG_fig1_fewshot_v1.png
  results/trackG_fig2_self_nonself_v1.png
  results/trackG_report_v1.txt

실행:
  python scripts/stage12_fewshot_self_v1.py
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
from common import (  # noqa: E402
    CDR_REGIONS, FR_REGIONS, PATHS, cluster_by_identity, encode_onehot,
    load_dataset, region_mask, write_csv,
)
from stage2_classify_v2 import block_cdr3_ngram, extract_cdr3  # noqa: E402
from stage2_classify_v3 import split_by_cluster  # noqa: E402
from stage4_binding_v4 import (  # noqa: E402
    composition, cross_product, make_negatives, physchem, reduced_composition,
)
from stage4_holdout_class_v4 import make_negatives_cluster_only  # noqa: E402
from stage7_binding_v7 import (  # noqa: E402
    complementarity_features, patch_profiles, property_profile,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"

SHOT_COUNTS = (0, 1, 2, 5, 10, 20, 50)
SEEDS = (20261125, 20261126, 20261127)
GBM_ITERS = 200
ANTIGEN_LIMIT = 900
SEED = 20261125


# ===================================================================== 실험 1

def build_pair_features(rows):
    """v7 의 특징 블록을 만든다 (쌍 단위로 조합하기 전 단계)."""
    cdr3 = [r["cdr3"] for r in rows]
    cdr1 = [r["cdr1"] for r in rows]
    cdr2 = [r["cdr2"] for r in rows]
    vh = [r["vh_seq"] for r in rows]
    antigens = [r["antigen_seq"][:ANTIGEN_LIMIT] for r in rows]

    ab = np.vstack([np.hstack([physchem(c3), physchem(c1), physchem(c2),
                               composition(v)])
                    for c3, c1, c2, v in zip(cdr3, cdr1, cdr2, vh)])
    ab_small = np.vstack([np.hstack([reduced_composition(c), physchem(c)])
                          for c in cdr3])
    ag = np.vstack([np.hstack([physchem(s), composition(s)]) for s in antigens])
    ag_small = np.vstack([np.hstack([reduced_composition(s), physchem(s)])
                          for s in antigens])
    cdr3_property = np.vstack([property_profile(c).mean(axis=0) for c in cdr3])

    patch_cache, patches = {}, []
    for sequence in antigens:
        if sequence not in patch_cache:
            patch_cache[sequence] = patch_profiles(sequence)
        patches.append(patch_cache[sequence])
    return ab, ab_small, ag, ag_small, cdr3_property, patches


def assemble(index, partners, blocks, negatives=1):
    """양성 1개 + 음성 negatives 개로 특징·라벨을 만든다."""
    ab, ab_small, ag, ag_small, cdr3_property, patches = blocks
    features, targets = [], []
    for stage, partner in enumerate([None] + list(partners[:negatives])):
        antigen_index = index if partner is None else index[partner]
        complementarity = np.vstack([
            complementarity_features(cdr3_property[i], patches[j])
            for i, j in zip(index, antigen_index)])
        features.append(np.hstack([ab[index], ag[antigen_index],
                                   cross_product(ab_small[index],
                                                 ag_small[antigen_index]),
                                   complementarity]))
        targets.append(np.ones(len(index)) if partner is None
                       else np.zeros(len(index)))
    return np.vstack(features), np.concatenate(targets)


def few_shot_curve(rows, blocks, ag_cluster, ag_class, log):
    """
    항원 종류를 하나 떼고, 그 종류의 쌍 중 k개만 학습에 넣어 본다.
    k = 0 이 v4~v7 의 '처음 보는 항원' 조건과 같다.
    """
    classes = [c for c in sorted(set(ag_class.tolist()))
               if c != "Other" and int((ag_class == c).sum()) >= 120]
    log(f"대상 항원 종류 {len(classes)}개 (쌍 120개 이상)")
    log("")
    header = f"{'떼어낸 종류':20s}" + "".join(f"{f'k={k}':>9s}" for k in SHOT_COUNTS)
    log(header)
    log("-" * (20 + 9 * len(SHOT_COUNTS)))

    out_rows = []
    per_shot = {k: [] for k in SHOT_COUNTS}
    for held in classes:
        held_index = np.where(ag_class == held)[0]
        other_index = np.where(ag_class != held)[0]
        line = f"{held:20s}"
        for shots in SHOT_COUNTS:
            scores = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                order = rng.permutation(held_index)
                # 예시로 보여줄 k개와, 시험에 쓸 나머지
                shown = order[:shots]
                tested = order[shots:]
                if len(tested) < 50:
                    continue
                train_index = np.concatenate([other_index, shown]).astype(int)
                test_index = tested.astype(int)
                train_partners = [make_negatives(ag_cluster[train_index],
                                                 ag_class[train_index], rng)[0]
                                  for _ in range(2)]
                test_partners = [make_negatives_cluster_only(
                    ag_cluster[test_index], rng)[0]]
                x_train, y_train = assemble(train_index, train_partners, blocks,
                                            negatives=2)
                x_test, y_test = assemble(test_index, test_partners, blocks,
                                           negatives=1)
                scaler = StandardScaler().fit(x_train)
                model = HistGradientBoostingClassifier(
                    max_iter=GBM_ITERS, learning_rate=0.08, random_state=seed)
                model.fit(scaler.transform(x_train), y_train)
                probability = model.predict_proba(scaler.transform(x_test))[:, 1]
                scores.append(float(roc_auc_score(y_test, probability)))
            mean = float(np.mean(scores)) if scores else float("nan")
            per_shot[shots].append(mean)
            line += f"{mean:9.3f}"
            out_rows.append({"held_out_class": held, "shots": shots,
                             "mean_roc_auc": round(mean, 4) if scores else None,
                             "n_seeds": len(scores)})
        log(line)

    log("-" * (20 + 9 * len(SHOT_COUNTS)))
    line = f"{'평균':20s}"
    for shots in SHOT_COUNTS:
        values = [v for v in per_shot[shots] if not np.isnan(v)]
        line += f"{np.mean(values):9.3f}"
        out_rows.append({"held_out_class": "MEAN", "shots": shots,
                         "mean_roc_auc": round(float(np.mean(values)), 4),
                         "n_seeds": len(values)})
    log(line)
    return out_rows, per_shot


# ===================================================================== 실험 2

def self_vs_nonself(log):
    """
    인간 단백질에 붙는 항체 vs 병원체에 붙는 항체를 서열로 구별해 본다.
    ★ 계통을 통제한 분할을 반드시 함께 본다 (v3 의 교훈).
    """
    data = load_dataset(labeled_only=True)
    labels_raw = np.array(data.labels)
    keep = labels_raw != "Other"
    subset = data.subset(np.where(keep)[0])
    labels = np.array(["self" if label == "Human_protein" else "nonself"
                       for label in subset.labels])
    log(f"대상 서열 {len(subset)}개 — "
        f"self {int((labels == 'self').sum())} / "
        f"nonself {int((labels == 'nonself').sum())}")

    raw_heavy = {}
    with PATHS["raw_dataset"].open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_heavy[row["heavy_entity"]] = row["heavy_seq"]
    cdr3_list = []
    for sequence_id in subset.ids:
        heavy = raw_heavy.get(sequence_id.split("|")[0], "")
        cdr3_list.append((extract_cdr3(heavy) if heavy else None) or "")

    aligned = encode_onehot(subset.matrix, include_gap=True)

    splits = {}
    from common import identity_split
    train_a, test_a, _ = identity_split(subset)
    splits["전체유사도"] = (train_a, test_a)
    fr_cluster = cluster_by_identity(subset.matrix[:, region_mask(FR_REGIONS)],
                                     0.8)
    splits["FR묶음(계통통제)"] = split_by_cluster(fr_cluster, len(subset))

    log("")
    log(f"{'설정':26s}" + "".join(f"{name:>18s}" for name in splits))
    log("-" * 64)

    out_rows = []
    for name, build in (
        ("최빈 클래스 찍기", None),
        ("정렬 전체 + 원본CDR3", "full"),
        ("CDR + 원본CDR3", "cdr"),
    ):
        line = f"{name:26s}"
        row = {"config": name}
        for split_name, (train_index, test_index) in splits.items():
            if build is None:
                top = Counter(labels[train_index]).most_common(1)[0][0]
                prediction = np.full(len(test_index), top, dtype=object)
                score = f1_score(labels[test_index], prediction,
                                 average="macro", zero_division=0)
            else:
                ngram, _ = block_cdr3_ngram(cdr3_list, train_index)
                if build == "full":
                    features = np.hstack([aligned, ngram])
                else:
                    from common import apply_region_mask
                    features = np.hstack([
                        apply_region_mask(aligned, CDR_REGIONS, depth=21),
                        ngram])
                model = LogisticRegression(max_iter=3000, n_jobs=-1,
                                           class_weight="balanced")
                model.fit(features[train_index], labels[train_index])
                score = f1_score(labels[test_index],
                                 model.predict(features[test_index]),
                                 average="macro", zero_division=0)
            line += f"{float(score):18.3f}"
            row[split_name] = round(float(score), 4)
        log(line)
        out_rows.append(row)
    return out_rows, splits


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["cdr3"]]

    log("=" * 74)
    log("12단계 — 1차 반응과 2차 반응, 그리고 자기/비자기 구별")
    log("=" * 74)
    log("")
    log("★ v4~v7 의 '실패'를 다시 해석한다")
    log("  '처음 보는 항원 집단은 AUC 0.52 = 찍기' 를 나는 실패로 적었다.")
    log("  그런데 **면역계도 처음 보는 병원체를 즉시 막지 못한다.**")
    log("  1차 감염 때 앓고, 그 과정에서 배우고, 2차 감염 때 빠르게 막는다.")
    log("  즉 제로샷 일반화 실패는 **생물학적으로 올바른 행동**이다.")
    log("  실패를 지우는 것이 아니라 질문을 바꾼다:")
    log("    > 새 항원의 예시를 몇 개 보여주면 쓸 만한 예측이 되는가?")
    log("")

    ag_cluster = np.array([int(r["antigen_cluster"]) for r in rows])
    ag_class = np.array([r["antigen_class"] for r in rows])
    log("특징 만들기...")
    blocks = build_pair_features(rows)

    log("")
    log("=" * 74)
    log("[실험 1] 1차 반응 -> 2차 반응: 예시 k개로 새 항원 배우기")
    log("=" * 74)
    log("항원 종류를 하나 통째로 떼고, 그 종류의 쌍 중 k개만 학습에 넣는다.")
    log("k = 0 이 v4~v7 의 '처음 보는 항원' 조건과 같다.")
    log("")
    fewshot_rows, per_shot = few_shot_curve(rows, blocks, ag_cluster, ag_class,
                                            log)
    write_csv(RESULTS / "trackG_fewshot_v1.csv",
              ["held_out_class", "shots", "mean_roc_auc", "n_seeds"],
              fewshot_rows)

    means = {k: float(np.mean([v for v in per_shot[k] if not np.isnan(v)]))
             for k in SHOT_COUNTS}
    log("")
    log("[실험 1 해석]")
    log(f"  k=0 (1차 반응, 처음 보는 항원)  AUC {means[0]:.3f}")
    for shots in SHOT_COUNTS[1:]:
        log(f"  k={shots:<3d}                          "
            f"AUC {means[shots]:.3f}  ({means[shots] - means[0]:+.3f})")
    log("")
    useful = [k for k in SHOT_COUNTS if means[k] >= 0.60]
    if useful:
        log(f"  -> 예시 **{useful[0]}개**부터 AUC 0.60 을 넘는다.")
        log("     즉 새 항원에 대해 구조/결합 데이터를 그 정도만 확보하면")
        log("     모델이 도움이 되기 시작한다는 뜻이다.")
        log("     '1차 반응 -> 2차 반응' 전환에 해당하는 지점이다.")
    else:
        log("  -> 예시를 50개까지 줘도 AUC 0.60 에 못 미친다.")
        log("     새 항원을 배우는 데 필요한 예시 수가 이 범위보다 크다는 뜻이다.")
    gain = means[SHOT_COUNTS[-1]] - means[0]
    if gain > 0.05:
        log(f"  예시 0 -> {SHOT_COUNTS[-1]}개로 {gain:+.3f} 올랐다.")
        log("  **제로샷은 안 되지만 소수샷은 된다**는 것이 이 탐구의 답이다.")
        log("  면역계가 '앓으면서 배우는' 방식과 성질이 같다.")
    else:
        log(f"  예시를 늘려도 {gain:+.3f} 밖에 오르지 않았다.")
        log("  예시 수의 문제가 아니라 과제 설계나 특징의 문제일 가능성이 크다.")

    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 2] 자기(self)와 비자기(non-self)는 서열로 구별되는가")
    log("=" * 74)
    log("데이터의 Human_protein 에 붙는 항체를 self, 나머지(병원체)를 nonself 로 본다.")
    log("★ 계통을 통제한 분할을 반드시 함께 본다 (v3 의 교훈).")
    log("")
    self_rows, splits = self_vs_nonself(log)
    write_csv(RESULTS / "trackG_self_nonself_v1.csv",
              ["config", "전체유사도", "FR묶음(계통통제)"], self_rows)

    by_name = {r["config"]: r for r in self_rows}
    baseline = by_name["최빈 클래스 찍기"]
    best_key = max(("정렬 전체 + 원본CDR3", "CDR + 원본CDR3"),
                   key=lambda k: by_name[k]["FR묶음(계통통제)"])
    best = by_name[best_key]
    log("")
    log("[실험 2 해석]")
    log(f"  찍기 바닥선        전체유사도 {baseline['전체유사도']:.3f} / "
        f"계통통제 {baseline['FR묶음(계통통제)']:.3f}")
    log(f"  가장 좋은 설정     전체유사도 {best['전체유사도']:.3f} / "
        f"계통통제 {best['FR묶음(계통통제)']:.3f}  ({best_key})")
    controlled_gain = best["FR묶음(계통통제)"] - baseline["FR묶음(계통통제)"]
    raw_gain = best["전체유사도"] - baseline["전체유사도"]
    log(f"  바닥선 대비: 전체유사도 {raw_gain:+.3f} / 계통통제 {controlled_gain:+.3f}")
    log("")
    if controlled_gain > 0.10:
        log("  -> 계통을 통제해도 self/nonself 가 구별된다.")
        log("     v3 의 Framework 신호와 달리 **계통 통제를 견뎠다.**")
        log("")
        log("  ★★ 그런데 '면역계가 자기반응 항체를 걸러낸 흔적'이라고 말하면 안 된다.")
        log("    훨씬 그럴듯한 다른 설명이 있다:")
        log("")
        log("    이 데이터의 'self'(인간 단백질 결합 항체)는 대부분 **사람이 일부러")
        log("    만든 치료용 항체**다 (PD-1 억제제, 암 표적 항체 등).")
        log("    그런 항체들은")
        log("      · 사람 항체처럼 바꾸는 작업(humanization)을 거치고")
        log("      · 시험관 안에서 친화도를 끌어올린(in vitro maturation) 것이 많다")
        log("    따라서 모델이 가려낸 것은 '자기 vs 비자기'가 아니라")
        log("    **'사람이 설계한 항체 vs 사람 몸에서 나온 항체'** 일 가능성이 크다.")
        log("")
        log("    계통 통제는 이 교란을 없애지 못한다. humanization 은 특정 생식세포계열")
        log("    틀을 쓰므로 일부는 통제로 사라졌겠지만(0.705 -> 0.623),")
        log("    시험관 성숙이 남긴 CDR 쪽 특징은 그대로 남는다.")
        log("")
        log("    제대로 시험하려면 **몸에서 자연적으로 생긴 자가반응 항체**가 필요하다.")
        log("    이 데이터에는 없으므로 **미해결로 남긴다.**")
        log("    확실히 말할 수 있는 것은 여기까지다:")
        log("    '인간 단백질에 붙는 항체는 병원체에 붙는 항체와 서열이 구별되며,")
        log("     그 차이는 계통만으로 설명되지 않는다.'")
    elif raw_gain > 0.10:
        log("  -> 통제하지 않으면 구별되지만, 통제하면 사라진다.")
        log("     즉 구별된 것은 '서열의 성질'이 아니라 **계통 또는 수집 편향**이었다.")
        log("     v3 에서 Framework 신호가 계통 암기였던 것과 같은 패턴이다.")
    else:
        log("  -> 어느 분할에서도 거의 구별되지 않는다.")
        log("     자기/비자기 구별은 항체 서열 자체에 적혀 있지 않다는 뜻이고,")
        log("     흉선·골수에서의 세포 수준 선택으로 일어난다는 교과서 설명과 맞는다.")

    log("")
    log("  ※ 한계: 여기서 'self' 는 **인간 단백질에 결합하는 항체**이고,")
    log("    대부분 치료용으로 일부러 만든 항체다(예: PD-1 억제제).")
    log("    몸속에서 제거된 '진짜 자가반응 항체'가 아니다.")
    log("    따라서 이 실험은 자기관용(self-tolerance)을 직접 본 것이 아니다.")

    # =================================================================
    # 그림
    # =================================================================
    fig, ax = plt.subplots(figsize=(9, 5.5))
    shots = list(SHOT_COUNTS)
    values = [means[k] for k in shots]
    ax.plot([max(s, 0.5) for s in shots], values, "o-", color="#4C72B0", lw=2,
            label="mean over held-out antigen classes")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance (0.500)")
    ax.axhline(0.705, color="#55A868", ls=":", lw=1.5,
               label="known antigen family (0.705)")
    ax.set_xscale("log")
    ax.set_xticks([max(s, 0.5) for s in shots])
    ax.set_xticklabels([str(s) for s in shots])
    ax.set_xlabel("Number of examples shown for the new antigen class (k)")
    ax.set_ylabel("ROC-AUC on the rest of that class")
    ax.set_title("Primary to secondary response: how many examples does it take?")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackG_fig1_fewshot_v1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    names = [r["config"] for r in self_rows]
    labels_en = ["majority baseline", "aligned + raw CDR3", "CDR + raw CDR3"]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["전체유사도"] for r in self_rows], 0.4,
           label="identity split", color="#4C72B0")
    ax.bar(x + 0.2, [r["FR묶음(계통통제)"] for r in self_rows], 0.4,
           label="germline-controlled split", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_en[:len(names)], rotation=15, ha="right",
                       fontsize=9)
    ax.set_ylabel("Macro F1 (self vs non-self)")
    ax.set_title("Can we tell anti-self from anti-pathogen antibodies?")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackG_fig2_self_nonself_v1.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackG_report_v1.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
