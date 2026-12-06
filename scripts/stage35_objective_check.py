"""
35단계 — 진 52개를 먼저 의심한다: 입력 → 학습 목표 → 데이터

왜 이걸 하는가
---------------
34단계에서 3차원 모델은 구조 285개 중 **52개(18%)에서 오히려 졌다.**
거기서 바로 "모델을 바꾸자" 로 가면 안 된다. 순서가 있다.

  1. **입력 점검** — 진 구조들의 특징이 누락됐거나 다른 방식으로
     계산됐다면, 그걸 고치는 것이 모델을 바꾸는 것보다 먼저다.
  2. **학습 목표 점검** — 내가 원하는 것은 "상위 15칸에 정답을 많이
     넣는 것" 인데, 모델은 "전체 잔기를 잘 분류하는 것" 으로 학습한다.
     둘은 같지 않다. 잔기 230개 중 210개는 쉬운 음성이고, 분류 손실은
     그 쉬운 것들에도 똑같이 신경을 쓴다.
  3. **데이터 점검** — 하락이 **학습 예시가 적은 집단**에 몰린다면
     "데이터를 더" 가 아니라 "**어떤** 데이터가 부족한가" 로 좁혀진다.
     31단계에서 학습곡선의 꺾임이 이미 작아졌으므로(마지막 구간이 첫
     구간의 0.28배), 전체를 무작정 늘리는 것은 우선순위가 낮다.

1 이 깨끗할 때만 2 로 간다. 입력이 깨진 채로 목표를 바꾸면, 고쳐진 것이
목표인지 입력인지 알 수 없다.

학습 목표를 어떻게 비교하나 (lightgbm 이 없어서 직접 짠다)
-------------------------------------------------------------
  ① 기준        지금 그대로. 잔기 하나하나를 접촉/비접촉으로 분류.
  ② 구조별 등가중  구조마다 가중치 합을 1 로 맞춘다. 지금은 잔기가 많은
                구조가 손실을 더 많이 차지한다. 평가는 구조당 상위 15칸
                이므로, 평가 단위와 학습 단위를 맞추는 것이다.
  ③ 어려운 후보만  구조마다 **라벨을 쓰지 않고** CDR면에 가까운 60개만
                남겨 학습·채점한다. 쉬운 음성 170개를 빼면 경계 근처의
                순서에 집중한다. 대신 그 60개가 정답을 얼마나 담고
                있는지(천장)를 먼저 재서 보고한다.
  ④ 쌍 비교      같은 구조 안에서 (접촉, 비접촉) 쌍을 뽑아 **특징의 차이**
                로 "어느 쪽이 접촉인가" 를 학습한다(RankNet 과 같은 꼴).
                점수는 같은 구조의 고정 기준군과 겨뤄 이긴 비율이다.
                이게 '분류' 가 아니라 '순위매기기' 에 가장 가깝다.

평가는 34단계와 **똑같다** — 구조별 상위 15칸 적중 수. 분할·씨앗도 같다.
설정마다 씨앗 3개를 돌려 **같은 계산에서 잡음을 뽑는다** (29단계 규칙).

출력 (results/):
  trackAD_inputs_v35.csv        구조별 입력 점검표
  trackAD_objectives_v35.csv    학습 목표별 성능
  trackAD_fig1_v35.png
  trackAD_objective_check_v35.txt

실행:
  python scripts/stage35_objective_check.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from stage17_epitope_3d_v12 import LoadedLM  # noqa: E402
from stage20_paratope_3d_v15 import (  # noqa: E402
    GEOM_FIELDS, SEEDS, TOP_K, GBM_ITERS, CACHE, STRUCTURES, AB_LM, RESULTS,
)
from stage34_top15_gain import (  # noqa: E402
    load_records, add_ranks, make_builder, fold_table, out_of_fold,  # noqa
    top_indices,
)

DETAIL_V34 = RESULTS / "trackAC_top15_gain_v34.csv"
CANDIDATES = 60          # ③ 이 남기는 후보 수 (라벨을 쓰지 않는다)
PAIR_POSITIVES = 30      # ④ 구조당 쓰는 양성 수 상한
PAIR_NEGATIVES = 20      # ④ 양성 하나당 음성 수
PAIR_REFERENCE = 24      # ④ 추론 때 겨룰 기준군 크기
PAIR_SEED = 35_000
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 35_100


# --------------------------------------------------------------------- 1. 입력
def inspect_inputs(records, log):
    """진 구조의 입력이 이긴 구조와 다른가. 다르면 거기부터 고쳐야 한다."""
    if not DETAIL_V34.exists():
        log(f"  {DETAIL_V34.name} 이 없다. 먼저 stage34 를 실행해야 한다.")
        return None, None
    with DETAIL_V34.open(encoding="utf-8", newline="") as handle:
        outcome = {r["pdb_id"]: int(r["net_gain"])
                   for r in csv.DictReader(handle)}

    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    lm = LoadedLM(AB_LM)
    covered = {}

    def lm_cover(pdb, role):
        key = (pdb, role)
        if key not in covered:
            sequence = structures.get(pdb, {}).get(
                "heavy_seq" if role == "H" else "light_seq") or ""
            slots = set()
            if sequence:
                hidden, index = lm.positions(sequence)
                if hidden is not None:
                    slots = set(index)
            covered[key] = (slots, len(sequence))
        return covered[key]

    at = {k: GEOM_FIELDS.index(k) for k in
          ("rsa", "cdr_face_distance", "sidechain_outward")}
    per = defaultdict(lambda: defaultdict(float))
    for record in records:
        pdb = record["pdb"]
        if pdb not in outcome:
            continue
        slots, length = lm_cover(pdb, record["role"])
        row = per[pdb]
        row["rows"] += 1
        row["light"] += 1 if record["role"] == "L" else 0
        row["contacts"] += record["paratope"]
        row["nonfinite"] += 0 if np.isfinite(record["geometry"]).all() else 1
        row["zero_embedding"] += 0 if (record["position"] - 1) in slots else 1
        row["rsa_zero"] += 1 if record["geometry"][at["rsa"]] == 0 else 0
        row["face_zero"] += (
            1 if record["geometry"][at["cdr_face_distance"]] == 0 else 0)
        row["side_zero"] += (
            1 if record["geometry"][at["sidechain_outward"]] == 0 else 0)
        row["short_chain"] += 1 if length < 100 else 0

    groups = {"이김": [p for p, n in outcome.items() if n > 0 and p in per],
              "무승부": [p for p, n in outcome.items() if n == 0 and p in per],
              "짐": [p for p, n in outcome.items() if n < 0 and p in per]}

    checks = [("rows", "잔기 수", False),
              ("contacts", "접촉 잔기 수", False),
              ("light", "경쇄 잔기 수", False),
              ("nonfinite", "NaN/무한대 행", False),
              ("zero_embedding", "LM 임베딩이 0 벡터", True),
              ("rsa_zero", "노출도가 정확히 0", True),
              ("face_zero", "CDR면 거리가 0", True),
              ("side_zero", "곁사슬 방향이 0", True),
              ("short_chain", "사슬 길이 100 미만", True)]

    log("")
    log("  ★ '다르다' 의 기준: 상대 차이 10% 이상 **이면서** 절대 차이도")
    log("    의미 있을 때만 표시한다(비율 지표는 0.02 = 잔기의 2%,")
    log("    개수 지표는 '이김' 값의 10%). 상대 차이만 보면 0.003 -> 0.009")
    log("    같은 변화가 '227% 차이' 로 부풀려져 가짜 경보가 된다.")
    log("")
    log(f"    {'지표':26s}" + "".join(f"{g:>10s}" for g in groups)
        + "   차이(짐-이김)")
    log("    " + "-" * 66)
    flagged = []
    for key, name, as_fraction in checks:
        values = {}
        for group, members in groups.items():
            if as_fraction:
                values[group] = np.mean([per[p][key] / max(1.0, per[p]["rows"])
                                         for p in members])
            else:
                values[group] = np.mean([per[p][key] for p in members])
        gap = values["짐"] - values["이김"]
        base = abs(values["이김"])
        floor = 0.02 if as_fraction else 0.10 * base
        big = abs(gap) >= max(floor, 1e-12) and abs(gap) >= 0.10 * base
        if big:
            flagged.append((name, values["이김"], values["짐"], gap))
        mark = "  ← 다름" if big else ""
        log(f"    {name:26s}" + "".join(f"{values[g]:10.3f}" for g in groups)
            + f"{gap:+13.3f}{mark}")

    missing = sum(per[p]["nonfinite"] + per[p]["zero_embedding"]
                  for p in per)
    short = {g: sum(1 for p in m if per[p]["short_chain"] > 0)
             for g, m in groups.items()}
    log("")
    log(f"  누락(NaN·무한대·LM 0벡터) 합계 {int(missing)}개")
    log(f"  사슬 하나라도 100잔기 미만인 구조: "
        + " / ".join(f"{g} {short[g]}개" for g in groups))
    log(f"  기준을 넘은 지표 {len(flagged)}개"
        + ("" if not flagged else ": " + ", ".join(n for n, *_ in flagged)))
    worst = len(flagged)

    detail = RESULTS / "trackAD_inputs_v35.csv"
    with detail.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pdb_id", "net_gain"] + [k for k, _, _ in checks])
        for pdb in sorted(per):
            writer.writerow([pdb, outcome[pdb]]
                            + [per[pdb][k] for k, _, _ in checks])
    log(f"  저장: {detail.name}")
    return outcome, (missing, worst)


# ----------------------------------------------------------------- 2. 학습 목표
def structure_weights(records, pdbs):
    """구조마다 가중치 합을 1 로. 잔기가 많은 구조가 손실을 삼키지 않게."""
    counts = defaultdict(int)
    for pdb in pdbs:
        counts[pdb] += 1
    return np.array([1.0 / counts[p] for p in pdbs], dtype=np.float64)


def candidate_mask(records, pdbs, log):
    """
    ③ 이 남길 후보. **라벨을 쓰지 않는다** — CDR 면에 가까운 순서로만 자른다.
    천장(이 후보 안에 정답이 얼마나 남는가)을 반드시 함께 보고한다.
    """
    column = GEOM_FIELDS.index("cdr_face_distance")
    keep = np.zeros(len(records), dtype=bool)
    by_pdb = defaultdict(list)
    for i, record in enumerate(records):
        by_pdb[record["pdb"]].append(i)
    for indices in by_pdb.values():
        indices = np.array(indices)
        values = np.array([records[i]["geometry"][column] for i in indices])
        order = np.argsort(values)              # 가까운 것부터
        keep[indices[order[:CANDIDATES]]] = True
    labels = np.array([r["paratope"] for r in records])
    ceiling = labels[keep].sum() / max(1, labels.sum())
    log(f"  ③ 후보 {CANDIDATES}개만 남기면 잔기의 "
        f"{keep.mean() * 100:.0f}% 가 남고, 정답의 "
        f"**{ceiling * 100:.1f}%** 가 남는다 (이게 ③ 의 천장이다)")
    return keep, ceiling


def out_of_fold_weighted(matrix, labels, clusters, folds, weights):
    scores = np.full(len(labels), np.nan)
    for fold in folds:
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 200 or test.sum() < 50:
            continue
        accumulated = np.zeros(int(test.sum()))
        for seed in SEEDS:
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            model.fit(matrix[train], labels[train],
                      sample_weight=weights[train])
            accumulated += model.predict_proba(matrix[test])[:, 1]
        scores[test] = accumulated / len(SEEDS)
    return scores


def out_of_fold_subset(matrix, labels, clusters, folds, keep):
    """③ — 후보 안에서만 학습하고 후보 안에서만 점수를 준다."""
    scores = np.full(len(labels), -np.inf)
    for fold in folds:
        held = np.isin(clusters, list(fold))
        test = held & keep
        train = (~held) & keep
        if train.sum() < 200 or test.sum() < 50:
            continue
        accumulated = np.zeros(int(test.sum()))
        for seed in SEEDS:
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            model.fit(matrix[train], labels[train])
            accumulated += model.predict_proba(matrix[test])[:, 1]
        scores[test] = accumulated / len(SEEDS)
    return scores


def out_of_fold_pairwise(matrix, labels, clusters, pdbs, folds, log):
    """
    ④ 쌍 비교 (RankNet 꼴).

    학습: 같은 구조 안에서 (접촉 i, 비접촉 j) 를 뽑아 x_i - x_j -> 1,
          x_j - x_i -> 0 으로 학습한다. 구조를 넘는 비교는 하지 않는다
          (구조마다 점수의 눈금이 달라도 상관없게 만드는 것이 목적이다).
    추론: 같은 구조에서 기준군 R 개를 **씨앗으로 고정해** 뽑고,
          점수 = 평균_{j in R} P(i 가 j 를 이긴다).
    """
    by_pdb = defaultdict(list)
    for i, pdb in enumerate(pdbs):
        by_pdb[pdb].append(i)
    by_pdb = {k: np.array(v) for k, v in by_pdb.items()}

    scores = np.full(len(labels), np.nan)
    for number, fold in enumerate(folds, 1):
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 200 or test.sum() < 50:
            continue
        train_pdbs = sorted({p for p, t in zip(pdbs, train) if t})
        test_pdbs = sorted({p for p, t in zip(pdbs, test) if t})

        accumulated = defaultdict(float)
        for seed in SEEDS:
            rng = np.random.default_rng(PAIR_SEED + seed)
            left, right = [], []
            for pdb in train_pdbs:
                indices = by_pdb[pdb]
                positives = indices[labels[indices] == 1]
                negatives = indices[labels[indices] == 0]
                if len(positives) == 0 or len(negatives) == 0:
                    continue
                if len(positives) > PAIR_POSITIVES:
                    positives = rng.choice(positives, PAIR_POSITIVES,
                                           replace=False)
                for i in positives:
                    picked = rng.choice(negatives,
                                        min(PAIR_NEGATIVES, len(negatives)),
                                        replace=False)
                    left.extend([i] * len(picked))
                    right.extend(picked.tolist())
            left = np.array(left)
            right = np.array(right)
            difference = matrix[left] - matrix[right]
            features = np.vstack([difference, -difference])
            targets = np.concatenate([np.ones(len(difference)),
                                      np.zeros(len(difference))])
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            model.fit(features, targets)

            for pdb in test_pdbs:
                indices = by_pdb[pdb]
                size = min(PAIR_REFERENCE, len(indices))
                reference = rng.choice(indices, size, replace=False)
                block = np.repeat(matrix[indices], size, axis=0) - np.tile(
                    matrix[reference], (len(indices), 1))
                probability = model.predict_proba(block)[:, 1]
                means = probability.reshape(len(indices), size).mean(axis=1)
                for slot, i in enumerate(indices):
                    accumulated[i] += means[slot]
        for i, value in accumulated.items():
            scores[i] = value / len(SEEDS)
        log(f"    겹 {number}/{len(folds)} 끝")
    return scores


# ------------------------------------------------------------------- 채점
def top15_hits(records, labels, pdbs, scores, restrict=None):
    """34단계와 같은 채점 — 구조별 상위 15칸 적중 수."""
    by_pdb = defaultdict(list)
    for i, record in enumerate(records):
        by_pdb[record["pdb"]].append(i)
    out = {}
    for pdb, indices in by_pdb.items():
        indices = np.array(indices)
        if restrict is not None:
            indices = indices[restrict[indices]]
        if len(indices) == 0 or labels[indices].sum() == 0:
            continue
        values = scores[indices]
        if not np.isfinite(values).all():
            continue
        positions = np.array([records[i]["position"] for i in indices])
        k = min(TOP_K, len(indices))
        top = indices[top_indices(values, positions, k)]
        out[pdb] = int(labels[top].sum())
    return out


# ------------------------------------------------------------------- 본체
def main():
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 74)
    log("35단계 — 진 52개를 먼저 의심한다: 입력 → 학습 목표 → 데이터")
    log("=" * 74)
    log("")
    log("34단계에서 3차원 모델은 구조 285개 중 52개(18%)에서 졌다.")
    log("거기서 바로 모델을 바꾸면 안 된다. 입력부터 본다.")
    log("")

    log("[0] 자료 (34단계와 같은 레코드·분할)")
    records = load_records(log)
    if not records:
        return 1
    add_ranks(records)
    labels = np.array([r["paratope"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    folds = fold_table(clusters)
    log(f"  잔기 {len(records):,}개 / 구조 {len(set(pdbs))}개 / "
        f"항원 집단 {len(set(clusters))}개")

    # ------------------------------------------------------------ 1. 입력
    log("")
    log("[1] 입력 점검 — 진 구조의 특징이 이긴 구조와 다른가")
    outcome, summary = inspect_inputs(records, log)
    if outcome is None:
        return 1
    missing, worst = summary
    clean = missing == 0 and worst == 0
    log("")
    if clean:
        log("  ★ 판정: 입력은 깨끗하다. 누락이 0이고, 기준을 넘은 지표가")
        log("    하나도 없다. 고칠 입력이 없으므로 [2] 학습 목표로 넘어간다.")
    else:
        log("  ★ 판정: 입력에 차이가 있다. **여기부터 고쳐야 한다.**")
        log("    학습 목표를 바꾸면 무엇이 고쳐졌는지 알 수 없게 된다.")
        log("    [2] 는 참고로만 본다.")

    # ------------------------------------------------------ 2. 학습 목표
    log("")
    log("[2] 학습 목표 점검 — 분류 vs 순위매기기")
    log("")
    log("  내가 원하는 것은 '상위 15칸에 정답을 많이 넣는 것' 인데,")
    log("  모델은 '잔기 230개를 전부 잘 분류하는 것' 으로 배운다.")
    log("  잔기의 91% 는 쉬운 음성이고 분류 손실은 거기에도 신경을 쓴다.")
    log("")

    build = make_builder(records)
    keys = ["region", "residue", "embedding", "exposure", "stereo", "patch",
            "ss", "rank"]
    matrix = build(keys)
    log(f"  특징 {matrix.shape[1]}칸 (34단계의 ⑧ 과 같다)")

    keep, ceiling = candidate_mask(records, pdbs, log)
    weights = structure_weights(records, pdbs)

    log("")
    log("  ① 기준 (분류) ...")
    scores_base = out_of_fold(matrix, labels, clusters, folds)
    log("  ② 구조별 등가중 ...")
    scores_weighted = out_of_fold_weighted(matrix, labels, clusters, folds,
                                           weights)
    log("  ③ 어려운 후보만 ...")
    scores_subset = out_of_fold_subset(matrix, labels, clusters, folds, keep)
    log("  ④ 쌍 비교 (순위매기기) ...")
    scores_pair = out_of_fold_pairwise(matrix, labels, clusters, pdbs, folds,
                                       log)

    settings = [
        ("① 기준 (분류)", scores_base, None),
        ("② 구조별 등가중", scores_weighted, None),
        ("③ 어려운 후보만 (CDR면 60)", scores_subset, keep),
        ("④ 쌍 비교 (순위매기기)", scores_pair, None),
        # 대조 — ③ 은 '목표를 바꾼 것' 과 '후보를 자른 것' 이 섞여 있다.
        # ① 의 점수를 **같은 후보 안에서만** 채점하면 자른 비용만 남는다.
        ("대조: ①을 ③의 후보 안에서만 채점", scores_base, keep),
    ]
    hits = {name: top15_hits(records, labels, pdbs, scores, restrict)
            for name, scores, restrict in settings}
    common = set.intersection(*(set(v) for v in hits.values()))
    log("")
    log(f"  네 설정 모두 채점된 구조 {len(common)}개로 비교한다")
    log("")
    log("    설정                           상위15 적중   ①과의 차이      AP")
    log("    " + "-" * 66)
    rows_out = []
    base_mean = float(np.mean([hits["① 기준 (분류)"][p] for p in common]))
    for name, scores, restrict in settings:
        mean = float(np.mean([hits[name][p] for p in common]))
        finite = np.isfinite(scores)
        if restrict is not None:
            finite = finite & restrict
        ap = float(average_precision_score(labels[finite], scores[finite]))
        note = "  (AP 는 후보 안에서만 잰 것이라 ①과 비교 불가)" if (
            restrict is not None) else ""
        log(f"    {name:30s} {mean:9.3f} {mean - base_mean:+12.3f} "
            f"{ap:9.4f}{note}")
        rows_out.append({"setting": name, "top15_hits": round(mean, 4),
                         "delta_vs_base": round(mean - base_mean, 4),
                         "average_precision": round(ap, 4),
                         "n_structures": len(common)})

    # 잡음 — 구조 단위 부트스트랩으로 차이의 구간을 낸다
    log("")
    log("  차이가 잡음인지 보려면 구간이 필요하다 (항원 집단 단위 부트스트랩)")
    cluster_of = {r["pdb"]: r["cluster"] for r in records}
    by_cluster = defaultdict(list)
    for pdb in common:
        by_cluster[cluster_of[pdb]].append(pdb)
    cluster_list = sorted(by_cluster)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    log("")
    log("    설정                             ①과의 차이      95% 구간")
    log("    " + "-" * 62)
    for name, _, _ in settings[1:]:
        draws = []
        for _ in range(BOOTSTRAP_DRAWS):
            picked = rng.integers(0, len(cluster_list), len(cluster_list))
            values = []
            for slot in picked:
                for pdb in by_cluster[cluster_list[slot]]:
                    values.append(hits[name][pdb]
                                  - hits["① 기준 (분류)"][pdb])
            draws.append(float(np.mean(values)))
        low = float(np.percentile(draws, 2.5))
        high = float(np.percentile(draws, 97.5))
        delta = float(np.mean([hits[name][p] - hits["① 기준 (분류)"][p]
                               for p in common]))
        verdict = "잡음 안" if low <= 0 <= high else "잡음 밖"
        log(f"    {name:30s} {delta:+10.3f}  "
            f"[{low:+.3f}, {high:+.3f}]  {verdict}")
        for row in rows_out:
            if row["setting"] == name:
                row["ci_low"] = round(low, 4)
                row["ci_high"] = round(high, 4)

    # -------------------------------------------------------- 3. 데이터
    log("")
    log("[3] 데이터 점검 — 하락이 표본 적은 집단에 몰리나")
    log("")
    with DETAIL_V34.open(encoding="utf-8", newline="") as handle:
        v34 = list(csv.DictReader(handle))
    cluster_size = defaultdict(int)
    for record_pdb, record_cluster in {(r["pdb"], r["cluster"])
                                       for r in records}:
        cluster_size[record_cluster] += 1

    buckets = defaultdict(lambda: {"n": 0, "lose": 0, "net": []})
    for row in v34:
        size = cluster_size[row["cluster"]]
        name = "구조 1개" if size == 1 else ("구조 2개" if size == 2
                                           else "구조 3개 이상")
        bucket = buckets[name]
        bucket["n"] += 1
        bucket["lose"] += 1 if int(row["net_gain"]) < 0 else 0
        bucket["net"].append(int(row["net_gain"]))
    log("    그 구조가 속한 항원 집단의 크기    구조 수   진 비율   평균 순이득")
    log("    " + "-" * 64)
    for name in ("구조 1개", "구조 2개", "구조 3개 이상"):
        bucket = buckets.get(name)
        if not bucket:
            continue
        log(f"    {name:30s} {bucket['n']:6d} "
            f"{bucket['lose'] / bucket['n'] * 100:8.1f}% "
            f"{np.mean(bucket['net']):+12.3f}")
    log("")
    log("  ★ 주의: 항원 집단은 교차검증의 **분리 단위**다. 어느 구조든")
    log("    자기 집단은 통째로 학습에서 빠진다. 그러니 '집단이 크다' 는")
    log("    '자기 집단을 더 배웠다' 가 아니라 '그런 항원이 흔하다' 는 뜻이다.")

    # 접촉 수·크기와의 관계
    nets = np.array([int(r["net_gain"]) for r in v34])
    contacts = np.array([int(r["n_contacts"]) for r in v34])
    sizes = np.array([int(r["n_residues"]) for r in v34])
    log("")
    log("    무엇과 함께 움직이나 (피어슨 상관)")
    for name, column in (("접촉 잔기 수", contacts), ("잔기 수", sizes)):
        coefficient = float(np.corrcoef(nets, column)[0, 1])
        log(f"      순이득 vs {name:16s} r = {coefficient:+.3f}")

    # ---------------------------------------------------------- 저장
    table = RESULTS / "trackAD_objectives_v35.csv"
    with table.open("w", encoding="utf-8", newline="") as handle:
        fields = ["setting", "top15_hits", "delta_vs_base",
                  "average_precision", "n_structures", "ci_low", "ci_high"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows_out:
            writer.writerow({k: row.get(k, "") for k in fields})

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    names = [row["setting"] for row in rows_out]
    values = [row["top15_hits"] for row in rows_out]
    colours = ["#1f4e79"] + ["#2b7a4b" if v > base_mean else "#9b2226"
                             for v in values[1:]]
    axes[0].bar(range(len(values)), values, color=colours)
    axes[0].set_xticks(range(len(values)))
    axes[0].set_xticklabels([f"{i + 1}" for i in range(len(values))])
    axes[0].axhline(base_mean, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_ylim(min(values) - 0.4, max(values) + 0.3)
    axes[0].set_ylabel("mean hits in top 15")
    axes[0].set_title("training objective")

    order = ("구조 1개", "구조 2개", "구조 3개 이상")
    present = [n for n in order if n in buckets]
    rates = [buckets[n]["lose"] / buckets[n]["n"] * 100 for n in present]
    axes[1].bar(range(len(present)), rates, color="#9b2226")
    axes[1].set_xticks(range(len(present)))
    axes[1].set_xticklabels(["1", "2", "3+"])
    axes[1].set_xlabel("structures in the antigen cluster")
    axes[1].set_ylabel("% of structures where 3D lost")
    axes[1].set_title("where do the losses sit?")
    figure.tight_layout()
    figure_path = RESULTS / "trackAD_fig1_v35.png"
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    log("")
    log("=" * 74)
    log("요약")
    log("=" * 74)
    log("")
    log(f"1. 입력 — {'깨끗하다' if clean else '차이가 있다'}. "
        f"누락 {int(missing)}개, 최대 상대 차이 {worst * 100:.1f}%.")
    best = max(rows_out[1:], key=lambda r: r["top15_hits"])
    log(f"2. 학습 목표 — 기준 {base_mean:.3f}칸. 가장 나은 대안은 "
        f"{best['setting']} 로 {best['top15_hits']:.3f}칸 "
        f"({best['delta_vs_base']:+.3f}).")
    log(f"3. 데이터 — 집단 크기별 진 비율은 위 표와 같다.")
    log("")
    log("저장:")
    for path in (RESULTS / "trackAD_inputs_v35.csv", table, figure_path):
        log(f"  {path.name}")

    out = RESULTS / "trackAD_objective_check_v35.txt"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\n저장: {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
