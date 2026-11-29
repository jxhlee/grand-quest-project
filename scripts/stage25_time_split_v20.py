"""
25단계 (v20) — 시간 분할 평가: 실제로 쓰면 이만큼 나온다

왜 이걸 하는가
---------------
지금까지 모든 평가가 **항원 집단 단위 교차검증**이었다. 같은 시기에 알려진
구조들을 섞어서 일부를 가린 것이다. 그런데 실제 쓰임은 항상
**앞으로 나올 항체·항원**이다. 미래는 과거와 분포가 다르다.

`data/processed/pairs_v4.csv` 에 **`release_date` 가 있다** (1991~2026).
2022년을 기준으로 나누면 1,627 / 1,847 로 거의 반반이다.

    2022년 이전 구조로 학습  ->  2022년 이후 구조로 시험

이게 **전향적(prospective) 평가**다. 지금까지의 숫자보다 낮게 나올 것이고,
**그 낮은 숫자가 실제 성능**이다.

★ 시간 분할이 어려운 이유 (미리 적어둔다)
-------------------------------------------
2020년 이후 코로나 구조가 폭증했다. 그래서 시간 분할은 단순히 '시점' 이 아니라
**항원 구성 자체가 바뀌는** 분할이다. 성능이 떨어지면 두 가지가 섞여 있다:
  (가) 시간이 지나며 분포가 변했다 (진짜 전향적 어려움)
  (나) 시험 쪽에 특정 항원(스파이크)이 과도하게 몰렸다
그래서 **학습/시험의 항원 클래스 구성을 함께 출력**한다.

반대로 시간 분할은 **집단 홀드아웃이 아니다** — 시험 항원 집단이 학습에
이미 나왔을 수 있다. 그건 '누수' 가 아니라 **현실**이다 (스파이크 항체를
만들 때 기존 스파이크 구조를 다 본다). 다만 그 겹침이 얼마인지는 보고해야 하고,
비교를 위해 **겹치는 집단을 빼는 더 엄한 변형**도 함께 돌린다.

평가하는 두 과제
-----------------
  파라토프 예측 (20단계 캐시 재사용)  — 서열만 / +3차원
  에피토프 예측 (18단계 캐시 재사용)  — 서열만 / +3차원

세 가지 분할을 나란히 둔다:
  ① 항원 집단 단위 5겹   (지금까지 쓴 방식)
  ② 시간 분할            (2022 기준, 현실적)
  ③ 시간 분할 + 집단 제외 (가장 엄함)

입력 (전부 이미 만들어 둔 것):
  results/trackP_antibody_geom_v15.csv   20단계 항체 기하 + 파라토프 라벨
  results/trackN_geometry_v13.csv        18단계 항원 기하
  results/trackB2_structures_v2.csv, trackB2_epitope_v2.csv
  data/processed/pairs_v4.csv             release_date
  results/v6_antibody_lm.joblib, v6_antigen_lm.joblib

출력 (results/):
  trackU_timesplit_v20.csv
  trackU_composition_v20.csv
  trackU_fig1_v20.png
  trackU_report_v20.txt

실행:
  python scripts/stage25_time_split_v20.py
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

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, LoadedLM, physchem_window, top_k_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
EPITOPE = PROJECT_ROOT / "results" / "trackB2_epitope_v2.csv"
AB_GEOM = PROJECT_ROOT / "results" / "trackP_antibody_geom_v15.csv"
AG_GEOM = PROJECT_ROOT / "results" / "trackN_geometry_v13.csv"
PAIRS_CSV = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AB_LM = PROJECT_ROOT / "results" / "v6_antibody_lm.joblib"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"

SEED = 20261128
SEEDS = (20261128, 23, 505)
N_SPLITS = 5
GBM_ITERS = 250
CUTOFF_YEAR = 2022
ANTIGEN_LIMIT = 900
REGIONS = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4", "VL"]


def load_meta():
    """pdb_id -> (항원 집단, 연도, 항원 클래스)."""
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    info = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        key = row["heavy_entity"]
        if key not in info:
            date = row.get("release_date") or ""
            year = int(date[:4]) if date[:4].isdigit() else None
            info[key] = (row["antigen_cluster"], year, row["antigen_class"])
    out = {}
    for pdb, record in structures.items():
        meta = info.get(record["heavy_entity"])
        if meta and meta[1] is not None:
            out[pdb] = meta
    return structures, out


def evaluate(matrix, labels, groups, train_mask, test_mask, score_groups):
    """씨앗 3개 앙상블로 학습·시험하고 지표를 돌려준다."""
    if train_mask.sum() < 200 or test_mask.sum() < 50:
        return None
    if len(set(labels[train_mask])) < 2 or len(set(labels[test_mask])) < 2:
        return None
    accumulated = np.zeros(int(test_mask.sum()))
    used = 0
    for seed in SEEDS:
        model = HistGradientBoostingClassifier(
            max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
            l2_regularization=1.0, random_state=seed)
        model.fit(matrix[train_mask], labels[train_mask])
        accumulated += model.predict_proba(matrix[test_mask])[:, 1]
        used += 1
    scores = accumulated / used
    y = labels[test_mask]
    auc = float(roc_auc_score(y, scores))
    ap = float(average_precision_score(y, scores))
    precision, recall = top_k_metrics(y, scores, score_groups[test_mask])
    return auc, ap, precision, recall, int(test_mask.sum()), float(y.mean())


def cluster_cv(matrix, labels, clusters, score_groups, rng):
    """항원 집단 단위 5겹. 지금까지 쓴 방식."""
    unique = sorted(set(clusters))
    order = list(unique)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]
    scores = np.zeros(len(labels))
    for fold in folds:
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 200 or test.sum() < 50:
            continue
        if len(set(labels[train])) < 2:
            continue
        accumulated = np.zeros(int(test.sum()))
        used = 0
        for seed in SEEDS:
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            model.fit(matrix[train], labels[train])
            accumulated += model.predict_proba(matrix[test])[:, 1]
            used += 1
        if used:
            scores[test] = accumulated / used
    auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    precision, recall = top_k_metrics(labels, scores, score_groups)
    return auc, ap, precision, recall, len(labels), float(labels.mean())


def main():
    for path in (STRUCTURES, EPITOPE, AB_GEOM, AG_GEOM, PAIRS_CSV):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    rng = np.random.default_rng(SEED)

    log("=" * 70)
    log("25단계 (v20) — 시간 분할 평가: 실제로 쓰면 이만큼 나온다")
    log("=" * 70)
    log("")
    log("지금까지 모든 평가가 항원 집단 단위 교차검증이었다 — 같은 시기에")
    log("알려진 구조들을 섞어서 일부를 가린 것이다. 실제 쓰임은 늘 **미래**다.")
    log(f"{CUTOFF_YEAR}년 이전 구조로 학습하고 이후 구조로 시험한다.")
    log("")

    structures, meta = load_meta()
    log(f"[1] 연도 정보가 있는 구조 {len(meta)}개")
    years = np.array([meta[p][1] for p in meta])
    log(f"    연도 범위 {years.min()}~{years.max()}, 중앙값 {int(np.median(years))}")
    before = sum(1 for p in meta if meta[p][1] < CUTOFF_YEAR)
    log(f"    {CUTOFF_YEAR}년 기준: 이전 {before}개 / 이후 {len(meta) - before}개")

    # ---------------------------------------------- 구성 확인
    log("")
    log("[2] ★ 학습/시험의 항원 구성 — 시간 분할이 무엇을 바꾸는가")
    log("")
    composition_rows = []
    old_classes = Counter(meta[p][2] for p in meta if meta[p][1] < CUTOFF_YEAR)
    new_classes = Counter(meta[p][2] for p in meta if meta[p][1] >= CUTOFF_YEAR)
    names = sorted(set(old_classes) | set(new_classes),
                   key=lambda k: -(old_classes[k] + new_classes[k]))
    log("    항원 클래스            이전(학습)   이후(시험)")
    log("    " + "-" * 48)
    for name in names[:8]:
        log(f"    {name:22s} {old_classes[name]:10d} {new_classes[name]:11d}")
        composition_rows.append({"antigen_class": name,
                                 "n_before": old_classes[name],
                                 "n_after": new_classes[name]})
    log("")
    log("    -> 구성이 크게 다르면 성능 하락에 '분포 변화' 와 '특정 항원 쏠림' 이")
    log("       섞여 있다. 숫자를 읽을 때 함께 봐야 한다.")

    old_clusters = {meta[p][0] for p in meta if meta[p][1] < CUTOFF_YEAR}
    new_clusters = {meta[p][0] for p in meta if meta[p][1] >= CUTOFF_YEAR}
    overlap = old_clusters & new_clusters
    log("")
    log(f"    항원 집단: 이전 {len(old_clusters)}개 / 이후 {len(new_clusters)}개")
    log(f"    겹치는 집단 {len(overlap)}개 "
        f"({len(overlap) / max(1, len(new_clusters)) * 100:.0f}% 의 시험 집단이 "
        f"학습에 이미 나온다)")
    log("    이건 누수가 아니라 **현실**이다 (스파이크 항체를 만들 때 기존")
    log("    스파이크 구조를 다 본다). 다만 비교를 위해 겹치는 집단을 뺀")
    log("    더 엄한 변형도 함께 돌린다.")

    with (RESULTS / "trackU_composition_v20.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle,
                                fieldnames=["antigen_class", "n_before", "n_after"])
        writer.writeheader()
        writer.writerows(composition_rows)

    results_rows = []

    # ============================================================ 파라토프
    log("")
    log("=" * 70)
    log("[3] 파라토프 예측")
    log("=" * 70)
    ab_lm = LoadedLM(AB_LM)
    with AB_GEOM.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        geom_keys = [f for f in reader.fieldnames
                     if f not in ("pdb_id", "role", "raw_position", "residue",
                                  "region", "min_distance", "paratope")]
        ab_rows = [r for r in reader if r["pdb_id"] in meta]
    log(f"  잔기 {len(ab_rows):,}개, 기하 특징 {len(geom_keys)}개")

    embedding_cache = {}

    def ab_embedding(pdb, role, position):
        key = (pdb, role)
        if key not in embedding_cache:
            record = structures[pdb]
            sequence = record["heavy_seq" if role == "H" else "light_seq"] or ""
            table = {}
            if sequence:
                hidden, index = ab_lm.positions(sequence)
                if hidden is not None:
                    for slot, at in enumerate(index):
                        table[at] = hidden[slot]
            embedding_cache[key] = (table, sequence)
        table, sequence = embedding_cache[key]
        if not sequence or position > len(sequence):
            return None, None, None
        return (table.get(position - 1,
                          np.zeros(ab_lm.dimension, dtype=np.float32)),
                sequence, position / len(sequence))

    region_index = {name: i for i, name in enumerate(REGIONS)}
    rows_kept, blocks = [], []
    for row in ab_rows:
        embedding, sequence, relative = ab_embedding(
            row["pdb_id"], row["role"], int(row["raw_position"]))
        if embedding is None:
            continue
        onehot_region = np.zeros(len(REGIONS), dtype=np.float32)
        onehot_region[region_index.get(row["region"], 4)] = 1.0
        onehot_residue = np.zeros(20, dtype=np.float32)
        at = AA20.find(row["residue"])
        if at >= 0:
            onehot_residue[at] = 1.0
        sequence_block = np.concatenate([
            onehot_region, [relative], onehot_residue,
            physchem_window(sequence, int(row["raw_position"]) - 1), embedding])
        geometry_block = np.array([float(row[k]) for k in geom_keys],
                                  dtype=np.float32)
        rows_kept.append(row)
        blocks.append((sequence_block.astype(np.float32), geometry_block))
    labels = np.array([int(r["paratope"]) for r in rows_kept])
    pdbs = np.array([r["pdb_id"] for r in rows_kept])
    clusters = np.array([meta[r["pdb_id"]][0] for r in rows_kept])
    years = np.array([meta[r["pdb_id"]][1] for r in rows_kept])
    sequence_matrix = np.vstack([b[0] for b in blocks])
    full_matrix = np.hstack([sequence_matrix,
                             np.vstack([b[1] for b in blocks])])
    log(f"  예제 {len(labels):,}개, 파라토프 {labels.mean() * 100:.1f}%")

    def run_task(task, sequence_only, full):
        log("")
        log(f"  [{task}]")
        log("")
        log("    분할                        특징      AUC      AP    상위k정밀  재현   시험 n")
        log("    " + "-" * 76)
        for feature_name, matrix in (("서열만", sequence_only),
                                     ("+3차원", full)):
            out = cluster_cv(matrix, labels, clusters, pdbs,
                             np.random.default_rng(SEED))
            auc, ap, precision, recall, n, rate = out
            log(f"    ① 항원 집단 5겹            {feature_name:8s} {auc:.3f}  "
                f"{ap:.3f}   {precision:.3f}  {recall:.3f} {n:8,}")
            results_rows.append({
                "task": task, "split": "① 항원 집단 5겹",
                "features": feature_name, "auc": round(auc, 4),
                "ap": round(ap, 4), "topk_precision": round(precision, 4),
                "topk_recall": round(recall, 4), "n_test": n,
                "positive_rate": round(rate, 4)})

        train_mask = years < CUTOFF_YEAR
        test_mask = ~train_mask
        for feature_name, matrix in (("서열만", sequence_only),
                                     ("+3차원", full)):
            out = evaluate(matrix, labels, clusters, train_mask, test_mask, pdbs)
            if out is None:
                log(f"    ② 시간 분할               {feature_name:8s} (표본 부족)")
                continue
            auc, ap, precision, recall, n, rate = out
            log(f"    ② 시간 분할 ({CUTOFF_YEAR})       {feature_name:8s} {auc:.3f}  "
                f"{ap:.3f}   {precision:.3f}  {recall:.3f} {n:8,}")
            results_rows.append({
                "task": task, "split": f"② 시간 분할 {CUTOFF_YEAR}",
                "features": feature_name, "auc": round(auc, 4),
                "ap": round(ap, 4), "topk_precision": round(precision, 4),
                "topk_recall": round(recall, 4), "n_test": n,
                "positive_rate": round(rate, 4)})

        strict_mask = test_mask & ~np.isin(clusters, list(old_clusters))
        for feature_name, matrix in (("서열만", sequence_only),
                                     ("+3차원", full)):
            out = evaluate(matrix, labels, clusters, train_mask, strict_mask,
                           pdbs)
            if out is None:
                log(f"    ③ 시간+집단 제외           {feature_name:8s} (표본 부족)")
                continue
            auc, ap, precision, recall, n, rate = out
            log(f"    ③ 시간 + 집단 제외          {feature_name:8s} {auc:.3f}  "
                f"{ap:.3f}   {precision:.3f}  {recall:.3f} {n:8,}")
            results_rows.append({
                "task": task, "split": "③ 시간 + 집단 제외",
                "features": feature_name, "auc": round(auc, 4),
                "ap": round(ap, 4), "topk_precision": round(precision, 4),
                "topk_recall": round(recall, 4), "n_test": n,
                "positive_rate": round(rate, 4)})

    run_task("파라토프", sequence_matrix, full_matrix)

    # ============================================================ 에피토프
    log("")
    log("=" * 70)
    log("[4] 에피토프 예측")
    log("=" * 70)
    ag_lm = LoadedLM(AG_LM)
    with AG_GEOM.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        ag_keys = [f for f in reader.fieldnames
                   if f not in ("pdb_id", "antigen_chain", "raw_position",
                                "residue")]
        ag_geometry = {}
        for row in reader:
            if row["pdb_id"] in meta:
                ag_geometry[(row["pdb_id"], int(row["raw_position"]))] = \
                    np.array([float(row[k]) for k in ag_keys], dtype=np.float32)
    epitope_of = defaultdict(set)
    for row in csv.DictReader(EPITOPE.open(encoding="utf-8", newline="")):
        epitope_of[row["pdb_id"]].add(int(row["raw_position"]))

    rows_kept, blocks = [], []
    for pdb in sorted(meta):
        if pdb not in epitope_of:
            continue
        sequence = structures[pdb]["antigen_seq"]
        if not sequence:
            continue
        hidden, index = ag_lm.positions(sequence[:ANTIGEN_LIMIT])
        table = {}
        if hidden is not None:
            for slot, at in enumerate(index):
                table[at] = hidden[slot]
        positives = epitope_of[pdb]
        for position in range(1, len(sequence) + 1):
            geometry = ag_geometry.get((pdb, position))
            if geometry is None:
                continue
            onehot_residue = np.zeros(20, dtype=np.float32)
            at = AA20.find(sequence[position - 1])
            if at >= 0:
                onehot_residue[at] = 1.0
            sequence_block = np.concatenate([
                onehot_residue,
                physchem_window(sequence, position - 1),
                [position / len(sequence), len(sequence)],
                table.get(position - 1,
                          np.zeros(ag_lm.dimension, dtype=np.float32))])
            rows_kept.append((pdb, position,
                              1 if position in positives else 0))
            blocks.append((sequence_block.astype(np.float32), geometry))
    labels = np.array([r[2] for r in rows_kept])
    pdbs = np.array([r[0] for r in rows_kept])
    clusters = np.array([meta[r[0]][0] for r in rows_kept])
    years = np.array([meta[r[0]][1] for r in rows_kept])
    sequence_matrix = np.vstack([b[0] for b in blocks])
    full_matrix = np.hstack([sequence_matrix,
                             np.vstack([b[1] for b in blocks])])
    log(f"  예제 {len(labels):,}개, 에피토프 {labels.mean() * 100:.1f}%, "
        f"기하 특징 {len(ag_keys)}개")

    run_task("에피토프", sequence_matrix, full_matrix)

    with (RESULTS / "trackU_timesplit_v20.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "task", "split", "features", "auc", "ap", "topk_precision",
            "topk_recall", "n_test", "positive_rate"])
        writer.writeheader()
        writer.writerows(results_rows)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)
    log("")

    def pick(task, split, features):
        for row in results_rows:
            if (row["task"] == task and row["split"].startswith(split)
                    and row["features"] == features):
                return row
        return None

    for task in ("파라토프", "에피토프"):
        log(f"  [{task}]")
        for features in ("서열만", "+3차원"):
            a = pick(task, "①", features)
            b = pick(task, "②", features)
            c = pick(task, "③", features)
            if a is None:
                continue
            line = f"    {features:8s} 집단5겹 {a['auc']:.3f}"
            if b:
                line += f"  ->  시간분할 {b['auc']:.3f} ({b['auc'] - a['auc']:+.3f})"
            if c:
                line += f"  ->  +집단제외 {c['auc']:.3f} ({c['auc'] - a['auc']:+.3f})"
            log(line)
        # 3차원 이득이 시간 분할에서도 남는가
        for split, name in (("①", "집단5겹"), ("②", "시간분할"),
                            ("③", "시간+집단제외")):
            s = pick(task, split, "서열만")
            f = pick(task, split, "+3차원")
            if s and f:
                log(f"      {name:12s} 3차원 이득: AUC {f['auc'] - s['auc']:+.3f}, "
                    f"AP {f['ap'] - s['ap']:+.3f}")
        log("")

    log("  읽는 법")
    log("    - 시간 분할에서 떨어진 몫이 **전향적 어려움**이다.")
    log("    - 3차원 이득이 시간 분할에서도 남으면 그 이득은 과적합이 아니다.")
    log("    - ③은 가장 엄하지만 시험 표본이 작아 불안정할 수 있다 (n 을 함께 보라).")

    log("")
    log("한계")
    log("  - 시간 분할은 '시점' 만 바꾸는 것이 아니다. 2020년 이후 코로나 구조가")
    log("    폭증해 **항원 구성 자체가 다르다** ([2] 표 참고). 성능 하락에")
    log("    분포 변화와 특정 항원 쏠림이 섞여 있고 분리하지 못했다.")
    log("  - release_date 는 PDB 공개일이다. 연구가 수행된 시점이나 항체가")
    log("    발견된 시점이 아니다.")
    log("  - 라벨(접촉)은 여전히 실험 구조에서 온다. 시험 쪽 항체의 구조를")
    log("    아는 상태이므로 '구조를 모르는 새 항체' 상황은 아니다.")
    log("    서열만 설정이 그 상황에 가장 가깝다.")
    log("  - 18·20단계와 공통 한계(복합체 유래 구조, disordered 제외)는 그대로다.")

    # ---------------------------------------------- 그림
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, task in zip(axes, ("파라토프", "에피토프")):
        labels_en = ["cluster CV", f"time split {CUTOFF_YEAR}",
                     "time + cluster excl."]
        x = np.arange(3)
        for offset, features, colour in ((-0.2, "서열만", "#4C72B0"),
                                         (0.2, "+3차원", "#55A868")):
            values = []
            for split in ("①", "②", "③"):
                row = pick(task, split, features)
                values.append(row["auc"] if row else 0.0)
            ax.bar(x + offset, values, 0.4,
                   label="sequence only" if features == "서열만" else "+ 3D",
                   color=colour)
        ax.axhline(0.5, color="#888", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_en, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("AUC")
        ax.set_ylim(0.4, 1.0)
        ax.set_title("Paratope" if task == "파라토프" else "Epitope",
                     fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("Prospective (time-split) evaluation: what you actually get",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackU_fig1_v20.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackU_report_v20.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
