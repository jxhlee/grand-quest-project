"""
8단계 — 파라토프 예측: "항체 서열만 보고 어느 자리가 항원에 닿을지 맞히기"

왜 이 과제로 방향을 바꾸는가:
  v4~v7 의 결합 예측은 네 번의 통제된 시도 끝에 벽이 확인됐다
  (같은 항원 집단 내 AUC 0.685, 처음 보는 집단 0.52 = 찍기).
  그 과제의 치명적 약점은 **음성 쌍을 섞어서 만들었다**는 것이었다.
  실제로 '결합하지 않음'이 확인된 데이터가 없었기 때문이다.

  파라토프 예측은 그 약점이 없다. 트랙 B 에서 구조 280개의 원자 좌표를 직접 재서
  **어느 잔기가 실제로 항원에 닿는지 실험 사실로 알고 있다.**
      양성: 항원 원자와 4.5 Å 이내 (구조당 평균 11.8개, 전체의 9.8%)
      음성: 같은 항체의 나머지 자리
  가짜 음성이 아니라 진짜 음성이다.

  그리고 임베딩을 **평균하지 않는다.** v4~v7 이 반복해서 빠진 '평균의 함정'
  (항원 306잔기를 평균하면 에피토프 기여도가 6.7%로 묻힌다)이 원리적으로 없다.
  위치별로 예측하는 과제이므로 위치별 임베딩을 그대로 쓴다.

★ 이 과제의 진짜 질문
  "CDR 자리가 닿는다"는 것은 트랙 B 에서 이미 알고 있다(접촉의 91.9%가 CDR).
  그러므로 **위치만 알아도 상당히 맞힐 수 있다.** 그것은 새로운 발견이 아니다.
  진짜 질문은 이것이다:

      > 위치를 알고 있을 때, **서열이 추가 정보를 주는가?**
      > 같은 CDR 자리라도 어떤 아미노산이 놓였는지에 따라 닿을지 말지가 달라지는가?

  그래서 '위치 사전확률' 기준선을 반드시 먼저 만들고, 그것을 넘는지로 판단한다.
  (학습 구조들에서 '이 칸은 몇 % 가 닿았나'를 센 것이 위치 사전확률이다.)
  이 기준선을 못 넘으면 "서열은 추가 정보를 주지 않는다"가 결론이다.

누수 방지:
  - 분할은 **구조(항체) 단위**로 한다. 같은 항체의 자리들이 학습과 시험에 나뉘면
    사실상 정답을 보여주는 셈이다.
  - 비슷한 항체도 함께 묶는다 (서열 유사도 0.8). PDB 에는 거의 같은 항체가 많다.
  - 위치 사전확률은 **학습 구조만으로** 센다.

한계 (보고서에 적을 것):
  - 구조에 전자밀도가 안 보여 빠진 잔기가 있다. 트랙 B 에서 관측 비율 0.996 이었으므로
    약 0.4% 를 '닿지 않음'으로 잘못 넣고 있다. 작지만 기록한다.
  - 경쇄는 쓰지 않았다. 실제 파라토프는 중쇄와 경쇄가 함께 만든다.
  - 항원 쪽 정보를 주지 않는다. 즉 "이 항체가 무엇에 붙든 대체로 쓰는 자리"를
    예측하는 것이고, 특정 항원에 대한 자리를 맞히는 것이 아니다.

출력:
  results/trackA_v8_paratope.csv
  results/trackA_v8_paratope_positions.csv
  results/trackA_fig17_paratope_v8.png
  results/trackA_report_v8.txt

실행:
  python scripts/stage8_paratope_v1.py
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
    ALN_LEN, PATHS, REGIONS, region_of, write_csv,
)
from prepare_pairs_v4 import cluster_antigens  # noqa: E402
from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402
from stage3_contacts_v1 import column_map, read_aligned_fasta  # noqa: E402
from stage6_combined_v6 import LoadedLM  # noqa: E402

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

RESULTS = PATHS["results"]
CONTACT_CSV = RESULTS / "trackB_contact_residues_v1.csv"
ANTIBODY_LM = RESULTS / "v6_antibody_lm.joblib"

CUTOFF = 4.5
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}
REGION_NAMES = list(REGIONS)
N_SPLITS = 5            # 구조 단위 교차검증
TOP_K = 15              # 구조당 상위 몇 개를 뽑아 정확도를 볼지
SEED = 20261125

HYDROPATHY = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
              "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
              "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
              "Y": -1.3, "V": 4.2}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
          "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
          "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
          "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
AROMATIC = set("FWY")


def residue_properties(char):
    return [HYDROPATHY.get(char, 0.0), CHARGE.get(char, 0.0),
            VOLUME.get(char, 120.0) / 100.0,
            1.0 if char in AROMATIC else 0.0]


# ===================================================================== 예제 만들기

def build_examples(aligned_of, lm, log):
    """
    구조별로 (항체, 정렬 칸) 하나하나를 예제로 만든다.

    양성 = 트랙 B 에서 4.5 Å 이내로 측정된 칸
    음성 = 같은 항체에서 갭이 아닌 나머지 칸
    """
    contacts = defaultdict(dict)
    with CONTACT_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["min_distance_angstrom"]) <= CUTOFF:
                contacts[row["sequence_id"]][int(row["alignment_position"])] = \
                    float(row["min_distance_angstrom"])

    sequence_ids = sorted(contacts)
    log(f"접촉 자료가 있는 항체(구조) {len(sequence_ids)}개")

    records = []
    skipped = 0
    embedding_cache = {}
    for sequence_id in sequence_ids:
        entity = sequence_id.split("|")[0]
        aligned = aligned_of.get(entity)
        if aligned is None:
            skipped += 1
            continue
        sequence, columns = column_map(aligned)
        if entity not in embedding_cache:
            hidden, index = lm.positions(sequence)
            if hidden is None:
                skipped += 1
                continue
            by_position = {int(p): hidden[i] for i, p in enumerate(index)}
            embedding_cache[entity] = by_position
        by_position = embedding_cache[entity]

        positive_columns = contacts[sequence_id]
        for position, column in enumerate(columns):
            char = sequence[position]
            if char not in AA_INDEX:
                continue
            embedding = by_position.get(position)
            if embedding is None:
                continue
            records.append({
                "sequence_id": sequence_id,
                "entity": entity,
                "aligned_sequence": aligned,
                "column": column,
                "residue": char,
                "label": 1 if column in positive_columns else 0,
                "embedding": embedding,
                "sequence": sequence,
                "position": position,
            })
    log(f"  예제 {len(records):,}개 (건너뛴 항체 {skipped}개)")
    positives = sum(r["label"] for r in records)
    log(f"  양성 {positives:,}개 ({positives / len(records) * 100:.1f}%) / "
        f"음성 {len(records) - positives:,}개")
    return records


def neighbourhood_features(record, half=4):
    """자리 주변 ±4 잔기의 성질 평균 — '이 자리가 어떤 동네에 있나'."""
    sequence = record["sequence"]
    position = record["position"]
    start = max(0, position - half)
    end = min(len(sequence), position + half + 1)
    window = sequence[start:end]
    if not window:
        return np.zeros(4, dtype=np.float32)
    values = np.array([residue_properties(c) for c in window], dtype=np.float32)
    return values.mean(axis=0)


# ===================================================================== 특징 블록

def feature_blocks(records, position_prior):
    """여러 종류의 특징을 따로 만들어 둔다. 설정별로 골라 쓴다."""
    n = len(records)

    prior = np.array([[position_prior.get(r["column"], 0.0)] for r in records],
                     dtype=np.float32)

    region = np.zeros((n, len(REGION_NAMES)), dtype=np.float32)
    column_onehot = np.zeros((n, ALN_LEN), dtype=np.float32)
    for i, record in enumerate(records):
        region[i, REGION_NAMES.index(region_of(record["column"]))] = 1.0
        column_onehot[i, record["column"] - 1] = 1.0

    residue = np.zeros((n, 20), dtype=np.float32)
    properties = np.zeros((n, 4), dtype=np.float32)
    for i, record in enumerate(records):
        residue[i, AA_INDEX[record["residue"]]] = 1.0
        properties[i] = residue_properties(record["residue"])

    neighbourhood = np.vstack([neighbourhood_features(r) for r in records])
    embedding = np.vstack([r["embedding"] for r in records]).astype(np.float32)

    return {
        "prior": prior,
        "position": np.hstack([column_onehot, region]),
        "residue": np.hstack([residue, properties]),
        "neighbourhood": neighbourhood,
        "embedding": embedding,
    }


# ===================================================================== 평가

def top_k_precision(records, scores, k=TOP_K):
    """구조마다 점수 상위 k개를 뽑았을 때 실제 접촉 비율."""
    by_structure = defaultdict(list)
    for record, score in zip(records, scores):
        by_structure[record["sequence_id"]].append((score, record["label"]))
    values = []
    for items in by_structure.values():
        items.sort(key=lambda t: -t[0])
        chosen = items[:k]
        values.append(sum(label for _, label in chosen) / len(chosen))
    return float(np.mean(values))


def recall_at_k(records, scores, k=TOP_K):
    """구조마다 상위 k개로 실제 접촉 잔기를 몇 % 잡아냈나."""
    by_structure = defaultdict(list)
    for record, score in zip(records, scores):
        by_structure[record["sequence_id"]].append((score, record["label"]))
    values = []
    for items in by_structure.values():
        total = sum(label for _, label in items)
        if total == 0:
            continue
        items.sort(key=lambda t: -t[0])
        values.append(sum(label for _, label in items[:k]) / total)
    return float(np.mean(values))


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    for path in (CONTACT_CSV, ANTIBODY_LM):
        if not path.exists():
            print(f"입력이 없다: {path}")
            return 1

    log("=" * 74)
    log("8단계 — 파라토프 예측: 서열만 보고 어느 자리가 항원에 닿을지 맞히기")
    log("=" * 74)
    log("v4~v7 의 결합 예측은 음성 쌍을 섞어서 만든 것이 치명적 약점이었다.")
    log("이 과제는 구조에서 원자 거리를 직접 재서 얻은 **실험 사실**을 정답으로 쓴다.")
    log(f"  양성: 항원 원자와 {CUTOFF} Å 이내  /  음성: 같은 항체의 나머지 자리")
    log("그리고 위치별로 예측하므로 임베딩을 평균하지 않는다 —")
    log("v4~v7 이 반복해서 빠진 '평균의 함정'이 원리적으로 없다.")
    log("")
    log("★ 이 과제의 진짜 질문")
    log("  'CDR 자리가 닿는다'는 것은 트랙 B 에서 이미 안다(접촉의 91.9%가 CDR).")
    log("  그러므로 위치만 알아도 상당히 맞힐 수 있고, 그것은 새 발견이 아니다.")
    log("  진짜 질문은: **위치를 알고 있을 때 서열이 추가 정보를 주는가?**")
    log("  그래서 '위치 사전확률' 기준선을 먼저 만들고 그것을 넘는지로 판단한다.")
    log("")

    aligned_of = read_aligned_fasta(PATHS["alignment"])
    lm = LoadedLM(ANTIBODY_LM)
    log(f"언어 모델 임베딩 {lm.dimension}차원 (v6-A, 위치별로 사용)")
    log("")

    records = build_examples(aligned_of, lm, log)

    # ------------------------------------------------- 구조 단위 묶음 분할
    log("")
    log("분할: 구조(항체) 단위. 비슷한 항체도 함께 묶는다 (유사도 0.8).")
    entities = sorted({r["entity"] for r in records})
    entity_sequence = {}
    for record in records:
        entity_sequence.setdefault(record["entity"], record["sequence"])
    cluster_array = cluster_antigens([entity_sequence[e] for e in entities],
                                     threshold=0.8)
    cluster_of_entity = dict(zip(entities, (int(c) for c in cluster_array)))
    log(f"  항체 {len(entities)}개 -> 묶음 {len(set(cluster_of_entity.values()))}개")

    rng = np.random.default_rng(SEED)
    clusters = sorted(set(cluster_of_entity.values()))
    rng.shuffle(clusters)
    fold_of_cluster = {c: i % N_SPLITS for i, c in enumerate(clusters)}
    fold = np.array([fold_of_cluster[cluster_of_entity[r["entity"]]]
                     for r in records])
    labels = np.array([r["label"] for r in records])
    log(f"  {N_SPLITS}겹 교차검증 (겹마다 학습 4/5, 시험 1/5)")

    # ------------------------------------------------- 설정
    CONFIGS = [
        ("① 위치 사전확률만 (기준선)", ["prior"], "logreg"),
        ("② 영역만 (CDR/FR)", ["position"], "logreg"),
        ("③ 아미노산 종류만", ["residue"], "logreg"),
        ("④ 위치 + 아미노산", ["prior", "position", "residue"], "logreg"),
        ("⑤ 위치 + 주변 성질", ["prior", "position", "neighbourhood"], "logreg"),
        ("⑥ ★ 위치 + 언어모델 임베딩", ["prior", "position", "embedding"], "gbm"),
        ("⑦ ★ 전부", ["prior", "position", "residue", "neighbourhood",
                     "embedding"], "gbm"),
        ("⑧ 서열만 (위치 정보 없음)", ["residue", "neighbourhood", "embedding"],
         "gbm"),
    ]

    log("")
    log("=" * 74)
    log("[결과] 구조 단위 5겹 교차검증")
    log("=" * 74)
    log(f"{'설정':30s} {'AUC':>12s} {'AP':>8s} {'상위15 정확도':>13s} "
        f"{'상위15 재현율':>13s}")
    log("-" * 80)

    rows = []
    predictions_by_config = {}
    for name, blocks_wanted, kind in CONFIGS:
        scores = np.zeros(len(records), dtype=float)
        for current in range(N_SPLITS):
            train_mask = fold != current
            test_mask = ~train_mask
            # 위치 사전확률은 학습 구조만으로 센다 (누수 방지)
            train_records = [r for r, keep in zip(records, train_mask) if keep]
            counts = Counter(r["column"] for r in train_records)
            positives = Counter(r["column"] for r in train_records if r["label"])
            prior = {column: positives.get(column, 0) / counts[column]
                     for column in counts}
            blocks = feature_blocks(records, prior)
            features = np.hstack([blocks[b] for b in blocks_wanted])
            if kind == "logreg":
                model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1,
                                           class_weight="balanced")
            else:
                model = HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.08, random_state=SEED)
            model.fit(features[train_mask], labels[train_mask])
            scores[test_mask] = model.predict_proba(features[test_mask])[:, 1]

        auc = float(roc_auc_score(labels, scores))
        average_precision = float(average_precision_score(labels, scores))
        precision = top_k_precision(records, scores)
        recall = recall_at_k(records, scores)
        predictions_by_config[name] = scores
        log(f"{name:30s} {auc:12.3f} {average_precision:8.3f} "
            f"{precision:13.3f} {recall:13.3f}")
        rows.append({"config": name, "model": kind,
                     "roc_auc": round(auc, 4),
                     "average_precision": round(average_precision, 4),
                     "top15_precision": round(precision, 4),
                     "top15_recall": round(recall, 4)})

    write_csv(RESULTS / "trackA_v8_paratope.csv",
              ["config", "model", "roc_auc", "average_precision",
               "top15_precision", "top15_recall"], rows)

    # ------------------------------------------------- 해석
    by_name = {r["config"]: r for r in rows}
    baseline = by_name["① 위치 사전확률만 (기준선)"]
    best = max(rows, key=lambda r: r["roc_auc"])
    embedding_row = by_name["⑥ ★ 위치 + 언어모델 임베딩"]
    sequence_only = by_name["⑧ 서열만 (위치 정보 없음)"]

    log("")
    log("=" * 74)
    log("[해석]")
    log("=" * 74)
    log(f"  무작위 찍기                      AUC 0.500")
    log(f"  ① 위치 사전확률만 (기준선)        AUC {baseline['roc_auc']:.3f}")
    log(f"  가장 좋은 설정: {best['config']}  AUC {best['roc_auc']:.3f}")
    gain = best["roc_auc"] - baseline["roc_auc"]
    log(f"  기준선 대비 {gain:+.3f}")
    log("")
    log("  ★ 핵심 질문: 위치를 알고 있을 때 서열이 추가 정보를 주는가?")
    log(f"    ① 위치만            {baseline['roc_auc']:.3f}")
    log(f"    ⑥ 위치 + 임베딩      {embedding_row['roc_auc']:.3f}  "
        f"({embedding_row['roc_auc'] - baseline['roc_auc']:+.3f})")
    log(f"    ⑦ 전부              {by_name['⑦ ★ 전부']['roc_auc']:.3f}  "
        f"({by_name['⑦ ★ 전부']['roc_auc'] - baseline['roc_auc']:+.3f})")
    if gain > 0.03:
        log("    -> **서열이 추가 정보를 준다.** 같은 자리라도 어떤 아미노산이")
        log("       놓였는지에 따라 닿을지 말지가 달라진다는 뜻이다.")
        log("       이것은 트랙 B 의 '위치 통계'를 넘어서는 새로운 결과다.")
    elif gain > 0.01:
        log("    -> 서열이 약간의 추가 정보를 준다. 다만 개선 폭이 작다.")
    else:
        log("    -> **서열은 추가 정보를 주지 않는다.** 위치만 알면 그게 전부다.")
        log("       '어느 자리가 닿나'는 항체마다 다르지 않고 거의 고정이라는 뜻이다.")
    log("")
    log(f"  ⑧ 서열만 (위치 정보 없음)  AUC {sequence_only['roc_auc']:.3f}")
    if sequence_only["roc_auc"] > 0.65:
        log("    -> 위치를 전혀 알려주지 않아도 상당히 맞힌다. 서열 자체에")
        log("       '나는 결합 자리다'라는 신호가 들어 있다는 뜻이다.")
    else:
        log("    -> 위치를 모르면 잘 못 맞힌다. 결합 자리라는 정보의 대부분은")
        log("       '서열 어디쯤인가'에 들어 있다.")
    log("")
    log(f"  실용 관점: 상위 {TOP_K}개를 뽑으면 실제 접촉의 "
        f"{best['top15_recall'] * 100:.0f}% 를 잡아내고,")
    log(f"  그중 {best['top15_precision'] * 100:.0f}% 가 진짜 접촉이다 "
        f"(항체당 실제 접촉은 평균 11.8개).")

    # ------------------------------------------------- 위치별 상세
    best_scores = predictions_by_config[best["config"]]
    by_column = defaultdict(lambda: [0, 0, []])
    for record, score in zip(records, best_scores):
        entry = by_column[record["column"]]
        entry[0] += 1
        entry[1] += record["label"]
        entry[2].append(score)
    position_rows = []
    for column in range(1, ALN_LEN + 1):
        total, positive, scores_here = by_column.get(column, (0, 0, []))
        position_rows.append({
            "alignment_position": column,
            "region": region_of(column),
            "n_examples": total,
            "n_contacts": positive,
            "true_contact_rate": round(positive / total, 4) if total else None,
            "mean_predicted": round(float(np.mean(scores_here)), 4)
            if scores_here else None,
        })
    write_csv(RESULTS / "trackA_v8_paratope_positions.csv",
              ["alignment_position", "region", "n_examples", "n_contacts",
               "true_contact_rate", "mean_predicted"], position_rows)

    # ------------------------------------------------- 그림
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    names = [r["config"] for r in rows]
    labels_en = ["(1) position prior", "(2) region only", "(3) residue only",
                 "(4) pos + residue", "(5) pos + neighbourhood",
                 "(6) pos + LM embed", "(7) all", "(8) sequence only"]
    x = np.arange(len(rows))
    colors = ["#4C72B0"] + ["#8C8C8C"] * 4 + ["#C44E52", "#C44E52", "#55A868"]
    ax.bar(x, [r["roc_auc"] for r in rows], color=colors[:len(rows)])
    ax.axhline(baseline["roc_auc"], color="k", ls="--", lw=1,
               label=f"position-prior baseline ({baseline['roc_auc']:.3f})")
    ax.axhline(0.5, color="gray", ls=":", lw=1, label="chance (0.500)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_en[:len(rows)], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC (structure-grouped 5-fold CV)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Paratope prediction: does sequence add to position?")
    ax.legend(fontsize=8)

    ax = axes[1]
    true_rate = [p["true_contact_rate"] or 0 for p in position_rows]
    predicted = [p["mean_predicted"] or 0 for p in position_rows]
    is_cdr = [p["region"].startswith("CDR") for p in position_rows]
    ax.scatter([t for t, c in zip(true_rate, is_cdr) if not c],
               [p for p, c in zip(predicted, is_cdr) if not c],
               color="#4C72B0", alpha=0.8, label="Framework position")
    ax.scatter([t for t, c in zip(true_rate, is_cdr) if c],
               [p for p, c in zip(predicted, is_cdr) if c],
               color="#C44E52", alpha=0.8, label="CDR position")
    limit = max(max(true_rate), max(predicted)) * 1.05
    ax.plot([0, limit], [0, limit], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("True contact rate at this position")
    ax.set_ylabel("Mean predicted probability")
    ax.set_title(f"Per-position calibration ({best['config'][:20]})")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig17_paratope_v8.png", dpi=150)
    plt.close(fig)

    log("")
    log("  ★ 한계")
    log("    - 구조에 빠진 잔기(관측 비율 0.996)를 '닿지 않음'으로 넣고 있다 (약 0.4%).")
    log("    - 경쇄를 쓰지 않았다. 실제 파라토프는 중쇄와 경쇄가 함께 만든다.")
    log("    - 항원 정보를 주지 않으므로, '무엇에 붙든 대체로 쓰는 자리'를 예측하는")
    log("      것이고 특정 항원에 대한 자리를 맞히는 것이 아니다.")

    (RESULTS / "trackA_report_v8.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
