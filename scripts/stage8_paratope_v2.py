"""
8단계 v2 — 파라토프·에피토프 예측: 경쇄를 넣고, 항원을 보게 하고, 원본 좌표를 쓴다.

v8(v1) 은 AUC 0.932 로 이 탐구에서 가장 잘 작동한 모델이었다. 그런데 셋이 빠져 있었다.

| | v8 v1 | **v8 v2** |
|---|---|---|
| 경쇄 | 안 씀 | **씀** (트랙B v2 에서 파라토프의 32% 가 경쇄였다) |
| 항원 | 안 봄 | **봄** ("이 항원에 대해 쓸 자리" 예측) |
| 좌표 | 정렬(CDR3 잘림) | **원본**(안 잘림) |

그리고 반대쪽 질문을 처음 다룬다:

    **에피토프 예측** — 항원의 어느 자리가 공격받는가 (백신 설계의 핵심 질문)

────────────────────────────────────────────────────────────────────────
세 가지 과제

  과제 1. 파라토프 (중쇄) — v8 v1 과 비교할 수 있는 기준
  과제 2. 파라토프 (중쇄 + 경쇄) — 경쇄를 넣으면 나아지는가
  과제 3. 에피토프 (항원 쪽) — 새 과제

★ 각 과제의 '진짜 질문'을 먼저 정한다 (v8 v1 에서 배운 방식)
  v8 v1 에서 **위치 사전확률만으로 AUC 0.925** 가 나왔다.
  "CDR 자리가 닿는다"는 것은 이미 아는 사실이므로 그것을 넘는지로 판단해야 한다.
  그래서 모든 과제에 **위치 사전확률 기준선**을 먼저 만든다.

  에피토프는 사정이 다르다. 항원은 길이도 종류도 제각각이어서 '위치 사전확률'이
  의미가 없다. 대신 **잔기 종류 + 주변 성질**이 기준선이 된다.

★ 항원을 넣는 방식 (과제 1·2)
  항원 전체를 평균하면 에피토프가 희석된다 (v7 에서 확인: 길이 306 이면 6.7%).
  그래서 **항원을 9잔기 창으로 훑어 CDR3 와 궁합이 가장 좋은 창**을 찾고
  그 창의 성질을 특징으로 쓴다 (v7 의 상보성 특징을 재사용).
  v7 에서는 이것이 결합 예측에 도움이 안 됐다. **파라토프 예측에서도 그런지 본다** —
  과제가 다르면 결과가 다를 수 있다.

누수 방지
  분할은 **구조(항체) 단위 5겹 교차검증**이고, 비슷한 항체도 함께 묶는다(유사도 0.8).
  위치 사전확률은 학습 구조만으로 센다.

출력:
  results/trackH_paratope_v2.csv
  results/trackH_epitope_v2.csv
  results/trackH_fig1_paratope_v2.png
  results/trackH_fig2_epitope_v2.png
  results/trackH_report_v2.txt

실행:
  python scripts/stage8_paratope_v2.py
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
from common import PATHS, write_csv  # noqa: E402
from prepare_pairs_v4 import cluster_antigens  # noqa: E402
from stage2_lm_v5a_ngram import cdr_spans  # noqa: E402
from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402
from stage6_combined_v6 import LoadedLM  # noqa: E402
from stage7_binding_v7 import (  # noqa: E402
    PATCH, complementarity_features, patch_profiles, property_profile,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

RESULTS = PATHS["results"]
PARATOPE_CSV = RESULTS / "trackB2_paratope_v2.csv"
EPITOPE_CSV = RESULTS / "trackB2_epitope_v2.csv"
STRUCTURES_CSV = RESULTS / "trackB2_structures_v2.csv"
ANTIBODY_LM = RESULTS / "v6_antibody_lm.joblib"
ANTIGEN_LM = RESULTS / "v6_antigen_lm.joblib"

CUTOFF = 4.5
N_SPLITS = 5
TOP_K = 15
EPITOPE_TOP_K = 25
GBM_ITERS = 250
SEED = 20261125
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}
REGION_NAMES = ["FR", "FR1", "FR2", "FR3", "FR4", "CDR1", "CDR2", "CDR3", "VL"]


def residue_properties(char):
    profile = property_profile(char)
    return profile[0] if len(profile) else np.zeros(5, dtype=np.float32)


def neighbourhood(sequence, position, half=4):
    start = max(0, position - half)
    end = min(len(sequence), position + half + 1)
    window = sequence[start:end]
    if not window:
        return np.zeros(5, dtype=np.float32)
    return property_profile(window).mean(axis=0)


# ===================================================================== 데이터

def load_structures():
    with STRUCTURES_CSV.open(encoding="utf-8", newline="") as handle:
        return {row["pdb_id"]: row for row in csv.DictReader(handle)}


def load_contacts(path, key_fields):
    out = defaultdict(dict)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["min_distance_angstrom"]) <= CUTOFF:
                key = tuple(row[f] for f in key_fields)
                out[key][int(row["raw_position"])] = float(
                    row["min_distance_angstrom"])
    return out


def build_paratope_examples(structures, lm, include_light, log):
    """
    항체 쪽 예제. (구조, 사슬, 원본 위치) 하나가 한 예제다.
    양성 = 항원과 4.5 A 이내로 측정된 자리, 음성 = 그 사슬의 나머지 자리.
    """
    contacts = load_contacts(PARATOPE_CSV, ("pdb_id", "chain_role"))
    records = []
    embedding_cache = {}
    for pdb_id, structure in structures.items():
        roles = [("H", structure["heavy_seq"])]
        if include_light and structure["light_seq"]:
            roles.append(("L", structure["light_seq"]))
        for role, sequence in roles:
            if not sequence:
                continue
            positive = contacts.get((pdb_id, role), {})
            if role == "H" and not positive:
                continue
            key = (sequence, role)
            if key not in embedding_cache:
                hidden, index = lm.positions(sequence)
                embedding_cache[key] = (
                    {int(p): hidden[i] for i, p in enumerate(index)}
                    if hidden is not None else {})
            by_position = embedding_cache[key]

            spans = cdr_spans(sequence) if role == "H" else {}
            labels = ["VL"] * len(sequence) if role == "L" \
                else ["FR"] * len(sequence)
            for name, (start, end) in spans.items():
                for i in range(start, min(end, len(sequence))):
                    labels[i] = name

            for index0, char in enumerate(sequence):
                if char not in AA_INDEX:
                    continue
                embedding = by_position.get(index0)
                if embedding is None:
                    continue
                records.append({
                    "pdb_id": pdb_id,
                    "role": role,
                    "sequence": sequence,
                    "position": index0,
                    "relative": index0 / max(len(sequence) - 1, 1),
                    "residue": char,
                    "region": labels[index0],
                    "label": 1 if (index0 + 1) in positive else 0,
                    "embedding": embedding,
                    "antigen_seq": structure["antigen_seq"][:900],
                    "antigen_class": structure["antigen_class"],
                })
    log(f"  예제 {len(records):,}개 "
        f"(중쇄 {sum(1 for r in records if r['role'] == 'H'):,} / "
        f"경쇄 {sum(1 for r in records if r['role'] == 'L'):,})")
    positives = sum(r["label"] for r in records)
    log(f"  양성 {positives:,}개 ({positives / max(len(records), 1) * 100:.1f}%)")
    return records


def build_epitope_examples(structures, lm, log):
    """항원 쪽 예제. 양성 = 항체와 4.5 A 이내로 측정된 항원 자리."""
    contacts = load_contacts(EPITOPE_CSV, ("pdb_id",))
    records = []
    embedding_cache = {}
    for pdb_id, structure in structures.items():
        sequence = structure["antigen_seq"][:900]
        positive = contacts.get((pdb_id,), {})
        if not positive or not sequence:
            continue
        if sequence not in embedding_cache:
            hidden, index = lm.positions(sequence)
            embedding_cache[sequence] = (
                {int(p): hidden[i] for i, p in enumerate(index)}
                if hidden is not None else {})
        by_position = embedding_cache[sequence]
        heavy = structure["heavy_seq"]
        spans = cdr_spans(heavy)
        cdr3 = (heavy[spans["CDR3"][0]:spans["CDR3"][1]]
                if "CDR3" in spans else "")
        cdr3_property = (property_profile(cdr3).mean(axis=0) if cdr3
                         else np.zeros(5, dtype=np.float32))
        for index0, char in enumerate(sequence):
            if char not in AA_INDEX:
                continue
            embedding = by_position.get(index0)
            if embedding is None:
                continue
            records.append({
                "pdb_id": pdb_id,
                "sequence": sequence,
                "position": index0,
                "relative": index0 / max(len(sequence) - 1, 1),
                "residue": char,
                "label": 1 if (index0 + 1) in positive else 0,
                "embedding": embedding,
                "cdr3_property": cdr3_property,
                "antigen_class": structure["antigen_class"],
            })
    log(f"  예제 {len(records):,}개")
    positives = sum(r["label"] for r in records)
    log(f"  양성 {positives:,}개 ({positives / max(len(records), 1) * 100:.1f}%)")
    return records


# ===================================================================== 특징

def paratope_blocks(records, position_prior, antigen_patches):
    n = len(records)
    prior = np.array([[position_prior.get((r["role"], r["position"]), 0.0)]
                      for r in records], dtype=np.float32)
    position = np.array([[r["position"], r["relative"]] for r in records],
                        dtype=np.float32)
    region = np.zeros((n, len(REGION_NAMES)), dtype=np.float32)
    residue = np.zeros((n, 20), dtype=np.float32)
    properties = np.zeros((n, 5), dtype=np.float32)
    local = np.zeros((n, 5), dtype=np.float32)
    role = np.zeros((n, 2), dtype=np.float32)
    for i, record in enumerate(records):
        if record["region"] in REGION_NAMES:
            region[i, REGION_NAMES.index(record["region"])] = 1.0
        residue[i, AA_INDEX[record["residue"]]] = 1.0
        properties[i] = residue_properties(record["residue"])
        local[i] = neighbourhood(record["sequence"], record["position"])
        role[i, 0 if record["role"] == "H" else 1] = 1.0
    embedding = np.vstack([r["embedding"] for r in records]).astype(np.float32)

    # 항원 특징: 상보성 (v7 재사용). 항체 쪽은 '이 자리의 성질'을 쓴다.
    antigen = np.vstack([
        complementarity_features(properties[i], antigen_patches[records[i]["pdb_id"]])
        for i in range(n)])

    return {"prior": prior, "position": np.hstack([position, region, role]),
            "residue": np.hstack([residue, properties]),
            "neighbourhood": local, "embedding": embedding,
            "antigen": antigen}


def epitope_blocks(records):
    n = len(records)
    position = np.array([[r["relative"]] for r in records], dtype=np.float32)
    residue = np.zeros((n, 20), dtype=np.float32)
    properties = np.zeros((n, 5), dtype=np.float32)
    local = np.zeros((n, 5), dtype=np.float32)
    for i, record in enumerate(records):
        residue[i, AA_INDEX[record["residue"]]] = 1.0
        properties[i] = residue_properties(record["residue"])
        local[i] = neighbourhood(record["sequence"], record["position"])
    embedding = np.vstack([r["embedding"] for r in records]).astype(np.float32)
    # 항체 쪽 정보: 이 자리의 성질 x 상대 CDR3 의 성질 (궁합)
    cdr3 = np.vstack([r["cdr3_property"] for r in records]).astype(np.float32)
    pairing = np.hstack([cdr3, properties * cdr3, -(properties[:, :1] * cdr3[:, :1])])
    return {"position": position, "residue": np.hstack([residue, properties]),
            "neighbourhood": local, "embedding": embedding,
            "antibody": pairing}


# ===================================================================== 평가

def grouped_folds(records, rng, key="pdb_id"):
    """구조 단위로 묶고, 비슷한 항체는 같은 겹에 둔다."""
    sequences = {}
    for record in records:
        sequences.setdefault(record[key], record["sequence"])
    keys = sorted(sequences)
    cluster = cluster_antigens([sequences[k] for k in keys], threshold=0.8)
    cluster_of = dict(zip(keys, (int(c) for c in cluster)))
    clusters = sorted(set(cluster_of.values()))
    rng.shuffle(clusters)
    fold_of = {c: i % N_SPLITS for i, c in enumerate(clusters)}
    return np.array([fold_of[cluster_of[r[key]]] for r in records]), len(clusters)


def top_k_metrics(records, scores, k, group="pdb_id"):
    by_group = defaultdict(list)
    for record, score in zip(records, scores):
        by_group[record[group]].append((score, record["label"]))
    precisions, recalls = [], []
    for items in by_group.values():
        total = sum(label for _, label in items)
        items.sort(key=lambda t: -t[0])
        chosen = items[:k]
        precisions.append(sum(label for _, label in chosen) / max(len(chosen), 1))
        if total:
            recalls.append(sum(label for _, label in chosen) / total)
    return float(np.mean(precisions)), float(np.mean(recalls))


def run_configs(records, blocks_builder, configs, fold, labels, top_k, log,
                prior_key=None):
    rows = []
    for name, wanted, kind in configs:
        scores = np.zeros(len(records), dtype=float)
        for current in range(N_SPLITS):
            train_mask = fold != current
            test_mask = ~train_mask
            prior = {}
            if prior_key is not None:
                counts, positives = Counter(), Counter()
                for record, keep in zip(records, train_mask):
                    if not keep:
                        continue
                    key = prior_key(record)
                    counts[key] += 1
                    positives[key] += record["label"]
                prior = {key: positives[key] / counts[key] for key in counts}
            blocks = blocks_builder(prior)
            features = np.hstack([blocks[b] for b in wanted])
            if kind == "logreg":
                model = LogisticRegression(max_iter=3000, n_jobs=-1,
                                           class_weight="balanced")
            else:
                model = HistGradientBoostingClassifier(
                    max_iter=GBM_ITERS, learning_rate=0.08, random_state=SEED)
            model.fit(features[train_mask], labels[train_mask])
            scores[test_mask] = model.predict_proba(features[test_mask])[:, 1]
        auc = float(roc_auc_score(labels, scores))
        average_precision = float(average_precision_score(labels, scores))
        precision, recall = top_k_metrics(records, scores, top_k)
        log(f"{name:34s} {auc:9.3f} {average_precision:8.3f} "
            f"{precision:11.3f} {recall:11.3f}")
        rows.append({"config": name, "model": kind, "roc_auc": round(auc, 4),
                     "average_precision": round(average_precision, 4),
                     f"top{top_k}_precision": round(precision, 4),
                     f"top{top_k}_recall": round(recall, 4)})
    return rows


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    for path in (PARATOPE_CSV, EPITOPE_CSV, STRUCTURES_CSV, ANTIBODY_LM,
                 ANTIGEN_LM):
        if not path.exists():
            print(f"입력이 없다: {path}")
            print("먼저 stage3_contacts_v2.py 와 stage2_lm_v6_pretrain.py 를 실행하라.")
            return 1

    log("=" * 74)
    log("8단계 v2 — 파라토프(경쇄·항원 포함) + 에피토프 예측")
    log("=" * 74)
    log("")
    log("v8 v1 은 AUC 0.932 로 가장 잘 작동했지만 셋이 빠져 있었다:")
    log("  경쇄를 안 씀 / 항원을 안 봄 / 정렬 좌표라 CDR3 가 잘림")
    log("트랙B v2 에서 파라토프의 **32% 가 경쇄**였으므로 절반 가까이 놓친 셈이다.")
    log("여기서는 셋을 모두 고치고, 반대쪽 질문(에피토프)도 처음 다룬다.")
    log("")

    structures = load_structures()
    log(f"구조 {len(structures)}개 "
        f"(경쇄 있는 것 {sum(1 for s in structures.values() if s['light_seq'])}개)")

    antibody_lm = LoadedLM(ANTIBODY_LM)
    antigen_lm = LoadedLM(ANTIGEN_LM)
    log(f"언어 모델 임베딩 {antibody_lm.dimension}차원 (위치별로 사용)")

    patches = {pdb_id: patch_profiles(s["antigen_seq"][:900])
               for pdb_id, s in structures.items()}

    # =================================================================
    # 과제 1·2 — 파라토프
    # =================================================================
    log("")
    log("=" * 74)
    log("[과제 1·2] 파라토프 예측 — 경쇄와 항원을 넣으면 나아지는가")
    log("=" * 74)

    rng = np.random.default_rng(SEED)
    log("")
    log("중쇄만:")
    heavy_records = build_paratope_examples(structures, antibody_lm, False, log)
    log("중쇄 + 경쇄:")
    both_records = build_paratope_examples(structures, antibody_lm, True, log)

    paratope_rows = []
    for title, records in (("중쇄만", heavy_records), ("중쇄+경쇄", both_records)):
        labels = np.array([r["label"] for r in records])
        fold, n_clusters = grouped_folds(records, np.random.default_rng(SEED))
        log("")
        log(f"--- {title} (예제 {len(records):,}개, 묶음 {n_clusters}개) ---")
        log(f"{'설정':34s} {'AUC':>9s} {'AP':>8s} {'상위15정확도':>11s} "
            f"{'상위15재현율':>11s}")
        log("-" * 78)

        def builder(prior, records=records):
            return paratope_blocks(records, prior, patches)

        configs = [
            ("① 위치 사전확률만 (기준선)", ["prior"], "logreg"),
            ("② 위치 + 아미노산", ["prior", "position", "residue"], "logreg"),
            ("③ 위치 + 임베딩", ["prior", "position", "embedding"], "gbm"),
            ("④ ★ + 항원 상보성", ["prior", "position", "embedding", "antigen"],
             "gbm"),
            ("⑤ ★ 전부", ["prior", "position", "residue", "neighbourhood",
                         "embedding", "antigen"], "gbm"),
        ]
        rows = run_configs(records, builder, configs, fold, labels, TOP_K, log,
                           prior_key=lambda r: (r["role"], r["position"]))
        for row in rows:
            row["task"] = title
        paratope_rows.extend(rows)

    write_csv(RESULTS / "trackH_paratope_v2.csv",
              ["task", "config", "model", "roc_auc", "average_precision",
               f"top{TOP_K}_precision", f"top{TOP_K}_recall"], paratope_rows)

    # ---------------------------------------------- 해석
    by_task = defaultdict(dict)
    for row in paratope_rows:
        by_task[row["task"]][row["config"]] = row
    log("")
    log("[과제 1·2 해석]")
    log(f"  v8 v1 (정렬 좌표, 중쇄만, 항원 없음): AUC 0.932 / AP 0.598")
    for title in ("중쇄만", "중쇄+경쇄"):
        best = max(by_task[title].values(), key=lambda r: r["roc_auc"])
        base = by_task[title]["① 위치 사전확률만 (기준선)"]
        log(f"  {title:10s} 기준선 AUC {base['roc_auc']:.3f} / "
            f"최고 {best['roc_auc']:.3f} ({best['config']})  "
            f"AP {base['average_precision']:.3f} -> "
            f"{best['average_precision']:.3f}")

    antigen_gain_heavy = (by_task["중쇄만"]["④ ★ + 항원 상보성"]["average_precision"]
                          - by_task["중쇄만"]["③ 위치 + 임베딩"]["average_precision"])
    log("")
    log("  ★ 항원을 보게 하면 나아지는가 (AP 기준, 중쇄만)")
    log(f"    ③ 항원 없음 {by_task['중쇄만']['③ 위치 + 임베딩']['average_precision']:.3f}"
        f" -> ④ 항원 상보성 "
        f"{by_task['중쇄만']['④ ★ + 항원 상보성']['average_precision']:.3f}"
        f"  ({antigen_gain_heavy:+.3f})")
    if antigen_gain_heavy > 0.02:
        log("    -> 항원 정보가 도움이 된다. v7(결합 예측)에서는 상보성이 효과가")
        log("       없었는데 파라토프 예측에서는 다르다. **과제가 다르면 결과가 다르다.**")
    else:
        log("    -> 항원 정보가 거의 도움이 안 된다. v7 과 같은 결과다.")
        log("       '어느 자리를 쓰는가'는 항원이 무엇이든 거의 같다는 뜻이다.")

    light_rows = [r for r in both_records if r["role"] == "L"]
    log("")
    log(f"  경쇄 예제 {len(light_rows):,}개 중 양성 "
        f"{sum(r['label'] for r in light_rows):,}개 "
        f"({sum(r['label'] for r in light_rows) / max(len(light_rows), 1) * 100:.1f}%)")
    heavy_best = max(by_task["중쇄만"].values(), key=lambda r: r["roc_auc"])
    both_best = max(by_task["중쇄+경쇄"].values(), key=lambda r: r["roc_auc"])
    log(f"  중쇄만 최고 AUC {heavy_best['roc_auc']:.3f} / "
        f"중쇄+경쇄 최고 {both_best['roc_auc']:.3f}")
    log("  ※ 두 과제는 **예제 집합이 다르므로** 점수를 직접 비교하면 안 된다.")
    log("    경쇄를 넣으면 예제가 늘고 양성 비율도 달라진다.")
    log("    중쇄+경쇄 쪽이 실용적으로 더 쓸모 있다(결합면 전체를 예측).")

    # =================================================================
    # 과제 3 — 에피토프
    # =================================================================
    log("")
    log("=" * 74)
    log("[과제 3] 에피토프 예측 — 항원의 어느 자리가 공격받는가 (새 과제)")
    log("=" * 74)
    log("항원은 길이도 종류도 제각각이라 '위치 사전확률'이 의미가 없다.")
    log("그래서 기준선을 **잔기 종류 + 주변 성질**로 둔다.")
    log("")

    epitope_records = build_epitope_examples(structures, antigen_lm, log)
    if not epitope_records:
        log("에피토프 예제를 만들지 못했다.")
        return 1
    labels = np.array([r["label"] for r in epitope_records])
    fold, n_clusters = grouped_folds(epitope_records,
                                     np.random.default_rng(SEED))
    log(f"  구조 묶음 {n_clusters}개로 5겹 교차검증")
    log("")
    log(f"{'설정':34s} {'AUC':>9s} {'AP':>8s} {'상위25정확도':>11s} "
        f"{'상위25재현율':>11s}")
    log("-" * 78)

    def epitope_builder(prior, records=epitope_records):
        return epitope_blocks(records)

    epitope_configs = [
        ("① 잔기 종류만 (기준선)", ["residue"], "logreg"),
        ("② + 주변 성질", ["residue", "neighbourhood"], "logreg"),
        ("③ + 서열 내 상대 위치", ["residue", "neighbourhood", "position"],
         "gbm"),
        ("④ ★ + 언어모델 임베딩", ["residue", "neighbourhood", "position",
                              "embedding"], "gbm"),
        ("⑤ ★ + 상대 항체 정보", ["residue", "neighbourhood", "position",
                             "embedding", "antibody"], "gbm"),
    ]
    epitope_rows = run_configs(epitope_records, epitope_builder,
                               epitope_configs, fold, labels, EPITOPE_TOP_K,
                               log)
    write_csv(RESULTS / "trackH_epitope_v2.csv",
              ["config", "model", "roc_auc", "average_precision",
               f"top{EPITOPE_TOP_K}_precision", f"top{EPITOPE_TOP_K}_recall"],
              epitope_rows)

    by_name = {r["config"]: r for r in epitope_rows}
    base = by_name["① 잔기 종류만 (기준선)"]
    best = max(epitope_rows, key=lambda r: r["roc_auc"])
    log("")
    log("[과제 3 해석]")
    log(f"  무작위 찍기 AUC 0.500 / 양성 비율 "
        f"{labels.mean() * 100:.1f}%")
    log(f"  ① 잔기 종류만 (기준선) AUC {base['roc_auc']:.3f} / "
        f"AP {base['average_precision']:.3f}")
    log(f"  최고: {best['config']} AUC {best['roc_auc']:.3f} / "
        f"AP {best['average_precision']:.3f}")
    log("")
    if best["roc_auc"] > 0.70:
        log("  -> 에피토프를 상당히 맞힌다. 항원 서열만으로 '공격받을 자리'를")
        log("     예측할 수 있다는 뜻이고, 백신 설계에서 실제로 쓰는 문제다.")
    elif best["roc_auc"] > 0.60:
        log("  -> 찍기보다 분명히 낫지만 파라토프 예측(0.93)에는 크게 못 미친다.")
        log("     항체는 틀이 고정돼 있어 '어디를 쓰는지'가 거의 정해져 있는데,")
        log("     항원은 종류마다 전혀 다르므로 훨씬 어려운 과제다.")
    else:
        log("  -> 거의 맞히지 못한다. 항원 서열만으로는 에피토프를 알 수 없다.")
        log("     실제로 에피토프는 3차원 표면 노출도에 크게 좌우되므로,")
        log("     서열만으로는 한계가 있다는 해석과 맞는다.")

    antibody_gain = (by_name["⑤ ★ + 상대 항체 정보"]["average_precision"]
                     - by_name["④ ★ + 언어모델 임베딩"]["average_precision"])
    log("")
    log(f"  상대 항체 정보를 주면 AP {antibody_gain:+.3f}")
    if antibody_gain > 0.02:
        log("  -> 어느 항체가 상대인지 알면 에피토프 예측이 나아진다.")
        log("     즉 '이 항원의 어디가 공격받나'는 항체에 따라 달라진다.")
    else:
        log("  -> 상대 항체를 알려줘도 나아지지 않는다. 항원 쪽에 '공격받기 쉬운")
        log("     자리'가 항체와 무관하게 정해져 있다는 뜻일 수 있다.")

    # =================================================================
    # 그림
    # =================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    ax = axes[0]
    names = [r["config"] for r in paratope_rows if r["task"] == "중쇄+경쇄"]
    labels_en = ["(1) position prior", "(2) + residue", "(3) + LM embedding",
                 "(4) + antigen", "(5) all"]
    x = np.arange(len(names))
    for offset, title, color in ((-0.2, "중쇄만", "#4C72B0"),
                                 (0.2, "중쇄+경쇄", "#DD8452")):
        values = [by_task[title][n]["roc_auc"] for n in names]
        ax.bar(x + offset, values, 0.4,
               label="heavy only" if title == "중쇄만" else "heavy + light",
               color=color)
    ax.axhline(0.932, color="#55A868", ls=":", lw=1.5,
               label="v8 v1 (alignment coords, heavy only) = 0.932")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_en[:len(names)], rotation=25, ha="right",
                       fontsize=8)
    ax.set_ylabel("ROC-AUC (structure-grouped 5-fold CV)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Paratope prediction v2: light chain and antigen")
    ax.legend(fontsize=8)

    ax = axes[1]
    names = [r["config"] for r in epitope_rows]
    labels_en = ["(1) residue only", "(2) + neighbourhood", "(3) + position",
                 "(4) + LM embedding", "(5) + antibody"]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [by_name[n]["roc_auc"] for n in names], 0.4,
           label="ROC-AUC", color="#4C72B0")
    ax.bar(x + 0.2, [by_name[n]["average_precision"] for n in names], 0.4,
           label="Average precision", color="#C44E52")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance (AUC)")
    ax.axhline(float(labels.mean()), color="gray", ls=":", lw=1,
               label=f"positive rate ({labels.mean():.3f}, chance AP)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_en[:len(names)], rotation=25, ha="right",
                       fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("Epitope prediction: which antigen residues get attacked?")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS / "trackH_fig1_paratope_v2.png", dpi=150)
    plt.close(fig)

    log("")
    log("=" * 74)
    log("[한계]")
    log("=" * 74)
    log("  1. 빠진 잔기(disordered)는 예제에서 아예 제외했다. v1 은 음성으로")
    log("     섞여 있었으므로 이쪽이 더 정확하지만, 예제 수가 줄었다.")
    log("  2. 항원이 여러 사슬인 구조는 좌표를 기준 서열 하나에 투영했다.")
    log("     삼량체에서 같은 위치가 여러 번 양성이 될 수 있다.")
    log("  3. 에피토프는 3차원 표면 노출도에 크게 좌우되는데, 서열만 썼다.")
    log("     구조 정보를 입력으로 쓰면 나아질 것이지만 그러면 '서열만으로")
    log("     예측한다'는 과제 설정이 깨진다.")
    log("  4. 구조가 풀린 항체-항원 쌍만 쓴다. 전체를 대표하지 않는다.")

    (RESULTS / "trackH_report_v2.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
