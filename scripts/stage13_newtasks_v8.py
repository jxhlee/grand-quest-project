"""
13단계 (v8) — 벽을 다른 각도에서 치기: 과제 자체를 바꿔 본다

지금까지의 벽
--------------
v4(0.515) / v5(0.507) / v6(0.525) / v7(0.527).
네 번 모두 **처음 보는 항원 집단**에 대한 결합 예측이 찍기 수준이었다.
특징을 바꿔도, 모델을 키워도, 구조 정보를 넣어도 안 넘어갔다.

네 번 같은 벽에 부딪혔으면 **벽이 아니라 문을 잘못 찾고 있는 것**일 수 있다.
그래서 이번에는 특징을 바꾸지 않고 **과제의 정의를 바꾼다.**

세 실험
--------
실험 A  ★ 새 과제 — "두 항체가 같은 표적에 붙는가?"
        항원 일반화 문제를 **아예 피한다.** 항원을 입력에서 빼고, 항체 두 개만 준다.
        이게 되면 "항체 설계" 에 바로 쓸 수 있다 —
        알려진 결합 항체가 하나 있을 때 비슷한 것을 찾는 것이 실제 설계 작업이다.
        생물학적 근거: 같은 에피토프에 붙는 항체들이 CDR3 모티프를 공유하는 현상이
        알려져 있다 (public clonotype). 그게 서열에 남아 있는지 본다.

        ※ 누수 위험이 크다. 같은 논문에서 나온 거의 같은 항체 두 개를 양성으로 쓰면
          "같은 표적" 이 아니라 "같은 항체" 를 맞히는 것이 된다.
          그래서 (1) 같은 PDB 항목 제외 (2) CDR3 유사도 상한을 네 단계로 걸어
          **유사한 쌍을 점점 더 많이 버리면서** 신호가 살아남는지 본다.

실험 B  벽의 원인 진단 — 학습 곡선
        미지 항원 클래스 AUC 를 **학습에 쓴 항원 집단 수**를 늘리며 잰다.
        계속 0.5 에 붙어 있으면 -> 데이터가 적어서가 아니다. 과제 정의 문제다.
        우상향하면 -> 데이터를 더 모으면 넘을 수 있다는 뜻이다.
        네 번의 실패가 '내 설계가 나빠서' 인지 '원래 이 정도 데이터로는 안 되는 것' 인지
        가린다. 이걸 안 하고 '어렵다' 고만 쓰면 변명이다.

실험 C  기존 성공(0.646)이 진짜인지 의심 — 어려운 음성 대조
        v4 의 0.646 은 '같은 항원 집단 안' 성적이고, 음성은 **다른 집단 + 다른 클래스**
        에서 뽑았다. 그러면 모델이 '결합' 이 아니라 '항원 클래스' 를 맞혀도 점수가 나온다.
        음성을 **같은 클래스 / 다른 집단** 으로 바꿔 (어려운 음성) 다시 잰다.
        점수가 무너지면 0.646 도 부분적으로 허수였다는 뜻이다.

입력:
  data/processed/pairs_v4.csv
  results/v6_antibody_lm.joblib, v6_antigen_lm.joblib

출력 (results/):
  trackI_sametarget_v8.csv
  trackI_learningcurve_v8.csv
  trackI_hardneg_v8.csv
  trackI_fig1_sametarget_v8.png
  trackI_fig2_learningcurve_v8.png
  trackI_report_v8.txt

실행:
  python scripts/stage13_newtasks_v8.py
"""

import csv
import math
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

from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AB_LM = PROJECT_ROOT / "results" / "v6_antibody_lm.joblib"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"

SEED = 20261125
GBM_ITERS = 250
ANTIGEN_LIMIT = 900            # 긴 항원은 앞 900잔기만 (v7 과 같은 규칙)

# 실험 A — CDR3 유사도 상한. 작을수록 비슷한 쌍을 더 많이 버린다 (= 누수 통제가 셈)
SIMILARITY_CAPS = [1.01, 0.90, 0.70, 0.50]
MAX_POSITIVES = 6000
NEGATIVES_PER_POSITIVE = 1

# 실험 B — 학습에 쓸 항원 집단 비율
CLUSTER_FRACTIONS = [0.1, 0.25, 0.5, 1.0]

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# 아미노산 7가지 물리화학 성질 (v7 과 같은 표)
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
         "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
         "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
         "Y": -1.3, "V": 4.2}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
          "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
          "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
          "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
AROMATIC = set("FWYH")
POLAR = set("STNQCY")


# ===================================================================== 공통 도구

class LoadedLM:
    """저장한 마스크 언어 모델의 은닉층만 꺼내 임베딩으로 쓴다."""

    def __init__(self, path):
        import joblib
        bundle = joblib.load(path)
        self.weights = bundle["weights"]
        self.biases = bundle["biases"]
        self.dimension = self.weights[-2].shape[1]

    def pooled(self, sequence, limit=None):
        if limit is not None:
            sequence = sequence[:limit]
        codes, _, _ = windows_of(sequence, WINDOW)
        if codes is None:
            return np.zeros(self.dimension, dtype=np.float32)
        activation = onehot(codes)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
        return activation.mean(axis=0).astype(np.float32)


def physchem(sequence):
    """서열 -> 7차원 물리화학 요약."""
    if not sequence:
        return np.zeros(7, dtype=np.float32)
    n = len(sequence)
    return np.array([
        float(np.mean([HYDRO.get(c, 0.0) for c in sequence])),
        float(sum(CHARGE.get(c, 0.0) for c in sequence)),
        float(sum(1 for c in sequence if c in AROMATIC) / n),
        float(sum(1 for c in sequence if c in POLAR) / n),
        float(np.mean([VOLUME.get(c, 130.0) for c in sequence])),
        float(sum(1 for c in sequence if c == "G") / n),
        float(n),
    ], dtype=np.float32)


def composition(sequence):
    counts = Counter(sequence)
    n = max(1, len(sequence))
    return np.array([counts.get(a, 0) / n for a in AA20], dtype=np.float32)


def kmer_counts(sequence, k=3):
    if len(sequence) < k:
        return {}
    out = Counter(sequence[i:i + k] for i in range(len(sequence) - k + 1))
    norm = math.sqrt(sum(v * v for v in out.values())) or 1.0
    return {key: v / norm for key, v in out.items()}


def kmer_cosine(a, b):
    """두 서열의 k-mer 코사인 유사도 (길이가 달라도 쓸 수 있다)."""
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return float(sum(v * large.get(key, 0.0) for key, v in small.items()))


def majority_auc(y):
    """상수 예측의 AUC 는 정의상 0.5. 자리표시로 둔다."""
    return 0.5


def gbm(seed=SEED):
    return HistGradientBoostingClassifier(
        max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
        l2_regularization=1.0, random_state=seed)


def evaluate(x_train, y_train, x_test, y_test, seed=SEED):
    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        return float("nan"), float("nan")
    model = gbm(seed)
    model.fit(x_train, y_train)
    score = model.predict_proba(x_test)[:, 1]
    return (float(roc_auc_score(y_test, score)),
            float(average_precision_score(y_test, score)))


# ===================================================================== 데이터

def load_pairs():
    with PAIRS.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["vh_seq"] and r["antigen_seq"] and r["cdr3"]]
    return rows


def main():
    for path in (PAIRS, AB_LM, AG_LM):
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
    log("13단계 (v8) — 과제의 정의를 바꿔 벽을 다시 치기")
    log("=" * 70)

    rows = load_pairs()
    log(f"쌍 데이터: {len(rows)}개")
    log("언어 모델 불러오는 중...")
    ab_lm = LoadedLM(AB_LM)
    ag_lm = LoadedLM(AG_LM)
    log(f"  항체 LM 임베딩 {ab_lm.dimension}차원, 항원 LM {ag_lm.dimension}차원")

    # 항체별 특징을 한 번만 계산해 둔다
    log("항체 특징 계산 중...")
    ab_feat, ab_cdr3_kmer, ab_info = {}, {}, {}
    for i, row in enumerate(rows):
        key = row["heavy_entity"]
        if key in ab_feat:
            continue
        cdr3 = row["cdr3"]
        vector = np.concatenate([
            physchem(cdr3),
            physchem(row["cdr1"] or ""),
            physchem(row["cdr2"] or ""),
            composition(cdr3),
            ab_lm.pooled(row["vh_seq"]),
        ])
        ab_feat[key] = vector.astype(np.float32)
        ab_cdr3_kmer[key] = kmer_counts(cdr3, 3)
        ab_info[key] = {
            "cluster": row["antigen_cluster"],
            "klass": row["antigen_class"],
            "pdb": row["pdb_id"],
            "cdr3": cdr3,
            "cdr3_len": len(cdr3),
        }
    log(f"  고유 항체 {len(ab_feat)}개, 항체 특징 {len(next(iter(ab_feat.values())))}차원")

    # ================================================================= 실험 A
    log("")
    log("=" * 70)
    log("실험 A ★ 새 과제 — '두 항체가 같은 표적에 붙는가?'")
    log("=" * 70)
    log("")
    log("항원을 입력에서 뺀다. 항체 두 개만 주고 같은 항원 집단에 붙는지 맞힌다.")
    log("-> 처음 보는 항원이라는 문제가 **구조적으로 사라진다.**")
    log("")

    by_cluster = defaultdict(list)
    for key, info in ab_info.items():
        by_cluster[info["cluster"]].append(key)
    usable = {c: v for c, v in by_cluster.items() if len(v) >= 4}
    log(f"항체 4개 이상인 항원 집단: {len(usable)}개 "
        f"(항체 {sum(len(v) for v in usable.values())}개)")

    # 집단을 학습/시험으로 나눈다 -> 시험 집단은 학습에 한 번도 안 나온다
    clusters = sorted(usable)
    rng.shuffle(clusters)
    n_test = max(2, int(len(clusters) * 0.3))
    test_clusters = set(clusters[:n_test])
    train_clusters = set(clusters[n_test:])
    log(f"집단 분할: 학습 {len(train_clusters)}개 / 시험 {len(test_clusters)}개")
    log("시험 쪽 항원 집단은 학습에 전혀 쓰지 않는다.")

    sametarget_rows = []

    def build_pairs(cluster_set, cap, local_rng):
        """양성 = 같은 집단, 음성 = 다른 집단 + 다른 클래스. 둘 다 같은 분할 안에서만."""
        positives, negatives = [], []
        members = {c: usable[c] for c in cluster_set}
        for cluster, keys in members.items():
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a, b = keys[i], keys[j]
                    if ab_info[a]["pdb"] == ab_info[b]["pdb"]:
                        continue                      # 같은 구조에서 나온 쌍 제외
                    similarity = kmer_cosine(ab_cdr3_kmer[a], ab_cdr3_kmer[b])
                    if similarity >= cap:
                        continue                      # 너무 비슷한 쌍 제외 (누수 통제)
                    positives.append((a, b))
        local_rng.shuffle(positives)
        positives = positives[:MAX_POSITIVES]

        pool = [(c, k) for c, keys in members.items() for k in keys]
        target = len(positives) * NEGATIVES_PER_POSITIVE
        tries = 0
        while len(negatives) < target and tries < target * 40:
            tries += 1
            (ca, a), (cb, b) = (pool[local_rng.integers(len(pool))],
                                pool[local_rng.integers(len(pool))])
            if ca == cb:
                continue
            if ab_info[a]["klass"] == ab_info[b]["klass"]:
                continue                              # 다른 클래스까지 요구한다
            negatives.append((a, b))
        return positives, negatives

    # 항체 특징 벡터의 구간 — 실험 E 의 부위별 제거 실험에 쓴다.
    # 순서: cdr3 물리화학 7 / cdr1 7 / cdr2 7 / cdr3 조성 20 / 언어모델 임베딩 128
    FEATURE_BLOCKS = {
        "cdr3": list(range(0, 7)) + list(range(21, 41)),
        "cdr12": list(range(7, 21)),
        "lm": list(range(41, 41 + ab_lm.dimension)),
    }

    def pair_blocks(pairs, use, keep_blocks=None):
        """순서를 바꿔도 같은 값이 나오는 대칭 특징만 쓴다."""
        columns = None
        if keep_blocks is not None:
            columns = sorted(i for name in keep_blocks for i in FEATURE_BLOCKS[name])
        out = []
        for a, b in pairs:
            va, vb = ab_feat[a], ab_feat[b]
            if columns is not None:
                va, vb = va[columns], vb[columns]
            similarity = kmer_cosine(ab_cdr3_kmer[a], ab_cdr3_kmer[b])
            length_gap = abs(ab_info[a]["cdr3_len"] - ab_info[b]["cdr3_len"])
            length_sum = ab_info[a]["cdr3_len"] + ab_info[b]["cdr3_len"]
            parts = []
            if "sim" in use:
                parts.append(np.array([similarity], dtype=np.float32))
            if "len" in use:
                parts.append(np.array([length_gap, length_sum], dtype=np.float32))
            if "vec" in use:
                parts.append(np.abs(va - vb))
                parts.append((va + vb) * 0.5)
            out.append(np.concatenate(parts))
        return np.vstack(out)

    configs_a = [
        ("① CDR3 유사도 하나만", ("sim",)),
        ("② CDR3 길이만", ("len",)),
        ("③ 특징 벡터만 (유사도 없이)", ("vec",)),
        ("④ 전부", ("sim", "len", "vec")),
    ]

    log("")
    for cap in SIMILARITY_CAPS:
        local_rng = np.random.default_rng(SEED)
        tr_pos, tr_neg = build_pairs(train_clusters, cap, local_rng)
        te_pos, te_neg = build_pairs(test_clusters, cap, local_rng)
        if min(len(tr_pos), len(te_pos)) < 50:
            log(f"[유사도 상한 {cap:.2f}] 양성 쌍이 너무 적다 "
                f"(학습 {len(tr_pos)} / 시험 {len(te_pos)}) — 건너뛴다")
            continue

        cap_text = "통제 없음" if cap > 1.0 else f"{cap:.2f} 미만만 사용"
        log(f"[CDR3 유사도 상한 {cap_text}]  "
            f"학습 양성 {len(tr_pos)} 음성 {len(tr_neg)} / "
            f"시험 양성 {len(te_pos)} 음성 {len(te_neg)}")

        y_train = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
        y_test = np.r_[np.ones(len(te_pos)), np.zeros(len(te_neg))]

        for label, use in configs_a:
            x_train = pair_blocks(tr_pos + tr_neg, use)
            x_test = pair_blocks(te_pos + te_neg, use)
            auc, ap = evaluate(x_train, y_train, x_test, y_test)
            log(f"    {label:28s} AUC {auc:.3f}  AP {ap:.3f}")
            sametarget_rows.append({
                "similarity_cap": cap, "config": label,
                "n_train_pos": len(tr_pos), "n_test_pos": len(te_pos),
                "auc": round(auc, 4), "ap": round(ap, 4)})

        # 대조: 라벨을 섞으면 0.5 여야 한다.
        # [주의] 한 번만 돌리면 안 된다. 시험 쌍들이 서로 독립이 아니다 —
        # 같은 항체가 여러 쌍에 들어가므로 실질 표본 수는 쌍 수가 아니라
        # 항원 집단 수(56개)에 가깝다. 그래서 대조의 흔들림이 크다.
        # 5번 돌려 퍼짐을 재고, 진짜 신호가 그 범위 밖인지 본다.
        x_train = pair_blocks(tr_pos + tr_neg, ("sim", "len", "vec"))
        x_test = pair_blocks(te_pos + te_neg, ("sim", "len", "vec"))
        control_aucs = []
        for repeat in range(5):
            shuffled = y_train.copy()
            np.random.default_rng(SEED + repeat).shuffle(shuffled)
            auc, _ = evaluate(x_train, shuffled, x_test, y_test, seed=SEED + repeat)
            if not math.isnan(auc):
                control_aucs.append(auc)
        if control_aucs:
            mean_c = float(np.mean(control_aucs))
            sd_c = float(np.std(control_aucs))
            log(f"    {'대조: 라벨 섞음 (5회)':28s} AUC {mean_c:.3f} ± {sd_c:.3f}  "
                f"(최소 {min(control_aucs):.3f} 최대 {max(control_aucs):.3f})")
            sametarget_rows.append({
                "similarity_cap": cap, "config": "대조: 라벨 섞음 (5회 평균)",
                "n_train_pos": len(tr_pos), "n_test_pos": len(te_pos),
                "auc": round(mean_c, 4), "ap": round(sd_c, 4)})
        log("")

    with (RESULTS / "trackI_sametarget_v8.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "similarity_cap", "config", "n_train_pos", "n_test_pos", "auc", "ap"])
        writer.writeheader()
        writer.writerows(sametarget_rows)

    # ================================================================= 실험 B
    log("=" * 70)
    log("실험 B — 벽의 원인 진단: 학습 곡선")
    log("=" * 70)
    log("")
    log("미지 항원 클래스 AUC 를 학습 항원 집단 수를 늘리며 잰다.")
    log("계속 0.5 면 데이터 문제가 아니라 과제 정의 문제다.")
    log("")

    # 항원 특징도 한 번만
    log("항원 특징 계산 중...")
    ag_feat = {}
    for row in rows:
        key = row["antigen_entity"]
        if key in ag_feat:
            continue
        sequence = row["antigen_seq"][:ANTIGEN_LIMIT]
        ag_feat[key] = np.concatenate([
            physchem(sequence), composition(sequence), ag_lm.pooled(sequence),
        ]).astype(np.float32)
    log(f"  고유 항원 {len(ag_feat)}개")

    records = [{"ab": r["heavy_entity"], "ag": r["antigen_entity"],
                "cluster": r["antigen_cluster"], "klass": r["antigen_class"]}
               for r in rows
               if r["heavy_entity"] in ab_feat and r["antigen_entity"] in ag_feat]

    def pair_vector(ab_key, ag_key):
        va, vg = ab_feat[ab_key], ag_feat[ag_key]
        # 교차곱은 차원이 너무 크므로 요약 통계로 상호작용을 넣는다
        cross = np.array([float(va[:7] @ vg[:7]),
                          float(np.abs(va[:7] - vg[:7]).sum()),
                          float(va[7:14].sum() * vg[:7].sum())], dtype=np.float32)
        return np.concatenate([va, vg, cross])

    def make_set(subset, local_rng, mode="easy", pool=None):
        """
        양성 = 실제 (항체, 항원) 쌍. 음성 = 항원을 바꿔치기한 순열 쌍.

        [고침] 처음에는 음성을 subset 안에서만 뽑았다. 실험 B 의 시험 집합은
        한 항원 클래스만으로 되어 있어서, '다른 클래스에서 뽑기' 규칙과 충돌해
        음성이 하나도 안 만들어졌다. y_test 가 전부 1 이 되어 AUC 가 nan 이 되고
        실험 B 전체가 조용히 건너뛰어졌다 (출력이 비어 있어서 알았다).
        그래서 음성을 뽑을 풀을 인자로 분리했다.

        mode:
          "easy"    다른 집단 + **다른 클래스**   (쉬움)
          "hard"    다른 집단 + **같은 클래스**   (어려움)
          "cluster" 다른 집단, 클래스는 상관없음  (v4 의 leave-one-class-out 과 동일)
        """
        if pool is None:
            pool = subset
        x, y = [], []
        for record in subset:
            x.append(pair_vector(record["ab"], record["ag"]))
            y.append(1)
            for _ in range(NEGATIVES_PER_POSITIVE):
                for _try in range(80):
                    other = pool[local_rng.integers(len(pool))]
                    if other["cluster"] == record["cluster"]:
                        continue
                    if mode == "hard" and other["klass"] != record["klass"]:
                        continue
                    if mode == "easy" and other["klass"] == record["klass"]:
                        continue
                    x.append(pair_vector(record["ab"], other["ag"]))
                    y.append(0)
                    break
        if not x:
            return np.zeros((0, 1)), np.zeros(0)
        return np.vstack(x), np.array(y)

    class_counts = Counter(r["klass"] for r in records)
    holdout_classes = [k for k, v in class_counts.items()
                       if v >= 50 and k not in ("Other",)]
    log(f"미지 클래스로 쓸 항원 클래스: {holdout_classes}")

    curve_rows = []
    for fraction in CLUSTER_FRACTIONS:
        aucs = []
        for klass in holdout_classes:
            local_rng = np.random.default_rng(SEED)
            test_records = [r for r in records if r["klass"] == klass]
            train_pool = [r for r in records if r["klass"] != klass]
            train_clusters_all = sorted({r["cluster"] for r in train_pool})
            local_rng.shuffle(train_clusters_all)
            keep = set(train_clusters_all[:max(2, int(len(train_clusters_all) * fraction))])
            train_records = [r for r in train_pool if r["cluster"] in keep]
            if len(train_records) < 60 or len(test_records) < 20:
                continue
            # [고침 2] 처음에는 음성을 pool=records (전체) 에서 뽑았다.
            # 그러자 AUC 가 0.400 -> 0.298 -> 0.249 -> 0.178 로 **거꾸로** 내려갔다.
            # 0.5 아래로 체계적으로 내려가는 것은 '신호가 없다' 가 아니라
            # '자신 있게 틀린다' 는 뜻이고, 그건 누수의 신호다.
            #
            # 원인: 학습 양성에는 미지 클래스 항원이 **절대** 안 들어가는데
            # 학습 음성에는 들어갈 수 있었다. 그래서 모델이
            # "이 항원은 미지 클래스 것 -> 음성" 이라는 규칙을 배웠다.
            # 시험 양성은 전부 미지 클래스 항원이므로 전부 음성으로 찍혔다.
            # 데이터를 늘릴수록 이 규칙이 더 확실해져서 AUC 가 더 내려간 것이다.
            #
            # 고침: 음성을 뽑는 풀을 각자 자기 쪽으로 제한한다.
            # 학습은 학습 기록에서만, 시험은 미지 클래스 안에서 다른 집단으로.
            # 이러면 양성과 음성이 같은 클래스 분포를 갖게 되어 클래스 정체가
            # 단서가 되지 않는다.
            x_train, y_train = make_set(train_records, local_rng,
                                        mode="cluster", pool=train_records)
            x_test, y_test = make_set(test_records, local_rng,
                                      mode="cluster", pool=test_records)
            auc, _ = evaluate(x_train, y_train, x_test, y_test)
            if not math.isnan(auc):
                aucs.append((klass, auc, len(keep), len(train_records)))
        if not aucs:
            continue
        mean_auc = float(np.mean([a for _, a, _, _ in aucs]))
        n_clusters = int(np.mean([c for _, _, c, _ in aucs]))
        n_train = int(np.mean([t for _, _, _, t in aucs]))
        log(f"  학습 집단 {fraction * 100:5.0f}%  (평균 {n_clusters:3d}집단, "
            f"{n_train:4d}쌍)  미지 클래스 평균 AUC = {mean_auc:.3f}   "
            f"[{', '.join(f'{k[:12]} {a:.2f}' for k, a, _, _ in aucs)}]")
        for klass, auc, _, _ in aucs:
            curve_rows.append({"fraction": fraction, "n_clusters": n_clusters,
                               "n_train_pairs": n_train, "holdout_class": klass,
                               "auc": round(auc, 4)})
        curve_rows.append({"fraction": fraction, "n_clusters": n_clusters,
                           "n_train_pairs": n_train, "holdout_class": "평균",
                           "auc": round(mean_auc, 4)})

    with (RESULTS / "trackI_learningcurve_v8.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "fraction", "n_clusters", "n_train_pairs", "holdout_class", "auc"])
        writer.writeheader()
        writer.writerows(curve_rows)

    # ================================================================= 실험 C
    log("")
    log("=" * 70)
    log("실험 C — 기존 0.646 이 진짜인가: 어려운 음성 대조")
    log("=" * 70)
    log("")
    log("음성을 '다른 클래스'(쉬움) 에서 뽑을 때와 '같은 클래스, 다른 집단'(어려움)")
    log("에서 뽑을 때를 비교한다. 후자에서 무너지면 모델은 결합이 아니라")
    log("항원 클래스를 맞히고 있었다는 뜻이다.")
    log("")

    hard_rows = []
    local_rng = np.random.default_rng(SEED)
    all_clusters = sorted({r["cluster"] for r in records})
    local_rng.shuffle(all_clusters)
    cut = int(len(all_clusters) * 0.75)
    tr_cl, te_cl = set(all_clusters[:cut]), set(all_clusters[cut:])
    tr_records = [r for r in records if r["cluster"] in tr_cl]
    te_records = [r for r in records if r["cluster"] in te_cl]

    for label, mode in (("쉬운 음성 (다른 클래스)", "easy"),
                        ("클래스 무관 (다른 집단만)", "cluster"),
                        ("어려운 음성 (같은 클래스, 다른 집단)", "hard")):
        local_rng = np.random.default_rng(SEED)
        x_train, y_train = make_set(tr_records, local_rng, mode=mode, pool=tr_records)
        x_test, y_test = make_set(te_records, local_rng, mode=mode, pool=te_records)
        auc, ap = evaluate(x_train, y_train, x_test, y_test)
        log(f"  {label:36s} AUC {auc:.3f}  AP {ap:.3f}  "
            f"(학습 {len(y_train)} / 시험 {len(y_test)})")
        hard_rows.append({"negatives": label, "auc": round(auc, 4),
                          "ap": round(ap, 4), "n_train": len(y_train),
                          "n_test": len(y_test)})

    with (RESULTS / "trackI_hardneg_v8.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "negatives", "auc", "ap", "n_train", "n_test"])
        writer.writeheader()
        writer.writerows(hard_rows)

    # ================================================================= 실험 D
    log("")
    log("=" * 70)
    log("실험 D ★ 실험 A 를 실제 설계 작업으로 바꿔 보기 — 검색 성능")
    log("=" * 70)
    log("")
    log("AUC 0.73 이 실제로 쓸 만한 숫자인지 확인한다.")
    log("설계자가 하는 일: 표적에 붙는 항체 하나를 알고 있을 때 후보 더미에서")
    log("같은 표적에 붙을 만한 것을 골라내는 것.")
    log("")
    log("설정: 질의 항체 1개 + 후보 100개(진짜 동료 1개 + 방해꾼 99개).")
    log("      모델이 100개를 점수로 정렬했을 때 진짜가 몇 등인가.")
    log("      방해꾼은 다른 항원 집단 + 다른 클래스에서 뽑는다.")
    log("      찍기 기준선: 상위1 = 1%, 상위5 = 5%, 상위10 = 10%, 중앙 등수 = 50등")
    log("")

    CANDIDATES = 100
    RETRIEVAL_CAP = 0.50       # 가장 엄한 누수 통제에서만 돌린다

    local_rng = np.random.default_rng(SEED)
    tr_pos, tr_neg = build_pairs(train_clusters, RETRIEVAL_CAP, local_rng)
    retrieval_rows = []
    if len(tr_pos) < 50:
        log("  학습 양성이 부족해 건너뛴다.")
    else:
        y_train = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
        x_train = pair_blocks(tr_pos + tr_neg, ("sim", "len", "vec"))
        model = gbm()
        model.fit(x_train, y_train)
        log(f"  학습: 양성 {len(tr_pos)} 음성 {len(tr_neg)} "
            f"(CDR3 유사도 {RETRIEVAL_CAP} 미만만)")

        test_members = {c: usable[c] for c in test_clusters}
        distractor_pool = [(c, k) for c, keys in test_members.items() for k in keys]

        ranks = []
        for cluster, keys in test_members.items():
            if len(keys) < 2:
                continue
            for query in keys:
                partners = [
                    k for k in keys
                    if k != query
                    and ab_info[k]["pdb"] != ab_info[query]["pdb"]
                    and kmer_cosine(ab_cdr3_kmer[query],
                                    ab_cdr3_kmer[k]) < RETRIEVAL_CAP]
                if not partners:
                    continue
                partner = partners[local_rng.integers(len(partners))]
                distractors = []
                tries = 0
                while len(distractors) < CANDIDATES - 1 and tries < 4000:
                    tries += 1
                    c, k = distractor_pool[local_rng.integers(len(distractor_pool))]
                    if c == cluster or ab_info[k]["klass"] == ab_info[query]["klass"]:
                        continue
                    distractors.append(k)
                if len(distractors) < CANDIDATES - 1:
                    continue
                candidates = [partner] + distractors
                x = pair_blocks([(query, c) for c in candidates],
                                ("sim", "len", "vec"))
                scores = model.predict_proba(x)[:, 1]
                # 진짜 동료(0번)보다 높은 점수를 받은 방해꾼 수 + 1 = 등수
                rank = int((scores[1:] > scores[0]).sum()) + 1
                ranks.append(rank)

        if not ranks:
            log("  평가할 질의가 없다.")
        else:
            ranks = np.array(ranks)
            top1 = float((ranks <= 1).mean())
            top5 = float((ranks <= 5).mean())
            top10 = float((ranks <= 10).mean())
            median = float(np.median(ranks))
            log(f"  질의 {len(ranks)}개 평가")
            log("")
            log("    지표          모델      찍기     배수")
            log("    " + "-" * 40)
            log(f"    상위 1 적중  {top1 * 100:6.1f}%   1.0%   {top1 / 0.01:5.1f}배")
            log(f"    상위 5 적중  {top5 * 100:6.1f}%   5.0%   {top5 / 0.05:5.1f}배")
            log(f"    상위10 적중  {top10 * 100:6.1f}%  10.0%   {top10 / 0.10:5.1f}배")
            log(f"    중앙 등수    {median:6.1f}등   50.0등  "
                f"{50.0 / max(median, 0.5):5.1f}배 앞")
            retrieval_rows = [
                {"metric": "top1", "model": round(top1, 4), "chance": 0.01},
                {"metric": "top5", "model": round(top5, 4), "chance": 0.05},
                {"metric": "top10", "model": round(top10, 4), "chance": 0.10},
                {"metric": "median_rank", "model": round(median, 2), "chance": 50.0},
                {"metric": "n_queries", "model": len(ranks), "chance": 0},
            ]
            with (RESULTS / "trackI_retrieval_v8.csv").open(
                    "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle,
                                        fieldnames=["metric", "model", "chance"])
                writer.writeheader()
                writer.writerows(retrieval_rows)

            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.hist(ranks, bins=np.arange(1, CANDIDATES + 2, 2),
                    color="#4C72B0", alpha=0.85)
            ax.axhline(len(ranks) * 2 / CANDIDATES, color="#C44E52", ls="--",
                       lw=1.5, label="uniform (chance)")
            ax.set_xlabel(f"Rank of the true co-binder among {CANDIDATES} candidates")
            ax.set_ylabel("Number of queries")
            ax.set_title("Task D: retrieval of antibodies against the same target "
                         f"(n={len(ranks)} queries)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(RESULTS / "trackI_fig3_retrieval_v8.png", dpi=150)
            plt.close(fig)

    # ================================================================= 실험 E
    log("")
    log("=" * 70)
    log("실험 E ★ 0.73 은 어디서 오는가 — 부위별 제거 실험")
    log("=" * 70)
    log("")
    log("이게 꼭 필요한 이유: H2 에서 똑같은 함정에 걸렸다.")
    log("Framework 만으로 항원 분류가 0.269 나왔는데, 계통을 통제하니 0.104 로 무너졌다.")
    log("모델이 '결합' 이 아니라 '어느 생식세포계열에서 나온 항체인가' 를 외운 것이었다.")
    log("")
    log("실험 A 의 특징에는 **VH 전체** 언어모델 임베딩이 들어 있다. 거기에는")
    log("Framework 가 그대로 담겨 있으므로 같은 함정이 가능하다.")
    log("CDR3 만 / CDR1·2 만 / 언어모델만 으로 나눠 무엇이 신호를 만드는지 본다.")
    log("")

    ablation_rows = []
    local_rng = np.random.default_rng(SEED)
    tr_pos, tr_neg = build_pairs(train_clusters, 0.50, local_rng)
    te_pos, te_neg = build_pairs(test_clusters, 0.50, local_rng)
    if len(tr_pos) < 50 or len(te_pos) < 50:
        log("  양성 쌍이 부족해 건너뛴다.")
    else:
        y_train = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
        y_test = np.r_[np.ones(len(te_pos)), np.zeros(len(te_neg))]
        log(f"  (CDR3 유사도 0.50 미만, 학습 양성 {len(tr_pos)} / 시험 양성 {len(te_pos)})")
        log("")
        configs_e = [
            ("CDR3 만 (물리화학+조성)", ["cdr3"]),
            ("CDR1·CDR2 만", ["cdr12"]),
            ("언어모델 임베딩만 (VH 전체)", ["lm"]),
            ("CDR 전부 (임베딩 제외)", ["cdr3", "cdr12"]),
            ("전부", ["cdr3", "cdr12", "lm"]),
        ]
        for label, blocks in configs_e:
            x_train = pair_blocks(tr_pos + tr_neg, ("vec",), keep_blocks=blocks)
            x_test = pair_blocks(te_pos + te_neg, ("vec",), keep_blocks=blocks)
            auc, ap = evaluate(x_train, y_train, x_test, y_test)
            log(f"    {label:28s} AUC {auc:.3f}  AP {ap:.3f}  "
                f"({x_train.shape[1]}차원)")
            ablation_rows.append({"config": label, "n_features": x_train.shape[1],
                                  "auc": round(auc, 4), "ap": round(ap, 4)})

        with (RESULTS / "trackI_ablation_v8.csv").open(
                "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "config", "n_features", "auc", "ap"])
            writer.writeheader()
            writer.writerows(ablation_rows)

        lm_only = next((r["auc"] for r in ablation_rows
                        if r["config"].startswith("언어모델")), float("nan"))
        cdr_only = next((r["auc"] for r in ablation_rows
                         if r["config"].startswith("CDR 전부")), float("nan"))
        log("")
        if not math.isnan(lm_only) and not math.isnan(cdr_only):
            if lm_only > cdr_only + 0.05:
                log("    → 신호의 대부분이 **VH 전체 임베딩**에서 온다.")
                log("      Framework 가 들어 있으므로 H2 와 같은 계통 암기일 수 있다.")
                log("      '같은 표적' 이 아니라 '같은 계통' 을 맞히는 것일 가능성을")
                log("      배제할 수 없다. 미해결로 남긴다.")
            elif cdr_only > lm_only + 0.05:
                log("    → 신호의 대부분이 **CDR** 에서 온다.")
                log("      CDR 은 항원과 닿는 부위이므로 표적 특이성으로 해석할 근거가 있다.")
            else:
                log("    → CDR 만으로도, 임베딩만으로도 비슷한 수준이 나온다.")
                log("      두 특징이 같은 정보를 공유한다는 뜻이다 (임베딩에 CDR 이 포함돼 있다).")
                log("      이 실험만으로는 계통 암기를 배제할 수 없다. 미해결로 남긴다.")

    # ================================================================= 실험 F
    log("")
    log("=" * 70)
    log("실험 F ★ 계통 암기인가 — Framework 유사도까지 통제")
    log("=" * 70)
    log("")
    log("실험 E 가 '임베딩이 신호의 대부분' 이라고 했으므로 그냥 넘어갈 수 없다.")
    log("결정적 시험: **Framework 가 서로 안 닮은 양성 쌍만** 남기고 다시 돌린다.")
    log("두 항체가 같은 표적에 붙으면서 뼈대(= 생식세포계열)는 다르다면,")
    log("모델이 맞히는 것은 계통이 아니다.")
    log("")

    # 항체마다 Framework 서열을 만든다 (VH 에서 CDR 세 토막을 뺀 것)
    ab_fr_kmer = {}
    for row in rows:
        key = row["heavy_entity"]
        if key in ab_fr_kmer:
            continue
        framework = row["vh_seq"]
        for cdr in (row["cdr1"], row["cdr2"], row["cdr3"]):
            if cdr:
                framework = framework.replace(cdr, "", 1)
        ab_fr_kmer[key] = kmer_counts(framework, 4)

    # 무작위 쌍의 Framework 유사도 분포를 재서 기준선을 잡는다
    sample_keys = list(ab_fr_kmer)
    local_rng = np.random.default_rng(SEED)
    baseline = []
    for _ in range(4000):
        a = sample_keys[local_rng.integers(len(sample_keys))]
        b = sample_keys[local_rng.integers(len(sample_keys))]
        if a != b:
            baseline.append(kmer_cosine(ab_fr_kmer[a], ab_fr_kmer[b]))
    fr_median = float(np.median(baseline))
    log(f"  무작위 두 항체의 Framework 4-mer 유사도: 중앙값 {fr_median:.3f}  "
        f"(25% {np.percentile(baseline, 25):.3f} / 75% {np.percentile(baseline, 75):.3f})")
    log(f"  -> 양성 쌍 중 Framework 유사도가 {fr_median:.3f} **미만**인 것만 쓴다.")
    log("     즉 무작위 쌍보다도 뼈대가 안 닮은 항체끼리만 양성으로 인정한다.")
    log("")

    def build_pairs_fr(cluster_set, cdr3_cap, fr_cap, local_rng):
        positives, negatives = [], []
        members = {c: usable[c] for c in cluster_set}
        for cluster, keys in members.items():
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a, b = keys[i], keys[j]
                    if ab_info[a]["pdb"] == ab_info[b]["pdb"]:
                        continue
                    if kmer_cosine(ab_cdr3_kmer[a], ab_cdr3_kmer[b]) >= cdr3_cap:
                        continue
                    if kmer_cosine(ab_fr_kmer[a], ab_fr_kmer[b]) >= fr_cap:
                        continue
                    positives.append((a, b))
        local_rng.shuffle(positives)
        positives = positives[:MAX_POSITIVES]
        pool = [(c, k) for c, keys in members.items() for k in keys]
        target = len(positives) * NEGATIVES_PER_POSITIVE
        tries = 0
        while len(negatives) < target and tries < target * 80:
            tries += 1
            (ca, a) = pool[local_rng.integers(len(pool))]
            (cb, b) = pool[local_rng.integers(len(pool))]
            if ca == cb or ab_info[a]["klass"] == ab_info[b]["klass"]:
                continue
            # [고침 3] 처음에는 양성에만 Framework 상한을 걸었다.
            # 그러자 AUC 가 0.730 -> 0.793 으로 **올라갔다.**
            # 통제를 더 세게 걸었는데 성능이 오르는 것은 말이 안 된다 -> 새 누수다.
            # 원인: 양성은 FR 유사도 < 0.167 로 걸렀는데 음성은 무작위(중앙값 0.167).
            # 그래서 '뼈대가 안 닮았다' 자체가 양성의 표지가 됐다.
            # VH 전체 임베딩의 |va-vb| 에 Framework 차이가 담겨 있으므로
            # 모델이 그 표지를 읽을 수 있다 (내가 특징으로 넣지 않았어도).
            # 고침: 음성에도 같은 상한을 건다. 그러면 양쪽 FR 분포가 같아져
            # Framework 유사도는 아무 정보도 주지 않는다.
            if kmer_cosine(ab_fr_kmer[a], ab_fr_kmer[b]) >= fr_cap:
                continue
            negatives.append((a, b))
        return positives, negatives

    germline_rows = []
    local_rng = np.random.default_rng(SEED)
    tr_pos, tr_neg = build_pairs_fr(train_clusters, 0.50, fr_median, local_rng)
    te_pos, te_neg = build_pairs_fr(test_clusters, 0.50, fr_median, local_rng)
    log(f"  남은 양성 쌍: 학습 {len(tr_pos)} / 시험 {len(te_pos)}")
    if len(tr_pos) < 50 or len(te_pos) < 50:
        log("  양성 쌍이 너무 적다. 이 통제로는 시험할 수 없다 — 그대로 기록한다.")
    else:
        y_train = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
        y_test = np.r_[np.ones(len(te_pos)), np.zeros(len(te_neg))]
        log("")
        for label, blocks in (("CDR 전부 (임베딩 제외)", ["cdr3", "cdr12"]),
                              ("언어모델 임베딩만", ["lm"]),
                              ("전부", ["cdr3", "cdr12", "lm"])):
            x_train = pair_blocks(tr_pos + tr_neg, ("vec",), keep_blocks=blocks)
            x_test = pair_blocks(te_pos + te_neg, ("vec",), keep_blocks=blocks)
            auc, ap = evaluate(x_train, y_train, x_test, y_test)
            log(f"    {label:28s} AUC {auc:.3f}  AP {ap:.3f}")
            germline_rows.append({"config": label, "auc": round(auc, 4),
                                  "ap": round(ap, 4), "n_test_pos": len(te_pos)})

        controls = []
        x_train = pair_blocks(tr_pos + tr_neg, ("vec",),
                              keep_blocks=["cdr3", "cdr12", "lm"])
        x_test = pair_blocks(te_pos + te_neg, ("vec",),
                             keep_blocks=["cdr3", "cdr12", "lm"])
        for repeat in range(5):
            shuffled = y_train.copy()
            np.random.default_rng(SEED + repeat).shuffle(shuffled)
            auc, _ = evaluate(x_train, shuffled, x_test, y_test, seed=SEED + repeat)
            if not math.isnan(auc):
                controls.append(auc)
        if controls:
            log(f"    {'대조: 라벨 섞음 (5회)':28s} AUC "
                f"{np.mean(controls):.3f} ± {np.std(controls):.3f}")
            germline_rows.append({"config": "대조: 라벨 섞음 (5회)",
                                  "auc": round(float(np.mean(controls)), 4),
                                  "ap": round(float(np.std(controls)), 4),
                                  "n_test_pos": len(te_pos)})

        best = max(r["auc"] for r in germline_rows
                   if not r["config"].startswith("대조"))
        log("")
        if best > 0.65:
            log(f"    → Framework 가 안 닮은 쌍만 남겨도 AUC {best:.3f} 가 유지된다.")
            log("      **계통 암기로는 설명되지 않는다.** H2 때와 결과가 다르다 —")
            log("      거기서는 통제를 걸자 0.269 -> 0.104 로 무너졌다.")
        elif best > 0.57:
            log(f"    → AUC {best:.3f} 로 내려갔지만 찍기보다는 분명히 높다.")
            log("      신호의 일부는 계통이고 일부는 계통이 아니다. 둘을 분리하지 못했다.")
        else:
            log(f"    → AUC {best:.3f}. 통제를 걸자 무너졌다.")
            log("      실험 A 의 0.73 은 상당 부분 **계통 암기**였다. H2 와 같은 함정이다.")

    if germline_rows:
        with (RESULTS / "trackI_germline_v8.csv").open(
                "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "config", "auc", "ap", "n_test_pos"])
            writer.writeheader()
            writer.writerows(germline_rows)

    # ================================================================= 그림
    if sametarget_rows:
        caps = sorted({r["similarity_cap"] for r in sametarget_rows})
        fig, ax = plt.subplots(figsize=(9, 5))
        # 그림 범례는 영문으로 쓴다 (matplotlib 기본 폰트에 한글이 없다)
        legend_en = {
            "① CDR3 유사도 하나만": "CDR3 similarity only",
            "② CDR3 길이만": "CDR3 length only",
            "③ 특집 백트만 (유사도 없이)": "feature vectors only",
            "④ 전부": "all features",
        }
        for label, _ in configs_a:
            xs, ys = [], []
            for cap in caps:
                hit = [r for r in sametarget_rows
                       if r["similarity_cap"] == cap and r["config"] == label]
                if hit and not math.isnan(hit[0]["auc"]):
                    xs.append(cap if cap <= 1.0 else 1.0)
                    ys.append(hit[0]["auc"])
            if xs:
                ax.plot(xs, ys, marker="o",
                        label=legend_en.get(label, label))
        ax.axhline(0.5, color="#888", ls="--", lw=1, label="chance")
        ax.set_xlabel("CDR3 similarity cap (lower = stricter leakage control)")
        ax.set_ylabel("AUC on unseen antigen clusters")
        ax.set_title("Task A: do two antibodies bind the same target?")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / "trackI_fig1_sametarget_v8.png", dpi=150)
        plt.close(fig)

    means = [r for r in curve_rows if r["holdout_class"] == "평균"]
    if means:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot([r["n_clusters"] for r in means], [r["auc"] for r in means],
                marker="o", color="#C44E52")
        ax.axhline(0.5, color="#888", ls="--", lw=1, label="chance")
        ax.set_xlabel("Number of distinct antigen clusters in training")
        ax.set_ylabel("AUC on a held-out antigen class")
        ax.set_title("Experiment B: is the wall a data problem?")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "trackI_fig2_learningcurve_v8.png", dpi=150)
        plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackI_report_v8.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
