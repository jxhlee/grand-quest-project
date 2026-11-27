"""
14단계 (v9) — '같은 표적 판별' 모델 개선

13단계에서 얻은 것
--------------------
"두 항체가 같은 표적에 붙는가?" 라는 과제로 바꾸자 AUC 0.73 이 나왔고,
Framework 유사도를 양쪽 대칭으로 통제해도 0.708 이 유지됐다 (계통 암기 아님).
다만 실험 E 에서 신호의 대부분이 **VH 전체** 임베딩에서 왔다.
VH 전체에는 Framework 가 그대로 들어 있다 — 통제는 통과했지만 **쓸 이유가 없는 정보**다.

이번에 바꾸는 것
-----------------
① ★ 임베딩을 **CDR 자리에서만** 평균한다 (Framework 제외).
   근거: 트랙 B2 에서 실제 접촉 잔기의 92.4% 가 CDR 안이었다.
   항원과 닿는 자리만 비교하는 것이 과제의 뜻에 맞다.
   비교용으로 'Framework 자리에서만' 평균한 것도 함께 돌린다
   -> 이것이 높게 나오면 계통 암기의 직접 증거가 된다.

② 경쇄(VL)를 넣는다.
   근거: 트랙 B2 에서 파라토프의 32% 가 경쇄였다. 13단계는 중쇄만 썼다.

③ 쌍 특징을 늘린다. |a-b| 와 (a+b)/2 에 블록별 코사인 유사도와
   내적을 **스칼라로** 더한다 (차원을 안 늘리려고 전체 곱은 쓰지 않는다).

④ 음성을 양성당 3개로 늘린다 (AP 가 안정된다).

평가 규칙 (13단계와 바꾸지 않는다)
-----------------------------------
- 항원 집단으로 분할. 시험 집단은 학습에 전혀 안 나온다.
- 같은 PDB 쌍 제외.
- CDR3 4-mer 유사도 < 0.50 인 양성만 (가장 엄한 통제).
- Framework 4-mer 유사도 < 무작위 중앙값. **양성과 음성 모두에** 건다
  (13단계에서 양성에만 걸어 AUC 가 거꾸로 오른 누수를 겪었다).
- **항원 집단 분할을 3번 다르게 해서 평균 ± 표준편차로 보고한다.**
  13단계는 한 번만 돌렸는데, 라벨 섞기 대조의 퍼짐이 ±0.03 이었다.
  그 정도 퍼짐이 있으면 한 번 측정으로 +0.02 개선을 주장할 수 없다.
- 라벨 섞기 대조를 설정마다 돌린다.

입력:
  data/processed/pairs_v4.csv
  data/processed/antibody_dataset_v1.csv   (경쇄 서열)
  results/v6_antibody_lm.joblib

출력 (results/):
  trackJ_sametarget_v9.csv
  trackJ_retrieval_v9.csv
  trackJ_fig1_configs_v9.png
  trackJ_report_v9.txt

실행:
  python scripts/stage14_sametarget_v9.py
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
RAW = PROJECT_ROOT / "data" / "processed" / "antibody_dataset_v1.csv"
AB_LM = PROJECT_ROOT / "results" / "v6_antibody_lm.joblib"
RESULTS = PROJECT_ROOT / "results"

# 명령줄에서 바꿀 수 있게 둔다 (진단용):
#   python scripts/stage14_sametarget_v9.py --seed 20261125 --splits 1
SEED = 20261127
SPLITS = 3                     # 항원 집단 분할을 몇 번 다르게 할지
TAG = ""                       # 출력 파일명 뒤에 붙일 꼬리말
for _i, _a in enumerate(sys.argv):
    if _a == "--seed" and _i + 1 < len(sys.argv):
        SEED = int(sys.argv[_i + 1])
    if _a == "--splits" and _i + 1 < len(sys.argv):
        SPLITS = int(sys.argv[_i + 1])
    if _a == "--tag" and _i + 1 < len(sys.argv):
        TAG = sys.argv[_i + 1]
GBM_ITERS = 160
MAX_POSITIVES = 4000
CDR3_CAP = 0.50                # 가장 엄한 누수 통제
TEST_FRACTION = 0.30
MIN_CLUSTER_SIZE = 4
CONTROL_REPEATS = 3

AA20 = "ACDEFGHIKLMNPQRSTVWY"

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


# ===================================================================== 도구

class LoadedLM:
    def __init__(self, path):
        import joblib
        bundle = joblib.load(path)
        self.weights = bundle["weights"]
        self.biases = bundle["biases"]
        self.dimension = self.weights[-2].shape[1]

    def positions(self, sequence):
        """서열 -> (위치별 은닉 벡터, 그 위치들의 서열 인덱스)."""
        codes, _, index = windows_of(sequence, WINDOW)
        if codes is None:
            return None, None
        activation = onehot(codes)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
        return activation, index

    def pooled(self, sequence, wanted=None, limit=None):
        """
        wanted 가 None 이면 전체 평균.
        wanted 가 인덱스 집합이면 **그 자리들만** 평균한다 (CDR 전용 임베딩).
        """
        if limit is not None:
            sequence = sequence[:limit]
        hidden, index = self.positions(sequence)
        if hidden is None:
            return np.zeros(self.dimension, dtype=np.float32)
        if wanted is None:
            return hidden.mean(axis=0).astype(np.float32)
        keep = [i for i, position in enumerate(index) if position in wanted]
        if not keep:
            return np.zeros(self.dimension, dtype=np.float32)
        return hidden[keep].mean(axis=0).astype(np.float32)


def physchem(sequence):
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
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return float(sum(v * large.get(key, 0.0) for key, v in small.items()))


def cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(a @ b / (na * nb))


def gbm(seed):
    return HistGradientBoostingClassifier(
        max_iter=GBM_ITERS, learning_rate=0.09, max_depth=6,
        l2_regularization=1.0, random_state=seed)


def evaluate(x_train, y_train, x_test, y_test, seed):
    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        return float("nan"), float("nan")
    model = gbm(seed)
    model.fit(x_train, y_train)
    score = model.predict_proba(x_test)[:, 1]
    return (float(roc_auc_score(y_test, score)),
            float(average_precision_score(y_test, score)))


# ===================================================================== 본체

def main():
    for path in (PAIRS, RAW, AB_LM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    RESULTS.mkdir(exist_ok=True)

    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("14단계 (v9) — '같은 표적 판별' 모델 개선")
    log("=" * 70)

    with PAIRS.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["vh_seq"] and r["cdr3"]]
    with RAW.open(encoding="utf-8", newline="") as handle:
        light_of = {r["heavy_entity"]: (r.get("light_seq") or "").upper()
                    for r in csv.DictReader(handle)}

    log(f"쌍 데이터 {len(rows)}개")
    lm = LoadedLM(AB_LM)
    log(f"언어 모델 임베딩 {lm.dimension}차원")

    # ---------------------------------------------- 항체별 특징
    log("")
    log("항체 특징 계산 중 (CDR 전용 임베딩 / Framework 전용 임베딩 / 경쇄)...")
    feats, info, cdr3_kmer, fr_kmer = {}, {}, {}, {}
    no_light = 0
    cdr_found = Counter()

    for row in rows:
        key = row["heavy_entity"]
        if key in feats:
            continue
        vh = row["vh_seq"].upper()
        cdr1, cdr2, cdr3 = (row["cdr1"] or ""), (row["cdr2"] or ""), row["cdr3"]

        # CDR 자리의 서열 인덱스를 모은다 (pairs_v4 가 CDR 문자열을 갖고 있다)
        cdr_positions = set()
        for cdr in (cdr1, cdr2, cdr3):
            if not cdr:
                continue
            at = vh.find(cdr)
            if at < 0:
                continue
            cdr_found[cdr is cdr3] += 1
            cdr_positions.update(range(at, at + len(cdr)))
        fr_positions = set(range(len(vh))) - cdr_positions

        light = light_of.get(key, "")
        if not light:
            no_light += 1

        feats[key] = {
            "cdrfeat": np.concatenate([
                physchem(cdr3), physchem(cdr1), physchem(cdr2),
                composition(cdr3),
            ]).astype(np.float32),
            "lm_all": lm.pooled(vh),
            "lm_cdr": lm.pooled(vh, wanted=cdr_positions) if cdr_positions
                      else lm.pooled(vh),
            "lm_fr": lm.pooled(vh, wanted=fr_positions) if fr_positions
                     else np.zeros(lm.dimension, dtype=np.float32),
            "vl": (lm.pooled(light, limit=250) if light
                   else np.zeros(lm.dimension, dtype=np.float32)),
        }
        # Framework 서열 (계통 통제용)
        framework = vh
        for cdr in (cdr1, cdr2, cdr3):
            if cdr:
                framework = framework.replace(cdr, "", 1)
        fr_kmer[key] = kmer_counts(framework, 4)
        cdr3_kmer[key] = kmer_counts(cdr3, 3)
        info[key] = {"cluster": row["antigen_cluster"],
                     "klass": row["antigen_class"],
                     "pdb": row["pdb_id"],
                     "cdr3_len": len(cdr3)}

    log(f"  고유 항체 {len(feats)}개  (경쇄 없는 항체 {no_light}개)")

    # Framework 유사도 기준선
    keys = list(fr_kmer)
    rng = np.random.default_rng(SEED)
    baseline = [kmer_cosine(fr_kmer[keys[rng.integers(len(keys))]],
                            fr_kmer[keys[rng.integers(len(keys))]])
                for _ in range(4000)]
    FR_CAP = float(np.median(baseline))
    log(f"  무작위 쌍 Framework 유사도 중앙값 = {FR_CAP:.3f}  "
        f"-> 양성·음성 **모두** 이 값 미만만 쓴다")

    by_cluster = defaultdict(list)
    for key, meta in info.items():
        by_cluster[meta["cluster"]].append(key)
    usable = {c: v for c, v in by_cluster.items() if len(v) >= MIN_CLUSTER_SIZE}
    log(f"  항체 {MIN_CLUSTER_SIZE}개 이상인 항원 집단 {len(usable)}개")

    # ---------------------------------------------- 쌍 만들기
    def build(cluster_set, local_rng, negatives_per_positive):
        positives, negatives = [], []
        members = {c: usable[c] for c in cluster_set}
        for cluster, members_of in members.items():
            for i in range(len(members_of)):
                for j in range(i + 1, len(members_of)):
                    a, b = members_of[i], members_of[j]
                    if info[a]["pdb"] == info[b]["pdb"]:
                        continue
                    if kmer_cosine(cdr3_kmer[a], cdr3_kmer[b]) >= CDR3_CAP:
                        continue
                    if kmer_cosine(fr_kmer[a], fr_kmer[b]) >= FR_CAP:
                        continue
                    positives.append((a, b))
        local_rng.shuffle(positives)
        positives = positives[:MAX_POSITIVES]

        pool = [(c, k) for c, m in members.items() for k in m]
        target = len(positives) * negatives_per_positive
        tries = 0
        while len(negatives) < target and tries < target * 120:
            tries += 1
            ca, a = pool[local_rng.integers(len(pool))]
            cb, b = pool[local_rng.integers(len(pool))]
            if ca == cb or info[a]["klass"] == info[b]["klass"]:
                continue
            # 양성과 같은 Framework 조건을 음성에도 건다
            if kmer_cosine(fr_kmer[a], fr_kmer[b]) >= FR_CAP:
                continue
            negatives.append((a, b))
        return positives, negatives

    def pair_matrix(pairs, blocks, rich):
        """순서를 바꿔도 같은 값이 나오는 대칭 특징."""
        out = []
        for a, b in pairs:
            fa, fb = feats[a], feats[b]
            parts = []
            for name in blocks:
                va, vb = fa[name], fb[name]
                parts.append(np.abs(va - vb))
                parts.append((va + vb) * 0.5)
                if rich:
                    # 차원을 안 늘리려고 스칼라 요약만 더한다
                    parts.append(np.array([cosine(va, vb),
                                           float(va @ vb) / (len(va) or 1)],
                                          dtype=np.float32))
            if rich:
                parts.append(np.array([
                    kmer_cosine(cdr3_kmer[a], cdr3_kmer[b]),
                    kmer_cosine(fr_kmer[a], fr_kmer[b]),
                    abs(info[a]["cdr3_len"] - info[b]["cdr3_len"]),
                    info[a]["cdr3_len"] + info[b]["cdr3_len"],
                ], dtype=np.float32))
            out.append(np.concatenate(parts))
        return np.vstack(out)

    # ---------------------------------------------- 설정 목록
    configs = [
        ("① 13단계 재현 (CDR특징 + VH전체 임베딩)",
         ["cdrfeat", "lm_all"], False, 1),
        ("② 임베딩을 CDR 자리만으로 교체",
         ["cdrfeat", "lm_cdr"], False, 1),
        ("③ ② + 경쇄(VL)",
         ["cdrfeat", "lm_cdr", "vl"], False, 1),
        ("④ ③ + 쌍 특징 보강",
         ["cdrfeat", "lm_cdr", "vl"], True, 1),
        ("⑤ ④ + 음성 3배",
         ["cdrfeat", "lm_cdr", "vl"], True, 3),
        ("대조 A: Framework 임베딩만 (계통 암기 직접 측정)",
         ["lm_fr"], False, 1),
        ("대조 B: CDR 특징만 (임베딩 없이)",
         ["cdrfeat"], False, 1),
    ]

    log("")
    log("=" * 70)
    log(f"설정 비교 — 항원 집단 분할 {SPLITS}회, 평균 ± 표준편차")
    log("=" * 70)
    log("")
    log("모든 설정에 같은 통제가 걸려 있다:")
    log(f"  같은 PDB 제외 / CDR3 유사도 < {CDR3_CAP} / "
        f"Framework 유사도 < {FR_CAP:.3f} (양성·음성 모두)")
    log("  항원 집단 분할 — 시험 집단은 학습에 전혀 안 나온다")
    log("")

    clusters_all = sorted(usable)
    results = defaultdict(list)
    controls = defaultdict(list)
    sizes = {}

    for split in range(SPLITS):
        split_rng = np.random.default_rng(SEED + split * 97)
        order = list(clusters_all)
        split_rng.shuffle(order)
        n_test = max(2, int(len(order) * TEST_FRACTION))
        test_clusters = set(order[:n_test])
        train_clusters = set(order[n_test:])

        cache = {}
        for label, blocks, rich, neg in configs:
            if neg not in cache:
                build_rng = np.random.default_rng(SEED + split * 97)
                cache[neg] = (build(train_clusters, build_rng, neg),
                              build(test_clusters, build_rng, neg))
            (tr_pos, tr_neg), (te_pos, te_neg) = cache[neg]
            if min(len(tr_pos), len(te_pos)) < 50:
                continue
            sizes[neg] = (len(tr_pos), len(tr_neg), len(te_pos), len(te_neg))

            y_train = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
            y_test = np.r_[np.ones(len(te_pos)), np.zeros(len(te_neg))]
            x_train = pair_matrix(tr_pos + tr_neg, blocks, rich)
            x_test = pair_matrix(te_pos + te_neg, blocks, rich)

            auc, ap = evaluate(x_train, y_train, x_test, y_test, SEED + split)
            if not math.isnan(auc):
                results[label].append((auc, ap, x_train.shape[1]))

            if label.startswith("⑤"):
                for repeat in range(CONTROL_REPEATS):
                    shuffled = y_train.copy()
                    np.random.default_rng(SEED + repeat).shuffle(shuffled)
                    c_auc, _ = evaluate(x_train, shuffled, x_test, y_test,
                                        SEED + repeat)
                    if not math.isnan(c_auc):
                        controls["⑤"].append(c_auc)
        log(f"  분할 {split + 1}/{SPLITS} 완료")

    log("")
    for neg, (a, b, c, d) in sorted(sizes.items()):
        log(f"  음성 {neg}배 설정: 학습 양성 {a} 음성 {b} / 시험 양성 {c} 음성 {d}")
    log("")
    log("  설정                                        AUC              AP          차원")
    log("  " + "-" * 76)

    table_rows = []
    baseline_auc = None
    for label, _, _, _ in configs:
        values = results.get(label, [])
        if not values:
            continue
        aucs = np.array([v[0] for v in values])
        aps = np.array([v[1] for v in values])
        dim = values[0][2]
        if baseline_auc is None:
            baseline_auc = aucs.mean()
        delta = aucs.mean() - baseline_auc
        log(f"  {label:42s} {aucs.mean():.3f} ± {aucs.std():.3f}   "
            f"{aps.mean():.3f} ± {aps.std():.3f}   {dim:5d}"
            f"{'' if abs(delta) < 1e-9 else f'   {delta:+.3f}'}")
        table_rows.append({
            "config": label, "auc_mean": round(float(aucs.mean()), 4),
            "auc_sd": round(float(aucs.std()), 4),
            "ap_mean": round(float(aps.mean()), 4),
            "ap_sd": round(float(aps.std()), 4),
            "n_features": dim, "n_splits": len(values),
            "delta_vs_baseline": round(float(delta), 4)})

    if controls.get("⑤"):
        values = np.array(controls["⑤"])
        log(f"  {'대조 C: ⑤ 에서 라벨 섞음':42s} {values.mean():.3f} ± "
            f"{values.std():.3f}")
        table_rows.append({
            "config": "대조 C: 라벨 섞음", "auc_mean": round(float(values.mean()), 4),
            "auc_sd": round(float(values.std()), 4), "ap_mean": "", "ap_sd": "",
            "n_features": "", "n_splits": len(values), "delta_vs_baseline": ""})

    with (RESULTS / f"trackJ_sametarget_v9{TAG}.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc_mean", "auc_sd", "ap_mean", "ap_sd",
            "n_features", "n_splits", "delta_vs_baseline"])
        writer.writeheader()
        writer.writerows(table_rows)

    # ---------------------------------------------- 해석
    log("")
    log("해석")
    log("")

    def get(prefix):
        for row in table_rows:
            if row["config"].startswith(prefix):
                return row
        return None

    first, best_cfg = get("①"), get("⑤")
    fr_only, cdr_only = get("대조 A"), get("대조 B")
    shuffle = get("대조 C")

    # [고침] 처음에는 Framework 단독 AUC 를 **절댓값 0.58** 과 비교해 판정했다.
    # 그건 틀린 기준이다. 물어야 할 것은 "Framework 만으로 잘 맞히나" 가 아니라
    # "Framework 만으로도 **전체 모델만큼** 맞히나" 다.
    # 전체가 0.57, Framework 단독이 0.56 이면 Framework 단독이 '낮아서' 안심할 게 아니라
    # 전체 모델이 Framework 밖의 정보를 거의 못 쓰고 있다는 뜻이다.
    # 분할 간 표준편차와 라벨 섞기 대조를 함께 봐야 판정할 수 있다.
    best_now = best_cfg or first
    if best_now and shuffle:
        margin = best_now["auc_mean"] - shuffle["auc_mean"]
        spread = best_now["auc_sd"]
        log(f"  전체 모델 {best_now['auc_mean']:.3f} ± {spread:.3f}  vs  "
            f"라벨 섞음 {shuffle['auc_mean']:.3f} ± {shuffle['auc_sd']:.3f}")
        log(f"    차이 {margin:+.3f}, 분할 간 표준편차 {spread:.3f}")
        if margin < spread:
            log("    -> 차이가 분할 간 흔들림보다 작다.")
            log("       **분할을 다르게 뽑으면 신호가 사라진다. 신뢰할 수 없는 결과다.**")
        elif margin < 2 * spread:
            log("    -> 찍기보다는 높지만 분할 간 흔들림의 2배 안이다. 약한 신호다.")
        else:
            log("    -> 흔들림의 2배를 넘는다. 신호가 있다고 말할 수 있다.")
    if fr_only and best_now:
        log("")
        log(f"  대조 A (Framework 임베딩만) = {fr_only['auc_mean']:.3f} ± "
            f"{fr_only['auc_sd']:.3f}")
        gap = best_now["auc_mean"] - fr_only["auc_mean"]
        log(f"    전체 모델과의 차이 = {gap:+.3f}  "
            f"(분할 간 표준편차 {fr_only['auc_sd']:.3f})")
        if abs(gap) < fr_only["auc_sd"]:
            log("    -> **Framework 만으로 전체 모델과 같은 성적이 난다.**")
            log("       즉 전체 모델이 쓰고 있는 것은 사실상 계통 정보다.")
            log("       CDR3·Framework 4-mer 유사도 상한으로는 언어모델 임베딩 안의")
            log("       계통 정보가 지워지지 않는다. H2 와 같은 함정이다.")
        else:
            log("    -> 전체 모델이 Framework 밖의 정보를 쓰고 있다.")
    if cdr_only:
        log(f"  대조 B (CDR 특징만, 임베딩 없이) = {cdr_only['auc_mean']:.3f} ± "
            f"{cdr_only['auc_sd']:.3f}")
        log("    CDR 만으로 얻는 몫이 이것이다 (표적 특이성으로 해석할 수 있는 부분).")
    log("")
    if first and best_cfg:
        gain = best_cfg["auc_mean"] - first["auc_mean"]
        spread = max(first["auc_sd"], best_cfg["auc_sd"])
        log(f"  ① -> ⑤ 변화 = {gain:+.3f}  (분할 간 표준편차 {spread:.3f})")
        if gain > 2 * spread:
            log("    -> 분할 간 흔들림보다 크다. **개선이라고 말할 수 있다.**")
        elif gain > 0:
            log("    -> 올랐지만 분할 간 흔들림(±" f"{spread:.3f}) 안에 들어온다.")
            log("       **개선이라고 단정할 수 없다.** 그대로 기록한다.")
        else:
            log("    -> 내려갔다. 내가 설계한 개선이 실제로는 도움이 안 됐다.")
            log("       그대로 기록한다 (8단계·v7 에서도 같은 일이 있었다).")

    # ---------------------------------------------- 그림
    plot_rows = [r for r in table_rows if not r["config"].startswith("대조 C")]
    if plot_rows:
        fig, ax = plt.subplots(figsize=(10, 5))
        labels_en = ["(1) v8 baseline", "(2) CDR-only embedding",
                     "(3) + light chain", "(4) + richer pair feats",
                     "(5) + 3x negatives", "ctrl A: framework only",
                     "ctrl B: CDR feats only"]
        names = labels_en[:len(plot_rows)]
        means = [r["auc_mean"] for r in plot_rows]
        sds = [r["auc_sd"] for r in plot_rows]
        colors = ["#4C72B0"] * min(5, len(plot_rows)) + \
                 ["#C44E52"] * max(0, len(plot_rows) - 5)
        ax.bar(range(len(means)), means, yerr=sds, capsize=4,
               color=colors[:len(means)])
        ax.axhline(0.5, color="#888", ls="--", lw=1, label="chance")
        if shuffle:
            ax.axhline(shuffle["auc_mean"], color="#999", ls=":", lw=1.2,
                       label="shuffled-label control")
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("AUC on unseen antigen clusters")
        ax.set_ylim(0.4, 0.85)
        ax.set_title(f"Task: do two antibodies bind the same target? "
                     f"(mean ± sd over {SPLITS} cluster splits)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / f"trackJ_fig1_configs_v9{TAG}.png", dpi=150)
        plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / f"trackJ_report_v9{TAG}.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
