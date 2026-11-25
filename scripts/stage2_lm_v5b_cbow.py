"""
v5-B — 신경망 마스크 언어 모델을 직접 학습하고, 그 '임베딩'으로 v4를 다시 푼다.

v5-A 의 n-gram 모델은 앞 3개만 본다. 그리고 세어 만든 표일 뿐이어서
'비슷한 아미노산'이라는 개념이 없다 (Asp 와 Glu 는 성질이 거의 같은데도 남남이다).

v5-B 는 BERT·ESM 과 같은 원리를 아주 작게 만든 것이다:

    가운데 아미노산을 가리고, 양옆 ±5개를 보여주고, 가려진 것을 맞히게 학습한다.

      입력:  ...  K  S  C  [가림]  A  S  G  ...
      정답:  가려진 자리의 아미노산

이것을 마스크 언어 모델(masked language model)이라고 하고,
단어 하나를 양옆 문맥으로 맞히는 방식이라 CBOW 라고도 부른다.
신경망이므로 학습하는 과정에서 **아미노산을 벡터로 표현하는 법을 스스로 배운다.**
그 벡터(은닉층)가 **임베딩**이다.

왜 이것이 v4 에 필요한가:
  v4 는 '미지의 항원'(같은 집단의 새 서열)에서 AUC 0.646 을 냈지만,
  항원 종류를 통째로 떼면 0.515 로 찍기와 같아졌다.
  원인으로 특정한 것은 **특징이 너무 거칠다**는 점이었다
  (조성·전하·소수성 요약이라 "이런 종류 ↔ 이런 종류" 밖에 표현하지 못한다).
  임베딩은 그 지점을 직접 치는 수단이다.

★ 승산을 먼저 적어둔다 (v4 에서 과한 해석을 한 뒤 세운 규칙)
  내 모델이 학습하는 항체는 2,000개 남짓이다. ESM 은 2억 5천만 개로 학습했다.
  규모가 5자리 다르다. 따라서 **집단 간 일반화(0.515)를 뚫을 가능성은 낮다고 본다.**
  집단 내 성능(0.646)은 조금 오를 수 있다. 결과가 어느 쪽이든 그대로 적는다.

심판 방법 — v4 와 똑같은 두 가지 시험을 쓴다 (유리한 쪽만 고르지 않는다):
  (A) 미지의 항원 묶음  : v4 의 0.646 과 비교
  (B) 항원 종류 통째 제외: v4 의 0.515 와 비교  ← 이쪽이 진짜 심판

출력:
  results/trackA_v5b_masked_lm.csv        마스크 맞히기 정확도 (영역별)
  results/trackA_v5b_embedding_binding.csv  임베딩을 넣은 결합 예측 결과
  results/trackA_fig11_masked_lm_v5b.png
  results/trackA_fig12_embedding_binding_v5b.png
  results/trackA_report_v5b.txt

실행:
  python scripts/stage2_lm_v5b_cbow.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PATHS, write_csv  # noqa: E402
from prepare_pairs_v4 import cluster_antigens  # noqa: E402
from stage2_lm_v5a_ngram import region_labels  # noqa: E402
from stage4_binding_v4 import (  # noqa: E402
    composition, cross_product, group_split, make_negatives, physchem,
    reduced_composition,
)
from stage4_holdout_class_v4 import make_negatives_cluster_only  # noqa: E402

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}

WINDOW = 5               # 양옆 몇 개를 보여줄지 (±5 = 입력 10자리)
HIDDEN = 64              # 은닉층 크기 = 임베딩 차원
MAX_TRAIN_SAMPLES = 150000   # 학습 표본 상한 (시간 때문에 제한한다)
ANTIGEN_EMBED_LIMIT = 600    # 항원은 앞 600잔기까지만 임베딩에 쓴다
EMBED_PCA_DIM = 12       # 외적을 만들 때 임베딩을 이 차원으로 줄인다
SEEDS = (20261125, 20261126, 20261127)
SEED = 20261125


# ===================================================================== 창 만들기

def windows_of(sequence, window=WINDOW):
    """
    서열 하나 -> (입력 창 one-hot, 정답 아미노산 번호, 위치) 세 묶음.

    입력 창은 가운데를 뺀 양옆 2*window 자리다. 서열 끝에서 창이 모자라면
    '없음'을 뜻하는 21번째 칸(인덱스 20)으로 채운다.
    """
    length = len(sequence)
    codes = np.array([AA_INDEX.get(c, 20) for c in sequence], dtype=np.int64)
    rows, targets, positions = [], [], []
    for i in range(length):
        if codes[i] >= 20:                 # 정답이 표준 아미노산이 아니면 건너뛴다
            continue
        neighbours = []
        for offset in range(-window, window + 1):
            if offset == 0:
                continue
            j = i + offset
            neighbours.append(codes[j] if 0 <= j < length else 20)
        rows.append(neighbours)
        targets.append(codes[i])
        positions.append(i)
    if not rows:
        return None, None, None
    return (np.array(rows, dtype=np.int64), np.array(targets, dtype=np.int64),
            np.array(positions, dtype=np.int64))


def onehot_windows(window_codes):
    """(n, 10) 정수 -> (n, 10*21) one-hot."""
    n, width = window_codes.shape
    out = np.zeros((n, width, 21), dtype=np.float32)
    rows = np.repeat(np.arange(n), width)
    cols = np.tile(np.arange(width), n)
    out[rows, cols, window_codes.ravel()] = 1.0
    return out.reshape(n, width * 21)


def build_dataset(sequences, rng, limit=MAX_TRAIN_SAMPLES):
    """여러 서열에서 학습 표본을 모은다 (너무 많으면 무작위로 줄인다)."""
    all_rows, all_targets = [], []
    for sequence in sequences:
        codes, targets, _ = windows_of(sequence)
        if codes is None:
            continue
        all_rows.append(codes)
        all_targets.append(targets)
    codes = np.vstack(all_rows)
    targets = np.concatenate(all_targets)
    if len(codes) > limit:
        pick = rng.choice(len(codes), size=limit, replace=False)
        codes, targets = codes[pick], targets[pick]
    return onehot_windows(codes), targets


# ===================================================================== 임베딩

class MaskedLM:
    """CBOW 마스크 언어 모델. 은닉층 활성값을 임베딩으로 쓴다."""

    def __init__(self, name, hidden=HIDDEN, seed=SEED):
        self.name = name
        self.model = MLPClassifier(hidden_layer_sizes=(hidden,),
                                   activation="relu", solver="adam",
                                   alpha=1e-4, batch_size=512,
                                   learning_rate_init=1e-3, max_iter=12,
                                   early_stopping=False, random_state=seed,
                                   verbose=False)

    def fit(self, features, targets):
        self.model.fit(features, targets)
        self.weights = self.model.coefs_[0]        # (210, hidden)
        self.bias = self.model.intercepts_[0]      # (hidden,)
        return self

    def accuracy(self, features, targets):
        return float(accuracy_score(targets, self.model.predict(features)))

    def hidden(self, features):
        """은닉층 활성값 = 임베딩 (ReLU)."""
        return np.maximum(features @ self.weights + self.bias, 0.0)

    def embed_sequence(self, sequence, limit=None):
        """
        서열 하나 -> 임베딩 벡터. 각 위치의 은닉값을 평균한다(mean pooling).
        긴 항원은 앞쪽 limit 잔기까지만 쓴다.
        """
        if limit is not None:
            sequence = sequence[:limit]
        codes, _, _ = windows_of(sequence)
        if codes is None:
            return np.zeros(self.weights.shape[1], dtype=np.float32)
        return self.hidden(onehot_windows(codes)).mean(axis=0)

    def embed_region(self, sequence, span):
        """서열의 특정 구간만 평균한다 (예: CDR3)."""
        codes, _, positions = windows_of(sequence)
        if codes is None:
            return np.zeros(self.weights.shape[1], dtype=np.float32)
        start, end = span
        keep = (positions >= start) & (positions < end)
        if not keep.any():
            return np.zeros(self.weights.shape[1], dtype=np.float32)
        return self.hidden(onehot_windows(codes[keep])).mean(axis=0)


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
    log("v5-B — 신경망 마스크 언어 모델과 임베딩")
    log("=" * 74)
    log("양옆 ±5개 아미노산을 보여주고 가운데 가려진 것을 맞히도록 학습한다.")
    log("BERT·ESM 과 같은 원리이고, 규모만 아주 작다.")
    log(f"입력 {2 * WINDOW}자리 x 21 = {2 * WINDOW * 21}차원, "
        f"은닉층(=임베딩) {HIDDEN}차원, 출력 20종")
    log("")

    vh_list = sorted({r["vh_seq"] for r in rows})
    ag_list = sorted({r["antigen_seq"] for r in rows})
    log(f"항체 VH {len(vh_list)}개 / 항원 {len(ag_list)}개")

    # ---------------------------------------------- 누수 없는 분할 (언어 모델용)
    rng = np.random.default_rng(SEED)
    cluster = cluster_antigens(vh_list, threshold=0.8)
    unique = np.unique(cluster)
    rng.shuffle(unique)
    target = int(len(vh_list) * 0.25)
    test_clusters, count = set(), 0
    for cid in unique:
        if count >= target:
            break
        test_clusters.add(int(cid))
        count += int((cluster == cid).sum())
    vh_train = [s for s, c in zip(vh_list, cluster) if int(c) not in test_clusters]
    vh_test = [s for s, c in zip(vh_list, cluster) if int(c) in test_clusters]
    log(f"  항체 학습 {len(vh_train)} / 시험 {len(vh_test)} (서열 유사도 묶음 단위)")

    # ---------------------------------------------- 항체 마스크 언어 모델
    log("")
    log("[1] 항체 마스크 언어 모델 학습 중...")
    x_train, y_train = build_dataset(vh_train, rng)
    log(f"  학습 표본 {len(x_train):,}개")
    ab_lm = MaskedLM("antibody").fit(x_train, y_train)

    x_test, y_test = build_dataset(vh_test, rng, limit=60000)
    overall = ab_lm.accuracy(x_test, y_test)
    log(f"  가려진 아미노산 맞히기 정확도 (시험) {overall:.3f}")
    log(f"    무작위 찍기 0.050 / 가장 흔한 아미노산만 찍기 "
        f"{max(np.bincount(y_test, minlength=20)) / len(y_test):.3f}")

    # ---------------------------------------------- 영역별 정확도
    log("")
    log("[2] 영역별로 나눠서 — CDR 이 정말 맞히기 어려운가")
    region_rows = []
    per_region = {name: [[], []] for name in ("FR", "CDR1", "CDR2", "CDR3")}
    for sequence in vh_test:
        codes, targets, positions = windows_of(sequence)
        if codes is None:
            continue
        labels = region_labels(sequence)
        features = onehot_windows(codes)
        predictions = ab_lm.model.predict(features)
        for position, true_value, predicted in zip(positions, targets, predictions):
            name = labels[position]
            per_region[name][0].append(true_value)
            per_region[name][1].append(predicted)

    log(f"  {'영역':10s} {'잔기 수':>10s} {'맞히기 정확도':>14s}")
    log("  " + "-" * 40)
    for name in ("FR", "CDR1", "CDR2", "CDR3"):
        true_values, predicted = per_region[name]
        if not true_values:
            continue
        accuracy = float(accuracy_score(true_values, predicted))
        log(f"  {name:10s} {len(true_values):10,d} {accuracy:14.3f}")
        region_rows.append({"region": name, "n_residues": len(true_values),
                            "masked_accuracy": round(accuracy, 4)})

    write_csv(RESULTS / "trackA_v5b_masked_lm.csv",
              ["region", "n_residues", "masked_accuracy"], region_rows)

    by_region = {r["region"]: r["masked_accuracy"] for r in region_rows}
    log("")
    if "CDR3" in by_region and "FR" in by_region:
        log(f"  Framework {by_region['FR']:.3f} vs CDR3 {by_region['CDR3']:.3f}")
        if by_region["FR"] > by_region["CDR3"]:
            log("  -> CDR3 가 가장 맞히기 어렵다. v5-A 의 n-gram 결과와 일치한다.")
            log("     양옆을 모두 보여줘도 CDR3 는 예측되지 않는다 —")
            log("     V(D)J 재조합의 무작위 접합부라는 생물학적 사실과 맞는다.")
        else:
            log("  -> CDR3 가 Framework 보다 쉽다. v5-A 와 어긋나므로 확인이 필요하다.")

    # ---------------------------------------------- 항원 마스크 언어 모델
    log("")
    log("[3] 항원 마스크 언어 모델 학습 중 (항체와 따로 학습한다)...")
    ag_x, ag_y = build_dataset([s[:ANTIGEN_EMBED_LIMIT] for s in ag_list], rng)
    log(f"  학습 표본 {len(ag_x):,}개")
    ag_lm = MaskedLM("antigen", seed=SEED + 1).fit(ag_x, ag_y)
    log(f"  (항원 쪽은 임베딩 추출이 목적이므로 정확도는 참고용) "
        f"학습 정확도 {ag_lm.accuracy(ag_x[:20000], ag_y[:20000]):.3f}")

    # ---------------------------------------------- 임베딩 만들기
    log("")
    log("[4] 임베딩 추출 (각 위치의 은닉값을 평균)...")
    ab_embed_of = {}
    for sequence in vh_list:
        ab_embed_of[sequence] = ab_lm.embed_sequence(sequence)
    cdr3_embed_of = {}
    for row in rows:
        sequence, cdr3 = row["vh_seq"], row["cdr3"]
        if sequence in cdr3_embed_of:
            continue
        start = sequence.rfind(cdr3)
        cdr3_embed_of[sequence] = (
            ab_lm.embed_region(sequence, (start, start + len(cdr3)))
            if start >= 0 else np.zeros(HIDDEN, dtype=np.float32))
    ag_embed_of = {}
    for sequence in ag_list:
        ag_embed_of[sequence] = ag_lm.embed_sequence(
            sequence, limit=ANTIGEN_EMBED_LIMIT)
    log(f"  항체 전체 {HIDDEN}차원 + 항체 CDR3 {HIDDEN}차원 + 항원 {HIDDEN}차원")

    # ---------------------------------------------- v4 특징 다시 만들기
    cdr1 = [r["cdr1"] for r in rows]
    cdr2 = [r["cdr2"] for r in rows]
    cdr3 = [r["cdr3"] for r in rows]
    vh = [r["vh_seq"] for r in rows]
    ag_seqs = [r["antigen_seq"] for r in rows]
    ag_cluster = np.array([int(r["antigen_cluster"]) for r in rows])
    ag_class = np.array([r["antigen_class"] for r in rows])

    ab_phys = np.vstack([np.hstack([physchem(c3), physchem(c1), physchem(c2),
                                    composition(v)])
                         for c3, c1, c2, v in zip(cdr3, cdr1, cdr2, vh)])
    ag_phys = np.vstack([np.hstack([physchem(s), composition(s)])
                         for s in ag_seqs])
    ab_small = np.vstack([np.hstack([reduced_composition(c), physchem(c)])
                          for c in cdr3])
    ag_small = np.vstack([np.hstack([reduced_composition(s), physchem(s)])
                          for s in ag_seqs])

    ab_emb = np.vstack([np.hstack([ab_embed_of[v], cdr3_embed_of[v]]) for v in vh])
    ag_emb = np.vstack([ag_embed_of[s] for s in ag_seqs])
    log(f"  항체 임베딩 {ab_emb.shape[1]}차원 / 항원 임베딩 {ag_emb.shape[1]}차원")

    # 외적용으로 임베딩을 PCA 로 줄인다 (64x64 = 4096 은 너무 크다)
    ab_emb_small = PCA(n_components=EMBED_PCA_DIM,
                       random_state=SEED).fit_transform(ab_emb)
    ag_emb_small = PCA(n_components=EMBED_PCA_DIM,
                       random_state=SEED).fit_transform(ag_emb)
    log(f"  외적용으로 PCA {EMBED_PCA_DIM}차원씩 -> 교차 "
        f"{EMBED_PCA_DIM ** 2}차원")

    # ---------------------------------------------- 결합 예측 재실험
    CONFIGS = [
        ("v4 특징 (기준)", ab_phys, ag_phys, ab_small, ag_small),
        ("임베딩만", ab_emb, ag_emb, ab_emb_small, ag_emb_small),
        ("v4 + 임베딩", np.hstack([ab_phys, ab_emb]), np.hstack([ag_phys, ag_emb]),
         np.hstack([ab_small, ab_emb_small]), np.hstack([ag_small, ag_emb_small])),
    ]

    def evaluate_pairs(ab_block, ag_block, ab_cross, ag_cross,
                       train_index, test_index, train_partner, test_partner,
                       seed):
        def assemble(index, partner):
            ab = ab_block[index]
            blocks = []
            for neg in (False, True):
                idx = index[partner] if neg else index
                blocks.append(np.hstack([ab, ag_block[idx],
                                         cross_product(ab_cross[index],
                                                       ag_cross[idx])]))
            features = np.vstack(blocks)
            labels = np.concatenate([np.ones(len(index)), np.zeros(len(index))])
            return features, labels

        x_tr, y_tr = assemble(train_index, train_partner)
        x_te, y_te = assemble(test_index, test_partner)
        scaler = StandardScaler().fit(x_tr)
        x_tr, x_te = scaler.transform(x_tr), scaler.transform(x_te)
        model = HistGradientBoostingClassifier(max_iter=150, random_state=seed)
        model.fit(x_tr, y_tr)
        return float(roc_auc_score(y_te, model.predict_proba(x_te)[:, 1]))

    # --- 시험 (A): 미지의 항원 묶음
    log("")
    log("=" * 74)
    log("[5] 심판 (A) — 미지의 항원 묶음 (v4 의 0.646 과 비교)")
    log("=" * 74)
    log(f"{'설정':20s} {'AUC':>16s}")
    log("-" * 40)

    binding_rows = []
    results_a = {}
    for name, ab_block, ag_block, ab_cross, ag_cross in CONFIGS:
        scores = []
        for seed in SEEDS:
            rng_local = np.random.default_rng(seed)
            train_mask, test_mask = group_split(ag_cluster, rng_local)
            train_index = np.where(train_mask)[0]
            test_index = np.where(test_mask)[0]
            train_partner, _ = make_negatives(ag_cluster[train_index],
                                              ag_class[train_index], rng_local)
            test_partner, _ = make_negatives(ag_cluster[test_index],
                                             ag_class[test_index], rng_local)
            scores.append(evaluate_pairs(ab_block, ag_block, ab_cross, ag_cross,
                                         train_index, test_index,
                                         train_partner, test_partner, seed))
        mean, sd = float(np.mean(scores)), float(np.std(scores, ddof=1))
        results_a[name] = (mean, sd)
        log(f"{name:20s} {mean:10.3f}±{sd:.3f}")
        binding_rows.append({"test": "unseen_antigen_cluster", "config": name,
                             "mean_roc_auc": round(mean, 4),
                             "sd_roc_auc": round(sd, 4)})

    # --- 시험 (B): 항원 종류 통째 제외  ← 진짜 심판
    log("")
    log("=" * 74)
    log("[6] 심판 (B) — 항원 종류 통째 제외 (v4 의 0.515 와 비교)  ★ 진짜 심판")
    log("=" * 74)

    classes = [c for c in sorted(set(ag_class.tolist()))
               if c != "Other" and int((ag_class == c).sum()) >= 50]
    log(f"떼어낼 항원 종류 {len(classes)}개")
    log("")
    header = f"{'떼어낸 종류':22s}" + "".join(f"{n:>16s}" for n, *_ in CONFIGS)
    log(header)
    log("-" * 74)

    results_b = {name: [] for name, *_ in CONFIGS}
    for held in classes:
        test_index = np.where(ag_class == held)[0]
        train_index = np.where(ag_class != held)[0]
        line = f"{held:22s}"
        for name, ab_block, ag_block, ab_cross, ag_cross in CONFIGS:
            scores = []
            for seed in SEEDS:
                rng_local = np.random.default_rng(seed)
                train_partner, _ = make_negatives_cluster_only(
                    ag_cluster[train_index], rng_local)
                test_partner, _ = make_negatives_cluster_only(
                    ag_cluster[test_index], rng_local)
                scores.append(evaluate_pairs(
                    ab_block, ag_block, ab_cross, ag_cross,
                    train_index, test_index, train_partner, test_partner, seed))
            mean = float(np.mean(scores))
            results_b[name].append(mean)
            line += f"{mean:16.3f}"
            binding_rows.append({"test": f"holdout_class:{held}",
                                 "config": name,
                                 "mean_roc_auc": round(mean, 4),
                                 "sd_roc_auc": round(float(np.std(scores, ddof=1)), 4)})
        log(line)

    log("-" * 74)
    line = f"{'평균':22s}"
    for name, *_ in CONFIGS:
        line += f"{np.mean(results_b[name]):16.3f}"
    log(line)

    for name, *_ in CONFIGS:
        binding_rows.append({"test": "holdout_class:MEAN", "config": name,
                             "mean_roc_auc": round(float(np.mean(results_b[name])), 4),
                             "sd_roc_auc": None})

    write_csv(RESULTS / "trackA_v5b_embedding_binding.csv",
              ["test", "config", "mean_roc_auc", "sd_roc_auc"], binding_rows)

    # ---------------------------------------------- 해석
    log("")
    log("=" * 74)
    log("[해석]")
    log("=" * 74)
    base_a = results_a["v4 특징 (기준)"][0]
    emb_a = results_a["v4 + 임베딩"][0]
    base_b = float(np.mean(results_b["v4 특징 (기준)"]))
    emb_b = float(np.mean(results_b["v4 + 임베딩"]))
    only_b = float(np.mean(results_b["임베딩만"]))

    log(f"  (A) 미지의 항원 묶음   {base_a:.3f} -> {emb_a:.3f}  ({emb_a - base_a:+.3f})")
    log(f"  (B) 종류 통째 제외     {base_b:.3f} -> {emb_b:.3f}  ({emb_b - base_b:+.3f})")
    log(f"      임베딩만           {only_b:.3f}")
    log("")
    if emb_b > 0.55:
        log("  -> ★ 종류를 통째로 떼어도 0.55 를 넘었다. 임베딩이 집단 간 일반화를")
        log("     뚫었다. 예상(승산 낮음)과 다른 결과이므로, 재현되는지 더 확인해야 한다.")
    elif emb_b > base_b + 0.02:
        log("  -> 종류 제외 시험에서 임베딩이 기준보다 올랐지만 여전히 찍기에 가깝다.")
        log("     방향은 맞으나 크기가 부족하다. 미리 적어둔 승산대로다.")
    else:
        log("  -> 종류 제외 시험에서 임베딩은 도움이 되지 않았다.")
        log("     미리 적어둔 승산(규모가 5자리 작아 어려울 것)대로의 결과다.")
        log("     => 결론: 집단 간 일반화의 벽은 '특징이 거칠어서'가 아니라")
        log("        더 근본적인 문제다. 서열만으로는 부족하고, 구조에서 오는")
        log("        실제 접촉 정보(트랙 B)나 훨씬 큰 사전학습이 필요하다.")

    if emb_a > base_a + 0.02:
        log("")
        log(f"  한편 (A) 집단 내 성능은 {emb_a - base_a:+.3f} 올랐다. 임베딩이 같은 항원")
        log("  집단 안에서는 쓸모가 있다는 뜻이다.")

    # ---------------------------------------------- 그림
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    names = [r["region"] for r in region_rows]
    values = [r["masked_accuracy"] for r in region_rows]
    colors = ["#55A868" if n == "FR" else "#C44E52" for n in names]
    ax.bar(names, values, color=colors)
    ax.axhline(0.05, color="k", ls="--", lw=1, label="random guessing (0.05)")
    ax.set_ylabel("Masked-residue prediction accuracy")
    ax.set_title("Which regions can the model predict?")
    ax.legend(fontsize=9)

    ax = axes[1]
    config_names = [n for n, *_ in CONFIGS]
    x = np.arange(len(config_names))
    ax.bar(x - 0.2, [results_a[n][0] for n in config_names], 0.4,
           yerr=[results_a[n][1] for n in config_names], capsize=3,
           label="(A) unseen antigen cluster", color="#4C72B0")
    ax.bar(x + 0.2, [float(np.mean(results_b[n])) for n in config_names], 0.4,
           label="(B) whole antigen class held out", color="#DD8452")
    ax.axhline(0.5, color="k", ls="--", lw=1.2, label="chance (0.500)")
    ax.set_xticks(x)
    ax.set_xticklabels(["v4 features", "embedding only", "v4 + embedding"],
                       fontsize=9)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.4, 0.8)
    ax.set_title("Does a learned embedding break the generalization wall?")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig12_embedding_binding_v5b.png", dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.bar(names, values, color=colors)
    ax2.axhline(0.05, color="k", ls="--", lw=1, label="random guessing")
    ax2.set_ylabel("Masked-residue prediction accuracy")
    ax2.set_title("Masked language model: region difficulty")
    ax2.legend(fontsize=9)
    fig2.tight_layout()
    fig2.savefig(RESULTS / "trackA_fig11_masked_lm_v5b.png", dpi=150)
    plt.close(fig2)

    (RESULTS / "trackA_report_v5b.txt").write_text("\n".join(report) + "\n",
                                                   encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
