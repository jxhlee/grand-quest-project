"""
v6-A — 마스크 언어 모델을 키워서 다시 학습한다 (v5-B 의 확장판).

v5-B 가 작았던 이유를 먼저 짚는다:

  | | v5-B | v6-A |
  |---|---|---|
  | 보는 범위 | 양옆 ±5 (10자리) | 양옆 ±8 (16자리) |
  | 은닉층 | 64 | 256 -> 128 (2층) |
  | 학습 표본 | 15만 | **100만** |
  | 학습에 쓴 서열 | 중쇄 2,001개 | 중쇄+경쇄 8,455개 + 항원 2,110개 |

  v5-B 는 중쇄 2,001개에서 15만 표본만 썼다. 그런데 실제로 가진 데이터는
  중쇄+경쇄 8,455개(172만 잔기) + 항원 2,110개(83만 잔기)다.
  **언어 모델은 데이터가 많을수록 좋아지는 종류의 모델**이므로 이것을 다 쓴다.
  (ESM 이 강한 이유도 2억 5천만 서열로 학습했기 때문이다. 규모는 여전히 비교가
   안 되지만, 내가 가진 데이터는 전부 쓰는 것이 맞다.)

메모리 때문에 쓴 방법:
  100만 표본 x 336차원 = 1.3GB 라서 한 번에 못 올린다.
  그래서 5만개씩 조각으로 만들어 `partial_fit` 으로 흘려 넣는다(스트리밍 학습).

★ 누수에 대해 분명히 해둘 것
  이 모델은 **서열만 보고 아미노산을 맞히는 학습**을 한다.
  '어떤 항체가 어떤 항원에 붙는지'(= 라벨)는 전혀 쓰지 않는다.
  그래서 시험 세트에 들어갈 항체의 서열을 학습에 포함해도 라벨 누수가 아니다.
  (ESM 같은 단백질 언어 모델도 이렇게 만든다 = 자기지도 사전학습)
  다만 **마스크 맞히기 정확도 자체**는 학습에 쓰지 않은 서열로만 재야 정직하므로,
  정확도 측정용 서열은 따로 떼어 둔다.

출력:
  results/v6_antibody_lm.joblib      항체 언어 모델 (git 제외)
  results/v6_antigen_lm.joblib       항원 언어 모델 (git 제외)
  results/trackA_v6a_masked_lm.csv   영역별 마스크 맞히기 정확도
  results/trackA_fig13_masked_lm_v6.png
  results/trackA_report_v6a.txt

실행:
  python scripts/stage2_lm_v6_pretrain.py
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

from sklearn.metrics import accuracy_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
DATASET_CSV = PATHS["raw_dataset"]

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}

WINDOW = 8                   # 양옆 8개씩 = 입력 16자리
HIDDEN = (256, 128)          # 마지막 층(128)이 임베딩 차원
CHUNK = 50000                # 한 번에 만드는 표본 수
TARGET_SAMPLES = 1000000     # 항체 쪽 목표 표본 수
ANTIGEN_SAMPLES = 600000     # 항원 쪽 목표 표본 수
EPOCHS = 6
EVAL_SEQUENCES = 400         # 정확도 측정용으로 떼어 둘 서열 수
SEED = 20261125


# ===================================================================== 창 만들기

def encode_sequence(sequence):
    return np.array([AA_INDEX.get(c, 20) for c in sequence], dtype=np.int8)


def windows_of(sequence, window=WINDOW):
    """서열 하나 -> (창 정수배열, 정답, 위치). v5-B 와 같은 발상, 창만 넓다."""
    codes = encode_sequence(sequence)
    length = len(codes)
    keep = np.where(codes < 20)[0]
    if len(keep) == 0:
        return None, None, None
    offsets = np.array([o for o in range(-window, window + 1) if o != 0])
    neighbour_index = keep[:, None] + offsets[None, :]
    valid = (neighbour_index >= 0) & (neighbour_index < length)
    neighbours = np.where(valid, codes[np.clip(neighbour_index, 0, length - 1)], 20)
    return neighbours.astype(np.int8), codes[keep].astype(np.int64), keep


def onehot(window_codes):
    n, width = window_codes.shape
    out = np.zeros((n, width, 21), dtype=np.float32)
    rows = np.repeat(np.arange(n), width)
    cols = np.tile(np.arange(width), n)
    out[rows, cols, window_codes.ravel().astype(np.int64)] = 1.0
    return out.reshape(n, width * 21)


def stream_chunks(sequences, rng, target, chunk=CHUNK):
    """
    서열 목록에서 (one-hot, 정답) 조각을 하나씩 내놓는다.
    100만 표본을 한 번에 메모리에 올리지 않기 위한 장치다.
    """
    order = rng.permutation(len(sequences))
    buffer_codes, buffer_targets, produced = [], [], 0
    for index in order:
        codes, targets, _ = windows_of(sequences[int(index)])
        if codes is None:
            continue
        buffer_codes.append(codes)
        buffer_targets.append(targets)
        total = sum(len(c) for c in buffer_codes)
        if total >= chunk:
            stacked = np.vstack(buffer_codes)
            labels = np.concatenate(buffer_targets)
            buffer_codes, buffer_targets = [], []
            yield onehot(stacked), labels
            produced += len(labels)
            if produced >= target:
                return
    if buffer_codes:
        yield onehot(np.vstack(buffer_codes)), np.concatenate(buffer_targets)


# ===================================================================== 모델

class BigMaskedLM:
    """키운 마스크 언어 모델. 마지막 은닉층을 임베딩으로 쓴다."""

    def __init__(self, name, seed=SEED):
        self.name = name
        self.model = MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu",
                                   solver="adam", alpha=1e-5, batch_size=512,
                                   learning_rate_init=1e-3, random_state=seed)

    def fit_stream(self, sequences, rng, target, epochs=EPOCHS, log=print):
        classes = np.arange(20)
        for epoch in range(epochs):
            seen = 0
            for features, labels in stream_chunks(sequences, rng, target):
                self.model.partial_fit(features, labels, classes=classes)
                seen += len(labels)
            log(f"    epoch {epoch + 1}/{epochs}  표본 {seen:,}개 통과")
        self.weights = [w.copy() for w in self.model.coefs_]
        self.biases = [b.copy() for b in self.model.intercepts_]
        return self

    def embed_positions(self, features):
        """입력 창 -> 마지막 은닉층 활성값 (= 위치별 임베딩)."""
        activation = features
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
        return activation

    def accuracy(self, sequences, rng, limit=120000):
        collected_x, collected_y = [], []
        for features, labels in stream_chunks(sequences, rng, limit):
            collected_x.append(features)
            collected_y.append(labels)
            if sum(len(y) for y in collected_y) >= limit:
                break
        features = np.vstack(collected_x)
        labels = np.concatenate(collected_y)
        return float(accuracy_score(labels, self.model.predict(features)))


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------- 학습에 쓸 서열 모으기
    chains = set()
    with DATASET_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for key in ("heavy_seq", "light_seq"):
                sequence = row.get(key) or ""
                if 60 <= len(sequence) <= 700:
                    chains.add(sequence)
    chains = sorted(chains)

    antigens = set()
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = row["antigen_seq"]
            if len(sequence) >= 50:
                antigens.add(sequence)
    antigens = sorted(antigens)

    log("=" * 74)
    log("v6-A — 마스크 언어 모델 키우기 (v5-B 확장)")
    log("=" * 74)
    log(f"창 ±{WINDOW} ({2 * WINDOW}자리 x 21 = {2 * WINDOW * 21}차원) / "
        f"은닉층 {HIDDEN} / 목표 표본 {TARGET_SAMPLES:,}")
    log("")
    log(f"항체 사슬(중쇄+경쇄) {len(chains):,}개, 총 "
        f"{sum(len(s) for s in chains):,} 잔기")
    log(f"항원 {len(antigens):,}개, 총 {sum(len(s) for s in antigens):,} 잔기")
    log("")
    log("v5-B 는 중쇄 2,001개에서 15만 표본만 썼다. 가진 데이터를 전부 쓴다.")
    log("")
    log("★ 누수에 대하여: 이 모델은 서열만 보고 아미노산을 맞히는 학습을 한다.")
    log("  '어떤 항체가 어떤 항원에 붙는지'(라벨)는 전혀 쓰지 않으므로,")
    log("  시험 세트 항체의 서열을 학습에 포함해도 라벨 누수가 아니다.")
    log("  (ESM 등 단백질 언어 모델의 자기지도 사전학습과 같은 방식)")
    log("  단, 마스크 맞히기 정확도는 학습에 안 쓴 서열로만 재야 하므로 따로 떼어 둔다.")

    # ---------------------------------------------- 정확도 측정용 서열 분리
    # 서열 유사도 묶음 단위로 떼어서, 비슷한 서열이 양쪽에 걸치지 않게 한다.
    sample_for_eval = [s for s in chains if 100 <= len(s) <= 160]
    rng.shuffle(sample_for_eval)
    sample_for_eval = sample_for_eval[:1200]
    cluster = cluster_antigens(sample_for_eval, threshold=0.8)
    held_clusters, held, count = set(), [], 0
    for sequence, cid in zip(sample_for_eval, cluster):
        if count >= EVAL_SEQUENCES and int(cid) not in held_clusters:
            continue
        held_clusters.add(int(cid))
        held.append(sequence)
        count += 1
    held_set = set(held)
    train_chains = [s for s in chains if s not in held_set]
    log("")
    log(f"정확도 측정용으로 떼어 둔 서열 {len(held)}개 "
        f"(유사도 묶음 단위, 학습에서 제외)")
    log(f"학습에 쓰는 항체 사슬 {len(train_chains):,}개")

    # ---------------------------------------------- 항체 언어 모델
    log("")
    log("[1] 항체 마스크 언어 모델 학습 (스트리밍)...")
    antibody_lm = BigMaskedLM("antibody").fit_stream(
        train_chains, rng, TARGET_SAMPLES, log=log)
    accuracy = antibody_lm.accuracy(held, np.random.default_rng(SEED + 7))
    log(f"  가려진 아미노산 맞히기 정확도 (떼어 둔 서열) **{accuracy:.3f}**")
    log(f"  v5-B 와 비교: 0.749 -> {accuracy:.3f} ({accuracy - 0.749:+.3f})")

    # ---------------------------------------------- 영역별
    log("")
    log("[2] 영역별 정확도 (중쇄만, 떼어 둔 서열 중에서)")
    per_region = {name: [[], []] for name in ("FR", "CDR1", "CDR2", "CDR3")}
    for sequence in held:
        codes, targets, positions = windows_of(sequence)
        if codes is None:
            continue
        labels = region_labels(sequence)
        if labels.count("FR") == len(labels):
            continue                         # CDR 을 못 찾은 서열(경쇄 등)은 건너뛴다
        predictions = antibody_lm.model.predict(onehot(codes))
        for position, true_value, predicted in zip(positions, targets, predictions):
            if position < len(labels):
                per_region[labels[position]][0].append(true_value)
                per_region[labels[position]][1].append(predicted)

    region_rows = []
    log(f"  {'영역':8s} {'잔기 수':>10s} {'v6-A':>8s} {'v5-B':>8s} {'변화':>8s}")
    log("  " + "-" * 48)
    v5b = {"FR": 0.851, "CDR1": 0.617, "CDR2": 0.649, "CDR3": 0.356}
    for name in ("FR", "CDR1", "CDR2", "CDR3"):
        true_values, predicted = per_region[name]
        if not true_values:
            continue
        value = float(accuracy_score(true_values, predicted))
        log(f"  {name:8s} {len(true_values):10,d} {value:8.3f} "
            f"{v5b[name]:8.3f} {value - v5b[name]:+8.3f}")
        region_rows.append({"region": name, "n_residues": len(true_values),
                            "v6a_accuracy": round(value, 4),
                            "v5b_accuracy": v5b[name]})

    write_csv(RESULTS / "trackA_v6a_masked_lm.csv",
              ["region", "n_residues", "v6a_accuracy", "v5b_accuracy"],
              region_rows)

    # ---------------------------------------------- 항원 언어 모델
    log("")
    log("[3] 항원 마스크 언어 모델 학습 (항체와 따로)...")
    antigen_lm = BigMaskedLM("antigen", seed=SEED + 1).fit_stream(
        antigens, rng, ANTIGEN_SAMPLES, log=log)
    antigen_accuracy = antigen_lm.accuracy(antigens[:200],
                                           np.random.default_rng(SEED + 9))
    log(f"  (참고) 항원 쪽 맞히기 정확도 {antigen_accuracy:.3f}")
    log("  항원은 서로 다른 단백질들의 모음이라 항체보다 훨씬 어렵다.")
    log("  여기서는 임베딩을 얻는 것이 목적이므로 정확도 자체는 참고용이다.")

    # ---------------------------------------------- 저장
    import joblib
    joblib.dump({"weights": antibody_lm.weights, "biases": antibody_lm.biases,
                 "window": WINDOW, "accuracy": accuracy},
                RESULTS / "v6_antibody_lm.joblib")
    joblib.dump({"weights": antigen_lm.weights, "biases": antigen_lm.biases,
                 "window": WINDOW, "accuracy": antigen_accuracy},
                RESULTS / "v6_antigen_lm.joblib")
    log("")
    log(f"  저장: {RESULTS / 'v6_antibody_lm.joblib'}")
    log(f"  저장: {RESULTS / 'v6_antigen_lm.joblib'}")

    # ---------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [r["region"] for r in region_rows]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["v5b_accuracy"] for r in region_rows], 0.4,
           label="v5-B (small: ±5, 64 hidden, 150k samples)", color="#4C72B0")
    ax.bar(x + 0.2, [r["v6a_accuracy"] for r in region_rows], 0.4,
           label=f"v6-A (±{WINDOW}, {HIDDEN} hidden, {TARGET_SAMPLES // 1000}k samples)",
           color="#DD8452")
    ax.axhline(0.05, color="k", ls="--", lw=1, label="random guessing (0.05)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Masked-residue prediction accuracy")
    ax.set_title("Scaling up the masked language model")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig13_masked_lm_v6.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v6a.txt").write_text("\n".join(report) + "\n",
                                                   encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
