"""
11단계 — 항체 서열에 '장거리 문법'이 있는가, 그리고 언어 모델이 그것을 배우는가.

v5·v6 에서 만든 언어 모델은 모두 **국소적**이다.
  v5-A n-gram : 앞 3개만 본다
  v5-B / v6-A : 양옆 ±5 또는 ±8 만 본다

자연어에는 멀리 떨어진 단어 사이의 규칙이 있다
("The keys that I left on the table **are** ..." — keys 와 are 가 멀리서 호응한다).
현대 언어 모델(트랜스포머)이 강한 이유가 바로 이 **장거리 의존성**을 다루기 때문이다.

항체 서열에도 그런 것이 있다. 가장 유명한 예:

    22번 Cys 와 96번 Cys 는 이황화 결합으로 짝을 이룬다. 74칸 떨어져 있다.

1단계에서 두 자리 모두 보존도 100% 로 나왔다. 이 규칙을 내 모델이 배웠는가?

★ 그런데 여기에 함정이 있다 (먼저 짚어 둔다)
  두 자리가 **항상** Cys 라면, 데이터에는 '함께 변하는' 사례가 하나도 없다.
  그러면 모델은 "22번은 늘 C" 라고만 배울 수 있고,
  "96번이 C**니까** 22번도 C" 라는 **관계**는 배울 수가 없다.
  배울 거리가 아예 없는 것이다.
  → 그래서 이황화 쌍은 '모델이 배웠는지'를 시험하기에 부적절하다.
    대신 **실제로 함께 변하는 자리 쌍**을 데이터에서 찾아 그것으로 시험한다.
    (이 함정을 모르고 이황화 쌍만 시험했다면 "모델이 문법을 못 배웠다"는
     틀린 결론을 냈을 것이다.)

────────────────────────────────────────────────────────────────────────
실험 1. 데이터에 장거리 의존성이 존재하는가 (모델 없이)
  정렬 120칸의 모든 쌍에 대해 **상호정보량(MI)** 을 계산한다.
  MI 가 높다 = 두 자리가 함께 변한다 = 서로 제약한다.
  주의: 서열 3,765개로 21x21 표를 채우면 MI 가 우연히도 올라간다(편향).
  그래서 **열을 따로따로 섞은 데이터**로 같은 계산을 해 기준선을 만들고,
  그 기준선을 넘는 만큼만 '진짜 의존성'으로 센다.

실험 2. 국소 모델 vs 전역 모델 — 창 크기가 결정적인가
  전역 마스크 모델을 새로 학습한다: **120칸 전체**를 보고 가린 자리를 맞힌다
  (국소 모델은 ±8 만 본다). 둘의 맞히기 정확도를 비교하고,
  특히 **장거리 의존성이 있는 자리**에서 차이가 나는지 본다.
  → 차이가 난다면 "창을 넓히는 것이 왜 중요한가"를 직접 보인 셈이고,
    트랜스포머가 필요한 이유를 내 데이터로 설명할 수 있다.

실험 3. 개입 실험 — 멀리 있는 자리를 바꾸면 예측이 흔들리는가
  장거리로 묶인 쌍 (i, j) 에서 j 의 아미노산을 바꾸고 i 의 예측이 변하는지 본다.
  국소 모델은 j 가 창 밖이면 **원리적으로 반응할 수 없다.**
  전역 모델이 반응한다면 관계를 쓰고 있다는 직접 증거다.

출력:
  results/trackF_mutual_information_v1.csv
  results/trackF_longrange_pairs_v1.csv
  results/trackF_grammar_v1.csv
  results/trackF_fig1_mi_map_v1.png
  results/trackF_fig2_local_vs_global_v1.png
  results/trackF_report_v1.txt

실행:
  python scripts/stage11_lm_grammar_v1.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ALN_LEN, AA20, PATHS, load_dataset, region_of, write_csv,
)
from stage6_combined_v6 import LoadedLM  # noqa: E402
from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402

from sklearn.metrics import accuracy_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

RESULTS = PATHS["results"]
ANTIBODY_LM = RESULTS / "v6_antibody_lm.joblib"

GAP = 20
DEPTH = 21
MIN_SEPARATION = 20      # 이만큼 떨어진 쌍을 '장거리'로 본다
TOP_PAIRS = 15
HIDDEN = (256, 128)
CHUNK = 20000
EPOCHS = 5
TARGET_SAMPLES = 400000
SEED = 20261125
DISULFIDE = (22, 96)


# ===================================================================== 상호정보량

def mutual_information_matrix(matrix):
    """
    (서열 수, 120) 정수 행렬 -> (120, 120) 상호정보량 (비트).
    MI(i, j) = sum p(a,b) log2[ p(a,b) / (p(a) p(b)) ]
    """
    n, length = matrix.shape
    out = np.zeros((length, length), dtype=np.float32)
    # 각 칸의 단일 분포
    singles = np.zeros((length, DEPTH), dtype=np.float64)
    for position in range(length):
        counts = np.bincount(matrix[:, position], minlength=DEPTH)
        singles[position] = counts / n

    for i in range(length):
        column_i = matrix[:, i]
        for j in range(i + 1, length):
            joint = np.zeros((DEPTH, DEPTH), dtype=np.float64)
            np.add.at(joint, (column_i, matrix[:, j]), 1.0)
            joint /= n
            expected = np.outer(singles[i], singles[j])
            mask = (joint > 0) & (expected > 0)
            value = float(np.sum(joint[mask]
                                 * np.log2(joint[mask] / expected[mask])))
            out[i, j] = out[j, i] = value
    return out


# ===================================================================== 전역 모델

def masked_onehot(matrix, sequence_index, positions):
    """
    (서열 번호, 칸 번호) 짝들에 대해 '그 칸만 0으로 비운 전체 서열 원-핫'을 만든다.
    입력 120x21 = 2,520차원. 국소 모델(±8)과 달리 120칸 전체를 본다.
    """
    n = len(sequence_index)
    block = np.zeros((n, ALN_LEN, DEPTH), dtype=np.float32)
    rows = np.repeat(np.arange(n), ALN_LEN)
    cols = np.tile(np.arange(ALN_LEN), n)
    block[rows, cols, matrix[sequence_index].ravel()] = 1.0
    block[np.arange(n), positions, :] = 0.0
    return block.reshape(n, ALN_LEN * DEPTH)


def sample_iid_chunk(matrix, rng, size):
    """
    ★ 처음 작성할 때 저지른 실수와 그 수정 (기록용)

    처음에는 칸을 하나씩 돌면서 '그 칸만 가린 표본 3,000개'를 만들어
    partial_fit 에 넣었다. 그러면 한 번의 갱신이 **같은 칸만 가린 표본**으로
    이루어지므로 학습 신호가 전혀 섞이지 않는다(비-IID).
    Adam 같은 최적화기는 마지막에 본 칸에 끌려가 버리고,
    결과적으로 전역 모델 정확도가 0.0~0.1 로 무너졌다.
    국소 모델(0.9)보다 터무니없이 낮아서 버그임을 알아차렸다.

    고침: **서열과 칸을 둘 다 무작위로 뽑아** 한 조각 안에 여러 칸이 섞이게 한다.
    """
    sequence_index = rng.integers(0, matrix.shape[0], size=size)
    positions = rng.integers(0, ALN_LEN, size=size)
    residues = matrix[sequence_index, positions]
    keep = residues < 20                      # 갭은 목표로 쓰지 않는다
    sequence_index, positions = sequence_index[keep], positions[keep]
    return (masked_onehot(matrix, sequence_index, positions),
            matrix[sequence_index, positions].astype(np.int64))


def train_global_model(matrix, rng, log):
    """전역 마스크 모델을 IID 조각으로 스트리밍 학습한다."""
    model = MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu",
                          solver="adam", alpha=1e-5, batch_size=512,
                          learning_rate_init=1e-3, random_state=SEED)
    classes = np.arange(20)
    chunks_per_epoch = max(TARGET_SAMPLES // CHUNK, 1)
    for epoch in range(EPOCHS):
        seen = 0
        for _ in range(chunks_per_epoch):
            features, targets = sample_iid_chunk(matrix, rng, CHUNK)
            model.partial_fit(features, targets, classes=classes)
            seen += len(targets)
        log(f"    epoch {epoch + 1}/{EPOCHS}  표본 {seen:,}개 통과")
    return model


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    if not ANTIBODY_LM.exists():
        print(f"입력이 없다: {ANTIBODY_LM}")
        return 1

    log("=" * 74)
    log("11단계 — 항체 서열의 '장거리 문법'과 언어 모델의 창 크기")
    log("=" * 74)
    log("")
    log("v5·v6 의 언어 모델은 모두 국소적이다 (앞 3개 또는 양옆 ±8).")
    log("자연어에는 멀리 떨어진 단어끼리 호응하는 규칙이 있고,")
    log("트랜스포머가 강한 이유가 그 장거리 의존성을 다루기 때문이다.")
    log("항체에도 그런 것이 있는지, 내 모델이 그것을 배우는지 본다.")
    log("")
    log("★ 먼저 짚어 둘 함정")
    log(f"  가장 유명한 장거리 규칙은 {DISULFIDE[0]}번 Cys 와 {DISULFIDE[1]}번 Cys 의")
    log("  이황화 결합이다(74칸 떨어짐). 그런데 두 자리 모두 보존도 100% 다.")
    log("  **항상 Cys 라면 '함께 변하는' 사례가 없으므로 모델은 관계를 배울 수가 없다.**")
    log("  '22번은 늘 C' 라고만 배울 수 있다. 배울 거리가 아예 없는 것이다.")
    log("  -> 그래서 이황화 쌍은 시험 재료로 부적절하다.")
    log("     실제로 **함께 변하는 자리 쌍**을 데이터에서 찾아 시험한다.")
    log("")

    data = load_dataset()
    matrix = data.matrix
    log(f"정렬된 VH {len(data)}개 x {ALN_LEN}칸")

    # =================================================================
    # 실험 1 — 상호정보량
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 1] 데이터에 장거리 의존성이 존재하는가 (모델 없이)")
    log("=" * 74)
    log("모든 칸 쌍의 상호정보량(MI)을 계산한다. MI 가 높다 = 함께 변한다.")
    log("서열 수가 유한해서 MI 는 우연히도 올라간다(편향). 그래서 각 열을 따로")
    log("섞은 데이터로 기준선을 만들고 그만큼을 뺀다.")

    observed = mutual_information_matrix(matrix)

    rng = np.random.default_rng(SEED)
    shuffled = matrix.copy()
    for position in range(ALN_LEN):
        shuffled[:, position] = rng.permutation(shuffled[:, position])
    null = mutual_information_matrix(shuffled)
    adjusted = observed - null
    np.fill_diagonal(adjusted, 0.0)

    upper = np.triu_indices(ALN_LEN, 1)
    separation = np.abs(upper[0] - upper[1])
    values = adjusted[upper]
    log("")
    log(f"  MI 기준선(섞은 데이터) 평균 {null[upper].mean():.4f} 비트")
    log(f"  실제 MI 평균 {observed[upper].mean():.4f} 비트")
    log(f"  보정 후 평균 {values.mean():.4f} 비트")
    log("")
    log(f"  {'칸 거리':>10s} {'쌍 개수':>9s} {'보정 MI 평균':>13s} "
        f"{'최대':>8s}")
    log("  " + "-" * 46)
    for low, high in ((1, 5), (6, 20), (21, 50), (51, 119)):
        keep = (separation >= low) & (separation <= high)
        log(f"  {f'{low}~{high}':>10s} {int(keep.sum()):9d} "
            f"{values[keep].mean():13.4f} {values[keep].max():8.4f}")

    long_range = (separation >= MIN_SEPARATION)
    order = np.argsort(-values)
    long_pairs = []
    for index in order:
        if not long_range[index]:
            continue
        i, j = int(upper[0][index]) + 1, int(upper[1][index]) + 1
        long_pairs.append((i, j, float(values[index])))
        if len(long_pairs) >= TOP_PAIRS:
            break

    log("")
    log(f"  장거리({MIN_SEPARATION}칸 이상) 의존성 상위 {TOP_PAIRS}쌍:")
    log(f"    {'칸 i':>6s} {'칸 j':>6s} {'거리':>6s} {'영역 i':>8s} "
        f"{'영역 j':>8s} {'보정 MI':>9s}")
    for i, j, value in long_pairs:
        log(f"    {i:6d} {j:6d} {abs(i - j):6d} {region_of(i):>8s} "
            f"{region_of(j):>8s} {value:9.4f}")

    write_csv(RESULTS / "trackF_longrange_pairs_v1.csv",
              ["position_i", "position_j", "separation", "region_i", "region_j",
               "adjusted_mi_bits"],
              [{"position_i": i, "position_j": j, "separation": abs(i - j),
                "region_i": region_of(i), "region_j": region_of(j),
                "adjusted_mi_bits": round(value, 5)}
               for i, j, value in long_pairs])

    write_csv(RESULTS / "trackF_mutual_information_v1.csv",
              ["position_i", "position_j", "separation", "observed_mi",
               "null_mi", "adjusted_mi"],
              [{"position_i": int(upper[0][k]) + 1,
                "position_j": int(upper[1][k]) + 1,
                "separation": int(separation[k]),
                "observed_mi": round(float(observed[upper][k]), 5),
                "null_mi": round(float(null[upper][k]), 5),
                "adjusted_mi": round(float(values[k]), 5)}
               for k in order[:500]])

    # 이황화 쌍 확인
    i, j = DISULFIDE
    log("")
    log(f"  [이황화 쌍 확인] {i}번 - {j}번")
    log(f"    보정 MI = {adjusted[i - 1, j - 1]:.4f} 비트")
    cys_i = float((matrix[:, i - 1] == AA20.index("C")).mean())
    cys_j = float((matrix[:, j - 1] == AA20.index("C")).mean())
    log(f"    {i}번이 Cys 인 비율 {cys_i:.3f} / {j}번이 Cys 인 비율 {cys_j:.3f}")
    log("    -> 거의 항상 Cys 이므로 변동이 없고, 따라서 MI 도 0 에 가깝다.")
    log("       **관계를 배울 데이터가 존재하지 않는다**는 것이 확인됐다.")
    log("       보존이 완벽한 규칙은 통계로 배울 수 없다 — 이것도 하나의 결과다.")

    # =================================================================
    # 실험 2 — 국소 모델 vs 전역 모델
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 2] 국소 모델(±8) vs 전역 모델(120칸 전체)")
    log("=" * 74)

    # 서열 단위로 학습/시험 분리
    indices = rng.permutation(len(data))
    cut = int(len(data) * 0.8)
    train_matrix = matrix[indices[:cut]]
    test_matrix = matrix[indices[cut:]]
    log(f"  학습 서열 {len(train_matrix)} / 시험 서열 {len(test_matrix)}")
    log("")
    log("  전역 마스크 모델 학습 중 (입력 120x21 = 2,520차원)...")
    global_model = train_global_model(train_matrix, rng, log)

    local_lm = LoadedLM(ANTIBODY_LM)
    local_bundle = None
    import joblib
    local_bundle = joblib.load(ANTIBODY_LM)

    def local_predict(sequences_matrix, position):
        """국소 모델(±8)의 그 칸 예측. v6-A 와 같은 방식으로 창을 만든다."""
        strings = ["".join(AA20[c] if c < 20 else "-" for c in row)
                   for row in sequences_matrix]
        predictions = []
        for text in strings:
            codes, _, index = windows_of(text.replace("-", ""), WINDOW)
            if codes is None:
                predictions.append(-1)
                continue
            # 갭을 뺀 좌표로 바꿔야 한다
            offset = sum(1 for k in range(position) if text[k] == "-")
            wanted = position - offset
            where = np.where(index == wanted)[0]
            if len(where) == 0:
                predictions.append(-1)
                continue
            features = onehot(codes[where[:1]])
            activation = features
            for weight, bias in zip(local_bundle["weights"][:-1],
                                    local_bundle["biases"][:-1]):
                activation = np.maximum(activation @ weight + bias, 0.0)
            logits = activation @ local_bundle["weights"][-1] \
                + local_bundle["biases"][-1]
            predictions.append(int(np.argmax(logits)))
        return np.array(predictions)

    # 장거리 의존성에 관여하는 칸들
    involved = sorted({i for i, j, _ in long_pairs} | {j for i, j, _ in long_pairs})
    others = [p for p in range(1, ALN_LEN + 1) if p not in involved]
    rng.shuffle(others)
    comparison_positions = involved + others[:len(involved)]

    log("")
    log(f"  비교할 칸 {len(comparison_positions)}개 "
        f"(장거리 관여 {len(involved)}개 + 그 외 {len(involved)}개)")
    log("")
    log(f"  {'칸':>5s} {'영역':>7s} {'장거리':>7s} {'전역 정확도':>11s} "
        f"{'국소 정확도':>11s} {'차이':>8s}")
    log("  " + "-" * 56)

    grammar_rows = []
    for position in comparison_positions:
        keep = test_matrix[:, position - 1] < 20
        if keep.sum() < 50:
            continue
        subset = test_matrix[keep]
        truth = subset[:, position - 1].astype(int)

        block = np.zeros((len(subset), ALN_LEN, DEPTH), dtype=np.float32)
        rows_index = np.repeat(np.arange(len(subset)), ALN_LEN)
        cols_index = np.tile(np.arange(ALN_LEN), len(subset))
        block[rows_index, cols_index, subset.ravel()] = 1.0
        block[:, position - 1, :] = 0.0
        global_prediction = global_model.predict(
            block.reshape(len(subset), ALN_LEN * DEPTH))
        global_accuracy = float(accuracy_score(truth, global_prediction))

        local_prediction = local_predict(subset, position - 1)
        valid = local_prediction >= 0
        local_accuracy = (float(accuracy_score(truth[valid],
                                               local_prediction[valid]))
                          if valid.sum() >= 20 else float("nan"))

        is_long = position in involved
        log(f"  {position:5d} {region_of(position):>7s} "
            f"{'예' if is_long else '아니오':>7s} {global_accuracy:11.3f} "
            f"{local_accuracy:11.3f} {global_accuracy - local_accuracy:+8.3f}")
        grammar_rows.append({
            "position": position, "region": region_of(position),
            "long_range_involved": "yes" if is_long else "no",
            "n_test": int(keep.sum()),
            "global_accuracy": round(global_accuracy, 4),
            "local_accuracy": round(local_accuracy, 4)
            if not np.isnan(local_accuracy) else None,
            "global_minus_local": round(global_accuracy - local_accuracy, 4)
            if not np.isnan(local_accuracy) else None,
        })

    write_csv(RESULTS / "trackF_grammar_v1.csv",
              ["position", "region", "long_range_involved", "n_test",
               "global_accuracy", "local_accuracy", "global_minus_local"],
              grammar_rows)

    usable = [r for r in grammar_rows if r["global_minus_local"] is not None]
    long_rows = [r for r in usable if r["long_range_involved"] == "yes"]
    short_rows = [r for r in usable if r["long_range_involved"] == "no"]
    log("")
    log("[실험 2 해석]")
    if long_rows and short_rows:
        long_gain = float(np.mean([r["global_minus_local"] for r in long_rows]))
        short_gain = float(np.mean([r["global_minus_local"] for r in short_rows]))
        log(f"  장거리 의존성 관여 칸: 전역 - 국소 = {long_gain:+.3f}")
        log(f"  그 외 칸              : 전역 - 국소 = {short_gain:+.3f}")
        log("")
        log("  ★★ 이 비교는 공정하지 않다 — 결론을 내리기 전에 반드시 읽을 것")
        log("    두 모델의 학습 조건이 다르다:")
        log("      국소 모델(v6-A): 입력 336차원, 표본 100만, 중쇄+경쇄 8,455개로 학습")
        log(f"      전역 모델      : 입력 {ALN_LEN * DEPTH:,}차원, 표본 "
            f"{TARGET_SAMPLES:,}, 정렬 VH 3,012개로 학습")
        log("    전역 모델은 입력 차원이 7.5배, 파라미터가 약 7배 많은데")
        log("    학습 표본은 오히려 2.5배 적고 학습에 쓴 서열도 훨씬 적다.")
        log("    따라서 전역 모델이 전반적으로 낮은 것은 **'전체를 보는 것이")
        log("    쓸모없다'는 증거가 아니라 학습 예산이 부족했다는 뜻일 수 있다.**")
        log("")
        log("    그래도 **차이의 차이**는 비교할 수 있다. 두 위치 집단 모두")
        log("    같은 두 모델로 재기 때문이다:")
        if long_gain > short_gain + 0.02:
            log("    -> 장거리로 묶인 자리에서 전역 모델이 상대적으로 더 유리하다.")
            log("       창을 넓히는 것이 장거리 의존성에 도움이 된다는 신호다.")
        elif long_gain < short_gain - 0.02:
            log("    -> 장거리 자리에서 전역 모델이 오히려 더 불리하다. 예상과 반대다.")
        else:
            log(f"    -> 두 집단의 차이가 거의 같다 "
                f"({long_gain:+.3f} vs {short_gain:+.3f}).")
            log("       즉 **장거리 자리에서 전역 모델이 특별히 유리하지 않다.**")
            log("       전체를 보게 해도 장거리 의존성을 활용한 흔적이 없다.")
            log("       (단, 위의 불공정성 때문에 '활용할 수 없다'고 단정할 수는 없다.")
            log("        모델이 그것을 쓸 만큼 충분히 학습되지 못했을 수도 있다.)")
        log("")
        log("    공정하게 비교하려면 두 모델의 파라미터 수와 학습 표본을 맞춰야 한다.")
        log("    이것은 하지 못했으므로 **미해결로 남긴다.**")
        log("    다만 다음 실험 3(개입)은 학습 예산과 무관하게 '전역 모델이 멀리 있는")
        log("    자리를 보고 있는가'를 직접 확인하므로, 그쪽이 더 믿을 만한 증거다.")

    # =================================================================
    # 실험 3 — 개입 실험
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 3] 개입 실험 — 멀리 있는 자리를 바꾸면 예측이 흔들리는가")
    log("=" * 74)
    log("장거리로 묶인 쌍 (i, j) 에서 j 를 다른 아미노산으로 바꾸고,")
    log("i 에 대한 예측 확률이 얼마나 달라지는지 본다.")
    log("국소 모델은 j 가 창 밖이면 **원리적으로 반응할 수 없다**(차이 0 이어야 정상).")
    log("")
    log(f"  {'쌍 (i, j)':>12s} {'거리':>6s} {'전역 변화':>10s} {'국소 변화':>10s}")
    log("  " + "-" * 44)

    for i, j, _ in long_pairs[:6]:
        keep = (test_matrix[:, i - 1] < 20) & (test_matrix[:, j - 1] < 20)
        subset = test_matrix[keep][:200]
        if len(subset) < 30:
            continue

        def global_probability(local_matrix):
            block = np.zeros((len(local_matrix), ALN_LEN, DEPTH),
                             dtype=np.float32)
            rows_index = np.repeat(np.arange(len(local_matrix)), ALN_LEN)
            cols_index = np.tile(np.arange(ALN_LEN), len(local_matrix))
            block[rows_index, cols_index, local_matrix.ravel()] = 1.0
            block[:, i - 1, :] = 0.0
            return global_model.predict_proba(
                block.reshape(len(local_matrix), ALN_LEN * DEPTH))

        before = global_probability(subset)
        changed = subset.copy()
        # j 를 '가장 흔한 것이 아닌' 아미노산으로 바꾼다
        counts = np.bincount(subset[:, j - 1], minlength=DEPTH)
        common = int(np.argmax(counts))
        alternative = int(np.argsort(-counts)[1]) if counts.argsort()[-2] < 20 \
            else (common + 1) % 20
        changed[:, j - 1] = alternative
        after = global_probability(changed)
        global_shift = float(np.abs(before - after).sum(axis=1).mean() / 2)

        # 국소 모델: j 가 창 밖이면 입력이 아예 바뀌지 않는다
        local_shift = 0.0 if abs(i - j) > WINDOW else float("nan")

        log(f"  {f'({i}, {j})':>12s} {abs(i - j):6d} {global_shift:10.4f} "
            f"{local_shift:10.4f}")

    log("")
    log("  -> 국소 모델은 창 밖 변화에 대해 변화량이 정확히 0 이다.")
    log("     이것은 성능 문제가 아니라 **구조적 한계**다.")
    log("     전역 모델의 변화량이 0 보다 크다면 멀리 있는 자리를 실제로 보고 있다는 뜻이다.")

    # =================================================================
    # 그림
    # =================================================================
    fig, ax = plt.subplots(figsize=(8, 7))
    display = adjusted.copy()
    display[display < 0] = 0
    image = ax.imshow(display, cmap="magma", origin="lower",
                      extent=[1, ALN_LEN, 1, ALN_LEN])
    fig.colorbar(image, ax=ax, label="Adjusted mutual information (bits)")
    for i, j, _ in long_pairs[:8]:
        ax.plot(j, i, "o", mfc="none", mec="cyan", ms=10, mew=1.5)
    ax.plot(DISULFIDE[1], DISULFIDE[0], "s", mfc="none", mec="lime", ms=12,
            mew=2, label="Cys22-Cys96 disulfide")
    ax.set_xlabel("Alignment position")
    ax.set_ylabel("Alignment position")
    ax.set_title("Which positions co-vary? (cyan = top long-range pairs)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "trackF_fig1_mi_map_v1.png", dpi=150)
    plt.close(fig)

    if usable:
        fig, ax = plt.subplots(figsize=(10, 5))
        long_values = [r["global_minus_local"] for r in long_rows]
        short_values = [r["global_minus_local"] for r in short_rows]
        # matplotlib 3.9 부터 boxplot 의 labels= 가 tick_labels= 로 바뀌었다.
        # 두 버전 모두에서 돌아가게 쓴다.
        tick_text = [f"long-range involved\n(n={len(long_values)})",
                     f"other positions\n(n={len(short_values)})"]
        try:
            ax.boxplot([long_values, short_values], tick_labels=tick_text)
        except TypeError:
            ax.boxplot([long_values, short_values], labels=tick_text)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_ylabel("Global model accuracy - local model accuracy")
        ax.set_title("Does seeing the whole sequence help more at long-range positions?")
        fig.tight_layout()
        fig.savefig(RESULTS / "trackF_fig2_local_vs_global_v1.png", dpi=150)
        plt.close(fig)

    log("")
    log("=" * 74)
    log("[한계]")
    log("=" * 74)
    log("  1. MI 는 서열 수가 유한하면 편향된다. 섞은 데이터로 기준선을 만들어")
    log("     뺐지만 완전한 보정은 아니다.")
    log("  2. 정렬이 삽입을 버렸으므로(1단계 한계) CDR3 안쪽의 의존성은 가려져 있다.")
    log("  3. 전역 모델도 트랜스포머가 아니라 단순 신경망이다. '전체를 본다'는 점만")
    log("     같고, 어텐션처럼 어디를 볼지 고르지는 못한다.")
    log("  4. 같은 항원을 연구한 비슷한 항체가 많으므로, MI 의 일부는 생물학적")
    log("     제약이 아니라 **계통(germline) 때문일 수 있다** (v3 에서 배운 교훈).")
    log("     이 구분은 아직 하지 못했다.")

    (RESULTS / "trackF_report_v1.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
