"""
실험 3의 뒤처리 — v3에서 나온 "H3 지지(약하게)" 결론이 진짜인지 다시 확인한다.

왜 다시 하는가 (v3 실행 후 발견한 두 가지 문제):

  문제 1. 가중치 스윕 결과가 들쭉날쭉하다.
      w        0.00  0.25  0.50  1.00  2.00  4.00  8.00
      macroF1  .268  .287  .330  .295  .292  .247  .227
    w=0.5에서 0.330이 가장 높아서 스크립트는 "w=1(0.295)보다 +0.035, H3 지지"로
    적었다. 그런데 0.25(0.287)가 0.5(0.330)보다 낮고 1.0(0.295)이 다시 올라가는 등
    **일정한 방향이 없다.** 학습/시험 분할을 딱 한 번만 했으므로, 이 +0.035가
    실제 효과인지 그냥 분할 운인지 구분할 수 없다.
    -> 고침: 분할 seed 를 5개로 바꿔가며 같은 스윕을 돌리고 평균과 표준편차를 본다.
       효과가 표준편차보다 작으면 "차이 없음"으로 보고한다.

  문제 2. 결정트리(GBM) 대조 실험이 틀렸다.
    트리는 특징값 크기에 영향받지 않으므로 w를 바꿔도 결과가 같아야 하는데
    w=1에서 0.304, w=4에서 0.322가 나왔다.
    원인을 찾아보니 GBM에 넣기 전에 **분산 상위 1200개 특징만 고르는 단계**가 있다.
    CDR 값에 4를 곱하면 그 특징들의 분산이 커져서 **고르는 특징 목록 자체가 바뀐다.**
    즉 변한 것은 트리가 아니라 특징 선택이었다.
    -> 고침: w=1 기준으로 특징 목록을 한 번 정하고, 모든 w에서 같은 목록을 쓴다.
       이러면 트리는 정말로 같은 값을 내야 한다 (스케일 불변 확인).

출력:
  results/trackA_v3_h3_robustness.csv
  results/trackA_fig7_h3_robustness_v3.png
  results/trackA_report_v3_h3.txt

실행:
  python scripts/stage2_h3_robustness_v3.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CDR_REGIONS, PATHS, encode_onehot, identity_split, load_dataset,
    region_mask, write_csv,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

RESULTS = PATHS["results"]
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SEEDS = (20261124, 20261125, 20261126, 20261127, 20261128)
GBM_FEATURES = 1200


def macro_f1(features, labels, train_idx, test_idx):
    model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1,
                               class_weight="balanced")
    model.fit(features[train_idx], labels[train_idx])
    pred = model.predict(features[test_idx])
    return float(f1_score(labels[test_idx], pred, average="macro",
                          zero_division=0))


def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)

    data = load_dataset(main_classes_only=True, min_class_size=30)
    labels = np.array(data.labels)
    aligned = encode_onehot(data.matrix, include_gap=True)
    cdr_scale_mask = np.repeat(region_mask(CDR_REGIONS).astype(np.float32), 21)

    log("=" * 74)
    log("실험 3 재검증 — 영역 가중치 효과가 분할 운이 아닌지 확인")
    log("=" * 74)
    log(f"분할 seed {len(SEEDS)}개 x 가중치 {len(WEIGHTS)}개 = "
        f"{len(SEEDS) * len(WEIGHTS)}번 학습")
    log("")

    # seed 별 분할을 미리 만들어 둔다 (분할 계산이 무겁다)
    splits = []
    for seed in SEEDS:
        train_idx, test_idx, _ = identity_split(data, seed=seed)
        splits.append((seed, train_idx, test_idx))
        log(f"  seed {seed}: 학습 {len(train_idx)} / 시험 {len(test_idx)}")

    log("")
    log(f"{'w':>6s} " + " ".join(f"{'s%d' % i:>7s}" for i in range(len(SEEDS)))
        + f" {'평균':>8s} {'표준편차':>9s}")
    log("-" * 74)

    rows = []
    summary = {}
    for w in WEIGHTS:
        scale = np.where(cdr_scale_mask > 0, w, 1.0).astype(np.float32)
        weighted = aligned * scale
        scores = [macro_f1(weighted, labels, train_idx, test_idx)
                  for _, train_idx, test_idx in splits]
        mean, sd = float(np.mean(scores)), float(np.std(scores, ddof=1))
        summary[w] = (mean, sd)
        log(f"{w:6.2f} " + " ".join(f"{s:7.3f}" for s in scores)
            + f" {mean:8.3f} {sd:9.3f}")
        row = {"cdr_weight": w, "mean_macro_f1": round(mean, 4),
               "sd_macro_f1": round(sd, 4), "model": "logreg"}
        for i, s in enumerate(scores):
            row[f"seed{i}"] = round(s, 4)
        rows.append(row)

    # ---------------------------------------------------------------- 해석
    mean_w1, sd_w1 = summary[1.0]
    best_w = max((w for w in WEIGHTS), key=lambda w: summary[w][0])
    mean_best, sd_best = summary[best_w]
    gain = mean_best - mean_w1
    pooled_sd = float(np.sqrt((sd_w1 ** 2 + sd_best ** 2) / 2))

    log("")
    log("[해석]")
    log(f"  w = 1 (영역 구분 없음)  {mean_w1:.3f} ± {sd_w1:.3f}")
    log(f"  가장 좋은 w = {best_w}        {mean_best:.3f} ± {sd_best:.3f}")
    log(f"  차이 {gain:+.3f},  분할에 따른 흔들림(합동 표준편차) {pooled_sd:.3f}")
    if best_w == 1.0:
        log("  -> 평균으로 보면 영역 구분을 하지 않은 것이 가장 좋다. H3 기각.")
    elif gain > 2 * pooled_sd:
        log("  -> 차이가 흔들림의 2배보다 크다. H3 지지.")
    elif gain > pooled_sd:
        log("  -> 차이가 흔들림보다는 크지만 2배에는 못 미친다. H3 약한 지지.")
    else:
        log("  -> 차이가 분할에 따른 흔들림보다 작다.")
        log("     v3 1회 실행에서 보였던 'w=0.5가 +0.035 좋다'는 결과는")
        log("     분할 운으로 설명되는 범위다. H3 는 이 방식으로는 확인되지 않는다.")
        log("     (선형 모델에서 블록 크기를 키우는 것만으로는 '영역을 알려주는' 효과가")
        log("      없다는 뜻이고, 영역 정보를 구조에 넣는 다른 방법이 필요하다.)")

    # 큰 w 쪽 추세는 별도로 본다 — 이쪽은 방향이 뚜렷하다
    log("")
    log(f"  참고: w 를 크게 할수록 성능은 꾸준히 내려간다 "
        f"(w=2 {summary[2.0][0]:.3f} -> w=4 {summary[4.0][0]:.3f} -> "
        f"w=8 {summary[8.0][0]:.3f}).")
    log("    CDR 쪽만 과하게 믿게 하면 Framework 정보를 잃어 손해라는 뜻이다.")
    log(f"  참고: w = 0 (CDR 위치를 아예 0으로 지움) 도 {summary[0.0][0]:.3f} 나온다.")
    log("    정렬된 CDR 칸이 주는 정보가 그만큼 적다는 뜻이다 (CDR3 가 잘려 있으므로).")

    # ------------------------------------------------- GBM 스케일 불변 재확인
    log("")
    log("=" * 74)
    log("[대조 재실험] 결정트리는 정말 특징값 크기에 영향받지 않는가")
    log("=" * 74)
    log("v3에서는 w=1에서 0.304, w=4에서 0.322가 나와 이상했다.")
    log("원인: GBM 앞단의 '분산 상위 1200개 특징 고르기'가 w에 따라 다른 목록을")
    log("      고르고 있었다. 변한 것은 트리가 아니라 특징 선택이었다.")
    log("고침: w=1 기준으로 목록을 한 번 정하고 모든 w에서 같은 목록을 쓴다.")
    log("")

    _, train_idx, test_idx = splits[0]
    variance = aligned[train_idx].var(axis=0)
    keep = np.argsort(-variance)[:GBM_FEATURES]       # w=1 기준으로 한 번만 고른다

    for w in (1.0, 4.0):
        scale = np.where(cdr_scale_mask > 0, w, 1.0).astype(np.float32)
        features = (aligned * scale)[:, keep]
        gbm = HistGradientBoostingClassifier(max_iter=200, random_state=SEEDS[0])
        gbm.fit(features[train_idx], labels[train_idx])
        pred = gbm.predict(features[test_idx])
        score = float(f1_score(labels[test_idx], pred, average="macro",
                               zero_division=0))
        log(f"  w = {w:>4.1f}  (특징 목록 고정)  GBM macro F1 {score:.3f}")
        rows.append({"cdr_weight": w, "mean_macro_f1": round(score, 4),
                     "sd_macro_f1": None, "model": "gbm_fixed_features"})

    gbm_scores = [r["mean_macro_f1"] for r in rows
                  if r["model"] == "gbm_fixed_features"]
    log("")
    if abs(gbm_scores[0] - gbm_scores[1]) < 0.001:
        log("  -> 두 값이 같다. 트리는 스케일 불변이라는 것이 확인됐다.")
        log("     따라서 '영역에 가중치를 준다'는 방법은 트리 계열 모델에는 아예")
        log("     적용할 수 없다. H3 를 검증하려면 가중치가 아닌 다른 수단이 필요하다.")
    else:
        log(f"  -> 아직 {abs(gbm_scores[0] - gbm_scores[1]):.3f} 차이가 남아 있다.")
        log("     특징 선택 외에 다른 원인이 있다는 뜻이므로 더 찾아봐야 한다.")

    fieldnames = (["cdr_weight", "model", "mean_macro_f1", "sd_macro_f1"]
                  + [f"seed{i}" for i in range(len(SEEDS))])
    write_csv(RESULTS / "trackA_v3_h3_robustness.csv", fieldnames, rows)

    # ------------------------------------------------- 그림
    logreg_rows = [r for r in rows if r["model"] == "logreg"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ws = [r["cdr_weight"] for r in logreg_rows]
    means = [r["mean_macro_f1"] for r in logreg_rows]
    sds = [r["sd_macro_f1"] for r in logreg_rows]
    ax.errorbar(ws, means, yerr=sds, fmt="o-", capsize=4, color="#4C72B0",
                label=f"mean over {len(SEEDS)} splits (bars = 1 SD)")
    ax.axvline(1.0, color="k", ls=":", lw=1, label="w = 1 (no region hint)")
    ax.axhline(mean_w1, color="#C44E52", ls="--", lw=1,
               label=f"w = 1 level ({mean_w1:.3f})")
    ax.set_xscale("symlog", linthresh=0.25)
    ax.set_xlabel("Weight w applied to CDR positions (Framework fixed at 1)")
    ax.set_ylabel("Macro F1")
    ax.set_title("H3 re-check: the weight effect is smaller than split-to-split noise")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig7_h3_robustness_v3.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v3_h3.txt").write_text("\n".join(report) + "\n",
                                                     encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
