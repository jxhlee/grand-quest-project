"""
2단계 분류 (v1) — 위치 독립 모델. "아미노산을 글자처럼 세기만 한다"

탐구 질문:
  항체 서열을 학습하는 AI에게 CDR과 Framework를 구분해 알려주면,
  모든 위치를 똑같이 다룰 때보다 더 잘 배우는가?

v1의 입장 (일부러 단순하게 시작한다):
  각 위치의 아미노산을 서로 **독립적인 특징**으로 본다. 위치 1의 Q와 위치 2의 V가
  나란히 있다는 사실(문맥)은 전혀 쓰지 않는다.
  사람의 언어로 치면 "문장을 글자 빈도표로만 보는 것"에 해당한다.
  이것이 v1의 한계이고, v2에서 문맥을 넣어 개선할 지점이다.

실험 설계 — 모델은 그대로 두고 **입력만** 바꿔서 비교한다:
  majority      최빈 클래스만 찍기               (바닥 점수)
  composition   아미노산 조성 20차원             (위치 정보를 버림)
  full          전체 120자리 원-핫               (기준 성능)
  cdr-only      CDR 38자리만                     (가설 H1)
  fr-only       Framework 82자리만               (가설 H2 — 높으면 누수 의심)
  cdr3-only     CDR3 12자리만                    (가장 다양한 영역)
  cdr1/2/3-each 각 CDR 하나씩                    (어느 손가락이 중요한가)

출력:
  results/trackA_classification_v1.csv
  results/trackA_perclass_v1.csv
  results/trackA_fig1_region_comparison_v1.png
  results/trackA_fig2_confusion_full_v1.png
  results/trackA_report_v1.txt

실행:
  python scripts/stage2_classify_v1.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ALN_LEN, CDR_REGIONS, FR_REGIONS, PATHS, REGIONS,
    apply_region_mask, encode_composition, encode_onehot,
    identity_split, load_dataset, write_csv,
)

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, confusion_matrix, f1_score, classification_report,
)

RESULTS = PATHS["results"]
SEED = 20261124

# 비교할 입력 설정: 이름 -> 쓸 영역 (None 이면 특수 처리)
CONFIGS = [
    ("majority",      None),
    ("composition",   None),
    ("full",          tuple(REGIONS)),
    ("cdr-only",      CDR_REGIONS),
    ("fr-only",       FR_REGIONS),
    ("cdr3-only",     ("CDR3",)),
    ("cdr1-only",     ("CDR1",)),
    ("cdr2-only",     ("CDR2",)),
    ("fr3-only",      ("FR3",)),
]


def build_features(name, regions, data):
    """설정 이름에 맞는 입력 행렬을 만든다."""
    if name == "composition":
        return encode_composition(data.matrix)
    onehot = encode_onehot(data.matrix, include_gap=True)
    if regions == tuple(REGIONS):
        return onehot
    return apply_region_mask(onehot, regions, depth=21)


def main():
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)

    # ---------------------------------------------------------- 데이터
    data = load_dataset(main_classes_only=True, min_class_size=30)
    labels = np.array(data.labels)
    classes = sorted(set(data.labels))

    log("=" * 68)
    log("2단계 분류 (v1) — 위치 독립 모델")
    log("=" * 68)
    log(f"서열 {len(data)}개, 클래스 {len(classes)}개")
    for label, count in data.label_counts().most_common():
        log(f"  {label:20s} {count:5d}  ({count / len(data) * 100:4.1f}%)")

    # ---------------------------------------------------------- 분할
    # 무작위 분할이 아니라 서열 유사도 묶음 단위로 나눈다.
    # 거의 같은 항체가 학습과 시험 양쪽에 들어가면 정확도가 가짜로 높아진다.
    train_idx, test_idx, cluster = identity_split(data)
    y_train, y_test = labels[train_idx], labels[test_idx]

    log("")
    log(f"[분할] 유사도 묶음 단위 (동일성 0.8 이상이면 같은 묶음)")
    log(f"  묶음 수 {len(set(cluster))}개")
    log(f"  학습 {len(train_idx)}개 / 시험 {len(test_idx)}개")
    log("  시험 세트 클래스 분포:")
    for label in classes:
        n_tr = int((y_train == label).sum())
        n_te = int((y_test == label).sum())
        log(f"    {label:20s} 학습 {n_tr:4d}  시험 {n_te:4d}")

    # 비교를 위해 무작위 분할도 같이 돌려서 차이를 보여준다.
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(len(data))
    n_test = len(test_idx)
    random_test_idx = shuffled[:n_test]
    random_train_idx = shuffled[n_test:]

    # ---------------------------------------------------------- 실험
    log("")
    log("[결과] 같은 모델(로지스틱 회귀), 입력만 바꿔 비교")
    log(f"{'설정':16s} {'특징수':>7s} {'정확도':>8s} {'macroF1':>8s} "
        f"{'무작위분할정확도':>14s}")
    log("-" * 68)

    rows, perclass_rows = [], []
    confusions = {}

    for name, regions in CONFIGS:
        if name == "majority":
            # 가장 흔한 클래스로만 찍는 바닥 점수
            major = data.label_counts().most_common(1)[0][0]
            pred = np.full(len(y_test), major)
            acc = accuracy_score(y_test, pred)
            f1 = f1_score(y_test, pred, average="macro", zero_division=0)
            n_feat, acc_random = 0, float("nan")
        else:
            features = build_features(name, regions, data)
            n_feat = features.shape[1]
            model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
            model.fit(features[train_idx], y_train)
            pred = model.predict(features[test_idx])
            acc = accuracy_score(y_test, pred)
            f1 = f1_score(y_test, pred, average="macro", zero_division=0)
            confusions[name] = confusion_matrix(y_test, pred, labels=classes)

            # 무작위 분할로도 돌려서 누수 효과를 눈으로 보여준다
            model_r = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
            model_r.fit(features[random_train_idx], labels[random_train_idx])
            acc_random = accuracy_score(labels[random_test_idx],
                                        model_r.predict(features[random_test_idx]))

            per = classification_report(y_test, pred, labels=classes,
                                        output_dict=True, zero_division=0)
            for label in classes:
                perclass_rows.append({
                    "config": name, "class": label,
                    "precision": round(per[label]["precision"], 4),
                    "recall": round(per[label]["recall"], 4),
                    "f1": round(per[label]["f1-score"], 4),
                    "support": int(per[label]["support"]),
                })

        log(f"{name:16s} {n_feat:7d} {acc:8.3f} {f1:8.3f} {acc_random:14.3f}")
        rows.append({
            "config": name,
            "regions": ",".join(regions) if regions else "",
            "n_features": n_feat,
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(f1), 4),
            "accuracy_random_split": (None if np.isnan(acc_random)
                                      else round(float(acc_random), 4)),
        })

    write_csv(RESULTS / "trackA_classification_v1.csv",
              ["config", "regions", "n_features", "accuracy", "macro_f1",
               "accuracy_random_split"], rows)
    write_csv(RESULTS / "trackA_perclass_v1.csv",
              ["config", "class", "precision", "recall", "f1", "support"],
              perclass_rows)

    # ---------------------------------------------------------- 해석
    by_name = {r["config"]: r for r in rows}
    log("")
    log("[해석]")
    log(f"  바닥 점수(최빈 클래스)          {by_name['majority']['accuracy']:.3f}")
    log(f"  조성만 (위치 정보 없음)         {by_name['composition']['accuracy']:.3f}")
    log(f"  전체 120자리                    {by_name['full']['accuracy']:.3f}")
    log(f"  CDR 38자리만                    {by_name['cdr-only']['accuracy']:.3f}"
        f"  (전체의 {by_name['cdr-only']['accuracy'] / by_name['full']['accuracy'] * 100:.0f}%)")
    log(f"  Framework 82자리만              {by_name['fr-only']['accuracy']:.3f}"
        f"  (전체의 {by_name['fr-only']['accuracy'] / by_name['full']['accuracy'] * 100:.0f}%)")
    log(f"  CDR3 12자리만                   {by_name['cdr3-only']['accuracy']:.3f}")
    log("")
    log("  * 자리 수로 보면 CDR은 38/120 = 32%뿐이다.")
    log("    CDR만으로 전체에 가까운 성능이 나온다면 '항원 정보는 CDR에 몰려 있다'는 뜻이다.")
    log("  * Framework만으로도 높게 나온다면, 모델이 항원 결합이 아니라")
    log("    '어느 생식세포계열 유전자에서 왔는가' 또는 '어느 연구실의 틀인가'를")
    log("    외우고 있을 가능성을 의심해야 한다.")

    leak = [(r["config"], r["accuracy_random_split"] - r["accuracy"])
            for r in rows if r["accuracy_random_split"] is not None]
    log("")
    log("  [데이터 누수 점검] 무작위 분할 - 유사도 분할 (양수일수록 누수가 크다)")
    for name, diff in sorted(leak, key=lambda x: -x[1]):
        log(f"    {name:16s} {diff:+.3f}")

    # ---------------------------------------------------------- 그림 1
    plot_rows = [r for r in rows if r["config"] != "majority"]
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r["config"] for r in plot_rows]
    accs = [r["accuracy"] for r in plot_rows]
    colors = ["#C44E52" if "cdr" in n else "#4C72B0" if "fr" in n else "#999999"
              for n in names]
    bars = ax.bar(names, accs, color=colors)
    ax.axhline(by_name["majority"]["accuracy"], color="k", ls="--", lw=1,
               label=f"majority baseline ({by_name['majority']['accuracy']:.2f})")
    for bar, row in zip(bars, plot_rows):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{row['accuracy']:.3f}\n({row['n_features']}f)",
                ha="center", fontsize=8)
    ax.set_ylabel("Test accuracy (identity-based split)")
    ax.set_title("Antigen classification: which positions carry the signal? (v1)")
    ax.set_ylim(0, 1.0)
    ax.legend()
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig1_region_comparison_v1.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------- 그림 2
    if "full" in confusions:
        cm = confusions["full"]
        normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(8, 7))
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        fig.colorbar(image, ax=ax, label="Fraction of true class")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("Confusion matrix — full 120 positions (v1)")
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            fontsize=7,
                            color="white" if normalized[i, j] > 0.5 else "black")
        fig.tight_layout()
        fig.savefig(RESULTS / "trackA_fig2_confusion_full_v1.png", dpi=150)
        plt.close(fig)

    (RESULTS / "trackA_report_v1.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
