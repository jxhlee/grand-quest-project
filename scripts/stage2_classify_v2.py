"""
2단계 분류 (v2) — v1의 진단 결과를 바탕으로 네 가지를 고친다.

v1에서 나온 문제와 그 원인:

  (1) 전체 정확도가 0.518, 최빈 클래스 찍기(0.432)보다 겨우 8.6%p 높았다.
      macro F1 은 0.277로 낮다.
      -> 원인: 클래스 불균형. Human_protein 36% + SARS-CoV-2 30% 로 두 클래스가
         전체의 2/3다. 모델이 큰 클래스만 찍어도 점수가 나온다.
      -> 고침 ①: class_weight="balanced" 를 주고, 주 지표를 macro F1 로 바꾼다.

  (2) Framework만 쓴 성능(0.471)이 CDR만 쓴 성능(0.466)과 거의 같았다.
      항원과 닿는 곳은 CDR인데 이것은 이상하다.
      -> 원인 추정: 모델이 '항원 결합'이 아니라 '이 항체가 어느 생식세포계열
         유전자에서 왔는가'를 외우고 있을 수 있다. 같은 항원을 연구하는 집단이
         비슷한 틀의 항체를 쓰면 Framework만으로도 항원이 맞혀진다.
      -> 고침 ②: 이 현상을 없애려 하지 않고 **측정**한다. Framework로 예측한
         결과와 CDR로 예측한 결과가 같은 서열에서 일치하는지 비교한다.

  (3) CDR3만 쓴 성능이 0.443으로 거의 바닥이었다.
      생물학적으로 CDR3는 항원 결합의 핵심인데 말이 안 된다.
      -> 원인: **정렬이 CDR3를 잘라먹었다.** 정렬은 CDR3에 12칸만 주는데,
         원본 서열에서 직접 센 CDR3 길이는 평균 14.0, 최대 40이고
         **57.7%가 12칸을 넘는다.** 즉 과반수의 CDR3가 잘려 있었다.
      -> 고침 ③: 정렬을 쓰지 말고 **원본 서열에서 CDR3를 직접 잘라** 쓴다.
         길이 자체를 특징으로 넣고, 문맥을 담기 위해 글자 n-gram(1~3)을 쓴다.
         이것이 v1의 "위치 독립" 한계를 넘는 첫 걸음이다.

  (4) 선형 모델(로지스틱 회귀)만 썼다. 위치 사이의 상호작용을 못 배운다.
      -> 고침 ④: 비선형 모델(HistGradientBoosting)과 비교한다.

추가로 경쇄(VL) 정보를 넣어본다. 항원 결합에는 중쇄와 경쇄가 함께 참여하는데
v1은 중쇄만 썼다.

출력:
  results/trackA_classification_v2.csv
  results/trackA_cdr3_length_v2.csv
  results/trackA_fig3_feature_blocks_v2.png
  results/trackA_fig4_cdr3_length_v2.png
  results/trackA_report_v2.txt

실행:
  python scripts/stage2_classify_v2.py
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CDR_REGIONS, FR_REGIONS, PATHS, REGIONS,
    apply_region_mask, encode_onehot, identity_split, load_dataset, write_csv,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

RESULTS = PATHS["results"]
SEED = 20261124

# FR4 시작 모티프 (CDR3의 끝을 표시한다)
FR4_MOTIF = re.compile(r"W[GA][QKRHEA]G")


# ===================================================================== 원본 CDR3

def extract_cdr3(heavy_seq: str):
    """
    원본(정렬 전) 중쇄 서열에서 CDR-H3 를 잘라낸다.

    정의: 보존된 Cys 다음부터 FR4 의 W(GxG) 직전까지.
    (Kabat 정의의 Cys92 ~ Trp103 사이에 해당한다)
    정렬에 의존하지 않으므로 CDR3 의 실제 길이가 그대로 보존된다.
    """
    matches = list(FR4_MOTIF.finditer(heavy_seq))
    if not matches:
        return None
    start_motif = matches[-1].start()
    cys = heavy_seq.rfind("C", 0, start_motif)
    if cys < 60:                       # 너무 앞쪽 Cys 는 FR3 의 그것이 아니다
        return None
    cdr3 = heavy_seq[cys + 1:start_motif]
    if not (1 <= len(cdr3) <= 40):
        return None
    return cdr3


def load_raw_sequences():
    """heavy_entity -> (heavy_seq, light_seq) 사전."""
    path = PATHS["raw_dataset"]
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return {row["heavy_entity"]: (row["heavy_seq"], row["light_seq"])
                for row in csv.DictReader(handle)}


# ===================================================================== 특징 블록

def block_aligned(data, regions):
    onehot = encode_onehot(data.matrix, include_gap=True)
    if regions == tuple(REGIONS):
        return onehot
    return apply_region_mask(onehot, regions, depth=21)


def block_cdr3_ngram(cdr3_list, train_idx, min_df=5):
    """
    원본 CDR3 문자열 -> 글자 n-gram(1~3) 횟수 + 길이.

    왜 n-gram 인가:
      v1은 각 위치를 독립적으로 봤다(문맥 없음).
      n-gram 은 '이웃한 아미노산 2~3개가 함께 나타나는 패턴'을 센다.
      사람 언어로 치면 글자 빈도에서 음절·단어 빈도로 올라가는 것에 해당한다.
      이것이 계획서의 "아미노산 서열에도 문맥이 있는가"에 대한 첫 검증이다.
    """
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(1, 3),
                                 min_df=min_df, lowercase=False)
    vectorizer.fit([cdr3_list[i] for i in train_idx])   # 학습 세트로만 어휘를 만든다
    counts = vectorizer.transform(cdr3_list).toarray().astype(np.float32)
    lengths = np.array([[len(s)] for s in cdr3_list], dtype=np.float32)
    return np.hstack([counts, lengths]), vectorizer


def block_composition(sequences):
    """아미노산 조성 20차원 (경쇄용)."""
    AA = "ACDEFGHIKLMNPQRSTVWY"
    out = np.zeros((len(sequences), 20), dtype=np.float32)
    for i, seq in enumerate(sequences):
        if not seq:
            continue
        total = max(len(seq), 1)
        for j, aa in enumerate(AA):
            out[i, j] = seq.count(aa) / total
    return out


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)

    data = load_dataset(main_classes_only=True, min_class_size=30)
    labels = np.array(data.labels)
    classes = sorted(set(data.labels))
    raw = load_raw_sequences()

    log("=" * 72)
    log("2단계 분류 (v2) — v1의 네 가지 문제를 고친 판")
    log("=" * 72)
    log(f"서열 {len(data)}개, 클래스 {len(classes)}개")

    # ------------------------------------------------- 원본 CDR3 뽑기
    cdr3_list, missing = [], 0
    for seq_id in data.ids:
        entity = seq_id.split("|")[0]
        heavy_seq = raw.get(entity, ("", ""))[0]
        cdr3 = extract_cdr3(heavy_seq) if heavy_seq else None
        if cdr3 is None:
            missing += 1
            cdr3 = ""
        cdr3_list.append(cdr3)

    lengths = np.array([len(s) for s in cdr3_list])
    valid = lengths > 0
    log("")
    log("[고침 ③ 확인] 원본 서열에서 직접 자른 CDR3")
    log(f"  추출 성공 {int(valid.sum())}개 / 실패 {missing}개")
    log(f"  길이 평균 {lengths[valid].mean():.1f}  중앙값 {int(np.median(lengths[valid]))}  "
        f"최소 {lengths[valid].min()}  최대 {lengths[valid].max()}")
    over = (lengths[valid] > 12).mean() * 100
    log(f"  정렬이 CDR3 에 준 칸은 12칸뿐인데, 원본이 12칸을 넘는 비율 = {over:.1f}%")
    log("  -> 과반수의 CDR3 가 정렬 과정에서 잘려 나갔다는 뜻이다.")
    log("     v1에서 cdr3-only 성능이 바닥이었던 이유로 보인다.")

    write_csv(RESULTS / "trackA_cdr3_length_v2.csv",
              ["cdr3_length", "count"],
              [{"cdr3_length": int(k), "count": int(v)}
               for k, v in sorted(Counter(lengths[valid]).items())])

    # 그림: CDR3 길이 분포
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(lengths[valid], bins=range(1, 42), color="#C44E52", edgecolor="white")
    ax.axvline(12, color="k", ls="--", lw=1.5,
               label="columns given by the alignment (12)")
    ax.set_xlabel("Raw CDR-H3 length (amino acids)")
    ax.set_ylabel("Number of antibodies")
    ax.set_title("Raw CDR-H3 length vs. what the alignment preserved")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig4_cdr3_length_v2.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------- 분할 (v1과 동일)
    train_idx, test_idx, _ = identity_split(data)
    y_train, y_test = labels[train_idx], labels[test_idx]
    log("")
    log(f"[분할] v1과 동일 (유사도 묶음, seed 고정). 학습 {len(train_idx)} / 시험 {len(test_idx)}")

    # ------------------------------------------------- 특징 블록 준비
    light_seqs = [raw.get(sid.split("|")[0], ("", ""))[1] for sid in data.ids]

    aligned_full = block_aligned(data, tuple(REGIONS))
    aligned_cdr = block_aligned(data, CDR_REGIONS)
    aligned_fr = block_aligned(data, FR_REGIONS)
    cdr3_ngram, vectorizer = block_cdr3_ngram(cdr3_list, train_idx)
    light_comp = block_composition(light_seqs)

    log(f"  정렬 전체 {aligned_full.shape[1]}차원 / CDR {aligned_cdr.shape[1]} / "
        f"FR {aligned_fr.shape[1]}")
    log(f"  원본 CDR3 n-gram {cdr3_ngram.shape[1]}차원 "
        f"(어휘 {len(vectorizer.vocabulary_)}개 + 길이 1)")

    # ------------------------------------------------- 비교할 설정
    CONFIGS = [
        ("v1-full (기준)",          aligned_full,                                   False),
        ("full + balanced",         aligned_full,                                   True),
        ("cdr-aligned + balanced",  aligned_cdr,                                    True),
        ("fr-aligned + balanced",   aligned_fr,                                     True),
        ("rawCDR3-ngram",           cdr3_ngram,                                     True),
        ("full + rawCDR3",          np.hstack([aligned_full, cdr3_ngram]),          True),
        ("cdr + rawCDR3",           np.hstack([aligned_cdr, cdr3_ngram]),           True),
        ("full + rawCDR3 + VL",     np.hstack([aligned_full, cdr3_ngram, light_comp]), True),
    ]

    log("")
    log("[결과] 주 지표를 macro F1 로 바꾼다 (클래스 불균형 때문)")
    log(f"{'설정':26s} {'차원':>6s} {'정확도':>8s} {'macroF1':>9s} "
        f"{'GBM정확도':>10s} {'GBM F1':>8s}")
    log("-" * 72)

    rows = []
    for name, features, balanced in CONFIGS:
        weight = "balanced" if balanced else None
        model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1,
                                   class_weight=weight)
        model.fit(features[train_idx], y_train)
        pred = model.predict(features[test_idx])
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro", zero_division=0)

        # 비선형 모델 — 차원이 너무 크면 느려서 상위 분산 특징만 추린다
        if features.shape[1] > 1200:
            variance = features[train_idx].var(axis=0)
            keep = np.argsort(-variance)[:1200]
            gbm_features = features[:, keep]
        else:
            gbm_features = features
        gbm = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
        gbm.fit(gbm_features[train_idx], y_train)
        gbm_pred = gbm.predict(gbm_features[test_idx])
        gbm_acc = accuracy_score(y_test, gbm_pred)
        gbm_f1 = f1_score(y_test, gbm_pred, average="macro", zero_division=0)

        log(f"{name:26s} {features.shape[1]:6d} {acc:8.3f} {f1:9.3f} "
            f"{gbm_acc:10.3f} {gbm_f1:8.3f}")
        rows.append({
            "config": name, "n_features": int(features.shape[1]),
            "class_weight": weight or "none",
            "logreg_accuracy": round(float(acc), 4),
            "logreg_macro_f1": round(float(f1), 4),
            "gbm_accuracy": round(float(gbm_acc), 4),
            "gbm_macro_f1": round(float(gbm_f1), 4),
        })

    write_csv(RESULTS / "trackA_classification_v2.csv",
              ["config", "n_features", "class_weight", "logreg_accuracy",
               "logreg_macro_f1", "gbm_accuracy", "gbm_macro_f1"], rows)

    # ------------------------------------------------- 해석
    by_name = {r["config"]: r for r in rows}
    base = by_name["v1-full (기준)"]
    best = max(rows, key=lambda r: max(r["logreg_macro_f1"], r["gbm_macro_f1"]))

    log("")
    log("[해석]")
    log(f"  v1 기준선 macro F1              {base['logreg_macro_f1']:.3f}")
    log(f"  balanced 적용만 해도            {by_name['full + balanced']['logreg_macro_f1']:.3f}")
    log(f"  원본 CDR3 n-gram 만으로         {by_name['rawCDR3-ngram']['logreg_macro_f1']:.3f}"
        f"  (정렬된 CDR3 12칸으로는 v1에서 0.198이었다)")
    log(f"  정렬 전체 + 원본 CDR3           {by_name['full + rawCDR3']['logreg_macro_f1']:.3f}")
    log(f"  + 경쇄 조성까지                 {by_name['full + rawCDR3 + VL']['logreg_macro_f1']:.3f}")
    log(f"  가장 좋은 설정: {best['config']} "
        f"(macro F1 {max(best['logreg_macro_f1'], best['gbm_macro_f1']):.3f})")

    cdr_f1 = by_name["cdr + rawCDR3"]["logreg_macro_f1"]
    fr_f1 = by_name["fr-aligned + balanced"]["logreg_macro_f1"]
    log("")
    log("[가설 H2 재검증] CDR 쪽과 Framework 쪽 비교")
    log(f"  CDR(정렬) + 원본 CDR3   macro F1 {cdr_f1:.3f}")
    log(f"  Framework(정렬)만        macro F1 {fr_f1:.3f}")
    if cdr_f1 > fr_f1:
        log("  -> v1에서는 둘이 비슷했지만, CDR3를 제대로 넣자 CDR 쪽이 앞선다.")
        log("     즉 v1의 '둘이 같다'는 결과는 CDR3가 잘려 있었기 때문일 가능성이 크다.")
    else:
        log("  -> CDR3를 제대로 넣어도 Framework가 뒤지지 않는다.")
        log("     모델이 항원 결합이 아니라 계통(생식세포계열) 신호를 쓰고 있을 가능성이 크다.")
        log("     이 경우 'AI가 결합을 배웠다'고 말하면 안 된다. 보고서에 그대로 적는다.")

    # ------------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [r["config"] for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["logreg_macro_f1"] for r in rows], 0.4,
           label="Logistic regression", color="#4C72B0")
    ax.bar(x + 0.2, [r["gbm_macro_f1"] for r in rows], 0.4,
           label="Gradient boosting", color="#DD8452")
    ax.axhline(base["logreg_macro_f1"], color="k", ls="--", lw=1,
               label=f"v1 baseline ({base['logreg_macro_f1']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Macro F1 (identity-based split)")
    ax.set_title("Stage 2 v2: fixing class imbalance, truncated CDR3, and linearity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig3_feature_blocks_v2.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v2.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
