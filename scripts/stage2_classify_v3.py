"""
2단계 분류 (v3) — v2가 남긴 "찜찜한 결과"의 정체를 규명한다.

v2에서 성능은 올랐다 (macro F1 0.277 -> 0.354). 그런데 설명이 안 되는 결과가 남았다.

  ★ 항원과 물리적으로 닿지도 않는 Framework 82자리만 써도 macro F1 0.280이 나온다.

  왜 이상한가:
    항체가 항원에 달라붙는 부분은 CDR이다(1단계에서 CDR 엔트로피가 2.40배 높았던
    이유도 이것이다). Framework는 항체의 '손잡이'에 해당하는 골격이라
    어느 항원에 붙는지와 상관이 없어야 한다.

  의심되는 설명 (가설 H2-b, '계통 암기' 가설):
    항체는 생식세포계열(germline) 유전자에서 만들어지고, Framework는 거의 그
    유전자 그대로 남는다. 그래서 Framework는 '어느 유전자에서 왔는가'의 지문이다.
    한편 어떤 항원을 연구하는 연구실들은 비슷한 항체를 반복해서 구조로 풀어
    PDB에 올린다. 그러면 데이터 안에서 '계통'과 '항원'이 엉켜 있게 되고(교란),
    모델은 결합을 배우지 않고도 Framework 지문만 외워서 항원을 맞힐 수 있다.

v3은 성능을 올리는 판이 아니다. **점수가 안 올라도 성공인 판**이다.
위 가설이 맞는지 틀리는지를 통제 실험으로 가리는 것이 목적이다.

────────────────────────────────────────────────────────────────────────
실험 1. 계통과 항원이 실제로 엉켜 있는가? (모델 없이 측정)
    Framework만으로 서열을 묶고(= 계통 집단), 그 묶음이 항원 라벨을 얼마나
    설명하는지 조정 상호정보량(AMI)으로 센다. CDR으로 묶은 경우와 비교한다.
    AMI는 묶음 수가 많아져서 우연히 올라가는 효과를 보정해 주므로,
    묶음 수가 다른 FR과 CDR을 견줄 수 있다.

실험 2. ★ 핵심 — 계통을 통제하면 Framework 신호가 사라지는가?
    v2까지는 '전체 서열 유사도'로 학습/시험을 나눴다. 이러면 비슷한 Framework를
    가진 항체가 양쪽에 걸쳐 들어갈 수 있고, 모델은 Framework 지문을 외워서
    시험 세트를 맞힐 수 있다.
    v3에서는 **Framework 유사도로 묶어서 나눈다.** 시험 세트에는 학습 세트와
    비슷한 Framework가 하나도 없게 만든다.

      - 계통 암기 가설이 맞다면: Framework-only 성능이 최빈 클래스 수준으로 무너진다.
      - 가설이 틀리다면: Framework-only 성능이 그대로 남는다
        (= Framework에 정말로 결합과 관련된 정보가 있다는 뜻이 된다).

    어느 쪽이 나와도 보고서에 쓸 답이 된다.

실험 3. 가설 H3 직접 검증 — 영역을 구분해 알려주면 더 잘 배우는가?
    이것이 이 탐구의 연구 질문 본문이다. 아직 한 번도 직접 시험하지 않았다.
    CDR 위치의 특징값에 가중치 w를 곱하고(FR은 1로 둔다) w를 바꿔가며 성능을 본다.
    선형 모델(L2 규제)에서 어떤 블록을 키우는 것은 "이쪽을 더 믿어라"라고
    알려주는 것과 같다.
    ★ 주의: 결정트리(GBM)는 특징값의 크기에 영향받지 않으므로(스케일 불변)
      가중치를 줘도 결과가 바뀌지 않아야 한다. 이것도 확인해서 같이 보고한다.

실험 4. 경쇄(VL)를 조성이 아니라 정렬 위치로 넣는다.
    v2에서 경쇄 조성 20차원을 넣었더니 성능이 전혀 안 올랐다(0.351 -> 0.351).
    조성은 위치 정보를 다 버리는 거친 표현이므로, 중쇄와 같은 방식으로
    VL을 잘라서 정렬한 뒤 위치별 원-핫으로 넣어 다시 시험한다.

출력:
  results/trackA_v3_confound.csv        실험 1 (AMI 곡선)
  results/trackA_v3_split_control.csv   실험 2 (분할 방식 x 특징 블록)
  results/trackA_v3_region_weight.csv   실험 3 (가중치 스윕)
  results/trackA_v3_light_chain.csv     실험 4 (경쇄 표현 비교)
  results/trackA_fig5_split_control_v3.png
  results/trackA_fig6_region_weight_v3.png
  results/trackA_report_v3.txt

실행:
  python scripts/stage2_classify_v3.py
"""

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
    AA20, CDR_REGIONS, FR_REGIONS, PATHS, REGIONS,
    apply_region_mask, cluster_by_identity, encode_onehot, identity_matrix_chunked,
    identity_split, load_dataset, region_mask, write_csv,
)
from stage2_classify_v2 import (  # noqa: E402
    block_cdr3_ngram, block_composition, extract_cdr3, load_raw_sequences,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, adjusted_mutual_info_score, f1_score,
)

RESULTS = PATHS["results"]
SEED = 20261124

# 계통(Framework)으로 묶을 때 쓰는 동일성 기준.
# 사전 조사: FR 82자리의 쌍별 평균 동일성은 0.662이고,
#            0.8 -> 116묶음, 0.9 -> 467묶음이 나온다.
# 0.8을 주 기준으로 쓰고(묶음이 가장 크고 통제가 가장 엄격하다), 0.9도 함께 본다.
FR_THRESHOLDS = (0.8, 0.9)

# 경쇄 VL 끝 보존 모티프 (kappa: FGQGTKVEIK / lambda: FGGGTKLTVL)
VL_FR4_MOTIF = re.compile(r"FG[GQAEKSP]G")
VL_FR4_TAIL = 10
VL_MIN, VL_MAX = 85, 135


# ===================================================================== 공통 도구

def split_by_cluster(cluster, n, test_fraction=0.25, seed=SEED):
    """
    주어진 묶음 번호 배열을 기준으로 학습/시험을 나눈다.
    common.identity_split() 과 같은 규칙이지만, 묶는 기준을 바꿔 쓸 수 있게 한
    것이다 (여기서는 Framework 유사도로 묶은 결과를 넣는다).
    """
    rng = np.random.default_rng(seed)
    cluster_ids = np.unique(cluster)
    rng.shuffle(cluster_ids)
    target = int(n * test_fraction)
    test_clusters, count = set(), 0
    for cid in cluster_ids:
        if count >= target:
            break
        test_clusters.add(int(cid))
        count += int((cluster == cid).sum())
    test_index = np.array([i for i in range(n) if cluster[i] in test_clusters])
    train_index = np.array([i for i in range(n) if cluster[i] not in test_clusters])
    return train_index, test_index


def evaluate(features, labels, train_idx, test_idx, use_gbm=False,
             gbm_max_features=1200):
    """macro F1 과 정확도를 돌려준다. 모든 실험이 같은 방식으로 재야 비교가 된다."""
    y_train, y_test = labels[train_idx], labels[test_idx]
    model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1,
                               class_weight="balanced")
    model.fit(features[train_idx], y_train)
    pred = model.predict(features[test_idx])
    out = {
        "logreg_accuracy": float(accuracy_score(y_test, pred)),
        "logreg_macro_f1": float(f1_score(y_test, pred, average="macro",
                                          zero_division=0)),
        "gbm_accuracy": None,
        "gbm_macro_f1": None,
    }
    if use_gbm:
        if features.shape[1] > gbm_max_features:
            variance = features[train_idx].var(axis=0)
            keep = np.argsort(-variance)[:gbm_max_features]
            gbm_features = features[:, keep]
        else:
            gbm_features = features
        gbm = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
        gbm.fit(gbm_features[train_idx], y_train)
        gbm_pred = gbm.predict(gbm_features[test_idx])
        out["gbm_accuracy"] = float(accuracy_score(y_test, gbm_pred))
        out["gbm_macro_f1"] = float(f1_score(y_test, gbm_pred, average="macro",
                                             zero_division=0))
    return out


def majority_baseline(labels, train_idx, test_idx):
    """학습 세트의 최빈 클래스를 전부 찍었을 때의 점수 (바닥선)."""
    top = Counter(labels[train_idx]).most_common(1)[0][0]
    pred = np.full(len(test_idx), top, dtype=object)
    return {
        "label": top,
        "accuracy": float(accuracy_score(labels[test_idx], pred)),
        "macro_f1": float(f1_score(labels[test_idx], pred, average="macro",
                                   zero_division=0)),
    }


# ===================================================================== 경쇄 정렬

def trim_vl(seq):
    """경쇄 서열에서 가변영역(VL)만 자른다. 중쇄의 trim_vh 와 같은 발상."""
    if not seq:
        return None
    matches = list(VL_FR4_MOTIF.finditer(seq))
    if not matches:
        return None
    end = matches[-1].start() + VL_FR4_TAIL
    vl = seq[:end]
    if not (VL_MIN <= len(vl) <= VL_MAX):
        return None
    return vl


def align_vl(vl_list):
    """
    VL 들을 기준 서열 좌표에 투영한다 (prepare_vh_v1.py 와 같은 방식).
    기준에 없는 삽입은 버리므로 CDR-L3 길이 차이는 가려진다 — 중쇄와 같은 한계다.
    """
    from Bio.Align import PairwiseAligner, substitution_matrices

    present = [v for v in vl_list if v]
    if not present:
        return None, 0
    # 기준 서열: 길이 중앙값에 가장 가까운 것
    target = int(np.median([len(v) for v in present]))
    reference = min(present, key=lambda v: (abs(len(v) - target), v))

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    aligned, ok = [], 0
    for vl in vl_list:
        if not vl:
            aligned.append("-" * len(reference))
            continue
        pair = aligner.align(reference, vl)[0]
        projected = [s if s != "-" else "-"
                     for r, s in zip(pair[0], pair[1]) if r != "-"]
        aligned.append("".join(projected))
        ok += 1
    return aligned, ok


def onehot_strings(sequences):
    """정렬된 문자열 리스트 -> (n, L*21) 원-핫."""
    index = {aa: i for i, aa in enumerate(AA20)}
    length = max(len(s) for s in sequences)
    matrix = np.full((len(sequences), length), 20, dtype=np.uint8)
    for i, seq in enumerate(sequences):
        for j, char in enumerate(seq[:length]):
            matrix[i, j] = index.get(char, 20)
    n, _ = matrix.shape
    out = np.zeros((n, length, 21), dtype=np.float32)
    rows = np.repeat(np.arange(n), length)
    cols = np.tile(np.arange(length), n)
    out[rows, cols, matrix.ravel()] = 1.0
    return out.reshape(n, length * 21)


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)

    data = load_dataset(main_classes_only=True, min_class_size=30)
    labels = np.array(data.labels)
    raw = load_raw_sequences()

    log("=" * 74)
    log("2단계 분류 (v3) — Framework 신호의 정체를 가리는 통제 실험")
    log("=" * 74)
    log(f"서열 {len(data)}개, 클래스 {len(sorted(set(data.labels)))}개")
    log("")
    log("v2가 남긴 문제: 항원과 닿지 않는 Framework 82자리만으로 macro F1 0.280.")
    log("가설 H2-b(계통 암기): 모델이 결합이 아니라 '어느 생식세포계열에서 왔는가'를")
    log("                      외워서 항원을 맞히고 있다.")

    # ---------------------------------------------------- 특징 블록 (v2와 동일)
    cdr3_list = []
    for seq_id in data.ids:
        entity = seq_id.split("|")[0]
        heavy = raw.get(entity, ("", ""))[0]
        cdr3_list.append((extract_cdr3(heavy) if heavy else None) or "")

    aligned_full = encode_onehot(data.matrix, include_gap=True)
    aligned_cdr = apply_region_mask(aligned_full, CDR_REGIONS, depth=21)
    aligned_fr = apply_region_mask(aligned_full, FR_REGIONS, depth=21)

    # =================================================================
    # 실험 1 — 계통과 항원이 엉켜 있는가 (모델 없이)
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 1] 계통(Framework)과 항원 라벨이 실제로 엉켜 있는가")
    log("=" * 74)
    log("방법: 영역별 서열 유사도로 묶고, 그 묶음이 항원 라벨을 얼마나 설명하는지")
    log("      조정 상호정보량(AMI)으로 센다. AMI는 0이면 무관, 1이면 완전히 일치.")
    log("      묶음 수가 많아서 우연히 오르는 효과를 보정하므로 FR과 CDR을 견줄 수 있다.")
    log("")
    log(f"{'기준 영역':10s} {'동일성 기준':>10s} {'묶음 수':>8s} {'AMI(묶음, 항원)':>16s}")
    log("-" * 74)

    confound_rows = []
    for region_name, regions in (("FR", FR_REGIONS), ("CDR", CDR_REGIONS),
                                 ("전체", tuple(REGIONS))):
        submatrix = data.matrix[:, region_mask(regions)]
        identity = identity_matrix_chunked(submatrix)
        upper = np.triu_indices(len(data), 1)
        mean_identity = float(identity[upper].mean())
        for threshold in (0.6, 0.7, 0.8, 0.9):
            cluster = cluster_by_identity(submatrix, threshold)
            n_clusters = int(len(np.unique(cluster)))
            ami = float(adjusted_mutual_info_score(labels, cluster))
            log(f"{region_name:10s} {threshold:10.2f} {n_clusters:8d} {ami:16.3f}")
            confound_rows.append({
                "region": region_name,
                "mean_pairwise_identity": round(mean_identity, 4),
                "identity_threshold": threshold,
                "n_clusters": n_clusters,
                "ami_cluster_vs_antigen": round(ami, 4),
            })

    write_csv(RESULTS / "trackA_v3_confound.csv",
              ["region", "mean_pairwise_identity", "identity_threshold",
               "n_clusters", "ami_cluster_vs_antigen"], confound_rows)

    fr_ami = max(r["ami_cluster_vs_antigen"] for r in confound_rows
                 if r["region"] == "FR")
    cdr_ami = max(r["ami_cluster_vs_antigen"] for r in confound_rows
                  if r["region"] == "CDR")
    log("")
    log(f"  FR 묶음의 최대 AMI  {fr_ami:.3f}")
    log(f"  CDR 묶음의 최대 AMI {cdr_ami:.3f}")
    if fr_ami > 0.05:
        log("  -> Framework만으로 묶어도 항원 라벨이 어느 정도 설명된다.")
        log("     즉 이 데이터에서 계통과 항원은 실제로 엉켜 있다(교란 존재).")
        log("     모델이 Framework로 항원을 맞히는 것은 '결합을 배웠다'는 증거가 아니다.")
    else:
        log("  -> Framework 묶음은 항원 라벨을 거의 설명하지 못한다. 교란은 약하다.")

    # =================================================================
    # 실험 2 — 계통을 통제한 분할 (핵심)
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 2] ★ 계통을 통제하면 Framework 신호가 사라지는가")
    log("=" * 74)

    blocks = {}
    splits = {}

    # (a) v2까지 쓴 분할: 전체 서열 유사도 기준
    train_v2, test_v2, _ = identity_split(data)
    splits["전체유사도(v2)"] = (train_v2, test_v2)

    # (b) Framework 유사도 기준 — 시험 세트에 비슷한 Framework가 없게 만든다
    fr_submatrix = data.matrix[:, region_mask(FR_REGIONS)]
    for threshold in FR_THRESHOLDS:
        fr_cluster = cluster_by_identity(fr_submatrix, threshold)
        train_fr, test_fr = split_by_cluster(fr_cluster, len(data))
        splits[f"FR묶음({threshold})"] = (train_fr, test_fr)

    for name, (train_idx, test_idx) in splits.items():
        base = majority_baseline(labels, train_idx, test_idx)
        log(f"  {name:18s} 학습 {len(train_idx):5d} / 시험 {len(test_idx):4d}   "
            f"최빈찍기 macro F1 {base['macro_f1']:.3f} (정확도 {base['accuracy']:.3f})")

    log("")
    log("각 분할에서 특징 블록별 macro F1 (로지스틱, class_weight=balanced):")
    log(f"{'특징 블록':26s}" + "".join(f"{k:>20s}" for k in splits))
    log("-" * 74)

    split_rows = []
    # n-gram 어휘는 각 분할의 학습 세트에서만 만들어야 한다 (누수 방지)
    for block_name in ("정렬 전체", "정렬 CDR만", "정렬 Framework만",
                       "원본 CDR3 n-gram", "CDR + 원본CDR3"):
        line = f"{block_name:26s}"
        row = {"feature_block": block_name}
        for split_name, (train_idx, test_idx) in splits.items():
            ngram, _ = block_cdr3_ngram(cdr3_list, train_idx)
            table = {
                "정렬 전체": aligned_full,
                "정렬 CDR만": aligned_cdr,
                "정렬 Framework만": aligned_fr,
                "원본 CDR3 n-gram": ngram,
                "CDR + 원본CDR3": np.hstack([aligned_cdr, ngram]),
            }
            scores = evaluate(table[block_name], labels, train_idx, test_idx)
            f1 = scores["logreg_macro_f1"]
            line += f"{f1:20.3f}"
            row[split_name] = round(f1, 4)
        log(line)
        split_rows.append(row)
        blocks[block_name] = None

    write_csv(RESULTS / "trackA_v3_split_control.csv",
              ["feature_block"] + list(splits), split_rows)

    # 해석
    by_block = {r["feature_block"]: r for r in split_rows}
    strict = f"FR묶음({FR_THRESHOLDS[0]})"
    fr_before = by_block["정렬 Framework만"]["전체유사도(v2)"]
    fr_after = by_block["정렬 Framework만"][strict]
    cdr_before = by_block["CDR + 원본CDR3"]["전체유사도(v2)"]
    cdr_after = by_block["CDR + 원본CDR3"][strict]
    floor = majority_baseline(labels, *splits[strict])["macro_f1"]

    log("")
    log("[실험 2 해석]")
    log(f"  Framework만:    {fr_before:.3f} -> {fr_after:.3f}  "
        f"(변화 {fr_after - fr_before:+.3f})")
    log(f"  CDR + 원본CDR3: {cdr_before:.3f} -> {cdr_after:.3f}  "
        f"(변화 {cdr_after - cdr_before:+.3f})")
    log(f"  통제 분할에서 최빈찍기 바닥선 = {floor:.3f}")
    log("")
    fr_drop = fr_before - fr_after
    cdr_drop = cdr_before - cdr_after
    if fr_drop > cdr_drop + 0.02:
        log("  -> 계통을 통제하자 Framework 쪽이 CDR 쪽보다 훨씬 많이 무너졌다.")
        log("     v2에서 보였던 Framework 신호의 상당 부분은 '계통 암기'였다는 뜻이다.")
        log("     가설 H2-b 지지.")
    elif fr_after > floor + 0.05:
        log("  -> 계통을 통제해도 Framework 가 바닥선보다 뚜렷이 높다.")
        log("     Framework 에 계통 암기만으로는 설명되지 않는 정보가 남아 있다.")
        log("     가설 H2-b 만으로는 설명되지 않는다 — 다른 교란을 더 찾아야 한다.")
    else:
        log("  -> Framework 성능이 바닥선 수준으로 내려왔다. 계통 암기로 설명된다.")
    log("")
    log("  ※ 주의: 이 통제 분할은 학습 세트를 더 어렵게 만들기 때문에 모든 블록의")
    log("    점수가 함께 내려간다. 따라서 절대값이 아니라 '얼마나 더 내려갔는가'와")
    log("    '바닥선과의 거리'를 봐야 한다.")

    # 그림 5
    fig, ax = plt.subplots(figsize=(10, 5))
    block_names = [r["feature_block"] for r in split_rows]
    labels_en = {
        "정렬 전체": "Aligned (all)",
        "정렬 CDR만": "Aligned CDR",
        "정렬 Framework만": "Aligned Framework",
        "원본 CDR3 n-gram": "Raw CDR3 n-gram",
        "CDR + 원본CDR3": "CDR + raw CDR3",
    }
    x = np.arange(len(block_names))
    width = 0.8 / len(splits)
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    splits_en = {"균": "whole-sequence identity (v2)"}   # 자리표시용
    def split_label(name):
        if name.startswith("전체유사도"):
            return "split: whole-sequence identity (v2)"
        return "split: framework cluster " + name.split("(")[-1].rstrip(")")

    for k, split_name in enumerate(splits):
        values = [by_block[b][split_name] for b in block_names]
        ax.bar(x + (k - (len(splits) - 1) / 2) * width, values, width,
               label=split_label(split_name), color=colors[k % len(colors)])
    ax.axhline(floor, color="k", ls="--", lw=1,
               label=f"majority baseline ({floor:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([labels_en[b] for b in block_names], rotation=20,
                       ha="right", fontsize=9)
    ax.set_ylabel("Macro F1")
    ax.set_title("Stage 2 v3: does the Framework signal survive a germline-controlled split?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig5_split_control_v3.png", dpi=150)
    plt.close(fig)

    # =================================================================
    # 실험 3 — 가설 H3: 영역별 가중치
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 3] 가설 H3 — CDR 쪽에 가중치를 더 주면 더 잘 배우는가")
    log("=" * 74)
    log("연구 질문 본문에 해당하는 실험이다.")
    log("정렬 전체 원-핫에서 CDR 위치의 값에만 w를 곱한다 (FR은 1 고정).")
    log("L2 규제가 걸린 선형 모델에서 블록을 키우는 것은 '이쪽을 더 믿어라'와 같다.")
    log("")

    cdr_positions = region_mask(CDR_REGIONS)
    weight_vector_base = np.repeat(cdr_positions.astype(np.float32), 21)

    ngram_v2split, _ = block_cdr3_ngram(cdr3_list, train_v2)

    log(f"{'w (CDR 가중치)':>14s} {'정렬만 macroF1':>16s} {'정렬+원본CDR3':>16s}")
    log("-" * 74)
    weight_rows = []
    for w in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        scale = np.where(weight_vector_base > 0, w, 1.0).astype(np.float32)
        weighted = aligned_full * scale
        only = evaluate(weighted, labels, train_v2, test_v2)["logreg_macro_f1"]
        withcdr3 = evaluate(np.hstack([weighted, ngram_v2split]),
                            labels, train_v2, test_v2)["logreg_macro_f1"]
        log(f"{w:14.2f} {only:16.3f} {withcdr3:16.3f}")
        weight_rows.append({
            "cdr_weight": w,
            "aligned_only_macro_f1": round(only, 4),
            "aligned_plus_rawcdr3_macro_f1": round(withcdr3, 4),
            "model": "logreg",
        })

    # 결정트리는 스케일 불변 — 가중치가 효과 없어야 한다. 이것도 확인한다.
    log("")
    log("  [대조] 결정트리(GBM)는 특징값 크기에 영향받지 않아야 한다:")
    for w in (1.0, 4.0):
        scale = np.where(weight_vector_base > 0, w, 1.0).astype(np.float32)
        scores = evaluate(aligned_full * scale, labels, train_v2, test_v2,
                          use_gbm=True)
        log(f"    w = {w:>4.1f}   GBM macro F1 {scores['gbm_macro_f1']:.3f}")
        weight_rows.append({
            "cdr_weight": w,
            "aligned_only_macro_f1": round(scores["gbm_macro_f1"], 4),
            "aligned_plus_rawcdr3_macro_f1": None,
            "model": "gbm",
        })

    write_csv(RESULTS / "trackA_v3_region_weight.csv",
              ["cdr_weight", "model", "aligned_only_macro_f1",
               "aligned_plus_rawcdr3_macro_f1"], weight_rows)

    logreg_rows = [r for r in weight_rows if r["model"] == "logreg"]
    baseline_w1 = next(r for r in logreg_rows if r["cdr_weight"] == 1.0)
    best_w = max(logreg_rows, key=lambda r: r["aligned_only_macro_f1"])
    log("")
    log("[실험 3 해석]")
    log(f"  w = 1 (영역 구분 없음)  macro F1 {baseline_w1['aligned_only_macro_f1']:.3f}")
    log(f"  가장 좋은 w = {best_w['cdr_weight']}      macro F1 "
        f"{best_w['aligned_only_macro_f1']:.3f}")
    gain = best_w["aligned_only_macro_f1"] - baseline_w1["aligned_only_macro_f1"]
    if gain > 0.01 and best_w["cdr_weight"] != 1.0:
        log(f"  -> CDR 쪽을 더 믿게 하면 {gain:+.3f} 만큼 올랐다. H3 지지(약하게).")
    else:
        log(f"  -> 가중치를 바꿔도 의미 있는 차이가 없다({gain:+.3f}). H3 기각 쪽.")
        log("     '영역을 구분해 알려주기'는 적어도 이 방식(선형 모델 + 블록 크기)으로는")
        log("     효과가 없다. 영역 정보를 더 적극적으로 쓰는 다른 방법이 필요하다.")

    # 그림 6
    fig, ax = plt.subplots(figsize=(8, 5))
    ws = [r["cdr_weight"] for r in logreg_rows]
    ax.plot(ws, [r["aligned_only_macro_f1"] for r in logreg_rows], "o-",
            color="#4C72B0", label="Aligned one-hot only")
    ax.plot(ws, [r["aligned_plus_rawcdr3_macro_f1"] for r in logreg_rows], "s-",
            color="#DD8452", label="Aligned + raw CDR3 n-gram")
    ax.axvline(1.0, color="k", ls=":", lw=1, label="w = 1 (no region hint)")
    ax.set_xscale("symlog", linthresh=0.25)
    ax.set_xlabel("Weight w applied to CDR positions (Framework fixed at 1)")
    ax.set_ylabel("Macro F1 (identity-based split)")
    ax.set_title("Hypothesis H3: does telling the model which region matters help?")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig6_region_weight_v3.png", dpi=150)
    plt.close(fig)

    # =================================================================
    # 실험 4 — 경쇄를 정렬 위치로
    # =================================================================
    log("")
    log("=" * 74)
    log("[실험 4] 경쇄(VL)를 조성이 아니라 정렬 위치로 넣으면 달라지는가")
    log("=" * 74)

    light_raw = [raw.get(sid.split("|")[0], ("", ""))[1] for sid in data.ids]
    light_vl = [trim_vl(s) or "" for s in light_raw]
    trimmed = sum(1 for v in light_vl if v)
    log(f"  경쇄 서열 있음 {sum(1 for s in light_raw if s)}개 / "
        f"VL 자르기 성공 {trimmed}개")

    aligned_vl, _ = align_vl(light_vl)
    light_rows = []
    if aligned_vl is None or trimmed < 100:
        log("  VL 자르기가 너무 많이 실패했다. 실험 4는 건너뛴다 (한계로 기록).")
    else:
        reference_length = len(aligned_vl[0])
        log(f"  VL 정렬 길이 {reference_length} (기준 서열 좌표)")
        vl_onehot = onehot_strings(aligned_vl)
        vl_composition = block_composition(light_vl)

        best_heavy = np.hstack([aligned_full, ngram_v2split])
        candidates = [
            ("중쇄만 (v2 최고)", best_heavy),
            ("+ 경쇄 조성 20차원 (v2 방식)", np.hstack([best_heavy, vl_composition])),
            ("+ 경쇄 정렬 원-핫 (v3 방식)", np.hstack([best_heavy, vl_onehot])),
            ("경쇄 정렬 원-핫만", vl_onehot),
        ]
        log("")
        log(f"{'설정':34s} {'차원':>7s} {'macroF1':>9s}")
        log("-" * 74)
        for name, features in candidates:
            scores = evaluate(features, labels, train_v2, test_v2)
            log(f"{name:34s} {features.shape[1]:7d} "
                f"{scores['logreg_macro_f1']:9.3f}")
            light_rows.append({
                "config": name,
                "n_features": int(features.shape[1]),
                "logreg_macro_f1": round(scores["logreg_macro_f1"], 4),
            })

        write_csv(RESULTS / "trackA_v3_light_chain.csv",
                  ["config", "n_features", "logreg_macro_f1"], light_rows)

        base_f1 = light_rows[0]["logreg_macro_f1"]
        comp_f1 = light_rows[1]["logreg_macro_f1"]
        aln_f1 = light_rows[2]["logreg_macro_f1"]
        log("")
        log("[실험 4 해석]")
        log(f"  중쇄만 {base_f1:.3f} / +조성 {comp_f1:.3f} / +정렬 원-핫 {aln_f1:.3f}")
        if aln_f1 > base_f1 + 0.01:
            log("  -> 경쇄를 위치별로 넣으면 도움이 된다. v2에서 안 올랐던 이유는")
            log("     경쇄 정보가 쓸모없어서가 아니라 '조성'이라는 표현이 거칠었기 때문이다.")
        else:
            log("  -> 위치별로 넣어도 오르지 않는다. v2의 결과가 표현 방식 탓이 아니었다.")
            log("     이 데이터(중쇄 기준으로 모은 PDB 구조)에서는 경쇄가 항원 분류에")
            log("     추가 정보를 주지 못한다고 보고한다.")

    # =================================================================
    log("")
    log("=" * 74)
    log("[v3 종합]")
    log("=" * 74)
    log(f"  1. 계통-항원 교란: FR 묶음의 AMI {fr_ami:.3f} (CDR {cdr_ami:.3f})")
    log(f"  2. 계통 통제 분할: Framework {fr_before:.3f} -> {fr_after:.3f}, "
        f"CDR+CDR3 {cdr_before:.3f} -> {cdr_after:.3f} (바닥선 {floor:.3f})")
    log(f"  3. H3 영역 가중치: w=1에서 {baseline_w1['aligned_only_macro_f1']:.3f}, "
        f"최고 w={best_w['cdr_weight']}에서 {best_w['aligned_only_macro_f1']:.3f}")
    if light_rows:
        log(f"  4. 경쇄 정렬 원-핫: {light_rows[0]['logreg_macro_f1']:.3f} -> "
            f"{light_rows[2]['logreg_macro_f1']:.3f}")
    log("")
    log("  ★ v3은 점수를 올리는 판이 아니다. v2의 0.354가 무엇을 근거로 한 점수였는지")
    log("    가리는 판이다. 위 결과를 근거로 보고서에서 '결합을 배웠다'고 쓸 수 있는지")
    log("    없는지를 결정한다.")

    (RESULTS / "trackA_report_v3.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
