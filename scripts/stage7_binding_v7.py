"""
v7 — 결합 예측 정확도를 더 민다. v4~v6 에 공통으로 있던 설계 결함 하나를 고친다.

★ 진단: 평균 풀링이 에피토프를 희석시키고 있었다.

  항원 길이는 중앙값 306잔기다. 그런데 항체가 실제로 붙는 자리(에피토프)는
  보통 15~25잔기뿐이다. v4~v6 은 항원 전체의 조성·임베딩을 **평균**해서 썼으므로

      길이 306 짜리 항원에서 에피토프 20잔기의 기여도 = 6.7%
      길이 600 짜리 항원에서는                        = 3.3%

  즉 모델에게 준 항원 정보의 93~97% 는 결합과 무관한 부분이었다.
  v6 에서 항체 쪽만 '파라토프 임베딩'으로 좁히고 **항원 쪽은 그대로 두었는데**,
  정작 희석이 심한 쪽은 항원이었다. (항체 VH 는 120잔기뿐이다.)

v7 에서 고치는 네 가지:

  ① **항원을 평균만 하지 않는다.**
     평균(mean) + 최대(max) + 표준편차(std) 세 가지로 요약한다.
     최대 풀링은 '어딘가에 이런 특징이 있다'를 살려 주므로, 긴 서열에서 묻히지 않는다.

  ② ★ **상보성 특징 (이번 판의 핵심)**
     항원 위를 9잔기 창으로 훑으면서, 각 창이 이 항체의 CDR3 와 얼마나
     '궁합이 맞는지' 점수를 매기고 **가장 잘 맞는 창의 점수**를 특징으로 쓴다.

       · 전하: 반대 전하끼리 끌린다      -> -(CDR3 전하) x (창 전하)
       · 소수성: 기름끼리 뭉친다          -> (CDR3 소수성) x (창 소수성)
       · 방향족: 벤젠 고리끼리 쌓인다      -> (CDR3 방향족) x (창 방향족)
       · 극성/수소결합, 크기 궁합

     왜 이것이 집단 간 일반화에 희망이 있는가:
       이것은 **물리 법칙**이다. 코로나 스파이크든 말라리아 단백질이든
       반대 전하가 끌리는 것은 같다. 반면 조성 평균이나 임베딩은
       "이 집단의 항원은 대개 이렇게 생겼다"에 기울기 쉽다.
       종류를 통째로 떼는 심판(B)에서 처음으로 넘을 가능성이 있는 특징이다.

  ③ **항체 임베딩을 영역별로 따로 요약한다.**
     v6 은 서열 전체를 한 번 평균했다. v7 은 FR / CDR1 / CDR2 / CDR3 를
     각각 평균해 이어 붙인다. 정보가 훨씬 덜 뭉개진다.

  ④ **음성 쌍을 양성당 3개씩 만든다 (학습에서만).**
     학습 신호가 3배 늘어난다. 시험은 1:1 로 유지해 이전 숫자와 비교 가능하게 한다.
     모든 항원이 양성 1번·음성 3번으로 **비율이 일정**하므로,
     한쪽만 보는 모델이 0.5 밖에 못 내는 설계는 그대로 유지된다.

심판은 전과 같다:
  (A) 미지의 항원 묶음   — v6 최고 0.705
  (B) 항원 종류 통째 제외 — v6 최고 0.525  ← 진짜 심판
대조 3종(항체만 / 항원만 / 라벨섞기)도 다시 확인한다.

출력:
  results/trackA_v7_binding.csv
  results/trackA_v7_controls.csv
  results/trackA_fig16_binding_v7.png
  results/trackA_report_v7.txt

실행:
  python scripts/stage7_binding_v7.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PATHS, REGIONS, write_csv  # noqa: E402
from stage2_lm_v5a_ngram import cdr_spans  # noqa: E402
from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402
from stage3_contacts_v1 import column_map, read_aligned_fasta  # noqa: E402
from stage4_binding_v4 import (  # noqa: E402
    composition, cross_product, group_split, make_negatives, physchem,
    reduced_composition,
)
from stage4_holdout_class_v4 import make_negatives_cluster_only  # noqa: E402
from stage6_combined_v6 import LoadedLM  # noqa: E402

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
ANTIBODY_LM = RESULTS / "v6_antibody_lm.joblib"
ANTIGEN_LM = RESULTS / "v6_antigen_lm.joblib"

PATCH = 9                   # 항원을 훑는 창 크기 (에피토프 한 조각에 해당)
TOP_PATCHES = 5             # 상위 몇 개 창의 평균도 함께 쓴다
ANTIGEN_LIMIT = 900         # v6 의 600 보다 늘린다 (최대 풀링은 희석되지 않으므로)
NEGATIVES_PER_POSITIVE = 3
EMBED_PCA_DIM = 16
SEEDS = (20261125, 20261126, 20261127)
HOLDOUT_SEEDS = (20261125, 20261126)
GBM_ITERS = 250
SEED = 20261125

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# 아미노산별 성질 표 (상보성 계산에 쓴다)
HYDROPATHY = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
              "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
              "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
              "Y": -1.3, "V": 4.2}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
          "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
          "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
          "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
AROMATIC = set("FWY")
POLAR = set("STNQYCH")

PROPERTY_NAMES = ("charge", "hydropathy", "aromatic", "polar", "volume")


def property_profile(sequence):
    """서열 -> (길이, 5) 잔기별 성질 배열."""
    out = np.zeros((len(sequence), 5), dtype=np.float32)
    for i, char in enumerate(sequence):
        out[i, 0] = CHARGE.get(char, 0.0)
        out[i, 1] = HYDROPATHY.get(char, 0.0)
        out[i, 2] = 1.0 if char in AROMATIC else 0.0
        out[i, 3] = 1.0 if char in POLAR else 0.0
        out[i, 4] = VOLUME.get(char, 120.0) / 100.0
    return out


def patch_profiles(sequence, patch=PATCH):
    """
    항원을 patch 잔기 창으로 훑어 각 창의 평균 성질을 구한다.
    돌려주는 값: (창 개수, 5)
    누적합을 써서 빠르게 계산한다 (서열이 길어 반복문으로는 느리다).
    """
    profile = property_profile(sequence)
    if len(profile) < patch:
        return profile.mean(axis=0, keepdims=True)
    cumulative = np.vstack([np.zeros((1, 5), dtype=np.float32),
                            np.cumsum(profile, axis=0)])
    return (cumulative[patch:] - cumulative[:-patch]) / patch


def complementarity_features(antibody_property, antigen_patches):
    """
    ★ 상보성 특징.
    항체 CDR3 의 성질 벡터와 항원 각 창의 성질 벡터로 '궁합 점수'를 만들고,
    가장 잘 맞는 창의 점수와 상위 몇 개의 평균을 특징으로 돌려준다.

    궁합의 정의 (물리적 근거):
      전하   : 반대 전하끼리 끌린다      -> -(q_ab * q_patch)
      소수성 : 기름끼리 뭉친다           ->  h_ab * h_patch
      방향족 : 벤젠 고리끼리 쌓인다       ->  a_ab * a_patch
      극성   : 수소결합 짝이 맞는다       ->  p_ab * p_patch
      크기   : 크기가 비슷하면 잘 맞물린다 -> -|v_ab - v_patch|
    """
    charge_term = -(antibody_property[0] * antigen_patches[:, 0])
    hydro_term = antibody_property[1] * antigen_patches[:, 1]
    aromatic_term = antibody_property[2] * antigen_patches[:, 2]
    polar_term = antibody_property[3] * antigen_patches[:, 3]
    volume_term = -np.abs(antibody_property[4] - antigen_patches[:, 4])

    terms = np.vstack([charge_term, hydro_term, aromatic_term, polar_term,
                       volume_term])                      # (5, 창 개수)
    total = terms.sum(axis=0)

    features = []
    for row in terms:
        features.append(row.max())
        features.append(row.min())
        order = np.argsort(-row)[:TOP_PATCHES]
        features.append(row[order].mean())
    features.append(total.max())
    features.append(total.mean())
    features.append(total.std())
    best = int(np.argmax(total))
    features.extend(antigen_patches[best].tolist())        # 최적 창 자체의 성질
    features.append(best / max(len(antigen_patches), 1))   # 최적 창의 상대 위치
    return np.array(features, dtype=np.float32)


def multi_pool(hidden):
    """임베딩을 평균·최대·표준편차 세 가지로 요약한다 (희석 방지)."""
    return np.concatenate([hidden.mean(axis=0), hidden.max(axis=0),
                           hidden.std(axis=0)]).astype(np.float32)


def region_pooled(lm, aligned):
    """항체 임베딩을 FR / CDR1 / CDR2 / CDR3 로 나눠 각각 평균한 뒤 이어 붙인다."""
    sequence, _ = column_map(aligned)
    hidden, index = lm.positions(sequence)
    if hidden is None:
        return np.zeros(lm.dimension * 5, dtype=np.float32)
    spans = cdr_spans(sequence)
    labels = np.array(["FR"] * len(sequence), dtype=object)
    for name, (start, end) in spans.items():
        labels[start:min(end, len(sequence))] = name
    blocks = [hidden.mean(axis=0)]
    for name in ("FR", "CDR1", "CDR2", "CDR3"):
        keep = [i for i, position in enumerate(index)
                if position < len(labels) and labels[position] == name]
        blocks.append(hidden[keep].mean(axis=0) if keep
                      else np.zeros(lm.dimension, dtype=np.float32))
    return np.concatenate(blocks).astype(np.float32)


def make_multi_negatives(antigen_cluster, antigen_class, rng, count,
                         class_constrained=True):
    """양성당 count 개의 음성 짝을 만든다. 각각 독립적인 짝 바꾸기다."""
    partners = []
    for _ in range(count):
        if class_constrained:
            partner, _ = make_negatives(antigen_cluster, antigen_class, rng)
        else:
            partner, _ = make_negatives_cluster_only(antigen_cluster, rng)
        partners.append(partner)
    return partners


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    for path in (ANTIBODY_LM, ANTIGEN_LM):
        if not path.exists():
            print(f"입력이 없다: {path}  (먼저 stage2_lm_v6_pretrain.py 실행)")
            return 1

    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["cdr3"]]
    aligned_of = read_aligned_fasta(PATHS["alignment"])

    log("=" * 74)
    log("v7 — 결합 예측 정확도 더 밀기")
    log("=" * 74)
    log(f"결합 쌍 {len(rows)}개")
    log("")
    log("★ 고친 설계 결함: 평균 풀링이 에피토프를 희석시키고 있었다.")
    lengths = np.array([len(r["antigen_seq"]) for r in rows])
    log(f"  항원 길이 중앙값 {int(np.median(lengths))}잔기, 평균 {lengths.mean():.0f}잔기")
    log(f"  에피토프는 보통 15~25잔기 -> 전체를 평균하면 기여도가 "
        f"{20 / np.median(lengths) * 100:.1f}% 로 묻힌다")
    log("  v4~v6 이 모두 이 문제를 안고 있었다. v6 은 항체 쪽만 좁히고 항원은 두었는데,")
    log("  정작 희석이 심한 쪽은 항원이었다 (항체 VH 는 120잔기뿐).")
    log("")
    log("고친 네 가지:")
    log("  ① 항원을 평균 + 최대 + 표준편차로 요약 (최대 풀링은 희석되지 않는다)")
    log(f"  ② ★ 상보성 특징 — 항원을 {PATCH}잔기 창으로 훑어 CDR3 와 궁합이")
    log("     가장 좋은 창의 점수를 쓴다. 전하·소수성·방향족·극성·크기 궁합.")
    log("     이것은 물리 법칙이므로 항원 종류가 바뀌어도 통할 가능성이 있다.")
    log("  ③ 항체 임베딩을 FR/CDR1/CDR2/CDR3 로 나눠 따로 요약")
    log(f"  ④ 학습용 음성을 양성당 {NEGATIVES_PER_POSITIVE}개 (시험은 1:1 유지)")

    antibody_lm = LoadedLM(ANTIBODY_LM)
    antigen_lm = LoadedLM(ANTIGEN_LM)

    cdr3 = [r["cdr3"] for r in rows]
    cdr1 = [r["cdr1"] for r in rows]
    cdr2 = [r["cdr2"] for r in rows]
    vh = [r["vh_seq"] for r in rows]
    entities = [r["heavy_entity"] for r in rows]
    ag_seqs = [r["antigen_seq"][:ANTIGEN_LIMIT] for r in rows]
    ag_cluster = np.array([int(r["antigen_cluster"]) for r in rows])
    ag_class = np.array([r["antigen_class"] for r in rows])

    # ---------------------------------------------- 항체 쪽 특징
    log("")
    log("특징 만들기...")
    ab_phys = np.vstack([np.hstack([physchem(c3), physchem(c1), physchem(c2),
                                    composition(v)])
                         for c3, c1, c2, v in zip(cdr3, cdr1, cdr2, vh)])
    ab_small = np.vstack([np.hstack([reduced_composition(c), physchem(c)])
                          for c in cdr3])

    region_cache = {}
    ab_region = []
    for entity, sequence in zip(entities, vh):
        if entity not in region_cache:
            aligned = aligned_of.get(entity)
            region_cache[entity] = (region_pooled(antibody_lm, aligned)
                                    if aligned is not None
                                    else np.zeros(antibody_lm.dimension * 5,
                                                  dtype=np.float32))
        ab_region.append(region_cache[entity])
    ab_region = np.vstack(ab_region)
    log(f"  항체: 성질 {ab_phys.shape[1]}차원 + 영역별 임베딩 {ab_region.shape[1]}차원")

    # CDR3 의 성질 벡터 (상보성 계산의 항체 쪽 입력)
    cdr3_property = np.vstack([property_profile(c).mean(axis=0) for c in cdr3])

    # ---------------------------------------------- 항원 쪽 특징
    antigen_cache_embed, antigen_cache_patch = {}, {}
    ag_embed, ag_patches_list = [], []
    for sequence in ag_seqs:
        if sequence not in antigen_cache_embed:
            hidden, _ = antigen_lm.positions(sequence)
            antigen_cache_embed[sequence] = (
                multi_pool(hidden) if hidden is not None
                else np.zeros(antigen_lm.dimension * 3, dtype=np.float32))
            antigen_cache_patch[sequence] = patch_profiles(sequence)
        ag_embed.append(antigen_cache_embed[sequence])
        ag_patches_list.append(antigen_cache_patch[sequence])
    ag_embed = np.vstack(ag_embed)
    ag_phys = np.vstack([np.hstack([physchem(s), composition(s)])
                         for s in ag_seqs])
    ag_small = np.vstack([np.hstack([reduced_composition(s), physchem(s)])
                          for s in ag_seqs])
    log(f"  항원: 성질 {ag_phys.shape[1]}차원 + 다중풀링 임베딩 "
        f"{ag_embed.shape[1]}차원 (평균+최대+표준편차)")

    # ---------------------------------------------- 상보성 특징 (쌍마다 달라진다)
    def complementarity(antibody_index, antigen_index):
        """(쌍 개수, 특징) 상보성 행렬. 항체와 항원을 짝지어 계산한다."""
        out = []
        for ab_i, ag_i in zip(antibody_index, antigen_index):
            out.append(complementarity_features(cdr3_property[ab_i],
                                                ag_patches_list[ag_i]))
        return np.vstack(out)

    sample = complementarity_features(cdr3_property[0], ag_patches_list[0])
    log(f"  상보성: {len(sample)}차원 (창 {PATCH}잔기, 상위 {TOP_PATCHES}개 평균 포함)")

    ab_cross_base = ab_small
    ag_cross_base = ag_small
    ab_embed_small = PCA(n_components=EMBED_PCA_DIM, random_state=SEED
                         ).fit_transform(ab_region)
    ag_embed_small = PCA(n_components=EMBED_PCA_DIM, random_state=SEED
                         ).fit_transform(ag_embed)

    # ---------------------------------------------- 설정
    # (이름, 항체블록, 항원블록, 교차 항체, 교차 항원, 상보성 사용)
    CONFIGS = [
        ("v6 재현 (기준)", ab_phys, ag_phys, ab_small, ag_small, False),
        ("+ 다중풀링 임베딩",
         np.hstack([ab_phys, ab_region]), np.hstack([ag_phys, ag_embed]),
         np.hstack([ab_small, ab_embed_small]),
         np.hstack([ag_small, ag_embed_small]), False),
        ("★ + 상보성만",
         ab_phys, ag_phys, ab_small, ag_small, True),
        ("★ 전부 (임베딩+상보성)",
         np.hstack([ab_phys, ab_region]), np.hstack([ag_phys, ag_embed]),
         np.hstack([ab_small, ab_embed_small]),
         np.hstack([ag_small, ag_embed_small]), True),
    ]

    def build(index, partners, ab_block, ag_block, ab_cross, ag_cross,
              use_complementarity, negatives):
        """양성 1개 + 음성 negatives 개로 특징과 라벨을 만든다."""
        feature_blocks, targets = [], []
        for stage, partner in enumerate([None] + partners[:negatives]):
            antigen_index = index if partner is None else index[partner]
            parts = [ab_block[index], ag_block[antigen_index],
                     cross_product(ab_cross[index], ag_cross[antigen_index])]
            if use_complementarity:
                parts.append(complementarity(index, antigen_index))
            feature_blocks.append(np.hstack(parts))
            targets.append(np.ones(len(index)) if partner is None
                           else np.zeros(len(index)))
        return np.vstack(feature_blocks), np.concatenate(targets)

    def evaluate(config, train_index, test_index, train_partners, test_partners,
                 seed, control=None, shuffle=False):
        """
        control="항체만" 이면 항원 쪽 정보를 전부 지운다.
        ★ 주의: 항원 블록만 지우는 것으로는 부족하다.
          교차 특징(항체x항원)과 상보성 특징에도 항원 정보가 들어 있으므로
          **교차용 항원 블록과 상보성까지 함께 꺼야** 진짜 대조가 된다.
          (처음 작성할 때 이 부분을 빠뜨려 대조 실험이 무력해질 뻔했다)
        """
        name, ab_block, ag_block, ab_cross, ag_cross, use_comp = config
        if control == "항체만":
            ag_block = np.zeros_like(ag_block)
            ag_cross = np.zeros_like(ag_cross)
            use_comp = False
        elif control == "항원만":
            ab_block = np.zeros_like(ab_block)
            ab_cross = np.zeros_like(ab_cross)
            use_comp = False
        x_train, y_train = build(train_index, train_partners, ab_block, ag_block,
                                 ab_cross, ag_cross, use_comp,
                                 NEGATIVES_PER_POSITIVE)
        x_test, y_test = build(test_index, test_partners, ab_block, ag_block,
                               ab_cross, ag_cross, use_comp, 1)
        scaler = StandardScaler().fit(x_train)
        x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
        if shuffle:
            rng = np.random.default_rng(seed)
            y_train = rng.permutation(y_train)
        gbm = HistGradientBoostingClassifier(max_iter=GBM_ITERS,
                                             learning_rate=0.08,
                                             max_leaf_nodes=31,
                                             l2_regularization=1.0,
                                             random_state=seed)
        gbm.fit(x_train, y_train)
        probability = gbm.predict_proba(x_test)[:, 1]
        # 선형 모델과 평균해 앙상블 (약간 더 안정적이다)
        linear = LogisticRegression(max_iter=2000, n_jobs=-1)
        linear.fit(x_train, y_train)
        blended = 0.7 * probability + 0.3 * linear.predict_proba(x_test)[:, 1]
        return (float(roc_auc_score(y_test, probability)),
                float(roc_auc_score(y_test, blended)))

    # =================================================================
    # 심판 A — 미지의 항원 묶음
    # =================================================================
    log("")
    log("=" * 74)
    log("[심판 A] 미지의 항원 묶음 (v6 최고 0.705)")
    log("=" * 74)
    log(f"{'설정':26s} {'GBM':>14s} {'앙상블':>14s}")
    log("-" * 60)

    binding_rows, results_a = [], {}
    for config in CONFIGS:
        name = config[0]
        gbm_scores, blend_scores = [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            train_mask, test_mask = group_split(ag_cluster, rng)
            train_index = np.where(train_mask)[0]
            test_index = np.where(test_mask)[0]
            train_partners = make_multi_negatives(
                ag_cluster[train_index], ag_class[train_index], rng,
                NEGATIVES_PER_POSITIVE)
            test_partners = make_multi_negatives(
                ag_cluster[test_index], ag_class[test_index], rng, 1)
            gbm_value, blend_value = evaluate(config, train_index, test_index,
                                              train_partners, test_partners, seed)
            gbm_scores.append(gbm_value)
            blend_scores.append(blend_value)
        mean, sd = float(np.mean(blend_scores)), float(np.std(blend_scores, ddof=1))
        results_a[name] = (mean, sd, float(np.mean(gbm_scores)))
        log(f"{name:26s} {np.mean(gbm_scores):10.3f}     {mean:8.3f}±{sd:.3f}")
        binding_rows.append({"test": "unseen_antigen_cluster", "config": name,
                             "gbm_roc_auc": round(float(np.mean(gbm_scores)), 4),
                             "ensemble_roc_auc": round(mean, 4),
                             "sd_roc_auc": round(sd, 4)})

    # =================================================================
    # 심판 B — 항원 종류 통째 제외
    # =================================================================
    log("")
    log("=" * 74)
    log("[심판 B] 항원 종류 통째 제외 (v6 최고 0.525)  ★ 진짜 심판")
    log("=" * 74)
    classes = [c for c in sorted(set(ag_class.tolist()))
               if c != "Other" and int((ag_class == c).sum()) >= 50]
    log(f"{'떼어낸 종류':20s}" + "".join(f"{n[:12]:>14s}" for n, *_ in CONFIGS))
    log("-" * 76)

    results_b = {name: [] for name, *_ in CONFIGS}
    for held in classes:
        test_index = np.where(ag_class == held)[0]
        train_index = np.where(ag_class != held)[0]
        line = f"{held:20s}"
        for config in CONFIGS:
            name = config[0]
            scores = []
            for seed in HOLDOUT_SEEDS:
                rng = np.random.default_rng(seed)
                train_partners = make_multi_negatives(
                    ag_cluster[train_index], ag_class[train_index], rng,
                    NEGATIVES_PER_POSITIVE, class_constrained=False)
                test_partners = make_multi_negatives(
                    ag_cluster[test_index], ag_class[test_index], rng, 1,
                    class_constrained=False)
                _, blend_value = evaluate(config, train_index, test_index,
                                          train_partners, test_partners, seed)
                scores.append(blend_value)
            mean = float(np.mean(scores))
            results_b[name].append(mean)
            line += f"{mean:14.3f}"
            binding_rows.append({"test": f"holdout_class:{held}", "config": name,
                                 "gbm_roc_auc": None,
                                 "ensemble_roc_auc": round(mean, 4),
                                 "sd_roc_auc": round(float(np.std(scores, ddof=1)), 4)})
        log(line)
    log("-" * 76)
    line = f"{'평균':20s}"
    for name, *_ in CONFIGS:
        line += f"{np.mean(results_b[name]):14.3f}"
        binding_rows.append({"test": "holdout_class:MEAN", "config": name,
                             "gbm_roc_auc": None,
                             "ensemble_roc_auc": round(float(np.mean(results_b[name])), 4),
                             "sd_roc_auc": None})
    log(line)

    write_csv(RESULTS / "trackA_v7_binding.csv",
              ["test", "config", "gbm_roc_auc", "ensemble_roc_auc", "sd_roc_auc"],
              binding_rows)

    # =================================================================
    # 대조 실험 재확인 — 설계가 새지 않았는지
    # =================================================================
    log("")
    log("=" * 74)
    log("[설계 점검] 상보성 특징을 넣어도 대조 3종이 0.5 를 지키는가")
    log("=" * 74)
    log("상보성은 항체와 항원을 함께 보는 특징이므로, 한쪽을 지우면 무력해져야 한다.")
    log("")
    best_config = CONFIGS[-1]
    control_rows = []
    rng = np.random.default_rng(SEED)
    train_mask, test_mask = group_split(ag_cluster, rng)
    train_index, test_index = np.where(train_mask)[0], np.where(test_mask)[0]
    train_partners = make_multi_negatives(ag_cluster[train_index],
                                          ag_class[train_index], rng,
                                          NEGATIVES_PER_POSITIVE)
    test_partners = make_multi_negatives(ag_cluster[test_index],
                                         ag_class[test_index], rng, 1)

    design_ok = True
    for label in ("항체만", "항원만"):
        _, value = evaluate(best_config, train_index, test_index,
                            train_partners, test_partners, SEED,
                            control=label)
        status = "정상" if abs(value - 0.5) <= 0.05 else "이상"
        if status == "이상":
            design_ok = False
        log(f"  {label:10s} AUC {value:.3f}  -> {status}")
        control_rows.append({"control": label, "roc_auc": round(value, 4),
                             "verdict": status})

    _, shuffled = evaluate(best_config, train_index, test_index,
                           train_partners, test_partners, SEED, shuffle=True)
    status = "정상" if abs(shuffled - 0.5) <= 0.05 else "이상"
    if status == "이상":
        design_ok = False
    log(f"  {'라벨섞기':10s} AUC {shuffled:.3f}  -> {status}")
    control_rows.append({"control": "라벨섞기", "roc_auc": round(shuffled, 4),
                         "verdict": status})
    write_csv(RESULTS / "trackA_v7_controls.csv",
              ["control", "roc_auc", "verdict"], control_rows)

    # =================================================================
    log("")
    log("=" * 74)
    log("[해석]")
    log("=" * 74)
    if not design_ok:
        log("  ★ 대조 중 0.5 를 벗어난 것이 있다. 아래 수치를 믿을 수 없다.")
    base_a = results_a["v6 재현 (기준)"][0]
    best_a_name, (best_a, best_a_sd, _) = max(results_a.items(),
                                              key=lambda t: t[1][0])
    base_b = float(np.mean(results_b["v6 재현 (기준)"]))
    best_b_name = max(results_b, key=lambda n: np.mean(results_b[n]))
    best_b = float(np.mean(results_b[best_b_name]))

    log(f"  (A) 기준 {base_a:.3f} -> 최고 {best_a:.3f}±{best_a_sd:.3f} "
        f"({best_a_name})   {best_a - base_a:+.3f}")
    log(f"  (B) 기준 {base_b:.3f} -> 최고 {best_b:.3f} "
        f"({best_b_name})   {best_b - base_b:+.3f}")
    log("")
    comp_only_b = float(np.mean(results_b["★ + 상보성만"]))
    log(f"  상보성만 넣은 경우 (B) = {comp_only_b:.3f}")
    if best_b > 0.56:
        log("  -> ★ 종류를 통째로 떼어도 0.56 을 넘었다. 물리 기반 상보성 특징이")
        log("     집단 간 일반화의 벽을 처음으로 넘었다. v4~v6 에서 못 한 일이다.")
    elif best_b > base_b + 0.02:
        log("  -> (B) 가 올랐다. 물리 기반 특징이 방향은 맞다는 신호다.")
        log("     다만 아직 '일반화한다'고 말할 수준은 아니다.")
    else:
        log("  -> (B) 는 여전히 오르지 않는다. 물리 기반 상보성으로도 못 넘었다.")
        log("     => 네 번째 실패다. 남은 설명은 과제 설계(섞어 만든 음성)와")
        log("        데이터 규모이며, 실제 비결합 실험 데이터 없이는 어렵다고 결론한다.")

    # ---------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [n for n, *_ in CONFIGS]
    labels_en = ["v6 baseline", "+ multi-pool embed", "+ complementarity",
                 "all combined"]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [results_a[n][0] for n in names], 0.4,
           yerr=[results_a[n][1] for n in names], capsize=3,
           label="(A) unseen antigen cluster", color="#4C72B0")
    ax.bar(x + 0.2, [float(np.mean(results_b[n])) for n in names], 0.4,
           label="(B) whole antigen class held out", color="#DD8452")
    ax.axhline(0.5, color="k", ls="--", lw=1.2, label="chance (0.500)")
    ax.axhline(0.705, color="#55A868", ls=":", lw=1.5, label="v6 best on (A) = 0.705")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_en, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.4, 0.85)
    ax.set_title("v7: epitope-aware pooling and physics-based complementarity")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig16_binding_v7.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v7.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
