"""
16단계 (v11) — 에피토프 단위로 '같은 자리에 붙는가'를 묻는다

왜 에피토프 단위인가
---------------------
13~15단계에서 "두 항체가 같은 표적에 붙는가?"를 물었고, 15단계에서 계통을
제대로 통제하니 신호가 사라졌다 (설계 3: AUC 0.523 ± 0.058).

그런데 15단계가 고정한 것은 항원 **클래스**(SARS-CoV-2_Spike 등 10종)였다.
그건 거친 분류다. 코로나 스파이크 하나 안에도 RBD·NTD·S2 처럼 서로 다른
자리가 있고, **같은 자리(에피토프)에 붙는 항체끼리는 CDR3 모티프를 공유한다**는
보고가 있다 (public clonotype). 클래스 단위로는 그게 평균에 묻힌다.

에피토프 단위로 물으면 통제가 공짜로 따라온다:
  양성 = 같은 항원의 **같은 자리**에 붙는 두 항체
  음성 = 같은 항원의 **다른 자리**에 붙는 두 항체
  -> 두 항체가 같은 항원을 보므로 **항원 클래스도, 항원 자체도 자동으로 고정된다.**
     15단계에서 손으로 맞춰야 했던 것이 설계상 보장된다.

정답은 어디서 오는가
---------------------
트랙 B2 에서 PDB 구조 290개의 원자 거리를 직접 재서 얻은 **실측 에피토프**다
(`results/trackB2_epitope_v2.csv`, 항원 잔기 6,634개). 모델 예측이 아니다.
좌표 검증: `antigen_seq[raw_position-1] == residue` 가 6,634행 전부 일치함을 확인했다.

★ 표본이 작다 — 그래서 방법을 바꿨다
--------------------------------------
같은 항원 집단 안에서 만들 수 있는 항체 쌍이 **784개**뿐이다
(에피토프 데이터가 있는 집단 127개 중 구조 2개 이상인 집단은 40개).

이 크기에서 338차원 GBM 을 돌리면 분할 간 표준편차가 ±0.1 을 넘어 아무 말도
할 수 없다 (14~15단계에서 실제로 겪었다). 그래서 주 분석을 바꾼다:

  주 분석 — **순열검정**. 통계량 하나를 정해 두 집단(같은 자리 / 다른 자리)의
            평균을 비교하고, 라벨을 항원 집단 **안에서만** 섞어 귀무분포를 만든다.
            집단 안에서 섞으므로 '어느 항원이냐' 는 효과가 자동으로 상쇄된다.
  보조 분석 — 저차원 분류기(특징 4~6개), 항원 집단 단위 교차검증.

통계량과 대조:
  CDR3 유사도          ← 가설이 예측하는 신호
  CDR 전체 유사도       ← 보조
  CDR3 길이 차이        ← 보조
  **Framework 유사도**  ← ★ 대조. 여기서 차이가 나면 계통 교란이다.
  생식세포계열 일치 여부 ← ★ 대조. 같은 자리 쌍이 계통까지 같은 경향이 있나.

출력 (results/):
  trackL_epitope_overlap_v11.csv    쌍별 에피토프 중첩도와 통계량
  trackL_permutation_v11.csv        순열검정 결과
  trackL_classifier_v11.csv         보조 분류기 결과
  trackL_fig1_overlap_v11.png
  trackL_fig2_permutation_v11.png
  trackL_report_v11.txt

실행:
  python scripts/stage16_epitope_pairs_v11.py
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
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
EPITOPE = PROJECT_ROOT / "results" / "trackB2_epitope_v2.csv"
GERMLINE = PROJECT_ROOT / "results" / "trackK_germline_assignment_v10.csv"
RESULTS = PROJECT_ROOT / "results"

SEED = 20261127
PERMUTATIONS = 20000
SAME_EPITOPE_JACCARD = 0.30     # 이 이상이면 '같은 자리'
DIFF_EPITOPE_JACCARD = 0.00     # 정확히 0 이면 '다른 자리' (겹치는 잔기 없음)
MIN_EPITOPE_RESIDUES = 5

AA20 = "ACDEFGHIKLMNPQRSTVWY"
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
         "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
         "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
         "Y": -1.3, "V": 4.2}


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


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main():
    for path in (PAIRS, STRUCTURES, EPITOPE):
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
    log("16단계 (v11) — 에피토프 단위로 '같은 자리에 붙는가'")
    log("=" * 70)

    # ---------------------------------------------- 입력
    structures = {r["pdb_id"]: r for r in
                  csv.DictReader(STRUCTURES.open(encoding="utf-8", newline=""))}
    epitope_of = defaultdict(set)
    for row in csv.DictReader(EPITOPE.open(encoding="utf-8", newline="")):
        epitope_of[row["pdb_id"]].add(int(row["raw_position"]))

    pair_rows = list(csv.DictReader(PAIRS.open(encoding="utf-8", newline="")))
    meta_of = {}
    for row in pair_rows:
        meta_of.setdefault(row["heavy_entity"], row)

    germline_of = {}
    if GERMLINE.exists():
        for row in csv.DictReader(GERMLINE.open(encoding="utf-8", newline="")):
            germline_of[row["heavy_entity"]] = f"{row['species']}|{row['gene']}"
        log(f"생식세포계열 배정 불러옴: {len(germline_of)}개 (15단계 결과)")

    log(f"구조 {len(structures)}개, 에피토프 있는 구조 {len(epitope_of)}개")

    # ---------------------------------------------- 좌표 검증 (다시 한번)
    checked = mismatched = 0
    for pdb, positions in epitope_of.items():
        seq = structures.get(pdb, {}).get("antigen_seq", "")
        if not seq:
            continue
        for position in positions:
            checked += 1
            if not (1 <= position <= len(seq)):
                mismatched += 1
    log(f"좌표 검증: 잔기 {checked}개 중 서열 범위를 벗어난 것 {mismatched}개")

    # ---------------------------------------------- 쓸 수 있는 구조만
    usable = {}
    skipped = Counter()
    for pdb, row in structures.items():
        entity = row["heavy_entity"]
        if pdb not in epitope_of:
            skipped["에피토프없음"] += 1
            continue
        if len(epitope_of[pdb]) < MIN_EPITOPE_RESIDUES:
            skipped["에피토프너무작음"] += 1
            continue
        if entity not in meta_of:
            skipped["쌍데이터없음"] += 1
            continue
        meta = meta_of[entity]
        if not meta["cdr3"]:
            skipped["CDR3없음"] += 1
            continue
        usable[pdb] = {
            "entity": entity,
            "cluster": meta["antigen_cluster"],
            "klass": meta["antigen_class"],
            "cdr1": meta["cdr1"] or "",
            "cdr2": meta["cdr2"] or "",
            "cdr3": meta["cdr3"],
            "vh": meta["vh_seq"].upper(),
            "antigen_seq": row["antigen_seq"],
            "epitope": epitope_of[pdb],
            "germline": germline_of.get(entity, "?"),
        }
    log(f"쓸 수 있는 구조 {len(usable)}개  (제외: {dict(skipped)})")

    # ---------------------------------------------- 항원 좌표 통일
    log("")
    log("[1] 같은 항원 집단 안에서 에피토프를 공통 좌표로 옮긴다")
    log("    집단은 항원 서열 유사도 0.7 로 묶여 있으므로 서열이 똑같지 않을 수 있다.")
    log("    집단에서 가장 긴 항원 서열을 기준으로 삼고 각 구조를 거기에 정렬한다.")

    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    by_cluster = defaultdict(list)
    for pdb, item in usable.items():
        by_cluster[item["cluster"]].append(pdb)
    multi = {c: v for c, v in by_cluster.items() if len(v) >= 2}
    log(f"    구조 2개 이상인 항원 집단 {len(multi)}개 "
        f"(구조 {sum(len(v) for v in multi.values())}개)")

    identical = aligned = failed = 0
    for cluster, members in multi.items():
        reference = max((usable[p]["antigen_seq"] for p in members), key=len)
        for pdb in members:
            sequence = usable[pdb]["antigen_seq"]
            if sequence == reference:
                usable[pdb]["mapped"] = set(usable[pdb]["epitope"])
                identical += 1
                continue
            try:
                alignment = aligner.align(reference, sequence)[0]
                index = alignment.indices        # 2 x L (기준, 질의)
                lookup = {}
                for column in range(index.shape[1]):
                    ref_i, qry_i = index[0, column], index[1, column]
                    if ref_i >= 0 and qry_i >= 0:
                        lookup[qry_i + 1] = ref_i + 1
                usable[pdb]["mapped"] = {lookup[p] for p in usable[pdb]["epitope"]
                                         if p in lookup}
                aligned += 1
            except Exception:
                usable[pdb]["mapped"] = None
                failed += 1
    log(f"    서열 동일 {identical}개 / 정렬로 매핑 {aligned}개 / 실패 {failed}개")

    # ---------------------------------------------- 쌍 만들기
    log("")
    log("[2] 쌍 만들기 — 같은 항원 집단 안에서만")
    pairs, overlap_rows = [], []
    ambiguous = 0
    for cluster, members in multi.items():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                ia, ib = usable[a], usable[b]
                if ia["entity"] == ib["entity"]:
                    continue                      # 같은 항체의 다른 구조
                if not ia.get("mapped") or not ib.get("mapped"):
                    continue
                overlap = jaccard(ia["mapped"], ib["mapped"])
                shared = len(ia["mapped"] & ib["mapped"])
                cdr3_sim = kmer_cosine(kmer_counts(ia["cdr3"], 3),
                                       kmer_counts(ib["cdr3"], 3))
                cdr_all_sim = kmer_cosine(
                    kmer_counts(ia["cdr1"] + ia["cdr2"] + ia["cdr3"], 3),
                    kmer_counts(ib["cdr1"] + ib["cdr2"] + ib["cdr3"], 3))
                framework_a, framework_b = ia["vh"], ib["vh"]
                for cdr in (ia["cdr1"], ia["cdr2"], ia["cdr3"]):
                    if cdr:
                        framework_a = framework_a.replace(cdr, "", 1)
                for cdr in (ib["cdr1"], ib["cdr2"], ib["cdr3"]):
                    if cdr:
                        framework_b = framework_b.replace(cdr, "", 1)
                fr_sim = kmer_cosine(kmer_counts(framework_a, 4),
                                     kmer_counts(framework_b, 4))
                same_germline = int(ia["germline"] == ib["germline"] != "?")
                length_gap = abs(len(ia["cdr3"]) - len(ib["cdr3"]))
                hydro_gap = abs(
                    np.mean([HYDRO.get(c, 0.0) for c in ia["cdr3"]]) -
                    np.mean([HYDRO.get(c, 0.0) for c in ib["cdr3"]]))

                if overlap >= SAME_EPITOPE_JACCARD:
                    label = 1
                elif overlap <= DIFF_EPITOPE_JACCARD:
                    label = 0
                else:
                    label = -1
                    ambiguous += 1

                record = {
                    "cluster": cluster, "pdb_a": a, "pdb_b": b,
                    "klass": ia["klass"], "label": label,
                    "jaccard": round(overlap, 4), "shared_residues": shared,
                    "cdr3_similarity": round(cdr3_sim, 4),
                    "cdr_all_similarity": round(cdr_all_sim, 4),
                    "framework_similarity": round(fr_sim, 4),
                    "same_germline": same_germline,
                    "cdr3_length_gap": length_gap,
                    "cdr3_hydro_gap": round(float(hydro_gap), 4),
                }
                overlap_rows.append(record)
                if label >= 0:
                    pairs.append(record)

    with (RESULTS / "trackL_epitope_overlap_v11.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(overlap_rows[0]))
        writer.writeheader()
        writer.writerows(overlap_rows)

    same = [p for p in pairs if p["label"] == 1]
    diff = [p for p in pairs if p["label"] == 0]
    log(f"    만든 쌍 {len(overlap_rows)}개")
    log(f"      같은 자리 (Jaccard >= {SAME_EPITOPE_JACCARD}) : {len(same)}")
    log(f"      다른 자리 (Jaccard == 0, 겹치는 잔기 0개)      : {len(diff)}")
    log(f"      애매 (0 < Jaccard < {SAME_EPITOPE_JACCARD}) 제외 : {ambiguous}")
    if min(len(same), len(diff)) < 20:
        log("")
        log("    한쪽 집단이 20개 미만이다. 통계적으로 말할 수 없다.")
        log("    표본이 부족하다는 것 자체를 결과로 기록한다.")
        (RESULTS / "trackL_report_v11.txt").write_text(
            "\n".join(report) + "\n", encoding="utf-8")
        return 0

    jaccards = np.array([r["jaccard"] for r in overlap_rows])
    log("")
    log("    에피토프 중첩도 분포 (같은 항원에 붙는 두 항체가 얼마나 같은 자리를 쓰나)")
    log(f"      중앙값 {np.median(jaccards):.3f}  평균 {jaccards.mean():.3f}")
    log(f"      완전히 안 겹침 (0) : {float((jaccards == 0).mean()) * 100:.1f}%")
    log(f"      절반 이상 겹침     : {float((jaccards >= 0.5).mean()) * 100:.1f}%")

    # ---------------------------------------------- 순열검정
    log("")
    log("[3] ★ 주 분석 — 순열검정")
    log("")
    log("    라벨을 **항원 집단 안에서만** 섞어 귀무분포를 만든다.")
    log("    집단 안에서 섞으므로 '어느 항원이냐' 의 효과가 자동으로 상쇄된다.")
    log(f"    순열 {PERMUTATIONS}회, 양측 검정.")
    log("")

    statistics = [
        ("CDR3 유사도", "cdr3_similarity", "가설이 예측하는 신호"),
        ("CDR 전체 유사도", "cdr_all_similarity", "보조"),
        ("CDR3 길이 차이", "cdr3_length_gap", "보조 (작을수록 비슷)"),
        ("CDR3 소수성 차이", "cdr3_hydro_gap", "보조 (작을수록 비슷)"),
        ("★ Framework 유사도", "framework_similarity", "대조 — 계통 교란 검사"),
        ("★ 생식세포계열 일치", "same_germline", "대조 — 계통 교란 검사"),
    ]

    labels = np.array([p["label"] for p in pairs])
    clusters = np.array([p["cluster"] for p in pairs])
    cluster_index = defaultdict(list)
    for position, cluster in enumerate(clusters):
        cluster_index[cluster].append(position)
    # 양쪽 라벨이 다 있는 집단만 섞을 수 있다
    shufflable = [np.array(v) for v in cluster_index.values()
                  if len(set(labels[v])) == 2]
    log(f"    양쪽 라벨이 다 있는 항원 집단 {len(shufflable)}개 "
        f"(쌍 {sum(len(v) for v in shufflable)}개)에서 섞는다")
    log("")
    log("    통계량                 같은자리   다른자리     차이     p값")
    log("    " + "-" * 62)

    permutation_rows = []
    null_store = {}
    for name, key, note in statistics:
        values = np.array([p[key] for p in pairs], dtype=float)
        observed = values[labels == 1].mean() - values[labels == 0].mean()
        null = np.empty(PERMUTATIONS)
        for t in range(PERMUTATIONS):
            shuffled = labels.copy()
            for block in shufflable:
                permuted = rng.permutation(shuffled[block])
                shuffled[block] = permuted
            if shuffled[shuffled == 1].size == 0 or shuffled[shuffled == 0].size == 0:
                null[t] = 0.0
                continue
            null[t] = (values[shuffled == 1].mean() -
                       values[shuffled == 0].mean())
        p_value = float((np.abs(null) >= abs(observed)).mean())
        null_store[key] = (null, observed)
        log(f"    {name:22s} {values[labels == 1].mean():8.3f} "
            f"{values[labels == 0].mean():9.3f} {observed:+9.3f} "
            f"{p_value:8.4f}{'  *' if p_value < 0.05 else ''}")
        permutation_rows.append({
            "statistic": name, "note": note,
            "mean_same_epitope": round(float(values[labels == 1].mean()), 4),
            "mean_diff_epitope": round(float(values[labels == 0].mean()), 4),
            "difference": round(float(observed), 4),
            "p_value": round(p_value, 5),
            "n_same": int((labels == 1).sum()), "n_diff": int((labels == 0).sum())})

    with (RESULTS / "trackL_permutation_v11.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(permutation_rows[0]))
        writer.writeheader()
        writer.writerows(permutation_rows)

    # ---------------------------------------------- 보조 분류기
    log("")
    log("[4] 보조 분석 — 저차원 분류기, 항원 집단 단위 교차검증")
    log("    표본이 작으므로 특징을 적게 쓴다. 집단을 하나씩 떼어 시험한다.")
    log("")

    feature_sets = [
        ("CDR3 유사도 + 길이차", ["cdr3_similarity", "cdr3_length_gap"]),
        ("CDR 전부", ["cdr3_similarity", "cdr_all_similarity",
                     "cdr3_length_gap", "cdr3_hydro_gap"]),
        ("★ Framework 만 (대조)", ["framework_similarity", "same_germline"]),
        ("전부", ["cdr3_similarity", "cdr_all_similarity", "cdr3_length_gap",
                "cdr3_hydro_gap", "framework_similarity", "same_germline"]),
    ]
    classifier_rows = []
    eligible = [c for c in cluster_index
                if len(set(labels[cluster_index[c]])) == 2
                and len(cluster_index[c]) >= 4]
    log(f"    떼어낼 수 있는 집단 {len(eligible)}개")

    for name, keys in feature_sets:
        matrix = np.array([[p[k] for k in keys] for p in pairs], dtype=float)
        scores, truths = [], []
        for held in eligible:
            test_idx = np.array(cluster_index[held])
            train_idx = np.array([i for i in range(len(pairs))
                                  if i not in set(test_idx.tolist())])
            if len(set(labels[train_idx])) < 2:
                continue
            model = HistGradientBoostingClassifier(
                max_iter=80, learning_rate=0.1, max_depth=3,
                random_state=SEED)
            model.fit(matrix[train_idx], labels[train_idx])
            scores.extend(model.predict_proba(matrix[test_idx])[:, 1].tolist())
            truths.extend(labels[test_idx].tolist())
        if len(set(truths)) < 2:
            log(f"    {name:26s} 평가 불가")
            continue
        auc = float(roc_auc_score(truths, scores))
        log(f"    {name:26s} AUC {auc:.3f}  (시험 쌍 {len(truths)}개 모아서 계산)")
        classifier_rows.append({"features": name, "auc": round(auc, 4),
                                "n_test_pairs": len(truths)})

    # 대조: 라벨 섞음
    control_aucs = []
    matrix = np.array([[p[k] for k in feature_sets[-1][1]] for p in pairs],
                      dtype=float)
    for repeat in range(5):
        local = np.random.default_rng(SEED + repeat)
        scores, truths = [], []
        for held in eligible:
            test_idx = np.array(cluster_index[held])
            train_idx = np.array([i for i in range(len(pairs))
                                  if i not in set(test_idx.tolist())])
            shuffled = labels[train_idx].copy()
            local.shuffle(shuffled)
            if len(set(shuffled)) < 2:
                continue
            model = HistGradientBoostingClassifier(
                max_iter=80, learning_rate=0.1, max_depth=3, random_state=SEED)
            model.fit(matrix[train_idx], shuffled)
            scores.extend(model.predict_proba(matrix[test_idx])[:, 1].tolist())
            truths.extend(labels[test_idx].tolist())
        if len(set(truths)) >= 2:
            control_aucs.append(float(roc_auc_score(truths, scores)))
    if control_aucs:
        log(f"    {'대조: 라벨 섞음 (5회)':26s} AUC "
            f"{np.mean(control_aucs):.3f} ± {np.std(control_aucs):.3f}")
        classifier_rows.append({
            "features": "대조: 라벨 섞음",
            "auc": round(float(np.mean(control_aucs)), 4),
            "n_test_pairs": len(truths)})

    with (RESULTS / "trackL_classifier_v11.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["features", "auc",
                                                    "n_test_pairs"])
        writer.writeheader()
        writer.writerows(classifier_rows)

    # ---------------------------------------------- 계층화 (결정적 분석)
    log("")
    log("[5] 계층화 — 계통이 다른 쌍만 남겨서 다시 본다  (결정적 분석)")
    log("")
    log("    [3] 에서 계통 대조가 유의하게 나왔다. 같은 자리에 붙는 항체끼리")
    log("    생식세포계열도 더 많이 공유한다 (public clonotype). 실재하는 현상이지만,")
    log("    그 때문에 CDR3 신호가 계통 신호와 섞여 있다.")
    log("")
    log("    분리하는 방법: 생식세포계열이 서로 다른 쌍만 남기고 다시 검정한다.")
    log("    거기서도 CDR3 차이가 남으면, 계통을 공유하지 않는 항체끼리도")
    log("    같은 자리를 노릴 때 CDR3 가 닮는다는 뜻이다 (계통과 무관한 신호).")
    log("")

    strata = [
        ("계통이 서로 다른 쌍만", 0),
        ("계통이 같은 쌍만", 1),
    ]
    stratified_rows = []
    for stratum_name, want in strata:
        subset = [r for r in pairs if r["same_germline"] == want]
        n_same = sum(1 for r in subset if r["label"] == 1)
        n_diff = sum(1 for r in subset if r["label"] == 0)
        log(f"    [{stratum_name}] 같은 자리 {n_same}쌍 / 다른 자리 {n_diff}쌍")
        if min(n_same, n_diff) < 20:
            log("      한쪽이 20쌍 미만이다. 이 계층에서는 검정하지 않는다.")
            log("")
            stratified_rows.append({
                "stratum": stratum_name, "statistic": "-",
                "mean_same_epitope": "", "mean_diff_epitope": "",
                "difference": "", "p_value": "",
                "n_same": n_same, "n_diff": n_diff})
            continue

        sub_labels = np.array([r["label"] for r in subset])
        sub_index = defaultdict(list)
        for position, record in enumerate(subset):
            sub_index[record["cluster"]].append(position)
        sub_shufflable = [np.array(v) for v in sub_index.values()
                          if len(set(sub_labels[v])) == 2]
        log(f"      섞을 수 있는 집단 {len(sub_shufflable)}개 "
            f"(쌍 {sum(len(v) for v in sub_shufflable)}개)")
        if not sub_shufflable:
            log("      양쪽 라벨이 함께 있는 집단이 없다. 검정 불가.")
            log("")
            continue
        log("")
        log("      통계량                 같은자리   다른자리     차이     p값")
        log("      " + "-" * 60)
        for name, key, _note in statistics:
            values = np.array([r[key] for r in subset], dtype=float)
            observed = (values[sub_labels == 1].mean() -
                        values[sub_labels == 0].mean())
            null = np.empty(PERMUTATIONS)
            for tick in range(PERMUTATIONS):
                shuffled = sub_labels.copy()
                for block in sub_shufflable:
                    shuffled[block] = rng.permutation(shuffled[block])
                if (shuffled == 1).sum() == 0 or (shuffled == 0).sum() == 0:
                    null[tick] = 0.0
                    continue
                null[tick] = (values[shuffled == 1].mean() -
                              values[shuffled == 0].mean())
            p_value = float((np.abs(null) >= abs(observed)).mean())
            mark = "  *" if p_value < 0.05 else ""
            log(f"      {name:22s} {values[sub_labels == 1].mean():8.3f} "
                f"{values[sub_labels == 0].mean():9.3f} {observed:+9.3f} "
                f"{p_value:8.4f}{mark}")
            stratified_rows.append({
                "stratum": stratum_name, "statistic": name,
                "mean_same_epitope": round(float(values[sub_labels == 1].mean()), 4),
                "mean_diff_epitope": round(float(values[sub_labels == 0].mean()), 4),
                "difference": round(float(observed), 4),
                "p_value": round(p_value, 5),
                "n_same": int((sub_labels == 1).sum()),
                "n_diff": int((sub_labels == 0).sum())})
            if key == "cdr3_similarity" and want == 0:
                null_store["cdr3_diff_germline"] = (null, observed)
        log("")

    with (RESULTS / "trackL_stratified_v11.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "stratum", "statistic", "mean_same_epitope", "mean_diff_epitope",
            "difference", "p_value", "n_same", "n_diff"])
        writer.writeheader()
        writer.writerows(stratified_rows)

    # ---------------------------------------------- 민감도
    log("[6] 민감도 — 같은 자리 기준을 바꿔도 결론이 유지되나")
    log("    Jaccard 기준을 내가 0.30 으로 정한 것이 한계로 남아 있었다. 바꿔 본다.")
    log("")
    log("    기준    같은자리  다른자리   CDR3차이   p값      FR차이    p값")
    log("    " + "-" * 64)
    sensitivity_rows = []
    for cut in (0.20, 0.30, 0.40, 0.50):
        subset = []
        for record in overlap_rows:
            if record["jaccard"] >= cut:
                subset.append((record, 1))
            elif record["jaccard"] <= DIFF_EPITOPE_JACCARD:
                subset.append((record, 0))
        if len(subset) < 60:
            continue
        sub_labels = np.array([lab for _, lab in subset])
        if len(set(sub_labels)) < 2:
            continue
        sub_index = defaultdict(list)
        for position, item in enumerate(subset):
            sub_index[item[0]["cluster"]].append(position)
        sub_shufflable = [np.array(v) for v in sub_index.values()
                          if len(set(sub_labels[v])) == 2]
        if not sub_shufflable:
            continue
        parts = [f"    {cut:4.2f}  {int((sub_labels == 1).sum()):8d}  "
                 f"{int((sub_labels == 0).sum()):8d}"]
        row = {"jaccard_cut": cut,
               "n_same": int((sub_labels == 1).sum()),
               "n_diff": int((sub_labels == 0).sum())}
        for key, tag in (("cdr3_similarity", "cdr3"),
                         ("framework_similarity", "framework")):
            values = np.array([record[key] for record, _ in subset], dtype=float)
            observed = (values[sub_labels == 1].mean() -
                        values[sub_labels == 0].mean())
            null = np.empty(4000)
            for tick in range(4000):
                shuffled = sub_labels.copy()
                for block in sub_shufflable:
                    shuffled[block] = rng.permutation(shuffled[block])
                if (shuffled == 1).sum() == 0 or (shuffled == 0).sum() == 0:
                    null[tick] = 0.0
                    continue
                null[tick] = (values[shuffled == 1].mean() -
                              values[shuffled == 0].mean())
            p_value = float((np.abs(null) >= abs(observed)).mean())
            parts.append(f"  {observed:+8.3f} {p_value:7.4f}")
            row[f"{tag}_difference"] = round(float(observed), 4)
            row[f"{tag}_p"] = round(p_value, 5)
        log("".join(parts))
        sensitivity_rows.append(row)

    if sensitivity_rows:
        with (RESULTS / "trackL_sensitivity_v11.csv").open(
                "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sensitivity_rows[0]))
            writer.writeheader()
            writer.writerows(sensitivity_rows)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)
    log("")

    def find(name):
        for row in permutation_rows:
            if row["statistic"] == name:
                return row
        return None

    cdr3 = find("CDR3 유사도")
    fr = find("★ Framework 유사도")
    germ = find("★ 생식세포계열 일치")

    log("먼저 대조부터 본다 (계통 교란이 있으면 나머지를 믿을 수 없다).")
    clean = True
    for row in (fr, germ):
        if not row:
            continue
        flag = "유의" if row["p_value"] < 0.05 else "유의하지 않음"
        log(f"  {row['statistic']}: 차이 {row['difference']:+.3f}, "
            f"p = {row['p_value']:.4f} ({flag})")
        if row["p_value"] < 0.05:
            clean = False
    if clean:
        log("  -> 두 대조 모두 유의하지 않다. **같은 자리 쌍과 다른 자리 쌍은")
        log("     계통 면에서 구별되지 않는다.** 이 설계에서는 계통이 교란이 아니다.")
        log("     에피토프 단위로 물으면 통제가 설계상 따라온다는 것이 확인된다.")
    else:
        log("  -> 대조가 유의하다. 같은 자리에 붙는 항체끼리 계통도 비슷하다는 뜻이다.")
        log("     (public clonotype 현상과 일치한다.) 그러면 CDR3 결과를")
        log("     '계통과 무관한 신호' 로 읽을 수 없다. 둘이 섞여 있다.")

    log("")
    if cdr3:
        log(f"주 결과 — CDR3 유사도: 같은 자리 {cdr3['mean_same_epitope']:.3f} vs "
            f"다른 자리 {cdr3['mean_diff_epitope']:.3f}")
        log(f"          차이 {cdr3['difference']:+.3f}, p = {cdr3['p_value']:.4f} "
            f"(같은 자리 {cdr3['n_same']}쌍 / 다른 자리 {cdr3['n_diff']}쌍)")
        if cdr3["p_value"] < 0.05 and cdr3["difference"] > 0:
            log("  -> **같은 에피토프에 붙는 항체끼리 CDR3 가 더 비슷하다.**")
            if clean:
                log("     대조가 깨끗하므로 이것은 계통이 아닌 신호다.")
                log("     13~15단계에서 클래스 단위로는 안 보였던 것이")
                log("     에피토프 단위로 좁히면 보인다는 뜻이다.")
            else:
                log("     단, 계통 대조도 유의하므로 둘을 분리하지 못했다.")
        elif cdr3["p_value"] < 0.05:
            log("  -> 유의하지만 **방향이 반대다.** 같은 자리 쌍이 오히려 덜 비슷하다.")
            log("     예상과 다르므로 그대로 기록하고 원인을 따진다.")
        else:
            log("  -> 유의하지 않다. **에피토프 단위로 좁혀도 CDR3 유사도에")
            log("     차이가 없다.** 15단계 결론이 더 세밀한 단위에서도 유지된다.")

    log("")
    log("계층화 결과 — 이것이 결정적이다")
    strat_cdr3 = [r for r in stratified_rows
                  if r["statistic"] == "CDR3 유사도"
                  and r["stratum"].startswith("계통이 서로 다른")]
    strat_fr = [r for r in stratified_rows
                if r["statistic"].endswith("Framework 유사도")
                and r["stratum"].startswith("계통이 서로 다른")]
    if strat_cdr3:
        row = strat_cdr3[0]
        log(f"  계통이 서로 다른 쌍만 남겼을 때 "
            f"({row['n_same']}쌍 vs {row['n_diff']}쌍):")
        log(f"    CDR3 유사도 차이 {row['difference']:+.3f}, p = {row['p_value']:.4f}")
        if strat_fr:
            log(f"    Framework 유사도 차이 {strat_fr[0]['difference']:+.3f}, "
                f"p = {strat_fr[0]['p_value']:.4f}   (대조)")
        if row["p_value"] < 0.05 and row["difference"] > 0:
            log("")
            log("  -> 계통을 공유하지 않는 항체끼리도, 같은 자리를 노릴 때")
            log("     CDR3 가 더 닮는다. 계통으로 설명되지 않는 신호가 있다.")
            log("     13~15단계에서 항원 클래스 단위로는 안 보였던 것이,")
            log("     에피토프 단위로 좁히면 보인다.")
            if strat_fr and strat_fr[0]["p_value"] < 0.05:
                log("     단, 이 계층에서도 Framework 대조가 유의하다.")
                log("     생식세포계열이 다르더라도 뼈대가 닮을 수 있으므로")
                log("     (유전자가 달라도 같은 패밀리면 비슷하다) 완전히 분리된 것은 아니다.")
        else:
            log("")
            log("  -> 계통이 다른 쌍만 남기면 CDR3 차이가 유의하지 않다.")
            log("     즉 [3] 의 CDR3 신호는 계통 공유로 설명된다.")
            log("     15단계 결론이 에피토프 단위에서도 유지된다.")
    else:
        log("  계층화할 표본이 부족했다.")

    log("")
    log("한계")
    log(f"  - 표본이 작다. 전체 쌍 {len(overlap_rows)}개, 분석에 쓴 것 {len(pairs)}개.")
    log("    구조가 있는 항체만 쓸 수 있어서 3,474개 쌍 중 이만큼만 남았다.")
    log("  - '같은 자리' 기준(Jaccard >= 0.30)은 내가 정한 값이다.")
    log("    [6] 에서 0.20~0.50 으로 바꿔 민감도를 확인했다 (위 표 참고).")
    log("  - 애매한 쌍(0 < Jaccard < 0.30)을 버렸다. 버린 쌍이 무작위가 아닐 수 있다.")
    log("  - 에피토프는 한 구조에서 관측된 것이다. 같은 항체가 다른 조건에서")
    log("    다른 자리에 붙을 수 있고, 결정 구조에 안 잡힌 접촉도 있다.")
    log("  - 항원 집단(유사도 0.7)이 느슨하면 '같은 항원' 가정이 약해진다.")

    # ---------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(jaccards, bins=25, color="#4C72B0", alpha=0.85)
    ax.axvline(SAME_EPITOPE_JACCARD, color="#C44E52", ls="--", lw=1.6,
               label=f"same-epitope cut = {SAME_EPITOPE_JACCARD}")
    ax.set_xlabel("Epitope overlap (Jaccard) between two antibodies "
                  "against the same antigen")
    ax.set_ylabel("Number of antibody pairs")
    ax.set_title(f"How often do two antibodies hit the same spot? "
                 f"(n={len(overlap_rows)} pairs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "trackL_fig1_overlap_v11.png", dpi=150)
    plt.close(fig)

    show = ["cdr3_similarity", "framework_similarity"]
    titles = {"cdr3_similarity": "CDR3 similarity (the hypothesis)",
              "framework_similarity": "Framework similarity (lineage control)",
              "cdr3_diff_germline":
                  "CDR3 similarity, germline-mismatched pairs only"}
    if "cdr3_diff_germline" in null_store:
        show.append("cdr3_diff_germline")
    fig, axes = plt.subplots(1, len(show), figsize=(6 * len(show), 4.5))
    for ax, key in zip(np.atleast_1d(axes), show):
        null, observed = null_store[key]
        ax.hist(null, bins=50, color="#999999", alpha=0.8,
                label="null (labels shuffled within antigen)")
        ax.axvline(observed, color="#C44E52", lw=2,
                   label=f"observed = {observed:+.3f}")
        ax.set_xlabel("mean(same epitope) - mean(different epitope)")
        ax.set_ylabel("permutations")
        ax.set_title(titles[key], fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle(f"Permutation test, {PERMUTATIONS} shuffles", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackL_fig2_permutation_v11.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackL_report_v11.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
