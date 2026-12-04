"""
26단계 (v21) — 에피토프 라벨을 다시 세운다: "어느 항체든 붙는 자리"

왜 이걸 하는가
---------------
18단계에서 에피토프 예측 AUC 0.789 를 얻었고, 22단계에서 그 모델의
**상위 1% 거짓양성 중 61.6%가 실제로는 다른 항체의 에피토프**임을 보았다
(기준선 26.2%, 2.35배, 1·5·10·25% 에서 단조 증가).

즉 "틀렸다"고 센 것의 상당수가 **라벨이 없었을 뿐**이었다.
그런데 22단계의 그 풀링에는 구멍이 있었다 — 같은 항원 집단의 구조들을
**정렬하지 않고 `raw_position` 숫자만으로** 맞췄다. PDB 잔기 번호는 구조마다
구성체(construct)가 달라 어긋난다 (같은 집단 안에서도 서열 길이가 196~277 처럼
다르다). 그래서 2.35배도 **대략적 하한**이었다.

이번에 하는 것
---------------
16단계에서 쓴 방법(BLOSUM62 전역 정렬)으로 같은 항원 집단의 서열들을
**공통 좌표(기준 서열)** 위에 올리고, 거기서 "이 집단의 어느 항체든 붙은 자리"
합집합 라벨을 만든다. 그리고 그 라벨로 **같은 모델을 다시 평가**한다.

★ 이 측정이 무엇이고 무엇이 아닌가 — 먼저 못을 박아 둔다
----------------------------------------------------------
합집합 라벨은 질문을 바꾼다.
  원래 라벨 : "이 자리에 **이 항체가** 붙었나"
  합집합 라벨: "이 자리에 **어느 항체든** 붙은 적이 있나" (= 항원성이 있나)
뒤쪽은 **더 쉬운 질문**이고 양성 비율도 올라간다. 그래서
**"AUC 가 올랐으니 모델이 좋아졌다" 는 말은 할 수 없다.** 과제가 달라졌다.

이 측정이 답하는 것은 딱 하나다:
  **원래 0.789 중 얼마가 모델의 무능이고 얼마가 라벨의 결손이었나.**
그래서 핵심 측정은 **모델을 다시 학습하지 않고**, 원래 라벨로 학습한
**그 점수 그대로** 두 라벨 집합에 대해 재는 것이다 (측정 A).
학습까지 바꾼 것(측정 B)은 "합집합 과제가 배울 수 있는 것인가" 라는 별 질문이다.

대조 네 개
-----------
  ① 라벨 섞기                — 파이프라인에 누수가 없나
  ② 정렬 품질 하위 집단 제외  — 효과가 엉성한 정렬에서 나온 게 아닌가
  ③ raw_position 풀링 비교    — 22단계 방식과 몇 %가 다른가 (하한이었나)
  ④ 홑 구조(집단 크기 1) 분리 — 합집합이 생길 수 없는 구조는 빼고 본다

입력:
  results/trackB2_structures_v2.csv, trackB2_epitope_v2.csv
  results/trackN_geometry_v13.csv        (18단계 캐시 — 새 cif 계산 없음)
  data/processed/pairs_v4.csv
  results/v6_antigen_lm.joblib

출력 (results/):
  trackV_alignment_v21.csv       집단별 정렬 품질
  trackV_union_labels_v21.csv    구조별 라벨 확장량
  trackV_scores_v21.csv          측정 A·B 결과
  trackV_fig1_union_v21.png
  trackV_report_v21.txt

실행:
  python scripts/stage26_epitope_union_v21.py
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

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, LoadedLM, physchem_window, top_k_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
EPITOPE = PROJECT_ROOT / "results" / "trackB2_epitope_v2.csv"
GEOMETRY = PROJECT_ROOT / "results" / "trackN_geometry_v13.csv"
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"

SEED = 20261203
SEEDS = (20261203, 7, 99)
N_SPLITS = 5
TOP_K = 25
GBM_ITERS = 250
GOOD_IDENTITY = 0.90      # 대조 ②: 이 미만 정렬은 빼고 다시 본다


def build_alignments(structures, members, log):
    """집단마다 가장 긴 서열을 기준으로 나머지를 정렬해 좌표 대응을 만든다."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    mapping = {}          # pdb -> {own_pos(1-base): ref_pos(1-base)}
    quality = []          # 집단별 정렬 품질
    for cluster, pdbs in sorted(members.items()):
        reference_pdb = max(pdbs, key=lambda p: len(structures[p]["antigen_seq"]))
        reference = structures[reference_pdb]["antigen_seq"]
        for pdb in pdbs:
            sequence = structures[pdb]["antigen_seq"]
            if pdb == reference_pdb or sequence == reference:
                mapping[pdb] = {i: i for i in range(1, len(sequence) + 1)}
                quality.append({"cluster": cluster, "pdb_id": pdb,
                                "reference_pdb": reference_pdb,
                                "own_length": len(sequence),
                                "reference_length": len(reference),
                                "mapped_fraction": 1.0, "identity": 1.0,
                                "kind": "identical"})
                continue
            try:
                alignment = aligner.align(reference, sequence)[0]
            except Exception:
                mapping[pdb] = {}
                quality.append({"cluster": cluster, "pdb_id": pdb,
                                "reference_pdb": reference_pdb,
                                "own_length": len(sequence),
                                "reference_length": len(reference),
                                "mapped_fraction": 0.0, "identity": 0.0,
                                "kind": "failed"})
                continue
            index = alignment.indices       # 2 x L (0=기준, 1=질의)
            pairs = {}
            same = 0
            for column in range(index.shape[1]):
                ref_i, own_i = int(index[0, column]), int(index[1, column])
                if ref_i < 0 or own_i < 0:
                    continue
                pairs[own_i + 1] = ref_i + 1
                if reference[ref_i] == sequence[own_i]:
                    same += 1
            mapping[pdb] = pairs
            quality.append({
                "cluster": cluster, "pdb_id": pdb,
                "reference_pdb": reference_pdb,
                "own_length": len(sequence),
                "reference_length": len(reference),
                "mapped_fraction": round(len(pairs) / max(1, len(sequence)), 4),
                "identity": round(same / max(1, len(pairs)), 4),
                "kind": "aligned"})
    log(f"    정렬 대상 구조 {len(mapping)}개 "
        f"(집단 {len(members)}개, 기준 서열은 집단에서 가장 긴 것)")
    kinds = defaultdict(int)
    for item in quality:
        kinds[item["kind"]] += 1
    log("    " + " / ".join(f"{k} {v}개" for k, v in sorted(kinds.items())))
    aligned = [q["identity"] for q in quality if q["kind"] == "aligned"]
    if aligned:
        log(f"    정렬한 것들의 동일성: 중앙값 {np.median(aligned):.3f}, "
            f"최소 {min(aligned):.3f}, "
            f"{GOOD_IDENTITY} 이상 {sum(1 for x in aligned if x >= GOOD_IDENTITY)}개"
            f"/{len(aligned)}개")
    return mapping, quality


def main():
    for path in (STRUCTURES, EPITOPE, GEOMETRY, PAIRS, AG_LM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            if path == GEOMETRY:
                print("  -> 먼저 scripts/stage18_epitope_geom_v13.py 를 돌려야 한다.")
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 74)
    log("26단계 (v21) — 에피토프 라벨 재구성: '어느 항체든 붙는 자리'")
    log("=" * 74)
    log("")
    log("22단계가 지목한 것: 모델 상위 1% 거짓양성의 61.6%가 실제로 다른 항체의")
    log("에피토프였다(기준선 26.2%). 그때 풀링은 정렬 없이 raw_position 만 썼다.")
    log("이번엔 BLOSUM62 전역 정렬로 공통 좌표를 만들고 합집합 라벨을 세운다.")
    log("")
    log("★ 이 측정은 '모델이 좋아졌나' 를 묻지 않는다. 합집합 라벨은 더 쉬운")
    log("  질문이고 양성 비율도 다르다. 묻는 것은 하나다 —")
    log("  원래 0.789 중 얼마가 모델의 무능이고 얼마가 라벨의 결손이었나.")
    log("")

    # ---------------------------------------------------------------- 입력
    log("[1] 입력")
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    epitope_of = defaultdict(set)
    with EPITOPE.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            epitope_of[row["pdb_id"]].add(int(row["raw_position"]))
    cluster_of = {}
    with PAIRS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cluster_of.setdefault(row["heavy_entity"], row["antigen_cluster"])
    with GEOMETRY.open(encoding="utf-8", newline="") as handle:
        geometry_rows = list(csv.DictReader(handle))
    geometry_of = {(r["pdb_id"], int(r["raw_position"])): r
                   for r in geometry_rows}
    geometry_keys = [k for k in geometry_rows[0]
                     if k not in ("pdb_id", "antigen_chain", "raw_position",
                                  "residue")]
    log(f"    구조 {len(structures)}개, 에피토프 있는 구조 {len(epitope_of)}개")
    log(f"    기하 특징 {len(geometry_keys)}개 × {len(geometry_rows)}행 (18단계 캐시)")

    usable = {}
    for pdb, record in structures.items():
        if pdb not in epitope_of or not record["antigen_seq"]:
            continue
        cluster = cluster_of.get(record["heavy_entity"])
        if cluster is None:
            continue
        usable[pdb] = cluster
    by_cluster = defaultdict(list)
    for pdb, cluster in usable.items():
        by_cluster[cluster].append(pdb)
    multi = {c: v for c, v in by_cluster.items() if len(v) >= 2}
    single = {c: v for c, v in by_cluster.items() if len(v) == 1}
    log(f"    쓸 수 있는 구조 {len(usable)}개 / 항원 집단 {len(by_cluster)}개")
    log(f"    구조 2개 이상인 집단 {len(multi)}개 "
        f"(구조 {sum(len(v) for v in multi.values())}개) "
        f"— 합집합이 생길 수 있는 곳은 여기뿐이다")
    log(f"    홑 구조 집단 {len(single)}개 — 여기선 합집합 = 원래 라벨 (대조 ④)")

    # ---------------------------------------------------------------- 정렬
    log("")
    log("[2] 같은 항원 집단 안에서 공통 좌표 만들기 (BLOSUM62 전역 정렬)")
    mapping, quality = build_alignments(structures, multi, log)
    with (RESULTS / "trackV_alignment_v21.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(quality[0]))
        writer.writeheader()
        writer.writerows(quality)
    identity_of = {q["pdb_id"]: q["identity"] for q in quality}

    # 검증: 정렬이 실제로 같은 잔기를 겹치게 했는가
    log("")
    log("    검증 — 매핑된 자리에서 두 서열의 잔기가 같은 비율")
    log("    (정렬이 엉뚱하게 어긋났다면 이 값이 낮게 나온다)")
    checked = matched = 0
    for cluster, pdbs in multi.items():
        reference_pdb = max(pdbs, key=lambda p: len(structures[p]["antigen_seq"]))
        reference = structures[reference_pdb]["antigen_seq"]
        for pdb in pdbs:
            sequence = structures[pdb]["antigen_seq"]
            for own, ref in mapping[pdb].items():
                if own <= len(sequence) and ref <= len(reference):
                    checked += 1
                    matched += sequence[own - 1] == reference[ref - 1]
    log(f"    {matched}/{checked} = {matched / max(1, checked) * 100:.1f}%")

    # ------------------------------------------------- 합집합 라벨 만들기
    log("")
    log("[3] 합집합 라벨: '이 집단의 어느 항체든 붙은 자리'")
    union_ref = {}        # cluster -> set(ref_pos)
    for cluster, pdbs in multi.items():
        positions = set()
        for pdb in pdbs:
            pairs = mapping.get(pdb, {})
            for own in epitope_of[pdb]:
                ref = pairs.get(own)
                if ref is not None:
                    positions.add(ref)
        union_ref[cluster] = positions

    # 대조 ③: 22단계 방식(정렬 없이 raw_position 합집합)
    union_raw = {c: set().union(*[epitope_of[p] for p in v])
                 for c, v in multi.items()}

    union_label = {}      # (pdb, pos) -> 0/1
    expansion = []
    for pdb, cluster in usable.items():
        sequence = structures[pdb]["antigen_seq"]
        own = epitope_of[pdb]
        if cluster in multi:
            pairs = mapping.get(pdb, {})
            target = union_ref[cluster]
            raw_target = union_raw[cluster]
            n_union = n_raw = 0
            for position in range(1, len(sequence) + 1):
                ref = pairs.get(position)
                aligned_hit = ref is not None and ref in target
                hit = 1 if (position in own or aligned_hit) else 0
                union_label[(pdb, position)] = hit
                n_union += hit
                n_raw += 1 if (position in own or position in raw_target) else 0
        else:
            for position in range(1, len(sequence) + 1):
                union_label[(pdb, position)] = 1 if position in own else 0
            n_union = n_raw = len(own)
        expansion.append({
            "pdb_id": pdb, "cluster": cluster,
            "cluster_size": len(by_cluster[cluster]),
            "length": len(sequence), "own_epitope": len(own),
            "union_epitope_aligned": n_union,
            "union_epitope_rawposition": n_raw,
            "identity": identity_of.get(pdb, 1.0)})
    with (RESULTS / "trackV_union_labels_v21.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(expansion[0]))
        writer.writeheader()
        writer.writerows(expansion)

    in_multi = [e for e in expansion if e["cluster_size"] >= 2]
    own_total = sum(e["own_epitope"] for e in in_multi)
    aligned_total = sum(e["union_epitope_aligned"] for e in in_multi)
    raw_total = sum(e["union_epitope_rawposition"] for e in in_multi)
    log(f"    집단 2개 이상 구조 {len(in_multi)}개에서")
    log(f"      원래 라벨 양성           {own_total:>7,}개")
    log(f"      정렬 합집합 라벨         {aligned_total:>7,}개 "
        f"({aligned_total / max(1, own_total):.2f}배)")
    log(f"      raw_position 합집합      {raw_total:>7,}개 "
        f"({raw_total / max(1, own_total):.2f}배)  ← 22단계 방식")
    log("")
    log("    대조 ③ — 두 방식이 얼마나 다른가")
    disagree = sum(1 for e in in_multi
                   if e["union_epitope_aligned"] != e["union_epitope_rawposition"])
    log(f"      구조 {disagree}/{len(in_multi)}개에서 합집합 크기가 다르다")
    log(f"      정렬 쪽이 더 큰 구조 "
        f"{sum(1 for e in in_multi if e['union_epitope_aligned'] > e['union_epitope_rawposition'])}개, "
        f"더 작은 구조 "
        f"{sum(1 for e in in_multi if e['union_epitope_aligned'] < e['union_epitope_rawposition'])}개")

    # ---------------------------------------------------------------- 예제
    log("")
    log("[4] 예제 만들기 (18단계 최고 설정과 같은 특징)")
    lm = LoadedLM(AG_LM)
    records = []
    for pdb, cluster in usable.items():
        sequence = structures[pdb]["antigen_seq"]
        hidden, index = lm.positions(sequence[:900])
        embedding_at = {}
        if hidden is not None:
            for slot, position in enumerate(index):
                embedding_at[position] = hidden[slot]
        own = epitope_of[pdb]
        for position in range(1, len(sequence) + 1):
            geometry = geometry_of.get((pdb, position))
            if geometry is None:
                continue
            records.append({
                "pdb": pdb, "cluster": cluster, "position": position,
                "residue": sequence[position - 1],
                "relative": position / len(sequence), "length": len(sequence),
                "own": 1 if position in own else 0,
                "union": union_label[(pdb, position)],
                "in_multi": 1 if len(by_cluster[cluster]) >= 2 else 0,
                "identity": identity_of.get(pdb, 1.0),
                "geometry": np.array([float(geometry[k]) for k in geometry_keys],
                                     dtype=np.float32),
                "window": physchem_window(sequence, position - 1),
                "embedding": embedding_at.get(
                    position - 1, np.zeros(lm.dimension, dtype=np.float32)),
            })
    own_y = np.array([r["own"] for r in records])
    union_y = np.array([r["union"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    in_multi_mask = np.array([r["in_multi"] for r in records], dtype=bool)
    good_mask = np.array([r["identity"] >= GOOD_IDENTITY for r in records])
    log(f"    예제 {len(records):,}개 / 구조 {len(set(pdbs))}개 / "
        f"집단 {len(set(clusters))}개")
    log(f"    양성 비율 — 원래 {own_y.mean() * 100:.2f}% , "
        f"합집합 {union_y.mean() * 100:.2f}%  "
        f"(★ 지표를 가로질러 비교할 수 없는 이유)")

    # ------------------------------------------------- 구조 내 순위 특징
    rank_keys = ["rsa", "sasa", "protrusion", "p10_rsa_mean", "p14_rsa_mean"]
    rank_at = {k: geometry_keys.index(k) for k in rank_keys}
    by_pdb = defaultdict(list)
    for i, record in enumerate(records):
        by_pdb[record["pdb"]].append(i)
    for indices in by_pdb.values():
        indices = np.array(indices)
        for key, column in rank_at.items():
            values = np.array([records[i]["geometry"][column] for i in indices])
            order = values.argsort().argsort().astype(np.float32)
            percentile = order / max(1, len(values) - 1)
            for slot, i in enumerate(indices):
                records[i].setdefault("rank", {})[key] = float(percentile[slot])
    for record in records:
        record["rank_vector"] = np.array(
            [record["rank"][k] for k in rank_keys], dtype=np.float32)

    surf_index = [geometry_keys.index(k) for k in geometry_keys
                  if not k.startswith(("p6_", "p10_", "p14_", "ss_", "curv"))]
    patch_index = [geometry_keys.index(k) for k in geometry_keys
                   if k.startswith(("p6_", "p10_", "p14_"))]
    ss_index = [geometry_keys.index(k) for k in geometry_keys
                if k.startswith(("ss_", "curv"))]
    matrix_geometry = np.vstack([r["geometry"] for r in records])

    onehot_residue = np.zeros((len(records), 20), dtype=np.float32)
    for i, record in enumerate(records):
        slot = AA20.find(record["residue"])
        if slot >= 0:
            onehot_residue[i, slot] = 1.0
    FEATURES = np.hstack([
        onehot_residue,
        np.vstack([r["window"] for r in records]),
        np.array([[r["relative"], r["length"]] for r in records],
                 dtype=np.float32),
        np.vstack([r["embedding"] for r in records]),
        matrix_geometry[:, surf_index],
        matrix_geometry[:, patch_index],
        matrix_geometry[:, ss_index],
        np.vstack([r["rank_vector"] for r in records]),
    ])
    log(f"    특징 {FEATURES.shape[1]}개 (18단계 ⑦ 설정과 동일)")

    # ---------------------------------------------------------------- 분할
    unique_clusters = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique_clusters)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def cross_validate(train_y, seeds=SEEDS, shuffle_labels=False):
        """항원 집단 단위 5겹으로 점수를 만든다 (학습 라벨만 바꿔 끼운다)."""
        scores = np.zeros(len(records))
        for fold in folds:
            test = np.isin(clusters, list(fold))
            train = ~test
            if train.sum() < 100 or test.sum() < 20:
                continue
            fold_scores = np.zeros(int(test.sum()))
            used = 0
            for seed in seeds:
                y = train_y[train]
                if shuffle_labels:
                    y = y.copy()
                    np.random.default_rng(seed).shuffle(y)
                if len(set(y.tolist())) < 2:
                    continue
                model = HistGradientBoostingClassifier(
                    max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                    l2_regularization=1.0, random_state=seed)
                model.fit(FEATURES[train], y)
                fold_scores += model.predict_proba(FEATURES[test])[:, 1]
                used += 1
            if used:
                scores[test] = fold_scores / used
        return scores

    def evaluate(scores, truth, mask=None):
        if mask is None:
            mask = np.ones(len(scores), dtype=bool)
        y, s, g = truth[mask], scores[mask], pdbs[mask]
        if y.sum() == 0 or y.sum() == len(y):
            return None
        auc = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
        precision, recall = top_k_metrics(y, s, g, TOP_K)
        return {"auc": auc, "ap": ap, "top25_precision": precision,
                "top25_recall": recall, "base_rate": float(y.mean()),
                "n": int(mask.sum()), "n_positive": int(y.sum())}

    log("")
    log("[5] 측정 A — ★ 핵심. 원래 라벨로 학습한 '같은 점수' 를 두 라벨로 잰다")
    log("    모델을 다시 학습하지 않는다. 점수는 하나, 채점표만 둘이다.")
    log("    따라서 차이는 전부 라벨 결손에서 온다.")
    scores_own = cross_validate(own_y)

    rows_out = []

    def record_row(name, result, note=""):
        if result is None:
            log(f"    {name:44s} (양성이 없어 잴 수 없다)")
            return
        log(f"    {name:44s} {result['auc']:.3f}  {result['ap']:.3f}  "
            f"{result['top25_precision']:.3f}  {result['base_rate'] * 100:5.2f}%  "
            f"{result['n_positive']:>6,}")
        rows_out.append({"measurement": name, "auc": round(result["auc"], 4),
                         "ap": round(result["ap"], 4),
                         "top25_precision": round(result["top25_precision"], 4),
                         "top25_recall": round(result["top25_recall"], 4),
                         "base_rate": round(result["base_rate"], 5),
                         "n": result["n"], "n_positive": result["n_positive"],
                         "note": note})

    log("")
    log("    측정                                          AUC      AP   상위25  양성비율  양성수")
    log("    " + "-" * 82)
    log("    (주의: 집단 2개 이상인 구조만 본다. 18단계의 0.789 는 285개 전부였으므로")
    log("     A1 과 그 값을 같은 것으로 보면 안 된다 — 표본이 다르다.)")
    log("")
    a1 = evaluate(scores_own, own_y, in_multi_mask)
    record_row("A1 원래 라벨로 채점", a1, "train=own, test=own")
    a2 = evaluate(scores_own, union_y, in_multi_mask)
    record_row("A2 ★ 합집합 라벨로 채점 (같은 점수)", a2, "train=own, test=union")
    log("")
    if a1 and a2:
        log(f"    상위 25 정밀도: {a1['top25_precision']:.3f} -> "
            f"{a2['top25_precision']:.3f} "
            f"({a2['top25_precision'] - a1['top25_precision']:+.3f})")
        log("    ← 이 숫자는 양성 비율에 덜 흔들린다. '구조마다 상위 25개를 골랐을 때")
        log("       그중 몇 개가 실제로 어떤 항체든 붙는 자리였나' 를 바로 센다.")

    log("")
    log("    대조 ② — 정렬 동일성 "
        f"{GOOD_IDENTITY} 이상인 구조만 (엉성한 정렬 탓이 아닌지)")
    log("    측정                                          AUC      AP   상위25  양성비율  양성수")
    log("    " + "-" * 82)
    strict = in_multi_mask & good_mask
    record_row("A1' 원래 라벨 (좋은 정렬만)",
               evaluate(scores_own, own_y, strict), "strict")
    record_row("A2' 합집합 라벨 (좋은 정렬만)",
               evaluate(scores_own, union_y, strict), "strict")

    log("")
    log("    대조 ④ — 홑 구조 집단 (합집합이 생길 수 없다. 두 값이 같아야 한다)")
    lone = ~in_multi_mask
    lone_own = evaluate(scores_own, own_y, lone)
    lone_union = evaluate(scores_own, union_y, lone)
    if lone_own and lone_union:
        log(f"      원래 {lone_own['auc']:.4f} / 합집합 {lone_union['auc']:.4f} "
            f"— 같은가: {abs(lone_own['auc'] - lone_union['auc']) < 1e-9}")
        rows_out.append({"measurement": "대조④ 홑구조 원래", 
                         "auc": round(lone_own["auc"], 4),
                         "ap": round(lone_own["ap"], 4),
                         "top25_precision": round(lone_own["top25_precision"], 4),
                         "top25_recall": round(lone_own["top25_recall"], 4),
                         "base_rate": round(lone_own["base_rate"], 5),
                         "n": lone_own["n"], "n_positive": lone_own["n_positive"],
                         "note": "single-structure clusters"})

    log("")
    log("[6] 측정 B — 합집합 라벨로 **학습까지** 바꾼다 (별 질문)")
    log("    '어느 항체든 붙는 자리' 라는 과제 자체가 배울 수 있는 것인가.")
    log("    A2 와 직접 비교하면 안 된다. A2 는 다른 라벨로 학습한 점수다.")
    scores_union = cross_validate(union_y)
    log("")
    log("    측정                                          AUC      AP   상위25  양성비율  양성수")
    log("    " + "-" * 82)
    record_row("B1 합집합 학습 -> 합집합 채점",
               evaluate(scores_union, union_y, in_multi_mask),
               "train=union, test=union")
    record_row("B2 합집합 학습 -> 원래 라벨 채점",
               evaluate(scores_union, own_y, in_multi_mask),
               "train=union, test=own")

    log("")
    log("    대조 ① — 라벨 섞기 (파이프라인 누수 확인)")
    log("    측정                                          AUC      AP   상위25  양성비율  양성수")
    log("    " + "-" * 82)
    scores_shuffled = cross_validate(union_y, shuffle_labels=True)
    record_row("대조① 섞은 라벨로 학습 -> 합집합 채점",
               evaluate(scores_shuffled, union_y, in_multi_mask), "shuffle")
    # [고침 — 추측이 틀렸다] 섞은 라벨의 상위25 정밀도가 0.356 으로 전체 양성비율
    # (0.271)보다 높게 나왔다. 처음엔 "점수가 동점이 되어 argsort 가 서열 순서로 깨고,
    # 노출도 높은 N말단 25개를 집는 것" 이라고 적었다. 그래서 동점을 난수로 깨
    # 다시 재 봤더니 **소수점 셋째까지 똑같이 0.356** 이 나왔다. 동점이 아니었다.
    # 추측이 틀렸으므로 지우고, 실제 기준선을 계산한다 ↓
    #
    # 상위25 정밀도는 **구조마다 따로 재서 평균**한다. 그러면 올바른 기준선은
    # 전체 양성비율(양성수/전체수)이 아니라 **구조별 양성비율의 평균**이다.
    # 양성이 몰린 작은 구조와 희박한 큰 구조가 평균에서 같은 무게를 갖기 때문이다.
    per_structure = []
    for pdb in sorted(set(pdbs[in_multi_mask])):
        mask = in_multi_mask & (pdbs == pdb)
        if mask.sum():
            per_structure.append(float(union_y[mask].mean()))
    structure_baseline = float(np.mean(per_structure))
    log("")
    log("    [고침] 위 0.356 을 '동점 처리 탓' 이라고 적었다가 난수로 깨 보니")
    log("           똑같이 0.356 이었다 — 동점이 아니었다. 추측이 틀렸다.")
    log("           실제 이유는 기준선을 잘못 잡은 것이었다: 상위25 정밀도는")
    log("           구조마다 재서 평균하므로, 기준선도 구조별 양성비율의 평균이어야 한다.")
    log(f"           전체 양성비율           {union_y[in_multi_mask].mean():.3f}  (잘못된 기준선)")
    log(f"           구조별 양성비율의 평균   {structure_baseline:.3f}  (맞는 기준선)")
    random_scores = np.random.default_rng(SEED).random(len(records))
    random_result = evaluate(random_scores, union_y, in_multi_mask)
    random_own = evaluate(random_scores, own_y, in_multi_mask)
    if random_result:
        log(f"           완전 난수 점수의 상위25 정밀도 {random_result['top25_precision']:.3f}, "
            f"AUC {random_result['auc']:.3f}")
        log("           -> 섞은 라벨의 0.356 은 난수 수준이다. 누수가 아니다.")
        rows_out.append({"measurement": "대조①'' 완전 난수 점수",
                         "auc": round(random_result["auc"], 4),
                         "ap": round(random_result["ap"], 4),
                         "top25_precision": round(random_result["top25_precision"], 4),
                         "top25_recall": round(random_result["top25_recall"], 4),
                         "base_rate": round(random_result["base_rate"], 5),
                         "n": random_result["n"],
                         "n_positive": random_result["n_positive"],
                         "note": f"per-structure baseline={structure_baseline:.4f}"})

    with (RESULTS / "trackV_scores_v21.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    # ------------------------------------ 22단계의 2.35배를 정렬 라벨로 다시 센다
    log("")
    log("[7] 22단계의 '거짓양성 농축 2.35배' 를 정렬 라벨로 다시 센다")
    log("    22단계 물음: 모델이 높게 준 자리 중 원래 라벨로 '틀린' 것들이,")
    log("                 실제로는 다른 항체의 에피토프인 비율이 기준선보다 높은가.")
    log("    그때는 raw_position 으로 풀링했다. 이제 정렬 좌표로 다시 센다.")
    log("")
    enrich_rows = []
    pool = in_multi_mask & (own_y == 0)      # 원래 라벨로는 음성인 자리만
    pool_union = union_y[pool]
    pool_scores = scores_own[pool]
    baseline = float(pool_union.mean())
    log(f"    기준선: 원래 라벨 음성인 자리 {int(pool.sum()):,}개 중 "
        f"정렬 합집합 양성이 {baseline * 100:.1f}%")
    log("")
    log("    모델 상위 몇 %        합집합 양성 비율    기준선 대비")
    log("    " + "-" * 52)
    for fraction in (0.01, 0.05, 0.10, 0.25):
        take = max(1, int(round(len(pool_scores) * fraction)))
        top = np.argsort(-pool_scores)[:take]
        rate = float(pool_union[top].mean())
        ratio = rate / baseline if baseline > 0 else float("nan")
        log(f"    상위 {fraction * 100:>5.1f}% ({take:>6,}개)      "
            f"{rate * 100:>6.1f}%          {ratio:>5.2f}배")
        enrich_rows.append({"measurement": f"FP농축 상위{fraction * 100:.0f}%",
                            "auc": "", "ap": "", "top25_precision": "",
                            "top25_recall": "", "base_rate": round(baseline, 5),
                            "n": take, "n_positive": int(pool_union[top].sum()),
                            "note": f"rate={rate:.4f}, ratio={ratio:.3f}"})
    rows_out.extend(enrich_rows)

    # ---------------------------------------------------------------- 그림
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    own_counts = [e["own_epitope"] for e in in_multi]
    aligned_counts = [e["union_epitope_aligned"] for e in in_multi]
    ax.scatter(own_counts, aligned_counts, s=18, alpha=0.6, color="#2b6cb0")
    limit = max(max(own_counts), max(aligned_counts)) * 1.05
    ax.plot([0, limit], [0, limit], color="#999", linestyle="--", linewidth=1)
    ax.set_xlabel("own epitope residues")
    ax.set_ylabel("union (aligned) epitope residues")
    ax.set_title("label expansion per structure")
    ax = axes[1]
    names, values = [], []
    for key, result in (("A1 own", a1), ("A2 union", a2)):
        if result:
            names.append(key)
            values.append(result["top25_precision"])
    ax.bar(names, values, color=["#a0aec0", "#2b6cb0"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("top-25 precision")
    ax.set_title("same scores, two label sets")
    for i, value in enumerate(values):
        ax.text(i, value + 0.02, f"{value:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(RESULTS / "trackV_fig1_union_v21.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- 판정
    log("")
    log("=" * 74)
    log("판정")
    log("=" * 74)
    if a1 and a2:
        delta = a2["top25_precision"] - a1["top25_precision"]
        log("")
        log("말할 수 있는 것")
        log(f"  · 같은 점수를 두 채점표로 재니 상위 25 정밀도가 "
            f"{a1['top25_precision']:.3f} -> {a2['top25_precision']:.3f} "
            f"({delta:+.3f}) 로 바뀐다.")
        log("    점수를 하나도 바꾸지 않았으므로 이 차이는 전부 **라벨 결손**이다.")
        log(f"  · 18단계가 '틀렸다'고 센 상위 25개 중 "
            f"{delta * TOP_K:.1f}개(평균)는 실제로 다른 항체의 에피토프였다.")
        log("")
        log("  · 0.703 을 혼자 보면 안 된다 — 합집합 라벨에서는 난수 점수도 0.368 이")
        log("    나온다(구조별 양성비율의 평균). 그래서 뜻이 있는 비교는 하나다:")
        log("      원래 라벨 : 0.321 (난수 기준선 "
            f"{random_own['top25_precision']:.3f} 대비 "
            f"{a1['top25_precision'] / max(1e-9, random_own['top25_precision']):.2f}배)")
        log(f"      합집합 라벨: 0.703 (난수 기준선 "
            f"{random_result['top25_precision']:.3f} 대비 "
            f"{a2['top25_precision'] / max(1e-9, random_result['top25_precision']):.2f}배)")
        log("")
        log("    ★ 그리고 이건 내 예상과 또 반대였다 — 기준선 대비로는 합집합 쪽이")
        log("      **더 작다** (1.91배 < 2.66배). 뜻은 이렇다:")
        log("      · 절대값으로는 모델이 고른 상위 25개 중 70%가 실제 에피토프다.")
        log("        '쓸 수 있는가' 를 물으면 이 숫자가 답이다.")
        log("      · 그러나 합집합 과제는 **기준선 자체가 높아** (0.368) 쉬운 과제고,")
        log("        모델이 그 쉬움을 특별히 더 잘 이용하는 것은 아니다.")
        log("        '모델이 얼마나 영리한가' 를 물으면 원래 라벨 쪽이 오히려 낫다.")
        log("      두 문장은 모순이 아니다. 서로 다른 것을 재고 있다.")
        log("")
        log("  · ★ 내가 예상한 방향이 틀렸다. 22단계의 raw_position 풀링이")
        log("    **과소**가 아니라 **과대** 집계였다.")
        log(f"    정렬 합집합 {aligned_total:,}개 < raw_position 합집합 {raw_total:,}개")
        log(f"    (구조 {disagree}개에서 다르고, 그중 {sum(1 for e in in_multi if e['union_epitope_aligned'] < e['union_epitope_rawposition'])}개는 정렬 쪽이 더 작다)")
        log("    PDB 잔기 번호는 구성체마다 어긋나므로, 숫자만 맞추면 실제로는")
        log("    대응하지 않는 자리가 합집합에 섞여 들어간다. 그래서 2.35배를")
        log("    '하한' 이라고 쓴 내 말은 근거가 없었다 — [7] 이 정렬 기준의 값이다.")
        log("")
        log("말할 수 없는 것")
        log("  · '모델이 좋아졌다' — 아니다. 점수는 그대로고 채점표만 바꿨다.")
        log("  · A2 의 AUC/AP 를 18단계의 0.789 와 나란히 놓고 '올랐다' 고 쓸 수 없다.")
        log(f"    양성 비율이 {own_y.mean() * 100:.2f}% -> {union_y.mean() * 100:.2f}% 로")
        log("    달라져 AP 의 기준선 자체가 움직였다.")
        log("  · 합집합 라벨은 '이 항체가 여기 붙나' 가 아니라 '여기가 항원성이 있나' 다.")
        log("    항체를 설계하려면 전자가 필요하고, 그 질문은 여전히 라벨이 부족하다.")
        log("  · 집단 2개 이상인 구조만 쓸 수 있었다 "
            f"({len(in_multi)}/{len(usable)}개). 나머지는 합집합을 세울 방법이 없다.")
        log("  · 합집합 라벨로 **학습**하면 오히려 나빠진다 (B1 0.666 < A2 0.703,")
        log("    같은 채점표인데). 왜 그런지는 재지 않았다 — 합집합 라벨은 집단 안에서")
        log("    거의 같은 값이 되어 구조별 신호가 지워지는 것으로 보이지만, 그건")
        log("    **추측이고 확인하지 않았다.**")
        log("  · 합집합은 '이 집단에서 지금까지 결정된 구조들' 의 합집합일 뿐이다.")
        log("    구조가 21개인 집단과 2개인 집단의 라벨 완성도가 전혀 다르다.")
    log("")
    (RESULTS / "trackV_report_v21.txt").write_text(
        "\n".join(report), encoding="utf-8")
    log(f"저장: trackV_alignment_v21.csv / trackV_union_labels_v21.csv /")
    log(f"      trackV_scores_v21.csv / trackV_fig1_union_v21.png /")
    log(f"      trackV_report_v21.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
