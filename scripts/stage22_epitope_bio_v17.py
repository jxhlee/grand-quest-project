"""
22단계 (v17) — 에피토프 예측 더 밀기: 생물학적 제약 세 가지 + 천장 측정

지금까지
---------
17~18단계에서 3차원 표면 정보를 넣어 AUC 0.732 → 0.789 (AP 0.201 → 0.264) 를 얻었다.
파라토프가 0.940 인데 에피토프는 0.789 — 세 모델 중 가장 낮고 올릴 여지가 크다.

이번에 넣는 것 — 전부 '서열·형태에 없던 새 정보' 다
------------------------------------------------------

① ★ 당사슬 (N-연결 글리코실화)
   항체가 붙으려면 그 자리가 **당으로 덮여 있지 않아야** 한다. N-X-S/T (X≠P)
   모티프에는 큰 당 사슬이 붙어 항체 접근을 물리적으로 막는다. HIV Env 와
   SARS-CoV-2 Spike 의 '글리칸 방패' 가 유명한 예다.
   당 사슬은 결정 구조에 잘 안 잡히거나 HETATM 으로만 있어서 지금까지 쓴
   단백질 좌표에는 **반영돼 있지 않다.** 서열에서 모티프를 찾아 넣는다.
   특징: sequon 여부 / 서열상 가장 가까운 sequon 까지 거리 /
        ★ **3차원상 가장 가까운 sequon 까지 거리** (당 사슬이 공간을 가린다)

② ★ 파트너 사슬에 덮인 면
   18단계는 항원 사슬 **전부를 함께** 두고 SASA 를 쟀다. 그러면 삼량체 Spike 처럼
   다량체인 항원은 사슬끼리 맞닿은 면이 '묻힘' 으로 계산된다 — 생물학적으로 맞다.
   그런데 **'혼자 있을 때는 드러나지만 파트너에 덮여 있는 자리'** 를 따로 구분하면
   더 정확하다. 사슬 하나만 떼어내 SASA 를 다시 재고 그 차이를 특징으로 쓴다.
   (다량체 항원이 175/290 구조다.)

③ ★ 집단 내 보존도
   바이러스 표면 단백질의 에피토프는 **면역 회피 압력** 때문에 변이가 쌓이는
   경향이 있다고 알려져 있다. 반대로 기능에 중요한 자리는 보존된다.
   같은 항원 집단 안의 서로 다른 항원 서열들을 정렬해 위치별 엔트로피를 낸다.
   (고유 서열 3개 이상인 집단이 62개다. 부족한 집단은 결측 표시를 함께 넣는다.)

★★ 그리고 이 과제의 천장을 측정한다
--------------------------------------
에피토프 예측이 0.789 에서 막히는 이유가 **모델 능력이 아니라 라벨 소음**일 수 있다.

    한 항원에는 에피토프가 **여러 개** 있다. 그런데 우리 라벨은 '이 구조에서
    이 항체가 닿은 자리' 뿐이다. 다른 항체의 에피토프였을 자리가 '음성' 으로
    들어가 있다. 모델이 그 자리를 양성으로 찍으면 **맞았는데 틀렸다고 채점된다.**

측정 방법: 같은 항원 집단에 구조가 2개 이상인 경우(집단 40개, 구조 201개),
모든 구조의 에피토프를 공통 좌표로 모아 **"어느 항체든 닿은 자리"** 라벨을 만든다.
같은 특징으로 두 라벨을 각각 맞혀 비교한다.

    풀링 라벨이 훨씬 잘 맞혀지면 -> 0.789 의 천장은 **라벨 소음**이었다.
    비슷하면 -> 모델·특징의 한계다.

어느 쪽이든 "앞으로 무엇을 해야 하는가" 가 달라지는 측정이다.

입력:
  data/raw/structures/*.cif            (이미 받아둔 것)
  results/trackN_geometry_v13.csv      (18단계 항원 기하 — 재사용)
  results/trackB2_structures_v2.csv, trackB2_epitope_v2.csv
  data/processed/pairs_v4.csv
  results/v6_antigen_lm.joblib

출력 (results/):
  trackR_bio_v17.csv         잔기별 새 특징 (캐시)
  trackR_results_v17.csv     설정별 성능
  trackR_ceiling_v17.csv     천장 실험
  trackR_fig1_v17.png
  trackR_report_v17.txt

실행:
  python scripts/stage22_epitope_bio_v17.py
"""

import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, MAX_ASA, THREE_TO_ONE,
    LoadedLM, chain_sequence, map_observed, physchem_window, top_k_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCT_DIR = PROJECT_ROOT / "data" / "raw" / "structures"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
EPITOPE = PROJECT_ROOT / "results" / "trackB2_epitope_v2.csv"
GEOMETRY = PROJECT_ROOT / "results" / "trackN_geometry_v13.csv"
PAIRS_CSV = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "trackR_bio_v17.csv"

SEED = 20261128
SEEDS = (20261128, 17, 404)
N_SPLITS = 5
TOP_K = 25
GBM_ITERS = 250
MIN_CLUSTER_SEQUENCES = 3      # 보존도를 계산할 최소 고유 서열 수
SEQUON = re.compile(r"N[^P][ST]")

BIO_FIELDS = ["pdb_id", "raw_position",
              "is_sequon", "sequon_seq_distance", "sequon_3d_distance",
              "sequon_count_nearby",
              "single_chain_rsa", "partner_buried",
              "conservation_entropy", "conservation_known"]


def compute_bio(log):
    """
    cif 를 한 번 더 훑어 두 가지를 구한다.
      - 사슬 **하나만** 떼어낸 SASA  (파트너에 덮인 면을 구분하기 위해)
      - 위치별 CA 좌표             (sequon 까지의 3차원 거리를 재기 위해)
    """
    import copy
    from Bio.Align import PairwiseAligner, substitution_matrices
    from Bio.PDB import MMCIFParser, Structure, Model
    from Bio.PDB.SASA import ShrakeRupley

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"
    parser = MMCIFParser(QUIET=True)
    sasa_calculator = ShrakeRupley()

    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = list(csv.DictReader(handle))

    rows, stats = [], Counter()
    for n, record in enumerate(structures):
        pdb = record["pdb_id"]
        path = STRUCT_DIR / f"{pdb}.cif"
        antigen_ids = [c for c in record["antigen_chains"].split(";") if c]
        reference = record["antigen_seq"]
        if not path.exists() or not antigen_ids or not reference:
            stats["입력부족"] += 1
            continue
        try:
            model = next(parser.get_structure(pdb, str(path)).get_models())
        except Exception:                                    # noqa: BLE001
            stats["파싱실패"] += 1
            continue

        # sequon 위치 (기준 서열 좌표, 1-based 의 N 자리)
        sequon_positions = [m.start() + 1 for m in SEQUON.finditer(reference)]

        per_position = {}
        for chain_id in antigen_ids:
            if chain_id not in model:
                continue
            sequence, residues = chain_sequence(model[chain_id])
            if len(sequence) < 20:
                continue
            # 이 사슬 **하나만** 담은 구조로 SASA
            isolated = Structure.Structure("one")
            new_model = Model.Model(0)
            isolated.add(new_model)
            clone = copy.deepcopy(model[chain_id])
            for residue in list(clone):
                if residue.id[0] != " " or "CA" not in residue:
                    clone.detach_child(residue.id)
            new_model.add(clone)
            try:
                sasa_calculator.compute(isolated, level="R")
            except Exception:                                # noqa: BLE001
                continue
            single = {residue.id: getattr(residue, "sasa", None)
                      for residue in clone}
            mapping = map_observed(aligner, reference[:len(sequence) + 50],
                                   sequence)
            for residue, raw_index in zip(residues, mapping):
                if raw_index is None:
                    continue
                raw = single.get(residue.id)
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                position = raw_index + 1
                if position in per_position:
                    continue
                per_position[position] = {
                    "single_rsa": (None if raw is None
                                   else raw / MAX_ASA.get(letter, 200.0)),
                    "ca": residue["CA"].coord,
                }
        if not per_position:
            stats["사슬없음"] += 1
            continue

        # sequon 들의 CA 좌표
        sequon_coords = [per_position[p]["ca"] for p in sequon_positions
                         if p in per_position]
        sequon_coords = (np.asarray(sequon_coords, dtype=float)
                         if sequon_coords else None)

        for position, item in per_position.items():
            if sequon_positions:
                seq_distance = min(abs(position - p) for p in sequon_positions)
            else:
                seq_distance = -1.0
            if sequon_coords is not None and len(sequon_coords):
                distances = np.sqrt(
                    ((sequon_coords - item["ca"]) ** 2).sum(axis=1))
                three_d = float(distances.min())
                nearby = int((distances < 15.0).sum())
            else:
                three_d, nearby = -1.0, 0
            rows.append({
                "pdb_id": pdb, "raw_position": position,
                "is_sequon": 1 if position in set(sequon_positions) else 0,
                "sequon_seq_distance": seq_distance,
                "sequon_3d_distance": round(three_d, 3),
                "sequon_count_nearby": nearby,
                "single_chain_rsa": ("" if item["single_rsa"] is None
                                     else round(item["single_rsa"], 5)),
                "partner_buried": "",          # 아래에서 채운다
                "conservation_entropy": "",    # 아래에서 채운다
                "conservation_known": 0,
            })
        stats["성공"] += 1
        if (n + 1) % 50 == 0:
            log(f"    {n + 1}/{len(structures)} 구조")
    log(f"    처리 결과: {dict(stats)}")
    return rows


def add_conservation(rows, log):
    """같은 항원 집단 안의 서로 다른 항원 서열을 정렬해 위치별 엔트로피를 낸다."""
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    cluster_of_entity, sequences_of_cluster = {}, defaultdict(set)
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        cluster_of_entity.setdefault(row["heavy_entity"], row["antigen_cluster"])
        if row["antigen_seq"]:
            sequences_of_cluster[row["antigen_cluster"]].add(row["antigen_seq"])

    entropy_of = {}
    done = 0
    for pdb, record in structures.items():
        cluster = cluster_of_entity.get(record["heavy_entity"])
        reference = record["antigen_seq"]
        if cluster is None or not reference:
            continue
        members = sequences_of_cluster.get(cluster, set())
        if len(members) < MIN_CLUSTER_SEQUENCES:
            continue
        counts = [Counter() for _ in range(len(reference))]
        for sequence in list(members)[:40]:          # 너무 큰 집단은 40개까지
            if sequence == reference:
                for i, letter in enumerate(reference):
                    counts[i][letter] += 1
                continue
            try:
                mapping = map_observed(aligner, reference, sequence)
            except Exception:                            # noqa: BLE001
                continue
            for query_index, reference_index in enumerate(mapping):
                if reference_index is not None and reference_index < len(counts):
                    counts[reference_index][sequence[query_index]] += 1
        table = {}
        for i, counter in enumerate(counts):
            total = sum(counter.values())
            if total < MIN_CLUSTER_SEQUENCES:
                continue
            probabilities = np.array([v / total for v in counter.values()])
            table[i + 1] = float(-(probabilities *
                                   np.log2(probabilities)).sum())
        entropy_of[pdb] = table
        done += 1
    log(f"    보존도 계산된 구조 {done}개 "
        f"(고유 서열 {MIN_CLUSTER_SEQUENCES}개 이상인 집단만)")

    for row in rows:
        table = entropy_of.get(row["pdb_id"])
        value = table.get(int(row["raw_position"])) if table else None
        if value is None:
            row["conservation_entropy"] = -1.0
            row["conservation_known"] = 0
        else:
            row["conservation_entropy"] = round(value, 5)
            row["conservation_known"] = 1
    return rows


def main():
    for path in (STRUCTURES, EPITOPE, GEOMETRY, PAIRS_CSV, AG_LM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            if path == GEOMETRY:
                print("먼저 scripts/stage18_epitope_geom_v13.py 를 실행하라.")
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("22단계 (v17) — 에피토프: 생물학적 제약 세 가지 + 천장 측정")
    log("=" * 70)
    log("")
    log("17~18단계로 0.732 -> 0.789 를 얻었다. 파라토프가 0.940 인데 에피토프는")
    log("0.789 — 세 모델 중 가장 낮다. 이번엔 서열·형태에 **없던** 정보를 넣는다.")
    log("  ① 당사슬(N-X-S/T) — 당이 덮은 자리는 항체가 못 닿는다")
    log("  ② 파트너 사슬에 덮인 면 — 혼자 있을 때 vs 다량체일 때의 차이")
    log("  ③ 집단 내 보존도 — 면역 회피 압력으로 에피토프는 변이가 쌓인다")
    log("")

    # ---------------------------------------------- 새 특징
    log("[1] 새 특징 (cif 한 번 더 훑기 — 새 다운로드 없음)")
    if CACHE.exists():
        with CACHE.open(encoding="utf-8", newline="") as handle:
            bio_rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(bio_rows):,}행")
    else:
        bio_rows = compute_bio(log)
        if not bio_rows:
            log("  계산된 행이 없다. 중단.")
            return 1
        log("  집단 내 보존도 계산 중...")
        bio_rows = add_conservation(bio_rows, log)
        with CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=BIO_FIELDS)
            writer.writeheader()
            writer.writerows(bio_rows)
        log(f"  저장: {CACHE.name} ({len(bio_rows):,}행)")

    bio_of = {(r["pdb_id"], int(r["raw_position"])): r for r in bio_rows}

    # ---------------------------------------------- 18단계 기하 + 라벨
    log("")
    log("[2] 18단계 기하와 합치기")
    with GEOMETRY.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        geometry_keys = [f for f in reader.fieldnames
                         if f not in ("pdb_id", "antigen_chain",
                                      "raw_position", "residue")]
        geometry_of = {}
        for row in reader:
            geometry_of[(row["pdb_id"], int(row["raw_position"]))] = \
                np.array([float(row[k]) for k in geometry_keys],
                         dtype=np.float32)
    log(f"  18단계 기하 특징 {len(geometry_keys)}개")

    epitope_of = defaultdict(set)
    for row in csv.DictReader(EPITOPE.open(encoding="utf-8", newline="")):
        epitope_of[row["pdb_id"]].add(int(row["raw_position"]))
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    cluster_of = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        cluster_of.setdefault(row["heavy_entity"], row["antigen_cluster"])

    lm = LoadedLM(AG_LM)
    bio_keys = ["is_sequon", "sequon_seq_distance", "sequon_3d_distance",
                "sequon_count_nearby", "single_chain_rsa", "partner_buried",
                "conservation_entropy", "conservation_known"]

    records = []
    for pdb, record in structures.items():
        if pdb not in epitope_of:
            continue
        cluster = cluster_of.get(record["heavy_entity"])
        sequence = record["antigen_seq"]
        if cluster is None or not sequence:
            continue
        hidden, index = lm.positions(sequence[:900])
        embedding_at = {}
        if hidden is not None:
            for slot, position in enumerate(index):
                embedding_at[position] = hidden[slot]
        labels = epitope_of[pdb]
        for position in range(1, len(sequence) + 1):
            geometry = geometry_of.get((pdb, position))
            bio = bio_of.get((pdb, position))
            if geometry is None or bio is None:
                continue
            multimer_rsa = float(geometry[geometry_keys.index("rsa")])
            single = bio["single_chain_rsa"]
            single_rsa = float(single) if single not in ("", None) else multimer_rsa
            bio_vector = np.array([
                float(bio["is_sequon"]),
                float(bio["sequon_seq_distance"]),
                float(bio["sequon_3d_distance"]),
                float(bio["sequon_count_nearby"]),
                single_rsa,
                single_rsa - multimer_rsa,          # 파트너에 덮인 몫
                float(bio["conservation_entropy"]),
                float(bio["conservation_known"]),
            ], dtype=np.float32)
            records.append({
                "pdb": pdb, "cluster": cluster, "position": position,
                "residue": sequence[position - 1],
                "relative": position / len(sequence), "length": len(sequence),
                "label": 1 if position in labels else 0,
                "geometry": geometry,
                "bio": bio_vector,
                "window": physchem_window(sequence, position - 1),
                "embedding": embedding_at.get(
                    position - 1, np.zeros(lm.dimension, dtype=np.float32)),
            })

    labels = np.array([r["label"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    log(f"  예제 {len(records):,}개, 양성 {labels.mean() * 100:.1f}%, "
        f"구조 {len(set(pdbs))}개, 항원 집단 {len(set(clusters))}개")

    # ---------------------------------------------- 사전 확인
    log("")
    log("[3] 새 특징이 신호를 담았나")
    log("")
    log("    특징                         에피토프    비에피토프      차이")
    log("    " + "-" * 58)
    names = ["sequon 여부", "sequon 서열거리", "★ sequon 3D거리",
             "sequon 15Å내 개수", "단일사슬 노출도", "★ 파트너에 덮인 몫",
             "★ 집단내 보존도 엔트로피", "보존도 있음"]
    matrix_bio = np.vstack([r["bio"] for r in records])
    for column, name in enumerate(names):
        values = matrix_bio[:, column]
        if name == "★ 집단내 보존도 엔트로피":
            keep = matrix_bio[:, 7] > 0.5
            if keep.sum() < 100:
                log(f"    {name:26s} (표본 부족)")
                continue
            positive = values[keep & (labels == 1)].mean()
            negative = values[keep & (labels == 0)].mean()
        else:
            positive, negative = values[labels == 1].mean(), values[labels == 0].mean()
        log(f"    {name:26s} {positive:9.3f} {negative:12.3f} "
            f"{positive - negative:+10.3f}")

    # ---------------------------------------------- 블록
    def build(keys, subset=None):
        picked = records if subset is None else [records[i] for i in subset]
        parts = []
        if "residue" in keys:
            onehot = np.zeros((len(picked), 20), dtype=np.float32)
            for i, record in enumerate(picked):
                at = AA20.find(record["residue"])
                if at >= 0:
                    onehot[i, at] = 1.0
            parts.append(onehot)
            parts.append(np.vstack([r["window"] for r in picked]))
            parts.append(np.array([[r["relative"], r["length"]]
                                   for r in picked], dtype=np.float32))
        if "embedding" in keys:
            parts.append(np.vstack([r["embedding"] for r in picked]))
        if "geometry" in keys:
            parts.append(np.vstack([r["geometry"] for r in picked]))
        if "glyco" in keys:
            parts.append(np.vstack([r["bio"][:4] for r in picked]))
        if "partner" in keys:
            parts.append(np.vstack([r["bio"][4:6] for r in picked]))
        if "conservation" in keys:
            parts.append(np.vstack([r["bio"][6:8] for r in picked]))
        return np.hstack(parts)

    unique = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def run(keys, target=None, groups=None, subset=None, shuffle=False,
            return_scores=False):
        matrix = build(keys, subset)
        y = labels if target is None else target
        cluster_array = clusters if groups is None else groups
        pdb_array = pdbs if subset is None else pdbs[subset]
        if subset is not None and target is None:
            y = labels[subset]
        scores = np.zeros(len(y))
        for fold in folds:
            test = np.isin(cluster_array, list(fold))
            train = ~test
            if train.sum() < 200 or test.sum() < 50:
                continue
            accumulated = np.zeros(int(test.sum()))
            used = 0
            for seed in SEEDS:
                y_train = y[train]
                if shuffle:
                    y_train = y_train.copy()
                    np.random.default_rng(seed).shuffle(y_train)
                if len(set(y_train)) < 2:
                    continue
                model = HistGradientBoostingClassifier(
                    max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                    l2_regularization=1.0, random_state=seed)
                model.fit(matrix[train], y_train)
                accumulated += model.predict_proba(matrix[test])[:, 1]
                used += 1
            if used:
                scores[test] = accumulated / used
        auc = float(roc_auc_score(y, scores))
        ap = float(average_precision_score(y, scores))
        precision, recall = top_k_metrics(y, scores, pdb_array, TOP_K)
        if return_scores:
            return auc, ap, precision, recall, scores
        return auc, ap, precision, recall

    log("")
    log("[4] 설정별 성능 (항원 집단 단위 5겹, 씨앗 3개)")
    log("")
    log("    설정                                      AUC      AP    상위25정밀  재현")
    log("    " + "-" * 72)
    BASE = ["residue", "embedding", "geometry"]
    configs = [
        ("① 18단계 재현 (서열 + 3차원)", BASE),
        ("② ★ + 당사슬", BASE + ["glyco"]),
        ("③ ★ + 파트너에 덮인 면", BASE + ["glyco", "partner"]),
        ("④ ★ + 집단내 보존도", BASE + ["glyco", "partner", "conservation"]),
        ("⑤ 새 특징만 (18단계 기하 없이)",
         ["residue", "embedding", "glyco", "partner", "conservation"]),
    ]
    rows_out = []
    for name, keys in configs:
        auc, ap, precision, recall = run(keys)
        log(f"    {name:40s} {auc:.3f}  {ap:.3f}   {precision:.3f}  {recall:.3f}")
        rows_out.append({"config": name, "auc": round(auc, 4),
                         "ap": round(ap, 4),
                         "top25_precision": round(precision, 4),
                         "top25_recall": round(recall, 4)})
    auc, ap, precision, recall = run(
        BASE + ["glyco", "partner", "conservation"], shuffle=True)
    log(f"    {'대조: 라벨 섞음':40s} {auc:.3f}  {ap:.3f}   "
        f"{precision:.3f}  {recall:.3f}")
    rows_out.append({"config": "대조: 라벨 섞음", "auc": round(auc, 4),
                     "ap": round(ap, 4),
                     "top25_precision": round(precision, 4),
                     "top25_recall": round(recall, 4)})

    with (RESULTS / "trackR_results_v17.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc", "ap", "top25_precision", "top25_recall"])
        writer.writeheader()
        writer.writerows(rows_out)

    log("")
    log("  기여도")
    previous = None
    for row in rows_out:
        if row["config"].startswith(("⑤", "대조")):
            continue
        if previous is not None:
            d_auc = row["auc"] - previous["auc"]
            d_ap = row["ap"] - previous["ap"]
            verdict = ("기여" if d_ap > 0.008 else
                       ("미미" if d_ap > -0.008 else "역효과"))
            log(f"    {row['config']:40s} AUC {d_auc:+.3f}  AP {d_ap:+.3f}  "
                f"-> {verdict}")
        previous = row

    # ---------------------------------------------- ★★ 천장 측정
    log("")
    log("=" * 70)
    log("[5] ★★ 천장 측정 — 0.789 를 막는 것이 모델인가 라벨인가")
    log("=" * 70)
    log("")
    log("  한 항원에는 에피토프가 여러 개 있는데, 라벨은 '이 구조의 이 항체가")
    log("  닿은 자리' 뿐이다. 다른 항체의 에피토프였을 자리가 음성으로 들어가 있다.")
    log("  같은 항원 집단에 구조가 2개 이상이면 에피토프를 모아")
    log("  '어느 항체든 닿은 자리' 라벨을 만들 수 있다.")
    log("")

    structures_per_cluster = defaultdict(set)
    for record in records:
        structures_per_cluster[record["cluster"]].add(record["pdb"])
    multi = {c for c, v in structures_per_cluster.items() if len(v) >= 2}
    log(f"  구조 2개 이상인 항원 집단 {len(multi)}개")
    log("")
    log("  [고침] 처음에는 '이 구조 라벨'(양성률 7.8%)과 '어느 항체든 라벨'(32.0%)의")
    log("  성능을 비교했는데, 두 교란이 있어 답을 주지 못했다:")
    log("    (1) 양성률이 4.1배 차이나 AP·상위k 가 비교 불가")
    log("    (2) 풀링 라벨은 집단 안 모든 구조가 같은 라벨 벡터를 공유한다.")
    log("        독립적인 라벨 패턴이 예제 수가 아니라 **집단 40개뿐**이다.")
    log("        AUC 가 내려간 것이 '라벨 소음이 없다' 인지 '풀링이 더 어렵다' 인지")
    log("        구분되지 않는다. (판정문도 AUC -0.127 을 '비슷하다' 로 출력했다.)")
    log("")
    log("  교란 없는 방식으로 바꾼다 — 직접 묻는다:")
    log("    **모델이 높게 찍었는데 음성으로 채점된 자리가,")
    log("      같은 항원의 다른 구조에서는 실제로 에피토프인가?**")
    log("")

    # (집단, 위치) -> 그 자리가 에피토프인 구조들의 집합
    epitope_structures = defaultdict(set)
    for record in records:
        if record["label"] == 1:
            epitope_structures[(record["cluster"], record["position"])].add(
                record["pdb"])

    subset = np.array([i for i, record in enumerate(records)
                       if record["cluster"] in multi])
    if len(subset) < 2000:
        log("  표본이 부족해 천장 측정을 생략한다.")
    else:
        keys = BASE + ["glyco", "partner", "conservation"]
        _auc, _ap, _p, _r, scores = run(keys, subset=subset,
                                        groups=clusters[subset],
                                        return_scores=True)
        own = labels[subset]

        # '다른 구조에서 에피토프' 플래그
        elsewhere = np.zeros(len(subset), dtype=int)
        for slot, i in enumerate(subset):
            record = records[i]
            holders = epitope_structures.get(
                (record["cluster"], record["position"]), set())
            elsewhere[slot] = 1 if (holders - {record["pdb"]}) else 0

        negatives = own == 0
        base_rate = float(elsewhere[negatives].mean())
        log(f"  대상 예제 {len(subset):,}개, 그중 음성 {int(negatives.sum()):,}개")
        log(f"  기준선: 전체 음성 중 '다른 구조에서 에피토프' 비율 = "
            f"{base_rate * 100:.1f}%")
        log("")
        log("    모델 상위 음성       그중 '다른 구조에서 에피토프'     기준선 대비")
        log("    " + "-" * 62)
        ceiling_rows = [{"group": "전체 음성 (기준선)",
                         "n": int(negatives.sum()),
                         "elsewhere_rate": round(base_rate, 4),
                         "enrichment": 1.0}]
        negative_scores = scores[negatives]
        negative_elsewhere = elsewhere[negatives]
        order = np.argsort(-negative_scores)
        for fraction in (0.01, 0.05, 0.10, 0.25):
            take = max(50, int(len(order) * fraction))
            picked = order[:take]
            rate = float(negative_elsewhere[picked].mean())
            log(f"    상위 {fraction * 100:4.0f}% ({take:6,}개)    "
                f"{rate * 100:9.1f}%              "
                f"{rate / max(base_rate, 1e-9):5.2f}배")
            ceiling_rows.append({
                "group": f"모델 상위 {fraction * 100:.0f}% 음성",
                "n": take, "elsewhere_rate": round(rate, 4),
                "enrichment": round(rate / max(base_rate, 1e-9), 3)})

        with (RESULTS / "trackR_ceiling_v17.csv").open(
                "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "group", "n", "elsewhere_rate", "enrichment"])
            writer.writeheader()
            writer.writerows(ceiling_rows)

        top1 = ceiling_rows[1]["enrichment"]
        log("")
        if top1 > 1.5:
            log(f"  -> **모델의 거짓양성이 '실제로는 에피토프인 자리' 에 몰려 있다 "
                f"({top1:.2f}배).**")
            log("     천장의 일부는 모델 능력이 아니라 **라벨 소음**이다.")
            log("     모델은 '항체가 붙을 수 있는 자리' 를 찾는데 채점표는")
            log("     '이 항체가 붙은 자리' 뿐이라 깎이고 있다.")
            log("     -> 앞으로 할 일: 항원별로 알려진 에피토프를 모아 라벨을 만들어야 한다.")
        elif top1 > 1.15:
            log(f"  -> 거짓양성이 약하게 몰려 있다 ({top1:.2f}배).")
            log("     라벨 소음이 일부 있지만 천장의 주된 원인은 아니다.")
        else:
            log(f"  -> 몰려 있지 않다 ({top1:.2f}배).")
            log("     모델의 거짓양성은 '다른 항체의 에피토프' 가 아니다.")
            log("     천장은 라벨 소음이 아니라 모델·특징의 한계다.")

    # ------------------------------------------- 당사슬: 적용되는 집단만
    log("")
    log("[6] 당사슬을 **적용되는 항원에서만** 다시 시험한다")
    log("")
    log("  [5] 까지에서 당사슬 특징이 기여하지 않았다(AP -0.002). 원인 추정:")
    log("  글리칸 방패는 HIV Env·SARS-CoV-2 Spike 처럼 **당이 빽빽한 바이러스")
    log("  표면 단백질**에서 중요한 현상이다. 그런데 우리 데이터는 사람 단백질과")
    log("  기타가 절반이 넘고, 290개 구조 중 63개는 sequon 이 아예 없다.")
    log("  전체 평균에 묻혔을 수 있으므로 해당 항원만 떼어 다시 본다.")
    log("")
    glyco_classes = {"HIV1_Env", "SARS-CoV-2_Spike", "Influenza_HA"}
    class_of = {}
    for pdb, record in structures.items():
        class_of[pdb] = record.get("antigen_class", "")
    glyco_subset = np.array([i for i, record in enumerate(records)
                             if class_of.get(record["pdb"]) in glyco_classes])
    if len(glyco_subset) < 3000:
        log(f"  해당 예제 {len(glyco_subset):,}개뿐 — 표본 부족으로 생략한다.")
    else:
        counts = Counter(class_of[records[i]["pdb"]] for i in glyco_subset)
        log(f"  대상 예제 {len(glyco_subset):,}개  {dict(counts)}")
        groups = clusters[glyco_subset]
        log("")
        log("    설정                             AUC      AP    상위25정밀")
        log("    " + "-" * 56)
        for name, keys in (("18단계 재현 (당사슬 없이)", BASE),
                           ("★ + 당사슬", BASE + ["glyco"])):
            auc, ap, precision, recall = run(keys, subset=glyco_subset,
                                             groups=groups)
            log(f"    {name:28s} {auc:.3f}  {ap:.3f}   {precision:.3f}")
            rows_out.append({"config": f"[당사슬 집단] {name}",
                             "auc": round(auc, 4), "ap": round(ap, 4),
                             "top25_precision": round(precision, 4),
                             "top25_recall": round(recall, 4)})
        with (RESULTS / "trackR_results_v17.csv").open(
                "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "config", "auc", "ap", "top25_precision", "top25_recall"])
            writer.writeheader()
            writer.writerows(rows_out)
        glyco_rows = [r for r in rows_out if r["config"].startswith("[당사슬")]
        if len(glyco_rows) == 2:
            d_auc = glyco_rows[1]["auc"] - glyco_rows[0]["auc"]
            d_ap = glyco_rows[1]["ap"] - glyco_rows[0]["ap"]
            log("")
            log(f"    당사슬이 더한 몫: AUC {d_auc:+.3f}, AP {d_ap:+.3f}")
            if d_ap > 0.01:
                log("    -> **당이 빽빽한 항원에서는 당사슬 특징이 기여한다.**")
                log("       전체 평균에서 안 보였던 것은 적용되지 않는 항원이 섞여서다.")
                log("       '특징이 쓸모없다' 가 아니라 '이 항원에서만 쓸모있다' 다.")
            else:
                log("    -> 여기서도 기여하지 않는다. 서열 모티프만으로는")
                log("       실제 당 사슬의 가림 효과를 못 담는 것으로 보인다.")

    log("")
    log("한계")
    log("  - 당사슬은 **서열 모티프로 추정**한 것이다. 실제로 당이 붙었는지는")
    log("    구조에 당이 잡혀야 알 수 있고, 모티프가 있어도 안 붙는 경우가 있다.")
    log("  - 보존도는 같은 집단(서열 유사도 0.7) 안의 서열로 쟀다. 집단이 느슨하면")
    log("    엔트로피가 '같은 단백질의 변이' 가 아니라 '다른 단백질과의 차이' 를 잰다.")
    log(f"    고유 서열 {MIN_CLUSTER_SEQUENCES}개 미만인 집단은 결측으로 뒀다.")
    log("  - 천장 측정의 풀링은 **같은 raw_position 끼리** 모았다. 집단 안 항원")
    log("    서열이 다르면 어긋날 수 있다 (16단계처럼 정렬로 맞추지 않았다).")
    log("  - 18단계와 공통 한계: 복합체 유래 구조(유도 적합), disordered 제외,")
    log("    '항원 구조를 알 때' 의 성능.")

    # ---------------------------------------------- 그림
    names_en = ["(1) stage18 (seq+3D)", "(2) + glycosylation",
                "(3) + partner burial", "(4) + conservation",
                "(5) new feats only", "shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title in ((axes[0], "auc", "AUC"), (axes[1], "ap", "AP")):
        values = [r[key] for r in rows_out]
        colors = ["#4C72B0"] + ["#55A868"] * 3 + ["#8172B2", "#C44E52"]
        ax.bar(range(len(values)), values, color=colors[:len(values)])
        ax.axhline(values[0], color="#4C72B0", ls=":", lw=1.4,
                   label="stage18 baseline")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(names_en[:len(values)], rotation=28, ha="right",
                           fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Epitope prediction v17: biological constraints", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackR_fig1_v17.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackR_report_v17.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
