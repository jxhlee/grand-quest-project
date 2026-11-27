"""
18단계 (v13) — 에피토프 예측 더 밀기: 다중 규모 패치 · 2차구조 대리지표 · 구조 내 순위

17단계에서 얻은 것
--------------------
항원 사슬만 떼어낸 구조에서 노출도를 재어 넣자 서열만(AUC 0.732) → 서열+3차원(0.770)
으로 올랐다. 라벨 섞기 대조는 0.492 로 깨끗했다.

이번에 더 넣는 것 — 네 가지, 각각 왜 그럴 법한지
--------------------------------------------------

① 다중 규모 공간 패치 (6 / 10 / 14 Å)
   17단계는 10 Å 하나만 봤다. 항체 접촉면은 지름 20~30 Å 쯤이고 CDR 고리 하나가
   닿는 범위는 그보다 훨씬 좁다. 규모마다 보이는 것이 다르므로 세 개를 함께 본다.

② 2차구조 대리지표 (외부 프로그램 없이)
   에피토프는 고리(loop)에 몰리는 경향이 있다고 알려져 있다. 나선/병풍/고리는
   **CA 원자 사이 거리 패턴**으로 구별된다 — 서열상 i±2 떨어진 CA 사이 거리가
   나선은 약 6 Å, 병풍은 약 13 Å 이다. DSSP 같은 외부 프로그램이 없어도
   이 거리 몇 개로 2차구조를 상당히 가늠할 수 있다.
   (DSSP 를 쓰면 더 정확하지만 hmmscan 때처럼 바이너리가 없다. 대리지표로 간다.)

③ ★ 구조 안에서의 순위 (백분위)
   이게 가장 기대되는 것이다. 평가 지표가 **구조마다 상위 25개**를 고르는 것인데,
   모델은 지금 절대값(rsa 0.36 등)으로 판단한다. 그런데 노출도의 절대 수준은
   단백질마다 다르다 — 작고 둥근 단백질은 전체가 노출돼 있고 큰 복합체는 대부분
   묻혀 있다. **'이 단백질 안에서 몇 번째로 노출된 자리인가'** 가 지표에 더 맞는 질문이다.
   그래서 구조별 백분위 순위를 특징으로 넣는다.

④ 씨앗 앙상블 (3개 평균)
   효과는 작지만 분산이 줄어, 작은 개선을 측정할 수 있게 된다.

★ 17단계와 같은 함정 회피를 유지한다
  노출도는 **항원 사슬만 떼어낸 구조**에서 잰다. 복합체에서 재면 정답을 베끼는 것이다.

각 항목을 **따로 켜가며** 측정한다. 한꺼번에 넣고 "올랐다" 고 쓰면
무엇이 기여했는지 알 수 없다 (v7 에서 그 실수를 했다 — 개선이 기본 조정에서 왔다).

입력:
  data/raw/structures/*.cif                (이미 받아둔 것, 새 다운로드 없음)
  results/trackB2_structures_v2.csv, trackB2_epitope_v2.csv
  data/processed/pairs_v4.csv
  results/v6_antigen_lm.joblib

출력 (results/):
  trackN_geometry_v13.csv        잔기별 기하 특징 (캐시)
  trackN_epitope_v13.csv         설정별 성능
  trackN_fig1_configs_v13.png
  trackN_report_v13.txt

실행:
  python scripts/stage18_epitope_geom_v13.py
"""

import csv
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

from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402
from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, MAX_ASA, HYDRO, CHARGE, VOLUME, AROMATIC, POLAR, THREE_TO_ONE,
    LoadedLM, chain_sequence, map_observed, physchem_window, top_k_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCT_DIR = PROJECT_ROOT / "data" / "raw" / "structures"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
EPITOPE = PROJECT_ROOT / "results" / "trackB2_epitope_v2.csv"
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "trackN_geometry_v13.csv"

SEED = 20261127
SEEDS = (20261127, 7, 99)
N_SPLITS = 5
TOP_K = 25
GBM_ITERS = 250
PATCH_RADII = (6.0, 10.0, 14.0)
LOCAL_WINDOW = 4

FIELDS = ["pdb_id", "antigen_chain", "raw_position", "residue",
          "rsa", "sasa", "protrusion",
          "local_rsa_mean", "local_rsa_max",
          "ss_d2", "ss_d3", "ss_d4", "curvature"]
for radius in PATCH_RADII:
    tag = int(radius)
    FIELDS += [f"p{tag}_count", f"p{tag}_rsa_mean", f"p{tag}_rsa_max",
               f"p{tag}_hydro", f"p{tag}_charge", f"p{tag}_polar"]


def compute_geometry(log):
    """항원 단독 구조에서 잔기별 기하 특징을 계산한다."""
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

        isolated = Structure.Structure("iso")
        new_model = Model.Model(0)
        isolated.add(new_model)
        kept = {}
        for chain_id in antigen_ids:
            if chain_id not in model:
                continue
            sequence, residues = chain_sequence(model[chain_id])
            if len(sequence) < 20:
                continue
            clone = copy.deepcopy(model[chain_id])
            for residue in list(clone):
                if residue.id[0] != " " or "CA" not in residue:
                    clone.detach_child(residue.id)
            new_model.add(clone)
            kept[chain_id] = (sequence, residues)
        if not kept:
            stats["쓸사슬없음"] += 1
            continue
        try:
            sasa_calculator.compute(isolated, level="R")
        except Exception:                                    # noqa: BLE001
            stats["SASA실패"] += 1
            continue

        sasa_of = {}
        for clone in new_model:
            for residue in clone:
                sasa_of[(clone.id, residue.id)] = getattr(residue, "sasa", None)

        coords, owners, rsa_all, letters = [], [], [], []
        for chain_id, (_sequence, residues) in kept.items():
            for residue in residues:
                raw = sasa_of.get((chain_id, residue.id))
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                coords.append(residue["CA"].coord)
                owners.append((chain_id, residue.id))
                letters.append(letter)
                rsa_all.append(np.nan if raw is None
                               else raw / MAX_ASA.get(letter, 200.0))
        coords = np.asarray(coords, dtype=float)
        rsa_all = np.asarray(rsa_all, dtype=float)
        hydro_all = np.array([HYDRO.get(c, 0.0) for c in letters])
        charge_all = np.array([CHARGE.get(c, 0.0) for c in letters])
        polar_all = np.array([1.0 if c in POLAR else 0.0 for c in letters])
        centroid = coords.mean(axis=0)
        radius_g = float(np.sqrt(((coords - centroid) ** 2).sum(axis=1).mean())) or 1.0
        index_of = {key: i for i, key in enumerate(owners)}

        for chain_id, (sequence, residues) in kept.items():
            mapping = map_observed(aligner, reference[:len(sequence) + 50],
                                   sequence)
            chain_rsa = []
            for residue in residues:
                raw = sasa_of.get((chain_id, residue.id))
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                chain_rsa.append(None if raw is None
                                 else raw / MAX_ASA.get(letter, 200.0))
            chain_coords = np.asarray([r["CA"].coord for r in residues],
                                      dtype=float)

            for position, (residue, reference_index) in enumerate(
                    zip(residues, mapping)):
                if reference_index is None:
                    continue
                raw = sasa_of.get((chain_id, residue.id))
                if raw is None:
                    continue
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                rsa = raw / MAX_ASA.get(letter, 200.0)
                coord = residue["CA"].coord

                row = {
                    "pdb_id": pdb, "antigen_chain": chain_id,
                    "raw_position": reference_index + 1, "residue": letter,
                    "rsa": round(rsa, 5), "sasa": round(float(raw), 3),
                    "protrusion": round(
                        float(np.linalg.norm(coord - centroid)) / radius_g, 5),
                }
                window = [v for v in
                          chain_rsa[max(0, position - LOCAL_WINDOW):
                                    position + LOCAL_WINDOW + 1] if v is not None]
                row["local_rsa_mean"] = round(float(np.mean(window)), 5) if window else 0.0
                row["local_rsa_max"] = round(float(np.max(window)), 5) if window else 0.0

                # ② 2차구조 대리지표 — 서열상 i±k 떨어진 CA 사이 거리
                #    나선은 가깝고(약 6 A) 병풍은 멀다(약 13 A)
                for gap, name in ((2, "ss_d2"), (3, "ss_d3"), (4, "ss_d4")):
                    lo, hi = position - gap, position + gap
                    if 0 <= lo and hi < len(chain_coords):
                        row[name] = round(float(np.linalg.norm(
                            chain_coords[hi] - chain_coords[lo])), 4)
                    else:
                        row[name] = -1.0
                # 국소 곡률: 앞뒤 CA 를 이은 두 벡터의 각도
                if 0 < position < len(chain_coords) - 1:
                    before = chain_coords[position - 1] - coord
                    after = chain_coords[position + 1] - coord
                    norm = (np.linalg.norm(before) * np.linalg.norm(after))
                    row["curvature"] = round(
                        float(before @ after / norm), 5) if norm else 0.0
                else:
                    row["curvature"] = 0.0

                # ① 다중 규모 공간 패치
                distances = np.sqrt(((coords - coord) ** 2).sum(axis=1))
                self_index = index_of.get((chain_id, residue.id))
                for patch_radius in PATCH_RADII:
                    tag = int(patch_radius)
                    near = distances < patch_radius
                    if self_index is not None:
                        near[self_index] = False
                    count = int(near.sum())
                    row[f"p{tag}_count"] = count
                    if count:
                        near_rsa = rsa_all[near]
                        valid = ~np.isnan(near_rsa)
                        row[f"p{tag}_rsa_mean"] = round(
                            float(near_rsa[valid].mean()), 5) if valid.any() else 0.0
                        row[f"p{tag}_rsa_max"] = round(
                            float(near_rsa[valid].max()), 5) if valid.any() else 0.0
                        row[f"p{tag}_hydro"] = round(float(hydro_all[near].mean()), 5)
                        row[f"p{tag}_charge"] = round(float(charge_all[near].sum()), 5)
                        row[f"p{tag}_polar"] = round(float(polar_all[near].mean()), 5)
                    else:
                        for suffix in ("rsa_mean", "rsa_max", "hydro",
                                       "charge", "polar"):
                            row[f"p{tag}_{suffix}"] = 0.0
                rows.append(row)
        stats["성공"] += 1
        if (n + 1) % 50 == 0:
            log(f"    {n + 1}/{len(structures)} 구조 처리")
    log(f"    처리 결과: {dict(stats)}")
    return rows


def main():
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("18단계 (v13) — 에피토프 예측 더 밀기")
    log("=" * 70)
    log("")
    log("17단계: 서열만 0.732 -> 서열+3차원 0.770 (대조 0.492)")
    log("이번에 더 넣는 것: 다중 규모 패치 / 2차구조 대리지표 / 구조 내 순위 / 씨앗 앙상블")
    log("각 항목을 따로 켜가며 측정한다 — 한꺼번에 넣으면 무엇이 기여했는지 모른다.")
    log("")

    log("[1] 기하 특징")
    if CACHE.exists():
        with CACHE.open(encoding="utf-8", newline="") as handle:
            geometry_rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(geometry_rows)}행")
    else:
        log("  cif 에서 계산 중 (이미 받아둔 파일만 쓴다)...")
        geometry_rows = compute_geometry(log)
        if not geometry_rows:
            log("  계산된 행이 없다. 중단.")
            return 1
        with CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(geometry_rows)
        log(f"  저장: {CACHE.name} ({len(geometry_rows)}행)")

    geometry_of = {(r["pdb_id"], int(r["raw_position"])): r
                   for r in geometry_rows}

    # ---------------------------------------------- 라벨 합치기
    log("")
    log("[2] 실측 에피토프 라벨과 합치기")
    epitope_of = defaultdict(set)
    for row in csv.DictReader(EPITOPE.open(encoding="utf-8", newline="")):
        epitope_of[row["pdb_id"]].add(int(row["raw_position"]))
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    cluster_of = {}
    for row in csv.DictReader(PAIRS.open(encoding="utf-8", newline="")):
        cluster_of.setdefault(row["heavy_entity"], row["antigen_cluster"])

    lm = LoadedLM(AG_LM)
    geometry_keys = [f for f in FIELDS
                     if f not in ("pdb_id", "antigen_chain", "raw_position",
                                  "residue")]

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
            if geometry is None:
                continue
            records.append({
                "pdb": pdb, "cluster": cluster, "position": position,
                "residue": sequence[position - 1],
                "relative": position / len(sequence), "length": len(sequence),
                "label": 1 if position in labels else 0,
                "geometry": np.array([float(geometry[k]) for k in geometry_keys],
                                     dtype=np.float32),
                "window": physchem_window(sequence, position - 1),
                "embedding": embedding_at.get(
                    position - 1, np.zeros(lm.dimension, dtype=np.float32)),
            })
    labels = np.array([r["label"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    log(f"  예제 {len(records)}개, 양성 {labels.mean() * 100:.1f}%, "
        f"구조 {len(set(pdbs))}개, 항원 집단 {len(set(clusters))}개")

    # ---------------------------------------------- ③ 구조 내 순위
    log("")
    log("[3] 구조 안에서의 순위(백분위) 만들기")
    log("    평가가 '구조마다 상위 25개' 인데 모델은 절대값으로 판단한다.")
    log("    노출도의 절대 수준은 단백질마다 다르므로 구조별 백분위를 넣는다.")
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
    log(f"    순위 특징 {len(rank_keys)}개 ({', '.join(rank_keys)})")

    # ---------------------------------------------- 특징 블록
    # 블록을 완전히 분리한다 — 어느 항목이 기여했는지 알려면 섞이면 안 된다.
    #   surf       : 노출도 자체 (rsa, sasa, protrusion, 서열상 국소 노출도)
    #   patch10    : 10 A 공간 이웃 성질
    #   multiscale : 6 A / 14 A 공간 이웃 성질
    #   ss         : 2차구조 대리지표 + 곡률
    #   rank       : 구조 내 백분위
    surf_index = [geometry_keys.index(k) for k in geometry_keys
                  if not k.startswith(("p6_", "p10_", "p14_", "ss_", "curv"))]
    patch10_index = [geometry_keys.index(k) for k in geometry_keys
                     if k.startswith("p10_")]
    multiscale_index = [geometry_keys.index(k) for k in geometry_keys
                        if k.startswith(("p6_", "p14_"))]
    ss_index = [geometry_keys.index(k) for k in geometry_keys
                if k.startswith(("ss_", "curv"))]

    def build(keys):
        blocks = []
        if "residue" in keys:
            onehot_residue = np.zeros((len(records), 20), dtype=np.float32)
            for i, record in enumerate(records):
                position = AA20.find(record["residue"])
                if position >= 0:
                    onehot_residue[i, position] = 1.0
            blocks.append(onehot_residue)
        if "window" in keys:
            blocks.append(np.vstack([r["window"] for r in records]))
        if "position" in keys:
            blocks.append(np.array([[r["relative"], r["length"]]
                                    for r in records], dtype=np.float32))
        if "embedding" in keys:
            blocks.append(np.vstack([r["embedding"] for r in records]))
        matrix = np.vstack([r["geometry"] for r in records])
        if "surf" in keys:
            blocks.append(matrix[:, surf_index])
        if "patch10" in keys:
            blocks.append(matrix[:, patch10_index])
        if "multiscale" in keys:
            blocks.append(matrix[:, multiscale_index])
        if "ss" in keys:
            blocks.append(matrix[:, ss_index])
        if "rank" in keys:
            blocks.append(np.vstack([r["rank_vector"] for r in records]))
        return np.hstack(blocks)

    unique_clusters = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique_clusters)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def run(keys, seeds=SEEDS, shuffle_labels=False):
        matrix = build(keys)
        scores = np.zeros(len(records))
        for fold in folds:
            test = np.isin(clusters, list(fold))
            train = ~test
            if train.sum() < 100 or test.sum() < 20:
                continue
            fold_scores = np.zeros(int(test.sum()))
            used = 0
            for seed in seeds:
                y_train = labels[train]
                if shuffle_labels:
                    y_train = y_train.copy()
                    np.random.default_rng(seed).shuffle(y_train)
                if len(set(y_train)) < 2:
                    continue
                model = HistGradientBoostingClassifier(
                    max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                    l2_regularization=1.0, random_state=seed)
                model.fit(matrix[train], y_train)
                fold_scores += model.predict_proba(matrix[test])[:, 1]
                used += 1
            if used:
                scores[test] = fold_scores / used
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
        precision, recall = top_k_metrics(labels, scores, pdbs, TOP_K)
        return auc, ap, precision, recall

    log("")
    log("[4] 설정별 성능 (항원 집단 단위 5겹, 씨앗 3개 앙상블)")
    log("")
    log("    설정                                      AUC      AP    상위25정밀  재현")
    log("    " + "-" * 72)

    SEQ = ["residue", "window", "position", "embedding"]
    ALL_GEOM = ["surf", "patch10", "multiscale", "ss", "rank"]
    configs = [
        ("① 서열만 (기준선)", SEQ, (SEED,)),
        ("② + 노출도 (17단계 ⑥ 재현)", SEQ + ["surf"], (SEED,)),
        ("③ + 10Å 공간 패치", SEQ + ["surf", "patch10"], (SEED,)),
        ("④ + 씨앗 3개 앙상블", SEQ + ["surf", "patch10"], SEEDS),
        ("⑤ + 다중 규모 패치 (6·14Å)",
         SEQ + ["surf", "patch10", "multiscale"], SEEDS),
        ("⑥ + 2차구조 대리지표",
         SEQ + ["surf", "patch10", "multiscale", "ss"], SEEDS),
        ("⑦ ★ + 구조 내 순위", SEQ + ALL_GEOM, SEEDS),
        ("⑧ 기하만 (서열 없이)", ALL_GEOM, SEEDS),
    ]
    rows_out = []
    for name, keys, seeds in configs:
        auc, ap, precision, recall = run(keys, seeds)
        log(f"    {name:40s} {auc:.3f}  {ap:.3f}   {precision:.3f}  {recall:.3f}")
        rows_out.append({"config": name, "auc": round(auc, 4), "ap": round(ap, 4),
                         "top25_precision": round(precision, 4),
                         "top25_recall": round(recall, 4),
                         "n_features": build(keys).shape[1]})
    auc, ap, precision, recall = run(SEQ + ALL_GEOM, SEEDS,
                                     shuffle_labels=True)
    log(f"    {'대조: 라벨 섞음':40s} {auc:.3f}  {ap:.3f}   "
        f"{precision:.3f}  {recall:.3f}")
    rows_out.append({"config": "대조: 라벨 섞음", "auc": round(auc, 4),
                     "ap": round(ap, 4),
                     "top25_precision": round(precision, 4),
                     "top25_recall": round(recall, 4), "n_features": 0})

    with (RESULTS / "trackN_epitope_v13.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc", "ap", "top25_precision", "top25_recall",
            "n_features"])
        writer.writeheader()
        writer.writerows(rows_out)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정 — 무엇이 실제로 기여했나")
    log("=" * 70)
    log("")
    previous = None
    for row in rows_out:
        if row["config"].startswith("대조") or row["config"].startswith("⑧"):
            continue
        if previous is None:
            log(f"  {row['config']:40s} AUC {row['auc']:.3f}  AP {row['ap']:.3f}")
        else:
            d_auc = row["auc"] - previous["auc"]
            d_ap = row["ap"] - previous["ap"]
            verdict = "기여" if d_auc > 0.004 else ("미미" if d_auc > -0.004
                                                  else "역효과")
            log(f"  {row['config']:40s} AUC {row['auc']:.3f} ({d_auc:+.3f})  "
                f"AP {row['ap']:.3f} ({d_ap:+.3f})  -> {verdict}")
        previous = row

    baseline = rows_out[0]
    best = max((r for r in rows_out if not r["config"].startswith("대조")),
               key=lambda r: r["auc"])
    control = rows_out[-1]
    log("")
    log(f"  서열만 {baseline['auc']:.3f} -> 최고 {best['auc']:.3f} "
        f"({best['auc'] - baseline['auc']:+.3f})   [{best['config']}]")
    log(f"  AP  {baseline['ap']:.3f} -> {best['ap']:.3f} "
        f"({best['ap'] - baseline['ap']:+.3f})")
    log(f"  상위25 정밀도 {baseline['top25_precision']:.3f} -> "
        f"{best['top25_precision']:.3f}, 재현율 "
        f"{baseline['top25_recall']:.3f} -> {best['top25_recall']:.3f}")
    log(f"  대조(라벨 섞음) {control['auc']:.3f}")
    geometry_only = next((r for r in rows_out if r["config"].startswith("⑧")),
                         None)
    if geometry_only:
        log("")
        log(f"  기하만 (서열 없이) = AUC {geometry_only['auc']:.3f}, "
            f"AP {geometry_only['ap']:.3f}")
        if geometry_only["auc"] > baseline["auc"]:
            log("    -> **서열을 아예 빼도 서열만 쓴 것보다 높다.**")
            log("       에피토프를 정하는 것은 '무슨 아미노산인가' 보다")
            log("       '어디가 어떻게 드러나 있나' 다.")
        else:
            log("    -> 서열만 쓴 것보다는 낮다. 둘이 서로 다른 정보를 담고 있다.")

    log("")
    log("한계 (17단계와 공통, 그대로 유지)")
    log("  - 항원 구조가 복합체에서 온 것이므로 유도 적합이 반영돼 있을 수 있다.")
    log("  - '항원 구조를 알 때' 의 성능이다. 서열만 있는 새 항원에는 못 쓴다.")
    log("  - 좌표 없는 잔기(disordered) 제외 — 유연한 고리가 빠져 쉬운 쪽만 남았을 수 있다.")
    log("  - 다량체 항원은 다른 사슬에 덮인 면이 '묻힘' 으로 계산된다.")
    log("  - 2차구조는 DSSP 가 아니라 CA 거리 대리지표다. 나선/병풍 구분이 거칠다.")
    log("  - 구조 내 순위는 평가 지표(구조별 상위 25개)에 맞춘 특징이다.")
    log("    지표가 바뀌면 이 특징의 가치도 바뀐다.")

    # ---------------------------------------------- 그림
    names = ["(1) sequence only", "(2) + exposure", "(3) + 10A patch",
             "(4) + seed ensemble", "(5) + multiscale patch", "(6) + SS proxy",
             "(7) + within-structure rank", "(8) geometry only", "shuffled"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, key, title in ((axes[0], "auc", "AUC"), (axes[1], "ap", "AP"),
                           (axes[2], "top25_precision", "top-25 precision")):
        values = [r[key] for r in rows_out]
        colors = ["#4C72B0"] + ["#55A868"] * 6 + ["#8172B2", "#C44E52"]
        ax.bar(range(len(values)), values, color=colors[:len(values)])
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(names[:len(values)], rotation=28, ha="right",
                           fontsize=8)
        ax.set_title(title)
        if key == "auc":
            ax.axhline(0.5, color="#888", ls="--", lw=1)
    fig.suptitle("Epitope prediction v13: what each addition contributes",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackN_fig1_configs_v13.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackN_report_v13.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
