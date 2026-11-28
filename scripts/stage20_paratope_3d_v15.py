"""
20단계 (v15) — 파라토프 예측에 항체 쪽 3차원 정보를 넣는다

왜 이걸 하는가
---------------
이 탐구의 최고 모델은 파라토프 예측(AUC 0.927 / AP 0.642)인데 **서열만 쓴다.**
17~18단계에서 에피토프 쪽에 3차원을 넣어 0.732 → 0.789 (AP +31%) 를 얻었다.
같은 처방을 항체 쪽에 쓰지 않을 이유가 없다.

그리고 서열이 볼 수 없는 것이 분명히 있다:
  **CDR 고리에서 그 잔기의 곁사슬이 바깥(항원 쪽)을 향하는가, 안쪽(항체 코어)을 향하는가.**
같은 아미노산이 같은 CDR 안에 있어도, 바깥을 향하면 닿고 안쪽을 향하면 안 닿는다.
이건 순수한 입체 정보다.

★ 순환 논리 회피 (17단계와 같은 규칙)
---------------------------------------
노출도를 **항체(Fv)만 떼어낸 구조**에서 잰다 — 항원 원자를 완전히 제거한다.
복합체에서 재면 파라토프는 항원에 덮여 있으므로 정답을 베끼는 것이 된다.
중쇄와 경쇄는 둘 다 항체이므로 **함께** 둔다 (VH/VL 계면은 파라토프가 아니다).

넣는 항체 쪽 3차원 특징
------------------------
  rsa, sasa              상대/절대 용매 접근도 (Fv 단독 기준)
  protrusion             Fv 무게중심에서의 거리 / 회전반경
  p6/p10/p14_*           공간 이웃(6·10·14 Å)의 노출도·소수성·전하·극성·개수
  ss_d2/d3/d4, curvature CA 거리 기반 2차구조 대리지표 + 국소 곡률
  ★ cdr_face_distance    **CDR 잔기들의 무게중심까지의 거리**
                         항원과 닿는 면은 CDR 들이 모여 만드는 면이다.
                         CDR 정의는 서열에서 미리 알 수 있으므로 누수가 아니다.
  ★ sidechain_outward    곁사슬이 Fv 코어의 반대쪽을 향하는가
                         (CA→곁사슬중심 벡터와 CA→Fv중심 벡터의 코사인, 음수면 바깥)
  rank_*                 구조 안에서의 백분위 (18단계에서 AP 를 가장 많이 올린 특징)

정답
-----
각 항체 잔기에서 **항원 원자까지의 최소 중원자 거리**를 cif 에서 직접 계산하고
4.5 Å 이하를 파라토프로 둔다 (트랙 B2 와 같은 기준).
트랙 B2 파일은 5 Å 안쪽 잔기만 기록돼 있어서 전체 잔기의 라벨을 다시 만든다.

출력 (results/):
  trackP_antibody_geom_v15.csv   항체 잔기별 3차원 특징 + 파라토프 라벨 (캐시)
  trackP_results_v15.csv         설정별 성능
  trackP_fig1_v15.png
  trackP_report_v15.txt

실행:
  python scripts/stage20_paratope_3d_v15.py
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

from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, MAX_ASA, HYDRO, CHARGE, VOLUME, AROMATIC, POLAR, THREE_TO_ONE,
    LoadedLM, chain_sequence, map_observed, physchem_window,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCT_DIR = PROJECT_ROOT / "data" / "raw" / "structures"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
PAIRS_CSV = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AB_LM = PROJECT_ROOT / "results" / "v6_antibody_lm.joblib"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "trackP_antibody_geom_v15.csv"

SEED = 20261128
SEEDS = (20261128, 11, 303)
N_SPLITS = 5
TOP_K = 15
GBM_ITERS = 250
CONTACT_CUTOFF = 4.5
PATCH_RADII = (6.0, 10.0, 14.0)
LOCAL_WINDOW = 4

REGIONS = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4", "VL"]

GEOM_FIELDS = ["rsa", "sasa", "protrusion", "local_rsa_mean", "local_rsa_max",
               "ss_d2", "ss_d3", "ss_d4", "curvature",
               "cdr_face_distance", "sidechain_outward"]
for _radius in PATCH_RADII:
    _tag = int(_radius)
    GEOM_FIELDS += [f"p{_tag}_count", f"p{_tag}_rsa_mean", f"p{_tag}_rsa_max",
                    f"p{_tag}_hydro", f"p{_tag}_charge", f"p{_tag}_polar"]

FIELDS = ["pdb_id", "role", "raw_position", "residue", "region",
          "min_distance", "paratope"] + GEOM_FIELDS

BACKBONE = {"N", "CA", "C", "O"}


def region_of(position, cdr_spans, role):
    if role == "L":
        return "VL"
    for name in ("CDR1", "CDR2", "CDR3"):
        span = cdr_spans.get(name)
        if span and span[0] <= position <= span[1]:
            return name
    if not cdr_spans:
        return "FR3"
    if position < cdr_spans.get("CDR1", (10 ** 9, 0))[0]:
        return "FR1"
    if position < cdr_spans.get("CDR2", (10 ** 9, 0))[0]:
        return "FR2"
    if position < cdr_spans.get("CDR3", (10 ** 9, 0))[0]:
        return "FR3"
    return "FR4"


def compute(log):
    """
    항체(Fv)만 떼어낸 구조에서 잔기별 3차원 특징을 계산하고,
    항원까지의 최소 거리로 파라토프 라벨을 만든다.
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
    meta_of = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        meta_of.setdefault(row["heavy_entity"], row)

    rows, stats = [], Counter()
    for n, record in enumerate(structures):
        pdb = record["pdb_id"]
        path = STRUCT_DIR / f"{pdb}.cif"
        if not path.exists():
            stats["파일없음"] += 1
            continue
        antigen_ids = [c for c in record["antigen_chains"].split(";") if c]
        if not antigen_ids:
            stats["항원없음"] += 1
            continue
        try:
            model = next(parser.get_structure(pdb, str(path)).get_models())
        except Exception:                                    # noqa: BLE001
            stats["파싱실패"] += 1
            continue

        # --- 항체(Fv) 사슬만 담은 새 구조: 항원 원자를 완전히 제거한다
        isolated = Structure.Structure("fv")
        new_model = Model.Model(0)
        isolated.add(new_model)
        kept = {}
        for role, key, reference in (("H", "heavy_chain", record["heavy_seq"]),
                                     ("L", "light_chain", record["light_seq"])):
            chain_id = record[key]
            if not chain_id or not reference or chain_id not in model:
                continue
            sequence, residues = chain_sequence(model[chain_id])
            if len(sequence) < 30:
                continue
            clone = copy.deepcopy(model[chain_id])
            for residue in list(clone):
                if residue.id[0] != " " or "CA" not in residue:
                    clone.detach_child(residue.id)
            new_model.add(clone)
            kept[role] = (chain_id, sequence, residues, reference)
        if "H" not in kept:
            stats["중쇄없음"] += 1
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

        # --- 항원 원자 (라벨 계산용)
        antigen_atoms = []
        for chain_id in antigen_ids:
            if chain_id not in model:
                continue
            for residue in model[chain_id]:
                if residue.id[0] != " ":
                    continue
                for atom in residue:
                    if atom.element != "H":
                        antigen_atoms.append(atom.coord)
        if not antigen_atoms:
            stats["항원원자없음"] += 1
            continue
        antigen_atoms = np.asarray(antigen_atoms, dtype=float)

        # --- CDR 구간 (서열에서 미리 알 수 있는 정보)
        meta = meta_of.get(record["heavy_entity"])
        cdr_spans = {}
        if meta:
            heavy = record["heavy_seq"]
            for name in ("cdr1", "cdr2", "cdr3"):
                cdr = meta.get(name) or ""
                at = heavy.find(cdr) if cdr else -1
                if at >= 0:
                    cdr_spans[name.upper()] = (at + 1, at + len(cdr))

        # --- Fv 전체 잔기를 한 줄로 (공간 이웃·무게중심 계산용)
        coords, owners, rsa_all, letters = [], [], [], []
        mapping_of = {}
        for role, (chain_id, sequence, residues, reference) in kept.items():
            mapping_of[role] = map_observed(
                aligner, reference[:len(sequence) + 50], sequence)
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
        fv_centre = coords.mean(axis=0)
        radius_g = float(np.sqrt(((coords - fv_centre) ** 2).sum(axis=1).mean())) or 1.0
        index_of = {key: i for i, key in enumerate(owners)}

        # ★ CDR 면의 무게중심 — 항원과 닿는 면은 CDR 들이 모여 만든다.
        #   CDR 정의는 서열에서 오므로 접촉 정보를 쓰지 않는다 (누수 아님).
        cdr_points = []
        for role, (chain_id, sequence, residues, _reference) in kept.items():
            if role != "H":
                continue
            for position, residue in enumerate(residues, start=1):
                raw_index = mapping_of[role][position - 1]
                if raw_index is None:
                    continue
                if region_of(raw_index + 1, cdr_spans, role).startswith("CDR"):
                    cdr_points.append(residue["CA"].coord)
        cdr_centre = (np.asarray(cdr_points, dtype=float).mean(axis=0)
                      if cdr_points else fv_centre)

        for role, (chain_id, sequence, residues, reference) in kept.items():
            mapping = mapping_of[role]
            chain_rsa, chain_coords = [], []
            for residue in residues:
                raw = sasa_of.get((chain_id, residue.id))
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                chain_rsa.append(None if raw is None
                                 else raw / MAX_ASA.get(letter, 200.0))
                chain_coords.append(residue["CA"].coord)
            chain_coords = np.asarray(chain_coords, dtype=float)

            for position, (residue, raw_index) in enumerate(
                    zip(residues, mapping)):
                if raw_index is None:
                    continue
                raw = sasa_of.get((chain_id, residue.id))
                if raw is None:
                    continue
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                rsa = raw / MAX_ASA.get(letter, 200.0)
                coord = residue["CA"].coord

                # 라벨: 이 잔기에서 항원 원자까지의 최소 거리
                own = np.asarray([a.coord for a in residue
                                  if a.element != "H"], dtype=float)
                if own.size == 0:
                    continue
                min_distance = float(cdist(own, antigen_atoms).min())

                row = {
                    "pdb_id": pdb, "role": role, "raw_position": raw_index + 1,
                    "residue": letter,
                    "region": region_of(raw_index + 1, cdr_spans, role),
                    "min_distance": round(min_distance, 3),
                    "paratope": 1 if min_distance <= CONTACT_CUTOFF else 0,
                    "rsa": round(rsa, 5), "sasa": round(float(raw), 3),
                    "protrusion": round(
                        float(np.linalg.norm(coord - fv_centre)) / radius_g, 5),
                    "cdr_face_distance": round(
                        float(np.linalg.norm(coord - cdr_centre)) / radius_g, 5),
                }
                window = [v for v in chain_rsa[max(0, position - LOCAL_WINDOW):
                                               position + LOCAL_WINDOW + 1]
                          if v is not None]
                row["local_rsa_mean"] = round(float(np.mean(window)), 5) if window else 0.0
                row["local_rsa_max"] = round(float(np.max(window)), 5) if window else 0.0

                # ★ 곁사슬이 코어 반대쪽(바깥)을 향하는가
                side = [a.coord for a in residue
                        if a.element != "H" and a.get_id() not in BACKBONE]
                if side:
                    tip = np.asarray(side, dtype=float).mean(axis=0)
                    v1 = tip - coord
                    v2 = fv_centre - coord
                    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
                    row["sidechain_outward"] = round(
                        float(-(v1 @ v2) / norm), 5) if norm else 0.0
                else:
                    row["sidechain_outward"] = 0.0

                for gap, name in ((2, "ss_d2"), (3, "ss_d3"), (4, "ss_d4")):
                    lo, hi = position - gap, position + gap
                    row[name] = round(float(np.linalg.norm(
                        chain_coords[hi] - chain_coords[lo])), 4) \
                        if 0 <= lo and hi < len(chain_coords) else -1.0
                if 0 < position < len(chain_coords) - 1:
                    before = chain_coords[position - 1] - coord
                    after = chain_coords[position + 1] - coord
                    norm = np.linalg.norm(before) * np.linalg.norm(after)
                    row["curvature"] = round(
                        float(before @ after / norm), 5) if norm else 0.0
                else:
                    row["curvature"] = 0.0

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
            log(f"    {n + 1}/{len(structures)} 구조  (잔기 {len(rows):,}개)")
    log(f"    처리 결과: {dict(stats)}")
    return rows


def main():
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("20단계 (v15) — 파라토프 예측에 항체 쪽 3차원 정보를 넣는다")
    log("=" * 70)
    log("")
    log("이 탐구의 최고 모델(파라토프 AUC 0.927 / AP 0.642)은 아직 서열만 쓴다.")
    log("17~18단계에서 에피토프 쪽에 3차원을 넣어 AP +31% 를 얻었으므로")
    log("같은 처방을 항체 쪽에 쓴다.")
    log("")
    log("★ 순환 논리 회피: 노출도를 **항체(Fv)만 떼어낸 구조**에서 잰다.")
    log("  항원 원자를 완전히 제거한다. 중쇄·경쇄는 둘 다 항체이므로 함께 둔다.")
    log("")

    log("[1] 항체 쪽 3차원 특징 + 파라토프 라벨")
    if CACHE.exists():
        with CACHE.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(rows):,}행")
    else:
        log("  cif 에서 계산 중 (이미 받아둔 파일만 쓴다)...")
        rows = compute(log)
        if not rows:
            log("  계산된 행이 없다. 중단.")
            return 1
        with CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        log(f"  저장: {CACHE.name} ({len(rows):,}행)")

    # ---------------------------------------------- 레코드
    log("")
    log("[2] 특징 만들기")
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    cluster_of = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        cluster_of.setdefault(row["heavy_entity"], row["antigen_cluster"])

    lm = LoadedLM(AB_LM)
    embedding_cache = {}

    def embedding_table(pdb, role):
        key = (pdb, role)
        if key in embedding_cache:
            return embedding_cache[key]
        record = structures.get(pdb, {})
        sequence = record.get("heavy_seq" if role == "H" else "light_seq") or ""
        table = {}
        if sequence:
            hidden, index = lm.positions(sequence)
            if hidden is not None:
                for slot, position in enumerate(index):
                    table[position] = hidden[slot]
        embedding_cache[key] = (table, sequence)
        return embedding_cache[key]

    zero = np.zeros(lm.dimension, dtype=np.float32)
    records = []
    for row in rows:
        pdb = row["pdb_id"]
        record = structures.get(pdb)
        if record is None:
            continue
        cluster = cluster_of.get(record["heavy_entity"])
        if cluster is None:
            continue
        table, sequence = embedding_table(pdb, row["role"])
        position = int(row["raw_position"])
        if not sequence or position > len(sequence):
            continue
        records.append({
            "pdb": pdb, "cluster": cluster, "role": row["role"],
            "position": position, "residue": row["residue"],
            "region": row["region"],
            "paratope": int(row["paratope"]),
            "relative": position / max(1, len(sequence)),
            "geometry": np.array([float(row[k]) for k in GEOM_FIELDS],
                                 dtype=np.float32),
            "window": physchem_window(sequence, position - 1),
            "embedding": table.get(position - 1, zero),
        })

    labels = np.array([r["paratope"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    log(f"  예제 {len(records):,}개, 파라토프 {labels.mean() * 100:.1f}%, "
        f"구조 {len(set(pdbs))}개, 항원 집단 {len(set(clusters))}개")

    # ---------------------------------------------- 특징이 신호를 담았나
    log("")
    log("[3] 모델 전에 특징부터 확인 — 파라토프 잔기가 실제로 다른가")
    log("")
    log("    특징                      파라토프    비파라토프      차이")
    log("    " + "-" * 58)
    checks = [("rsa", "상대 노출도"), ("protrusion", "Fv중심에서 거리"),
              ("cdr_face_distance", "★ CDR면 중심에서 거리"),
              ("sidechain_outward", "★ 곁사슬 바깥 향함"),
              ("p10_rsa_mean", "공간이웃 노출도")]
    at = {k: GEOM_FIELDS.index(k) for k, _ in checks}
    for key, name in checks:
        values = np.array([r["geometry"][at[key]] for r in records])
        positive, negative = values[labels == 1].mean(), values[labels == 0].mean()
        log(f"    {name:24s} {positive:9.3f} {negative:12.3f} "
            f"{positive - negative:+10.3f}")
    log("")
    log("    CDR면 중심에서 가까울수록, 곁사슬이 바깥을 향할수록 파라토프에 가깝다면")
    log("    서열이 볼 수 없는 입체 정보가 신호를 담고 있다는 뜻이다.")

    # ---------------------------------------------- 구조 내 순위
    rank_keys = ["rsa", "protrusion", "cdr_face_distance", "sidechain_outward",
                 "p10_rsa_mean"]
    by_pdb = defaultdict(list)
    for i, record in enumerate(records):
        by_pdb[record["pdb"]].append(i)
    for indices in by_pdb.values():
        indices = np.array(indices)
        for key in rank_keys:
            column = GEOM_FIELDS.index(key)
            values = np.array([records[i]["geometry"][column] for i in indices])
            percentile = values.argsort().argsort() / max(1, len(values) - 1)
            for slot, i in enumerate(indices):
                records[i].setdefault("rank", {})[key] = float(percentile[slot])
    for record in records:
        record["rank_vector"] = np.array(
            [record["rank"][k] for k in rank_keys], dtype=np.float32)

    # ---------------------------------------------- 블록
    region_index = {name: i for i, name in enumerate(REGIONS)}
    exposure_keys = ["rsa", "sasa", "protrusion", "local_rsa_mean",
                     "local_rsa_max"]
    stereo_keys = ["cdr_face_distance", "sidechain_outward"]
    ss_keys = ["ss_d2", "ss_d3", "ss_d4", "curvature"]
    patch_keys = [k for k in GEOM_FIELDS if k.startswith(("p6_", "p10_", "p14_"))]
    index_sets = {
        "exposure": [GEOM_FIELDS.index(k) for k in exposure_keys],
        "stereo": [GEOM_FIELDS.index(k) for k in stereo_keys],
        "ss": [GEOM_FIELDS.index(k) for k in ss_keys],
        "patch": [GEOM_FIELDS.index(k) for k in patch_keys],
    }

    def build(keys):
        parts = []
        if "region" in keys:
            onehot = np.zeros((len(records), len(REGIONS)), dtype=np.float32)
            for i, record in enumerate(records):
                onehot[i, region_index.get(record["region"], 4)] = 1.0
            parts.append(onehot)
            parts.append(np.array([[r["relative"]] for r in records],
                                  dtype=np.float32))
        if "residue" in keys:
            onehot = np.zeros((len(records), 20), dtype=np.float32)
            for i, record in enumerate(records):
                position = AA20.find(record["residue"])
                if position >= 0:
                    onehot[i, position] = 1.0
            parts.append(onehot)
            parts.append(np.vstack([r["window"] for r in records]))
        if "embedding" in keys:
            parts.append(np.vstack([r["embedding"] for r in records]))
        matrix = np.vstack([r["geometry"] for r in records])
        for name in ("exposure", "stereo", "ss", "patch"):
            if name in keys:
                parts.append(matrix[:, index_sets[name]])
        if "rank" in keys:
            parts.append(np.vstack([r["rank_vector"] for r in records]))
        return np.hstack(parts)

    unique = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def run(keys, seeds=SEEDS, shuffle=False):
        matrix = build(keys)
        scores = np.zeros(len(records))
        for fold in folds:
            test = np.isin(clusters, list(fold))
            train = ~test
            if train.sum() < 200 or test.sum() < 50:
                continue
            accumulated = np.zeros(int(test.sum()))
            used = 0
            for seed in seeds:
                y_train = labels[train]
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
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
        precisions, recalls = [], []
        for pdb in sorted(set(pdbs)):
            mask = pdbs == pdb
            y, s = labels[mask], scores[mask]
            if y.sum() == 0:
                continue
            top = np.argsort(-s)[:TOP_K]
            precisions.append(y[top].sum() / min(TOP_K, len(top)))
            recalls.append(y[top].sum() / y.sum())
        return (auc, ap, float(np.mean(precisions)), float(np.mean(recalls)),
                matrix.shape[1])

    log("")
    log("[4] 설정별 성능 (항원 집단 단위 5겹, 씨앗 3개 앙상블)")
    log("")
    log("    설정                                      AUC      AP    상위15정밀  재현")
    log("    " + "-" * 72)
    SEQ = ["region", "residue", "embedding"]
    configs = [
        ("① 영역+위치만", ["region"]),
        ("② + 잔기·주변 성질", ["region", "residue"]),
        ("③ 서열 전부 (8단계 재현)", SEQ),
        ("④ + 노출도", SEQ + ["exposure"]),
        ("⑤ ★ + 입체(CDR면 거리·곁사슬 방향)", SEQ + ["exposure", "stereo"]),
        ("⑥ + 공간 패치", SEQ + ["exposure", "stereo", "patch"]),
        ("⑦ + 2차구조 대리지표", SEQ + ["exposure", "stereo", "patch", "ss"]),
        ("⑧ ★ + 구조 내 순위",
         SEQ + ["exposure", "stereo", "patch", "ss", "rank"]),
        ("⑨ 3차원만 (서열 없이)",
         ["exposure", "stereo", "patch", "ss", "rank"]),
    ]
    rows_out = []
    for name, keys in configs:
        auc, ap, precision, recall, dimension = run(keys)
        log(f"    {name:40s} {auc:.3f}  {ap:.3f}   {precision:.3f}  {recall:.3f}")
        rows_out.append({"config": name, "auc": round(auc, 4),
                         "ap": round(ap, 4),
                         "top15_precision": round(precision, 4),
                         "top15_recall": round(recall, 4),
                         "n_features": dimension})
    auc, ap, precision, recall, _ = run(
        SEQ + ["exposure", "stereo", "patch", "ss", "rank"], shuffle=True)
    log(f"    {'대조: 라벨 섞음':40s} {auc:.3f}  {ap:.3f}   "
        f"{precision:.3f}  {recall:.3f}")
    rows_out.append({"config": "대조: 라벨 섞음", "auc": round(auc, 4),
                     "ap": round(ap, 4),
                     "top15_precision": round(precision, 4),
                     "top15_recall": round(recall, 4), "n_features": 0})

    with (RESULTS / "trackP_results_v15.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc", "ap", "top15_precision", "top15_recall",
            "n_features"])
        writer.writeheader()
        writer.writerows(rows_out)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정 — 무엇이 기여했나")
    log("=" * 70)
    log("")
    previous = None
    for row in rows_out:
        if row["config"].startswith(("⑨", "대조")):
            continue
        if previous is None:
            log(f"  {row['config']:40s} AUC {row['auc']:.3f}  AP {row['ap']:.3f}")
        else:
            d_auc = row["auc"] - previous["auc"]
            d_ap = row["ap"] - previous["ap"]
            verdict = ("기여" if d_ap > 0.008 else
                       ("미미" if d_ap > -0.008 else "역효과"))
            log(f"  {row['config']:40s} AUC {row['auc']:.3f} ({d_auc:+.3f})  "
                f"AP {row['ap']:.3f} ({d_ap:+.3f})  -> {verdict}")
        previous = row

    sequence_only = next(r for r in rows_out if r["config"].startswith("③"))
    best = max((r for r in rows_out
                if not r["config"].startswith(("⑨", "대조"))),
               key=lambda r: r["ap"])
    geometry_only = next(r for r in rows_out if r["config"].startswith("⑨"))
    control = next(r for r in rows_out if r["config"].startswith("대조"))
    log("")
    log(f"  서열만  AUC {sequence_only['auc']:.3f}  AP {sequence_only['ap']:.3f}  "
        f"상위15 {sequence_only['top15_precision']:.3f}/"
        f"{sequence_only['top15_recall']:.3f}")
    log(f"  최고    AUC {best['auc']:.3f}  AP {best['ap']:.3f}  "
        f"상위15 {best['top15_precision']:.3f}/{best['top15_recall']:.3f}   "
        f"[{best['config']}]")
    log(f"  변화    AUC {best['auc'] - sequence_only['auc']:+.3f}  "
        f"AP {best['ap'] - sequence_only['ap']:+.3f} "
        f"(상대 {(best['ap'] / sequence_only['ap'] - 1) * 100:+.1f}%)")
    log(f"  3차원만 AUC {geometry_only['auc']:.3f}  AP {geometry_only['ap']:.3f}")
    log(f"  대조    AUC {control['auc']:.3f}  AP {control['ap']:.3f}")
    log("")
    log("  참고: 8단계 v2 가 보고한 값은 AUC 0.927 / AP 0.642 였다.")
    log("  예제 집합이 다르다 — 여기서는 구조에 좌표가 있는 잔기만 쓰고")
    log("  경쇄를 함께 넣었다. **비교는 이 표 안에서만 유효하다.**")

    log("")
    log("한계")
    log("  - 항체 구조가 복합체에서 온 것이다. 노출도는 Fv 만 떼어내 쟀지만")
    log("    CDR 고리의 입체는 항원이 붙은 상태로 결정된 것이므로 유도 적합이 섞여 있다.")
    log("    따라서 '항체 구조를 알 때' 의 성능이고, 설계 단계에서 서열만 있는")
    log("    새 항체에는 구조 예측이 먼저 필요하다.")
    log("  - CDR면 중심은 CDR 정의(서열 기반)로 만들었으므로 접촉 정보를 쓰지 않았다.")
    log("    다만 CDR 경계 자체가 근사값이다 (IMGT 번호가 아니라 모티프 기반).")
    log("  - 좌표 없는 잔기(disordered) 제외. 유연한 고리가 빠져 쉬운 쪽만 남았을 수 있다.")
    log("  - 경쇄 영역을 VL 하나로 뭉쳤다 (경쇄 CDR 경계를 따로 구하지 않았다).")

    # ---------------------------------------------- 그림
    names = ["(1) region only", "(2) + residue", "(3) sequence (stage8)",
             "(4) + exposure", "(5) + stereochemistry", "(6) + spatial patch",
             "(7) + SS proxy", "(8) + within-structure rank",
             "(9) 3D only", "shuffled"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, key, title in ((axes[0], "auc", "AUC"), (axes[1], "ap", "AP"),
                           (axes[2], "top15_precision", "top-15 precision")):
        values = [r[key] for r in rows_out]
        colors = ["#4C72B0"] * 3 + ["#55A868"] * 5 + ["#8172B2", "#C44E52"]
        ax.bar(range(len(values)), values, color=colors[:len(values)])
        ax.axhline(values[2], color="#4C72B0", ls=":", lw=1.4,
                   label="sequence-only")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(names[:len(values)], rotation=30, ha="right",
                           fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Paratope prediction v15: adding antibody-side 3-D geometry",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackP_fig1_v15.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackP_report_v15.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
