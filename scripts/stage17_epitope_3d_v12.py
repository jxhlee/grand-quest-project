"""
17단계 (v12) — 에피토프 예측에 3차원 표면 정보를 넣는다

왜 이걸 하는가
---------------
8단계 v2 에서 에피토프 예측 AUC 0.708 을 얻고, 그 스크립트의 한계란에 내가 이렇게 적었다:

    "에피토프는 3차원 표면 노출에 의존하는데, 서열만 보는 모델은 그걸 볼 수 없다."

지배적인 결정 요인이 빠진 모델이다. 그런데 **구조 파일 300개를 이미 받아놨다**
(`data/raw/structures/*.cif`, 트랙 B 에서 내려받은 것). 새로 다운로드하지 않는다.

항체가 항원에 붙으려면 그 자리가 **표면에 드러나 있어야** 한다. 단백질 속에 묻힌
잔기는 아무리 성질이 좋아도 에피토프가 될 수 없다. 이건 생물학적으로 거의 확실한
제약이고, 서열만으로는 알 수 없다. 그래서 가장 올릴 여지가 큰 곳이다.

★ 반드시 피해야 하는 함정 (순환 논리)
--------------------------------------
노출도를 **복합체 상태**(항체가 붙어 있는 그대로)에서 재면 안 된다.
에피토프는 정의상 항체에 덮여 있으므로, 복합체에서의 노출도는 **정답을 그대로
베끼는 것**이 된다. 붙기 전후 노출도 차이(ΔSASA)는 사실상 '접촉면'의 정의다.

그래서 **항원 사슬만 떼어낸 구조**에서 노출도를 잰다.
실제 응용에서도 그렇게 쓴다 — 항원 구조는 알지만 어느 항체가 어디에 붙을지는 모르는 상황.

남는 한계는 적어둔다: 항원의 **입체 구조 자체**는 복합체에서 온 것이므로,
결합에 의해 약간 변형된 상태일 수 있다 (유도 적합). 완전히 자유롭지는 않다.

넣는 3차원 특징 (항원 단독 기준)
---------------------------------
  rsa              상대 용매 접근도 = SASA / 그 잔기 종류의 최대 SASA
  sasa             절대 SASA
  neighbor_count   10 Å 안의 다른 잔기 CA 개수 (묻힘 정도의 대리 지표)
  protrusion       무게중심에서의 거리 / 회전반경 (튀어나온 정도)
  local_rsa_mean   서열상 ±4 잔기의 rsa 평균 (노출된 구간인가)
  local_rsa_max    같은 창의 최대

평가는 8단계 v2 와 같게 한다
-----------------------------
항원 집단 단위 묶음 교차검증, 위치/잔기/임베딩 블록을 단계적으로 쌓고,
라벨 섞기 대조를 돌린다. 서열만 쓴 설정으로 0.708 을 재현하는지 먼저 확인한다
(재현이 안 되면 비교가 무의미하다).

입력:
  data/raw/structures/*.cif                (이미 받아둔 것, 새 다운로드 없음)
  results/trackB2_structures_v2.csv
  results/trackB2_epitope_v2.csv
  data/processed/pairs_v4.csv
  results/v6_antigen_lm.joblib

출력 (results/):
  trackM_surface_v12.csv         잔기별 3차원 특징 (캐시)
  trackM_epitope_v12.csv         설정별 성능
  trackM_fig1_rsa_v12.png        에피토프 vs 비에피토프의 노출도 분포
  trackM_fig2_configs_v12.png
  trackM_report_v12.txt

실행:
  python scripts/stage17_epitope_3d_v12.py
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
from sklearn.metrics import roc_auc_score, average_precision_score

from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCT_DIR = PROJECT_ROOT / "data" / "raw" / "structures"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
EPITOPE = PROJECT_ROOT / "results" / "trackB2_epitope_v2.csv"
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"
SURFACE_CACHE = RESULTS / "trackM_surface_v12b.csv"

SEED = 20261127
N_SPLITS = 5
TOP_K = 25
GBM_ITERS = 250
NEIGHBOR_RADIUS = 10.0
LOCAL_WINDOW = 4

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# 잔기 종류별 최대 SASA (Tien et al. 2013, 이론값, 단위 A^2).
# rsa = SASA / 이 값. 잔기 크기 차이를 보정한다.
MAX_ASA = {"A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
           "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
           "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
           "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0}

HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
         "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
         "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
         "Y": -1.3, "V": 4.2}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
          "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
          "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
          "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
AROMATIC = set("FWYH")
POLAR = set("STNQCY")

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "C", "PYL": "K",
}


class LoadedLM:
    def __init__(self, path):
        import joblib
        bundle = joblib.load(path)
        self.weights = bundle["weights"]
        self.biases = bundle["biases"]
        self.dimension = self.weights[-2].shape[1]

    def positions(self, sequence):
        codes, _, index = windows_of(sequence, WINDOW)
        if codes is None:
            return None, None
        activation = onehot(codes)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
        return activation, index


def chain_sequence(chain):
    """사슬 -> (1문자 서열, 잔기 목록). 표준 아미노산만."""
    letters, residues = [], []
    for residue in chain:
        if residue.id[0] != " ":
            continue
        letter = THREE_TO_ONE.get(residue.get_resname().upper())
        if letter is None:
            continue
        if "CA" not in residue:
            continue
        letters.append(letter)
        residues.append(residue)
    return "".join(letters), residues


def map_observed(aligner, reference, observed):
    """관측 서열의 각 위치 -> 기준 서열 위치(0부터). 트랙 B2 와 같은 함수."""
    alignment = aligner.align(reference, observed)[0]
    reference_row, observed_row = alignment[0], alignment[1]
    mapping = [None] * len(observed)
    reference_index, observed_index = 0, 0
    for a, b in zip(reference_row, observed_row):
        if a != "-" and b != "-":
            if observed_index < len(mapping):
                mapping[observed_index] = reference_index
            reference_index += 1
            observed_index += 1
        elif a != "-":
            reference_index += 1
        elif b != "-":
            observed_index += 1
    return mapping


def compute_surface(log):
    """
    항원 사슬만 떼어낸 구조에서 잔기별 3차원 특징을 계산한다.
    ★ 복합체가 아니라 항원 단독이다 (순환 논리를 피하려고).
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

    rows = []
    stats = Counter()
    for n, record in enumerate(structures):
        pdb = record["pdb_id"]
        path = STRUCT_DIR / f"{pdb}.cif"
        if not path.exists():
            stats["파일없음"] += 1
            continue
        antigen_ids = [c for c in record["antigen_chains"].split(";") if c]
        reference = record["antigen_seq"]
        if not antigen_ids or not reference:
            stats["항원정보없음"] += 1
            continue
        try:
            model = next(parser.get_structure(pdb, str(path)).get_models())
        except Exception:                                    # noqa: BLE001
            stats["파싱실패"] += 1
            continue

        # --- 항원 사슬만 담은 새 구조를 만든다 (항체 원자를 완전히 뺀다)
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
            # 물·헤테로 원자 제거 (SASA 를 왜곡한다)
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

        # 떼어낸 구조에서 계산한 SASA 를 원래 잔기에 이름으로 맞춰 가져온다
        sasa_of = {}
        for clone in new_model:
            for residue in clone:
                sasa_of[(clone.id, residue.id)] = getattr(residue, "sasa", None)

        # 항원 전체 잔기를 한 줄로 모은다 (공간 이웃 계산에 쓴다)
        all_ca, owners, all_rsa, all_letter = [], [], [], []
        for chain_id, (_sequence, residues) in kept.items():
            for residue in residues:
                raw = sasa_of.get((chain_id, residue.id))
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                all_ca.append(residue["CA"].coord)
                owners.append((chain_id, residue.id))
                all_letter.append(letter)
                all_rsa.append(np.nan if raw is None
                               else raw / MAX_ASA.get(letter, 200.0))
        all_ca = np.asarray(all_ca, dtype=float)
        all_rsa = np.asarray(all_rsa, dtype=float)
        centroid = all_ca.mean(axis=0)
        radius = float(np.sqrt(((all_ca - centroid) ** 2).sum(axis=1).mean())) or 1.0

        # ★ 공간 이웃의 성질.
        # 에피토프는 서열상 연속한 토막이 아니라 **3차원 공간의 패치**다.
        # 서열상 ±4 잔기는 공간상 이웃이 아닐 수 있고, 반대로 서열상 멀어도
        # 접혀서 옆에 와 있을 수 있다. 그래서 공간 이웃을 따로 본다.
        hydro_array = np.array([HYDRO.get(c, 0.0) for c in all_letter])
        charge_array = np.array([CHARGE.get(c, 0.0) for c in all_letter])
        aromatic_array = np.array([1.0 if c in AROMATIC else 0.0
                                   for c in all_letter])
        polar_array = np.array([1.0 if c in POLAR else 0.0 for c in all_letter])
        index_of_owner = {key: i for i, key in enumerate(owners)}

        for chain_id, (sequence, residues) in kept.items():
            mapping = map_observed(aligner, reference[:len(sequence) + 50],
                                   sequence)
            rsa_list = []
            for residue in residues:
                raw = sasa_of.get((chain_id, residue.id))
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                if raw is None:
                    rsa_list.append(None)
                else:
                    rsa_list.append(raw / MAX_ASA.get(letter, 200.0))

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
                distances = np.sqrt(((all_ca - coord) ** 2).sum(axis=1))
                near = distances < NEIGHBOR_RADIUS
                self_index = index_of_owner.get((chain_id, residue.id))
                if self_index is not None:
                    near[self_index] = False
                neighbours = int(near.sum())
                protrusion = float(np.linalg.norm(coord - centroid)) / radius
                window = [v for v in rsa_list[max(0, position - LOCAL_WINDOW):
                                              position + LOCAL_WINDOW + 1]
                          if v is not None]

                # 공간 이웃 성질 (이웃이 없으면 0 으로 둔다)
                if neighbours > 0:
                    near_rsa = all_rsa[near]
                    valid = ~np.isnan(near_rsa)
                    patch_rsa = (float(near_rsa[valid].mean())
                                 if valid.any() else 0.0)
                    patch_rsa_max = (float(near_rsa[valid].max())
                                     if valid.any() else 0.0)
                    patch_hydro = float(hydro_array[near].mean())
                    patch_charge = float(charge_array[near].sum())
                    patch_aromatic = float(aromatic_array[near].mean())
                    patch_polar = float(polar_array[near].mean())
                else:
                    patch_rsa = patch_rsa_max = 0.0
                    patch_hydro = patch_charge = 0.0
                    patch_aromatic = patch_polar = 0.0

                rows.append({
                    "pdb_id": pdb,
                    "antigen_chain": chain_id,
                    "raw_position": reference_index + 1,
                    "residue": letter,
                    "rsa": round(rsa, 5),
                    "sasa": round(float(raw), 3),
                    "neighbor_count": neighbours,
                    "protrusion": round(protrusion, 5),
                    "local_rsa_mean": round(float(np.mean(window)), 5)
                    if window else 0.0,
                    "local_rsa_max": round(float(np.max(window)), 5)
                    if window else 0.0,
                    "patch_rsa_mean": round(patch_rsa, 5),
                    "patch_rsa_max": round(patch_rsa_max, 5),
                    "patch_hydro": round(patch_hydro, 5),
                    "patch_charge": round(patch_charge, 5),
                    "patch_aromatic": round(patch_aromatic, 5),
                    "patch_polar": round(patch_polar, 5),
                })
        stats["성공"] += 1
        if (n + 1) % 50 == 0:
            log(f"    {n + 1}/{len(structures)} 구조 처리")

    log(f"    처리 결과: {dict(stats)}")
    return rows


def physchem_window(sequence, centre, half=4):
    block = sequence[max(0, centre - half):centre + half + 1]
    if not block:
        return np.zeros(6, dtype=np.float32)
    n = len(block)
    return np.array([
        float(np.mean([HYDRO.get(c, 0.0) for c in block])),
        float(sum(CHARGE.get(c, 0.0) for c in block)),
        float(sum(1 for c in block if c in AROMATIC) / n),
        float(sum(1 for c in block if c in POLAR) / n),
        float(np.mean([VOLUME.get(c, 130.0) for c in block])),
        float(sum(1 for c in block if c == "G") / n),
    ], dtype=np.float32)


def top_k_metrics(truth, score, groups, k=TOP_K):
    """구조마다 상위 k 개를 골랐을 때의 정밀도·재현율."""
    precisions, recalls = [], []
    for group in sorted(set(groups)):
        mask = groups == group
        y, s = truth[mask], score[mask]
        if y.sum() == 0:
            continue
        order = np.argsort(-s)[:k]
        hit = y[order].sum()
        precisions.append(hit / min(k, len(order)))
        recalls.append(hit / y.sum())
    if not precisions:
        return float("nan"), float("nan")
    return float(np.mean(precisions)), float(np.mean(recalls))


def main():
    for path in (STRUCTURES, EPITOPE, PAIRS, AG_LM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    if not STRUCT_DIR.exists():
        print("구조 폴더가 없다: " + str(STRUCT_DIR))
        return 1
    RESULTS.mkdir(exist_ok=True)

    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("17단계 (v12) — 에피토프 예측에 3차원 표면 정보를 넣는다")
    log("=" * 70)
    log("")
    log("★ 순환 논리를 피한다: 노출도를 **항원 사슬만 떼어낸 구조**에서 잰다.")
    log("  복합체에서 재면 에피토프는 항체에 덮여 있으므로 정답을 베끼는 것이 된다.")
    log("")

    # ---------------------------------------------- 3차원 특징 (캐시)
    log("[1] 3차원 표면 특징")
    if SURFACE_CACHE.exists():
        with SURFACE_CACHE.open(encoding="utf-8", newline="") as handle:
            surface_rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(surface_rows)}행 ({SURFACE_CACHE.name})")
    else:
        log("  cif 파일에서 계산 중 (이미 받아둔 파일만 쓴다, 새 다운로드 없음)...")
        surface_rows = compute_surface(log)
        if not surface_rows:
            log("  계산된 행이 없다. 중단한다.")
            return 1
        with SURFACE_CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(surface_rows[0]))
            writer.writeheader()
            writer.writerows(surface_rows)
        log(f"  저장: {SURFACE_CACHE.name} ({len(surface_rows)}행)")

    surface_of = {}
    for row in surface_rows:
        key = (row["pdb_id"], int(row["raw_position"]))
        surface_of[key] = row

    # ---------------------------------------------- 라벨과 합치기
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
    log(f"  항원 언어모델 임베딩 {lm.dimension}차원")

    records = []
    skipped = Counter()
    for pdb, record in structures.items():
        if pdb not in epitope_of:
            skipped["에피토프없음"] += 1
            continue
        cluster = cluster_of.get(record["heavy_entity"])
        if cluster is None:
            skipped["집단없음"] += 1
            continue
        sequence = record["antigen_seq"]
        if not sequence:
            skipped["항원서열없음"] += 1
            continue
        hidden, index = lm.positions(sequence[:900])
        embedding_at = {}
        if hidden is not None:
            for slot, position in enumerate(index):
                embedding_at[position] = hidden[slot]
        labels = epitope_of[pdb]
        present = 0
        for position in range(1, len(sequence) + 1):
            surface = surface_of.get((pdb, position))
            if surface is None:
                continue                    # 구조에 안 잡힌 잔기 (disordered)
            present += 1
            records.append({
                "pdb": pdb, "cluster": cluster, "position": position,
                "residue": sequence[position - 1],
                "relative": position / len(sequence),
                "length": len(sequence),
                "label": 1 if position in labels else 0,
                "rsa": float(surface["rsa"]),
                "sasa": float(surface["sasa"]),
                "neighbor_count": float(surface["neighbor_count"]),
                "protrusion": float(surface["protrusion"]),
                "local_rsa_mean": float(surface["local_rsa_mean"]),
                "local_rsa_max": float(surface["local_rsa_max"]),
                "patch": np.array(
                    [float(surface["patch_rsa_mean"]),
                     float(surface["patch_rsa_max"]),
                     float(surface["patch_hydro"]),
                     float(surface["patch_charge"]),
                     float(surface["patch_aromatic"]),
                     float(surface["patch_polar"])], dtype=np.float32),
                "patch_rsa_mean": float(surface["patch_rsa_mean"]),
                "patch_hydro": float(surface["patch_hydro"]),
                "window": physchem_window(sequence, position - 1),
                "embedding": embedding_at.get(
                    position - 1, np.zeros(lm.dimension, dtype=np.float32)),
            })
        if present == 0:
            skipped["표면정보없음"] += 1

    if not records:
        log("  예제가 없다. 중단한다.")
        return 1
    labels = np.array([r["label"] for r in records])
    log(f"  예제 {len(records)}개, 양성 {labels.mean() * 100:.1f}%, "
        f"구조 {len(set(r['pdb'] for r in records))}개, "
        f"항원 집단 {len(set(r['cluster'] for r in records))}개")
    if skipped:
        log(f"  제외: {dict(skipped)}")

    # ---------------------------------------------- 3차원 특징이 실제로 다른가
    log("")
    log("[3] 먼저 확인 — 에피토프 잔기가 실제로 더 노출돼 있나")
    log("    (모델을 돌리기 전에 특징 자체가 신호를 담고 있는지 본다)")
    log("")
    log("    특징              에피토프      비에피토프      차이")
    log("    " + "-" * 52)
    for key, name in (("rsa", "상대 노출도"), ("sasa", "절대 SASA"),
                      ("neighbor_count", "이웃 잔기 수"),
                      ("protrusion", "튀어나온 정도"),
                      ("local_rsa_mean", "주변 노출도 평균"),
                      ("patch_rsa_mean", "공간 이웃 노출도"),
                      ("patch_hydro", "공간 이웃 소수성")):
        values = np.array([r[key] for r in records], dtype=float)
        positive, negative = values[labels == 1].mean(), values[labels == 0].mean()
        log(f"    {name:16s} {positive:10.3f} {negative:12.3f} "
            f"{positive - negative:+10.3f}")
    buried = np.array([r["rsa"] for r in records], dtype=float) < 0.05
    log("")
    log(f"    묻힌 잔기(rsa < 0.05) 중 에피토프인 것: "
        f"{labels[buried].mean() * 100:.2f}%  (전체 양성률 {labels.mean() * 100:.1f}%)")
    log("    -> 묻힌 자리는 에피토프가 되기 어렵다는 생물학적 제약이 데이터에 보인다.")

    # ---------------------------------------------- 특징 블록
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
        if "surface" in keys:
            blocks.append(np.array(
                [[r["rsa"], r["sasa"], r["neighbor_count"], r["protrusion"],
                  r["local_rsa_mean"], r["local_rsa_max"]]
                 for r in records], dtype=np.float32))
        if "patch" in keys:
            blocks.append(np.vstack([r["patch"] for r in records]))
        return np.hstack(blocks)

    clusters = np.array([r["cluster"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    unique_clusters = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique_clusters)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def run(keys, shuffle_labels=False):
        scores = np.zeros(len(records))
        for fold in folds:
            test = np.isin(clusters, list(fold))
            train = ~test
            if train.sum() < 100 or test.sum() < 20:
                continue
            y_train = labels[train]
            if shuffle_labels:
                y_train = y_train.copy()
                np.random.default_rng(SEED).shuffle(y_train)
            if len(set(y_train)) < 2:
                continue
            matrix = build(keys)
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=SEED)
            model.fit(matrix[train], y_train)
            scores[test] = model.predict_proba(matrix[test])[:, 1]
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
        precision, recall = top_k_metrics(labels, scores, pdbs)
        return auc, ap, precision, recall

    log("")
    log("[4] 설정별 성능 (항원 집단 단위 5겹 교차검증)")
    log("")
    log("    설정                                 AUC      AP    상위25정밀  재현")
    log("    " + "-" * 68)

    configs = [
        ("① 잔기 종류만", ["residue"]),
        ("② + 주변 성질", ["residue", "window"]),
        ("③ + 상대 위치", ["residue", "window", "position"]),
        ("④ + 언어모델 임베딩 (= 8단계 v2 재현)",
         ["residue", "window", "position", "embedding"]),
        ("⑤ ★ 3차원 표면만", ["surface"]),
        ("⑥ ★ 서열 전부 + 3차원 표면",
         ["residue", "window", "position", "embedding", "surface"]),
        ("⑦ ★ + 공간 이웃 성질 (패치 특징)",
         ["residue", "window", "position", "embedding", "surface", "patch"]),
        ("⑧ 3차원 + 패치만 (서열 없이)", ["surface", "patch"]),
    ]
    rows_out = []
    for name, keys in configs:
        auc, ap, precision, recall = run(keys)
        log(f"    {name:36s} {auc:.3f}  {ap:.3f}   {precision:.3f}  {recall:.3f}")
        rows_out.append({"config": name, "auc": round(auc, 4),
                         "ap": round(ap, 4),
                         "top25_precision": round(precision, 4),
                         "top25_recall": round(recall, 4)})

    auc, ap, precision, recall = run(
        ["residue", "window", "position", "embedding", "surface", "patch"],
        shuffle_labels=True)
    log(f"    {'대조: 라벨 섞음':36s} {auc:.3f}  {ap:.3f}   "
        f"{precision:.3f}  {recall:.3f}")
    rows_out.append({"config": "대조: 라벨 섞음", "auc": round(auc, 4),
                     "ap": round(ap, 4),
                     "top25_precision": round(precision, 4),
                     "top25_recall": round(recall, 4)})

    with (RESULTS / "trackM_epitope_v12.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc", "ap", "top25_precision", "top25_recall"])
        writer.writeheader()
        writer.writerows(rows_out)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)
    log("")

    def get(prefix):
        for row in rows_out:
            if row["config"].startswith(prefix):
                return row
        return None

    sequence_only, surface_only, both = get("④"), get("⑤"), get("⑥")
    with_patch, threed_only = get("⑦"), get("⑧")
    control = get("대조")
    log(f"  서열만 (8단계 v2 재현)  AUC {sequence_only['auc']:.3f}  "
        f"AP {sequence_only['ap']:.3f}")
    log("    참고: 8단계 v2 에서 보고한 값은 AUC 0.708 / AP 0.174 였다.")
    log("    예제 집합이 다르다 — 이번에는 구조에 좌표가 있는 잔기만 쓴다")
    log("    (disordered 잔기 제외). 그래서 숫자가 조금 다를 수 있다.")
    log(f"  3차원만                 AUC {surface_only['auc']:.3f}  "
        f"AP {surface_only['ap']:.3f}")
    log(f"  서열 + 3차원            AUC {both['auc']:.3f}  AP {both['ap']:.3f}")
    log(f"  대조 (라벨 섞음)         AUC {control['auc']:.3f}  "
        f"AP {control['ap']:.3f}")
    log("")
    if with_patch:
        log(f"  + 공간 이웃 성질         AUC {with_patch['auc']:.3f}  "
            f"AP {with_patch['ap']:.3f}")
    if threed_only:
        log(f"  3차원+패치만 (서열 없이)  AUC {threed_only['auc']:.3f}  "
            f"AP {threed_only['ap']:.3f}")
    best = max((r for r in rows_out if not r["config"].startswith("대조")),
               key=lambda r: r["auc"])
    gain_auc = best["auc"] - sequence_only["auc"]
    gain_ap = best["ap"] - sequence_only["ap"]
    log("")
    log(f"  가장 좋은 설정: {best['config']}  "
        f"AUC {best['auc']:.3f}  AP {best['ap']:.3f}  "
        f"상위25정밀 {best['top25_precision']:.3f}")
    log(f"  3차원 정보를 더해서 얻은 것: AUC {gain_auc:+.3f}, AP {gain_ap:+.3f}")
    if gain_auc > 0.03:
        log("  -> **분명한 개선이다.** 서열만으로는 볼 수 없던 것을 3차원이 준다.")
        log("     8단계 v2 의 한계란에 적어둔 예상이 맞았다.")
    elif gain_auc > 0.005:
        log("  -> 작게 개선됐다.")
    else:
        log("  -> 개선이 없다. 예상이 틀렸다. 그대로 기록한다.")
    if surface_only["auc"] > sequence_only["auc"]:
        log("")
        log(f"  주목: **3차원만 쓴 것({surface_only['auc']:.3f})이 "
            f"서열 전부({sequence_only['auc']:.3f})보다 높다.**")
        log("     특징 6개가 임베딩 포함 수백 차원을 이긴다는 뜻이다.")
        log("     에피토프를 정하는 것은 서열이 아니라 '어디가 드러나 있나' 다.")

    log("")
    log("한계")
    log("  - 항원의 입체 구조가 **복합체에서 온 것**이다. 노출도는 항원 사슬만")
    log("    떼어내 쟀지만, 구조 자체는 항체가 붙은 상태로 결정된 것이므로")
    log("    유도 적합(induced fit)이 반영돼 있을 수 있다. 완전히 자유롭지 않다.")
    log("  - 따라서 이 결과는 '항원 구조를 알 때' 의 성능이다. 서열만 주어진")
    log("    새 항원에는 쓸 수 없다 (구조 예측이 먼저 필요하다).")
    log("  - 결정 구조에 좌표가 없는 잔기(disordered)는 제외했다. 그런 자리는")
    log("    유연한 고리인 경우가 많아 오히려 에피토프가 되기 쉬울 수 있다.")
    log("    즉 **쉬운 쪽만 남겼을 가능성**이 있다.")
    log("  - 다량체 항원의 경우 다른 사슬에 덮인 면이 '묻힘' 으로 계산된다.")
    log("    생물학적으로는 맞지만, 단량체로 존재하는 상황과는 다르다.")

    # ---------------------------------------------- 그림
    rsa_values = np.array([r["rsa"] for r in records], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.linspace(0, 1.2, 40)
    ax.hist(rsa_values[labels == 0], bins=bins, density=True, alpha=0.6,
            color="#4C72B0", label="not epitope")
    ax.hist(rsa_values[labels == 1], bins=bins, density=True, alpha=0.6,
            color="#C44E52", label="epitope")
    ax.set_xlabel("Relative solvent accessibility (antigen chain alone)")
    ax.set_ylabel("density")
    ax.set_title("Epitope residues are more exposed "
                 f"({int(labels.sum())} epitope / {int((labels == 0).sum())} other)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "trackM_fig1_rsa_v12.png", dpi=150)
    plt.close(fig)

    names_en = ["(1) residue only", "(2) + window", "(3) + position",
                "(4) + LM embedding", "(5) 3D surface only",
                "(6) sequence + 3D", "(7) + 3D patch",
                "(8) 3D only, no sequence", "shuffled labels"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title in ((axes[0], "auc", "AUC"), (axes[1], "ap", "AP")):
        values = [r[key] for r in rows_out]
        colors = ["#4C72B0"] * 4 + ["#55A868"] * 4 + ["#C44E52"]
        ax.bar(range(len(values)), values, color=colors[:len(values)])
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(names_en[:len(values)], rotation=25, ha="right",
                           fontsize=8)
        ax.set_title(title)
        if key == "auc":
            ax.axhline(0.5, color="#888", ls="--", lw=1)
    fig.suptitle("Epitope prediction: adding 3-D surface features", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackM_fig2_configs_v12.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackM_report_v12.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
