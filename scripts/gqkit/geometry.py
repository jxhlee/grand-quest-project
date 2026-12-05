"""
구조 파일(mmCIF/PDB) -> 잔기별 3차원 특징.

18단계(trackN, 항원)와 20단계(trackP, 항체)에서 쓴 특징 정의를 **그대로** 옮겼다.
옮겼다는 말은 믿으면 안 되는 주장이므로, `gq verify-geometry` 명령이
이 모듈의 출력을 그때 저장된 CSV와 한 칸씩 비교한다.

왜 새로 쓸 수밖에 없었나:
  18·20단계의 계산부는 "데이터셋 전체를 훑는 함수" 하나로 되어 있고,
  구조마다 어느 사슬이 중쇄/경쇄/항원인지를 trackB2_structures_v2.csv 에서
  읽어 온다. 새 구조 파일 하나에는 그 표가 없다. 그래서 '구조 하나 + 사슬 지정'
  을 받는 형태로 다시 썼다.

라벨(접촉 여부)은 여기서 계산하지 않는다. 라벨에는 상대편(항원 또는 항체)이
필요하고, 예측할 때는 그게 없다. **특징은 한쪽만으로 계산된다** — 이것이
예측이 성립하는 이유다. (18단계는 항원 단독, 20단계는 Fv 단독에서 계산했다.)
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage17_epitope_3d_v12 import (  # noqa: E402
    CHARGE, HYDRO, MAX_ASA, POLAR, THREE_TO_ONE, chain_sequence,
)

# 18·20단계와 같은 값이어야 한다. 바꾸면 저장된 모델이 무효가 된다.
PATCH_RADII = (6.0, 10.0, 14.0)
LOCAL_WINDOW = 4
BACKBONE = {"N", "CA", "C", "O"}

# 항원용 특징 이름 (18단계 trackN_geometry_v13.csv 의 열 순서와 같다)
ANTIGEN_FIELDS = ["rsa", "sasa", "protrusion", "local_rsa_mean", "local_rsa_max",
                  "ss_d2", "ss_d3", "ss_d4", "curvature"]
# 항체용은 여기에 두 개가 더 붙는다 (20단계)
ANTIBODY_EXTRA = ["cdr_face_distance", "sidechain_outward"]
ANTIBODY_FIELDS = ["rsa", "sasa", "protrusion", "local_rsa_mean", "local_rsa_max",
                   "ss_d2", "ss_d3", "ss_d4", "curvature"] + ANTIBODY_EXTRA

_PATCH_FIELDS = []
for _radius in PATCH_RADII:
    _tag = int(_radius)
    _PATCH_FIELDS += [f"p{_tag}_count", f"p{_tag}_rsa_mean", f"p{_tag}_rsa_max",
                      f"p{_tag}_hydro", f"p{_tag}_charge", f"p{_tag}_polar"]

ANTIGEN_FIELDS = ANTIGEN_FIELDS + _PATCH_FIELDS
ANTIBODY_FIELDS = ANTIBODY_FIELDS + _PATCH_FIELDS


# ------------------------------------------------------------------ 구조 읽기

def load_model(path):
    """mmCIF 또는 PDB 파일에서 첫 번째 모델을 읽는다."""
    from Bio.PDB import MMCIFParser, PDBParser
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".cif", ".mmcif"):
        parser = MMCIFParser(QUIET=True)
    elif suffix in (".pdb", ".ent"):
        parser = PDBParser(QUIET=True)
    else:
        raise ValueError(
            f"확장자로 형식을 알 수 없다: {path.name} (.cif 또는 .pdb 가 필요하다)")
    structure = parser.get_structure(path.stem, str(path))
    try:
        return next(structure.get_models())
    except StopIteration:
        raise ValueError(f"모델이 없는 파일이다: {path.name}") from None


def list_chains(model, min_length=1):
    """사슬 목록 -> [(사슬 id, 서열, 잔기수)]. 어느 사슬을 쓸지 고를 때 보여준다."""
    out = []
    for chain in model:
        sequence, residues = chain_sequence(chain)
        if len(sequence) >= min_length:
            out.append((chain.id, sequence, len(residues)))
    return out


# ------------------------------------------------------------------ 공통 계산

def _isolate(model, chain_ids, min_length, keep=None):
    """
    주어진 사슬만 담은 새 구조를 만든다. 나머지 원자는 **완전히 사라진다.**

    SASA(용매 접근 표면)는 주변 원자에 가려지는 정도이므로, 상대편을 지우지
    않으면 '이미 가려진 면' 이 노출도 0 으로 계산되어 라벨이 특징에 새어 든다.
    18·20단계가 이렇게 한 이유가 그것이고, 여기서도 같이 한다.

    keep   {사슬 id: 남길 위치(1부터)의 집합}. Fab 구조에서 불변영역을
           잘라내는 데 쓴다. **SASA 계산 전에** 잘라야 의미가 있다 —
           CH1 을 함께 두면 Fv/CH1 접촉면의 노출도가 학습 때와 달라진다.
    """
    from Bio.PDB import Model, Structure
    isolated = Structure.Structure("iso")
    new_model = Model.Model(0)
    isolated.add(new_model)
    kept = {}
    for chain_id in chain_ids:
        if chain_id not in model:
            continue
        sequence, residues = chain_sequence(model[chain_id])
        allow = (keep or {}).get(chain_id)
        if allow is not None:
            selected = [i for i in range(len(residues)) if i + 1 in allow]
            sequence = "".join(sequence[i] for i in selected)
            residues = [residues[i] for i in selected]
        if len(sequence) < min_length:
            continue
        # ★ keep 이 없을 때는 18·20단계와 **똑같은** 조건만 쓴다.
        #   chain_sequence() 는 표준 아미노산 이름이 아닌 잔기(MSE 등)도
        #   걸러내는데, 18·20단계는 그런 잔기를 구조에 **남겨 둔 채** SASA 를
        #   계산했다. 남겨 두면 이웃을 가리므로 노출도 값이 달라진다.
        #   그래서 조건을 함부로 넓히면 재현이 깨진다 (gq verify 가 잡는다).
        wanted = {residue.id for residue in residues} if allow else None
        clone = copy.deepcopy(model[chain_id])
        for residue in list(clone):
            if residue.id[0] != " " or "CA" not in residue:
                clone.detach_child(residue.id)
            elif wanted is not None and residue.id not in wanted:
                clone.detach_child(residue.id)
        new_model.add(clone)
        kept[chain_id] = (sequence, residues)
    return isolated, new_model, kept


def _sasa(isolated, new_model):
    from Bio.PDB.SASA import ShrakeRupley
    ShrakeRupley().compute(isolated, level="R")
    out = {}
    for clone in new_model:
        for residue in clone:
            out[(clone.id, residue.id)] = getattr(residue, "sasa", None)
    return out


class _Pool:
    """떼어낸 구조 전체의 잔기를 한 줄로 늘어놓은 것 (공간 이웃 계산용)."""

    def __init__(self, kept, sasa_of):
        coords, owners, rsa, letters = [], [], [], []
        for chain_id, (_sequence, residues) in kept.items():
            for residue in residues:
                raw = sasa_of.get((chain_id, residue.id))
                letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
                coords.append(residue["CA"].coord)
                owners.append((chain_id, residue.id))
                letters.append(letter)
                rsa.append(np.nan if raw is None
                           else raw / MAX_ASA.get(letter, 200.0))
        self.coords = np.asarray(coords, dtype=float)
        self.rsa = np.asarray(rsa, dtype=float)
        self.hydro = np.array([HYDRO.get(c, 0.0) for c in letters])
        self.charge = np.array([CHARGE.get(c, 0.0) for c in letters])
        self.polar = np.array([1.0 if c in POLAR else 0.0 for c in letters])
        self.centre = self.coords.mean(axis=0)
        self.radius = float(np.sqrt(
            ((self.coords - self.centre) ** 2).sum(axis=1).mean())) or 1.0
        self.index_of = {key: i for i, key in enumerate(owners)}

    def patches(self, coord, self_key, row):
        distances = np.sqrt(((self.coords - coord) ** 2).sum(axis=1))
        self_index = self.index_of.get(self_key)
        for patch_radius in PATCH_RADII:
            tag = int(patch_radius)
            near = distances < patch_radius
            if self_index is not None:
                near[self_index] = False
            count = int(near.sum())
            row[f"p{tag}_count"] = count
            if count:
                near_rsa = self.rsa[near]
                valid = ~np.isnan(near_rsa)
                row[f"p{tag}_rsa_mean"] = round(
                    float(near_rsa[valid].mean()), 5) if valid.any() else 0.0
                row[f"p{tag}_rsa_max"] = round(
                    float(near_rsa[valid].max()), 5) if valid.any() else 0.0
                row[f"p{tag}_hydro"] = round(float(self.hydro[near].mean()), 5)
                row[f"p{tag}_charge"] = round(float(self.charge[near].sum()), 5)
                row[f"p{tag}_polar"] = round(float(self.polar[near].mean()), 5)
            else:
                for suffix in ("rsa_mean", "rsa_max", "hydro", "charge", "polar"):
                    row[f"p{tag}_{suffix}"] = 0.0


def _backbone_shape(chain_coords, position, coord, row):
    """2차구조 대리지표와 국소 곡률. DSSP 가 아니라 CA 거리로 대신한 것이다."""
    for gap, name in ((2, "ss_d2"), (3, "ss_d3"), (4, "ss_d4")):
        lo, hi = position - gap, position + gap
        row[name] = round(float(np.linalg.norm(
            chain_coords[hi] - chain_coords[lo])), 4) \
            if 0 <= lo and hi < len(chain_coords) else -1.0
    if 0 < position < len(chain_coords) - 1:
        before = chain_coords[position - 1] - coord
        after = chain_coords[position + 1] - coord
        norm = np.linalg.norm(before) * np.linalg.norm(after)
        row["curvature"] = round(float(before @ after / norm), 5) if norm else 0.0
    else:
        row["curvature"] = 0.0


def _local_window(chain_rsa, position, row):
    window = [v for v in chain_rsa[max(0, position - LOCAL_WINDOW):
                                   position + LOCAL_WINDOW + 1] if v is not None]
    row["local_rsa_mean"] = round(float(np.mean(window)), 5) if window else 0.0
    row["local_rsa_max"] = round(float(np.max(window)), 5) if window else 0.0


def _chain_rsa_coords(residues, chain_id, sasa_of):
    chain_rsa, chain_coords = [], []
    for residue in residues:
        raw = sasa_of.get((chain_id, residue.id))
        letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
        chain_rsa.append(None if raw is None
                         else raw / MAX_ASA.get(letter, 200.0))
        chain_coords.append(residue["CA"].coord)
    return chain_rsa, np.asarray(chain_coords, dtype=float)


# ------------------------------------------------------------------ 항원 (18단계)

def antigen_geometry(model, chain_ids, min_length=20):
    """
    항원 사슬만 떼어내 잔기별 특징을 계산한다 (18단계 정의).

    돌려주는 값: [{chain, index, position, residue, ...특징}]
      index    0부터 — 관측된 잔기의 순서
      position 1부터 — 같은 것을 1부터 센 값 (사람이 읽는 번호)
    """
    isolated, new_model, kept = _isolate(model, chain_ids, min_length)
    if not kept:
        raise ValueError(
            f"쓸 수 있는 사슬이 없다 (요청: {','.join(chain_ids)}, "
            f"표준 아미노산 {min_length}개 이상이어야 한다)")
    sasa_of = _sasa(isolated, new_model)
    pool = _Pool(kept, sasa_of)

    rows = []
    for chain_id, (_sequence, residues) in kept.items():
        chain_rsa, chain_coords = _chain_rsa_coords(residues, chain_id, sasa_of)
        for position, residue in enumerate(residues):
            raw = sasa_of.get((chain_id, residue.id))
            if raw is None:
                continue
            letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
            coord = residue["CA"].coord
            row = {
                "chain": chain_id, "index": position, "position": position + 1,
                "pdb_residue": residue.id[1], "residue": letter,
                "rsa": round(raw / MAX_ASA.get(letter, 200.0), 5),
                "sasa": round(float(raw), 3),
                "protrusion": round(float(
                    np.linalg.norm(coord - pool.centre)) / pool.radius, 5),
            }
            _local_window(chain_rsa, position, row)
            _backbone_shape(chain_coords, position, coord, row)
            pool.patches(coord, (chain_id, residue.id), row)
            rows.append(row)
    return rows


# ------------------------------------------------------------------ 항체 (20단계)

def antibody_geometry(model, heavy_chain, light_chain=None,
                      cdr_positions=None, min_length=30, keep=None):
    """
    Fv(중쇄 + 경쇄)만 떼어내 잔기별 특징을 계산한다 (20단계 정의).

    cdr_positions   중쇄 CDR 에 해당하는 관측 위치(1부터)의 집합.
                    cdr_face_distance 를 재는 기준점(CDR 면의 무게중심)에 쓴다.
                    CDR 정의는 서열에서 오므로 접촉 정보를 쓰지 않는다.
                    None 이면 Fv 무게중심을 기준으로 쓴다 (= 특징이 무의미해진다).
    """
    chain_ids = [heavy_chain] + ([light_chain] if light_chain else [])
    isolated, new_model, kept = _isolate(model, chain_ids, min_length, keep)
    if heavy_chain not in kept:
        raise ValueError(
            f"중쇄 사슬 '{heavy_chain}' 을 쓸 수 없다 "
            f"(표준 아미노산 {min_length}개 이상이어야 한다)")
    sasa_of = _sasa(isolated, new_model)
    pool = _Pool(kept, sasa_of)

    # ★ CDR 면의 무게중심 — 항원이 닿는 면은 CDR 들이 모여 만든다.
    cdr_points = []
    if cdr_positions:
        _sequence, residues = kept[heavy_chain]
        for position, residue in enumerate(residues, start=1):
            if position in cdr_positions:
                cdr_points.append(residue["CA"].coord)
    cdr_centre = (np.asarray(cdr_points, dtype=float).mean(axis=0)
                  if cdr_points else pool.centre)

    rows = []
    for chain_id, (_sequence, residues) in kept.items():
        role = "H" if chain_id == heavy_chain else "L"
        chain_rsa, chain_coords = _chain_rsa_coords(residues, chain_id, sasa_of)
        for position, residue in enumerate(residues):
            raw = sasa_of.get((chain_id, residue.id))
            if raw is None:
                continue
            letter = THREE_TO_ONE.get(residue.get_resname().upper(), "A")
            coord = residue["CA"].coord
            row = {
                "chain": chain_id, "role": role, "index": position,
                "position": position + 1, "pdb_residue": residue.id[1],
                "residue": letter,
                "rsa": round(raw / MAX_ASA.get(letter, 200.0), 5),
                "sasa": round(float(raw), 3),
                "protrusion": round(float(
                    np.linalg.norm(coord - pool.centre)) / pool.radius, 5),
                "cdr_face_distance": round(float(
                    np.linalg.norm(coord - cdr_centre)) / pool.radius, 5),
            }
            _local_window(chain_rsa, position, row)
            # 곁사슬이 코어 반대쪽(바깥)을 향하는가
            side = [a.coord for a in residue
                    if a.element != "H" and a.get_id() not in BACKBONE]
            if side:
                tip = np.asarray(side, dtype=float).mean(axis=0)
                v1 = tip - coord
                v2 = pool.centre - coord
                norm = np.linalg.norm(v1) * np.linalg.norm(v2)
                row["sidechain_outward"] = round(
                    float(-(v1 @ v2) / norm), 5) if norm else 0.0
            else:
                row["sidechain_outward"] = 0.0
            _backbone_shape(chain_coords, position, coord, row)
            pool.patches(coord, (chain_id, residue.id), row)
            rows.append(row)
    return rows


# ------------------------------------------------------------------ 라벨 (검증용)

def contact_labels(model, target_chain_ids, partner_chain_ids, cutoff=4.5):
    """
    상대편까지의 최소 원자 거리. 예측에는 쓰지 않는다 — **검증에만** 쓴다.
    (예측할 때 상대편이 있으면 예측할 것이 없다.)

    돌려주는 값: {(사슬 id, 관측 index): 최소거리}
    """
    from scipy.spatial.distance import cdist
    partner = []
    for chain_id in partner_chain_ids:
        if chain_id not in model:
            continue
        for residue in model[chain_id]:
            if residue.id[0] != " ":
                continue
            for atom in residue:
                if atom.element != "H":
                    partner.append(atom.coord)
    if not partner:
        raise ValueError(f"상대편 사슬에 원자가 없다: {','.join(partner_chain_ids)}")
    partner = np.asarray(partner, dtype=float)

    out = {}
    for chain_id in target_chain_ids:
        if chain_id not in model:
            continue
        _sequence, residues = chain_sequence(model[chain_id])
        for position, residue in enumerate(residues):
            own = np.asarray([a.coord for a in residue if a.element != "H"],
                             dtype=float)
            if own.size == 0:
                continue
            out[(chain_id, position)] = float(cdist(own, partner).min())
    return out
