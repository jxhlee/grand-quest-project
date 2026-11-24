"""
공용 모듈 — 모든 트랙(A/B/C/D)이 이 파일을 import 해서 쓴다.

병렬 작업에서 가장 위험한 것은 사람마다 다른 라벨, 다른 분할, 다른 좌표를 쓰는 것이다.
그러면 나중에 결과를 비교할 수 없다. 그래서 아래 네 가지는 반드시 여기 것을 쓴다.

  1. 데이터 경로            PATHS
  2. 영역 경계              REGIONS, region_mask()
  3. 항원 라벨              canonical_antigen_class()
  4. 학습/시험 데이터 분할  identity_split()

이 파일을 고치면 모든 트랙의 결과가 바뀐다. 고칠 일이 생기면 먼저 알리고 고친다.

사용 예:
    import sys; sys.path.insert(0, "scripts")
    from common import load_dataset, identity_split, encode_onehot

    data = load_dataset(labeled_only=True)
    train, test = identity_split(data)
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ===================================================================== 경로

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATHS = {
    "alignment":   PROJECT_ROOT / "data" / "processed" / "vh_aligned_v1.fasta",
    "metadata":    PROJECT_ROOT / "data" / "processed" / "vh_metadata_v1.csv",
    "raw_dataset": PROJECT_ROOT / "data" / "processed" / "antibody_dataset_v1.csv",
    "position_stats": PROJECT_ROOT / "results" / "position_conservation_entropy_v2.csv",
    "results":     PROJECT_ROOT / "results",
    "data_processed": PROJECT_ROOT / "data" / "processed",
}

# ===================================================================== 상수

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}
GAP_INDEX = 20          # 갭('-')은 20번
ALN_LEN = 120           # 정렬 길이 (vh_aligned_v1.fasta)

# 1단계 v2에서 확정한 영역 경계 (1-based, 양끝 포함).
# 보존 잔기(22 Cys, 36 Trp, 96 Cys, 110 Trp)를 근거로 정했다.
# 공식 번호 체계(IMGT/Kabat)가 아니라 이 정렬 좌표에서만 쓰는 근사값이다.
REGIONS = {
    "FR1":  (1, 25),
    "CDR1": (26, 35),
    "FR2":  (36, 49),
    "CDR2": (50, 65),
    "FR3":  (66, 97),
    "CDR3": (98, 109),
    "FR4":  (110, 120),
}

CDR_REGIONS = ("CDR1", "CDR2", "CDR3")
FR_REGIONS = ("FR1", "FR2", "FR3", "FR4")


def region_mask(regions=CDR_REGIONS) -> np.ndarray:
    """주어진 영역들에 해당하는 위치면 True 인 길이 120 불리언 배열."""
    mask = np.zeros(ALN_LEN, dtype=bool)
    for name in regions:
        start, end = REGIONS[name]
        mask[start - 1:end] = True
    return mask


def region_of(position: int) -> str:
    """1-based 정렬 위치 -> 영역 이름."""
    for name, (start, end) in REGIONS.items():
        if start <= position <= end:
            return name
    return "?"


REGION_LABELS = [region_of(p) for p in range(1, ALN_LEN + 1)]

# ===================================================================== 항원 라벨
#
# 원본 antigen_desc 는 851종으로 쪼개져 있다 ("Spike protein S1",
# "Spike glycoprotein", "Spike protein S2" 가 모두 같은 코로나 스파이크다).
# 그대로 쓰면 분류 문제가 성립하지 않으므로 아래 규칙으로 묶는다.
#
# 규칙은 (1) 항원 이름의 키워드와 (2) 항원이 유래한 생물종을 함께 본다.
# 어느 규칙에도 걸리지 않으면 "Other" 로 보낸다.

_ANTIGEN_RULES = [
    # (클래스 이름, 이름 정규식, 생물종 정규식)  — 이름과 생물종 모두 만족해야 한다.
    ("SARS-CoV-2_Spike",   r"spike|surface glycoprotein",      r"coronavirus 2|SARS-CoV-2"),
    ("HIV1_Env",           r"gp120|gp160|gp41|envelope glyco", r"immunodeficiency virus"),
    ("Influenza_HA",       r"hemagglutinin|haemagglutinin",    r"[Ii]nfluenza"),
    ("Influenza_NA",       r"neuraminidase",                   r"[Ii]nfluenza"),
    ("Plasmodium",         r".",                               r"[Pp]lasmodium"),
    ("Flavivirus_E",       r"envelope",                        r"[Zz]ika|[Dd]engue|[Ff]lavi"),
    ("Monkeypox",          r".",                               r"[Mm]onkeypox|[Vv]accinia"),
    ("Lysozyme",           r"lysozyme",                        r"."),
    ("Human_protein",      r".",                               r"Homo sapiens"),
]


def canonical_antigen_class(antigen_desc: str, antigen_organism: str) -> str:
    """원본 항원 이름/생물종 -> 분류에 쓸 대표 클래스 이름."""
    desc = (antigen_desc or "").strip()
    org = (antigen_organism or "").strip()
    if not desc:
        return ""                      # 항원 정보 없음 (항체 단독 구조)
    for label, desc_pattern, org_pattern in _ANTIGEN_RULES:
        if re.search(desc_pattern, desc, re.I) and re.search(org_pattern, org):
            return label
    return "Other"


# 분류 실험에 쓰는 기본 클래스 (Other 와 빈 라벨은 제외)
MAIN_CLASSES = ["SARS-CoV-2_Spike", "Human_protein", "HIV1_Env",
                "Influenza_HA", "Influenza_NA", "Plasmodium",
                "Flavivirus_E", "Monkeypox", "Lysozyme"]

# ===================================================================== 데이터 적재


@dataclass
class Dataset:
    """정렬된 VH 서열 묶음. 모든 배열의 첫 축 길이가 같다."""
    ids: list[str]                      # 예: '7K43_2|VH'
    pdb_ids: list[str]                  # 예: '7K43'
    sequences: list[str]                # 정렬된 문자열 (길이 120, '-' 포함)
    matrix: np.ndarray                  # (n, 120) uint8, 0~19 = 아미노산, 20 = 갭
    labels: list[str]                   # canonical_antigen_class() 결과
    raw_antigen: list[str] = field(default_factory=list)
    organism: list[str] = field(default_factory=list)

    def __len__(self):
        return len(self.ids)

    @property
    def is_gap(self) -> np.ndarray:
        return self.matrix == GAP_INDEX

    def subset(self, index) -> "Dataset":
        index = np.asarray(index)
        return Dataset(
            ids=[self.ids[i] for i in index],
            pdb_ids=[self.pdb_ids[i] for i in index],
            sequences=[self.sequences[i] for i in index],
            matrix=self.matrix[index],
            labels=[self.labels[i] for i in index],
            raw_antigen=[self.raw_antigen[i] for i in index],
            organism=[self.organism[i] for i in index],
        )

    def label_counts(self) -> Counter:
        return Counter(self.labels)


def read_fasta(path=None):
    path = Path(path or PATHS["alignment"])
    names, seqs, name, buf = [], [], None, []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    names.append(name), seqs.append("".join(buf))
                name, buf = line[1:], []
            else:
                buf.append(line.upper())
    if name is not None:
        names.append(name), seqs.append("".join(buf))
    return names, seqs


def load_dataset(labeled_only: bool = False,
                 main_classes_only: bool = False,
                 min_class_size: int = 0) -> Dataset:
    """
    정렬 FASTA + 메타데이터를 합쳐 Dataset 으로 돌려준다.

    labeled_only       항원 정보가 있는 서열만 (기본 False)
    main_classes_only  MAIN_CLASSES 에 속하는 것만 ('Other' 제외)
    min_class_size     이 개수 미만인 클래스는 버린다
    """
    names, seqs = read_fasta()
    with Path(PATHS["metadata"]).open(encoding="utf-8", newline="") as handle:
        meta = {f"{row['heavy_entity']}|VH": row for row in csv.DictReader(handle)}

    ids, pdb_ids, sequences, labels, raw_antigen, organism = [], [], [], [], [], []
    for name, seq in zip(names, seqs):
        row = meta.get(name, {})
        label = canonical_antigen_class(row.get("antigen_desc", ""),
                                        row.get("antigen_organism", ""))
        if labeled_only and not label:
            continue
        if main_classes_only and label not in MAIN_CLASSES:
            continue
        ids.append(name)
        pdb_ids.append(row.get("pdb_id", name.split("_")[0]))
        sequences.append(seq)
        labels.append(label)
        raw_antigen.append(row.get("antigen_desc", ""))
        organism.append(row.get("antigen_organism", ""))

    if min_class_size > 0:
        counts = Counter(labels)
        keep = [i for i, lab in enumerate(labels) if counts[lab] >= min_class_size]
        ids = [ids[i] for i in keep]
        pdb_ids = [pdb_ids[i] for i in keep]
        sequences = [sequences[i] for i in keep]
        labels = [labels[i] for i in keep]
        raw_antigen = [raw_antigen[i] for i in keep]
        organism = [organism[i] for i in keep]

    matrix = np.array(
        [[AA_INDEX.get(c, GAP_INDEX) for c in s] for s in sequences], dtype=np.uint8)
    return Dataset(ids, pdb_ids, sequences, matrix, labels, raw_antigen, organism)


# ===================================================================== 부호화


def encode_onehot(matrix: np.ndarray, include_gap: bool = True) -> np.ndarray:
    """(n, 120) 정수 행렬 -> (n, 120*21) 원-핫. include_gap=False 면 120*20."""
    depth = 21 if include_gap else 20
    n, length = matrix.shape
    out = np.zeros((n, length, depth), dtype=np.float32)
    rows = np.repeat(np.arange(n), length)
    cols = np.tile(np.arange(length), n)
    vals = matrix.ravel()
    valid = vals < depth
    out[rows[valid], cols[valid], vals[valid]] = 1.0
    return out.reshape(n, length * depth)


def encode_composition(matrix: np.ndarray) -> np.ndarray:
    """(n, 120) -> (n, 20) 아미노산 조성 비율. 위치 정보를 모두 버린 기준선(baseline)."""
    n = matrix.shape[0]
    out = np.zeros((n, 20), dtype=np.float32)
    for aa in range(20):
        out[:, aa] = (matrix == aa).sum(axis=1)
    totals = out.sum(axis=1, keepdims=True)
    return out / np.maximum(totals, 1)


def blosum62_matrix() -> np.ndarray:
    """(21, 21) BLOSUM62 점수 행렬 (갭 행/열은 0). 서열을 벡터로 바꿀 때 쓴다."""
    from Bio.Align import substitution_matrices
    blosum = substitution_matrices.load("BLOSUM62")
    out = np.zeros((21, 21), dtype=np.float32)
    for i, a in enumerate(AA20):
        for j, b in enumerate(AA20):
            out[i, j] = blosum[a, b]
    return out


def encode_blosum(matrix: np.ndarray) -> np.ndarray:
    """(n, 120) -> (n, 120*21). 원-핫 대신 아미노산 사이 유사성을 담은 표현."""
    table = blosum62_matrix()
    return table[matrix].reshape(matrix.shape[0], -1)


def apply_region_mask(encoded: np.ndarray, regions, depth: int = 21) -> np.ndarray:
    """
    위치별 부호화 결과에서 특정 영역의 위치만 남긴다.
    encoded 는 (n, 120*depth) 모양이어야 한다.
    """
    n = encoded.shape[0]
    reshaped = encoded.reshape(n, ALN_LEN, depth)
    return reshaped[:, region_mask(regions), :].reshape(n, -1)


# ===================================================================== 데이터 분할


def identity_matrix_chunked(matrix: np.ndarray, chunk: int = 256) -> np.ndarray:
    """(n, n) 쌍별 서열 동일성. 둘 다 갭이 아닌 위치만 비교한다."""
    n = matrix.shape[0]
    is_gap = matrix == GAP_INDEX
    out = np.zeros((n, n), dtype=np.float32)
    for i0 in range(0, n, chunk):
        block, block_gap = matrix[i0:i0 + chunk], is_gap[i0:i0 + chunk]
        both = (~block_gap)[:, None, :] & (~is_gap)[None, :, :]
        match = (block[:, None, :] == matrix[None, :, :]) & both
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i0:i0 + chunk] = match.sum(axis=2) / both.sum(axis=2)
    return np.nan_to_num(out)


def cluster_by_identity(matrix: np.ndarray, threshold: float = 0.8) -> np.ndarray:
    """
    동일성이 threshold 이상인 서열을 같은 묶음으로 만든다 (단순 greedy 방식).
    돌려주는 값은 각 서열의 묶음 번호 배열.

    왜 필요한가:
      항체 데이터에는 거의 같은 서열이 여럿 들어 있다. 무작위로 학습/시험을 나누면
      "거의 같은 서열"이 양쪽에 걸쳐 들어가서 시험 정확도가 실제보다 높게 나온다
      (데이터 누수). 묶음 단위로 나누면 이 문제를 줄일 수 있다.
    """
    identity = identity_matrix_chunked(matrix)
    n = matrix.shape[0]
    cluster = -np.ones(n, dtype=int)
    current = 0
    for i in range(n):
        if cluster[i] != -1:
            continue
        members = np.where((identity[i] >= threshold) & (cluster == -1))[0]
        cluster[members] = current
        current += 1
    return cluster


def identity_split(data: Dataset, test_fraction: float = 0.25,
                   threshold: float = 0.8, seed: int = 20261124):
    """
    서열 유사도 묶음 단위로 학습/시험을 나눈다.
    돌려주는 값: (train_index, test_index, cluster)

    모든 트랙은 이 함수를 같은 seed 로 써야 결과를 비교할 수 있다.
    """
    cluster = cluster_by_identity(data.matrix, threshold)
    rng = np.random.default_rng(seed)
    cluster_ids = np.unique(cluster)
    rng.shuffle(cluster_ids)

    target = int(len(data) * test_fraction)
    test_clusters, count = set(), 0
    for cid in cluster_ids:
        if count >= target:
            break
        size = int((cluster == cid).sum())
        test_clusters.add(int(cid))
        count += size

    test_index = np.array([i for i in range(len(data)) if cluster[i] in test_clusters])
    train_index = np.array([i for i in range(len(data)) if cluster[i] not in test_clusters])
    return train_index, test_index, cluster


# ===================================================================== 점수 함수 규약


class ScoringModel:
    """
    4단계(진화 시뮬레이션)와 2단계(분류 모델) 사이의 약속.

    트랙 D는 '진짜 모델'을 기다리지 말고 이 인터페이스에 맞춰 먼저 만든다.
    나중에 트랙 A의 모델을 끼워 넣기만 하면 된다.

    규칙:
      - score(sequences) 는 정렬된 문자열 리스트(길이 120)를 받는다.
      - 돌려주는 값은 (n,) float 배열. 클수록 '목표 항원에 결합할 가능성이 높다'.
      - 이 값은 모델의 예측 점수이지 실제 친화도(Kd)가 아니다. 보고서에 반드시 구분해 적는다.
    """

    name = "base"

    def score(self, sequences: list[str]) -> np.ndarray:
        raise NotImplementedError


class RandomScoringModel(ScoringModel):
    """트랙 D가 먼저 쓸 더미 모델. 결과 해석에 쓰면 안 되고 배관 점검용이다."""

    name = "random_stub"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score(self, sequences):
        return self.rng.random(len(sequences))


class ConservationScoringModel(ScoringModel):
    """
    간단한 기준선 점수 함수: 1단계에서 구한 위치별 아미노산 빈도를 이용해
    '이 서열이 얼마나 전형적인 항체처럼 보이는가'를 로그 확률로 매긴다.

    진짜 결합 예측이 아니다. 트랙 D가 진화 시뮬레이션의 비교 기준선으로 쓴다.
    """

    name = "position_frequency"

    def __init__(self, data: Dataset | None = None, pseudocount: float = 0.5):
        data = data or load_dataset()
        counts = np.full((ALN_LEN, 21), pseudocount, dtype=np.float64)
        for pos in range(ALN_LEN):
            bins = np.bincount(data.matrix[:, pos], minlength=21)
            counts[pos] += bins
        self.logp = np.log(counts / counts.sum(axis=1, keepdims=True))

    def score(self, sequences):
        matrix = np.array(
            [[AA_INDEX.get(c, GAP_INDEX) for c in s] for s in sequences], dtype=np.uint8)
        rows = np.arange(ALN_LEN)
        return np.array([self.logp[rows, seq].sum() for seq in matrix])


# ===================================================================== 저장 도우미


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    # 간단한 자기 점검 — python scripts/common.py
    data = load_dataset()
    print(f"전체 서열 {len(data)}개, 정렬 길이 {data.matrix.shape[1]}")
    print()
    print("항원 클래스 분포:")
    for label, count in data.label_counts().most_common():
        print(f"  {label or '(라벨없음)':24s} {count}")
    print()
    labeled = load_dataset(main_classes_only=True, min_class_size=30)
    print(f"분류 실험용 데이터: {len(labeled)}개, {len(set(labeled.labels))}개 클래스")
    for label, count in labeled.label_counts().most_common():
        print(f"  {label:24s} {count}")
    print()
    print("CDR 위치 수:", region_mask(CDR_REGIONS).sum(),
          " FR 위치 수:", region_mask(FR_REGIONS).sum())
