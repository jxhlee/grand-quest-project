"""
트랙 B / 3단계 — 3차원 구조에서 '실제로 항원과 닿는 자리'를 찾아 CDR 가정을 검증한다.

왜 이 단계가 필요한가:
  1단계에서 우리는 **서열의 다양성만 보고** "CDR이 항원과 닿는 부위일 것"이라고
  가정했다. 엔트로피 봉우리가 CDR1/2/3에 있었으니 그럴듯하지만 **직접 확인한 적이 없다.**
  그런데 v3·v4·v5의 결론이 전부 이 가정 위에 서 있다.
  (예: "CDR은 통제 분할에서도 버텼다", "Framework는 항원과 닿지 않는데도 점수가 났다")
  트랙 B는 **그 가정의 유일한 독립 검증**이다.

어떻게 확인하는가:
  PDB 구조 파일에는 모든 원자의 3차원 좌표가 들어 있다.
  항체 원자와 항원 원자가 가까이 있으면 그 잔기는 실제로 맞닿아 있는 것이다.
  이렇게 찾은, 항원과 직접 닿는 항체 잔기들을 **파라토프(paratope)** 라고 한다.

  거리 기준은 흔히 4.5 Å 을 쓰지만 **임의의 선택**이다. 그래서 잔기별로
  '항원까지의 최소 거리'를 저장해 두고 4.0 / 4.5 / 5.0 Å 세 기준을 모두 본다.
  기준을 바꾸면 결론이 흔들리는지가 중요하다.

구조와 서열을 어떻게 연결하는가 (이 스크립트에서 가장 까다로운 부분):
  ① mmCIF 의 사슬 이름(A, B, H, ...)과 우리 데이터의 entity 번호(10BF_1)는 다르다.
     → 이름으로 맞추려 하지 않고 **서열로 맞춘다.** 구조의 각 사슬에서 관측된
       잔기 서열을 뽑아, 우리가 가진 중쇄 서열과 가장 잘 맞는 사슬을 고른다.
  ② 구조에는 전자밀도가 안 보여 빠진 잔기(disordered)가 있다.
     → 관측된 서열을 우리 서열에 쌍별 정렬해서 대응시키므로 빠진 잔기는
       자동으로 건너뛰어진다. 몇 개가 빠졌는지는 세어서 기록한다.
  ③ 접촉 잔기의 위치는 '그 항체의 원본 좌표'다. 1단계·트랙 A와 비교하려면
     **정렬 좌표(1~120)** 로 옮겨야 한다.
     → `vh_aligned_v1.fasta` 의 120칸 문자열에서 갭을 뺀 것이 그 항체의
       기준 좌표 서열이므로, 거기에 대응시킨 뒤 칸 번호로 바꾼다.

주의 (보고서에 적을 한계):
  - **구조가 풀린 항체만 쓴다.** 전체 항체를 대표하지 않는다.
  - 항원이 여러 사슬이면 모두 항원으로 본다 (삼량체 스파이크 등).
  - 결과가 가정과 달라도 그대로 쓴다. "CDR 가정이 틀렸다"도 훌륭한 결과다.

출력:
  results/trackB_contact_residues_v1.csv    sequence_id, 정렬위치, 최소거리
  results/trackB_position_summary_v1.csv    정렬위치별 접촉 빈도 + region + 엔트로피
  results/trackB_fig1_contact_profile_v1.png
  results/trackB_fig2_entropy_vs_contact_v1.png
  results/trackB_report_v1.txt

실행:
  python scripts/stage3_contacts_v1.py            # 기본 300개 구조
  python scripts/stage3_contacts_v1.py --limit 50 # 적게 돌려보기
"""

import argparse
import csv
import gzip
import io
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ALN_LEN, CDR_REGIONS, PATHS, REGIONS, canonical_antigen_class,
    region_mask, region_of, write_csv,
)

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
ALIGNED_FASTA = PATHS["alignment"]
ENTROPY_CSV = RESULTS / "position_conservation_entropy_v2.csv"
STRUCTURE_DIR = PATHS["data_processed"].parent / "raw" / "structures"

DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
REQUEST_DELAY = 0.3
MAX_FILE_BYTES = 25 * 1024 * 1024

CUTOFFS = (4.0, 4.5, 5.0)
MAIN_CUTOFF = 4.5
SEARCH_RADIUS = max(CUTOFFS)
MIN_CHAIN_IDENTITY = 0.85      # 사슬을 '그 중쇄'로 인정할 최소 일치도
SEED = 20261125

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


# ===================================================================== 입력 준비

def read_aligned_fasta(path):
    """heavy_entity -> 정렬된 120칸 문자열."""
    out, name, chunks = {}, None, []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    out[name] = "".join(chunks)
                name = line[1:].split("|")[0]
                chunks = []
            elif line:
                chunks.append(line)
    if name:
        out[name] = "".join(chunks)
    return out


def column_map(aligned):
    """
    정렬 문자열에서 갭을 뺀 서열과, 그 서열의 i번째 글자가 몇 번 칸인지의 표.
    돌려주는 값: (갭 없는 서열, [칸 번호(1-based), ...])
    """
    sequence, columns = [], []
    for index, char in enumerate(aligned):
        if char != "-":
            sequence.append(char)
            columns.append(index + 1)
    return "".join(sequence), columns


def pick_targets(rows, aligned_of, limit, seed=SEED):
    """
    항원 클래스가 고루 섞이게 구조를 뽑는다.
    한 PDB 당 중쇄 하나만 쓴다 (같은 구조를 여러 번 내려받지 않기 위해).
    """
    rng = np.random.default_rng(seed)
    by_class = defaultdict(list)
    seen_pdb = set()
    for row in rows:
        if row["heavy_entity"] not in aligned_of:
            continue
        if row["pdb_id"] in seen_pdb:
            continue
        seen_pdb.add(row["pdb_id"])
        label = canonical_antigen_class(row["antigen_desc"],
                                        row["antigen_organism"])
        by_class[label].append(row)

    classes = sorted(by_class)
    per_class = max(limit // max(len(classes), 1), 1)
    picked = []
    for label in classes:
        candidates = by_class[label]
        index = rng.permutation(len(candidates))[:per_class]
        picked.extend(candidates[int(i)] for i in index)
    # 자리가 남으면 큰 클래스에서 더 채운다
    if len(picked) < limit:
        remaining = [r for label in classes for r in by_class[label]
                     if r not in picked]
        rng.shuffle(remaining)
        picked.extend(remaining[:limit - len(picked)])
    rng.shuffle(picked)
    return picked[:limit]


# ===================================================================== 내려받기

def download_structure(pdb_id):
    """mmCIF(gzip)을 내려받아 압축을 풀고 파일로 저장한다. 이미 있으면 건너뛴다."""
    STRUCTURE_DIR.mkdir(parents=True, exist_ok=True)
    target = STRUCTURE_DIR / f"{pdb_id}.cif"
    if target.exists() and target.stat().st_size > 0:
        return target, "캐시"
    request = urllib.request.Request(
        DOWNLOAD_URL.format(pdb_id=pdb_id),
        headers={"User-Agent": "grand-quest-student-project/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read(MAX_FILE_BYTES + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as error:
        return None, f"내려받기 실패({type(error).__name__})"
    if len(payload) > MAX_FILE_BYTES:
        return None, "파일이 너무 큼"
    try:
        text = gzip.decompress(payload).decode("utf-8", errors="replace")
    except OSError:
        return None, "압축 해제 실패"
    target.write_text(text, encoding="utf-8")
    return target, "새로 받음"


# ===================================================================== 구조 분석

def chain_sequence(chain):
    """사슬에서 관측된 표준 잔기의 (서열, 잔기 목록)."""
    sequence, residues = [], []
    for residue in chain:
        name = residue.get_resname().strip().upper()
        if name not in THREE_TO_ONE:
            continue
        if not residue.has_id("CA"):
            continue
        sequence.append(THREE_TO_ONE[name])
        residues.append(residue)
    return "".join(sequence), residues


def identity_to(aligner, reference, candidate):
    """candidate 가 reference 와 얼마나 같은지 (0~1). 서열로 사슬을 찾는 데 쓴다."""
    if not candidate or not reference:
        return 0.0, None
    alignment = aligner.align(reference, candidate)[0]
    reference_row, candidate_row = alignment[0], alignment[1]
    matches = sum(1 for a, b in zip(reference_row, candidate_row)
                  if a == b and a != "-")
    return matches / len(reference), alignment


def map_observed_to_columns(aligner, reference, observed, columns):
    """
    구조에서 관측된 서열의 각 위치 -> 정렬 칸 번호.
    대응이 없으면 None 을 넣는다 (구조에 있지만 기준 좌표에 없는 삽입 구간).
    """
    alignment = aligner.align(reference, observed)[0]
    reference_row, observed_row = alignment[0], alignment[1]
    mapping = [None] * len(observed)
    reference_index, observed_index = 0, 0
    for a, b in zip(reference_row, observed_row):
        if a != "-" and b != "-":
            if observed_index < len(mapping) and reference_index < len(columns):
                mapping[observed_index] = columns[reference_index]
            reference_index += 1
            observed_index += 1
        elif a != "-":
            reference_index += 1
        elif b != "-":
            observed_index += 1
    return mapping


def analyse_structure(path, vh_reference, columns, antigen_seq, aligner):
    """
    구조 하나에서 (정렬 칸 -> 항원까지의 최소 거리) 를 돌려준다.
    실패하면 (None, 이유).
    """
    from Bio.PDB import MMCIFParser, NeighborSearch

    parser = MMCIFParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            structure = parser.get_structure("x", str(path))
        except Exception as error:                      # noqa: BLE001
            return None, f"파싱 실패({type(error).__name__})"
    try:
        model = next(structure.get_models())
    except StopIteration:
        return None, "모델 없음"

    chains = {}
    for chain in model:
        sequence, residues = chain_sequence(chain)
        if len(sequence) >= 30:
            chains[chain.id] = (sequence, residues)
    if not chains:
        return None, "사슬 없음"

    # --- 중쇄 찾기: 우리 VH 서열과 가장 잘 맞는 사슬
    best_id, best_identity = None, 0.0
    for chain_id, (sequence, _) in chains.items():
        identity, _ = identity_to(aligner, vh_reference, sequence)
        if identity > best_identity:
            best_id, best_identity = chain_id, identity
    if best_id is None or best_identity < MIN_CHAIN_IDENTITY:
        return None, f"중쇄 사슬 못 찾음(최고 일치도 {best_identity:.2f})"

    # --- 항원 사슬 찾기: 항원 서열과 충분히 맞는 사슬 전부 (삼량체 등)
    antigen_residues = []
    for chain_id, (sequence, residues) in chains.items():
        if chain_id == best_id:
            continue
        identity, _ = identity_to(aligner, antigen_seq[:len(sequence) + 50],
                                  sequence)
        if identity >= 0.6:
            antigen_residues.extend(residues)
    if not antigen_residues:
        return None, "항원 사슬 못 찾음"

    heavy_sequence, heavy_residues = chains[best_id]
    mapping = map_observed_to_columns(aligner, vh_reference, heavy_sequence,
                                      columns)

    antigen_atoms = [atom for residue in antigen_residues
                     for atom in residue if atom.element != "H"]
    if not antigen_atoms:
        return None, "항원 원자 없음"
    search = NeighborSearch(antigen_atoms)

    distances = {}
    for index, residue in enumerate(heavy_residues):
        column = mapping[index]
        if column is None:
            continue
        minimum = None
        for atom in residue:
            if atom.element == "H":
                continue
            near = search.search(atom.coord, SEARCH_RADIUS)
            for other in near:
                distance = float(np.linalg.norm(atom.coord - other.coord))
                if minimum is None or distance < minimum:
                    minimum = distance
        if minimum is not None:
            distances[column] = min(distances.get(column, 1e9), minimum)

    observed_fraction = sum(1 for m in mapping if m is not None) / max(
        len(vh_reference), 1)
    return {"chain": best_id, "identity": best_identity,
            "distances": distances, "observed_fraction": observed_fraction,
            "n_antigen_residues": len(antigen_residues)}, "성공"


# ===================================================================== main

def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--limit", type=int, default=300,
                                 help="분석할 구조 개수 (기본 300)")
    arguments = argument_parser.parse_args()

    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)

    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    aligned_of = read_aligned_fasta(ALIGNED_FASTA)
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    log("=" * 74)
    log("트랙 B — 구조에서 실제 항원 접촉 잔기를 찾아 CDR 가정을 검증한다")
    log("=" * 74)
    log(f"정렬된 VH {len(aligned_of)}개 / 결합 쌍 {len(rows)}개")

    targets = pick_targets(rows, aligned_of, arguments.limit)
    log(f"분석 대상 구조 {len(targets)}개 (항원 클래스가 고루 섞이게 뽑음)")
    class_counts = Counter(canonical_antigen_class(r["antigen_desc"],
                                                   r["antigen_organism"])
                           for r in targets)
    log("  클래스 분포: " + ", ".join(f"{k} {v}"
                                   for k, v in class_counts.most_common()))
    log("")
    log(f"거리 기준: {CUTOFFS} Å 을 모두 본다 (주 기준 {MAIN_CUTOFF} Å)")
    log("잔기별 '항원까지의 최소 거리'를 저장하므로 기준을 바꿔도 다시 계산하지 않는다.")
    log("")

    # ------------------------------------------------- 구조별 처리
    contact_rows = []
    reasons = Counter()
    per_structure = []
    observed_fractions = []

    for index, row in enumerate(targets, 1):
        pdb_id = row["pdb_id"]
        entity = row["heavy_entity"]
        aligned = aligned_of.get(entity)
        if aligned is None:
            reasons["정렬 문자열 없음"] += 1
            continue
        reference, columns = column_map(aligned)

        path, status = download_structure(pdb_id)
        if path is None:
            reasons[status] += 1
            if index % 25 == 0:
                log(f"  [{index}/{len(targets)}] 진행 중... (성공 "
                    f"{len(per_structure)}개)")
            continue
        if status == "새로 받음":
            time.sleep(REQUEST_DELAY)

        result, status = analyse_structure(path, reference, columns,
                                           row["antigen_seq"], aligner)
        if result is None:
            reasons[status] += 1
        else:
            reasons["성공"] += 1
            observed_fractions.append(result["observed_fraction"])
            per_structure.append({
                "pdb_id": pdb_id, "sequence_id": f"{entity}|VH",
                "antigen_class": canonical_antigen_class(
                    row["antigen_desc"], row["antigen_organism"]),
                "n_contacts_main": sum(1 for d in result["distances"].values()
                                       if d <= MAIN_CUTOFF),
            })
            for column, distance in result["distances"].items():
                contact_rows.append({
                    "sequence_id": f"{entity}|VH",
                    "pdb_id": pdb_id,
                    "alignment_position": int(column),
                    "region": region_of(int(column)),
                    "min_distance_angstrom": round(distance, 3),
                })
        if index % 25 == 0:
            log(f"  [{index}/{len(targets)}] 진행 중... (성공 "
                f"{reasons['성공']}개)")

    log("")
    log("[처리 결과]")
    for key, value in reasons.most_common():
        log(f"  {key:28s} {value}")

    if not contact_rows:
        log("")
        log("접촉을 하나도 찾지 못했다. 중단한다.")
        (RESULTS / "trackB_report_v1.txt").write_text("\n".join(report) + "\n",
                                                      encoding="utf-8")
        return 1

    log("")
    log(f"  구조에서 관측된 VH 잔기 비율 평균 "
        f"{np.mean(observed_fractions):.3f}")
    log("  (1.000 이 아닌 것은 전자밀도가 안 보여 빠진 잔기가 있다는 뜻이다)")

    write_csv(RESULTS / "trackB_contact_residues_v1.csv",
              ["sequence_id", "pdb_id", "alignment_position", "region",
               "min_distance_angstrom"], contact_rows)

    # ------------------------------------------------- 위치별 집계
    log("")
    log("=" * 74)
    log("[핵심 질문] 실제 접촉 잔기 중 몇 %가 우리가 정한 CDR 38자리 안에 있는가")
    log("=" * 74)

    cdr_positions = set(np.where(region_mask(CDR_REGIONS))[0] + 1)
    n_structures = len({r["sequence_id"] for r in contact_rows})

    summary_rows = []
    counts_by_cutoff = {}
    for cutoff in CUTOFFS:
        counter = Counter(r["alignment_position"] for r in contact_rows
                          if r["min_distance_angstrom"] <= cutoff)
        counts_by_cutoff[cutoff] = counter
        total = sum(counter.values())
        in_cdr = sum(count for position, count in counter.items()
                     if position in cdr_positions)
        fraction = in_cdr / max(total, 1)
        log(f"  {cutoff} Å 기준: 접촉 잔기 {total:6d}개 중 "
            f"CDR 안 {in_cdr:6d}개 = **{fraction * 100:.1f}%**")

    main_counter = counts_by_cutoff[MAIN_CUTOFF]
    main_total = sum(main_counter.values())
    main_in_cdr = sum(count for position, count in main_counter.items()
                      if position in cdr_positions)
    main_fraction = main_in_cdr / max(main_total, 1)

    log("")
    log("  참고: CDR 은 120칸 중 38칸(31.7%)뿐이다.")
    log(f"  무작위로 닿는다면 31.7% 가 나와야 하는데 {main_fraction * 100:.1f}% 가 나왔다.")
    enrichment = main_fraction / (len(cdr_positions) / ALN_LEN)
    log(f"  농축도 = {enrichment:.2f}배")
    log("")
    if main_fraction >= 0.70:
        log("  -> 70% 이상이다. **1단계의 CDR 가정이 타당하다.**")
        log("     서열의 다양성만 보고 정한 CDR 경계가 실제 결합 부위와 잘 맞는다.")
        log("     따라서 v3·v4·v5 가 이 가정 위에서 낸 결론들이 유지된다.")
    elif main_fraction >= 0.50:
        log("  -> 50~70% 다. 가정이 대체로 맞지만 절반 가까이가 CDR 밖에서 닿는다.")
        log("     'CDR 만 결합에 관여한다'는 단순한 그림은 수정해야 한다.")
    else:
        log("  -> 50% 미만이다. **1단계의 CDR 가정을 다시 봐야 한다.**")
        log("     이 경우 v3·v4·v5 의 영역 기반 해석을 전부 재검토해야 한다.")

    # ------------------------------------------------- 영역별 분포
    log("")
    log("[영역별 접촉 분포] (주 기준 4.5 Å)")
    region_counts = Counter()
    for position, count in main_counter.items():
        region_counts[region_of(int(position))] += count
    log(f"  {'영역':8s} {'칸 수':>6s} {'접촉 수':>9s} {'비율':>8s} {'칸당 접촉':>10s}")
    log("  " + "-" * 50)
    for name in ("FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"):
        start, end = REGIONS[name]
        width = end - start + 1
        count = region_counts.get(name, 0)
        log(f"  {name:8s} {width:6d} {count:9d} "
            f"{count / max(main_total, 1) * 100:7.1f}% {count / width:10.1f}")

    # ------------------------------------------------- 접촉 상위 위치
    log("")
    log("[접촉 빈도 상위 20개 위치]")
    log(f"  {'순위':>4s} {'칸':>5s} {'영역':>7s} {'접촉 구조 수':>12s}")
    log("  " + "-" * 36)
    top = main_counter.most_common(20)
    in_cdr_top = sum(1 for position, _ in top if position in cdr_positions)
    for rank, (position, count) in enumerate(top, 1):
        log(f"  {rank:4d} {position:5d} {region_of(int(position)):>7s} "
            f"{count:12d}")
    log(f"  -> 상위 20개 중 {in_cdr_top}개가 CDR 안에 있다.")

    # ------------------------------------------------- 엔트로피와의 관계
    entropy_of = {}
    if ENTROPY_CSV.exists():
        with ENTROPY_CSV.open(encoding="utf-8", newline="") as handle:
            for entry in csv.DictReader(handle):
                position_key = entry.get("position") or entry.get("alignment_position")
                value = entry.get("entropy_bits") or entry.get("entropy")
                if position_key and value:
                    entropy_of[int(position_key)] = float(value)

    correlation = None
    if entropy_of:
        positions = sorted(set(entropy_of) | set(main_counter))
        entropies = np.array([entropy_of.get(p, 0.0) for p in positions])
        contacts = np.array([main_counter.get(p, 0) for p in positions],
                            dtype=float)
        correlation = float(np.corrcoef(entropies, contacts)[0, 1])
        log("")
        log("[1단계 엔트로피와의 관계]")
        log(f"  위치별 엔트로피 vs 접촉 빈도 상관계수 r = {correlation:.3f}")
        if correlation > 0.4:
            log("  -> 다양한 자리가 실제로 더 많이 닿는다. 1단계의 추론이 뒷받침된다.")
            log("     '다양성이 높은 곳이 결합 부위'라는 가정에 직접 증거가 생겼다.")
        elif correlation > 0.2:
            log("  -> 약한 양의 관계다. 다양성만으로 결합 부위를 정하기는 어렵다.")
        else:
            log("  -> 관계가 거의 없다. 다양성과 접촉은 다른 이야기다.")

    for position in range(1, ALN_LEN + 1):
        row = {"alignment_position": position,
               "region": region_of(position),
               "is_cdr": "yes" if position in cdr_positions else "no",
               "entropy_bits": (round(entropy_of[position], 4)
                                if position in entropy_of else None)}
        for cutoff in CUTOFFS:
            row[f"contacts_{str(cutoff).replace('.', 'p')}A"] = int(
                counts_by_cutoff[cutoff].get(position, 0))
        summary_rows.append(row)

    write_csv(RESULTS / "trackB_position_summary_v1.csv",
              ["alignment_position", "region", "is_cdr", "entropy_bits",
               "contacts_4p0A", "contacts_4p5A", "contacts_5p0A"],
              summary_rows)

    # ------------------------------------------------- 항원 클래스별
    log("")
    log("[항원 클래스별 CDR 비율] (접촉이 충분한 클래스만)")
    by_class = defaultdict(Counter)
    class_of = {s["sequence_id"]: s["antigen_class"] for s in per_structure}
    for row in contact_rows:
        if row["min_distance_angstrom"] <= MAIN_CUTOFF:
            by_class[class_of.get(row["sequence_id"], "?")][
                row["alignment_position"]] += 1
    log(f"  {'항원 클래스':24s} {'접촉 수':>9s} {'CDR 비율':>10s}")
    log("  " + "-" * 48)
    for label, counter in sorted(by_class.items(),
                                 key=lambda t: -sum(t[1].values())):
        total = sum(counter.values())
        if total < 50:
            continue
        in_cdr = sum(c for p, c in counter.items() if p in cdr_positions)
        log(f"  {label:24s} {total:9d} {in_cdr / total * 100:9.1f}%")

    log("")
    log("[요약]")
    log(f"  분석에 성공한 구조 {n_structures}개")
    log(f"  4.5 Å 기준 접촉 잔기 {main_total}개, 그중 CDR 안 {main_fraction * 100:.1f}% "
        f"(농축도 {enrichment:.2f}배)")
    if correlation is not None:
        log(f"  엔트로피-접촉 상관 r = {correlation:.3f}")
    log("")
    log("  ★ 한계: 구조가 풀린 항체만 썼으므로 전체 항체를 대표하지 않는다.")
    log("    또 항원이 여러 사슬인 구조(삼량체 스파이크 등)는 모두 항원으로 봤다.")

    # ------------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(13, 5))
    positions = np.arange(1, ALN_LEN + 1)
    values = np.array([main_counter.get(int(p), 0) for p in positions])
    colors = ["#C44E52" if int(p) in cdr_positions else "#4C72B0"
              for p in positions]
    ax.bar(positions, values, color=colors, width=0.9)
    for name in CDR_REGIONS:
        start, end = REGIONS[name]
        ax.axvspan(start - 0.5, end + 0.5, color="#C44E52", alpha=0.08)
        ax.text((start + end) / 2, values.max() * 0.95, name,
                ha="center", fontsize=9, color="#C44E52")
    ax.set_xlabel("Alignment position (1-120)")
    ax.set_ylabel(f"Number of structures with a contact (<= {MAIN_CUTOFF} A)")
    ax.set_title("Track B: where does the antibody actually touch the antigen?")
    ax.set_xlim(0, ALN_LEN + 1)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackB_fig1_contact_profile_v1.png", dpi=150)
    plt.close(fig)

    if entropy_of:
        fig, ax = plt.subplots(figsize=(7, 6))
        xs = [entropy_of.get(p, 0.0) for p in range(1, ALN_LEN + 1)]
        ys = [main_counter.get(p, 0) for p in range(1, ALN_LEN + 1)]
        is_cdr = [p in cdr_positions for p in range(1, ALN_LEN + 1)]
        ax.scatter([x for x, c in zip(xs, is_cdr) if not c],
                   [y for y, c in zip(ys, is_cdr) if not c],
                   color="#4C72B0", label="Framework position", alpha=0.8)
        ax.scatter([x for x, c in zip(xs, is_cdr) if c],
                   [y for y, c in zip(ys, is_cdr) if c],
                   color="#C44E52", label="CDR position", alpha=0.8)
        ax.set_xlabel("Shannon entropy from stage 1 (bits)")
        ax.set_ylabel(f"Contact count (<= {MAIN_CUTOFF} A)")
        ax.set_title(f"Diversity vs. real contact  (r = {correlation:.3f})")
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(RESULTS / "trackB_fig2_entropy_vs_contact_v1.png", dpi=150)
        plt.close(fig)

    (RESULTS / "trackB_report_v1.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
