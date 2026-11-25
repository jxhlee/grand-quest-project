"""
트랙 B v2 — 구조에서 접촉 정보를 '제대로' 다시 뽑는다.

v1 이 남긴 세 가지 빈 칸을 메우는 것이 목적이다. v1 은
  ① 접촉 위치를 **정렬 좌표(1~120)로만** 저장했다
     -> 정렬은 삽입을 버리므로 CDR3 가 잘려 있다(1단계의 그 문제).
        v8 파라토프 예측이 이 좌표를 쓰고 있었으므로 같은 한계를 물려받았다.
  ② **경쇄를 전혀 보지 않았다**
     -> 실제 파라토프는 중쇄와 경쇄가 함께 만든다. 절반만 본 셈이다.
  ③ **항원 쪽 접촉(에피토프)을 저장하지 않았다**
     -> "어디에 붙나"의 반대쪽 질문을 아예 다루지 못했다.

v2 는 같은 구조 파일(이미 내려받아 캐시됨)을 다시 읽어 세 가지를 모두 저장한다.
**새로 내려받지 않는다** — `data/raw/structures/` 에 300개가 그대로 있다.

저장하는 좌표:
  · **원본 좌표**: 그 사슬의 서열에서 몇 번째 잔기인가 (1부터)
    -> 정렬에 의존하지 않으므로 CDR3 가 잘리지 않는다
  · 정렬 좌표: v1 결과와 비교하기 위해 중쇄에 대해서만 함께 저장

사슬을 어떻게 찾는가 (v1 과 같은 방침):
  mmCIF 의 사슬 이름(A, B, H…)과 우리 데이터의 entity 번호는 다르다.
  이름으로 맞추지 않고 **서열로 맞춘다.** 우리가 가진 중쇄/경쇄/항원 서열과
  가장 잘 맞는 사슬을 고르고, 일치도가 낮으면 버린다.

출력:
  results/trackB2_paratope_v2.csv    항체 쪽 접촉 (중쇄 + 경쇄, 원본 좌표)
  results/trackB2_epitope_v2.csv     항원 쪽 접촉 (에피토프, 원본 좌표)
  results/trackB2_structures_v2.csv  구조별 서열 (예측 모델의 입력이 된다)
  results/trackB2_report_v2.txt

실행:
  python scripts/stage3_contacts_v2.py
"""

import csv
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PATHS, canonical_antigen_class, region_of, write_csv  # noqa: E402
from prepare_pairs_v4 import trim_vh  # noqa: E402
from stage2_classify_v3 import trim_vl  # noqa: E402
from stage2_lm_v5a_ngram import cdr_spans  # noqa: E402
from stage3_contacts_v1 import (  # noqa: E402
    THREE_TO_ONE, chain_sequence, column_map, identity_to, read_aligned_fasta,
)

RESULTS = PATHS["results"]
STRUCTURE_DIR = PATHS["data_processed"].parent / "raw" / "structures"
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
DATASET_CSV = PATHS["raw_dataset"]

SEARCH_RADIUS = 5.0
MAIN_CUTOFF = 4.5
MIN_IDENTITY_HEAVY = 0.85
MIN_IDENTITY_LIGHT = 0.80
MIN_IDENTITY_ANTIGEN = 0.60


def map_observed(aligner, reference, observed):
    """
    구조에서 관측된 서열의 각 위치 -> 기준 서열의 위치(0부터).
    대응이 없으면 None. 빠진 잔기(disordered)는 자동으로 건너뛰어진다.
    """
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


def min_distances(residues, search):
    """각 잔기에서 상대 원자 집합까지의 최소 거리. 없으면 None."""
    out = []
    for residue in residues:
        minimum = None
        for atom in residue:
            if atom.element == "H":
                continue
            for other in search.search(atom.coord, SEARCH_RADIUS):
                distance = float(np.linalg.norm(atom.coord - other.coord))
                if minimum is None or distance < minimum:
                    minimum = distance
        out.append(minimum)
    return out


def region_labels_raw(vh):
    """
    원본 VH 서열의 각 위치에 영역 이름을 붙인다 (정렬 없이, **대비책**).

    ☆ 이것만 쓰면 안 된다 — 교차 검증에서 드러난 문제:
      이 방식(보존 잔기에서 고정 창을 세는 heuristic)으로 라벨을 붙이고
      정렬 기준 라벨과 비교했더니 **227 대 4로 비대칭**하게 어긋났다.
      즉 내 원본 구간 추정이 체계적으로 **너무 좁다.**
      놓친 자리는 50번(49회), 33번(25회), 100~106번 — 전부 CDR 경계였다.
      (CDR2 는 Trp36 기준 고정 16칸 창이라 경계가 한 칸씩 밀렸고,
       CDR3 는 짧은 경우와 긴 경우의 경계가 제대로 잡히지 않았다.)

      정렬 기준 라벨은 1단계 v2 에서 보존 잔기로 경계를 맞춘 것이고
      트랙 B v1 에서 구조로도 확인됐다. 그쪽이 더 믿을 만하다.
      -> 그래서 `region_labels_from_alignment()` 를 주로 쓰고,
         정렬 문자열이 없을 때만 이 함수를 쓴다.
    """
    labels = ["FR"] * len(vh)
    for name, (start, end) in cdr_spans(vh).items():
        for i in range(start, min(end, len(vh))):
            labels[i] = name
    return labels


def region_labels_from_alignment(reference, observed, columns_of_observed):
    """
    원본 좌표의 각 위치에 **정렬 기준 영역 이름**을 붙인다.

    방법: 관측된 잔기마다 대응하는 정렬 칸을 알고 있으므로(columns_of_observed),
    그 칸의 영역 이름을 쓴다. 정렬에 대응이 없는 자리(삽입)는
    **바로 앞 자리의 영역을 물려받는다.**

    왜 물려받아도 되는가: 삽입은 거의 전부 CDR3 안에서 일어난다
    (1단계에서 확인: 원본 CDR3 평균 14.5 인데 정렬은 12칸만 준다).
    즉 삽입 자리는 CDR3 로 분류되는 것이 맞다. 정렬 자체는 그 자리를
    표현할 수 없었지만, 원본 좌표에서는 제대로 붙일 수 있다.
    """
    labels = [None] * len(reference)
    mapping = map_observed(_ALIGNER_HOLDER["aligner"], reference, observed)
    last = "FR"
    for observed_index, raw_index in enumerate(mapping):
        if raw_index is None:
            continue
        column = (columns_of_observed[observed_index]
                  if observed_index < len(columns_of_observed) else None)
        if column is not None:
            last = region_of(int(column))
        labels[raw_index] = last
    # 빈 자리는 앞에서 이어받고, 맨 앞은 FR 로 둔다
    current = "FR"
    for i, value in enumerate(labels):
        if value is None:
            labels[i] = current
        else:
            current = value
    return labels


# 정렬기를 함수들이 공유하기 위한 자리 (main 에서 채운다)
_ALIGNER_HOLDER = {}


def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    if not STRUCTURE_DIR.exists():
        print(f"구조 캐시가 없다: {STRUCTURE_DIR}")
        print("먼저 scripts/stage3_contacts_v1.py 를 실행해 구조를 내려받아라.")
        return 1

    from Bio.Align import PairwiseAligner, substitution_matrices
    from Bio.PDB import MMCIFParser, NeighborSearch

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"
    _ALIGNER_HOLDER["aligner"] = aligner

    log("=" * 74)
    log("트랙 B v2 — 접촉 정보를 원본 좌표로, 경쇄까지, 에피토프까지")
    log("=" * 74)
    log("")
    log("v1 이 남긴 빈 칸 셋을 메운다:")
    log("  ① 정렬 좌표만 저장 -> **원본 좌표**로 저장 (CDR3 가 잘리지 않는다)")
    log("  ② 경쇄를 보지 않음 -> **경쇄도 함께** (파라토프는 중쇄+경쇄가 만든다)")
    log("  ③ 에피토프 없음   -> **항원 쪽 접촉도** 저장")
    log("")
    log("구조는 이미 캐시돼 있으므로 새로 내려받지 않는다.")

    # ---------------------------------------------- 참조 서열 모으기
    pairs_by_pdb = defaultdict(list)
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pairs_by_pdb[row["pdb_id"]].append(row)

    light_by_pdb = defaultdict(set)
    with DATASET_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["light_seq"]:
                light_by_pdb[row["pdb_id"]].add(row["light_seq"])

    aligned_of = read_aligned_fasta(PATHS["alignment"])

    files = sorted(STRUCTURE_DIR.glob("*.cif"))
    log(f"캐시된 구조 파일 {len(files)}개")
    log("")

    parser = MMCIFParser(QUIET=True)
    paratope_rows, epitope_rows, structure_rows = [], [], []
    stats = Counter()

    for index, path in enumerate(files, 1):
        pdb_id = path.stem.upper()
        candidates = pairs_by_pdb.get(pdb_id)
        if not candidates:
            stats["쌍 정보 없음"] += 1
            continue
        pair = candidates[0]
        heavy_reference = pair["vh_seq"]
        antigen_reference = pair["antigen_seq"]
        entity = pair["heavy_entity"]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                structure = parser.get_structure("x", str(path))
                model = next(structure.get_models())
            except Exception:                            # noqa: BLE001
                stats["파싱 실패"] += 1
                continue

        chains = {}
        for chain in model:
            sequence, residues = chain_sequence(chain)
            if len(sequence) >= 30:
                chains[chain.id] = (sequence, residues)
        if not chains:
            stats["사슬 없음"] += 1
            continue

        # --- 중쇄 찾기
        heavy_id, heavy_identity = None, 0.0
        for chain_id, (sequence, _) in chains.items():
            identity, _ = identity_to(aligner, heavy_reference, sequence)
            if identity > heavy_identity:
                heavy_id, heavy_identity = chain_id, identity
        if heavy_id is None or heavy_identity < MIN_IDENTITY_HEAVY:
            stats["중쇄 못 찾음"] += 1
            continue

        # --- 항원 사슬 찾기 (여러 개일 수 있다: 삼량체 등)
        antigen_ids = []
        for chain_id, (sequence, _) in chains.items():
            if chain_id == heavy_id:
                continue
            identity, _ = identity_to(aligner,
                                      antigen_reference[:len(sequence) + 50],
                                      sequence)
            if identity >= MIN_IDENTITY_ANTIGEN:
                antigen_ids.append(chain_id)
        if not antigen_ids:
            stats["항원 못 찾음"] += 1
            continue

        # --- 경쇄 찾기 (있으면)
        light_id, light_reference, light_identity = None, None, 0.0
        for reference in light_by_pdb.get(pdb_id, ()):
            trimmed = trim_vl(reference) or reference
            for chain_id, (sequence, _) in chains.items():
                if chain_id == heavy_id or chain_id in antigen_ids:
                    continue
                identity, _ = identity_to(aligner, trimmed, sequence)
                if identity > light_identity:
                    light_id, light_reference = chain_id, trimmed
                    light_identity = identity
        has_light = light_id is not None and light_identity >= MIN_IDENTITY_LIGHT
        if not has_light:
            light_id, light_reference = None, None

        # --- 원자 집합
        antigen_residues = [residue for chain_id in antigen_ids
                            for residue in chains[chain_id][1]]
        antigen_atoms = [atom for residue in antigen_residues
                         for atom in residue if atom.element != "H"]
        antibody_residues = list(chains[heavy_id][1])
        if has_light:
            antibody_residues += list(chains[light_id][1])
        antibody_atoms = [atom for residue in antibody_residues
                          for atom in residue if atom.element != "H"]
        if not antigen_atoms or not antibody_atoms:
            stats["원자 없음"] += 1
            continue

        antigen_search = NeighborSearch(antigen_atoms)
        antibody_search = NeighborSearch(antibody_atoms)

        # --- 항체 쪽 (파라토프)
        aligned_string = aligned_of.get(entity)
        alignment_columns = None
        if aligned_string is not None:
            ungapped, columns = column_map(aligned_string)
            alignment_map = map_observed(aligner, ungapped,
                                         chains[heavy_id][0])
            alignment_columns = [columns[m] if m is not None
                                 and m < len(columns) else None
                                 for m in alignment_map]

        for role, chain_id, reference in (("H", heavy_id, heavy_reference),
                                          ("L", light_id, light_reference)):
            if chain_id is None:
                continue
            sequence, residues = chains[chain_id]
            mapping = map_observed(aligner, reference, sequence)
            if role == "L":
                labels = ["VL"] * len(reference)
            elif alignment_columns is not None:
                # 정렬 기준 영역 이름을 원본 좌표로 옮긴다 (삽입은 앞 자리를 물려받음)
                labels = region_labels_from_alignment(reference, sequence,
                                                      alignment_columns)
            else:
                labels = region_labels_raw(reference)   # 대비책
            distances = min_distances(residues, antigen_search)
            for position, (raw_index, distance) in enumerate(
                    zip(mapping, distances)):
                if raw_index is None or distance is None:
                    continue
                row = {
                    "pdb_id": pdb_id,
                    "heavy_entity": entity,
                    "chain_role": role,
                    "raw_position": raw_index + 1,
                    "residue": reference[raw_index],
                    "region": labels[raw_index] if raw_index < len(labels)
                    else "?",
                    "min_distance_angstrom": round(distance, 3),
                    "alignment_position": (
                        alignment_columns[position]
                        if role == "H" and alignment_columns
                        and position < len(alignment_columns) else None),
                }
                paratope_rows.append(row)

        # --- 항원 쪽 (에피토프)
        offset = 0
        for chain_id in antigen_ids:
            sequence, residues = chains[chain_id]
            mapping = map_observed(aligner,
                                   antigen_reference[:len(sequence) + 50],
                                   sequence)
            distances = min_distances(residues, antibody_search)
            for raw_index, distance in zip(mapping, distances):
                if raw_index is None or distance is None:
                    continue
                epitope_rows.append({
                    "pdb_id": pdb_id,
                    "antigen_chain": chain_id,
                    "raw_position": raw_index + 1,
                    "residue": antigen_reference[raw_index]
                    if raw_index < len(antigen_reference) else "?",
                    "min_distance_angstrom": round(distance, 3),
                })
            offset += 1

        structure_rows.append({
            "pdb_id": pdb_id,
            "heavy_entity": entity,
            "heavy_chain": heavy_id,
            "light_chain": light_id or "",
            "antigen_chains": ";".join(antigen_ids),
            "heavy_identity": round(heavy_identity, 3),
            "light_identity": round(light_identity, 3) if has_light else None,
            "antigen_class": canonical_antigen_class(pair["antigen_desc"],
                                                     pair["antigen_organism"]),
            "heavy_seq": heavy_reference,
            "light_seq": light_reference or "",
            "antigen_seq": antigen_reference,
        })
        stats["성공"] += 1
        stats["경쇄 포함" if has_light else "경쇄 없음"] += 1

        if index % 50 == 0:
            log(f"  [{index}/{len(files)}] 성공 {stats['성공']}개")

    log("")
    log("[처리 결과]")
    for key, value in stats.most_common():
        log(f"  {key:16s} {value}")

    if not paratope_rows:
        log("접촉을 찾지 못했다. 중단한다.")
        return 1

    write_csv(RESULTS / "trackB2_paratope_v2.csv",
              ["pdb_id", "heavy_entity", "chain_role", "raw_position",
               "residue", "region", "min_distance_angstrom",
               "alignment_position"], paratope_rows)
    write_csv(RESULTS / "trackB2_epitope_v2.csv",
              ["pdb_id", "antigen_chain", "raw_position", "residue",
               "min_distance_angstrom"], epitope_rows)
    write_csv(RESULTS / "trackB2_structures_v2.csv",
              ["pdb_id", "heavy_entity", "heavy_chain", "light_chain",
               "antigen_chains", "heavy_identity", "light_identity",
               "antigen_class", "heavy_seq", "light_seq", "antigen_seq"],
              structure_rows)

    # ---------------------------------------------- 점검
    log("")
    log("=" * 74)
    log("[데이터 점검] v1 과 비교")
    log("=" * 74)

    heavy_contacts = [r for r in paratope_rows
                      if r["chain_role"] == "H"
                      and r["min_distance_angstrom"] <= MAIN_CUTOFF]
    light_contacts = [r for r in paratope_rows
                      if r["chain_role"] == "L"
                      and r["min_distance_angstrom"] <= MAIN_CUTOFF]
    epitope_contacts = [r for r in epitope_rows
                        if r["min_distance_angstrom"] <= MAIN_CUTOFF]

    log(f"  중쇄 접촉 잔기 {len(heavy_contacts)}개 (v1 은 3,301개)")
    log(f"  경쇄 접촉 잔기 {len(light_contacts)}개  <- v1 에는 없던 것")
    log(f"  항원 접촉 잔기(에피토프) {len(epitope_contacts)}개  <- v1 에는 없던 것")
    log("")

    heavy_share = len(heavy_contacts) / max(len(heavy_contacts)
                                            + len(light_contacts), 1)
    log(f"  파라토프에서 중쇄가 차지하는 비율 {heavy_share * 100:.1f}% "
        f"(경쇄 {100 - heavy_share * 100:.1f}%)")
    if heavy_share < 0.75:
        log("  -> 경쇄의 기여가 작지 않다. v1 이 중쇄만 본 것은 실제로 절반을 놓친 것이다.")
    else:
        log("  -> 중쇄가 대부분을 차지한다. 그래도 경쇄 기여가 0은 아니다.")

    # 영역별 (원본 좌표 기준)
    log("")
    log("  [중쇄 영역별 접촉] 원본 좌표 기준 — CDR3 가 잘리지 않았다")
    # 영역 이름은 두 가지가 섞여 있다:
    #   정렬 기준 라벨 -> FR1/FR2/FR3/FR4, CDR1/CDR2/CDR3
    #   대비책 라벨    -> FR (정렬 문자열이 없는 항체)
    # 둘을 한 표에 그려야 FR 비율이 작아 보이는 오해가 없다.
    region_counts = Counter(r["region"] for r in heavy_contacts)
    total = sum(region_counts.values())
    for name in sorted(region_counts, key=lambda n: (-region_counts[n], n)):
        count = region_counts[name]
        log(f"    {name:6s} {count:6d}  {count / max(total, 1) * 100:5.1f}%")
    cdr_share = sum(count for name, count in region_counts.items()
                    if name.startswith("CDR")) / max(total, 1)
    fr_share = 1.0 - cdr_share
    log(f"    (Framework 계열 합계 {fr_share * 100:.1f}%)")
    log(f"    CDR 합계 {cdr_share * 100:.1f}%  (v1 정렬 좌표 기준은 91.9%)")

    # CDR3 길이 확인 — 정렬이 잘랐던 바로 그 지점
    cdr3_positions = [r["raw_position"] for r in heavy_contacts
                      if r["region"] == "CDR3"]
    if cdr3_positions:
        log("")
        log(f"  CDR3 접촉 잔기의 원본 위치 범위 "
            f"{min(cdr3_positions)}~{max(cdr3_positions)}")
        log("  (정렬 좌표에서는 12칸에 눌려 있었다. 이제 실제 위치가 보인다.)")

    log("")
    log("  [에피토프 점검]")
    per_structure = Counter(r["pdb_id"] for r in epitope_contacts)
    if per_structure:
        values = np.array(list(per_structure.values()))
        log(f"    구조당 에피토프 잔기 평균 {values.mean():.1f} "
            f"중앙값 {int(np.median(values))} 최소 {values.min()} "
            f"최대 {values.max()}")
        log("    (교과서적으로 에피토프는 15~25잔기다. 자릿수가 맞는지 확인용.)")

    log("")
    log("  ★ 한계")
    log("    - 경쇄 참조 서열은 antibody_dataset_v1.csv 의 light_seq 를 VL 로 자른 것이다.")
    log("      한 구조에 경쇄가 여럿이면 가장 잘 맞는 하나만 썼다.")
    log("    - 항원이 여러 사슬이면 모두 항원으로 보고, 좌표는 기준 서열 하나에")
    log("      투영했다. 삼량체에서 같은 위치가 여러 번 세어질 수 있다.")
    log("    - 빠진 잔기(disordered)는 '닿지 않음'이 아니라 '모름'인데,")
    log("      여기서는 아예 행을 만들지 않았다(v1 은 음성으로 섞여 있었다).")

    (RESULTS / "trackB2_report_v2.txt").write_text("\n".join(report) + "\n",
                                                   encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
