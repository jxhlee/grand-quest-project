"""
1단계 전처리 (v1) — 중쇄 서열에서 가변영역(VH)만 잘라내고 기준 서열에 맞춰 정렬한다.

왜 이 단계가 필요한가:
  수집한 중쇄 서열은 길이가 110~260으로 들쭉날쭉하다. Fab 중쇄에는 가변영역(VH) 뒤에
  불변영역(CH1)의 일부가 붙어 있고, 발현용 태그가 앞에 붙은 것도 있다.
  위치별 보존도를 계산하려면 "같은 위치"가 같은 뜻이어야 하므로
  (1) VH 구간만 남기고 (2) 모든 서열을 같은 길이로 정렬해야 한다.

VH를 어떻게 자르는가:
  항체 중쇄 가변영역은 거의 항상 FR4 끝의 보존 모티프로 끝난다.
      ... W G Q G T L V T V S S
  이 'WGxG' 모티프를 찾아 그 뒤 11개 잔기까지를 VH의 끝으로 본다.
  시작은 서열 맨 앞(QVQL / EVQL 등)으로 본다.
  -> 모티프를 못 찾은 서열은 버리지 않고 따로 세어서 기록한다 (한계로 보고).

정렬을 어떻게 하는가 (MAFFT 없이):
  진짜 다중서열정렬(MSA) 도구를 쓰지 않고, 기준 서열(reference) 하나를 정해
  모든 서열을 기준 서열과 쌍별 정렬(pairwise alignment)한 뒤
  기준 서열의 좌표에 투영한다 = reference-guided alignment.
    - 기준 서열에 갭이 생기는 구간(삽입)은 버린다  -> 그래서 CDR3 길이 차이는 가려진다
    - 서열에 갭이 생기는 구간(결실)은 '-' 로 남긴다
  이 방법의 한계는 보고서에 반드시 적어야 한다. v2에서 MSA 도구로 바꿔 비교할 예정.

출력:
  data/processed/vh_aligned_v1.fasta   정렬된 VH 서열 (1단계 노트북 입력)
  data/processed/vh_metadata_v1.csv    서열별 항원 라벨 등 메타데이터
  data/processed/vh_prepare_log_v1.txt 전처리 통계

실행:
  python scripts/prepare_vh_v1.py
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

from Bio.Align import PairwiseAligner, substitution_matrices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_CSV = PROJECT_ROOT / "data" / "processed" / "antibody_dataset_v1.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_FASTA = OUT_DIR / "vh_aligned_v1.fasta"
OUT_META = OUT_DIR / "vh_metadata_v1.csv"
OUT_LOG = OUT_DIR / "vh_prepare_log_v1.txt"

# FR4 끝 보존 모티프. W-G-(Q/K/R/E/A)-G 다음 약 11잔기까지가 VH.
FR4_MOTIF = re.compile(r"W[GA][QKRHEA]G")
FR4_TAIL = 11

# VH 길이가 이 범위를 벗어나면 자르기가 실패한 것으로 본다.
VH_MIN, VH_MAX = 95, 145

# 기준 서열: 사람 IGHV3-23/IGHJ4 생식세포계열에 가까운 전형적 VH (길이 98 + CDR3)
# 데이터에서 자동으로 고르되, 아래 길이에 가장 가까운 것을 쓴다.
TARGET_REF_LEN = 120


def trim_vh(seq):
    """중쇄 서열에서 VH 구간만 잘라 돌려준다. 실패하면 (None, 이유)."""
    matches = list(FR4_MOTIF.finditer(seq))
    if not matches:
        return None, "FR4모티프없음"
    # 여러 개 잡히면 마지막 것이 FR4일 가능성이 높다(CDR 안의 W와 구분).
    end = matches[-1].end() + FR4_TAIL
    vh = seq[:end]
    if not (VH_MIN <= len(vh) <= VH_MAX):
        return None, f"길이이상({len(vh)})"
    return vh, None


def build_aligner():
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"
    return aligner


def align_to_reference(aligner, reference, seq):
    """seq를 reference 좌표에 투영한 문자열(길이 = len(reference))을 돌려준다."""
    alignment = aligner.align(reference, seq)[0]
    ref_aln, seq_aln = alignment[0], alignment[1]
    projected = []
    for ref_char, seq_char in zip(ref_aln, seq_aln):
        if ref_char == "-":
            continue              # 기준에 없는 삽입 구간은 버린다
        projected.append(seq_char if seq_char != "-" else "-")
    return "".join(projected)


def main():
    if not IN_CSV.exists():
        print(f"입력 파일이 없다: {IN_CSV}")
        print("먼저 scripts/collect_pdb_antibodies_v1.py 를 실행하라.")
        return 1

    with IN_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    print(f"입력 중쇄 서열: {len(rows)}개")

    # 1) VH 구간 자르기
    reasons = Counter()
    trimmed = []
    for row in rows:
        vh, reason = trim_vh(row["heavy_seq"])
        if vh is None:
            reasons[reason.split("(")[0]] += 1
            continue
        row["vh_seq"] = vh
        trimmed.append(row)
    print(f"VH 추출 성공: {len(trimmed)}개 / 실패: {sum(reasons.values())}개 {dict(reasons)}")

    # 2) 같은 VH 서열 중복 제거 (같은 항체가 여러 구조로 등록된 경우)
    seen, unique = {}, []
    for row in trimmed:
        key = row["vh_seq"]
        if key in seen:
            seen[key]["duplicate_pdb_ids"].append(row["pdb_id"])
            continue
        row["duplicate_pdb_ids"] = []
        seen[key] = row
        unique.append(row)
    print(f"중복 제거 후: {len(unique)}개 (제거된 중복 {len(trimmed) - len(unique)}개)")

    # 3) 기준 서열 고르기 — 길이가 TARGET_REF_LEN 에 가장 가까운 서열
    reference_row = min(unique, key=lambda r: abs(len(r["vh_seq"]) - TARGET_REF_LEN))
    reference = reference_row["vh_seq"]
    print(f"기준 서열: {reference_row['pdb_id']} (길이 {len(reference)})")

    # 4) 기준 좌표로 정렬
    aligner = build_aligner()
    for i, row in enumerate(unique, 1):
        row["aligned"] = align_to_reference(aligner, reference, row["vh_seq"])
        if i % 200 == 0:
            print(f"  정렬 {i}/{len(unique)}")

    lengths = {len(r["aligned"]) for r in unique}
    assert lengths == {len(reference)}, f"정렬 길이가 일정하지 않다: {lengths}"

    # 5) 저장
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_FASTA.open("w", encoding="utf-8") as handle:
        for row in unique:
            # heavy_entity 자체가 '7K43_2' 형태이므로 pdb_id를 따로 붙이지 않는다.
            handle.write(f">{row['heavy_entity']}|VH\n{row['aligned']}\n")

    meta_fields = ["pdb_id", "heavy_entity", "vh_len", "antigen_desc", "antigen_organism",
                   "has_antigen", "heavy_organism", "release_date", "duplicate_pdb_ids"]
    with OUT_META.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=meta_fields)
        writer.writeheader()
        for row in unique:
            writer.writerow({
                "pdb_id": row["pdb_id"],
                "heavy_entity": row["heavy_entity"],
                "vh_len": len(row["vh_seq"]),
                "antigen_desc": row["antigen_desc"],
                "antigen_organism": row["antigen_organism"],
                "has_antigen": row["has_antigen"],
                "heavy_organism": row["heavy_organism"],
                "release_date": row["release_date"],
                "duplicate_pdb_ids": ";".join(row["duplicate_pdb_ids"]),
            })

    with_ag = sum(1 for r in unique if r["has_antigen"] == "True")
    top_antigens = Counter(r["antigen_desc"] for r in unique if r["antigen_desc"]).most_common(15)

    lines = [
        "VH 전처리 기록 (v1)",
        f"입력 중쇄 서열: {len(rows)}",
        f"VH 추출 성공: {len(trimmed)}  실패: {sum(reasons.values())} {dict(reasons)}",
        f"중복 제거 후 고유 VH: {len(unique)}",
        f"항원 정보 있는 서열: {with_ag}",
        f"기준 서열: {reference_row['pdb_id']} 길이 {len(reference)}",
        "",
        "가장 많은 항원 15개:",
    ]
    lines += [f"  {count:5d}  {name}" for name, count in top_antigens]
    OUT_LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[-17:]))
    print(f"\n저장: {OUT_FASTA}\n      {OUT_META}\n      {OUT_LOG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
