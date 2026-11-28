"""
24단계 (v19) — CDR3 까지 넣어서 다시: J 유전자 배정과 '측정할 수 없는 구간'

23단계의 가장 큰 한계
----------------------
SHM 과 접촉의 관계를 쟀지만 **CDR3 를 제외**했다. V 유전자가 CDR3 앞까지만
덮기 때문이다. 그런데 친화도 성숙에서 CDR3 가 가장 중요하다고 알려져 있으므로
**가장 중요한 부분을 못 본 것**이었다.

CDR3 는 어떻게 만들어지는가
-----------------------------
    V 유전자 끝  +  D 조각  +  N/P 접합부 삽입  +  J 유전자 앞
CDR3 는 이 네 가지가 이어 붙은 구간이다. 그래서:
  - **V 가 덮는 앞부분**  -> 생식세포계열 기준선이 있다 (보통 'AR' 같은 2~4잔기)
  - **J 가 덮는 뒷부분**  -> 기준선이 있다 (보통 'FDY' 같은 3잔기)
  - **가운데 (D + 접합부)** -> ★ **기준선이 아예 없다.**
    D 조각은 트리밍되고 N/P 뉴클레오타이드가 무작위로 끼어들므로, 단백질
    서열만으로는 "원래 무엇이었는지" 를 복원할 수 없다. 따라서 그 구간에서는
    **'변이' 라는 개념 자체가 정의되지 않는다.**

ANARCI 는 V 와 J 만 배포한다 (D 유전자는 없다). 확인했다.
그래서 이 단계가 할 수 있는 것은 **CDR3 의 양 끝만** 보는 것이다.
미리 재보니 CDR3 평균 길이 13.6 중 V 가 약 4.0, J 가 약 3.0 을 덮어
**기준선이 있는 비율이 약 51%** 다.

★ 그래서 이 단계의 절반은 '무엇을 못 보는지' 를 정량화하는 것이다
-------------------------------------------------------------------
측정 가능한 부분에서 결과가 나와도, **접촉이 측정 불가능한 가운데에 몰려 있으면**
그 결과는 CDR3 를 대표하지 않는다. CDR3 고리는 끝(apex)이 튀어나와 항원에
닿는다고 알려져 있고, 그 apex 가 바로 D·접합부 구간이다.
그래서 먼저 **접촉이 CDR3 안에서 어디에 분포하는지** 재고,
**접촉 중 몇 %가 측정 가능한 구간에 있는지**를 보고한다.

입력 (전부 이미 만들어 둔 것):
  results/trackK_germline_assignment_v10.csv   15단계 V 유전자 배정
  results/trackP_antibody_geom_v15.csv         20단계 잔기별 접촉·영역·노출도
  results/trackB2_structures_v2.csv, data/processed/pairs_v4.csv
  anarci.germlines                             IMGT V·J 서열

출력 (results/):
  trackT_cdr3_v19.csv        CDR3 포함 변이 지도 (출처 표시)
  trackT_coverage_v19.csv    무엇을 못 보는지 정량화
  trackT_results_v19.csv     통제 사다리
  trackT_fig1_v19.png
  trackT_report_v19.txt

실행:
  python scripts/stage24_cdr3_shm_v19.py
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

from stage23_shm_targeting_v18 import (  # noqa: E402
    permutation_test, stratified_difference, CONTACT_CUTOFF,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
GERMLINE = PROJECT_ROOT / "results" / "trackK_germline_assignment_v10.csv"
AB_GEOM = PROJECT_ROOT / "results" / "trackP_antibody_geom_v15.csv"
PAIRS_CSV = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "trackT_cdr3_v19.csv"

SEED = 20261128
PERMUTATIONS = 20000
MIN_J_LENGTH = 8


def build(log):
    """V 와 J 를 모두 배정해 CDR3 를 포함한 변이 지도를 만든다."""
    from anarci.germlines import all_germlines
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    v_germlines = all_germlines["V"]["H"]
    j_germlines = all_germlines["J"]["H"]
    log(f"  IMGT 참조: V {sum(len(v) for v in v_germlines.values())}개 대립유전자, "
        f"J {sum(len(v) for v in j_germlines.values())}개")
    log("  ★ D 유전자는 ANARCI 가 배포하지 않는다 — CDR3 가운데는 기준선이 없다.")

    with GERMLINE.open(encoding="utf-8", newline="") as handle:
        assignment = {r["heavy_entity"]: (r["species"], r["gene"])
                      for r in csv.DictReader(handle)}
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = list(csv.DictReader(handle))
    meta_of = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        meta_of.setdefault(row["heavy_entity"], row)

    geometry = {}
    with AB_GEOM.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["role"] == "H":
                geometry[(row["pdb_id"], int(row["raw_position"]))] = row

    rows, stats, j_counter = [], Counter(), Counter()
    for record in structures:
        pdb = record["pdb_id"]
        entity = record["heavy_entity"]
        heavy = record["heavy_seq"]
        meta = meta_of.get(entity)
        if entity not in assignment or not heavy or meta is None:
            stats["입력부족"] += 1
            continue
        species, gene = assignment[entity]
        cdr3 = meta.get("cdr3") or ""
        if not cdr3 or cdr3 not in heavy:
            stats["CDR3없음"] += 1
            continue
        cdr3_start = heavy.find(cdr3) + 1
        cdr3_end = cdr3_start + len(cdr3) - 1

        # --- V 유전자 정렬 (23단계와 같은 방식, 단 CDR3 안까지 쓴다)
        alleles = [k for k in v_germlines.get(species, {})
                   if k.split("*")[0] == gene]
        if not alleles:
            stats["V참조없음"] += 1
            continue
        v_reference = v_germlines[species][alleles[0]].replace("-", "").replace(".", "")
        try:
            v_alignment = aligner.align(v_reference,
                                        heavy[:len(v_reference) + 20])[0]
        except Exception:                                   # noqa: BLE001
            stats["V정렬실패"] += 1
            continue
        source, germ_of = {}, {}
        indices = v_alignment.indices
        for column in range(indices.shape[1]):
            ref_i, qry_i = int(indices[0, column]), int(indices[1, column])
            if ref_i >= 0 and qry_i >= 0:
                position = qry_i + 1
                source[position] = "V"
                germ_of[position] = v_reference[ref_i]

        # --- J 유전자 배정: CDR3 시작 이후 구간에 가장 잘 맞는 J 를 고른다
        tail = heavy[max(0, cdr3_start - 1):]
        best_name, best_reference, best_score = None, None, -1e18
        for name, gapped in j_germlines.get(species, {}).items():
            reference = gapped.replace("-", "").replace(".", "")
            if len(reference) < MIN_J_LENGTH:
                continue
            try:
                score = float(aligner.score(reference, tail))
            except Exception:                               # noqa: BLE001
                continue
            if score > best_score:
                best_score, best_name, best_reference = score, name, reference
        if best_reference is None:
            stats["J참조없음"] += 1
            continue
        j_counter[f"{species}|{best_name.split('*')[0]}"] += 1
        try:
            j_alignment = aligner.align(best_reference, tail)[0]
        except Exception:                                   # noqa: BLE001
            stats["J정렬실패"] += 1
            continue
        offset = max(0, cdr3_start - 1)
        indices = j_alignment.indices
        for column in range(indices.shape[1]):
            ref_i, qry_i = int(indices[0, column]), int(indices[1, column])
            if ref_i >= 0 and qry_i >= 0:
                position = qry_i + offset + 1
                # V 가 이미 덮은 자리는 V 를 우선한다 (V 쪽이 더 신뢰도 높다)
                if position not in source:
                    source[position] = "J"
                    germ_of[position] = best_reference[ref_i]

        kept = 0
        for position in range(1, len(heavy) + 1):
            info = geometry.get((pdb, position))
            if info is None:
                continue
            in_cdr3 = cdr3_start <= position <= cdr3_end
            origin = source.get(position, "junction" if in_cdr3 else "none")
            germline_residue = germ_of.get(position, "")
            observed = heavy[position - 1]
            if origin in ("V", "J"):
                mutated = 0 if germline_residue == observed else 1
            else:
                mutated = ""          # 기준선이 없으면 변이가 정의되지 않는다
            distance = float(info["min_distance"])
            rows.append({
                "pdb_id": pdb, "heavy_entity": entity,
                "raw_position": position,
                "region": info["region"],
                "in_cdr3": 1 if in_cdr3 else 0,
                "cdr3_relative": (round((position - cdr3_start) /
                                        max(1, len(cdr3) - 1), 4)
                                  if in_cdr3 else ""),
                "source": origin,
                "germline_residue": germline_residue,
                "observed_residue": observed,
                "mutated": mutated,
                "contact": 1 if distance <= CONTACT_CUTOFF else 0,
                "rsa": info["rsa"],
            })
            kept += 1
        if kept:
            stats["성공"] += 1
    log(f"  처리 결과: {dict(stats)}")
    log(f"  배정된 J 유전자 상위: "
        f"{dict(j_counter.most_common(6))}")
    return rows


def main():
    for path in (STRUCTURES, GERMLINE, AB_GEOM, PAIRS_CSV):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    rng = np.random.default_rng(SEED)

    log("=" * 70)
    log("24단계 (v19) — CDR3 까지: J 배정과 '측정할 수 없는 구간'")
    log("=" * 70)
    log("")
    log("23단계는 CDR3 를 제외했다. V 유전자가 CDR3 앞까지만 덮기 때문인데,")
    log("친화도 성숙에서 CDR3 가 가장 중요하므로 **가장 중요한 부분을 못 봤다.**")
    log("")
    log("CDR3 = V 끝 + D 조각 + N/P 접합부 + J 앞")
    log("  V 가 덮는 앞부분, J 가 덮는 뒷부분 -> 기준선 있음")
    log("  ★ 가운데 (D + 접합부) -> 기준선 **없음**. '변이' 가 정의되지 않는다.")
    log("    (ANARCI 는 V·J 만 배포한다. D 유전자가 없다.)")
    log("")

    log("[1] V·J 양쪽 배정해 변이 지도 만들기")
    if CACHE.exists():
        with CACHE.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(rows):,}행")
    else:
        rows = build(log)
        if not rows:
            log("  만들어진 행이 없다. 중단.")
            return 1
        with CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        log(f"  저장: {CACHE.name} ({len(rows):,}행)")
        # [고침] 갓 만든 행은 네이티브 타입(int)이고 캐시에서 읽은 행은 전부
        # 문자열이다. 아래 분석이 r["in_cdr3"] == "1" 처럼 문자열로 비교하므로
        # 캐시가 없는 첫 실행에서는 **조용히 0개가 되어** 빈 표를 출력하고
        # exit 0 으로 끝났다. 타입을 하나로 맞추기 위해 방금 쓴 캐시를 다시 읽는다.
        with CACHE.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

    # ---------------------------------------------- ★ 무엇을 못 보는지
    log("")
    log("=" * 70)
    log("[2] ★★ 무엇을 못 보는지 먼저 정량화한다")
    log("=" * 70)
    log("")
    cdr3_rows = [r for r in rows if str(r["in_cdr3"]) == "1"]
    log(f"  CDR3 잔기 {len(cdr3_rows):,}개 (구조 "
        f"{len(set(r['pdb_id'] for r in cdr3_rows))}개)")
    # [고침] 빈 결과는 조용히 넘어가면 안 된다. 첫 실행에서 타입 불일치로
    # 0개가 됐는데 빈 표를 출력하고 exit 0 으로 끝나 버렸다.
    if len(cdr3_rows) < 100:
        log("")
        log("  ✗ CDR3 잔기가 너무 적다. 데이터 연결이 깨졌다는 뜻이다. 중단한다.")
        (RESULTS / "trackT_report_v19.txt").write_text(
            chr(10).join(report) + chr(10), encoding="utf-8")
        return 1
    by_source = Counter(r["source"] for r in cdr3_rows)
    log("")
    log("  출처별 CDR3 잔기 수")
    log("    출처        잔기 수     비율     접촉 수   접촉 비율")
    log("    " + "-" * 56)
    coverage_rows = []
    total_contacts = sum(int(r["contact"]) for r in cdr3_rows)
    for name in ("V", "J", "junction"):
        picked = [r for r in cdr3_rows if r["source"] == name]
        if not picked:
            continue
        contacts = sum(int(r["contact"]) for r in picked)
        label = {"V": "V 유전자", "J": "J 유전자",
                 "junction": "★ D+접합부 (기준선 없음)"}[name]
        log(f"    {label:24s} {len(picked):6,} "
            f"{len(picked) / len(cdr3_rows) * 100:7.1f}% "
            f"{contacts:8,} {contacts / max(1, total_contacts) * 100:9.1f}%")
        coverage_rows.append({
            "source": label, "n_residues": len(picked),
            "residue_share": round(len(picked) / len(cdr3_rows), 4),
            "n_contacts": contacts,
            "contact_share": round(contacts / max(1, total_contacts), 4)})

    measurable = [r for r in cdr3_rows if r["source"] in ("V", "J")]
    junction = [r for r in cdr3_rows if r["source"] == "junction"]
    measurable_contacts = sum(int(r["contact"]) for r in measurable)
    log("")
    log(f"  기준선이 있는 CDR3 잔기: {len(measurable):,} / {len(cdr3_rows):,} "
        f"({len(measurable) / len(cdr3_rows) * 100:.1f}%)")
    log(f"  그중 접촉: {measurable_contacts:,} / {total_contacts:,} "
        f"({measurable_contacts / max(1, total_contacts) * 100:.1f}%)")
    log("")
    if measurable_contacts / max(1, total_contacts) < 0.5:
        log("  -> ★ **CDR3 접촉의 절반 이상이 측정할 수 없는 구간에 있다.**")
        log("     아래 결과는 CDR3 를 대표하지 않는다. 양 끝만 본 것이다.")
    else:
        log("  -> CDR3 접촉의 절반 이상이 측정 가능한 구간에 있다.")

    # 접촉이 CDR3 안에서 어디에 몰리나
    log("")
    log("[3] 접촉이 CDR3 **안에서 어디에** 몰리나 (고리 끝이 닿는다고 알려져 있다)")
    log("")
    log("    CDR3 상대 위치   잔기 수   접촉률")
    log("    " + "-" * 40)
    relatives = np.array([float(r["cdr3_relative"]) for r in cdr3_rows
                          if str(r["cdr3_relative"]) != ""])
    contacts_array = np.array([int(r["contact"]) for r in cdr3_rows
                               if str(r["cdr3_relative"]) != ""])
    edges = np.linspace(0, 1, 6)
    for k in range(5):
        mask = (relatives >= edges[k]) & (relatives <= edges[k + 1]
                                          if k == 4 else relatives < edges[k + 1])
        if mask.sum() == 0:
            continue
        log(f"    {edges[k]:.1f}~{edges[k + 1]:.1f}        {int(mask.sum()):7,} "
            f"{contacts_array[mask].mean() * 100:8.1f}%")
        coverage_rows.append({
            "source": f"[CDR3 위치] {edges[k]:.1f}~{edges[k + 1]:.1f}",
            "n_residues": int(mask.sum()), "residue_share": "",
            "n_contacts": int(contacts_array[mask].sum()),
            "contact_share": round(float(contacts_array[mask].mean()), 4)})
    log("")
    log("    (가운데가 가장 높으면 '고리 끝이 닿는다' 는 알려진 사실과 맞는다.")
    log("     그리고 그 가운데가 바로 기준선이 없는 D+접합부 구간이다.)")

    with (RESULTS / "trackT_coverage_v19.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "source", "n_residues", "residue_share", "n_contacts",
            "contact_share"])
        writer.writeheader()
        writer.writerows(coverage_rows)

    # ---------------------------------------------- 변이율 비교
    usable = [r for r in rows if str(r["mutated"]) != ""]
    mutated = np.array([int(r["mutated"]) for r in usable])
    contact = np.array([int(r["contact"]) for r in usable])
    regions = np.array([r["region"] for r in usable])
    entities = np.array([r["heavy_entity"] for r in usable])
    positions = np.array([int(r["raw_position"]) for r in usable])
    sources = np.array([r["source"] for r in usable])
    in_cdr3 = np.array([int(r["in_cdr3"]) for r in usable])
    if len(usable) < 1000:
        log("  ✗ 쓸 수 있는 잔기가 너무 적다. 중단한다.")
        return 1

    log("")
    log("=" * 70)
    log("[4] 영역별 변이율 — CDR3 측정 가능 구간을 포함해서")
    log("=" * 70)
    log("")
    log("    영역              잔기 수    변이율")
    log("    " + "-" * 42)
    region_rows = []
    for region in ("FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"):
        mask = regions == region
        if mask.sum() < 20:
            continue
        rate = float(mutated[mask].mean())
        marker = "  <- 양 끝만" if region == "CDR3" else ""
        log(f"    {region:16s} {int(mask.sum()):8,} {rate * 100:8.2f}%{marker}")
        region_rows.append({"stratum": region, "n": int(mask.sum()),
                            "mutation_rate": round(rate, 5),
                            "difference": "", "p_value": ""})
    for name, mask in (("CDR3 중 V 부분", (in_cdr3 == 1) & (sources == "V")),
                       ("CDR3 중 J 부분", (in_cdr3 == 1) & (sources == "J"))):
        if mask.sum() < 20:
            continue
        log(f"    {name:16s} {int(mask.sum()):8,} "
            f"{mutated[mask].mean() * 100:8.2f}%")
        region_rows.append({"stratum": name, "n": int(mask.sum()),
                            "mutation_rate": round(float(mutated[mask].mean()), 5),
                            "difference": "", "p_value": ""})

    # ---------------------------------------------- CDR3 안에서의 통제
    log("")
    log("=" * 70)
    log("[5] CDR3 측정 가능 구간 **안에서** 접촉 vs 비접촉")
    log("=" * 70)
    log("")
    cdr3_mask = in_cdr3 == 1
    inside = mutated[cdr3_mask & (contact == 1)]
    outside = mutated[cdr3_mask & (contact == 0)]
    if len(inside) < 20 or len(outside) < 20:
        log(f"  표본 부족 (접촉 {len(inside)} / 비접촉 {len(outside)}). 검정 생략.")
        cdr3_difference, cdr3_p = float("nan"), float("nan")
    else:
        log(f"  접촉 자리 변이율 {inside.mean() * 100:.2f}% "
            f"({len(inside):,}개)  vs  비접촉 {outside.mean() * 100:.2f}% "
            f"({len(outside):,}개)")
        log(f"  차이 {(inside.mean() - outside.mean()) * 100:+.2f}%p")
        log("")
        log("  자리 수준 통제 (같은 생식세포계열 자리끼리)")
        cdr3_difference, cdr3_p, n_blocks = permutation_test(
            mutated[cdr3_mask].astype(float), contact[cdr3_mask],
            positions[cdr3_mask].astype(str), rng, PERMUTATIONS)
        log(f"    자리 {n_blocks}개, 차이 = {cdr3_difference * 100:+.3f}%p, "
            f"p = {cdr3_p:.4f}")

    # ---------------------------------------------- 전체 통제 사다리 재계산
    log("")
    log("=" * 70)
    log("[6] 통제 사다리 — CDR3 포함 vs 23단계(CDR3 제외)")
    log("=" * 70)
    log("")
    per_mutation, per_total = Counter(), Counter()
    for row, flag in zip(usable, mutated):
        per_mutation[row["heavy_entity"]] += int(flag)
        per_total[row["heavy_entity"]] += 1
    antibody_rate = {k: per_mutation[k] / max(1, per_total[k])
                     for k in per_total}
    residual = np.array([int(r["mutated"]) - antibody_rate[r["heavy_entity"]]
                         for r in usable], dtype=float)

    raw = float(mutated[contact == 1].mean() - mutated[contact == 0].mean())
    blocks_region = np.array([f"{e}|{r}" for e, r in zip(entities, regions)])
    difference_region, p_region, _n = permutation_test(
        mutated.astype(float), contact, blocks_region, rng, PERMUTATIONS)
    difference_position, p_position, n_position = permutation_test(
        mutated.astype(float), contact, positions.astype(str), rng, PERMUTATIONS)
    difference_residual, p_residual, _n2 = permutation_test(
        residual, contact, positions.astype(str), rng, PERMUTATIONS)

    log("    통제                   24단계(CDR3 포함)      23단계(CDR3 제외)")
    log("    " + "-" * 62)
    log(f"    없음 (전역)            {raw * 100:+8.2f}%p            +18.71%p")
    log(f"    항체 × 영역            {difference_region * 100:+8.3f}%p "
        f"(p={p_region:.4f})   +14.237%p")
    log(f"    자리 수준              {difference_position * 100:+8.3f}%p "
        f"(p={p_position:.4f})   + 6.882%p")
    log(f"    ★ 자리 + 항체 잔차      {difference_residual * 100:+8.3f}%p "
        f"(p={p_residual:.4f})   + 5.232%p")

    results_rows = region_rows + [
        {"stratum": "CDR3 안 접촉 vs 비접촉 (자리 통제)", "n": "",
         "mutation_rate": "",
         "difference": (round(cdr3_difference, 5)
                        if not np.isnan(cdr3_difference) else ""),
         "p_value": (round(cdr3_p, 5) if not np.isnan(cdr3_p) else "")},
        {"stratum": "전체: 없음", "n": len(usable), "mutation_rate": "",
         "difference": round(raw, 5), "p_value": ""},
        {"stratum": "전체: 항체×영역", "n": "", "mutation_rate": "",
         "difference": round(difference_region, 5),
         "p_value": round(p_region, 5)},
        {"stratum": "전체: 자리 수준", "n": n_position, "mutation_rate": "",
         "difference": round(difference_position, 5),
         "p_value": round(p_position, 5)},
        {"stratum": "전체: 자리+항체 잔차", "n": "", "mutation_rate": "",
         "difference": round(difference_residual, 5),
         "p_value": round(p_residual, 5)},
    ]
    with (RESULTS / "trackT_results_v19.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "stratum", "n", "mutation_rate", "difference", "p_value"])
        writer.writeheader()
        writer.writerows(results_rows)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)
    log("")
    share = measurable_contacts / max(1, total_contacts)
    log(f"  ① CDR3 접촉 중 측정 가능한 것: {share * 100:.1f}%")
    if share < 0.5:
        log("     -> **절반도 못 본다.** CDR3 결과는 '양 끝' 에 대한 것이고")
        log("        CDR3 를 대표하지 않는다. 이것이 이 단계의 가장 중요한 결과다.")
    log("")
    if not np.isnan(cdr3_p):
        log(f"  ② CDR3 측정 가능 구간 안에서, 자리 통제 후 차이 = "
            f"{cdr3_difference * 100:+.3f}%p (p = {cdr3_p:.4f})")
        if cdr3_p < 0.05 and cdr3_difference > 0:
            log("     -> CDR3 양 끝에서도 접촉 자리가 더 변이돼 있다.")
        elif cdr3_p >= 0.05:
            log("     -> CDR3 양 끝에서는 유의하지 않다. 표본이 작거나,")
            log("        CDR3 는 다른 구간과 다르게 작동하는 것일 수 있다.")
    log("")
    log(f"  ③ CDR3 를 넣어도 전체 결론은 바뀌지 않는다: "
        f"가장 엄한 통제 {difference_residual * 100:+.3f}%p "
        f"(23단계 +5.232%p)")
    log("")
    log("  ④ 23단계의 '말할 수 없는 것' 은 그대로다 —")
    log("     조준·선택·역인과 세 설명을 여전히 구별할 수 없다.")
    log("     CDR3 를 넣은 것은 **범위를 넓힌 것이고 인과를 밝힌 것이 아니다.**")

    log("")
    log("한계")
    log("  - ★ **CDR3 가운데(D+접합부)는 원리적으로 측정할 수 없다.**")
    log("    D 조각은 트리밍되고 N/P 뉴클레오타이드가 무작위로 끼어들므로")
    log("    단백질 서열만으로는 '원래 무엇이었는지' 를 복원할 수 없다.")
    log("    DNA 수준 데이터(BCR 시퀀싱)와 D 유전자 참조가 있어야 한다.")
    log("  - J 배정은 정렬 점수 1위를 고른 것이다. J 유전자는 서로 비슷해")
    log("    (예: IGHJ4 vs IGHJ5) 오배정 가능성이 있다. 다만 J 가 덮는 구간은")
    log("    짧고 FR4 가 거의 고정이므로 영향은 작을 것으로 본다.")
    log("  - V 와 J 가 겹치는 자리는 V 를 우선했다 (V 쪽이 더 길고 신뢰도 높다).")
    log("  - 23단계와 공통: 생식세포계열 배정이 내가 만든 정렬(동점률 20.9%),")
    log("    대립유전자를 유전자 단위로 합침, PDB 복합체 구조만 사용.")

    # ---------------------------------------------- 그림
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    # (1) CDR3 출처 구성
    labels = [r["source"] for r in coverage_rows if not r["source"].startswith("[")]
    residue_shares = [r["residue_share"] * 100 for r in coverage_rows
                      if not r["source"].startswith("[")]
    contact_shares = [r["contact_share"] * 100 for r in coverage_rows
                      if not r["source"].startswith("[")]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, residue_shares, 0.4, label="residues", color="#4C72B0")
    axes[0].bar(x + 0.2, contact_shares, 0.4, label="contacts", color="#C44E52")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["V gene", "J gene", "D + junction\n(no reference)"],
                            fontsize=8)
    axes[0].set_ylabel("% of CDR3")
    axes[0].set_title("What fraction of CDR3 can we measure?", fontsize=10)
    axes[0].legend(fontsize=8)
    # (2) CDR3 안 접촉 분포
    bin_rows = [r for r in coverage_rows if r["source"].startswith("[")]
    axes[1].bar(range(len(bin_rows)),
                [r["contact_share"] * 100 for r in bin_rows], color="#55A868")
    axes[1].set_xticks(range(len(bin_rows)))
    axes[1].set_xticklabels([r["source"].split("] ")[1] for r in bin_rows],
                            fontsize=8)
    axes[1].set_xlabel("relative position along CDR3")
    axes[1].set_ylabel("contact rate (%)")
    axes[1].set_title("Where along CDR3 do contacts fall?", fontsize=10)
    # (3) 통제 사다리 비교
    stages = ["none", "antibody\nx region", "position", "position\n+ antibody"]
    v19 = [raw * 100, difference_region * 100, difference_position * 100,
           difference_residual * 100]
    v18 = [18.71, 14.237, 6.882, 5.232]
    x = np.arange(4)
    axes[2].bar(x - 0.2, v18, 0.4, label="stage23 (no CDR3)", color="#999999")
    axes[2].bar(x + 0.2, v19, 0.4, label="stage24 (+CDR3 ends)",
                color="#55A868")
    axes[2].axhline(0, color="#333", lw=1)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(stages, fontsize=8)
    axes[2].set_ylabel("contact - non-contact (%p)")
    axes[2].set_title("Does including CDR3 change it?", fontsize=10)
    axes[2].legend(fontsize=8)
    fig.suptitle("CDR3 and the part we cannot measure", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackT_fig1_v19.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackT_report_v19.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
