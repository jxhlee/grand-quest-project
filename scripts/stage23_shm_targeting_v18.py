"""
23단계 (v18) — 체세포 초돌연변이는 '항원과 닿는 자리'를 조준하는가?

왜 이 질문인가
---------------
지금까지 만든 것은 전부 **예측 모델**이었고, 그중 상당 부분은 교과서 지식의
재확인이었다 (CDR 엔트로피가 높다 / 접촉이 CDR에 몰린다). 주제의 절반인
"**적응 면역계를 이해하는**" 쪽은 10~12단계뿐이고 그건 **시뮬레이션**이다 —
9단계에서 그 점수 함수가 적대적 예시에 취약함을 내가 직접 보였다.

이번에는 **모델 예측이 아니라 측정**이다. 그리고 실제 면역학 논점을 묻는다.

    친화도 성숙(affinity maturation)은 어떻게 작동하는가?
      (가) 변이가 **결합 부위를 조준해서** 일어난다 (지향성 가설)
      (나) 변이는 거의 **무작위로 뿌려지고** 선택이 걸러낸다 (무작위+선택 가설)

(나)가 교과서적 설명이지만, AID 효소가 특정 서열 모티프를 선호하고 그 모티프가
CDR에 몰려 있다는 것이 알려져 있어 '부분적 조준'이 존재한다. **접촉 자리 수준에서
조준이 일어나는가**는 다른 질문이고, 우리 데이터로 직접 물을 수 있다.

쓰는 데이터 (전부 이미 만들어 둔 것)
--------------------------------------
  15단계: 항체별 생식세포계열 V 유전자 배정 (265개 유전자, 8종, IMGT 서열)
  20단계: 항체 잔기별 **실측 접촉 거리** + 영역 + 노출도(Fv 단독 기준)

항체 각각을 **자기 생식세포계열 서열**과 정렬해 변이 자리를 찾고,
그 자리가 접촉 잔기인지 본다.

★★ 반드시 통제해야 하는 것 — 이게 이 분석의 전부다
-----------------------------------------------------
**CDR은 변이도 많고 접촉도 많다.** 통제 없이 재면 "변이가 접촉 자리에 몰린다"가
나오는데, 그건 전부 "둘 다 CDR에 있다"로 설명된다. 그래서:

  ① **영역 안에서 비교한다.** 같은 영역(FR1/CDR1/FR2/CDR2/FR3) 안에서
     접촉 자리와 비접촉 자리의 변이율을 비교한다.
  ② **노출도 안에서 비교한다.** 변이는 드러난 자리에서 더 잘 용인될 수 있고
     접촉 자리는 드러나 있다. 노출도 사분위 안에서 다시 비교한다.
  ③ **항체 안에서 짝지어 비교한다.** 항체마다 변이 수가 다르므로
     (항체 × 영역) 블록 **안에서만** 라벨을 섞는 순열검정을 쓴다.

  ④ CDR3·FR4 는 **제외한다.** V 유전자는 CDR3 앞까지만 덮는다.
     CDR3 의 '변이' 는 SHM 이 아니라 V-D-J 접합부 다양성이므로 섞으면 안 된다.

★ 파이프라인 검증 — 해석 전에 먼저 확인한다
---------------------------------------------
변이 검출이 제대로 되는지 **알려진 사실로** 확인한다.
AID 효소는 **WRCY / RGYW 모티프**(W=A/T, R=A/G, Y=C/T)를 선호한다고 알려져 있다.
우리가 찾은 변이가 그 모티프에 몰려 있지 않으면 변이 검출이 틀린 것이다.
(단, 모티프는 DNA 서열 기준이고 우리는 단백질만 있으므로 완벽한 검증은 아니다.
 그래서 보조로 '변이가 CDR에 몰리는가' 도 함께 본다 — 이건 확실히 알려진 사실이다.)

출력 (results/):
  trackS_mutations_v18.csv   항체×위치별 변이/접촉/영역/노출도
  trackS_results_v18.csv     통제별 변이율 비교
  trackS_fig1_v18.png
  trackS_report_v18.txt

실행:
  python scripts/stage23_shm_targeting_v18.py
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
GERMLINE = PROJECT_ROOT / "results" / "trackK_germline_assignment_v10.csv"
AB_GEOM = PROJECT_ROOT / "results" / "trackP_antibody_geom_v15.csv"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "trackS_mutations_v18.csv"

SEED = 20261128
PERMUTATIONS = 20000
CONTACT_CUTOFF = 4.5
# V 유전자가 덮는 영역만 쓴다. CDR3 는 V-D-J 접합부라 SHM 이 아니다.
V_REGIONS = ["FR1", "CDR1", "FR2", "CDR2", "FR3"]
# AID 선호 모티프의 단백질 수준 근사는 불가능하므로, 아미노산 수준에서
# 알려진 SHM 선호 잔기(Ser/Tyr 가 많은 CDR 핫스팟)를 보조 지표로만 쓴다.


def build_mutation_table(log):
    """항체 각각을 자기 생식세포계열 V 서열과 정렬해 변이 자리를 찾는다."""
    from anarci.germlines import all_germlines
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    heavy_germlines = all_germlines["V"]["H"]
    with GERMLINE.open(encoding="utf-8", newline="") as handle:
        assignment = {r["heavy_entity"]: (r["species"], r["gene"],
                                          float(r["margin"]))
                      for r in csv.DictReader(handle)}
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = list(csv.DictReader(handle))

    # 20단계 캐시: (pdb, 위치) -> 영역·접촉거리·노출도
    geometry = {}
    with AB_GEOM.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["role"] != "H":
                continue
            geometry[(row["pdb_id"], int(row["raw_position"]))] = row
    log(f"  20단계 중쇄 잔기 정보 {len(geometry):,}개")

    rows, stats = [], Counter()
    for record in structures:
        pdb = record["pdb_id"]
        entity = record["heavy_entity"]
        heavy = record["heavy_seq"]
        if entity not in assignment or not heavy:
            stats["배정없음"] += 1
            continue
        species, gene, margin = assignment[entity]
        alleles = [k for k in heavy_germlines.get(species, {})
                   if k.split("*")[0] == gene]
        if not alleles:
            stats["참조없음"] += 1
            continue
        reference = heavy_germlines[species][alleles[0]]
        reference = reference.replace("-", "").replace(".", "")
        query = heavy[:len(reference) + 15]
        try:
            alignment = aligner.align(reference, query)[0]
        except Exception:                                   # noqa: BLE001
            stats["정렬실패"] += 1
            continue

        reference_row, query_row = alignment[0], alignment[1]
        query_index = 0
        mutated = {}
        for a, b in zip(reference_row, query_row):
            if b != "-":
                query_index += 1
            if a != "-" and b != "-":
                mutated[query_index] = (0 if a == b else 1, a, b)

        kept = 0
        for position, (flag, germ_letter, obs_letter) in mutated.items():
            info = geometry.get((pdb, position))
            if info is None:
                continue
            region = info["region"]
            if region not in V_REGIONS:
                continue           # CDR3·FR4 제외 (V 유전자 밖)
            distance = float(info["min_distance"])
            rows.append({
                "pdb_id": pdb, "heavy_entity": entity,
                "species": species, "gene": gene,
                "assignment_margin": margin,
                "raw_position": position,
                "region": region,
                "germline_residue": germ_letter,
                "observed_residue": obs_letter,
                "mutated": flag,
                "contact": 1 if distance <= CONTACT_CUTOFF else 0,
                "min_distance": round(distance, 3),
                "rsa": info["rsa"],
            })
            kept += 1
        if kept:
            stats["성공"] += 1
        else:
            stats["겹치는자리없음"] += 1
    log(f"  처리 결과: {dict(stats)}")
    return rows


def stratified_difference(values, labels, groups):
    """
    블록 안에서 (접촉 - 비접촉) 차이를 구해 블록 크기로 가중 평균한다.

    [고침] 처음에는 전역 차이를 그대로 썼다.
      observed = values[labels==1].mean() - values[labels==0].mean()
    블록 구조를 귀무분포에만 적용했으므로 p 값은 유효했지만 **점추정값은
    통제되지 않은 숫자**였다. 그런데 판정문이 "통제 후에도 +18.714%p" 라고 써서
    통제된 값처럼 보이게 했다. 세 통제의 숫자가 소수점 셋째까지 똑같이 나온 것이
    그 증거였다 — 통제가 작동했다면 같을 수 없다.
    """
    total_weight, total = 0.0, 0.0
    for group in groups:
        inside = values[group][labels[group] == 1]
        outside = values[group][labels[group] == 0]
        if len(inside) == 0 or len(outside) == 0:
            continue
        weight = float(len(inside))        # 접촉 자리 수로 가중
        total += weight * (inside.mean() - outside.mean())
        total_weight += weight
    if total_weight == 0:
        return float("nan")
    return total / total_weight


def permutation_test(values, labels, blocks, rng, permutations=PERMUTATIONS):
    """
    labels(접촉 여부)를 **블록 안에서만** 섞어 귀무분포를 만든다.
    통계량도 블록 안에서 구한 층화 추정값을 쓴다 (위 [고침] 참고).
    """
    index = defaultdict(list)
    for position, block in enumerate(blocks):
        index[block].append(position)
    shufflable = [np.array(v) for v in index.values()
                  if len(set(labels[v])) == 2]
    if not shufflable:
        return float("nan"), float("nan"), 0
    observed = stratified_difference(values, labels, shufflable)
    null = np.empty(permutations)
    for tick in range(permutations):
        shuffled = labels.copy()
        for group in shufflable:
            shuffled[group] = rng.permutation(shuffled[group])
        null[tick] = stratified_difference(values, shuffled, shufflable)
    null = null[~np.isnan(null)]
    if len(null) == 0:
        return observed, float("nan"), len(shufflable)
    p_value = float((np.abs(null) >= abs(observed)).mean())
    return observed, p_value, len(shufflable)


def main():
    for path in (STRUCTURES, GERMLINE, AB_GEOM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            if path == AB_GEOM:
                print("먼저 scripts/stage20_paratope_3d_v15.py 를 실행하라.")
            if path == GERMLINE:
                print("먼저 scripts/stage15_germline_v10.py 를 실행하라.")
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    rng = np.random.default_rng(SEED)

    log("=" * 70)
    log("23단계 (v18) — 체세포 초돌연변이는 '닿는 자리'를 조준하는가?")
    log("=" * 70)
    log("")
    log("모델 예측이 아니라 **측정**이다. 실제 면역학 논점을 묻는다:")
    log("  (가) 변이가 결합 부위를 **조준해서** 일어난다 (지향성)")
    log("  (나) 변이는 거의 **무작위로 뿌려지고** 선택이 걸러낸다 (무작위+선택)")
    log("")
    log("★ 반드시 통제할 것: CDR 은 변이도 많고 접촉도 많다.")
    log("  통제 없이 재면 '변이가 접촉 자리에 몰린다' 가 나오는데 그건")
    log("  전부 '둘 다 CDR 에 있다' 로 설명된다.")
    log("")

    log("[1] 변이 지도 만들기")
    if CACHE.exists():
        with CACHE.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(rows):,}행")
    else:
        rows = build_mutation_table(log)
        if not rows:
            log("  만들어진 행이 없다. 중단.")
            return 1
        with CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        log(f"  저장: {CACHE.name} ({len(rows):,}행)")

    mutated = np.array([int(r["mutated"]) for r in rows])
    contact = np.array([int(r["contact"]) for r in rows])
    regions = np.array([r["region"] for r in rows])
    entities = np.array([r["heavy_entity"] for r in rows])
    rsa = np.array([float(r["rsa"]) for r in rows])

    log("")
    log(f"  잔기 {len(rows):,}개, 항체 {len(set(entities)):,}개")
    log(f"  변이율 {mutated.mean() * 100:.2f}%, 접촉 비율 {contact.mean() * 100:.2f}%")
    per_antibody = Counter()
    for row in rows:
        per_antibody[row["heavy_entity"]] += int(row["mutated"])
    counts = np.array(list(per_antibody.values()))
    log(f"  항체당 변이 수: 중앙값 {np.median(counts):.0f}, "
        f"평균 {counts.mean():.1f}, 범위 {counts.min()}~{counts.max()}")

    # ---------------------------------------------- 파이프라인 검증
    log("")
    log("[2] ★ 해석 전 검증 — 변이 검출이 제대로 됐나")
    log("    알려진 사실: SHM 은 CDR 에 몰린다. 그게 안 보이면 검출이 틀린 것이다.")
    log("")
    log("    영역      잔기 수    변이율")
    log("    " + "-" * 36)
    region_rows = []
    for region in V_REGIONS:
        mask = regions == region
        if mask.sum() == 0:
            continue
        rate = float(mutated[mask].mean())
        log(f"    {region:8s} {int(mask.sum()):8,} {rate * 100:8.2f}%")
        region_rows.append({"region": region, "n": int(mask.sum()),
                            "mutation_rate": round(rate, 5)})
    cdr_mask = np.isin(regions, ["CDR1", "CDR2"])
    fr_mask = np.isin(regions, ["FR1", "FR2", "FR3"])
    cdr_rate, fr_rate = mutated[cdr_mask].mean(), mutated[fr_mask].mean()
    log("")
    log(f"    CDR(1·2) {cdr_rate * 100:.2f}%  vs  FR {fr_rate * 100:.2f}%  "
        f"-> {cdr_rate / max(fr_rate, 1e-9):.2f}배")
    if cdr_rate > fr_rate * 1.2:
        log("    -> **CDR 에 변이가 몰린다. 알려진 사실과 맞는다.**")
        log("       변이 검출이 작동하는 것으로 본다.")
    else:
        log("    -> CDR 쏠림이 약하다. 변이 검출이나 생식세포계열 배정을 의심해야 한다.")
        log("       아래 결과를 그만큼 깎아서 읽어야 한다.")

    # ---------------------------------------------- 통제 없는 비교 (일부러 먼저)
    log("")
    log("[3] 통제 **없이** 비교하면 (이게 함정이다)")
    raw_contact = float(mutated[contact == 1].mean())
    raw_other = float(mutated[contact == 0].mean())
    log(f"    접촉 자리 변이율 {raw_contact * 100:.2f}%  vs  "
        f"비접촉 {raw_other * 100:.2f}%  -> 차이 "
        f"{(raw_contact - raw_other) * 100:+.2f}%p")
    log(f"    배수 {raw_contact / max(raw_other, 1e-9):.2f}배")
    log("    이 숫자만 보면 '조준한다' 고 쓰고 싶어진다. 그런데 접촉 자리는")
    log("    대부분 CDR 에 있고 CDR 은 원래 변이가 많다. 통제해야 한다.")

    # ---------------------------------------------- 영역 안에서 비교
    log("")
    log("[4] ★ 영역 **안에서** 비교 (핵심 통제)")
    log("")
    log("    영역     접촉자리 변이율   비접촉 변이율    차이      접촉 n")
    log("    " + "-" * 60)
    within_rows = []
    for region in V_REGIONS:
        mask = regions == region
        if mask.sum() < 50:
            continue
        inside = mutated[mask & (contact == 1)]
        outside = mutated[mask & (contact == 0)]
        if len(inside) < 20 or len(outside) < 20:
            log(f"    {region:8s} (접촉 자리 {len(inside)}개 — 표본 부족)")
            within_rows.append({"stratum": region, "n_contact": len(inside),
                                "rate_contact": "", "rate_other": "",
                                "difference": "", "p_value": ""})
            continue
        difference = float(inside.mean() - outside.mean())
        log(f"    {region:8s} {inside.mean() * 100:12.2f}% "
            f"{outside.mean() * 100:14.2f}% {difference * 100:+9.2f}%p "
            f"{len(inside):8,}")
        within_rows.append({"stratum": region, "n_contact": len(inside),
                            "rate_contact": round(float(inside.mean()), 5),
                            "rate_other": round(float(outside.mean()), 5),
                            "difference": round(difference, 5),
                            "p_value": ""})

    # ---------------------------------------------- 순열검정
    log("")
    log("[5] 순열검정 — (항체 × 영역) 블록 안에서만 라벨을 섞는다")
    log(f"    순열 {PERMUTATIONS}회. 블록 안에서 섞으므로 항체별 변이율 차이와")
    log("    영역 효과가 자동으로 상쇄된다.")
    log("")
    blocks = np.array([f"{e}|{r}" for e, r in zip(entities, regions)])
    observed, p_value, n_blocks = permutation_test(
        mutated.astype(float), contact, blocks, rng)
    log(f"    블록 {n_blocks}개 (양쪽 라벨이 함께 있는 것)")
    log(f"    접촉 - 비접촉 변이율 차이 = {observed * 100:+.3f}%p,  "
        f"p = {p_value:.4f}")

    # ---------------------------------------------- 노출도 통제
    log("")
    log("[6] 노출도 **안에서** 비교 (두 번째 통제)")
    log("    변이는 드러난 자리에서 더 잘 용인될 수 있고 접촉 자리는 드러나 있다.")
    log("")
    quartiles = np.quantile(rsa, [0.25, 0.5, 0.75])
    bins = np.digitize(rsa, quartiles)
    log("    노출도 사분위   접촉자리 변이율   비접촉 변이율    차이      접촉 n")
    log("    " + "-" * 64)
    for q in range(4):
        mask = bins == q
        inside = mutated[mask & (contact == 1)]
        outside = mutated[mask & (contact == 0)]
        if len(inside) < 20 or len(outside) < 20:
            log(f"    Q{q + 1} (표본 부족: 접촉 {len(inside)}개)")
            continue
        difference = float(inside.mean() - outside.mean())
        log(f"    Q{q + 1}          {inside.mean() * 100:12.2f}% "
            f"{outside.mean() * 100:14.2f}% {difference * 100:+9.2f}%p "
            f"{len(inside):8,}")
        within_rows.append({"stratum": f"노출도 Q{q + 1}",
                            "n_contact": len(inside),
                            "rate_contact": round(float(inside.mean()), 5),
                            "rate_other": round(float(outside.mean()), 5),
                            "difference": round(difference, 5),
                            "p_value": ""})

    # ---------------------------------------------- 영역+노출도 동시 통제
    log("")
    log("[7] 영역과 노출도를 **동시에** 통제")
    both_blocks = np.array([f"{r}|{b}" for r, b in zip(regions, bins)])
    observed_both, p_both, n_both = permutation_test(
        mutated.astype(float), contact, both_blocks, rng)
    log(f"    블록 {n_both}개 (영역 × 노출도 사분위)")
    log(f"    차이 = {observed_both * 100:+.3f}%p,  p = {p_both:.4f}")

    # ---------------------------------------------- 자리 수준 통제 (가장 엄함)
    log("")
    log("[7-2] ★★ **자리(position) 수준** 통제 — 가장 엄한 통제")
    log("")
    log("    영역 통제는 거칠다. V 유전자의 어떤 자리는 **원래 변이가 잘 생기면서")
    log("    동시에 구조적으로 계면에 있을** 수 있고, 그러면 영역 통제로 안 걸러진다.")
    log("")
    log("    더 엄한 방법: **같은 생식세포계열 자리끼리만 비교한다.**")
    log("    어떤 자리는 항원에 따라 닿는 항체도 있고 안 닿는 항체도 있다.")
    log("    같은 자리에서 '닿는 항체' 와 '안 닿는 항체' 의 변이율을 비교하면")
    log("    **자리 고유의 변이 성향이 완전히 상쇄된다.**")
    log("")
    positions = np.array([int(r["raw_position"]) for r in rows])
    observed_position, p_position, n_position = permutation_test(
        mutated.astype(float), contact, positions.astype(str), rng)
    log(f"    양쪽 라벨이 함께 있는 자리 {n_position}개")
    log(f"    차이 = {observed_position * 100:+.3f}%p,  p = {p_position:.4f}")
    log("")
    if not np.isnan(p_position) and p_position < 0.05 and observed_position > 0:
        log("    -> **같은 자리끼리 비교해도 접촉하는 쪽이 더 많이 변이돼 있다.**")
        log("       자리 고유의 변이 성향으로는 설명되지 않는다.")
    elif not np.isnan(p_position) and p_position >= 0.05:
        log("    -> 같은 자리끼리 비교하면 차이가 유의하지 않다.")
        log("       앞의 결과는 **자리 고유의 변이 성향**으로 설명된다.")
        log("       즉 '계면에 있는 자리가 원래 변이가 잘 생기는 자리' 였던 것이다.")
    # ---------------------------------------------- 항체 효과 교란 점검
    log("")
    log("[7-3] ★★ 자리 수준 통제에 남은 교란 — **항체 효과**")
    log("")
    log("    자리 수준 통제는 '자리' 효과를 지웠지만 '항체' 효과는 안 지웠다.")
    log("    성숙도가 높은 항체는 (1) 변이가 많고 (2) 계면이 클 수 있다.")
    log("    그러면 어떤 자리에서든 '닿는 쪽' 에 변이 많은 항체가 몰려")
    log("    자리를 고정해도 차이가 나온다. 먼저 교란이 실재하는지 잰다.")
    log("")
    from scipy.stats import spearmanr as _spearman
    per_mut, per_contact, per_total = Counter(), Counter(), Counter()
    for row in rows:
        key = row["heavy_entity"]
        per_mut[key] += int(row["mutated"])
        per_contact[key] += int(row["contact"])
        per_total[key] += 1
    keys = sorted(per_total)
    mutation_counts = np.array([per_mut[k] for k in keys], dtype=float)
    contact_counts = np.array([per_contact[k] for k in keys], dtype=float)
    rho = float(_spearman(mutation_counts, contact_counts).statistic)
    p_rho = float(_spearman(mutation_counts, contact_counts).pvalue)
    log(f"    항체 {len(keys)}개: 변이 수 vs 접촉 수 스피어만 = "
        f"{rho:+.3f}  (p = {p_rho:.4f})")
    if p_rho < 0.05 and abs(rho) > 0.1:
        log("    -> **교란이 실재한다.** 변이가 많은 항체가 계면도 다르다.")
        log("       (덧붙여 이것 자체가 하나의 결과다 — 아래에 적는다.)")
    else:
        log("    -> 상관이 약하다. 이 교란은 크지 않을 것으로 보인다.")
        log("       그래도 아래 잔차 검정을 함께 한다.")
    log("")
    log("    **항체별 변이율을 뺀 잔차**로 자리 수준 검정을 다시 한다.")
    log("    이러면 자리 효과와 항체 효과가 **동시에** 통제된다.")
    antibody_rate = {k: per_mut[k] / max(1, per_total[k]) for k in keys}
    residual = np.array([int(r["mutated"]) - antibody_rate[r["heavy_entity"]]
                         for r in rows], dtype=float)
    observed_residual, p_residual, n_residual = permutation_test(
        residual, contact, positions.astype(str), rng)
    log("")
    log(f"    자리 {n_residual}개, 잔차 기준 차이 = "
        f"{observed_residual * 100:+.3f}%p,  p = {p_residual:.4f}")
    log("")
    if not np.isnan(p_residual) and p_residual < 0.05 and observed_residual > 0:
        log("    -> **자리와 항체를 동시에 통제해도 남는다.**")
        log("       같은 자리에서, 전체 변이량이 같은 수준의 항체끼리 비교해도")
        log("       닿는 쪽이 더 많이 변이돼 있다.")
    elif not np.isnan(p_residual) and p_residual >= 0.05:
        log("    -> 항체 효과까지 빼면 유의하지 않다.")
        log("       [7-2] 의 결과는 **변이 많은 항체가 계면도 크다** 로 설명된다.")
    within_rows.append({"stratum": "항체 변이수 vs 접촉수 상관",
                        "n_contact": len(keys), "rate_contact": "",
                        "rate_other": "", "difference": round(rho, 4),
                        "p_value": round(p_rho, 5)})
    within_rows.append({"stratum": "순열검정 (자리 + 항체 잔차)",
                        "n_contact": "", "rate_contact": "", "rate_other": "",
                        "difference": (round(observed_residual, 5)
                                       if not np.isnan(observed_residual) else ""),
                        "p_value": (round(p_residual, 5)
                                    if not np.isnan(p_residual) else "")})

    within_rows.append({"stratum": "순열검정 (자리 수준)", "n_contact": "",
                        "rate_contact": "", "rate_other": "",
                        "difference": (round(observed_position, 5)
                                       if not np.isnan(observed_position) else ""),
                        "p_value": (round(p_position, 5)
                                    if not np.isnan(p_position) else "")})

    within_rows.append({"stratum": "순열검정 (항체×영역)", "n_contact": "",
                        "rate_contact": "", "rate_other": "",
                        "difference": round(observed, 5),
                        "p_value": round(p_value, 5)})
    within_rows.append({"stratum": "순열검정 (영역×노출도)", "n_contact": "",
                        "rate_contact": "", "rate_other": "",
                        "difference": round(observed_both, 5),
                        "p_value": round(p_both, 5)})
    with (RESULTS / "trackS_results_v18.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "stratum", "n_contact", "rate_contact", "rate_other",
            "difference", "p_value"])
        writer.writeheader()
        writer.writerows(within_rows)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)
    log("")
    log("  통제 단계별 **층화 추정값** (점추정값도 통제된 값이다 — 위 [고침] 참고)")
    log("")
    log(f"    통제 없이 (전역)      {(raw_contact - raw_other) * 100:+.2f}%p "
        f"({raw_contact / max(raw_other, 1e-9):.2f}배)")
    log(f"    항체 × 영역          {observed * 100:+.3f}%p  (p = {p_value:.4f})")
    log(f"    영역 × 노출도         {observed_both * 100:+.3f}%p  "
        f"(p = {p_both:.4f})")
    log(f"    자리 수준             {observed_position * 100:+.3f}%p  "
        f"(p = {p_position:.4f})")
    log(f"    ★ 자리 + 항체 잔차     {observed_residual * 100:+.3f}%p  "
        f"(p = {p_residual:.4f})   <- 가장 엄한 통제")
    log("")
    log(f"    (참고) 항체의 변이 수 vs 접촉 수 상관 = {rho:+.3f}, p = {p_rho:.4f}")
    log("")
    significant = ((p_value < 0.05) and (p_both < 0.05)
                   and (p_position < 0.05) and (p_residual < 0.05))
    if significant and min(observed, observed_both, observed_position,
                           observed_residual) > 0:
        # [고침] 처음에는 여기에 "부분적으로 조준된다는 증거다" 라고 썼다.
        # 바로 아래 한계란에 "조준·선택·역인과를 구별할 수 없다" 고 적어놓고
        # 판정문에서는 조준을 지지한다고 쓴 것이다 — 서로 모순이다.
        # 판정문은 데이터가 지지하는 범위만 말해야 한다.
        log("  -> **통제 후에도 접촉 자리에 변이가 더 많다.**")
        log(f"     원래 효과의 {observed_residual / max(raw_contact - raw_other, 1e-9) * 100:.0f}% 가")
        log("     자리와 항체를 동시에 통제한 뒤에도 남는다.")
        log("")
        log("     **말할 수 있는 것:** 성숙한 항체에서 변이와 접촉은")
        log("     자리 고유 성향이나 항체별 변이량으로 설명되지 않는 방식으로 함께 간다.")
        log("     **말할 수 없는 것:** 변이가 결합 부위를 '조준' 한다는 것.")
        log("     조준·선택·역인과 세 설명을 구별할 데이터가 없다 (아래 참고).")
    elif p_residual >= 0.05:
        log("  -> **통제하면 차이가 사라진다.**")
        log("     통제 없이 보인 쏠림은 전부 '접촉 자리가 CDR 에 있고")
        log("     CDR 에 변이가 많다' 로 설명된다.")
        log("     **접촉 자리 수준의 조준은 이 데이터에서 보이지 않는다** —")
        log("     교과서적 설명(무작위 변이 + 선택)과 일치한다.")
    else:
        log("  -> 두 통제의 결과가 엇갈린다. 단정할 수 없다. 숫자를 그대로 적는다.")

    log("")
    log("★ 이 분석이 구별할 수 없는 **세 가지 설명** (가장 중요한 한계)")
    log("  관측: 접촉 자리에 변이가 더 많다. 설명은 최소 세 가지다.")
    log("    (가) **조준**  — AID 가 그 자리를 더 자주 때린다")
    log("    (나) **선택**  — 그 자리 변이가 친화도를 올려 살아남았다")
    log("    (다) **역인과** — 변이가 일어나서 **비로소 닿게 됐다**")
    log("        (잔기가 커지거나 성질이 바뀌어 계면에 들어온 경우)")
    log("  우리가 보는 것은 **살아남은 항체 하나의 최종 상태**뿐이므로")
    log("  셋을 구별할 수 없다. (가)를 보려면 선택 전 레퍼토리(naive B 세포)가,")
    log("  (다)를 배제하려면 생식세포계열 항체의 구조가 필요한데 둘 다 없다.")
    log("  따라서 **'조준한다' 고 단정할 수 없다.** 말할 수 있는 것은")
    log("  '성숙한 항체에서 변이와 접촉이 자리 수준에서도 함께 간다' 까지다.")

    log("")
    log("그 밖의 한계")
    log("  - 생식세포계열 배정이 내가 만든 정렬이다 (15단계). 동점률 20.9%.")
    log("    배정이 틀리면 변이가 아닌 것을 변이로 센다.")
    log("  - 대립유전자를 유전자 단위로 합쳤다. 대립유전자 차이가 변이로 계산된다.")
    log("  - CDR3·FR4 를 제외했다 (V 유전자 밖). 친화도 성숙에서 CDR3 가")
    log("    중요하다고 알려져 있으므로 **가장 중요한 부분을 못 본다.**")
    log("  - PDB 복합체 구조만 쓴다. 결정화에 성공한 항체는 대개 성숙도가 높고")
    log("    치료용으로 설계된 것도 많다 (12단계에서 확인한 교란).")
    log("  - 접촉은 결정 구조 하나에서 측정한 것이다.")

    # ---------------------------------------------- 그림
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # 왼쪽: 영역별 변이율
    names = [r["region"] for r in region_rows]
    rates = [r["mutation_rate"] * 100 for r in region_rows]
    colors = ["#C44E52" if n.startswith("CDR") else "#4C72B0" for n in names]
    axes[0].bar(range(len(rates)), rates, color=colors)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("mutation rate (%)")
    axes[0].set_title("Validation: SHM concentrates in CDRs\n"
                      f"(CDR {cdr_rate * 100:.1f}% vs FR {fr_rate * 100:.1f}%)",
                      fontsize=10)
    # 오른쪽: 통제 단계별 차이
    stages = ["no control", "antibody x region", "region x exposure",
              "position level", "position + antibody"]
    differences = [(raw_contact - raw_other) * 100, observed * 100,
                   observed_both * 100, observed_position * 100,
                   observed_residual * 100]
    axes[1].bar(range(5), differences,
                color=["#999999", "#55A868", "#55A868", "#55A868", "#C44E52"])
    axes[1].axhline(0, color="#333", lw=1)
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels(stages, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("mutation rate: contact - non-contact (%p)")
    axes[1].set_title("Does the enrichment survive controls?\n"
                      f"strictest p = {p_residual:.4f}",
                      fontsize=10)
    fig.suptitle("Is somatic hypermutation aimed at contact residues?",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackS_fig1_v18.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackS_report_v18.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
