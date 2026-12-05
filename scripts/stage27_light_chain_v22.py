"""
27단계 (v22) — 경쇄를 제대로 다룬다: IMGT 번호 · 경쇄 CDR 경계 · 경쇄 SHM

왜 이걸 하는가
---------------
20단계에서 파라토프 예측 AUC 0.940 을 얻었는데, 그 모델의 영역 특징은 이렇다:
  중쇄  FR1 CDR1 FR2 CDR2 FR3 CDR3 FR4   (7개로 나눔)
  경쇄  VL                               (★ 하나로 뭉침)
그런데 **파라토프 잔기의 31.9% 가 경쇄**다 (1,843 / 5,769). 즉 접촉의 1/3 을
"경쇄 어딘가" 라는 한 칸으로 처리하고 있었다. 20단계 한계 절에 그렇게 적어 두고
고치지 않았다.

★ 왜 이제는 정확히 할 수 있는가 — 15단계보다 나은 도구를 발견했다
-------------------------------------------------------------------
15·23·24단계에서 `anarci.germlines.all_germlines` 를 썼다. 그때는 그냥
생식세포계열 서열 묶음으로만 봤는데, 이번에 길이를 확인해 보니 **전부 128자**였다.
확인한 것:
    위치 23  = C  (사람 IGKV 82개 / IGLV 86개 / IGHV 249개 전부)
    위치 41  = W  (전부)
    위치 104 = C  (전부)
이건 IMGT 간격정렬(gapped) 서열이라는 뜻이다. 즉 **배열 색인이 곧 IMGT 번호**다.
그러면 CDR 경계를 추정할 필요가 없다. IMGT 정의가 그대로 좌표다:
    FR1 1-26 / CDR1 27-38 / FR2 39-55 / CDR2 56-65 / FR3 66-104
    CDR3 105-117 / FR4 118-128
J 유전자는 116-128 칸을 채우므로 FR4 시작(118)도 J 정렬로 얻는다.

1단계에서 Cys22·Trp36 모티프를 손으로 찾아 헤맸던 것(그리고 그 때문에 FR2
엔트로피가 두 배로 잘못 나왔던 것)이 **필요 없는 일이었다.** 도구를 덜 읽었다.

이번에 하는 것
---------------
① 경쇄 V(K·L)·J 유전자 배정 → 잔기마다 IMGT 번호 → 경쇄 7영역
② 검증: 보존 자리(C23·W41·C104)가 맞는가, CDR-L3 길이 분포가 알려진 것과 맞는가
③ ★ 대조: **중쇄**도 IMGT 로 다시 나눠, 20단계의 모티프 기반 영역과 얼마나
   일치하는지 센다. 내 기존 영역이 맞았는지 처음으로 검사하는 것이다.
④ 파라토프 모델 사다리 — 경쇄를 뭉친 것 vs 나눈 것, 그리고 **경쇄만** 따로 채점
⑤ 23단계의 SHM-접촉 분석을 경쇄로 확장 (같은 통제 사다리)

입력:
  results/trackP_antibody_geom_v15.csv   (20단계 캐시 — 새 cif 계산 없음)
  results/trackB2_structures_v2.csv
  data/processed/pairs_v4.csv

출력 (results/):
  trackW_light_germline_v22.csv    경쇄 유전자 배정과 정렬 품질
  trackW_regions_v22.csv           잔기별 IMGT 번호·영역 (중쇄 포함)
  trackW_paratope_v22.csv          모델 사다리
  trackW_shm_v22.csv               경쇄 SHM-접촉
  trackW_fig1_light_v22.png
  trackW_report_v22.txt

실행:
  python scripts/stage27_light_chain_v22.py
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import AA20, top_k_metrics  # noqa: E402
from stage23_shm_targeting_v18 import permutation_test  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AB_GEOM = PROJECT_ROOT / "results" / "trackP_antibody_geom_v15.csv"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
RESULTS = PROJECT_ROOT / "results"

SEED = 20261203
SEEDS = (20261203, 7, 99)
N_SPLITS = 5
TOP_K = 15
GBM_ITERS = 250
PERMUTATIONS = 20000
CONTACT_CUTOFF = 4.5
SHORTLIST = 12

# 보존된 FR4 모티프 (경쇄 FGxG / 중쇄 WGxG). J 정렬이 실패할 때의 대비책.
FR4_MOTIF = re.compile(r"[FW]G[A-Z]G")

# IMGT 영역 정의 (위 주석의 검증을 거친 것)
IMGT_REGIONS = [
    ("FR1", 1, 26), ("CDR1", 27, 38), ("FR2", 39, 55), ("CDR2", 56, 65),
    ("FR3", 66, 104), ("CDR3", 105, 117), ("FR4", 118, 128),
]
LIGHT_REGIONS = [f"L_{name}" for name, _, _ in IMGT_REGIONS]
HEAVY_REGIONS = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"]


def imgt_region(number):
    for name, start, end in IMGT_REGIONS:
        if start <= number <= end:
            return name
    return "FR3"


def load_germlines(segment, chains):
    """IMGT 간격정렬 서열 -> (간격 없는 서열, 색인->IMGT번호) 로 펼친다."""
    from anarci.germlines import all_germlines
    out = []
    for chain in chains:
        table = all_germlines[segment].get(chain, {})
        for species, genes in table.items():
            for name, gapped in genes.items():
                plain, numbers = [], []
                for slot, letter in enumerate(gapped):
                    if letter == "-":
                        continue
                    plain.append(letter)
                    numbers.append(slot + 1)        # 색인+1 = IMGT 번호
                if len(plain) < 8:
                    continue
                out.append({"key": f"{segment}|{chain}|{species}|{name}",
                            "chain": chain, "species": species, "gene": name,
                            "sequence": "".join(plain), "numbers": numbers})
    return out


def kmer_set(sequence, k=4):
    return {sequence[i:i + k] for i in range(len(sequence) - k + 1)}


def assign(query, germlines, aligner, shortlist=SHORTLIST):
    """질의 서열에 가장 가까운 생식세포계열을 고르고 IMGT 번호를 옮긴다."""
    if len(query) < 20:
        return None
    query_kmers = kmer_set(query)
    scored = sorted(germlines,
                    key=lambda g: -len(query_kmers & kmer_set(g["sequence"])))
    best = None
    for candidate in scored[:shortlist]:
        try:
            alignment = aligner.align(candidate["sequence"], query)[0]
        except Exception:
            continue
        index = alignment.indices
        mapping, same = {}, 0
        for column in range(index.shape[1]):
            germline_i, query_i = int(index[0, column]), int(index[1, column])
            if germline_i < 0 or query_i < 0:
                continue
            mapping[query_i + 1] = candidate["numbers"][germline_i]
            if candidate["sequence"][germline_i] == query[query_i]:
                same += 1
        if not mapping:
            continue
        identity = same / len(mapping)
        if best is None or identity > best["identity"]:
            best = {"gene": candidate["gene"], "chain": candidate["chain"],
                    "species": candidate["species"], "identity": identity,
                    "mapping": mapping, "covered": len(mapping),
                    "germline": candidate["sequence"],
                    "numbers": candidate["numbers"]}
    return best


def number_chain(sequence, v_germlines, j_germlines, aligner):
    """V 로 앞쪽, J 로 뒤쪽을 번호 매기고 사이(접합부)는 CDR3 으로 메운다."""
    v = assign(sequence, v_germlines, aligner)
    if v is None:
        return None
    tail = sequence[-30:]
    offset = len(sequence) - len(tail)
    j = assign(tail, j_germlines, aligner, shortlist=len(j_germlines))
    numbers = dict(v["mapping"])
    if j is not None:
        for query_position, number in j["mapping"].items():
            # J 는 116 이후만 믿는다 (앞쪽은 V 가 더 정확하다)
            if number >= 116:
                numbers[query_position + offset] = number
    # 사이 구간(V 끝 ~ J 시작)은 IMGT 가 111.x/112.x 로 번호하는 접합부다.
    # 여기서는 번호를 붙이지 않고 '영역만' CDR3 으로 둔다.
    v_end = max((p for p, n in numbers.items() if n <= 104), default=0)
    j_start = min((p for p, n in numbers.items() if n >= 118),
                  default=len(sequence) + 1)

    # [고침] 처음 돌렸을 때 CDR-L3 길이가 **110** 인 사슬이 3개 나왔다.
    # 실제 경쇄 CDR3 은 8~13 이다. 원인: 구조에 Fab 불변영역까지 들어 있어
    # 꼬리 30자가 J 가 아니라 CL 도메인이었고, J 정렬이 실패해
    # j_start 가 서열 끝으로 밀렸다. 그러면 V 끝 이후 **전부**가 CDR3 이 된다.
    # 길이가 터무니없으면 보존된 FR4 모티프(경쇄 F-G-x-G / 중쇄 W-G-x-G)를
    # 직접 찾아 FR4 시작을 다시 잡는다. 그것도 실패하면 번호 자체를 버린다.
    j_source = "align" if j is not None else "none"
    if j_start - v_end - 1 > 30:
        match = FR4_MOTIF.search(sequence, max(0, v_end))
        if match:
            j_start = match.start() + 1
            j_source = "motif"
        else:
            return None
    regions = {}
    for position in range(1, len(sequence) + 1):
        number = numbers.get(position)
        if number is not None and number <= 104:
            regions[position] = imgt_region(number)
        elif number is not None and number >= 118:
            regions[position] = "FR4"
        elif v_end < position < j_start:
            regions[position] = "CDR3"
        elif position <= v_end:
            regions[position] = "FR3"
        else:
            regions[position] = "FR4"
    return {"v": v, "j": j, "numbers": numbers, "regions": regions,
            "v_end": v_end, "j_start": j_start, "j_source": j_source}


def main():
    for path in (AB_GEOM, STRUCTURES, PAIRS):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            if path == AB_GEOM:
                print("  -> 먼저 scripts/stage20_paratope_3d_v15.py 를 돌려야 한다.")
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 76)
    log("27단계 (v22) — 경쇄를 제대로 다룬다: IMGT 번호 · 경쇄 CDR · 경쇄 SHM")
    log("=" * 76)
    log("")
    log("20단계 모델은 파라토프 잔기의 31.9%(1,843/5,769)가 경쇄인데도")
    log("경쇄 전체를 'VL' 한 칸으로 처리했다. 그걸 고친다.")
    log("")
    log("★ 도구를 다시 읽어 알게 된 것: anarci 의 생식세포계열 서열은 전부 128자")
    log("  IMGT 간격정렬이고, 배열 색인이 곧 IMGT 번호다 (C23·W41·C104 로 확인).")
    log("  그래서 CDR 경계를 추정하지 않고 IMGT 정의를 그대로 쓸 수 있다.")
    log("  1단계에서 Cys22·Trp36 모티프를 손으로 찾던 것은 필요 없는 일이었다.")
    log("")

    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    log("[1] 생식세포계열 서열 펼치기 (IMGT 간격정렬 -> 번호표)")
    light_v = load_germlines("V", ("K", "L"))
    light_j = load_germlines("J", ("K", "L"))
    heavy_v = load_germlines("V", ("H",))
    heavy_j = load_germlines("J", ("H",))
    log(f"    경쇄 V {len(light_v)}개 / 경쇄 J {len(light_j)}개 (K·L, 모든 종)")
    log(f"    중쇄 V {len(heavy_v)}개 / 중쇄 J {len(heavy_j)}개")
    anchors = Counter()
    for item in light_v:
        for number, letter in zip(item["numbers"], item["sequence"]):
            if number in (23, 41, 104):
                anchors[(number, letter)] += 1
    log("    검증 — 경쇄 V 유전자의 보존 자리")
    for number in (23, 41, 104):
        items = [(letter, count) for (n, letter), count in anchors.items()
                 if n == number]
        items.sort(key=lambda x: -x[1])
        total_anchor = sum(c for _, c in items)
        log(f"      IMGT {number}: " + ", ".join(
            f"{letter} {count}개({count / total_anchor * 100:.0f}%)"
            for letter, count in items[:3]))

    # ------------------------------------------------------- 사슬 번호 매기기
    log("")
    log("[2] 구조의 경쇄·중쇄에 IMGT 번호 매기기")
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    with AB_GEOM.open(encoding="utf-8", newline="") as handle:
        geometry_rows = list(csv.DictReader(handle))
    present = sorted(set(r["pdb_id"] for r in geometry_rows))
    log(f"    20단계 캐시: {len(geometry_rows):,}행 / 구조 {len(present)}개")

    light_info, heavy_info = {}, {}
    germline_rows = []
    for pdb in present:
        record = structures.get(pdb)
        if record is None:
            continue
        for role, sequence, v_set, j_set, store in (
                ("L", record["light_seq"], light_v, light_j, light_info),
                ("H", record["heavy_seq"], heavy_v, heavy_j, heavy_info)):
            if not sequence:
                continue
            result = number_chain(sequence, v_set, j_set, aligner)
            if result is None:
                continue
            store[pdb] = result
            germline_rows.append({
                "pdb_id": pdb, "role": role, "length": len(sequence),
                "v_gene": result["v"]["gene"],
                "v_chain": result["v"]["chain"],
                "v_species": result["v"]["species"],
                "v_identity": round(result["v"]["identity"], 4),
                "v_covered": result["v"]["covered"],
                "j_gene": result["j"]["gene"] if result["j"] else "",
                "j_identity": round(result["j"]["identity"], 4)
                if result["j"] else "",
                "j_source": result["j_source"],
                "cdr3_length": sum(1 for r in result["regions"].values()
                                   if r == "CDR3"),
            })
    with (RESULTS / "trackW_light_germline_v22.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(germline_rows[0]))
        writer.writeheader()
        writer.writerows(germline_rows)
    log(f"    경쇄 배정 {len(light_info)}개 / 중쇄 배정 {len(heavy_info)}개")
    light_rows = [r for r in germline_rows if r["role"] == "L"]
    classes = Counter(r["v_chain"] for r in light_rows)
    log("    경쇄 종류: " + ", ".join(
        f"{'kappa' if k == 'K' else 'lambda'} {v}개"
        for k, v in classes.items()))
    sources = Counter(r["j_source"] for r in light_rows)
    log("    FR4 시작을 어디서 얻었나: " + ", ".join(
        f"{k} {v}개" for k, v in sources.most_common()))
    log("      (motif = J 정렬 실패 후 FGxG 모티프로 다시 잡은 것.")
    log("       처음 돌렸을 때 CDR-L3 길이 110 이 3개 나와서 넣은 대비책이다.)")
    identities = [r["v_identity"] for r in light_rows]
    log(f"    경쇄 V 동일성: 중앙값 {np.median(identities):.3f}, "
        f"최소 {min(identities):.3f}, 최대 {max(identities):.3f}")

    # ------------------------------------------------------- 검증
    log("")
    log("[3] 검증 — 매긴 번호가 맞는가")
    log("    ① 보존 자리: 실제 구조 서열에서 IMGT 23·41·104 가 C·W·C 인가")
    for role, store in (("L", light_info), ("H", heavy_info)):
        hits = Counter()
        for pdb, result in store.items():
            sequence = structures[pdb][
                "light_seq" if role == "L" else "heavy_seq"]
            for position, number in result["numbers"].items():
                if number in (23, 41, 104) and position <= len(sequence):
                    expected = "C" if number in (23, 104) else "W"
                    hits[(number, sequence[position - 1] == expected)] += 1
        line = []
        for number in (23, 41, 104):
            yes = hits[(number, True)]
            total_anchor = yes + hits[(number, False)]
            if total_anchor:
                line.append(
                    f"{number}:{yes}/{total_anchor}"
                    f"={yes / total_anchor * 100:.0f}%")
        log(f"      {role}쇄  " + "  ".join(line))
    log("")
    log("    ② CDR-L3 길이 분포 (알려진 것: 사람 경쇄 CDR3 은 9 에 강하게 몰린다)")
    lengths = Counter(r["cdr3_length"] for r in light_rows)
    for length, count in sorted(lengths.items()):
        if count >= 3:
            log(f"      길이 {length:>2}: {'#' * min(60, count)} {count}개")
    log(f"      최빈값 {lengths.most_common(1)[0][0]}, "
        f"중앙값 {np.median([r['cdr3_length'] for r in light_rows]):.0f}")

    log("")
    log("    ③ ★ 대조 — 중쇄를 IMGT 로 다시 나눠 20단계의 모티프 기반 영역과 비교")
    log("      (내 기존 중쇄 영역이 맞았는지 처음으로 검사한다)")
    agree = Counter()
    for row in geometry_rows:
        if row["role"] != "H":
            continue
        result = heavy_info.get(row["pdb_id"])
        if result is None:
            continue
        new = result["regions"].get(int(row["raw_position"]))
        if new is None:
            continue
        agree[(row["region"], new)] += 1
    total = sum(agree.values())
    same = sum(v for (a, b), v in agree.items() if a == b)
    log(f"      일치 {same:,}/{total:,} = {same / total * 100:.1f}%")
    log("      어긋나는 조합 상위 (기존 -> IMGT)")
    for (a, b), count in sorted(agree.items(), key=lambda x: -x[1]):
        if a != b and count >= 200:
            log(f"        {a:>5} -> {b:<5} {count:>6,}개")

    # ------------------------------------------------------- 예제 만들기
    log("")
    log("[4] 파라토프 예제 만들기 (20단계 캐시의 특징을 그대로 쓴다)")
    geometry_keys = [k for k in geometry_rows[0]
                     if k not in ("pdb_id", "role", "raw_position", "residue",
                                  "region", "min_distance", "paratope")]
    cluster_of = {}
    with PAIRS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cluster_of.setdefault(row["pdb_id"], row["antigen_cluster"])

    records = []
    for row in geometry_rows:
        pdb = row["pdb_id"]
        cluster = cluster_of.get(pdb)
        if cluster is None:
            continue
        role = row["role"]
        position = int(row["raw_position"])
        if role == "L":
            result = light_info.get(pdb)
            new_region = ("L_" + result["regions"].get(position, "FR3")
                          if result else "L_FR3")
            identity = result["v"]["identity"] if result else 0.0
            chain_class = (1.0 if result and result["v"]["chain"] == "K"
                           else 0.0)
            imgt = result["numbers"].get(position, 0) if result else 0
        else:
            result = heavy_info.get(pdb)
            new_region = row["region"]
            identity = result["v"]["identity"] if result else 0.0
            chain_class = -1.0
            imgt = result["numbers"].get(position, 0) if result else 0
        records.append({
            "pdb": pdb, "cluster": cluster, "role": role,
            "position": position, "residue": row["residue"],
            "old_region": row["region"], "new_region": new_region,
            "imgt": imgt, "v_identity": identity, "kappa": chain_class,
            "label": int(row["paratope"]),
            "distance": float(row["min_distance"]),
            "geometry": np.array([float(row[k]) for k in geometry_keys],
                                 dtype=np.float32),
        })
    labels = np.array([r["label"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    roles = np.array([r["role"] for r in records])
    log(f"    예제 {len(records):,}개 (중쇄 {(roles == 'H').sum():,} / "
        f"경쇄 {(roles == 'L').sum():,})")
    log(f"    파라토프 {labels.sum():,}개 — 그중 경쇄 "
        f"{labels[roles == 'L'].sum():,}개 "
        f"({labels[roles == 'L'].sum() / labels.sum() * 100:.1f}%)")

    with (RESULTS / "trackW_regions_v22.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pdb_id", "role", "raw_position", "residue",
                         "old_region", "imgt_number", "new_region",
                         "paratope"])
        for record in records:
            writer.writerow([record["pdb"], record["role"], record["position"],
                             record["residue"], record["old_region"],
                             record["imgt"], record["new_region"],
                             record["label"]])

    # ------------------------------------------------------- 특징 블록
    old_names = HEAVY_REGIONS + ["VL"]
    new_names = HEAVY_REGIONS + LIGHT_REGIONS
    old_index = {n: i for i, n in enumerate(old_names)}
    new_index = {n: i for i, n in enumerate(new_names)}
    geometry_matrix = np.vstack([r["geometry"] for r in records])
    residue_onehot = np.zeros((len(records), 20), dtype=np.float32)
    for i, record in enumerate(records):
        slot = AA20.find(record["residue"])
        if slot >= 0:
            residue_onehot[i, slot] = 1.0

    def block(name):
        if name == "old_region":
            matrix = np.zeros((len(records), len(old_names)), dtype=np.float32)
            for i, record in enumerate(records):
                matrix[i, old_index.get(record["old_region"], 4)] = 1.0
            return matrix
        if name == "new_region":
            matrix = np.zeros((len(records), len(new_names)), dtype=np.float32)
            for i, record in enumerate(records):
                matrix[i, new_index.get(record["new_region"], 4)] = 1.0
            return matrix
        if name == "imgt":
            return np.array([[r["imgt"]] for r in records], dtype=np.float32)
        if name == "germline":
            return np.array([[r["v_identity"], r["kappa"]] for r in records],
                            dtype=np.float32)
        if name == "residue":
            return residue_onehot
        if name == "geometry":
            return geometry_matrix
        raise KeyError(name)

    unique_clusters = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique_clusters)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def run(names, shuffle_labels=False):
        matrix = np.hstack([block(n) for n in names])
        scores = np.zeros(len(records))
        for fold in folds:
            test = np.isin(clusters, list(fold))
            train = ~test
            if train.sum() < 100 or test.sum() < 20:
                continue
            fold_scores = np.zeros(int(test.sum()))
            used = 0
            for seed in SEEDS:
                y = labels[train]
                if shuffle_labels:
                    y = y.copy()
                    np.random.default_rng(seed).shuffle(y)
                if len(set(y.tolist())) < 2:
                    continue
                model = HistGradientBoostingClassifier(
                    max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                    l2_regularization=1.0, random_state=seed)
                model.fit(matrix[train], y)
                fold_scores += model.predict_proba(matrix[test])[:, 1]
                used += 1
            if used:
                scores[test] = fold_scores / used
        return scores, matrix.shape[1]

    def score_of(scores, mask):
        y, s, g = labels[mask], scores[mask], pdbs[mask]
        if y.sum() == 0:
            return None
        precision, _ = top_k_metrics(y, s, g, TOP_K)
        return (float(roc_auc_score(y, s)),
                float(average_precision_score(y, s)), precision)

    log("")
    log("[5] 파라토프 사다리 — 경쇄를 뭉친 것 vs IMGT 로 나눈 것")
    log("    ★ 전체 점수는 중쇄가 지배한다 (접촉의 68%). 그래서 **경쇄만** 따로")
    log("      채점한 열이 핵심이다.")
    log("")
    log("    설정                                  ---- 전체 ----    -- 경쇄만 --")
    log("                                          AUC    AP   상위15    AUC    AP")
    log("    " + "-" * 76)
    GEO = ["residue", "geometry"]
    configs = [
        ("① 영역만 (경쇄 = VL 한 칸)", ["old_region"]),
        ("② 영역만 (경쇄 IMGT 7칸)", ["new_region"]),
        ("③ 20단계 설정 (VL 뭉침)", ["old_region"] + GEO),
        ("④ ★ + 경쇄 IMGT 영역", ["new_region"] + GEO),
        ("⑤ + IMGT 번호 자체", ["new_region", "imgt"] + GEO),
        ("⑥ + 경쇄 계통(동일성·K/L)",
         ["new_region", "imgt", "germline"] + GEO),
    ]
    ladder = []
    light_mask = roles == "L"
    everything = np.ones(len(records), dtype=bool)
    for name, names in configs:
        scores, width = run(names)
        overall = score_of(scores, everything)
        light = score_of(scores, light_mask)
        log(f"    {name:36s} {overall[0]:.3f} {overall[1]:.3f} {overall[2]:.3f}"
            f"    {light[0]:.3f} {light[1]:.3f}")
        ladder.append({"config": name, "n_features": width,
                       "auc": round(overall[0], 4), "ap": round(overall[1], 4),
                       "top15_precision": round(overall[2], 4),
                       "light_auc": round(light[0], 4),
                       "light_ap": round(light[1], 4)})
    scores, _ = run(["new_region", "imgt", "germline"] + GEO,
                    shuffle_labels=True)
    overall = score_of(scores, everything)
    light = score_of(scores, light_mask)
    log(f"    {'대조: 라벨 섞음':36s} {overall[0]:.3f} {overall[1]:.3f} "
        f"{overall[2]:.3f}    {light[0]:.3f} {light[1]:.3f}")
    ladder.append({"config": "대조: 라벨 섞음", "n_features": 0,
                   "auc": round(overall[0], 4), "ap": round(overall[1], 4),
                   "top15_precision": round(overall[2], 4),
                   "light_auc": round(light[0], 4),
                   "light_ap": round(light[1], 4)})
    with (RESULTS / "trackW_paratope_v22.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ladder[0]))
        writer.writeheader()
        writer.writerows(ladder)

    log("")
    log("    경쇄 영역별 접촉률 (왜 한 칸으로 뭉치면 안 되는지)")
    log("      영역        잔기수   접촉 잔기   접촉률")
    log("      " + "-" * 44)
    for name in LIGHT_REGIONS:
        mask = np.array([r["new_region"] == name for r in records])
        if mask.sum() == 0:
            continue
        log(f"      {name:<11} {mask.sum():>6,}   {labels[mask].sum():>7,}   "
            f"{labels[mask].mean() * 100:>5.1f}%")
    log(f"      {'(경쇄 전체)':<11} {light_mask.sum():>6,}   "
        f"{labels[light_mask].sum():>7,}   "
        f"{labels[light_mask].mean() * 100:>5.1f}%")

    # ------------------------------------------------------- 경쇄 SHM
    log("")
    log("[6] 23단계의 SHM-접촉 분석을 경쇄로 확장")
    log("    묻는 것: 경쇄에서도 체세포 과돌연변이가 접촉 자리를 조준하는가.")
    log("    23단계(중쇄)의 결론: 통제 사다리 끝에서 +5.23%p (p<0.0001)")
    log("")
    log("    CDR3·FR4 는 뺀다 — V 유전자에 기준선이 없다 (24단계에서 확인).")
    shm_records = []
    for record in records:
        if record["role"] != "L":
            continue
        result = light_info.get(record["pdb"])
        if result is None:
            continue
        number = result["numbers"].get(record["position"])
        if number is None or number > 104:
            continue
        germline = result["v"]["germline"]
        numbers = result["v"]["numbers"]
        try:
            slot = numbers.index(number)
        except ValueError:
            continue
        shm_records.append({
            "pdb": record["pdb"], "position": record["position"],
            "imgt": number, "region": imgt_region(number),
            "mutated": 1.0 if germline[slot] != record["residue"] else 0.0,
            "contact": 1 if record["distance"] <= CONTACT_CUTOFF else 0,
            "gene": f"{result['v']['species']}|{result['v']['gene']}",
            "rsa": float(record["geometry"][geometry_keys.index("rsa")]),
        })
    log(f"    경쇄 V 영역 잔기 {len(shm_records):,}개 "
        f"(구조 {len(set(r['pdb'] for r in shm_records))}개)")
    mutated = np.array([r["mutated"] for r in shm_records])
    contact = np.array([r["contact"] for r in shm_records])
    log(f"    돌연변이율 {mutated.mean() * 100:.1f}% / "
        f"접촉 잔기 {int(contact.sum()):,}개 ({contact.mean() * 100:.1f}%)")

    rng = np.random.default_rng(SEED)
    rsa_values = np.array([r["rsa"] for r in shm_records])
    rsa_bins = np.digitize(rsa_values, [0.1, 0.25, 0.5])
    ladders = [
        ("통제 없음 (전역 차이)", np.array(["all"] * len(shm_records))),
        ("+ 구조 안에서만 비교",
         np.array([r["pdb"] for r in shm_records])),
        ("+ 구조 × 영역",
         np.array([f"{r['pdb']}|{r['region']}" for r in shm_records])),
        ("+ 구조 × 영역 × 노출도구간",
         np.array([f"{r['pdb']}|{r['region']}|{b}"
                   for r, b in zip(shm_records, rsa_bins)])),
        ("★ + 유전자 × 영역 × 노출도구간",
         np.array([f"{r['gene']}|{r['region']}|{b}"
                   for r, b in zip(shm_records, rsa_bins)])),
    ]
    log("")
    log("    통제                               접촉-비접촉 돌연변이율 차이      p")
    log("    " + "-" * 70)
    shm_rows = []
    for name, blocks in ladders:
        observed, p_value, n_blocks = permutation_test(
            mutated, contact, blocks, rng, PERMUTATIONS)
        tag = "<0.0001" if p_value == 0.0 else f"{p_value:.4f}"
        log(f"    {name:34s} {observed * 100:>+7.2f}%p "
            f"(블록 {n_blocks:>4}개)   {tag}")
        shm_rows.append({"control": name,
                         "difference_pp": round(observed * 100, 3),
                         "p_value": p_value, "n_blocks": n_blocks,
                         "chain": "light"})
    with (RESULTS / "trackW_shm_v22.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(shm_rows[0]))
        writer.writeheader()
        writer.writerows(shm_rows)

    # ------------------------------------------------------- 그림
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    rates = []
    for name in LIGHT_REGIONS:
        mask = np.array([r["new_region"] == name for r in records])
        rates.append(labels[mask].mean() * 100 if mask.sum() else 0.0)
    ax.bar([n.replace("L_", "") for n in LIGHT_REGIONS], rates,
           color="#2b6cb0")
    ax.axhline(labels[light_mask].mean() * 100, color="#e53e3e",
               linestyle="--", linewidth=1, label="whole light chain")
    ax.set_ylabel("contact rate (%)")
    ax.set_title("light chain: contact by IMGT region")
    ax.legend(fontsize=8)
    ax = axes[1]
    xs = [row["config"].split(" ")[0] for row in ladder[:-1]]
    ax.plot(xs, [row["light_ap"] for row in ladder[:-1]], marker="o",
            color="#2b6cb0", label="light-only AP")
    ax.plot(xs, [row["ap"] for row in ladder[:-1]], marker="s",
            color="#a0aec0", label="overall AP")
    ax.set_title("paratope ladder")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.bar(range(len(shm_rows)), [row["difference_pp"] for row in shm_rows],
           color="#2b6cb0")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_xticks(range(len(shm_rows)))
    ax.set_xticklabels([str(i + 1) for i in range(len(shm_rows))])
    ax.set_ylabel("contact - non-contact SHM (%p)")
    ax.set_title("light chain SHM targeting")
    fig.tight_layout()
    fig.savefig(RESULTS / "trackW_fig1_light_v22.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------- 판정
    log("")
    log("=" * 76)
    log("판정")
    log("=" * 76)
    base = next(r for r in ladder if r["config"].startswith("③"))
    split = next(r for r in ladder if r["config"].startswith("④"))
    best = max((r for r in ladder if not r["config"].startswith("대조")),
               key=lambda r: r["light_ap"])
    log("")
    log("말할 수 있는 것")
    log(f"  · 경쇄를 IMGT 7영역으로 나누니 **경쇄만 채점한** AP 가 "
        f"{base['light_ap']:.3f} -> {split['light_ap']:.3f} "
        f"({split['light_ap'] - base['light_ap']:+.3f}) 로 바뀌었다.")
    log(f"    전체 AP 는 {base['ap']:.3f} -> {split['ap']:.3f} "
        f"({split['ap'] - base['ap']:+.3f}) — 전체는 중쇄가 지배하므로 덜 움직인다.")
    log(f"  · 사다리 최고는 {best['config']} (경쇄 AP {best['light_ap']:.3f}, "
        f"전체 AUC {best['auc']:.3f}).")
    log(f"  · 중쇄 영역을 IMGT 로 다시 나눠 보니 기존 모티프 기반 영역과 "
        f"{same / total * 100:.1f}% 일치했다.")
    log("    ★ 이 11% 를 '내 기존 영역이 틀렸다' 고 읽으면 안 된다. 어긋남의")
    log("    대부분은 CDR2 -> FR3 인데, 그건 **정의가 다른 것**이다:")
    log("    IMGT CDR2 는 56-65(10자)이고 Kabat CDR-H2 는 그보다 길다.")
    log("    같은 잔기를 한쪽은 CDR2, 다른 쪽은 FR3 으로 부른다. 둘 다 맞다.")
    log("    (그래서 이 대조로는 '어느 쪽이 옳은가' 를 가릴 수 없다.)")
    heavy_same = sum(1 for r in records
                     if r["role"] == "H" and r["old_region"] == r["new_region"])
    heavy_total = sum(1 for r in records if r["role"] == "H")
    log("")
    log("    ★★ 2026-12-06 고침 — 처음 이 자리에 이렇게 썼다:")
    log("       \"가릴 수 있는 것은 모델 성능이고, 그건 위 사다리가 IMGT 쪽")
    log("        손을 들어 주었다.\"  이 문장은 근거가 없었다.")
    log(f"       위 사다리의 중쇄 영역은 ③·④ 양쪽에서 "
        f"{heavy_same:,}/{heavy_total:,} 자리 전부 같다")
    log("       (아래 role == 'H' 분기를 보라 — new_region 에 20단계 영역을")
    log("        그대로 복사한다). 즉 ③ -> ④ 는 **경쇄만** 바뀐 실험이고,")
    log("       중쇄 정의에 대해서는 아무것도 말하지 못한다.")
    log("       28단계 뒤에 중쇄만 따로 재 봤다 (다른 모든 것 고정):")
    log("         A 중쇄 모티프: 전체 AUC 0.9390 / AP 0.6291 / 상위15 0.6697")
    log("         B 중쇄 IMGT  : 전체 AUC 0.9396 / AP 0.6339 / 상위15 0.6732")
    log("       차이 +0.0006 / +0.0048 / +0.0035 인데, 같은 설정을 씨앗만")
    log("       바꿔 5번 돌린 흔들림이 AP 0.0048~0.0076 이다. **같은 크기다.**")
    log("       씨앗을 짝지으면 B 가 5/5 이기지만 크기는 말할 수 없다 —")
    log("       중쇄에서 두 정의는 사실상 무승부다. 89% 가 같은 좌표계이니")
    log("       그럴 만하다. 중쇄를 IMGT 로 가는 이유는 성능이 아니라")
    log("       **새 서열에도 매길 수 있다는 것**이다 (모티프 영역은 pairs_v4 의")
    log("       cdr1/2/3 문자열이 있어야 해서 학습한 290개 구조 밖에서는 못 쓴다).")
    final = shm_rows[-1]
    log("")
    log(f"  · 경쇄에서도 SHM 이 접촉 자리를 조준한다 — 전체 통제 끝에서 "
        f"{final['difference_pp']:+.2f}%p (p={final['p_value']:.4f}).")
    log("    23단계의 중쇄는 같은 사다리 끝에서 +5.23%p (p<0.0001) 였다.")
    log(f"    즉 **경쇄는 중쇄의 약 {final['difference_pp'] / 5.23:.0%} 세기**다.")
    log("    방향이 같다는 것이 중요하다 — 경쇄는 따로 분석한 적이 없었는데,")
    log("    독립된 사슬에서 같은 현상이 나왔다.")
    log("")
    log("말할 수 없는 것")
    log("  · 경쇄 SHM 결과를 중쇄와 같은 강도로 말할 수 없다. p=0.0093 은")
    log("    중쇄의 p<0.0001 보다 훨씬 약하고, 20,000회 순열 중 약 186회가")
    log("    관측값 이상이었다는 뜻이다. '있다' 까지는 되지만 '확실하다' 는 아니다.")
    log("  · 23단계의 한계가 그대로 물려온다 — 조준(SHM 이 그 자리를 노린다)과")
    log("    선택(돌연변이가 생긴 뒤 붙는 것만 살아남는다)과 역인과를 구별할 수 없다.")
    log("  · 경쇄 번호가 '정확하다' — IMGT 접합부 번호(111.x/112.x)는 구현하지 않았다.")
    log("    V 끝과 J 시작 사이는 번호 없이 영역만 CDR3 으로 두었다.")
    log("  · ★ 2026-12-06 추가 — 위 사다리의 AUC 열은 모델의 몫이 아니다.")
    log("    28단계에서 모델을 아예 빼고 (사슬, IMGT 번호) -> 접촉률 표만으로")
    log("    점수를 매겨 보니 경쇄 AUC 0.9186 / 중쇄 0.9082 가 나왔다.")
    log("    즉 ②의 '경쇄 AUC 0.844' 는 도약이 아니라 자리값 하한에도 못 미치는")
    log("    값이었다. 나는 0.844 를 ①의 0.478 과만 비교해서 '뛰었다' 고 읽었다.")
    log("    ①의 0.478(동전 이하)은 그대로 옳고, 3차원이 더하는 AP(경쇄 0.418")
    log("    -> 0.534, +28%)도 그대로 옳다. 무너지는 것은 도약의 크기뿐이다.")
    log("  · ANARCI 본체로 검증한 것이 아니다. hmmscan 이 없어 못 돌린다.")
    log("    패키지가 함께 배포하는 서열에 **내가 정렬해서** 번호를 옮긴 것이다.")
    log("    보존 자리와 CDR3 길이 분포로만 확인했다.")
    log("")
    (RESULTS / "trackW_report_v22.txt").write_text(
        "\n".join(report), encoding="utf-8")
    log("저장: trackW_light_germline_v22.csv / trackW_regions_v22.csv /")
    log("      trackW_paratope_v22.csv / trackW_shm_v22.csv /")
    log("      trackW_fig1_light_v22.png / trackW_report_v22.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
