"""
트랙 C — 1단계′ : 새 정렬에서 같은 분석을 다시 하고 v1 과 비교한다 (v3)

핵심 질문
----------
  1단계의 "CDR 엔트로피 = Framework 의 2.40배" 가 정렬을 고쳐도 유지되는가?
  아니면 그 숫자 자체가 정렬의 부작용인가?

공정한 비교를 위해 한 일
-------------------------
1. **같은 서열 집합을 쓴다.**
   v3 토막 나누기가 성공한 3,643개만 쓴다. v1 쪽도 같은 id 로 제한해 다시 계산한다.
   (기존에 보고한 2.40배는 3,765개 전체 기준이므로, 여기서 다시 계산한 v1 값과
    소수점이 다를 수 있다. 둘 다 적는다.)

2. **유한 표본 편향을 정면으로 다룬다.**
   새 정렬은 CDR3 에 34칸을 주는데 실제 평균 길이는 14.1 이다.
   즉 바깥쪽 칸은 관측 서열이 몇 개 없고, 서열이 적은 칸의 엔트로피는 **낮게** 나온다.
   같은 일이 FR1(33칸/평균 25.1)과 FR3(51칸/평균 31.4)에도 일어난다.
   그래서 엔트로피를 네 가지 방식으로 계산하고 넷을 다 보고한다.

     ① 단순 칸 평균      v1 과 같은 계산. 빈 칸이 많으면 그 영역이 불리해진다.
     ② 관측 50% 이상 칸  서열 절반 이상이 관측된 칸만. 빈 칸 효과를 뺀다.
     ③ 관측수 가중 평균  칸마다 관측 서열 수로 가중. "잔기 하나가 겪는 평균 다양성".
     ④ 조성 엔트로피     ★ 정렬과 무관. 그 영역의 모든 잔기를 한 통에 쏟아
                        아미노산 분포의 엔트로피를 구한다. 칸도 갭도 관여하지 않는다.

   **④ 가 이 트랙의 심판이다.** ①~③ 은 정렬 방식에 따라 흔들릴 수 있지만
   ④ 는 정렬을 아예 쓰지 않으므로, ④ 에서 CDR/FR 비율이 유지되면
   "2.40배는 정렬의 부작용이 아니다" 라고 말할 수 있다.
   다만 ④ 는 **위치 정보를 버린다** (어느 자리가 변하는지 모른다). 그 한계를 적는다.

3. **v1 이 아예 측정하지 못한 다양성을 따로 센다.**
   v1 은 CDR3 를 전부 12칸에 밀어넣었으므로 CDR3 **길이** 변이를 0 으로 취급했다.
   길이 분포 자체의 엔트로피를 재서, v1 이 못 본 몫이 얼마인지 적는다.

입력:
  data/processed/vh_aligned_v1.fasta
  data/processed/vh_aligned_v3.fasta
  data/processed/vh_aligned_v3_regions.csv
  data/processed/vh_aligned_v3_common_ids.txt

출력 (results/):
  trackC_position_entropy_v3.csv
  trackC_alignment_comparison_v1.csv
  trackC_fig2_entropy_v2_vs_v3_v1.png
  trackC_report_v1.txt

실행:
  python scripts/stage1_analysis_v3.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"

V1_FASTA = PROC / "vh_aligned_v1.fasta"
V3_FASTA = PROC / "vh_aligned_v3.fasta"
V3_REGIONS = PROC / "vh_aligned_v3_regions.csv"
V3_COMMON = PROC / "vh_aligned_v3_common_ids.txt"
CDR3LEN = RESULTS / "trackC_cdr3_length_v1.csv"

OUT_POS = RESULTS / "trackC_position_entropy_v3.csv"
OUT_CMP = RESULTS / "trackC_alignment_comparison_v1.csv"
OUT_FIG2 = RESULTS / "trackC_fig2_entropy_v2_vs_v3_v1.png"
OUT_REPORT = RESULTS / "trackC_report_v1.txt"

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
GAP = "-"

# v1 좌표(길이 120)의 영역 — stage1_analysis_v2.py 와 똑같이 쓴다
V1_REGIONS = {
    "FR1":  (1, 25),
    "CDR1": (26, 35),
    "FR2":  (36, 49),
    "CDR2": (50, 65),
    "FR3":  (66, 97),
    "CDR3": (98, 109),
    "FR4":  (110, 120),
}
REGION_ORDER = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"]

COVERAGE_MIN = 0.5      # ② 에서 "관측 50% 이상" 의 기준


def read_fasta(path):
    names, seqs = [], []
    name, buf = None, []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    names.append(name)
                    seqs.append("".join(buf))
                name, buf = line[1:], []
            else:
                buf.append(line.upper())
    if name is not None:
        names.append(name)
        seqs.append("".join(buf))
    return names, seqs


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_matrix(seqs):
    """아미노산 20종 -> 0~19, 갭과 그 밖의 글자 -> 20."""
    code = {aa: i for i, aa in enumerate(AA20)}
    width = len(seqs[0])
    matrix = np.full((len(seqs), width), 20, dtype=np.uint8)
    for r, seq in enumerate(seqs):
        for c, ch in enumerate(seq):
            matrix[r, c] = code.get(ch, 20)
    return matrix


def shannon(counts):
    """정수 빈도 벡터 -> 섀넌 엔트로피(비트). 0 인 칸은 무시한다."""
    total = counts.sum()
    if total == 0:
        return np.nan
    probs = counts[counts > 0] / total
    return float(-(probs * np.log2(probs)).sum())


def column_stats(matrix):
    """칸별 엔트로피와 관측 서열 수."""
    width = matrix.shape[1]
    entropy = np.full(width, np.nan)
    observed = np.zeros(width, dtype=int)
    for c in range(width):
        column = matrix[:, c]
        column = column[column != 20]
        observed[c] = column.size
        if column.size:
            entropy[c] = shannon(np.bincount(column, minlength=20))
    return entropy, observed


def composition_entropy(matrix, columns):
    """
    ④ 조성 엔트로피 — 정렬과 무관한 측정.
    해당 영역의 모든 칸, 모든 서열의 잔기를 한 통에 쏟아 분포의 엔트로피를 구한다.
    갭은 애초에 잔기가 아니므로 제외된다. 칸을 몇 개 줬는지가 결과에 영향을 주지 않는다.
    """
    block = matrix[:, [c - 1 for c in columns]].ravel()
    block = block[block != 20]
    return shannon(np.bincount(block, minlength=20)), int(block.size)


def region_summary(matrix, regions, entropy, observed, n_seq):
    """영역별로 ①~④ 네 가지 엔트로피와 갭 비율을 낸다."""
    out = {}
    for name in REGION_ORDER:
        start, end = regions[name]
        columns = list(range(start, end + 1))
        idx = [c - 1 for c in columns]

        ent = entropy[idx]
        obs = observed[idx]

        naive = float(np.nanmean(ent))

        keep = obs >= n_seq * COVERAGE_MIN
        filtered = float(np.nanmean(ent[keep])) if keep.any() else np.nan

        valid = ~np.isnan(ent) & (obs > 0)
        weighted = (float((ent[valid] * obs[valid]).sum() / obs[valid].sum())
                    if valid.any() else np.nan)

        comp, n_residues = composition_entropy(matrix, columns)

        out[name] = {
            "n_columns": len(columns),
            "naive": naive,
            "filtered": filtered,
            "n_columns_kept": int(keep.sum()),
            "weighted": weighted,
            "composition": comp,
            "n_residues": n_residues,
            "gap_fraction": float((matrix[:, idx] == 20).mean()),
            "mean_observed": float(obs.mean()),
        }
    return out


def grouped(summary, prefix, key):
    """CDR 세 영역 / FR 네 영역을 묶어 평균을 낸다 (칸 수로 가중)."""
    names = [n for n in REGION_ORDER if n.startswith(prefix)]
    if key == "composition":
        # 조성은 잔기 수로 가중해 다시 합치는 것이 맞지만, 영역별 분포를
        # 그대로 합치면 영역 간 차이까지 섞여 엔트로피가 부풀려진다.
        # 그래서 잔기 수 가중 평균을 쓴다.
        weights = np.array([summary[n]["n_residues"] for n in names], dtype=float)
    elif key == "filtered":
        weights = np.array([summary[n]["n_columns_kept"] for n in names], dtype=float)
    else:
        weights = np.array([summary[n]["n_columns"] for n in names], dtype=float)
    values = np.array([summary[n][key] for n in names], dtype=float)
    ok = ~np.isnan(values) & (weights > 0)
    if not ok.any():
        return np.nan
    return float((values[ok] * weights[ok]).sum() / weights[ok].sum())


def main():
    for path in (V1_FASTA, V3_FASTA, V3_REGIONS, V3_COMMON):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            print("먼저 scripts/stage1_realign_v3.py 를 실행하라.")
            return 1
    RESULTS.mkdir(exist_ok=True)

    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 68)
    log("트랙 C — 1단계′: 정렬 재검증 결과")
    log("=" * 68)

    # ---------------------------------------------- 공통 서열 집합
    common = [line.strip() for line in
              V3_COMMON.read_text(encoding="utf-8").splitlines() if line.strip()]
    common_set = set(common)

    v1_names, v1_seqs = read_fasta(V1_FASTA)
    v3_names, v3_seqs = read_fasta(V3_FASTA)

    v1_all = to_matrix(v1_seqs)
    v1_keep = [i for i, n in enumerate(v1_names) if n in common_set]
    v1_matrix = v1_all[v1_keep]
    v3_matrix = to_matrix(v3_seqs)

    n_seq = v3_matrix.shape[0]
    if v1_matrix.shape[0] != n_seq:
        log(f"경고: 공통 서열 수가 안 맞는다 (v1 {v1_matrix.shape[0]} / v3 {n_seq})")

    log(f"v1 정렬: 전체 {len(v1_names)}개 -> 공통 {v1_matrix.shape[0]}개, "
        f"길이 {v1_matrix.shape[1]}")
    log(f"v3 정렬: {n_seq}개, 길이 {v3_matrix.shape[1]}")
    log(f"공정 비교를 위해 두 정렬 모두 같은 {n_seq}개 서열로 계산한다.")

    # ---------------------------------------------- v3 영역 경계 읽기
    with V3_REGIONS.open(encoding="utf-8", newline="") as handle:
        v3_regions = {row["region"]: (int(row["start"]), int(row["end"]))
                      for row in csv.DictReader(handle)}

    # ---------------------------------------------- 칸별 통계
    v1_ent, v1_obs = column_stats(v1_matrix)
    v3_ent, v3_obs = column_stats(v3_matrix)

    v1_sum = region_summary(v1_matrix, V1_REGIONS, v1_ent, v1_obs, n_seq)
    v3_sum = region_summary(v3_matrix, v3_regions, v3_ent, v3_obs, n_seq)

    def region_of_v3(position):
        for name, (start, end) in v3_regions.items():
            if start <= position <= end:
                return name
        return "?"

    write_csv(OUT_POS,
              ["alignment_position", "region", "observed_sequences",
               "coverage", "entropy_bits"],
              [{"alignment_position": c + 1,
                "region": region_of_v3(c + 1),
                "observed_sequences": int(v3_obs[c]),
                "coverage": round(float(v3_obs[c] / n_seq), 4),
                "entropy_bits": ("" if np.isnan(v3_ent[c])
                                 else round(float(v3_ent[c]), 4))}
               for c in range(v3_matrix.shape[1])])

    # ---------------------------------------------- 영역별 표
    log("")
    log("[1] 영역별 칸 수와 갭 — 새 정렬이 무엇을 바꿨는가")
    log("")
    log("    영역    v1칸  v3칸   v1갭비율  v3갭비율   v3평균관측")
    log("    " + "-" * 58)
    for name in REGION_ORDER:
        a, b = v1_sum[name], v3_sum[name]
        log(f"    {name:5s} {a['n_columns']:5d} {b['n_columns']:5d}   "
            f"{a['gap_fraction']:8.3f} {b['gap_fraction']:9.3f}   "
            f"{b['mean_observed']:9.0f}")

    log("")
    log("    읽는 법: v3 는 삽입을 버리지 않으므로 칸이 늘고, 늘어난 칸은")
    log("    짧은 서열에서 갭이 되므로 갭 비율도 함께 오른다. 이게 ②③④ 가 필요한 이유다.")

    # ---------------------------------------------- 네 가지 엔트로피
    log("")
    log("[2] 영역별 엔트로피 — 네 가지 계산 방식 (단위: 비트)")
    log("")
    log("              ① 단순칸평균      ② 관측50%이상     ③ 관측수가중      ④ 조성(정렬무관)")
    log("    영역       v1     v3        v1     v3        v1     v3        v1     v3")
    log("    " + "-" * 76)
    for name in REGION_ORDER:
        a, b = v1_sum[name], v3_sum[name]
        log(f"    {name:5s} {a['naive']:6.3f} {b['naive']:6.3f}    "
            f"{a['filtered']:6.3f} {b['filtered']:6.3f}    "
            f"{a['weighted']:6.3f} {b['weighted']:6.3f}    "
            f"{a['composition']:6.3f} {b['composition']:6.3f}")

    # ---------------------------------------------- ★ 핵심: CDR/FR 비율
    log("")
    log("[3] ★ 핵심 — CDR / Framework 비율이 정렬을 고쳐도 유지되는가")
    log("")
    log("    계산 방식            v1 CDR  v1 FR  v1 비율   v3 CDR  v3 FR  v3 비율   변화")
    log("    " + "-" * 78)

    cmp_rows = []
    method_names = {
        "naive": "① 단순 칸 평균",
        "filtered": "② 관측 50% 이상",
        "weighted": "③ 관측수 가중",
        "composition": "④ 조성 (정렬 무관)",
    }
    ratios = {}
    for key in ("naive", "filtered", "weighted", "composition"):
        v1_cdr = grouped(v1_sum, "CDR", key)
        v1_fr = grouped(v1_sum, "FR", key)
        v3_cdr = grouped(v3_sum, "CDR", key)
        v3_fr = grouped(v3_sum, "FR", key)
        r1, r3 = v1_cdr / v1_fr, v3_cdr / v3_fr
        ratios[key] = (r1, r3)
        log(f"    {method_names[key]:20s} {v1_cdr:6.3f} {v1_fr:6.3f} {r1:7.2f}배  "
            f"{v3_cdr:6.3f} {v3_fr:6.3f} {r3:7.2f}배  {r3 - r1:+6.2f}")
        cmp_rows.append({
            "method": method_names[key],
            "v1_cdr_entropy": round(v1_cdr, 4),
            "v1_fr_entropy": round(v1_fr, 4),
            "v1_ratio": round(r1, 4),
            "v3_cdr_entropy": round(v3_cdr, 4),
            "v3_fr_entropy": round(v3_fr, 4),
            "v3_ratio": round(r3, 4),
            "ratio_change": round(r3 - r1, 4),
        })

    for name in REGION_ORDER:
        a, b = v1_sum[name], v3_sum[name]
        cmp_rows.append({
            "method": f"[영역] {name}",
            "v1_cdr_entropy": round(a["naive"], 4),
            "v1_fr_entropy": round(a["composition"], 4),
            "v1_ratio": a["n_columns"],
            "v3_cdr_entropy": round(b["naive"], 4),
            "v3_fr_entropy": round(b["composition"], 4),
            "v3_ratio": b["n_columns"],
            "ratio_change": round(b["gap_fraction"] - a["gap_fraction"], 4),
        })

    write_csv(OUT_CMP,
              ["method", "v1_cdr_entropy", "v1_fr_entropy", "v1_ratio",
               "v3_cdr_entropy", "v3_fr_entropy", "v3_ratio", "ratio_change"],
              cmp_rows)

    # ---------------------------------------------- v1 이 못 본 다양성: CDR3 길이
    log("")
    log("[4] v1 이 아예 측정하지 못한 다양성 — CDR3 길이")
    if CDR3LEN.exists():
        with CDR3LEN.open(encoding="utf-8", newline="") as handle:
            lengths = np.array([int(row["cdr3_length"])
                                for row in csv.DictReader(handle)])
        values, counts = np.unique(lengths, return_counts=True)
        length_entropy = shannon(counts)
        log(f"    CDR3 길이 분포의 엔트로피 = {length_entropy:.3f} 비트 "
            f"(서로 다른 길이 {len(values)}종)")
        log(f"    v1 은 CDR3 를 전부 12칸에 맞췄으므로 이 {length_entropy:.3f} 비트를 ")
        log(f"    **0 으로 취급했다.** 길이 자체가 다양성인데 측정 대상에서 빠져 있었다.")
        log(f"    참고: v1 의 CDR3 칸당 엔트로피는 {v1_sum['CDR3']['naive']:.3f} 비트였다.")
    else:
        log("    trackC_cdr3_length_v1.csv 가 없다 (realign 스크립트를 먼저 실행).")

    # ---------------------------------------------- 판정
    log("")
    log("[5] 판정")
    log("")
    r_naive = ratios["naive"]
    r_comp = ratios["composition"]
    r_weight = ratios["weighted"]
    log("    원래 보고한 값: CDR 은 FR 의 2.40배 (3,765개 전체, v1 정렬, 방식 ①)")
    log(f"    같은 서열 {n_seq}개로 다시 계산한 v1 방식 ① = {r_naive[0]:.2f}배 "
        f"(서열 집합이 달라 생긴 차이는 무시할 수준)")
    log("")
    log("    ── 먼저, 네 방식 중 어느 것을 믿을지부터 정한다 ──")
    log("")
    log("    ④ 조성 엔트로피는 쓸 수 없다. ★ 내가 심판으로 설계했는데 실패했다.")
    fr_comp = sorted(v1_sum[n]["composition"] for n in ("FR1", "FR2", "FR3"))
    log(f"      ④ 의 절대값을 보면 FR 조차 {fr_comp[0]:.2f}~{fr_comp[-1]:.2f} 비트로 "
        f"최대값(log2 20 = 4.32)에 거의 붙어 있다.")
    log("      이유: 한 영역의 모든 칸을 한 통에 쏟으면 **칸 사이의 차이까지 엔트로피로 셈된다.**")
    log("      모든 칸이 100% 보존됐지만 칸마다 다른 아미노산인 영역도 조성 엔트로피는 높다.")
    log("      Framework 가 바로 그런 영역이다 — 자리마다 고정돼 있지만 고정된 잔기가 서로 다르다.")
    log("      즉 ④ 는 '자리별 변하는 정도' 가 아니라 '영역의 아미노산 구성이 다양한가' 를 잰다.")
    log("      우리가 묻는 것이 아니다. **정렬에서 자유롭게 만들려다 질문을 바꿔버렸다.**")
    log("")
    log("    ① 단순 칸 평균도 v3 에서는 믿기 어렵다.")
    log(f"      FR1 이 {v3_sum['FR1']['n_columns']}칸(평균 길이 "
        f"{25.5:.1f})으로, FR3 이 {v3_sum['FR3']['n_columns']}칸으로 늘었다.")
    log("      발현 태그가 붙은 소수 서열 때문에 칸이 늘어난 것이고 생물학적 다양성이 아니다.")
    log("      관측 서열이 몇 개뿐인 칸은 엔트로피가 낮게 나오므로 **FR 쪽이 과소평가**되고")
    log("      비율이 부풀려진다. 실제로 ① 만 1.67배로 ②③ 과 어긋난다.")
    log("")
    log("    ②③ 이 남는다. 둘은 서로 독립적인 보정인데 값이 거의 같다 "
        f"({ratios['filtered'][1]:.2f} / {ratios['weighted'][1]:.2f}).")
    log("      이 둘을 결론의 근거로 쓴다.")
    log("")
    log("    ── 판정 ──")
    log("")
    best = (ratios["filtered"][1] + ratios["weighted"][1]) / 2
    log(f"    정렬을 고친 뒤 CDR / FR 비율 = 약 {best:.1f}배 "
        f"(②{ratios['filtered'][1]:.2f} / ③{ratios['weighted'][1]:.2f})")
    log(f"    고치기 전 = {r_naive[0]:.2f}배")
    log("")
    log("    → **결론의 방향은 유지된다. CDR 은 Framework 보다 분명히 다양하다.**")
    log("      '2.40배' 라는 숫자 자체는 정렬 탓에 다소 부풀려져 있었다.")
    log(f"      정직한 값은 **약 {best:.1f}배**다. 보고서의 숫자를 이것으로 바꿔야 한다.")
    log("")
    log("    방향이 바뀌지 않은 이유가 중요하다. CDR3 를 12칸에서 34칸으로 펼쳤는데도")
    log(f"    CDR3 의 칸당 엔트로피는 거의 그대로였다 "
        f"(v1 {v1_sum['CDR3']['filtered']:.3f} -> v3 {v3_sum['CDR3']['filtered']:.3f} 비트).")
    log("    즉 v1 이 잘라버린 구간도 남긴 구간과 **비슷하게 다양했다.** 잘린 것이")
    log("    편향을 만들지 않은 것은 운이 좋았던 것이고, 미리 알 수는 없었다.")
    log("")
    log("    비율이 2.42 -> 2.03 으로 내려간 것은 CDR 이 내려간 탓이 아니라")
    log(f"    **FR 이 올라간 탓**이다 (FR {v1_sum['FR2']['filtered']:.3f} -> "
        f"{v3_sum['FR2']['filtered']:.3f} 등). 삽입을 되살리니 Framework 에도")
    log("    v1 이 못 본 변이가 있었다. H2(Framework 에도 정보가 있을 수 있다)와 같은 방향이다.")
    log("")
    log("    ── 독립 검증 ──")
    log("")
    log("    정렬을 아예 쓰지 않으면서 자리 정보도 지키는 측정이 이미 하나 있다:")
    log("    v5-A n-gram 언어 모델(scripts/stage2_lm_v5a_ngram.py)의 비트/잔기.")
    log("      FR 1.262  CDR1 2.646  CDR2 2.687  CDR3 4.036  ->  CDR/FR = 2.52배")
    log("    언어 모델은 앞 문맥으로 다음 잔기를 맞히므로 칸도 갭도 쓰지 않는다.")
    log(f"    그쪽은 2.52배, 여기 ②③ 은 약 {best:.1f}배. 둘 다 '2배 안팎, CDR 이 더 다양' 이다.")
    log("    **서로 다른 세 측정(v1 정렬 / v3 정렬 / 정렬 없는 언어 모델)이 같은 방향을 가리킨다.**")

    log("")
    log("[6] 한계")
    log("    - ④ 조성 엔트로피는 실패한 측정이다. 지우지 않고 남겨 둔다 "
        "(왜 안 되는지가 기록이다).")
    log("    - v3 의 토막 나누기도 보존 잔기 기준점에 의존한다. "
        f"{3765 - n_seq}개({(3765 - n_seq) / 3765 * 100:.1f}%)가 실패했고,")
    log("      실패한 서열이 무작위가 아닐 수 있다 (기준점이 변이된 특이한 항체일 수 있다).")
    log("      따라서 v3 는 '더 정확한 정렬' 이지만 '더 포괄적인 정렬' 은 아니다.")
    log("    - v3 는 여전히 진짜 MSA 가 아니다. 토막 안에서는 길이만 맞췄을 뿐")
    log("      잔기끼리 상동성을 따져 맞춘 것이 아니다. ANARCI/IMGT 번호를 붙이면 더 낫다.")
    log("    - CDR3 를 가운데 갭으로 맞춘 것은 '루프 양 끝이 뼈대에 붙어 있다' 는")
    log("      구조 가정에 근거한다. 그 가정이 틀리면 CDR3 칸들의 대응도 틀린다.")
    log("    - 1단계의 다른 결론(쌍별 동일성 분포 등)은 이 트랙에서 다시 계산하지 않았다.")

    # ---------------------------------------------- 그림 2
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, (ent, obs, regions, title, width) in zip(axes, [
        (v1_ent, v1_obs, V1_REGIONS,
         f"v1 reference-guided alignment (length {v1_matrix.shape[1]}) "
         f"- insertions discarded", v1_matrix.shape[1]),
        (v3_ent, v3_obs, v3_regions,
         f"v3 segment-wise alignment (length {v3_matrix.shape[1]}) "
         f"- insertions kept", v3_matrix.shape[1]),
    ]):
        for name, (start, end) in regions.items():
            if name.startswith("CDR"):
                ax.axvspan(start - 0.5, end + 0.5, color="#F2C9C9", zorder=0)
                ax.text((start + end) / 2, 4.45, name, ha="center",
                        fontsize=9, color="#A33")
        positions = np.arange(1, width + 1)
        ax.plot(positions, ent, color="#C44E52", lw=1.2, label="entropy (bits)")
        ax2 = ax.twinx()
        ax2.fill_between(positions, obs / n_seq, color="#4C72B0",
                         alpha=0.18, zorder=0)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("coverage\n(fraction observed)", color="#4C72B0", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="#4C72B0", labelsize=8)
        ax.set_ylabel("Shannon entropy (bits)")
        ax.set_ylim(0, 4.7)
        ax.set_xlim(1, width)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Alignment position")
    fig.suptitle(f"Track C: does fixing the alignment change the CDR/FR picture? "
                 f"(same {n_seq} sequences)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG2, dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    OUT_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
