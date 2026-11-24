"""
1단계 분석 (v2) — 정렬된 VH 서열의 조성·보존도·다양성·유사도를 계산한다.

노트북(notebooks/GrandQuest_Stage1_Antibody_Sequence_Analysis.ipynb)과 같은 분석이지만
Colab 업로드 셀 대신 로컬 파일을 읽는다. 서열이 3,765개라 쌍별 유사도는
파이썬 이중 루프로는 너무 느려서(약 1,400만 쌍) numpy 행렬 연산으로 바꿨다.

탐구 질문:
  항체 아미노산 서열에는 위치별 보존성·다양성 같은 규칙성이 존재하는가?

가설:
  항체의 모든 위치가 같은 방식으로 변하지는 않을 것이다.
  항원과 직접 닿는 CDR 영역은 다양성이 높고, 구조를 유지하는 Framework 영역은
  보존도가 높을 것이다.

측정할 값:
  - 위치별 보존도 = 그 위치에서 가장 흔한 아미노산의 비율
  - 위치별 섀넌 엔트로피 H_i = -Σ p log2(p)   (갭은 제외)
  - 쌍별 서열 동일성 = 둘 다 갭이 아닌 위치 중 일치하는 비율

입력:
  data/processed/vh_aligned_v1.fasta
  data/processed/vh_metadata_v1.csv

출력 (results/):
  position_conservation_entropy_v2.csv
  amino_acid_composition_v2.csv
  sequence_summary_v2.csv
  identity_distribution_v2.csv
  region_comparison_v2.csv
  fig1_composition_v2.png
  fig2_position_entropy_v2.png
  fig3_identity_hist_v2.png
  fig4_identity_heatmap_v2.png
  stage1_report_v2.txt

실행:
  python scripts/stage1_analysis_v1.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # 창을 띄우지 않고 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FASTA = PROJECT_ROOT / "data" / "processed" / "vh_aligned_v1.fasta"
META = PROJECT_ROOT / "data" / "processed" / "vh_metadata_v1.csv"
RESULTS = PROJECT_ROOT / "results"

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
GAP = "-"

# 정렬 좌표(길이 120) 기준 영역 구분 — v1에서 고친 부분.
#
# v1에서 경계를 FR1 1-25 / CDR1 26-40 / FR2 41-49 / CDR2 50-66 / FR3 67-97 /
# CDR3 98-110 / FR4 111-120 으로 잡았는데, v1의 "가장 보존된 위치" 결과를 보니
#   - 36번(Trp, 보존도 1.00)이 CDR1 안에 들어가 있었다
#   - 110번(Trp, 보존도 1.00)이 CDR3 안에 들어가 있었다
# 36번 Trp는 CDR1 바로 뒤 FR2의 시작을 표시하는 보존 잔기이고,
# 110번 Trp는 FR4의 WGQG 모티프 첫 글자다. 즉 경계를 잘못 잡았다.
# 100% 보존된 잔기가 "다양성이 높은 영역"에 들어가 있는 것 자체가 경계 오류의 신호다.
#
# v2에서는 보존 잔기를 영역 경계로 삼아 다음과 같이 고쳤다.
#   CDR1 26-35, FR2 36-49 (36번 Trp를 FR2 시작으로)
#   CDR2 50-65, FR3 66-97
#   CDR3 98-109, FR4 110-120 (110번 Trp를 FR4 시작으로)
# 여전히 IMGT/Kabat 같은 공식 번호 체계로 판정한 것이 아니라 근사값이다.
REGIONS = {
    "FR1":  (1, 25),
    "CDR1": (26, 35),
    "FR2":  (36, 49),
    "CDR2": (50, 65),
    "FR3":  (66, 97),
    "CDR3": (98, 109),
    "FR4":  (110, 120),
}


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


def read_metadata(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {f"{row['heavy_entity']}|VH": row for row in csv.DictReader(handle)}


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def region_of(position):
    """1-based 정렬 위치가 어느 영역인지 돌려준다."""
    for name, (start, end) in REGIONS.items():
        if start <= position <= end:
            return name
    return "?"


def main():
    if not FASTA.exists():
        print(f"입력 파일이 없다: {FASTA}")
        print("먼저 scripts/prepare_vh_v1.py 를 실행하라.")
        return 1

    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    names, seqs = read_fasta(FASTA)
    meta = read_metadata(META)
    n_seq = len(seqs)
    aln_len = len(seqs[0])
    assert all(len(s) == aln_len for s in seqs), "정렬 길이가 일정하지 않다"

    log("=" * 64)
    log("1단계 분석 (v1): 정렬된 VH 서열의 규칙성")
    log("=" * 64)
    log(f"서열 수: {n_seq}   정렬 길이: {aln_len} 위치")

    # --------------------------------------------------- 서열을 숫자 행렬로
    # 아미노산 20종 -> 0~19, 갭 -> 20
    code = {aa: i for i, aa in enumerate(AA20)}
    code[GAP] = 20
    matrix = np.array([[code[c] for c in s] for s in seqs], dtype=np.uint8)
    is_gap = matrix == 20

    # --------------------------------------------------- 1) 길이와 아미노산 조성
    ungapped_len = (~is_gap).sum(axis=1)
    log("")
    log("[1] 서열 길이 (갭 제외)")
    log(f"  평균 {ungapped_len.mean():.1f}  최소 {ungapped_len.min()}  "
        f"최대 {ungapped_len.max()}  표준편차 {ungapped_len.std():.1f}")

    # 전체 아미노산 빈도
    counts = np.zeros(20, dtype=np.int64)
    for i in range(20):
        counts[i] = int((matrix == i).sum())
    freq = counts / counts.sum()
    order = np.argsort(-freq)
    log("")
    log("[2] 아미노산 조성 (많은 순서, 상위 8개)")
    for i in order[:8]:
        log(f"  {AA20[i]}  {freq[i] * 100:5.2f}%")
    log(f"  가장 적은 것: {AA20[order[-1]]} {freq[order[-1]] * 100:.2f}%")

    write_csv(RESULTS / "amino_acid_composition_v2.csv",
              ["amino_acid", "count", "fraction"],
              [{"amino_acid": AA20[i], "count": int(counts[i]),
                "fraction": round(float(freq[i]), 6)} for i in order])

    write_csv(RESULTS / "sequence_summary_v2.csv",
              ["sequence_id", "ungapped_length", "gap_count", "antigen_desc"],
              [{"sequence_id": names[k],
                "ungapped_length": int(ungapped_len[k]),
                "gap_count": int(is_gap[k].sum()),
                "antigen_desc": meta.get(names[k], {}).get("antigen_desc", "")}
               for k in range(n_seq)])

    # 그림 1: 아미노산 조성
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar([AA20[i] for i in order], freq[order] * 100, color="#4C72B0")
    ax.set_xlabel("Amino acid")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(f"Amino-acid composition of {n_seq} aligned VH sequences")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig1_composition_v2.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------- 2) 위치별 보존도와 엔트로피
    conservation = np.zeros(aln_len)
    entropy = np.zeros(aln_len)
    observed = np.zeros(aln_len, dtype=int)
    most_common = []

    for pos in range(aln_len):
        column = matrix[:, pos]
        column = column[column != 20]          # 갭 제외
        observed[pos] = column.size
        if column.size == 0:
            conservation[pos], entropy[pos] = np.nan, np.nan
            most_common.append("")
            continue
        bincount = np.bincount(column, minlength=20)
        probs = bincount[bincount > 0] / column.size
        conservation[pos] = probs.max()
        entropy[pos] = float(-(probs * np.log2(probs)).sum())
        most_common.append(AA20[int(np.argmax(bincount))])

    write_csv(RESULTS / "position_conservation_entropy_v2.csv",
              ["alignment_position", "region", "observed_sequences",
               "most_common_aa", "conservation", "entropy_bits"],
              [{"alignment_position": pos + 1,
                "region": region_of(pos + 1),
                "observed_sequences": int(observed[pos]),
                "most_common_aa": most_common[pos],
                "conservation": round(float(conservation[pos]), 4),
                "entropy_bits": round(float(entropy[pos]), 4)}
               for pos in range(aln_len)])

    log("")
    log("[3] 위치별 보존도와 엔트로피")
    log(f"  엔트로피 평균 {np.nanmean(entropy):.2f} bits  "
        f"(최소 {np.nanmin(entropy):.2f}, 최대 {np.nanmax(entropy):.2f})")

    top_var = np.argsort(-entropy)[:12]
    log("  가장 다양한 위치 12개:")
    for pos in sorted(top_var):
        log(f"    {pos + 1:3d} ({region_of(pos + 1):4s})  H={entropy[pos]:.2f}  "
            f"보존도={conservation[pos]:.2f}  최빈 {most_common[pos]}")

    top_cons = np.argsort(entropy)[:12]
    log("  가장 보존된 위치 12개:")
    for pos in sorted(top_cons):
        log(f"    {pos + 1:3d} ({region_of(pos + 1):4s})  H={entropy[pos]:.2f}  "
            f"보존도={conservation[pos]:.2f}  최빈 {most_common[pos]}")

    # 그림 2: 위치별 보존도/엔트로피 + 영역 표시
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    positions = np.arange(1, aln_len + 1)
    cdr_color = "#F2C9C9"
    for name, (start, end) in REGIONS.items():
        if name.startswith("CDR"):
            for ax in axes:
                ax.axvspan(start - 0.5, end + 0.5, color=cdr_color, zorder=0)
            axes[0].text((start + end) / 2, 1.02, name, ha="center",
                         fontsize=9, color="#A33")

    axes[0].plot(positions, conservation, color="#4C72B0", lw=1.2)
    axes[0].set_ylabel("Conservation\n(most common AA fraction)")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title(f"Position-wise conservation and diversity (n={n_seq} VH)")

    axes[1].plot(positions, entropy, color="#C44E52", lw=1.2)
    axes[1].set_ylabel("Shannon entropy (bits)")
    axes[1].set_xlabel("Alignment position (reference-guided, length 120)")
    axes[1].set_xlim(1, aln_len)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig2_position_entropy_v2.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------- 3) CDR vs Framework 정량 비교
    log("")
    log("[4] 영역별 비교 (경계는 손으로 정한 근사값)")
    region_rows = []
    for name, (start, end) in REGIONS.items():
        idx = slice(start - 1, end)
        ent_slice = entropy[idx]
        cons_slice = conservation[idx]
        region_rows.append({
            "region": name,
            "start": start,
            "end": end,
            "n_positions": end - start + 1,
            "mean_entropy_bits": round(float(np.nanmean(ent_slice)), 3),
            "mean_conservation": round(float(np.nanmean(cons_slice)), 3),
            "gap_fraction": round(float(is_gap[:, idx].mean()), 4),
        })
        log(f"  {name:4s} 위치 {start:3d}-{end:3d}  "
            f"평균H={np.nanmean(ent_slice):.2f}  "
            f"평균보존도={np.nanmean(cons_slice):.2f}  "
            f"갭비율={is_gap[:, idx].mean():.3f}")

    write_csv(RESULTS / "region_comparison_v2.csv",
              ["region", "start", "end", "n_positions", "mean_entropy_bits",
               "mean_conservation", "gap_fraction"], region_rows)

    cdr_positions = [p for p in range(1, aln_len + 1) if region_of(p).startswith("CDR")]
    fr_positions = [p for p in range(1, aln_len + 1) if region_of(p).startswith("FR")]
    cdr_ent = entropy[[p - 1 for p in cdr_positions]]
    fr_ent = entropy[[p - 1 for p in fr_positions]]
    log("")
    log(f"  CDR 전체({len(cdr_positions)}위치) 평균 엔트로피 {cdr_ent.mean():.3f} bits")
    log(f"  FR  전체({len(fr_positions)}위치) 평균 엔트로피 {fr_ent.mean():.3f} bits")
    log(f"  차이 {cdr_ent.mean() - fr_ent.mean():+.3f} bits "
        f"(CDR이 FR의 {cdr_ent.mean() / fr_ent.mean():.2f}배)")

    # --------------------------------------------------- 4) 쌍별 서열 동일성
    # 1,400만 쌍을 파이썬 루프로 돌리면 매우 느리다 -> 행렬 연산으로 묶어서 계산한다.
    log("")
    log("[5] 쌍별 서열 동일성 (numpy 행렬 연산)")
    chunk = 256
    identity_sum, identity_count = 0.0, 0
    hist = np.zeros(50, dtype=np.int64)       # 0.00~1.00 을 50칸으로
    bins = np.linspace(0, 1, 51)

    for i0 in range(0, n_seq, chunk):
        block = matrix[i0:i0 + chunk]                      # (b, L)
        block_gap = is_gap[i0:i0 + chunk]
        # 두 서열 모두 갭이 아닌 위치에서만 비교한다.
        both_valid = (~block_gap)[:, None, :] & (~is_gap)[None, :, :]   # (b, n, L)
        match = (block[:, None, :] == matrix[None, :, :]) & both_valid
        denom = both_valid.sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            ident = match.sum(axis=2) / denom
        # 자기 자신과의 비교는 제외
        for row in range(block.shape[0]):
            ident[row, i0 + row] = np.nan
        valid = ident[~np.isnan(ident)]
        identity_sum += float(valid.sum())
        identity_count += valid.size
        hist += np.histogram(valid, bins=bins)[0]
        if (i0 // chunk) % 4 == 0:
            print(f"  {min(i0 + chunk, n_seq)}/{n_seq} 행 계산")

    mean_identity = identity_sum / identity_count
    # 각 구간의 누적 비율로 분포 요약
    cumulative = np.cumsum(hist) / hist.sum()
    median_bin = int(np.searchsorted(cumulative, 0.5))
    p90_bin = int(np.searchsorted(cumulative, 0.9))
    log(f"  비교한 쌍 수: {identity_count // 2:,}")
    log(f"  평균 동일성: {mean_identity:.3f}")
    log(f"  중앙값 구간: {bins[median_bin]:.2f}~{bins[median_bin + 1]:.2f}")
    log(f"  90퍼센타일 구간: {bins[p90_bin]:.2f}~{bins[p90_bin + 1]:.2f}")
    log(f"  동일성 0.9 이상인 쌍 비율: {hist[45:].sum() / hist.sum() * 100:.2f}%")

    write_csv(RESULTS / "identity_distribution_v2.csv",
              ["bin_start", "bin_end", "pair_count", "fraction"],
              [{"bin_start": round(float(bins[k]), 2),
                "bin_end": round(float(bins[k + 1]), 2),
                "pair_count": int(hist[k]),
                "fraction": round(float(hist[k] / hist.sum()), 6)}
               for k in range(50)])

    # 그림 3: 동일성 분포
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(bins[:-1], hist / hist.sum() * 100, width=0.02,
           align="edge", color="#55A868")
    ax.set_xlabel("Pairwise sequence identity")
    ax.set_ylabel("Fraction of pairs (%)")
    ax.set_title(f"Pairwise VH identity distribution ({identity_count // 2:,} pairs)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig3_identity_hist_v2.png", dpi=150)
    plt.close(fig)

    # 그림 4: 항원별로 묶은 일부 서열의 동일성 히트맵
    # 전체 3,765x3,765 는 그려도 읽을 수 없으므로, 항원이 많은 상위 4종에서
    # 각각 40개씩 뽑아 항원 순서대로 배열한다.
    antigen_of = {name: meta.get(name, {}).get("antigen_desc", "") for name in names}
    top_antigens = [a for a, _ in Counter(
        a for a in antigen_of.values() if a).most_common(4)]
    picked, group_edges = [], []
    for antigen in top_antigens:
        members = [k for k, name in enumerate(names) if antigen_of[name] == antigen][:40]
        group_edges.append((antigen, len(picked), len(picked) + len(members)))
        picked.extend(members)

    if picked:
        sub = matrix[picked]
        sub_gap = is_gap[picked]
        both = (~sub_gap)[:, None, :] & (~sub_gap)[None, :, :]
        match = (sub[:, None, :] == sub[None, :, :]) & both
        with np.errstate(invalid="ignore", divide="ignore"):
            sub_ident = match.sum(axis=2) / both.sum(axis=2)

        fig, ax = plt.subplots(figsize=(8, 7))
        image = ax.imshow(sub_ident, vmin=0, vmax=1, cmap="viridis")
        fig.colorbar(image, ax=ax, label="Sequence identity")
        ticks, labels = [], []
        for antigen, start, end in group_edges:
            ticks.append((start + end) / 2)
            labels.append(antigen[:22])
            if start > 0:
                ax.axhline(start - 0.5, color="w", lw=1)
                ax.axvline(start - 0.5, color="w", lw=1)
        ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8)
        ax.set_title("VH identity, grouped by antigen (40 sequences each)")
        fig.tight_layout()
        fig.savefig(RESULTS / "fig4_identity_heatmap_v2.png", dpi=150)
        plt.close(fig)

        log("")
        log("[6] 항원별 묶음 히트맵 (각 40개)")
        for antigen, start, end in group_edges:
            inside = sub_ident[start:end, start:end]
            mask = ~np.isnan(inside) & (inside < 0.999)
            log(f"  {antigen[:30]:32s} 같은 항원끼리 평균 동일성 {inside[mask].mean():.3f}")

    (RESULTS / "stage1_report_v2.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    log("")
    log(f"결과 저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
