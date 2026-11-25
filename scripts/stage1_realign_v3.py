"""
트랙 C — 1단계′ : 정렬을 고쳐서 만든다 (v3)

이 스크립트가 답하려는 것
---------------------------
1단계에서 "CDR 엔트로피가 Framework의 2.40배"라는 결론을 냈다.
그런데 그 숫자는 우리가 만든 정렬 위에서 계산한 것이고, 그 정렬에는 알려진 결함이 있다.

v1 정렬 방식 (scripts/prepare_vh_v1.py):
  기준 서열 하나(길이 120)에 모든 서열을 쌍별 정렬하고 기준 좌표에 투영했다.
  -> 기준 서열에 없는 삽입 구간은 **버린다**.
  -> CDR3 에 12칸만 주는데, 원본 CDR-H3 길이는 평균 14.0, 최대 40.
  -> 과반수의 CDR3 가 잘려 있다.

그래서 생기는 의심:
  CDR3 가 잘려 있으면 CDR3 의 다양성이 **과소평가**됐을 수도 있고
  (잘린 부분에 있던 변이가 사라졌으니),
  거꾸로 잘린 12칸이 "가장 변하는 가운데 토막"만 남긴 것이라면 **과대평가**됐을 수도 있다.
  어느 쪽인지 모르는 상태로 2.40배를 결론으로 쓰면 안 된다.

이 스크립트가 하는 일 (지시서의 방법 A)
-----------------------------------------
외부 MSA 도구를 쓰지 않고, 보존 잔기를 기준점으로 서열을 7토막으로 나눈 뒤
토막별로 따로 정렬한다. 삽입을 버리지 않는다.

  FR1  : 서열 맨 앞 ~ Cys22+3            (오른쪽 끝이 Cys22 로 고정)
  CDR1 : Cys22+4 ~ Trp36 직전
  FR2  : Trp36 ~ Trp36+14               (15잔기 고정)
  CDR2 : Trp36+15 ~ Trp36+30            (16잔기 고정)
  FR3  : Trp36+31 ~ Cys96               (왼쪽/오른쪽 모두 고정)
  CDR3 : Cys96+1 ~ FR4 Trp 직전
  FR4  : FR4 Trp ~ 끝

  이 일곱 토막은 VH 를 **겹침 없이 빠짐없이** 나눈다 (코드에서 확인한다).

토막별 정렬 규칙:
  - 각 토막에서 가장 긴 것에 맞춰 칸을 준다 (CDR3 는 40칸까지 늘어난다)
  - CDR 과 FR3 는 양쪽 끝이 보존 잔기로 고정돼 있으므로 **갭을 가운데에 넣는다**
    (IMGT 번호 체계가 쓰는 방식과 같다 — 양 끝 잔기가 서로 대응하게 된다)
  - FR1 은 오른쪽 끝만 고정이므로 **왼쪽에 갭**
  - FR4 는 왼쪽 끝만 고정이므로 **오른쪽에 갭**

왜 가운데에 갭을 넣는가:
  CDR3 길이가 10인 항체와 20인 항체를 왼쪽 정렬하면, 10짜리의 마지막 잔기가
  20짜리의 10번째 잔기와 같은 칸에 들어간다. 그 둘은 구조적으로 다른 자리다.
  CDR 루프는 양 끝이 뼈대에 붙어 있고 가운데가 튀어나오므로,
  양 끝을 맞추고 가운데를 비우는 것이 구조적으로 맞다.

공정한 비교를 위한 조건
------------------------
v1 과 v3 를 비교할 때 **같은 서열 집합**을 써야 한다.
v1 fasta 에 있는 서열 중 이 스크립트의 토막 나누기가 성공한 것만 v3 에 넣고,
그 id 목록을 따로 저장한다. 분석 스크립트가 v1 쪽도 그 목록으로 제한해서 다시 계산한다.

입력:
  data/processed/vh_aligned_v1.fasta     (어느 서열을 썼는지 알기 위해)
  data/processed/antibody_dataset_v1.csv (정렬 전 원본 heavy_seq)

출력:
  data/processed/vh_aligned_v3.fasta          새 정렬 (v1 을 덮어쓰지 않는다)
  data/processed/vh_aligned_v3_regions.csv    새 좌표의 영역 경계
  data/processed/vh_aligned_v3_common_ids.txt 공정 비교용 공통 서열 id
  results/trackC_cdr3_length_v1.csv           원본 CDR3 길이 분포
  results/trackC_fig1_cdr3_length_v1.png
  results/trackC_realign_log_v1.txt

실행:
  python scripts/stage1_realign_v3.py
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"

IN_V1_FASTA = PROC / "vh_aligned_v1.fasta"
IN_RAW = PROC / "antibody_dataset_v1.csv"

OUT_FASTA = PROC / "vh_aligned_v3.fasta"
OUT_REGIONS = PROC / "vh_aligned_v3_regions.csv"
OUT_COMMON = PROC / "vh_aligned_v3_common_ids.txt"
OUT_CDR3LEN = RESULTS / "trackC_cdr3_length_v1.csv"
OUT_FIG1 = RESULTS / "trackC_fig1_cdr3_length_v1.png"
OUT_LOG = RESULTS / "trackC_realign_log_v1.txt"

# v1 과 같은 정의를 쓴다 (prepare_vh_v1.py / prepare_pairs_v4.py 와 동일)
FR4_MOTIF = re.compile(r"W[GA][QKRHEA]G")
FR4_TAIL = 11
VH_MIN, VH_MAX = 95, 145
GAP = "-"

# ---------------------------------------------------------------- Trp36 앵커
# [고침 1] 처음에는 prepare_pairs_v4.py 의 방식을 그대로 썼다:
#     Cys22 = 15~30 번째 사이의 첫 C
#     Trp36 = Cys22+8 뒤의 첫 W
# 이 방식으로 정렬을 만들고 엔트로피를 재니 FR2 가 0.880 -> 1.877 비트로 **두 배**가 됐다.
# FR2 는 두 정렬 모두 갭이 0.000 인 고정 창이고 서열도 같은데 엔트로피가 두 배가 될 수 없다.
# 칸별 최빈 잔기를 v1 과 나란히 찍어보니 원인이 나왔다:
#     v1 : W1.00 V.78 R.85 Q.97 A.56 P.92 G.91 K.64 G.84 L.95 E.96 W.96
#     v3 : W1.00 V.62 R.62 Q.70 A.50 P.65 G.64 K.45 G.69 L.67 E.68 W.68
# 잔기 순서는 똑같은데 보존도만 일률적으로 ×0.70 이 돼 있었다 = **창이 밀려 있다.**
# CDR1 안에 Trp 이 있는 항체에서 "첫 W" 가 엉뚱한 Trp 을 잡았고,
# FR2·CDR2 는 Trp36 하나에만 매달려 있으므로 통째로 밀렸다. 3,568개 중 1,020개(28.6%).
#
# 고친 방식: Trp36 을 **모티프로 먼저** 찾고, Cys22 를 그 앞의 마지막 C 로 잡는다.
# v1 데이터가 FR2 시작 패턴을 알려준다 — W(1.00) x R(.85) Q(.97) = W-x-R-Q.
# 이렇게 하면 Cys22 가 틀려도 Trp36 이 안 틀린다 (의존 방향을 뒤집었다).
# 고친 뒤 FR2 프로파일: W1.00 V.78 R.85 Q.99 A.56 P.92 G.91 K.64 G.84 L.95 E.95 W.95
# -> v1 과 사실상 일치. 모티프를 못 찾는 2.1% 는 실패로 세고 버린다.
TRP36_MOTIF = re.compile(r"W[A-Z][RKQNHG][QKAEV]")
TRP36_MIN, TRP36_MAX = 20, 55

# 토막별 정렬 방향
#   "centre" = 양 끝 고정, 갭을 가운데
#   "left"   = 왼쪽에 갭 (오른쪽 끝 고정)
#   "right"  = 오른쪽에 갭 (왼쪽 끝 고정)
SEGMENT_ORDER = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"]
PAD_RULE = {
    "FR1": "left",
    "CDR1": "centre",
    "FR2": "right",
    "CDR2": "right",
    "FR3": "centre",
    "CDR3": "centre",
    "FR4": "right",
}
RULE_TEXT = {"left": "왼쪽", "right": "오른쪽", "centre": "가운데"}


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


def trim_vh(seq):
    """v1 과 같은 규칙으로 중쇄에서 VH 구간만 남긴다."""
    matches = list(FR4_MOTIF.finditer(seq))
    if not matches:
        return None, "FR4모티프없음"
    end = matches[-1].start() + FR4_TAIL
    vh = seq[:end]
    if not (VH_MIN <= len(vh) <= VH_MAX):
        return None, "VH길이범위밖"
    return vh, None


def segment_vh(vh):
    """
    VH 를 7토막으로 나눈다. 겹치지 않고 빠짐없이 나눈다.
    실패하면 (None, 이유) 를 돌려준다. 버리지 않고 이유를 센다.
    """
    matches = list(FR4_MOTIF.finditer(vh))
    if not matches:
        return None, "FR4모티프없음"
    w_fr4 = matches[-1].start()

    cys96 = vh.rfind("C", 0, w_fr4)
    if cys96 < 60:
        return None, "Cys96없음"

    # Trp36 을 먼저 모티프로 찾는다 (위 [고침 1] 참고).
    # Cys22 에 의존하지 않으므로 Cys22 가 틀려도 창이 밀리지 않는다.
    hits = [m.start() for m in TRP36_MOTIF.finditer(vh)
            if TRP36_MIN <= m.start() <= TRP36_MAX and m.start() < cys96 - 40]
    if not hits:
        return None, "Trp36모티프없음"
    trp36 = hits[0]

    # Cys22 는 Trp36 앞의 마지막 Cys (이황화 짝)
    cys22 = vh.rfind("C", 0, trp36)
    if cys22 < 15:
        return None, "Cys22없음"

    fr3_start = trp36 + 31
    if fr3_start > cys96:
        return None, "FR3길이이상"

    seg = {
        "FR1":  vh[:cys22 + 4],
        "CDR1": vh[cys22 + 4:trp36],
        "FR2":  vh[trp36:trp36 + 15],
        "CDR2": vh[trp36 + 15:fr3_start],
        "FR3":  vh[fr3_start:cys96 + 1],
        "CDR3": vh[cys96 + 1:w_fr4],
        "FR4":  vh[w_fr4:],
    }

    # 겹침 없이 빠짐없이 나눴는지 반드시 확인한다.
    # 조용히 잔기를 잃으면 엔트로피가 틀어지는데 눈에 보이지 않는다.
    if "".join(seg[k] for k in SEGMENT_ORDER) != vh:
        return None, "토막재조립실패"

    if not (3 <= len(seg["CDR1"]) <= 15):
        return None, "CDR1길이이상"
    if len(seg["CDR2"]) != 16:
        return None, "CDR2길이이상"
    if not (1 <= len(seg["CDR3"]) <= 40):
        return None, "CDR3길이이상"

    return seg, None


def pad(segment, width, rule):
    """토막을 width 칸에 맞춘다. 갭 위치는 rule 이 정한다."""
    missing = width - len(segment)
    if missing < 0:
        raise ValueError("토막이 칸보다 길다")
    if missing == 0:
        return segment
    if rule == "left":
        return GAP * missing + segment
    if rule == "right":
        return segment + GAP * missing
    # centre: 양 끝 잔기를 맞추고 갭을 가운데에 넣는다
    half = len(segment) // 2
    return segment[:half] + GAP * missing + segment[half:]


def main():
    for path in (IN_V1_FASTA, IN_RAW):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    RESULTS.mkdir(exist_ok=True)

    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 68)
    log("트랙 C — 1단계′: 정렬 재검증, 새 정렬 만들기 (v3)")
    log("=" * 68)

    # ---------------------------------------------- v1 이 쓴 서열 집합을 가져온다
    v1_names, v1_seqs = read_fasta(IN_V1_FASTA)
    v1_entities = [n.split("|")[0] for n in v1_names]
    log(f"v1 정렬: 서열 {len(v1_names)}개, 정렬 길이 {len(v1_seqs[0])}")

    with IN_RAW.open(encoding="utf-8", newline="") as handle:
        raw = {row["heavy_entity"]: row["heavy_seq"] for row in csv.DictReader(handle)}
    log(f"원본 데이터셋: 중쇄 {len(raw)}개")

    # ---------------------------------------------- 토막 나누기
    segments = {}
    cdr3_rows = []
    failures = Counter()

    for name, entity in zip(v1_names, v1_entities):
        heavy = raw.get(entity)
        if not heavy:
            failures["원본서열없음"] += 1
            continue
        vh, why = trim_vh(heavy.upper())
        if vh is None:
            failures[why] += 1
            continue
        seg, why = segment_vh(vh)
        if seg is None:
            failures[why] += 1
            continue
        segments[name] = seg
        cdr3_rows.append({
            "sequence_id": name,
            "heavy_entity": entity,
            "vh_length": len(vh),
            "cdr1_length": len(seg["CDR1"]),
            "cdr2_length": len(seg["CDR2"]),
            "cdr3_length": len(seg["CDR3"]),
            "cdr3_sequence": seg["CDR3"],
        })

    n_ok = len(segments)
    log("")
    log(f"[1] 토막 나누기: 성공 {n_ok} / {len(v1_names)} "
        f"({n_ok / len(v1_names) * 100:.1f}%)")
    if failures:
        log("    실패 내역 (버리지 않고 센다):")
        for why, count in failures.most_common():
            log(f"      {why:18s} {count:5d}")

    if n_ok < 100:
        log("성공한 서열이 너무 적다. 기준점 규칙을 다시 봐야 한다.")
        return 1

    # ---------------------------------------------- 원본 CDR3 길이 분포
    lengths = np.array([r["cdr3_length"] for r in cdr3_rows])
    over12 = float((lengths > 12).mean())
    log("")
    log("[2] 원본 CDR-H3 길이 분포 (정렬에 의존하지 않는 값)")
    log(f"    평균 {lengths.mean():.2f}  중앙값 {np.median(lengths):.1f}  "
        f"표준편차 {lengths.std():.2f}")
    log(f"    최소 {lengths.min()}  최대 {lengths.max()}")
    log(f"    v1 정렬이 CDR3 에 준 칸 수 = 12")
    log(f"    12 을 넘는 항체 비율 = {over12 * 100:.1f}%  "
        f"-> 이만큼이 v1 에서 잘려 있었다")
    for q in (25, 50, 75, 90, 99):
        log(f"    {q}퍼센타일 = {np.percentile(lengths, q):.1f}")

    write_csv(OUT_CDR3LEN,
              ["sequence_id", "heavy_entity", "vh_length",
               "cdr1_length", "cdr2_length", "cdr3_length", "cdr3_sequence"],
              cdr3_rows)

    hist = Counter(int(x) for x in lengths)
    fig, ax = plt.subplots(figsize=(10, 4))
    keys = sorted(hist)
    ax.bar(keys, [hist[k] for k in keys], color="#4C72B0")
    ax.axvline(12.5, color="#C44E52", ls="--", lw=1.6,
               label="v1 alignment width = 12")
    ax.axvline(lengths.mean(), color="#55A868", ls="-", lw=1.4,
               label=f"mean = {lengths.mean():.1f}")
    ax.set_xlabel("CDR-H3 length (raw sequence, alignment-free)")
    ax.set_ylabel("Number of antibodies")
    ax.set_title(f"Raw CDR-H3 length distribution (n={n_ok}); "
                 f"{over12 * 100:.1f}% exceed the v1 alignment width")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_FIG1, dpi=150)
    plt.close(fig)

    # ---------------------------------------------- 토막별 칸 수 정하기
    widths = {k: max(len(segments[n][k]) for n in segments) for k in SEGMENT_ORDER}
    log("")
    log("[3] 새 정렬의 토막별 칸 수 (가장 긴 것에 맞춘다)")
    boundaries, cursor, region_rows = {}, 1, []
    for key in SEGMENT_ORDER:
        width = widths[key]
        boundaries[key] = (cursor, cursor + width - 1)
        observed = np.array([len(segments[n][key]) for n in segments])
        log(f"    {key:4s} 칸 {cursor:3d}-{cursor + width - 1:3d}  "
            f"({width:2d}칸)  실제 길이 평균 {observed.mean():5.2f}  "
            f"갭채움 {RULE_TEXT[PAD_RULE[key]]}")
        region_rows.append({
            "region": key,
            "start": cursor,
            "end": cursor + width - 1,
            "n_columns": width,
            "pad_rule": PAD_RULE[key],
            "mean_observed_length": round(float(observed.mean()), 3),
            "max_observed_length": int(observed.max()),
        })
        cursor += width
    aln_len = cursor - 1
    log(f"    합계 정렬 길이 = {aln_len} (v1 은 120)")

    write_csv(OUT_REGIONS,
              ["region", "start", "end", "n_columns", "pad_rule",
               "mean_observed_length", "max_observed_length"], region_rows)

    # ---------------------------------------------- 정렬 써서 내보내기
    ordered_names = [n for n in v1_names if n in segments]
    with OUT_FASTA.open("w", encoding="utf-8") as handle:
        for name in ordered_names:
            parts = [segments[name][k] for k in SEGMENT_ORDER]
            row = "".join(pad(part, widths[k], PAD_RULE[k])
                          for part, k in zip(parts, SEGMENT_ORDER))
            if len(row) != aln_len:
                raise AssertionError("정렬 길이가 일정하지 않다")
            if row.replace(GAP, "") != "".join(parts):
                raise AssertionError("갭 채우기가 잔기를 바꿨다")
            handle.write(f">{name}\n{row}\n")

    OUT_COMMON.write_text("\n".join(ordered_names) + "\n", encoding="utf-8")

    log("")
    log("[4] 저장")
    log(f"    {OUT_FASTA.name}  서열 {len(ordered_names)}개, 길이 {aln_len}")
    log(f"    {OUT_REGIONS.name}  영역 경계")
    log(f"    {OUT_COMMON.name}  공정 비교용 공통 id")
    log("")
    log("다음: python scripts/stage1_analysis_v3.py")

    OUT_LOG.write_text("\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
