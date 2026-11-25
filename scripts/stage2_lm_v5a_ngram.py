"""
v5-A — 항체 서열로 '진짜 언어 모델'을 처음 만든다 (n-gram 언어 모델).

v1~v4 에는 언어 모델이 없었다. CDR3 의 n-gram 을 '특징으로 센' 적은 있지만,
아미노산을 예측하도록 학습한 확률 모델은 하나도 없었다.
계획서 2단계("언어 모델 원리 적용")는 이름만 있고 실체가 없는 상태였다.

언어 모델이란:
    앞의 글자들을 보고 다음 글자의 확률을 맞히도록 학습한 모델.
    사람 말로 치면 "오늘 날씨가 ___" 다음에 '좋다'가 올 확률을 아는 모델이다.
    여기서는 글자 = 아미노산, 문장 = 항체 서열이다.

      0차(문맥 없음):   p(아미노산)
      1차:              p(아미노산 | 바로 앞 1개)
      2차:              p(아미노산 | 앞 2개)
      3차:              p(아미노산 | 앞 3개)

성능은 **혼란도(perplexity)** 로 재고, 여기서는 읽기 쉽게 '비트/잔기'로 적는다.
    비트가 낮다 = 다음 아미노산을 잘 맞힌다 = 그 구간이 규칙적이다
    비트가 높다 = 못 맞힌다 = 그 구간이 다양하다
20종 아미노산을 완전히 무작위로 찍으면 log2(20) = 4.32 비트다.

이 실험이 답할 것 세 가지:

  (1) 문맥을 주면 정말로 더 잘 맞히는가?
      0차 -> 1차 -> 2차 -> 3차로 갈 때 비트가 내려가야 한다.
      내려가지 않으면 "아미노산 서열에는 문맥이 없다"는 뜻이다.

  (2) CDR 과 Framework 중 어디가 더 예측하기 어려운가?
      1단계에서 위치별 엔트로피로 CDR 이 2.40배 다양하다고 했다.
      그것은 '같은 위치에 어떤 아미노산이 오는가'를 센 것이고,
      언어 모델은 '앞 글자를 보고 맞히는가'를 재는 **완전히 다른 방법**이다.
      두 방법이 같은 답을 내면 1단계 결과가 독립적으로 검증된다.

  (3) 학습한 모델로 CDR3 를 새로 생성할 수 있는가?
      ★ 함께 확인할 것: 생성한 것이 학습 데이터를 그대로 베낀 게 아닌지.
        베낀 비율을 세지 않으면 "AI가 새 항체를 만들었다"고 착각하게 된다.

누수 방지: 항체 서열끼리 비슷한 것이 많으므로, 서열 유사도로 묶어서
           학습/시험을 나눈다. 안 그러면 시험 서열과 거의 같은 것을
           학습에서 이미 본 셈이 되어 비트가 거짓으로 낮아진다.

출력:
  results/trackA_v5a_lm_perplexity.csv
  results/trackA_v5a_generated_cdr3.csv
  results/trackA_fig10_lm_perplexity_v5a.png
  results/trackA_report_v5a.txt

실행:
  python scripts/stage2_lm_v5a_ngram.py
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
from common import PATHS, write_csv  # noqa: E402
from prepare_pairs_v4 import FR4_MOTIF, cluster_antigens  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
ORDERS = (0, 1, 2, 3)
SEED = 20261125
SMOOTHING = 0.1          # add-k 평활화. 학습에서 한 번도 못 본 조합의 확률을 0으로
                         # 두면 비트가 무한이 되므로 아주 작은 값을 더해준다.
BACKOFF = 0.4            # stupid backoff 계수 (문맥을 못 봤으면 한 단계 짧은 문맥으로)
BOUNDARY = "^"           # 서열 시작을 나타내는 가짜 글자


# ===================================================================== 영역 구간

def cdr_spans(vh):
    """
    원본 VH 서열에서 CDR1/2/3 의 (시작, 끝) 구간을 돌려준다.
    prepare_pairs_v4.extract_cdrs() 와 같은 규칙이지만, 문자열이 아니라
    '위치'가 필요하므로 따로 만들었다 (원본 파일은 고치지 않는다).
    """
    spans = {}
    matches = list(FR4_MOTIF.finditer(vh))
    if matches:
        motif_start = matches[-1].start()
        cys96 = vh.rfind("C", 0, motif_start)
        if cys96 >= 60 and 1 <= motif_start - cys96 - 1 <= 40:
            spans["CDR3"] = (cys96 + 1, motif_start)

    cys22 = -1
    for i in range(15, min(30, len(vh))):
        if vh[i] == "C":
            cys22 = i
            break
    trp36 = -1
    if cys22 > 0:
        found = vh.find("W", cys22 + 8)
        if 0 < found < cys22 + 30:
            trp36 = found
            if 3 <= trp36 - (cys22 + 4) <= 15:
                spans["CDR1"] = (cys22 + 4, trp36)
    if trp36 > 0 and trp36 + 31 <= len(vh):
        spans["CDR2"] = (trp36 + 15, trp36 + 31)
    return spans


def region_labels(vh):
    """각 위치가 CDR 인지 FR 인지 적은 리스트를 돌려준다."""
    labels = ["FR"] * len(vh)
    for name, (start, end) in cdr_spans(vh).items():
        for i in range(start, min(end, len(vh))):
            labels[i] = name
    return labels


# ===================================================================== 언어 모델

class NgramLM:
    """
    n-gram 언어 모델. order=0 이면 문맥 없음(아미노산 빈도만).

    학습: 서열에서 (문맥, 다음 글자) 쌍을 모두 세기만 한다.
    예측: p(다음 | 문맥) = (센 횟수 + k) / (문맥 총 횟수 + k * 20)
          문맥을 한 번도 못 봤으면 한 글자 짧은 문맥으로 내려간다 (backoff).
    """

    def __init__(self, order, smoothing=SMOOTHING):
        self.order = order
        self.smoothing = smoothing
        self.counts = [defaultdict(Counter) for _ in range(order + 1)]

    def fit(self, sequences):
        for sequence in sequences:
            padded = BOUNDARY * self.order + sequence
            for i in range(self.order, len(padded)):
                char = padded[i]
                if char not in AA20:
                    continue
                for n in range(self.order + 1):
                    context = padded[i - n:i]
                    self.counts[n][context][char] += 1
        return self

    def probability(self, context, char):
        """p(char | context). 긴 문맥부터 보고, 못 봤으면 짧은 문맥으로 내려간다."""
        weight = 1.0
        for n in range(self.order, -1, -1):
            key = context[len(context) - n:] if n else ""
            table = self.counts[n].get(key)
            if table:
                total = sum(table.values())
                probability = ((table.get(char, 0) + self.smoothing)
                               / (total + self.smoothing * 20))
                return weight * probability
            weight *= BACKOFF
        return 1.0 / 20

    def bits_per_residue(self, sequences, mask=None):
        """
        평균 비트/잔기. mask 가 주어지면 그 위치들만 센다
        (CDR 만, FR 만 따로 재기 위해).
        """
        total_bits, count = 0.0, 0
        for index, sequence in enumerate(sequences):
            padded = BOUNDARY * self.order + sequence
            keep = mask[index] if mask is not None else None
            for i in range(self.order, len(padded)):
                char = padded[i]
                if char not in AA20:
                    continue
                position = i - self.order
                if keep is not None and not keep[position]:
                    continue
                probability = max(self.probability(padded[:i], char), 1e-12)
                total_bits += -np.log2(probability)
                count += 1
        return total_bits / max(count, 1), count

    def generate(self, rng, max_length=40, stop_probability=None):
        """학습한 확률대로 아미노산을 하나씩 뽑아 새 서열을 만든다."""
        out = []
        context = BOUNDARY * self.order
        for _ in range(max_length):
            probabilities = np.array([self.probability(context, aa) for aa in AA20])
            probabilities /= probabilities.sum()
            char = AA20[rng.choice(20, p=probabilities)]
            out.append(char)
            context = (context + char)[-max(self.order, 1):]
            if stop_probability is not None and rng.random() < stop_probability:
                break
        return "".join(out)


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    # 고유 VH 만 쓴다 (같은 항체가 여러 구조로 들어와 있다)
    vh_list = sorted({r["vh_seq"] for r in rows})
    cdr3_of = {r["vh_seq"]: r["cdr3"] for r in rows if r["cdr3"]}

    log("=" * 74)
    log("v5-A — 항체 서열 n-gram 언어 모델 (문맥을 주면 아미노산을 더 잘 맞히는가)")
    log("=" * 74)
    log(f"고유 VH {len(vh_list)}개")
    log("")
    log("용어: '비트/잔기'가 낮을수록 다음 아미노산을 잘 맞힌다는 뜻이다.")
    log("      20종을 완전히 무작위로 찍으면 log2(20) = 4.32 비트다.")

    # ------------------------------------------------- 누수 없는 분할
    log("")
    log("서열 유사도로 묶어 학습/시험을 나눈다 (비슷한 서열이 양쪽에 걸치면 안 된다)...")
    cluster = cluster_antigens(vh_list, threshold=0.8)
    rng = np.random.default_rng(SEED)
    unique_clusters = np.unique(cluster)
    rng.shuffle(unique_clusters)
    target = int(len(vh_list) * 0.25)
    test_clusters, count = set(), 0
    for cid in unique_clusters:
        if count >= target:
            break
        test_clusters.add(int(cid))
        count += int((cluster == cid).sum())
    train_seqs = [s for s, c in zip(vh_list, cluster) if int(c) not in test_clusters]
    test_seqs = [s for s, c in zip(vh_list, cluster) if int(c) in test_clusters]
    log(f"  묶음 {len(unique_clusters)}개 -> 학습 {len(train_seqs)} / 시험 {len(test_seqs)}")

    # 시험 서열의 영역 표시 (CDR 만/FR 만 따로 재기 위해)
    test_labels = [region_labels(s) for s in test_seqs]
    cdr_mask = [[l != "FR" for l in labels] for labels in test_labels]
    fr_mask = [[l == "FR" for l in labels] for labels in test_labels]
    masks_per_cdr = {
        name: [[l == name for l in labels] for labels in test_labels]
        for name in ("CDR1", "CDR2", "CDR3")
    }

    # ------------------------------------------------- 문맥 길이별 성능
    log("")
    log("=" * 74)
    log("[질문 1] 문맥을 주면 정말 더 잘 맞히는가")
    log("=" * 74)
    log(f"{'모델':14s} {'전체':>10s} {'CDR':>10s} {'Framework':>12s} "
        f"{'CDR-FR 차이':>12s}")
    log("-" * 74)

    models, rows_out = {}, []
    for order in ORDERS:
        model = NgramLM(order).fit(train_seqs)
        models[order] = model
        overall, n_all = model.bits_per_residue(test_seqs)
        cdr_bits, n_cdr = model.bits_per_residue(test_seqs, cdr_mask)
        fr_bits, n_fr = model.bits_per_residue(test_seqs, fr_mask)
        name = "0차(문맥없음)" if order == 0 else f"{order}차(앞 {order}개)"
        log(f"{name:14s} {overall:10.3f} {cdr_bits:10.3f} {fr_bits:12.3f} "
            f"{cdr_bits - fr_bits:12.3f}")
        row = {"order": order, "overall_bits": round(overall, 4),
               "cdr_bits": round(cdr_bits, 4), "fr_bits": round(fr_bits, 4),
               "cdr_minus_fr": round(cdr_bits - fr_bits, 4),
               "n_residues_scored": n_all}
        for region, mask in masks_per_cdr.items():
            bits, _ = model.bits_per_residue(test_seqs, mask)
            row[f"{region.lower()}_bits"] = round(bits, 4)
        rows_out.append(row)

    write_csv(RESULTS / "trackA_v5a_lm_perplexity.csv",
              ["order", "overall_bits", "cdr_bits", "fr_bits", "cdr_minus_fr",
               "cdr1_bits", "cdr2_bits", "cdr3_bits", "n_residues_scored"],
              rows_out)

    zero = rows_out[0]["overall_bits"]
    best = min(rows_out, key=lambda r: r["overall_bits"])
    log("")
    log(f"  무작위 찍기            4.322 비트")
    log(f"  0차 (문맥 없음)        {zero:.3f} 비트")
    log(f"  가장 좋은 모델 {best['order']}차    {best['overall_bits']:.3f} 비트")
    if best["overall_bits"] < zero - 0.05:
        drop = zero - best["overall_bits"]
        log(f"  -> 문맥을 주면 {drop:.3f} 비트 내려간다. "
            f"**아미노산 서열에는 문맥이 있다.**")
        log("     계획서 2단계의 '언어 모델 원리'가 실제로 성립한다는 첫 직접 증거다.")
    else:
        log("  -> 문맥을 줘도 나아지지 않는다. 이 데이터로는 문맥을 확인할 수 없다.")

    # ------------------------------------------------- CDR vs FR
    log("")
    log("=" * 74)
    log("[질문 2] CDR 과 Framework 중 어디가 더 예측하기 어려운가")
    log("=" * 74)
    best_model_row = best
    log(f"  {best['order']}차 모델 기준")
    log(f"    CDR        {best_model_row['cdr_bits']:.3f} 비트")
    log(f"    Framework  {best_model_row['fr_bits']:.3f} 비트")
    log(f"    CDR1 {best_model_row['cdr1_bits']:.3f} / "
        f"CDR2 {best_model_row['cdr2_bits']:.3f} / "
        f"CDR3 {best_model_row['cdr3_bits']:.3f}")
    ratio = best_model_row["cdr_bits"] / max(best_model_row["fr_bits"], 1e-9)
    log("")
    log(f"  CDR / Framework 비율 = {ratio:.2f}배")
    log("  1단계에서 위치별 엔트로피로 구한 값 = 2.40배 (2.561 / 1.069)")
    log("")
    log("  두 방법은 완전히 다르다:")
    log("    1단계 = '같은 위치에 어떤 아미노산이 오는가'를 셈 (정렬 필요)")
    log("    v5-A  = '앞 글자를 보고 다음을 맞히는가'를 셈 (정렬 불필요)")
    if ratio > 1.3:
        log("  -> 서로 다른 방법으로 같은 결론이 나왔다. 1단계 결과가 독립 검증됐다.")
        log("     특히 v5-A 는 정렬을 쓰지 않으므로, 1단계의 결론이 정렬 방식의")
        log("     부작용이 아니었음을 보여준다 (CDR3 절단 문제와 무관하게 성립).")
    else:
        log("  -> 1단계와 결론이 다르다. 어느 쪽이 맞는지 따로 확인해야 한다.")

    # ------------------------------------------------- CDR3 생성
    log("")
    log("=" * 74)
    log("[질문 3] 학습한 모델로 CDR3 를 새로 생성할 수 있는가")
    log("=" * 74)

    train_cdr3 = [cdr3_of[s] for s in train_seqs if s in cdr3_of]
    test_cdr3 = [cdr3_of[s] for s in test_seqs if s in cdr3_of]
    log(f"  CDR3 학습 {len(train_cdr3)}개 / 시험 {len(test_cdr3)}개")

    cdr3_model = NgramLM(3).fit(train_cdr3)
    length_counts = Counter(len(c) for c in train_cdr3)
    lengths = np.array(sorted(length_counts))
    weights = np.array([length_counts[int(l)] for l in lengths], dtype=float)
    weights /= weights.sum()

    rng = np.random.default_rng(SEED)
    generated = []
    train_set = set(train_cdr3)
    for _ in range(200):
        target_length = int(rng.choice(lengths, p=weights))
        sample = cdr3_model.generate(rng, max_length=target_length)
        generated.append(sample)

    copied = sum(1 for g in generated if g in train_set)
    log("")
    log("  생성한 CDR3 20개 (3차 모델):")
    for sample in generated[:20]:
        marker = "  <- 학습 데이터에 그대로 있음" if sample in train_set else ""
        log(f"    {sample}{marker}")

    log("")
    log("  [생성 결과 점검]")
    log(f"    생성 200개 중 학습 데이터를 그대로 베낀 것: {copied}개 "
        f"({copied / 2:.1f}%)")
    real_lengths = np.array([len(c) for c in train_cdr3])
    gen_lengths = np.array([len(g) for g in generated])
    log(f"    길이  실제 평균 {real_lengths.mean():.1f} / "
        f"생성 평균 {gen_lengths.mean():.1f}")

    def composition_vector(sequences):
        joined = "".join(sequences)
        return np.array([joined.count(aa) / max(len(joined), 1) for aa in AA20])

    real_comp = composition_vector(train_cdr3)
    gen_comp = composition_vector(generated)
    difference = float(np.abs(real_comp - gen_comp).sum())
    log(f"    아미노산 조성 차이 (합계 절대오차) {difference:.3f}  "
        f"(0 이면 완전히 같음)")
    top_real = sorted(zip(AA20, real_comp), key=lambda t: -t[1])[:5]
    top_gen = sorted(zip(AA20, gen_comp), key=lambda t: -t[1])[:5]
    log(f"    많이 쓰인 아미노산  실제 {[a for a, _ in top_real]} / "
        f"생성 {[a for a, _ in top_gen]}")

    write_csv(RESULTS / "trackA_v5a_generated_cdr3.csv",
              ["generated_cdr3", "length", "is_copy_of_training"],
              [{"generated_cdr3": g, "length": len(g),
                "is_copy_of_training": "yes" if g in train_set else "no"}
               for g in generated])

    log("")
    log("  [해석]")
    if copied < 10:
        log(f"    베낀 비율이 {copied / 2:.1f}% 로 낮다. 모델이 학습 데이터를 외운 게")
        log("    아니라 '규칙'을 배워서 새 서열을 만들고 있다.")
    else:
        log(f"    베낀 비율이 {copied / 2:.1f}% 로 높다. 외운 것을 다시 내놓는 비중이 크다.")
    log("")
    log("  ★ 반드시 함께 적을 한계")
    log("    조성과 길이가 실제와 비슷하다는 것은 '그럴듯해 보인다'는 뜻일 뿐이다.")
    log("    생성한 CDR3 가 실제로 항원에 붙는지는 전혀 확인되지 않았다.")
    log("    이 모델은 '항체처럼 생긴 글자열'을 만드는 것이고 '항체를 설계'하는 게 아니다.")

    # ------------------------------------------------- 그림
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    orders = [r["order"] for r in rows_out]
    ax.plot(orders, [r["overall_bits"] for r in rows_out], "o-",
            color="#4C72B0", label="all positions")
    ax.plot(orders, [r["cdr_bits"] for r in rows_out], "s-",
            color="#C44E52", label="CDR positions")
    ax.plot(orders, [r["fr_bits"] for r in rows_out], "^-",
            color="#55A868", label="Framework positions")
    ax.axhline(np.log2(20), color="k", ls="--", lw=1,
               label="random guessing (4.32 bits)")
    ax.set_xticks(orders)
    ax.set_xlabel("Context length (n-gram order)")
    ax.set_ylabel("Bits per residue (lower = better prediction)")
    ax.set_title("Does context help predict the next amino acid?")
    ax.legend(fontsize=9)

    ax = axes[1]
    regions = ["CDR1", "CDR2", "CDR3", "Framework"]
    values = [best_model_row["cdr1_bits"], best_model_row["cdr2_bits"],
              best_model_row["cdr3_bits"], best_model_row["fr_bits"]]
    ax.bar(regions, values, color=["#C44E52", "#C44E52", "#C44E52", "#55A868"])
    ax.axhline(np.log2(20), color="k", ls="--", lw=1, label="random (4.32)")
    ax.set_ylabel("Bits per residue")
    ax.set_title(f"Region difficulty, order-{best['order']} language model")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig10_lm_perplexity_v5a.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v5a.txt").write_text("\n".join(report) + "\n",
                                                   encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
