"""
31단계 — 데이터를 더 모으면 되는가? (학습곡선)

왜 이걸 재야 하나
-----------------
30단계가 실패한 뒤 결론에 "가진 정보를 재배열하는 것으로는 더 안 된다,
새로운 종류의 정보가 필요한데 전부 쓸 수 없다" 고 썼다. 그건 **30단계 하나의
실패를 전체의 천장으로 확대한 것**이었다.

`pairs_v4_log.txt` 를 다시 읽어 보니:

    쌍 4086개 -> 중복 제거 후 3474개
    고유 항체 VH 2678개 / 고유 항원 2110개 / 항원 묶음 872개

**쌍 3,474개를 찾아 뒀는데 3차원 작업에는 구조 290개만 썼다.** cif 파일을
300개만 받았기 때문이다. 8% 만 쓴 것이다. 즉 "같은 종류의 정보" 가 10배
남아 있다.

그런데 받기 전에 물어야 한다: **지금 290개에서 성능이 아직 오르는 중인가,
아니면 평평해졌는가?** 평평하면 10배 받아도 소용없다. 그걸 한 번도 재지
않았다. (13단계에 학습곡선이 있지만 그건 *결합 여부* 과제의 것이고 AUC
0.50 — 죽은 과제였다. 접촉 예측과는 무관하다.)

설계
----
★ 시험 겹을 **고정**한다. 겹마다 시험 집단은 그대로 두고 **학습 집단만**
   25 / 50 / 75 / 100% 로 줄인다. 안 그러면 "데이터가 적어서" 와 "시험
   집합이 달라서" 가 섞여 곡선을 못 읽는다.

★ 줄이는 단위는 **항원 집단**이다 (잔기가 아니다). 교차검증을 집단 단위로
   나누고 있으니, 잔기를 무작위로 빼면 같은 항원이 양쪽에 남아 누수가 된다.

★ 같은 비율을 **뽑기 3번** 반복한다. 29·30단계에서 배운 것 — 차이를
   보고하려면 흔들림을 알아야 한다. 어느 집단이 뽑히느냐로 생기는 흔들림을
   재야 "75% -> 100% 의 증가" 가 의미 있는지 말할 수 있다.
   (100% 는 뽑을 것이 하나뿐이므로 1번.)

   씨앗 앙상블은 1개만 쓴다(시간). 그래서 절대값은 28단계의 3개 앙상블
   값보다 조금 낮게 나온다. **읽어야 하는 것은 절대값이 아니라 기울기다.**

만드는 것: results/trackZ_learning_curve_v31.txt (+ .csv, + 그림)
"""

import csv
import sys
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gqkit import models as md           # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
REPORT = RESULTS / "trackZ_learning_curve_v31.txt"
TABLE = RESULTS / "trackZ_learning_curve_v31.csv"
FIGURE = RESULTS / "trackZ_fig1_learning_curve_v31.png"

FRACTIONS = (0.25, 0.50, 0.75, 1.00)
DRAWS = 3                 # 비율마다 뽑기 횟수 (1.00 은 1번)
DRAW_SEED = 31_000

_lines = []


def log(text=""):
    print(text)
    _lines.append(text)


def curve(name, matrix, labels, clusters, groups, k):
    """시험 겹 고정 + 학습 집단만 줄여 가며 재는 학습곡선."""
    clusters = np.asarray(clusters)
    folds = md._folds(clusters)
    out = []
    for fraction in FRACTIONS:
        draws = 1 if fraction >= 1.0 else DRAWS
        for draw in range(draws):
            scores = np.zeros(len(labels))
            covered = np.zeros(len(labels), dtype=bool)
            used_clusters, used_rows = [], []
            for n, fold in enumerate(folds, start=1):
                test = np.isin(clusters, list(fold))
                train_all = ~test
                pool = sorted(set(clusters[train_all]))
                if fraction >= 1.0:
                    chosen = pool
                else:
                    rng = np.random.default_rng(
                        DRAW_SEED + n * 100 + draw * 7 + int(fraction * 100))
                    take = max(2, int(round(len(pool) * fraction)))
                    chosen = list(rng.choice(pool, size=take, replace=False))
                train = np.isin(clusters, chosen)
                if train.sum() < 100 or test.sum() < 20:
                    continue
                if len(set(labels[train].tolist())) < 2:
                    continue
                used_clusters.append(len(chosen))
                used_rows.append(int(train.sum()))
                model = md._fit(matrix[train], labels[train], md.SEED)
                scores[test] = model.predict_proba(matrix[test])[:, 1]
                covered[test] = True
            found = md.evaluate(labels[covered], scores[covered],
                                groups[covered], k=k)
            row = {"task": name, "fraction": fraction, "draw": draw,
                   "clusters": int(np.mean(used_clusters)),
                   "train_rows": int(np.mean(used_rows)),
                   "auc": found["auc"], "ap": found["ap"],
                   "topk": found[f"top{k}_precision"]}
            out.append(row)
            log(f"    {fraction:>5.0%}  뽑기 {draw + 1}  "
                f"학습 집단 {row['clusters']:>3}개 / 잔기 "
                f"{row['train_rows']:>6,}개  ->  AUC {row['auc']:.4f}  "
                f"AP {row['ap']:.4f}  상위{k} {row['topk']:.4f}")
    return out


def summarise(name, rows, k):
    log("")
    log(f"    [{name}] 비율별 요약 (뽑기 평균 ± 범위)")
    log(f"    비율   학습집단   학습잔기        AP           AUC        상위{k}")
    log("    " + "-" * 68)
    table = {}
    for fraction in FRACTIONS:
        block = [r for r in rows if r["fraction"] == fraction]
        ap = np.array([r["ap"] for r in block])
        auc = np.array([r["auc"] for r in block])
        topk = np.array([r["topk"] for r in block])
        table[fraction] = (ap.mean(), np.ptp(ap), auc.mean(), topk.mean())
        log(f"    {fraction:>4.0%}  {block[0]['clusters']:>7}  "
            f"{block[0]['train_rows']:>9,}  "
            f"{ap.mean():.4f} ±{np.ptp(ap) / 2:.4f}  "
            f"{auc.mean():.4f}  {topk.mean():.4f}")
    log("    " + "-" * 68)

    # ★ 증가분을 비교할 잡음을 **어느 비율에서** 재야 하나
    #
    #   처음엔 "모든 비율의 뽑기 범위 중 최대" 와 비교했다. 그건 틀렸다 —
    #   그 최대는 거의 항상 25% 점에서 나오는데, 25% 는 집단이 26개뿐이라
    #   **어느 집단이 뽑히느냐**가 결과를 크게 흔든다. 그 흔들림을 100% 근처의
    #   증가분과 견주면 지나치게 보수적이 되어, 오르는 곡선도 "평평하다" 가
    #   된다. 비교할 잡음은 **바로 옆 비율(75%)의 뽑기 범위**다.
    increments = []
    order = list(FRACTIONS)
    for before, after in zip(order, order[1:]):
        increments.append((before, after, table[after][0] - table[before][0]))
    log("")
    log("    비율 구간별 AP 증가분 (곡선이 꺾이는지 본다)")
    for before, after, value in increments:
        log(f"      {before:>4.0%} -> {after:>4.0%}   {value:+.4f}")

    noise = float(table[0.75][1])          # 75% 에서의 뽑기 범위
    worst = float(max(table[f][1] for f in FRACTIONS if f < 1.0))
    step = increments[-1][2]
    log("")
    log(f"    마지막 구간(75%->100%) 증가분:          {step:+.4f}")
    log(f"    비교할 잡음 = 75% 의 뽑기 범위:          {noise:.4f}")
    log(f"    (참고: 모든 비율 중 최대 범위는 {worst:.4f} 인데 그건 25% 에서")
    log("     나온 값이다 — 집단 26개로는 무엇이 뽑히나가 크게 흔든다.")
    log("     그 값과 비교하면 지나치게 보수적이 된다.)")
    if step > noise * 2:
        log("    -> ★ 증가가 잡음의 2배를 넘는다. **아직 오르는 중이다.**")
    elif step > noise:
        log("    -> 증가가 잡음보다 크지만 2배 안이다. **오르는 중이되 완만하다.**")
    elif step > 0:
        log("    -> 증가가 잡음 안이다. **거의 평평하다.**")
    else:
        log("    -> 증가가 0 이하다. 평평하거나 내려간다.")
    first, last = increments[0][2], increments[-1][2]
    if first > 0 and last > 0:
        log(f"    꺾임: 첫 구간 {first:+.4f} -> 마지막 구간 {last:+.4f} "
            f"= {last / first:.2f}배")
        log("    -> 증가분이 줄고 있다. 데이터를 2배로 늘릴 때 기대할 이득은")
        log("       마지막 구간 정도이고, 그 이상 늘릴 때는 더 작아진다.")
    return table, step, noise


def plot(data):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("    (matplotlib 이 없어 그림은 건너뛴다)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, (name, rows) in zip(axes, data.items()):
        xs = [r["train_rows"] for r in rows]
        ys = [r["ap"] for r in rows]
        axis.scatter(xs, ys, s=22, alpha=0.6, label="each draw")
        means_x, means_y = [], []
        for fraction in FRACTIONS:
            block = [r for r in rows if r["fraction"] == fraction]
            means_x.append(np.mean([r["train_rows"] for r in block]))
            means_y.append(np.mean([r["ap"] for r in block]))
        axis.plot(means_x, means_y, "-o", color="crimson", label="mean")
        axis.set_title(name)
        axis.set_xlabel("training residues")
        axis.set_ylabel("AP")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("31단계 — learning curve (test folds fixed, "
                 "training clusters subsampled)")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=140)
    plt.close(fig)
    log(f"    그림 저장: {FIGURE.name}")


def main():
    log("=" * 76)
    log("31단계 — 데이터를 더 모으면 되는가? (학습곡선)")
    log("=" * 76)
    log("")
    log("  시험 겹은 고정하고 **학습 집단만** 줄인다. 줄이는 단위는 항원 집단이다.")
    log("  같은 비율을 3번 뽑아 '어느 집단이 뽑혔나' 로 생기는 흔들림도 같이 잰다.")
    log("  씨앗 앙상블은 1개만 쓴다 — 절대값이 아니라 **기울기**를 읽는 것이다.")

    data, summary = {}, {}

    log("")
    log("[1] 파라토프 (3차원, 특징 72개)")
    rows = md.load_paratope_training(log=lambda s: None)
    md.add_sequence_context(rows)
    # prior 는 주지 않는다 — 28단계에서 재 보니 이득이 잡음이었고,
    # 겹마다 표를 다시 만들어야 해서 학습곡선 비교를 흐린다.
    matrix = md.paratope_features(rows, use_geometry=True, prior=None,
                                  use_sequence=True)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    log(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
        f"항원 집단 {len(set(clusters))}개 / 특징 {matrix.shape[1]}개")
    log("")
    data["paratope_3d"] = curve("paratope_3d", matrix, labels, clusters,
                                groups, k=15)
    summary["paratope_3d"] = summarise("paratope_3d", data["paratope_3d"], 15)

    log("")
    log("[2] 에피토프 (3차원, 특징 60개)")
    rows = md.load_epitope_training(log=lambda s: None, labelling="any_chain")
    md.add_sequence_context(rows)
    matrix = md.epitope_features(rows, use_sequence=True)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    log(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
        f"항원 집단 {len(set(clusters))}개 / 특징 {matrix.shape[1]}개")
    log("")
    data["epitope_3d"] = curve("epitope_3d", matrix, labels, clusters,
                               groups, k=25)
    summary["epitope_3d"] = summarise("epitope_3d", data["epitope_3d"], 25)

    log("")
    plot(data)

    log("")
    log("=" * 76)
    log("판정 — 구조를 더 받을 가치가 있나")
    log("=" * 76)
    log("")
    for name, (_table, step, noise) in summary.items():
        verdict = ("아직 오르는 중" if step > noise * 2
                   else "오르는 중이되 완만" if step > noise
                   else "거의 평평" if step > 0 else "오르지 않는다")
        log(f"  · {name}: 75%->100% AP {step:+.4f}, 75% 뽑기 범위 "
            f"{noise:.4f} -> **{verdict}**")
    log("")
    log("  지금 쓰는 구조는 290개인데, pairs_v4 에는 (항체, 항원) 쌍이")
    log("  3,474개 있다 (항원 묶음 872개). cif 를 300개만 받았기 때문이다.")
    log("  위 판정이 '아직 오르는 중' 이면 그 10배를 받는 것이 가장 확실한")
    log("  개선이고, '평평해졌다' 면 받아도 이 특징 집합으로는 안 오른다.")
    log("")
    log("말할 수 없는 것")
    log("  · 이 곡선은 **항원 집단 수**를 줄여 그린 것이다. 새로 받는 구조가")
    log("    기존 집단에 더 쌓이는 것이라면(스파이크가 또 100개) 곡선이")
    log("    말하는 것과 다를 수 있다. 새 집단이 늘어야 이 곡선이 적용된다.")
    log("  · 씨앗 1개로 쟀으므로 절대값을 28단계 값과 나란히 놓으면 안 된다.")
    log("  · 100% 는 뽑기가 1번뿐이어서 그 점의 흔들림은 재지 못했다.")
    log("    비교에 쓴 흔들림은 25~75% 에서 잰 것이다.")
    log("")

    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    flat = [r for rows in data.values() for r in rows]
    with TABLE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(f"저장: {REPORT.name} / {TABLE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
