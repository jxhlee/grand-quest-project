"""
v4 추가 검증 — '미지의 항원'이라는 말이 어디까지 참인가.

v4 본 실험에서 '미지의 항원' 분할의 AUC 는 0.646 이었고, 나는 이것을
"학습에서 본 적 없는 항원에도 적용된다"고 해석했다. 그런데 분할을 다시 점검해 보니
실제로는 이랬다:

    시험 세트의 항원 '묶음'이 학습에도 있는 비율   0.000   (의도대로 통제됨)
    시험 세트의 항원 '종류'가 학습에도 있는 비율   1.000   ★

즉 시험에 쓰인 항원은 **처음 보는 서열**이지만 **처음 보는 항원 집단은 아니다.**
예를 들어 학습에서 본 적 없는 스파이크 변이체를 시험에 쓰더라도, 모델은 학습에서
다른 스파이크들을 이미 봤다. 항원 묶음이 872개이고 종류는 10개뿐이므로,
묶음 단위로 25% 를 떼면 어떤 식으로 떼도 10개 종류가 전부 양쪽에 들어간다.

따라서 v4 의 0.646 이 뒷받침하는 주장은
    (O) "같은 항원 집단의 새로운 서열에 대해 결합 쌍을 가려낸다"
    (X) "처음 보는 새로운 병원체에 대해 결합 쌍을 가려낸다"
이다. 후자를 시험하려면 **항원 종류를 통째로 떼어내야** 한다. 이 스크립트가 그것이다.

방법: 항원 종류 하나를 전부 시험으로 떼고 나머지 종류로만 학습한다 (leave-one-class-out).
      예) 스파이크를 한 번도 본 적 없는 모델에게 스파이크 항체-항원 쌍을 맞히게 한다.

주의 한 가지:
  시험 세트가 한 종류뿐이므로, 음성을 만들 때 '다른 종류일 것' 조건을 걸 수 없다.
  대신 '다른 항원 묶음일 것' 조건만 건다. 같은 종류 안에서도 묶음이 다르면
  서열이 꽤 다르므로(4-mer 코사인 0.7 미만) 음성으로 쓸 수 있다고 본다.
  다만 같은 종류끼리 섞은 음성은 거짓 음성일 가능성이 본 실험보다 높다 — 한계로 적는다.

출력:
  results/trackA_v4_holdout_class.csv
  results/trackA_fig9_holdout_class_v4.png
  results/trackA_report_v4_holdout.txt

실행:
  python scripts/stage4_holdout_class_v4.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PATHS, write_csv  # noqa: E402
from stage4_binding_v4 import (  # noqa: E402
    composition, cross_product, physchem, reduced_composition,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
SEEDS = (20261125, 20261126, 20261127)
MIN_CLASS_PAIRS = 50


def make_negatives_cluster_only(antigen_cluster, rng, max_tries=60):
    """
    짝 바꾸기 — '다른 묶음일 것' 조건만 건다.
    (시험 세트가 한 종류뿐이라 '다른 종류일 것'을 걸 수 없는 경우에 쓴다)
    """
    n = len(antigen_cluster)
    partner = rng.permutation(n)
    for _ in range(max_tries):
        bad = [i for i in range(n)
               if antigen_cluster[partner[i]] == antigen_cluster[i]]
        if not bad:
            break
        rng.shuffle(bad)
        for i in bad:
            j = int(rng.integers(n))
            if (antigen_cluster[partner[j]] != antigen_cluster[i]
                    and antigen_cluster[partner[i]] != antigen_cluster[j]):
                partner[i], partner[j] = partner[j], partner[i]
    bad = [i for i in range(n)
           if antigen_cluster[partner[i]] == antigen_cluster[i]]
    return partner, len(bad)


def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["cdr3"]]

    cdr1 = [r["cdr1"] for r in rows]
    cdr2 = [r["cdr2"] for r in rows]
    cdr3 = [r["cdr3"] for r in rows]
    vh = [r["vh_seq"] for r in rows]
    ag_seqs = [r["antigen_seq"] for r in rows]
    ag_cluster = np.array([int(r["antigen_cluster"]) for r in rows])
    ag_class = np.array([r["antigen_class"] for r in rows])

    ab_phys = np.vstack([np.hstack([physchem(c3), physchem(c1), physchem(c2),
                                    composition(v)])
                         for c3, c1, c2, v in zip(cdr3, cdr1, cdr2, vh)])
    ag_phys = np.vstack([np.hstack([physchem(s), composition(s)])
                         for s in ag_seqs])
    ab_small = np.vstack([np.hstack([reduced_composition(c), physchem(c)])
                          for c in cdr3])
    ag_small = np.vstack([np.hstack([reduced_composition(s), physchem(s)])
                          for s in ag_seqs])

    log("=" * 74)
    log("v4 추가 검증 — 항원 종류를 통째로 떼어낸 시험 (leave-one-class-out)")
    log("=" * 74)
    log("v4 본 실험의 '미지의 항원' 분할은 항원 '묶음'만 통제했다.")
    log("시험 항원의 종류는 100% 학습에도 있었다 (묶음 872개 vs 종류 10개이므로 불가피).")
    log("여기서는 종류 하나를 전부 떼고, 그 종류를 한 번도 본 적 없는 모델로 시험한다.")
    log("")

    classes = [c for c in sorted(set(ag_class.tolist()))
               if c != "Other" and int((ag_class == c).sum()) >= MIN_CLASS_PAIRS]
    log(f"대상 항원 종류 {len(classes)}개 (쌍 {MIN_CLASS_PAIRS}개 이상, 'Other' 제외)")
    log("")
    log(f"{'떼어낸 항원 종류':22s} {'시험 쌍':>8s} {'학습 쌍':>8s} "
        f"{'AUC':>14s} {'항체만':>8s} {'항원만':>8s}")
    log("-" * 74)

    out_rows = []
    for held in classes:
        test_index = np.where(ag_class == held)[0]
        train_index = np.where(ag_class != held)[0]
        if len(test_index) < MIN_CLASS_PAIRS:
            continue

        aucs, ab_only, ag_only, unmatched = [], [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            tr_partner, tr_bad = make_negatives_cluster_only(
                ag_cluster[train_index], rng)
            te_partner, te_bad = make_negatives_cluster_only(
                ag_cluster[test_index], rng)
            unmatched.append(te_bad)

            def assemble(index, partner, ab_block, ag_block, cross=True):
                ab = ab_block[index]
                blocks = []
                for neg in (False, True):
                    idx = index[partner] if neg else index
                    parts = [ab, ag_block[idx]]
                    if cross:
                        parts.append(cross_product(ab_small[index],
                                                   ag_small[idx]))
                    blocks.append(np.hstack(parts))
                features = np.vstack(blocks)
                labels = np.concatenate([np.ones(len(index)),
                                         np.zeros(len(index))])
                return features, labels

            def run(ab_block, ag_block, kind="gbm", cross=True):
                x_tr, y_tr = assemble(train_index, tr_partner, ab_block,
                                      ag_block, cross)
                x_te, y_te = assemble(test_index, te_partner, ab_block,
                                      ag_block, cross)
                scaler = StandardScaler().fit(x_tr)
                x_tr, x_te = scaler.transform(x_tr), scaler.transform(x_te)
                model = (HistGradientBoostingClassifier(max_iter=150,
                                                        random_state=seed)
                         if kind == "gbm"
                         else LogisticRegression(max_iter=3000, n_jobs=-1))
                model.fit(x_tr, y_tr)
                return float(roc_auc_score(y_te,
                                           model.predict_proba(x_te)[:, 1]))

            aucs.append(run(ab_phys, ag_phys))
            ab_only.append(run(ab_phys, np.zeros_like(ag_phys),
                               kind="logreg", cross=False))
            ag_only.append(run(np.zeros_like(ab_phys), ag_phys,
                               kind="logreg", cross=False))

        mean, sd = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
        log(f"{held:22s} {len(test_index):8d} {len(train_index):8d} "
            f"{mean:8.3f}±{sd:.3f} {np.mean(ab_only):8.3f} {np.mean(ag_only):8.3f}")
        out_rows.append({
            "held_out_class": held,
            "n_test_pairs": int(len(test_index)),
            "n_train_pairs": int(len(train_index)),
            "mean_roc_auc": round(mean, 4),
            "sd_roc_auc": round(sd, 4),
            "antibody_only_auc": round(float(np.mean(ab_only)), 4),
            "antigen_only_auc": round(float(np.mean(ag_only)), 4),
            "unconstrained_negatives_test": round(float(np.mean(unmatched)), 1),
        })

    write_csv(RESULTS / "trackA_v4_holdout_class.csv",
              ["held_out_class", "n_test_pairs", "n_train_pairs",
               "mean_roc_auc", "sd_roc_auc", "antibody_only_auc",
               "antigen_only_auc", "unconstrained_negatives_test"], out_rows)

    # ------------------------------------------------- 해석
    means = [r["mean_roc_auc"] for r in out_rows]
    log("")
    log("=" * 74)
    log("[해석]")
    log("=" * 74)
    log(f"  떼어낸 종류 {len(out_rows)}개의 AUC 평균 {np.mean(means):.3f} "
        f"(최저 {min(means):.3f} / 최고 {max(means):.3f})")
    above = sum(1 for m in means if m > 0.55)
    log(f"  0.55 를 넘은 종류: {above}/{len(means)}개")
    log("")
    log(f"  참고 — v4 본 실험 '미지의 항원'(묶음만 통제) AUC 0.646")
    if np.mean(means) > 0.6:
        log("  -> 종류를 통째로 떼어도 비슷하게 유지된다.")
        log("     '처음 보는 항원 집단'에도 일반화한다고 말할 수 있다.")
    elif np.mean(means) > 0.55:
        log("  -> 종류를 통째로 떼면 성능이 내려가지만 찍기보다는 높다.")
        log("     일반화는 하지만, 본 실험의 0.646 중 일부는 '같은 항원 집단을")
        log("     이미 봤다'는 데서 온 것이다. 주장을 그만큼 약하게 적어야 한다.")
    else:
        log("  -> 종류를 통째로 떼면 찍기와 구분되지 않는다.")
        log("     v4 가 보인 것은 '같은 항원 집단 안에서의 일반화'까지이고,")
        log("     처음 보는 병원체로는 일반화하지 못한다. 이것을 결론으로 적는다.")
    log("")
    log("  ※ 한계: 시험 세트가 한 종류뿐이라 음성을 같은 종류 안에서 섞었다.")
    log("    같은 항원 집단의 다른 변이체끼리 섞은 음성은 실제로 결합할 수 있어")
    log("    본 실험보다 거짓 음성 비율이 높다. 그만큼 AUC 가 낮게 나올 수 있다.")

    # ------------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r["held_out_class"] for r in out_rows]
    x = np.arange(len(names))
    ax.bar(x, [r["mean_roc_auc"] for r in out_rows],
           yerr=[r["sd_roc_auc"] for r in out_rows], capsize=4,
           color="#55A868", label="held-out antigen class (GBM + cross)")
    ax.plot(x, [r["antibody_only_auc"] for r in out_rows], "o--",
            color="#4C72B0", label="antibody only (control)")
    ax.plot(x, [r["antigen_only_auc"] for r in out_rows], "s--",
            color="#DD8452", label="antigen only (control)")
    ax.axhline(0.5, color="k", ls="--", lw=1.2, label="chance (0.500)")
    ax.axhline(0.646, color="#C44E52", ls=":", lw=1.5,
               label="v4 main result, antigen clusters held out (0.646)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("ROC-AUC (mean of 3 seeds)")
    ax.set_ylim(0.3, 1.0)
    ax.set_title("Leave-one-antigen-class-out: does it generalize to an unseen pathogen?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig9_holdout_class_v4.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v4_holdout.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
