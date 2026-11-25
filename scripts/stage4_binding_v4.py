"""
v4 본 실험 — AI가 '항체-항원 결합'을 실제로 학습할 수 있는가.

v1~v3은 항체 서열만 주고 항원 종류를 맞히게 했다. 그 과제로는 결합을 배울 수 없다
(항원이 입력에 없으므로). v4는 과제를 바꾼다:

    입력:  항체 중쇄 가변영역 서열  +  항원 서열
    출력:  이 둘이 실제로 결합한 쌍인가 (1) / 섞어 만든 쌍인가 (0)

────────────────────────────────────────────────────────────────────────
방법을 어떻게 고쳤는가 (v1~v3 대비)

  ① 과제: 항체 -> 항원 분류  =>  (항체, 항원) -> 결합 여부
     항원이 입력에 들어가므로 모델이 '둘의 관계'를 쓸 수 있게 된다.

  ② 음성 만들기: 짝 바꾸기(permutation)
     양성 쌍들끼리 항원만 맞바꿔 음성을 만든다. 그러면 모든 항체와 모든 항원이
     양성 1번·음성 1번씩 나온다. => **한쪽만 보는 모델은 구조적으로 AUC 0.5다.**
     이 보장이 있어야 "0.5를 넘은 만큼은 두 서열의 관계에서 왔다"고 말할 수 있다.
     (같은 항원 묶음·같은 항원 종류끼리는 바꾸지 않는다 — 거짓 음성 방지)

  ③ CDR3 절단 제거: 정렬 12칸이 아니라 원본에서 자른 CDR1/2/3을 쓴다 (v2~v3의 교훈).

  ④ 상호작용 특징: 선형 모델은 [항체특징 | 항원특징] 을 이어 붙이기만 하면
     두 쪽을 따로 채점할 뿐이라 ②의 설계상 0.5를 넘을 수 없다.
     그래서 **항체 기술자 x 항원 기술자의 외적(cross product)** 을 명시적으로 넣는다.
     "이런 성질의 CDR3는 이런 성질의 항원과 맞는다"를 표현할 수 있는 최소 장치다.
     비선형 모델(GBM)은 이어 붙이기만 해도 상호작용을 배울 수 있으므로 함께 비교한다.

  ⑤ 음성 대조 3종을 기본으로 포함 (v3에서 통제의 중요성을 배운 결과):
       · 항체만 보는 모델   -> 0.5 가 나와야 정상
       · 항원만 보는 모델   -> 0.5 가 나와야 정상
       · 라벨 섞기          -> 0.5 가 나와야 정상
     셋 중 하나라도 0.5를 넘으면 설계가 샜다는 뜻이므로 결과를 믿을 수 없다.

  ⑥ 분할을 4가지로 나눠 난이도를 분리 (v3에서 분할이 결과를 좌우함을 배웠다):
       무작위 / 미지의 항체 / **미지의 항원** / 둘 다 미지
     '미지의 항원'이 진짜 시험이다. 학습에서 본 적 없는 항원에 대해 맞히는가 =
     연구 계획서 5단계('새로운 항원에 대한 지속적 학습')의 핵심 질문이기도 하다.

  ⑦ 분할 seed 3개 평균 ± 표준편차로 보고 (v3에서 1회 분할의 흔들림에 속았던 교훈).

★ 한계로 미리 적어둘 것
  이 과제는 '결합하는 쌍 vs 섞은 쌍'을 가리는 것이고, 실제 친화도(Kd)를 맞히는 게
  아니다. 또 음성 쌍은 실험으로 확인된 비결합이 아니라 '다른 항원으로 섞은 것'이다.
  따라서 높은 AUC 는 "결합 가능성을 어느 정도 판별한다"까지만 뜻한다.

출력:
  results/trackA_v4_binding.csv
  results/trackA_v4_controls.csv
  results/trackA_fig8_binding_v4.png
  results/trackA_report_v4.txt

실행:
  python scripts/stage4_binding_v4.py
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
from prepare_pairs_v4 import cluster_antigens  # noqa: E402

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = PATHS["results"]
PAIRS_CSV = PATHS["data_processed"] / "pairs_v4.csv"
SEEDS = (20261125, 20261126, 20261127)

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle 소수성 (물을 싫어하는 정도). 단백질 표면·결합면 성질을 요약한다.
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
AROMATIC = set("FWY")
# 아미노산을 성질로 7묶음으로 줄인다. 항원은 길이가 제각각이라 20종 그대로 쓰면
# 특징이 희석되므로, 성질 단위로 줄여서 3-mer 까지 셀 수 있게 한다.
REDUCED = {}
for group, members in enumerate(["AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C"]):
    for aa in members:
        REDUCED[aa] = str(group)


# ===================================================================== 기술자

def physchem(sequence):
    """서열 하나 -> 성질 요약 7차원. 항체 쪽과 항원 쪽에 같은 함수를 쓴다."""
    if not sequence:
        return np.zeros(7, dtype=np.float32)
    n = len(sequence)
    hydropathy = np.mean([HYDROPATHY.get(c, 0.0) for c in sequence])
    charge = sum(CHARGE.get(c, 0.0) for c in sequence)
    return np.array([
        np.log1p(n),                                        # 길이
        hydropathy,                                         # 평균 소수성
        charge,                                             # 총 전하
        charge / n,                                         # 전하 밀도
        sum(1 for c in sequence if c in AROMATIC) / n,       # 방향족 비율
        sum(1 for c in sequence if c in "GP") / n,           # 유연성 (Gly/Pro)
        sum(1 for c in sequence if c in "ST NQ") / n,        # 극성 비율
    ], dtype=np.float32)


def composition(sequence, alphabet=AA20):
    out = np.zeros(len(alphabet), dtype=np.float32)
    if not sequence:
        return out
    for i, aa in enumerate(alphabet):
        out[i] = sequence.count(aa) / len(sequence)
    return out


def reduced_composition(sequence):
    """7묶음 조성. 항체 쪽과 항원 쪽을 곱해서 상호작용 특징을 만들 때 쓴다."""
    reduced = "".join(REDUCED.get(c, "") for c in sequence)
    return composition(reduced, alphabet="0123456")


def cross_product(left, right):
    """(n, p), (n, q) -> (n, p*q) 외적. '왼쪽 성질 x 오른쪽 성질' 조합."""
    return (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)


# ===================================================================== 음성 만들기

def make_negatives(antigen_cluster, antigen_class, rng, max_tries=40):
    """
    양성 쌍의 항원을 서로 맞바꿔 음성 쌍을 만든다.

    조건: 바꿔 받은 항원은 원래 항원과 **묶음도 종류도 달라야** 한다.
          (같은 항원의 변이체를 받으면 실제로는 결합할 수 있어 거짓 음성이 된다)
    돌려주는 값: partner[i] = i번 항체에게 음성으로 붙일 항원의 인덱스

    구현: 무작위 순열을 만들어 조건을 어긴 자리만 서로 맞교환해 고친다.
    """
    n = len(antigen_cluster)
    partner = rng.permutation(n)
    for _ in range(max_tries):
        bad = [i for i in range(n)
               if antigen_cluster[partner[i]] == antigen_cluster[i]
               or antigen_class[partner[i]] == antigen_class[i]]
        if not bad:
            break
        rng.shuffle(bad)
        for i in bad:
            j = int(rng.integers(n))
            # 서로 맞교환해도 양쪽이 조건을 만족할 때만 바꾼다
            if (antigen_cluster[partner[j]] != antigen_cluster[i]
                    and antigen_class[partner[j]] != antigen_class[i]
                    and antigen_cluster[partner[i]] != antigen_cluster[j]
                    and antigen_class[partner[i]] != antigen_class[j]):
                partner[i], partner[j] = partner[j], partner[i]
    still_bad = [i for i in range(n)
                 if antigen_cluster[partner[i]] == antigen_cluster[i]
                 or antigen_class[partner[i]] == antigen_class[i]]
    return partner, still_bad


# ===================================================================== 분할

def group_split(groups, rng, test_fraction=0.25):
    """묶음 단위로 나눈다. 같은 묶음은 반드시 한쪽에만 들어간다."""
    unique = np.unique(groups)
    rng.shuffle(unique)
    target = int(len(groups) * test_fraction)
    test_groups, count = set(), 0
    for g in unique:
        if count >= target:
            break
        test_groups.add(g)
        count += int((groups == g).sum())
    is_test = np.array([g in test_groups for g in groups])
    return ~is_test, is_test


# ===================================================================== main

def main():
    report = []

    def log(text=""):
        print(text, flush=True)
        report.append(text)

    RESULTS.mkdir(exist_ok=True)
    if not PAIRS_CSV.exists():
        print(f"입력이 없다: {PAIRS_CSV}  (먼저 prepare_pairs_v4.py 실행)")
        return 1

    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    # CDR3 를 못 뽑은 쌍은 항체 쪽 핵심 특징이 없으므로 뺀다 (개수를 기록한다)
    dropped = sum(1 for r in rows if not r["cdr3"])
    rows = [r for r in rows if r["cdr3"]]

    log("=" * 74)
    log("v4 — AI가 항체-항원 결합을 학습할 수 있는가")
    log("=" * 74)
    log(f"결합 쌍 {len(rows)}개 (CDR3 추출 실패 {dropped}개 제외)")
    log(f"  고유 항체 VH {len({r['vh_seq'] for r in rows})}개")
    log(f"  고유 항원    {len({r['antigen_seq'] for r in rows})}개")
    log(f"  항원 묶음    {len({r['antigen_cluster'] for r in rows})}개")

    vh_seqs = [r["vh_seq"] for r in rows]
    cdr1 = [r["cdr1"] for r in rows]
    cdr2 = [r["cdr2"] for r in rows]
    cdr3 = [r["cdr3"] for r in rows]
    ag_seqs = [r["antigen_seq"] for r in rows]
    ag_cluster = np.array([int(r["antigen_cluster"]) for r in rows])
    ag_class = np.array([r["antigen_class"] for r in rows])

    # ------------------------------------------------- 항체 묶음 (누수 통제용)
    log("")
    log("항체를 서열 유사도로 묶는다 (미지의 항체 분할에 쓴다)...")
    unique_vh = sorted(set(vh_seqs))
    vh_cluster_of = dict(zip(unique_vh, cluster_antigens(unique_vh, threshold=0.8)))
    ab_cluster = np.array([int(vh_cluster_of[s]) for s in vh_seqs])
    log(f"  -> 항체 묶음 {len(set(ab_cluster.tolist()))}개")

    # ------------------------------------------------- 고정 특징 (서열에만 의존)
    log("")
    log("특징을 만든다 (원본 CDR 사용 — 정렬 12칸에 의존하지 않는다)")
    ab_phys = np.vstack([np.hstack([physchem(c3), physchem(c1), physchem(c2),
                                    composition(vh)])
                         for c3, c1, c2, vh in zip(cdr3, cdr1, cdr2, vh_seqs)])
    ag_phys = np.vstack([np.hstack([physchem(s), composition(s)])
                         for s in ag_seqs])
    # 외적에 쓸 기술자는 작게 유지한다 (7묶음 조성 + 성질 7 = 14차원씩).
    # 크게 하면 외적 차원이 폭발해서 학습이 안 된다.
    ab_reduced = np.vstack([np.hstack([reduced_composition(c), physchem(c)])
                            for c in cdr3])
    ag_reduced = np.vstack([np.hstack([reduced_composition(s), physchem(s)])
                            for s in ag_seqs])
    log(f"  항체 성질 {ab_phys.shape[1]}차원 / 항원 성질 {ag_phys.shape[1]}차원")
    log(f"  상호작용(외적) {ab_reduced.shape[1]} x {ag_reduced.shape[1]} = "
        f"{ab_reduced.shape[1] * ag_reduced.shape[1]}차원")

    # ------------------------------------------------- 분할 방식 4가지
    REGIMES = {
        "무작위 쌍": None,
        "미지의 항체": ab_cluster,
        "미지의 항원": ag_cluster,
        "둘 다 미지": None,          # 따로 처리
    }

    results = defaultdict(list)
    control_results = defaultdict(list)

    for seed in SEEDS:
        for regime in REGIMES:
            rng = np.random.default_rng(seed)
            n = len(rows)

            if regime == "무작위 쌍":
                shuffled = rng.permutation(n)
                cut = int(n * 0.75)
                train_mask = np.zeros(n, bool)
                train_mask[shuffled[:cut]] = True
                test_mask = ~train_mask
            elif regime == "둘 다 미지":
                tr_a, te_a = group_split(ab_cluster, rng)
                tr_g, te_g = group_split(ag_cluster, rng)
                train_mask, test_mask = tr_a & tr_g, te_a & te_g
            else:
                train_mask, test_mask = group_split(REGIMES[regime], rng)

            train_pos = np.where(train_mask)[0]
            test_pos = np.where(test_mask)[0]
            if len(test_pos) < 50 or len(train_pos) < 200:
                continue

            # --- 음성은 학습/시험 안에서 따로 만든다 (양쪽이 섞이면 누수)
            built = {}
            for name, index in (("train", train_pos), ("test", test_pos)):
                partner, bad = make_negatives(ag_cluster[index], ag_class[index],
                                              rng)
                built[name] = (index, partner, len(bad))

            def assemble(name, ab_block, ag_block, cross=False):
                index, partner, _ = built[name]
                ab = ab_block[index]
                ag_pos = ag_block[index]
                ag_neg = ag_block[index[partner]]
                blocks = []
                for ag in (ag_pos, ag_neg):
                    parts = [ab, ag]
                    if cross:
                        red_ab = ab_reduced[index]
                        red_ag = (ag_reduced[index] if ag is ag_pos
                                  else ag_reduced[index[partner]])
                        parts.append(cross_product(red_ab, red_ag))
                    blocks.append(np.hstack(parts))
                features = np.vstack(blocks)
                labels = np.concatenate([np.ones(len(index)),
                                         np.zeros(len(index))])
                return features, labels

            def run(model_name, ab_block, ag_block, cross, model_kind):
                x_train, y_train = assemble("train", ab_block, ag_block, cross)
                x_test, y_test = assemble("test", ab_block, ag_block, cross)
                scaler = StandardScaler().fit(x_train)
                x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
                if model_kind == "logreg":
                    model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
                else:
                    model = HistGradientBoostingClassifier(max_iter=150,
                                                           random_state=seed)
                model.fit(x_train, y_train)
                proba = model.predict_proba(x_test)[:, 1]
                return (float(roc_auc_score(y_test, proba)),
                        float(accuracy_score(y_test, model.predict(x_test))))

            zeros_ab = np.zeros_like(ab_phys)
            zeros_ag = np.zeros_like(ag_phys)

            configs = [
                ("항체만 (대조)",          ab_phys, zeros_ag, False, "logreg"),
                ("항원만 (대조)",          zeros_ab, ag_phys, False, "logreg"),
                ("이어붙이기 · 선형",       ab_phys, ag_phys, False, "logreg"),
                ("이어붙이기+외적 · 선형",  ab_phys, ag_phys, True,  "logreg"),
                ("이어붙이기 · GBM",       ab_phys, ag_phys, False, "gbm"),
                ("이어붙이기+외적 · GBM",   ab_phys, ag_phys, True,  "gbm"),
            ]
            for name, ab_block, ag_block, cross, kind in configs:
                auc, acc = run(name, ab_block, ag_block, cross, kind)
                results[(regime, name)].append((auc, acc))

            # --- 라벨 섞기 대조 (가장 좋은 설정에서 한 번)
            x_train, y_train = assemble("train", ab_phys, ag_phys, True)
            x_test, y_test = assemble("test", ab_phys, ag_phys, True)
            scaler = StandardScaler().fit(x_train)
            shuffled_y = rng.permutation(y_train)
            model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
            model.fit(scaler.transform(x_train), shuffled_y)
            proba = model.predict_proba(scaler.transform(x_test))[:, 1]
            control_results[(regime, "라벨 섞기 (대조)")].append(
                (float(roc_auc_score(y_test, proba)), 0.0))

            _, _, bad_train = built["train"]
            _, _, bad_test = built["test"]
            control_results[(regime, "거짓음성 가능 쌍")].append(
                (float(bad_train), float(bad_test)))

    # ------------------------------------------------- 보고
    config_order = ["항체만 (대조)", "항원만 (대조)", "이어붙이기 · 선형",
                    "이어붙이기+외적 · 선형", "이어붙이기 · GBM",
                    "이어붙이기+외적 · GBM"]
    regime_order = [r for r in REGIMES
                    if any((r, c) in results for c in config_order)]

    log("")
    log("=" * 74)
    log("[결과] ROC-AUC 평균 ± 표준편차 (분할 seed 3개). 찍기 = 0.500")
    log("=" * 74)
    header = f"{'설정':26s}" + "".join(f"{r:>16s}" for r in regime_order)
    log(header)
    log("-" * 74)

    rows_out = []
    table = {}
    for config in config_order:
        line = f"{config:26s}"
        for regime in regime_order:
            values = results.get((regime, config), [])
            if not values:
                line += f"{'-':>16s}"
                continue
            aucs = [v[0] for v in values]
            mean, sd = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
            table[(regime, config)] = (mean, sd)
            line += f"{mean:>10.3f}±{sd:.3f}"
            rows_out.append({
                "split_regime": regime, "config": config,
                "mean_roc_auc": round(mean, 4), "sd_roc_auc": round(sd, 4),
                "mean_accuracy": round(float(np.mean([v[1] for v in values])), 4),
                "n_seeds": len(values),
            })
        log(line)

    write_csv(RESULTS / "trackA_v4_binding.csv",
              ["split_regime", "config", "mean_roc_auc", "sd_roc_auc",
               "mean_accuracy", "n_seeds"], rows_out)

    # ------------------------------------------------- 대조 점검
    log("")
    log("=" * 74)
    log("[설계 점검] 대조 실험이 0.5 근처로 나오는지 — 하나라도 아니면 결과를 못 믿는다")
    log("=" * 74)
    control_rows = []
    design_ok = True
    for regime in regime_order:
        ab = table.get((regime, "항체만 (대조)"), (float("nan"), 0))[0]
        ag = table.get((regime, "항원만 (대조)"), (float("nan"), 0))[0]
        shuffle_values = control_results.get((regime, "라벨 섞기 (대조)"), [])
        sh = float(np.mean([v[0] for v in shuffle_values])) if shuffle_values else float("nan")
        bad = control_results.get((regime, "거짓음성 가능 쌍"), [(0, 0)])
        bad_train = float(np.mean([v[0] for v in bad]))
        bad_test = float(np.mean([v[1] for v in bad]))
        flags = []
        for name, value in (("항체만", ab), ("항원만", ag), ("라벨섞기", sh)):
            if not np.isnan(value) and abs(value - 0.5) > 0.05:
                flags.append(f"{name} {value:.3f}")
        status = "정상" if not flags else "이상: " + ", ".join(flags)
        if flags:
            design_ok = False
        log(f"  {regime:12s} 항체만 {ab:.3f}  항원만 {ag:.3f}  "
            f"라벨섞기 {sh:.3f}   -> {status}")
        log(f"               (조건 못 맞춘 음성 쌍: 학습 {bad_train:.0f}개 / "
            f"시험 {bad_test:.0f}개)")
        control_rows.append({
            "split_regime": regime,
            "antibody_only_auc": round(ab, 4),
            "antigen_only_auc": round(ag, 4),
            "shuffled_label_auc": round(sh, 4),
            "unconstrained_negatives_train": round(bad_train, 1),
            "unconstrained_negatives_test": round(bad_test, 1),
            "design_ok": "yes" if not flags else "no",
        })

    write_csv(RESULTS / "trackA_v4_controls.csv",
              ["split_regime", "antibody_only_auc", "antigen_only_auc",
               "shuffled_label_auc", "unconstrained_negatives_train",
               "unconstrained_negatives_test", "design_ok"], control_rows)

    # ------------------------------------------------- 해석
    log("")
    log("=" * 74)
    log("[해석]")
    log("=" * 74)
    if not design_ok:
        log("  ★ 대조 실험 중 0.5를 벗어난 것이 있다. 설계가 새고 있으므로")
        log("    아래 수치를 '결합을 배웠다'는 근거로 쓸 수 없다. 원인을 먼저 찾아야 한다.")
    else:
        log("  대조 3종이 모두 0.5 근처다. 설계상 한쪽만 보고는 맞힐 수 없다는 것이")
        log("  수치로 확인됐다. 따라서 아래에서 0.5를 넘는 만큼은 '두 서열의 관계'에서")
        log("  온 것이라고 말할 수 있다.")

    best_per_regime = {}
    for regime in regime_order:
        candidates = [(table[(regime, c)], c) for c in config_order
                      if (regime, c) in table and "대조" not in c]
        if candidates:
            (mean, sd), name = max(candidates)
            best_per_regime[regime] = (name, mean, sd)
            log("")
            log(f"  [{regime}] 가장 좋은 설정: {name}")
            log(f"    ROC-AUC {mean:.3f} ± {sd:.3f}  (찍기 0.500)")

    log("")
    key = "미지의 항원"
    if key in best_per_regime:
        name, mean, sd = best_per_regime[key]
        log(f"  ★ 진짜 시험 — 학습에서 본 적 없는 항원({key}): AUC {mean:.3f} ± {sd:.3f}")
        if mean - 2 * sd > 0.5:
            log("    찍기보다 뚜렷이 높다. 모델이 항원 서열과 항체 서열의 관계를")
            log("    **처음 보는 항원에도 적용**하고 있다는 뜻이다.")
            log("    => v3까지 할 수 없었던 '결합을 배웠다'는 주장을 이제 할 수 있다.")
            log("       (단, '결합 가능성의 판별'까지다. 친화도 예측이 아니다.)")
        else:
            log("    찍기와 구분되지 않는다. 처음 보는 항원으로는 일반화하지 못한다.")
            log("    => 현재 특징(조성·성질 요약)으로는 결합을 배우지 못한다고 보고한다.")
            log("       다음 수단: 단백질 언어 모델 임베딩, 구조(트랙 B)의 접촉 정보.")

    # 선형 vs 외적 — ④가 실제로 필요했는지
    log("")
    log("  [고침 ④ 확인] 상호작용 특징이 실제로 필요했는가")
    for regime in regime_order:
        plain = table.get((regime, "이어붙이기 · 선형"))
        crossed = table.get((regime, "이어붙이기+외적 · 선형"))
        gbm = table.get((regime, "이어붙이기 · GBM"))
        if plain and crossed:
            log(f"    {regime:12s} 선형 이어붙이기 {plain[0]:.3f} -> "
                f"외적 추가 {crossed[0]:.3f}"
                + (f" / GBM {gbm[0]:.3f}" if gbm else ""))
    log("    선형 이어붙이기가 0.5 근처라면 예상대로다 (두 쪽을 따로 채점할 뿐이므로).")
    log("    외적이나 GBM 에서 올라간 만큼이 '관계를 배운 양'이다.")

    # ------------------------------------------------- 그림
    fig, ax = plt.subplots(figsize=(11, 5.5))
    labels_en = {
        "항체만 (대조)": "Antibody only (control)",
        "항원만 (대조)": "Antigen only (control)",
        "이어붙이기 · 선형": "Concat, linear",
        "이어붙이기+외적 · 선형": "Concat + cross, linear",
        "이어붙이기 · GBM": "Concat, GBM",
        "이어붙이기+외적 · GBM": "Concat + cross, GBM",
    }
    regimes_en = {"무작위 쌍": "random pairs", "미지의 항체": "unseen antibody",
                  "미지의 항원": "unseen antigen", "둘 다 미지": "both unseen"}
    x = np.arange(len(config_order))
    width = 0.8 / max(len(regime_order), 1)
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for k, regime in enumerate(regime_order):
        means = [table.get((regime, c), (np.nan, 0))[0] for c in config_order]
        sds = [table.get((regime, c), (np.nan, 0))[1] for c in config_order]
        ax.bar(x + (k - (len(regime_order) - 1) / 2) * width, means, width,
               yerr=sds, capsize=3, label=f"split: {regimes_en[regime]}",
               color=palette[k % len(palette)])
    ax.axhline(0.5, color="k", ls="--", lw=1.2, label="chance (0.500)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels_en[c] for c in config_order], rotation=22,
                       ha="right", fontsize=9)
    ax.set_ylabel("ROC-AUC (mean of 3 splits, bars = 1 SD)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Stage 4 v4: paired (antibody, antigen) binding prediction")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackA_fig8_binding_v4.png", dpi=150)
    plt.close(fig)

    (RESULTS / "trackA_report_v4.txt").write_text("\n".join(report) + "\n",
                                                  encoding="utf-8")
    log("")
    log(f"저장: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
