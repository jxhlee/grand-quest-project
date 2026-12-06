"""
33단계 — 한 번도 안 건드린 하이퍼파라미터를 재 본다

왜 이게 남아 있었나
-------------------
`gqkit/models.py` 의 설정은 이것 하나다.

    GBM = dict(max_iter=250, learning_rate=0.08, max_depth=6,
               l2_regularization=1.0)

처음(13단계쯤) 정한 뒤 **32단계까지 그대로 썼다.** 보고서 어디에도 탐색
기록이 없다. 즉 "이 값이 좋다" 는 근거가 **하나도 없다.** 그냥 안 건드렸다.

30·31·32단계에서 세 가지를 재 봤고 가장 큰 것이 AP +0.007 이었다. 남은
마지막 길이 이것이다.

★ 어떻게 재야 하나 — 30단계에서 만든 방법을 쓴다
------------------------------------------------
격자를 훑어 제일 좋은 칸을 집어 "올랐다" 고 쓰면 **시험 데이터로
하이퍼파라미터를 고른 것**이다. 30단계에서 그 편향의 크기를 실제로
쟀다(AP +0.0031). 그래서 여기서도 숫자를 두 개 낸다.

  (가) 격자 전체 — 참고용. **이 중 최고값은 믿을 수 없다.**
  (나) 겹 안에서 고른 값 — 시험 겹마다 **학습 겹만으로** 내부 3겹
       교차검증을 돌려 설정을 고른 뒤 그 겹에 적용한다. **이게 보고할 숫자다.**

그리고 29·31·32단계의 교훈대로 **비교할 잡음을 같은 계산에서** 뽑는다 —
기준 설정을 씨앗 3개로 돌려 AP 범위를 재고, 그것과 차이를 견준다.

만드는 것: results/trackAB_hyperparams_v33.txt (+ .csv)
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
REPORT = RESULTS / "trackAB_hyperparams_v33.txt"
TABLE = RESULTS / "trackAB_hyperparams_v33.csv"

INNER_SPLITS = 3

# 7개만 본다. 차원을 넓히면 격자가 커지고, 커질수록 (나)의 내부 교차검증
# 비용이 선형으로 늘어난다. 각 칸이 "무엇을 묻는가" 를 적어 둔다.
GRID = [
    ("① 기준 (지금 쓰는 값)",        dict(max_iter=250, learning_rate=0.08,
                                      max_depth=6, l2_regularization=1.0)),
    ("② 규제를 10배",              dict(max_iter=250, learning_rate=0.08,
                                      max_depth=6, l2_regularization=10.0)),
    ("③ 느리게·길게",              dict(max_iter=500, learning_rate=0.04,
                                      max_depth=6, l2_regularization=1.0)),
    ("④ 빠르게",                  dict(max_iter=250, learning_rate=0.15,
                                      max_depth=6, l2_regularization=1.0)),
    ("⑤ 얕게 (깊이 4)",            dict(max_iter=250, learning_rate=0.08,
                                      max_depth=4, l2_regularization=1.0)),
    ("⑥ 깊이 제한 없음",            dict(max_iter=250, learning_rate=0.08,
                                      max_depth=None, l2_regularization=1.0)),
    ("⑦ 길게·깊게·규제 강하게",      dict(max_iter=500, learning_rate=0.08,
                                      max_depth=None, l2_regularization=10.0)),
]

_lines = []


def log(text=""):
    print(text)
    _lines.append(text)


def fit(matrix, labels, seed, params):
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(random_state=seed, **params)
    model.fit(matrix, labels)
    return model


def outer(matrix, labels, clusters, params, seeds):
    """항원 집단 5겹. seeds 가 여러 개면 확률을 평균한다."""
    clusters = np.asarray(clusters)
    per_seed = {seed: np.zeros(len(labels)) for seed in seeds}
    ensemble = np.zeros(len(labels))
    for fold in md._folds(clusters):
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 100 or test.sum() < 20:
            continue
        if len(set(labels[train].tolist())) < 2:
            continue
        total = np.zeros(int(test.sum()))
        for seed in seeds:
            model = fit(matrix[train], labels[train], seed, params)
            probability = model.predict_proba(matrix[test])[:, 1]
            per_seed[seed][test] = probability
            total += probability
        ensemble[test] = total / len(seeds)
    return per_seed, ensemble


def nested(matrix, labels, clusters, groups, k, records, task):
    """시험 겹을 보지 않고 겹 안에서 설정을 고른다."""
    clusters = np.asarray(clusters)
    scores = np.zeros(len(labels))
    picks = []
    for n, fold in enumerate(md._folds(clusters), start=1):
        test = np.isin(clusters, list(fold))
        train = ~test
        index = np.where(train)[0]
        inner_clusters = clusters[train]
        unique = sorted(set(inner_clusters))
        rng = np.random.default_rng(md.SEED + n)
        order = list(unique)
        rng.shuffle(order)
        pieces = [set(order[i::INNER_SPLITS]) for i in range(INNER_SPLITS)]

        best, best_ap = GRID[0][0], -1.0
        for title, params in GRID:
            inner = np.zeros(int(train.sum()))
            for piece in pieces:
                hold = np.isin(inner_clusters, list(piece))
                keep = ~hold
                if keep.sum() < 100 or hold.sum() < 20:
                    continue
                model = fit(matrix[index[keep]], labels[index[keep]],
                            md.SEED, params)
                inner[hold] = model.predict_proba(matrix[index[hold]])[:, 1]
            found = md.evaluate(labels[train], inner, groups[train], k=k)
            if found["ap"] > best_ap:
                best_ap, best = found["ap"], title
        params = dict(GRID)[best]
        picks.append(best)
        model_scores = np.zeros(int(test.sum()))
        for seed in md.SEEDS:
            model = fit(matrix[train], labels[train], seed, params)
            model_scores += model.predict_proba(matrix[test])[:, 1]
        scores[test] = model_scores / len(md.SEEDS)
        log(f"      {n}겹 -> 고른 설정: {best}  (내부 AP {best_ap:.4f})")
        records.append({"task": task, "block": "nested_pick",
                        "config": best, "auc": "", "ap": best_ap, "topk": "",
                        "seed_ap_range": ""})
    return scores, picks


def measure(task, matrix, labels, clusters, groups, k, records):
    log("")
    log("    (가) 격자 전체 — ★ 참고용. 이 중 최고값은 믿을 수 없다")
    log("         (시험 점수를 보고 칸을 고르면 선택 편향이 들어간다)")
    log("")
    log(f"    설정                          AUC      AP   상위{k}"
        "   | 씨앗 AP 범위")
    log("    " + "-" * 70)
    grid_scores = {}
    base_noise = 0.0
    for title, params in GRID:
        seeds = md.SEEDS if title == GRID[0][0] else (md.SEED,)
        per_seed, ensemble = outer(matrix, labels, clusters, params, seeds)
        found = md.evaluate(labels, ensemble, groups, k=k)
        grid_scores[title] = found
        spread = ""
        if len(seeds) > 1:
            aps = [md.evaluate(labels, per_seed[s], groups, k=k)["ap"]
                   for s in seeds]
            base_noise = float(np.ptp(aps))
            spread = f"{base_noise:.4f}"
        log(f"    {title:28s} {found['auc']:.4f}  {found['ap']:.4f}  "
            f"{found[f'top{k}_precision']:.4f}   | {spread}")
        records.append({"task": task, "block": "grid", "config": title,
                        "auc": found["auc"], "ap": found["ap"],
                        "topk": found[f"top{k}_precision"],
                        "seed_ap_range": spread})
    log("    " + "-" * 70)
    log("    (①만 씨앗 3개 앙상블 + 범위를 쟀다. 나머지는 씨앗 1개다 —")
    log("     격자는 참고용이므로 비용을 아꼈다.)")

    log("")
    log("    (나) ★ 겹 안에서 고른 값 — 이게 보고할 숫자다")
    log("")
    scores, picks = nested(matrix, labels, clusters, groups, k, records, task)
    final = md.evaluate(labels, scores, groups, k=k)
    base = grid_scores[GRID[0][0]]
    log("")
    log("    " + "-" * 70)
    log(f"    {'① 기준 (씨앗 3개)':26s} AUC {base['auc']:.4f}  "
        f"AP {base['ap']:.4f}  상위{k} {base[f'top{k}_precision']:.4f}")
    log(f"    {'겹 안에서 고른 설정':26s} AUC {final['auc']:.4f}  "
        f"AP {final['ap']:.4f}  상위{k} {final[f'top{k}_precision']:.4f}")
    step = final["ap"] - base["ap"]
    log(f"    {'차이':26s} AUC {final['auc'] - base['auc']:+.4f}  "
        f"AP {step:+.4f}  상위{k} "
        f"{final[f'top{k}_precision'] - base[f'top{k}_precision']:+.4f}")
    log("    " + "-" * 70)
    records.append({"task": task, "block": "nested_final", "config": "",
                    "auc": final["auc"], "ap": final["ap"],
                    "topk": final[f"top{k}_precision"], "seed_ap_range": ""})

    grid_best_title = max(grid_scores, key=lambda t: grid_scores[t]["ap"])
    grid_best = grid_scores[grid_best_title]["ap"]
    log("")
    log(f"    격자 최고: {grid_best_title} (AP {grid_best:.4f})")
    log(f"    겹 안에서 고른 값의 AP: {final['ap']:.4f}")
    log(f"    -> 격자 최고를 보고하면 {grid_best - final['ap']:+.4f} "
        f"부풀려진다 (선택 편향)")
    log("")
    log(f"    차이 {step:+.4f} 대 비교할 잡음(기준 설정의 씨앗 AP 범위) "
        f"{base_noise:.4f}")
    if step > base_noise * 2:
        log("    -> ★ 잡음의 2배를 넘는다. **설정을 바꾸면 오른다.**")
    elif step > base_noise:
        log("    -> 잡음보다 크지만 2배 안이다. **오르되 작다.**")
    elif step > -base_noise:
        log("    -> 잡음 안이다. **차이를 말할 수 없다 — 기본값으로 충분했다.**")
    else:
        log("    -> 잡음 밖으로 내려갔다. **고르기가 오히려 해로웠다.**")
    return base, final, step, base_noise, picks


def main():
    log("=" * 76)
    log("33단계 — 한 번도 안 건드린 하이퍼파라미터를 재 본다")
    log("=" * 76)
    log("")
    log("  GBM = dict(max_iter=250, learning_rate=0.08, max_depth=6,")
    log("             l2_regularization=1.0)")
    log("  이 값을 13단계쯤 정한 뒤 32단계까지 그대로 썼다. 탐색 기록이")
    log("  보고서 어디에도 없다 — '이 값이 좋다' 는 근거가 하나도 없었다.")
    log("")
    log("  30단계에서 만든 '겹 안에서 고르기' 를 써서, 격자 최고값(믿을 수")
    log("  없는 값)과 겹 안에서 고른 값(보고할 값)을 둘 다 낸다.")

    records, summary = [], {}

    log("")
    log("[1] 에피토프")
    rows = md.load_epitope_training(log=lambda s: None, labelling="any_chain")
    md.add_sequence_context(rows)
    matrix = md.epitope_features(rows, use_sequence=True)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    log(f"    잔기 {len(rows):,}개 / 특징 {matrix.shape[1]}개 / "
        f"항원 집단 {len(set(clusters))}개")
    summary["epitope_3d"] = measure("epitope_3d", matrix, labels, clusters,
                                    groups, 25, records)

    log("")
    log("[2] 파라토프")
    rows = md.load_paratope_training(log=lambda s: None)
    md.add_sequence_context(rows)
    matrix = md.paratope_features(rows, use_geometry=True, use_sequence=True)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    log(f"    잔기 {len(rows):,}개 / 특징 {matrix.shape[1]}개 / "
        f"항원 집단 {len(set(clusters))}개")
    summary["paratope_3d"] = measure("paratope_3d", matrix, labels, clusters,
                                     groups, 15, records)

    log("")
    log("=" * 76)
    log("판정")
    log("=" * 76)
    log("")
    for name, (_base, _final, step, noise, picks) in summary.items():
        verdict = ("바꾸면 오른다" if step > noise * 2
                   else "오르되 작다" if step > noise
                   else "말할 수 없다" if step > -noise else "해로웠다")
        log(f"  · {name}: 겹 안에서 고른 값 − 기준 = AP {step:+.4f}, "
            f"잡음 {noise:.4f} -> **{verdict}**")
        unique = sorted(set(picks))
        if len(unique) == 1:
            log(f"    5겹이 전부 같은 설정을 골랐다: {unique[0]}")
        else:
            log(f"    겹마다 다른 설정을 골랐다 ({len(unique)}종류) — "
                f"고르기가 불안정하다는 뜻이다")
            for title in unique:
                log(f"      {picks.count(title)}겹: {title}")
    log("")
    log("말할 수 없는 것")
    log("  · 격자를 7칸만 봤다. 더 넓히면 다른 답이 나올 수 있다. 다만")
    log("    넓힐수록 내부 교차검증 비용이 선형으로 늘고, **격자가 커질수록")
    log("    선택 편향도 커진다** (30단계에서 잰 그 편향이다).")
    log("  · 내부 교차검증은 3겹·씨앗 1개다(시간). 고르기가 흔들린 겹이")
    log("    있다면 그 때문일 수 있다.")
    log("  · 격자의 ①을 빼고는 씨앗 1개로만 쟀다. 격자 표의 칸끼리 비교할")
    log("    때는 잡음(0.004~0.008)을 염두에 둬야 한다.")
    log("")

    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    with TABLE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"저장: {REPORT.name} / {TABLE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
