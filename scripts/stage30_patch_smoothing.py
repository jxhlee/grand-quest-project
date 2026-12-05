"""
30단계 (마지막 개선) — 에피토프 점수를 표면 이웃과 섞어 본다.

왜 이걸 마지막으로 고르나
-------------------------
28단계에서 세 모델의 성능이 이렇게 갈렸다.

    paratope_3d   AUC 0.9404   AP 0.6428
    epitope_3d    AUC 0.7988   AP 0.2553   <- 여기가 약하다

파라토프는 IMGT 라는 공통 좌표가 있어서 자리값만으로 AUC 0.92 가 나오는데,
항원에는 그런 좌표가 없다. 그래서 에피토프 쪽이 실제로 모델이 일하는 곳이고
(모델이 AUC 를 +0.130 올린다), 동시에 아직 약한 곳이다.

가설
----
**에피토프는 흩어진 잔기가 아니라 이어붙은 표면 조각이다.**
그런데 지금 모델은 잔기를 하나씩 **독립적으로** 채점한다. 이웃이 전부
낮은데 혼자 높은 잔기는 거의 틀린 것이고, 이웃까지 같이 높은 잔기는
진짜일 가능성이 높다. 그러면 점수를 공간 이웃과 섞으면 — 외톨이 거짓양성은
눌리고 조각은 강화되어 — AP 와 상위k 가 올라야 한다.

    새 점수(i) = (1 - w) × 점수(i) + w × 평균{점수(j) : |CA_i - CA_j| < R}

18단계가 넣은 패치 특징(6/10/14Å 안의 노출도 평균 등)은 **특징**을 이웃과
섞은 것이고, 이건 **점수**를 섞는 것이다. 모델이 이미 패치 특징을 보고
있으니 아무 이득이 없을 수도 있다. 그래서 재 본다.

★ 이 단계의 두 번째 목적 — 선택 편향을 피하는 방법을 실제로 쓴다
-------------------------------------------------------------
R 과 w 를 격자로 훑어서 제일 좋은 칸을 집어 "AP 가 올랐다" 고 쓰면
**그건 시험 데이터로 하이퍼파라미터를 고른 것**이다. 29단계에서 "잡음을
재기 전에는 차이를 말할 수 없다" 를 배웠는데, 이건 그것의 사촌이다.

그래서 두 숫자를 따로 낸다.
  (가) 격자 전체 — 참고용. **이 중 최고값은 믿을 수 없다.**
  (나) 겹 안에서 고른 값 — 시험 겹을 보지 않고, 학습 겹만으로 내부 교차검증을
       해서 (R, w) 를 고른 뒤 시험 겹에 적용한다. **이게 보고할 숫자다.**

만드는 것: results/trackY_smoothing_v30.txt (+ .csv)
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gqkit import geometry as geo        # noqa: E402
from gqkit import models as md           # noqa: E402

ROOT = HERE.parent
STRUCTURES_DIR = ROOT / "data" / "raw" / "structures"
RESULTS = ROOT / "results"
REPORT = RESULTS / "trackY_smoothing_v30.txt"
TABLE = RESULTS / "trackY_smoothing_v30.csv"

RADII = (6.0, 8.0, 10.0, 12.0)
WEIGHTS = (0.2, 0.4, 0.6, 0.8)
TOP_K = 25

_lines = []


def log(text=""):
    print(text)
    _lines.append(text)


# ------------------------------------------------------------------ 이웃 그래프

def coordinates(rows, log):
    """
    (pdb, 사슬, 위치) -> CA 좌표.

    ★ 처음에 이 함수를 틀리게 썼다. `raw_position` 이 "그 사슬에서 관측된
      잔기를 1부터 센 번호" 라고 **가정했는데**, 18단계를 열어 보니
      `raw_position = reference_index + 1` 이었다 — 항원 **기준 서열**에
      BLOSUM62 정렬로 옮긴 번호다. 구조마다 관측 구간이 다르니 두 번호는
      전혀 다르다.

      가정대로 돌렸을 때 글자 확인 79,937개 중 **51,900개가 어긋났다.**
      그래서 멈췄다. 확인을 안 넣었으면 이웃을 엉뚱한 잔기에서 찾은 채로
      "이웃 섞기는 효과가 없다" 라는 결론이 나왔을 것이다.

      여기서는 18단계와 **같은 정렬**을 다시 해서 번호를 맞춘다.
    """
    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    from stage17_epitope_3d_v12 import map_observed

    records = {}
    with (RESULTS / "trackB2_structures_v2.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            records[row["pdb_id"]] = row

    wanted = defaultdict(set)
    letter_of = {}
    for row in rows:
        wanted[row["pdb"]].add(row["chain"])
        letter_of[(row["pdb"], row["chain"], row["position"])] = row["residue"]

    coords, checked, mismatch = {}, 0, 0
    for n, (pdb, chains) in enumerate(sorted(wanted.items()), start=1):
        path = STRUCTURES_DIR / f"{pdb}.cif"
        record = records.get(pdb)
        if not path.exists() or record is None:
            continue
        reference = record["antigen_seq"]
        if not reference:
            continue
        model = geo.load_model(path)
        for chain_id in chains:
            if chain_id not in model:
                continue
            sequence, residues = geo.chain_sequence(model[chain_id])
            if len(sequence) < 20:          # 18단계와 같은 조건
                continue
            mapping = map_observed(aligner,
                                   reference[:len(sequence) + 50], sequence)
            for residue, reference_index in zip(residues, mapping):
                if reference_index is None or "CA" not in residue:
                    continue
                key = (pdb, chain_id, reference_index + 1)
                expected = letter_of.get(key)
                if expected is None:
                    continue
                found = geo.THREE_TO_ONE.get(
                    residue.get_resname().upper(), "A")
                checked += 1
                if found != expected:
                    mismatch += 1
                    continue
                coords[key] = np.asarray(residue["CA"].coord, dtype=float)
        if n % 50 == 0:
            log(f"      {n}/{len(wanted)} 구조")
    return coords, checked, mismatch


def neighbour_lists(rows, coords, radius):
    """같은 구조·같은 사슬 안에서 radius 안에 있는 이웃의 행 번호."""
    by_chain = defaultdict(list)
    for i, row in enumerate(rows):
        by_chain[(row["pdb"], row["chain"])].append(i)
    out = [[] for _ in rows]
    for indices in by_chain.values():
        usable = [i for i in indices
                  if (rows[i]["pdb"], rows[i]["chain"],
                      rows[i]["position"]) in coords]
        if len(usable) < 2:
            continue
        block = np.array([coords[(rows[i]["pdb"], rows[i]["chain"],
                                  rows[i]["position"])] for i in usable])
        gaps = np.sqrt((((block[:, None, :] - block[None, :, :]) ** 2)
                        .sum(axis=2)))
        close = gaps < radius
        np.fill_diagonal(close, False)
        for local, i in enumerate(usable):
            out[i] = [usable[j] for j in np.where(close[local])[0]]
    return out


def smooth(scores, neighbours, weight):
    out = np.array(scores, dtype=float)
    for i, friends in enumerate(neighbours):
        if friends:
            out[i] = (1.0 - weight) * scores[i] + weight * scores[friends].mean()
    return out


# ------------------------------------------------------------------ 본체

def main():
    log("=" * 76)
    log("30단계 — 에피토프 점수를 표면 이웃과 섞어 본다 (마지막 개선)")
    log("=" * 76)

    log("")
    log("[1] 28단계와 같은 에피토프 학습 데이터를 불러온다")
    rows = md.load_epitope_training(log=lambda s: None,
                                    labelling="any_chain")
    md.add_sequence_context(rows)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    matrix = md.epitope_features(rows, use_sequence=True)
    log(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
        f"특징 {matrix.shape[1]}개 / 양성 {int(labels.sum()):,} "
        f"({labels.mean() * 100:.2f}%)")

    log("")
    log("[2] 기준선 — 섞지 않은 점수 (28단계의 epitope_3d)")
    folds = md._folds(clusters)
    base = md.cross_validate(matrix, labels, clusters, log=lambda s: None)
    base_score = md.evaluate(labels, base, groups, k=TOP_K)
    log(f"    AUC {base_score['auc']:.4f}  AP {base_score['ap']:.4f}  "
        f"상위{TOP_K} {base_score[f'top{TOP_K}_precision']:.4f} "
        f"(기준 {base_score[f'top{TOP_K}_baseline']:.4f})")

    log("")
    log("[3] CA 좌표를 읽어 이웃 그래프를 만든다")
    coords, checked, mismatch = coordinates(rows, log)
    log(f"    좌표를 찾은 자리 {len(coords):,} / 글자 확인 {checked:,}개 중 "
        f"어긋남 {mismatch}개")
    if mismatch > max(10, checked * 0.01):
        log("    ★ 어긋남이 너무 많다 — 위치 정의가 18단계와 다르다는 뜻이다.")
        log("      이웃을 엉뚱한 잔기에서 찾게 되므로 여기서 멈춘다.")
        return 1
    if mismatch:
        log("    (어긋난 자리는 좌표를 넣지 않았다 — 섞이지 않고 원래 점수가 남는다)")
    missing = sum(1 for r in rows
                  if (r["pdb"], r["chain"], r["position"]) not in coords)
    log(f"    좌표가 없어 섞이지 않는 자리 {missing:,}개 "
        f"({missing / len(rows) * 100:.2f}%) — 원래 점수를 그대로 둔다")

    graphs = {}
    for radius in RADII:
        graphs[radius] = neighbour_lists(rows, coords, radius)
        sizes = [len(f) for f in graphs[radius]]
        log(f"    R={radius:>4.1f}Å  이웃 수 평균 {np.mean(sizes):.1f} / "
            f"중앙값 {np.median(sizes):.0f} / 최대 {max(sizes)}")

    log("")
    log("[4] (가) 격자 전체 — ★ 참고용이다. 이 중 최고값은 믿을 수 없다")
    log("        (시험 점수를 보고 칸을 고르는 것이므로 선택 편향이 들어간다)")
    log("")
    header = "    R\\w  " + "".join(f"{w:>9.1f}" for w in WEIGHTS)
    records = []
    for name, metric in (("AP", "ap"),
                         (f"상위{TOP_K}", f"top{TOP_K}_precision")):
        log(f"    [{name}]  기준선 {base_score[metric]:.4f}")
        log(header)
        for radius in RADII:
            cells = []
            for weight in WEIGHTS:
                found = md.evaluate(
                    labels, smooth(base, graphs[radius], weight), groups,
                    k=TOP_K)
                cells.append(found[metric])
                records.append({"block": "grid", "radius": radius,
                                "weight": weight, "metric": metric,
                                "value": found[metric]})
            log(f"    {radius:>4.1f} " +
                "".join(f"{c:>9.4f}" for c in cells))
        log("")

    log("[5] (나) ★ 겹 안에서 고른 값 — 이게 보고할 숫자다")
    log("    각 시험 겹마다: 학습 겹만으로 내부 4겹 교차검증을 돌려 점수를")
    log("    만들고, 그 점수에서 AP 가 가장 높은 (R, w) 를 고른다. 시험 겹은")
    log("    고르는 데 쓰지 않는다. 내부 교차검증은 씨앗 1개만 쓴다(시간).")
    log("")
    nested = np.array(base, dtype=float)
    picks = []
    for n, fold in enumerate(folds, start=1):
        test = np.isin(clusters, list(fold))
        train = ~test
        inner_clusters = clusters[train]
        inner_index = np.where(train)[0]
        inner_unique = sorted(set(inner_clusters))
        rng = np.random.default_rng(md.SEED + n)
        order = list(inner_unique)
        rng.shuffle(order)
        inner_folds = [set(order[i::4]) for i in range(4)]

        inner_scores = np.zeros(int(train.sum()))
        for piece in inner_folds:
            hold = np.isin(inner_clusters, list(piece))
            keep = ~hold
            if keep.sum() < 100 or hold.sum() < 20:
                continue
            model = md._fit(matrix[inner_index[keep]], labels[inner_index[keep]],
                            md.SEED)
            inner_scores[hold] = model.predict_proba(
                matrix[inner_index[hold]])[:, 1]

        # 내부 점수를 전체 길이 벡터에 얹어야 이웃 평균이 맞게 돌아간다
        padded = np.zeros(len(rows))
        padded[inner_index] = inner_scores
        best, best_ap = (RADII[0], WEIGHTS[0]), -1.0
        for radius in RADII:
            for weight in WEIGHTS:
                trial = smooth(padded, graphs[radius], weight)
                found = md.evaluate(labels[train], trial[train],
                                    groups[train], k=TOP_K)
                if found["ap"] > best_ap:
                    best_ap, best = found["ap"], (radius, weight)
        radius, weight = best
        picks.append(best)
        nested[test] = smooth(base, graphs[radius], weight)[test]
        log(f"    {n}겹 -> 고른 값 R={radius:.1f}Å  w={weight:.1f}  "
            f"(내부 AP {best_ap:.4f})")
        records.append({"block": "nested_pick", "radius": radius,
                        "weight": weight, "metric": "inner_ap",
                        "value": best_ap})

    final = md.evaluate(labels, nested, groups, k=TOP_K)
    log("")
    log("    " + "-" * 62)
    log(f"    {'기준선 (섞지 않음)':28s} AUC {base_score['auc']:.4f}  "
        f"AP {base_score['ap']:.4f}  상위{TOP_K} "
        f"{base_score[f'top{TOP_K}_precision']:.4f}")
    log(f"    {'겹 안에서 고른 이웃 섞기':28s} AUC {final['auc']:.4f}  "
        f"AP {final['ap']:.4f}  상위{TOP_K} "
        f"{final[f'top{TOP_K}_precision']:.4f}")
    delta = (final["auc"] - base_score["auc"], final["ap"] - base_score["ap"],
             final[f"top{TOP_K}_precision"]
             - base_score[f"top{TOP_K}_precision"])
    log(f"    {'차이':28s} AUC {delta[0]:+.4f}  AP {delta[1]:+.4f}  "
        f"상위{TOP_K} {delta[2]:+.4f}")
    log("    " + "-" * 62)
    for key, value in zip(("auc", "ap", f"top{TOP_K}_precision"),
                          (final["auc"], final["ap"],
                           final[f"top{TOP_K}_precision"])):
        records.append({"block": "nested_final", "radius": "", "weight": "",
                        "metric": key, "value": value})
        records.append({"block": "baseline", "radius": "", "weight": "",
                        "metric": key, "value": base_score[key]})

    log("")
    log("=" * 76)
    log("판정")
    log("=" * 76)
    log("")
    grid_best = max(r["value"] for r in records
                    if r["block"] == "grid" and r["metric"] == "ap")
    log(f"  · 격자 최고 AP {grid_best:.4f} 대 겹 안에서 고른 AP "
        f"{final['ap']:.4f}.")
    log(f"    격자 최고를 보고하면 실제보다 {grid_best - final['ap']:+.4f} "
        f"부풀려진다. 이게 선택 편향의 크기다.")
    chosen = sorted(set(picks))
    log(f"  · 겹마다 고른 (R, w): {picks}")
    if len(chosen) == 1:
        log("    5겹이 전부 같은 값을 골랐다 — 고르기가 안정적이라는 뜻이다.")
    else:
        log("    겹마다 다른 값을 골랐다 — 이득이 특정 (R, w) 에 달려 있지")
        log("    않다는 뜻이기도 하고, 고르기가 불안정하다는 뜻이기도 하다.")
    if delta[1] > 0.005:
        log(f"  · AP 가 {delta[1]:+.4f} 올랐다. 가설이 맞았다 — 에피토프를")
        log("    조각으로 보는 것이 잔기 하나씩 보는 것보다 낫다.")
    elif delta[1] > 0:
        log(f"  · AP 가 {delta[1]:+.4f} 올랐지만 작다. 18단계 패치 특징이")
        log("    이미 같은 정보를 넣고 있었다는 뜻으로 읽는 것이 맞다.")
    else:
        log(f"  · AP 가 {delta[1]:+.4f} 다. **가설이 틀렸다.** 18단계가 넣은")
        log("    패치 특징(6/10/14Å 안의 노출도·소수성·전하)이 이미 '이웃이")
        log("    어떤가' 를 모델에 알려 주고 있어서, 점수를 또 섞는 것은")
        log("    같은 정보를 두 번 쓰는 것이었다. 결과는 바꾸지 않고 적는다.")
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
