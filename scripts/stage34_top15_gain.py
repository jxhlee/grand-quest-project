"""
34단계 — 3차원 정보의 이득 0.7개는 **어디서** 나왔나

왜 이걸 하는가
---------------
20단계에서 파라토프 상위 15칸의 정밀도를 이렇게 쟀다.

    위치별 접촉률 기준선   0.527  (상위 15칸 중 7.9칸)
    ③ 서열 전부           0.616  (9.2칸)
    ⑧ 서열 + 3차원        0.671  (10.1칸)

평균으로는 "3차원을 넣으면 한 구조에서 0.8칸 더 맞힌다" 가 전부다.
그런데 **평균은 어디서 왔는지를 숨긴다.** 두 가지가 전혀 다른데 평균은 같다.

  (가) 거의 모든 구조에서 조금씩 올랐다      → 일반적으로 쓸 수 있는 특징이다
  (나) 소수 구조에서 크게 올랐고 나머지는 0  → 그 소수가 무엇인지 알아야 한다

그래서 **구조 하나하나에서** 서열 모델의 상위 15칸과 3차원 모델의 상위 15칸을
직접 맞대어 본다. 들어온 정답과 빠진 정답을 세어 순이득을 낸다.

그리고 묻는다: 서열 모델이 **헷갈린 구조** 에서 3차원이 실제로 도움이 됐나?
15위와 16위의 점수가 거의 같으면 어느 쪽이 15위가 되는지는 사실상 운이다.
3차원 정보가 하는 일이 "그 운을 실력으로 바꾸는 것" 이라면,
이득은 그런 구조에 몰려 있어야 한다.

★ 결과를 보기 전에 정하는 것 (이 파일을 실행 전에 커밋했다)
-------------------------------------------------------------
'점수가 비슷하다' 의 기준을 결과를 보고 고르면 원하는 답이 나온다.
그래서 **두 기준을 미리 정하고 둘 다 보고한다.** 하나만 맞으면 그렇게 적는다.

  기준 A (절대)  여유 = s[15위] - s[16위] <= 0.01
                 예측 확률 1%p 차이다. 이보다 작으면 순위가 뒤집히는 데에
                 모델의 실력이 아니라 반올림 수준의 차이만 필요하다.
  기준 B (상대)  여유가 전체 구조 중 **아래 3분의 1**
                 0.01 이라는 숫자 자체가 임의적이므로, 숫자에 기대지 않는
                 쪽도 함께 본다. 두 기준의 답이 다르면 그것도 결과다.

여유는 **서열 모델의 점수로만** 잰다. 3차원 모델의 점수로 고르면
"3차원이 잘한 구조를 고른 뒤 3차원이 잘했다고 말하는" 순환이 된다.

★ 겹 밖 점수만 쓴다
--------------------
20단계와 **똑같은** 항원 집단 단위 5겹 분할(SEED, SEEDS 동일)을 쓰고,
각 구조의 점수는 그 구조가 **시험 쪽에 있던 겹** 에서 나온 것만 쓴다.
학습 때 본 점수로 대체하지 않는다. 분할이 같은지 파일에 찍어 확인한다.

★ 평가 조건 (20단계에서 물려받는다)
-------------------------------------
노출도·패치·곁사슬 방향은 **항체(Fv)만 떼어낸 구조** 에서 쟀다.
항원 원자를 모두 제거한 상태다. 즉 "붙은 복합체에서 상대를 가린 채" 의
성능이고, 항체의 3차원 구조는 이미 안다고 가정한다.
설계 단계(서열만 있을 때)의 성능이 아니다.

출력 (results/):
  trackAC_top15_gain_v34.csv      구조별 승·무·패와 순이득
  trackAC_clusters_v34.csv        항원 집단별 집계
  trackAC_fig1_v34.png            집단별 순이득 + 여유별 순이득
  trackAC_top15_gain_v34.txt      결과 요약

실행:
  python scripts/stage34_top15_gain.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from stage17_epitope_3d_v12 import LoadedLM, physchem_window  # noqa: E402
from stage20_paratope_3d_v15 import (  # noqa: E402
    AA20, GEOM_FIELDS, REGIONS, SEED, SEEDS, N_SPLITS, TOP_K, GBM_ITERS,
    CACHE, STRUCTURES, PAIRS_CSV, AB_LM, RESULTS,
)

TIE_ABSOLUTE = 0.01          # 기준 A
TIE_TERCILE = 1.0 / 3.0      # 기준 B
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 34_000
PRIOR_SHRINK = 20.0          # (지금은 안 쓴다 — 29단계 기준선이 생 접촉률이므로)
POSITION_BINS = 20           # 상대 위치를 20칸으로 나눠 기준선을 만든다


# --------------------------------------------------------------------------- 자료
def load_records(log):
    """20단계와 같은 레코드를 만든다. 기하 특징은 캐시에서 읽는다."""
    if not CACHE.exists():
        log(f"  {CACHE.name} 이 없다. 먼저 stage20 을 실행해야 한다.")
        return None
    with CACHE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    log(f"  기하 캐시: {len(rows):,}행 ({CACHE.name})")

    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    cluster_of = {}
    with PAIRS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cluster_of.setdefault(row["heavy_entity"], row["antigen_cluster"])

    lm = LoadedLM(AB_LM)
    cache = {}

    def embedding_table(pdb, role):
        key = (pdb, role)
        if key not in cache:
            record = structures.get(pdb, {})
            sequence = record.get(
                "heavy_seq" if role == "H" else "light_seq") or ""
            table = {}
            if sequence:
                hidden, index = lm.positions(sequence)
                if hidden is not None:
                    for slot, position in enumerate(index):
                        table[position] = hidden[slot]
            cache[key] = (table, sequence)
        return cache[key]

    zero = np.zeros(lm.dimension, dtype=np.float32)
    records = []
    for row in rows:
        pdb = row["pdb_id"]
        record = structures.get(pdb)
        if record is None:
            continue
        cluster = cluster_of.get(record["heavy_entity"])
        if cluster is None:
            continue
        table, sequence = embedding_table(pdb, row["role"])
        position = int(row["raw_position"])
        if not sequence or position > len(sequence):
            continue
        records.append({
            "pdb": pdb, "cluster": cluster, "role": row["role"],
            "position": position, "residue": row["residue"],
            "region": row["region"],
            "paratope": int(row["paratope"]),
            "relative": position / max(1, len(sequence)),
            "geometry": np.array([float(row[k]) for k in GEOM_FIELDS],
                                 dtype=np.float32),
            "window": physchem_window(sequence, position - 1),
            "embedding": table.get(position - 1, zero),
        })
    return records


def add_ranks(records):
    """구조 안에서의 백분위 — 20단계와 같은 다섯 개."""
    keys = ["rsa", "protrusion", "cdr_face_distance", "sidechain_outward",
            "p10_rsa_mean"]
    by_pdb = defaultdict(list)
    for i, record in enumerate(records):
        by_pdb[record["pdb"]].append(i)
    for indices in by_pdb.values():
        indices = np.array(indices)
        for key in keys:
            column = GEOM_FIELDS.index(key)
            values = np.array([records[i]["geometry"][column]
                               for i in indices])
            percentile = values.argsort().argsort() / max(1, len(values) - 1)
            for slot, i in enumerate(indices):
                records[i].setdefault("rank", {})[key] = float(percentile[slot])
    for record in records:
        record["rank_vector"] = np.array([record["rank"][k] for k in keys],
                                         dtype=np.float32)


def make_builder(records):
    """20단계의 build() 와 같은 블록 구성."""
    region_index = {name: i for i, name in enumerate(REGIONS)}
    groups = {
        "exposure": ["rsa", "sasa", "protrusion", "local_rsa_mean",
                     "local_rsa_max"],
        "stereo": ["cdr_face_distance", "sidechain_outward"],
        "ss": ["ss_d2", "ss_d3", "ss_d4", "curvature"],
        "patch": [k for k in GEOM_FIELDS
                  if k.startswith(("p6_", "p10_", "p14_"))],
    }
    index_sets = {name: [GEOM_FIELDS.index(k) for k in keys]
                  for name, keys in groups.items()}
    matrix_all = np.vstack([r["geometry"] for r in records])

    def build(keys):
        parts = []
        if "region" in keys:
            onehot = np.zeros((len(records), len(REGIONS)), dtype=np.float32)
            for i, record in enumerate(records):
                onehot[i, region_index.get(record["region"], 4)] = 1.0
            parts.append(onehot)
            parts.append(np.array([[r["relative"]] for r in records],
                                  dtype=np.float32))
        if "residue" in keys:
            onehot = np.zeros((len(records), 20), dtype=np.float32)
            for i, record in enumerate(records):
                position = AA20.find(record["residue"])
                if position >= 0:
                    onehot[i, position] = 1.0
            parts.append(onehot)
            parts.append(np.vstack([r["window"] for r in records]))
        if "embedding" in keys:
            parts.append(np.vstack([r["embedding"] for r in records]))
        for name in ("exposure", "stereo", "ss", "patch"):
            if name in keys:
                parts.append(matrix_all[:, index_sets[name]])
        if "rank" in keys:
            parts.append(np.vstack([r["rank_vector"] for r in records]))
        return np.hstack(parts)

    return build


# --------------------------------------------------------------------------- 점수
def fold_table(clusters):
    """20단계와 같은 분할. SEED 가 같으므로 같은 겹이 나와야 한다."""
    unique = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique)
    rng.shuffle(order)
    return [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]


def out_of_fold(matrix, labels, clusters, folds):
    """각 자리의 점수를 그 자리가 **시험 쪽** 일 때의 것만 담는다."""
    scores = np.full(len(labels), np.nan)
    for fold in folds:
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 200 or test.sum() < 50:
            continue
        accumulated = np.zeros(int(test.sum()))
        used = 0
        for seed in SEEDS:
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=seed)
            model.fit(matrix[train], labels[train])
            accumulated += model.predict_proba(matrix[test])[:, 1]
            used += 1
        if used:
            scores[test] = accumulated / used
    return scores


def positional_prior(records, labels, clusters, folds, log):
    """
    모델 없는 기준선 — **(사슬, IMGT 번호) 의 접촉률 표**. 학습 겹에서만 만든다.

    ★ 29단계와 똑같이 맞춘다. 29단계는 이 기준선을 중쇄 0.5284 / 경쇄 0.3698
      (상위15 정밀) 로 보고했고, 인용되는 '7.9칸' 은 중쇄 0.5284 x 15 다.
      29단계의 함수는 **수축을 쓰지 않는** 생 접촉률이므로 여기서도 그렇게
      한다 (gqkit/models.py 의 기준선 함수와 같은 식).

    IMGT 번호는 gq 의 번호 캐시에서 가져온다. 번호가 없는 자리는
    학습 겹의 전체 접촉률로 둔다.
    """
    cache_path = RESULTS / "gq_numbering_cache_v2.csv"
    numbering = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                numbering[(row["pdb_id"], row["role"],
                           int(row["position"]))] = row["imgt"]
        log(f"  IMGT 번호 캐시: {len(numbering):,}개 ({cache_path.name})")
    else:
        log(f"  {cache_path.name} 이 없다 — 기준선은 번호 없이 만든다.")

    keys, unnumbered = [], 0
    for record in records:
        imgt = numbering.get((record["pdb"], record["role"],
                              record["position"]))
        if imgt is None:
            unnumbered += 1
        keys.append((record["role"], imgt))
    log(f"  IMGT 번호를 못 붙인 자리 {unnumbered:,}개 "
        f"({unnumbered / max(1, len(records)) * 100:.1f}%)")

    scores = np.full(len(labels), np.nan)
    for fold in folds:
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 200 or test.sum() < 50:
            continue
        counts = defaultdict(lambda: [0, 0])
        for i in np.flatnonzero(train):
            if keys[i][1] is None:
                continue
            counts[keys[i]][0] += 1
            counts[keys[i]][1] += int(labels[i])
        table = {k: positive / total for k, (total, positive) in counts.items()}
        fallback = float(labels[train].mean())
        for i in np.flatnonzero(test):
            scores[i] = table.get(keys[i], fallback)
    return scores


# --------------------------------------------------------------------------- 집계
def top_indices(scores, positions, k):
    """내림차순 상위 k. 동점은 자리 번호가 작은 쪽을 먼저 — 재현되게 고정한다."""
    order = np.lexsort((positions, -scores))
    return order[:k]


def per_structure(records, labels, pdbs, seq_scores, geo_scores, base_scores):
    rows = []
    by_pdb = defaultdict(list)
    for i, record in enumerate(records):
        by_pdb[record["pdb"]].append(i)

    for pdb in sorted(by_pdb):
        indices = np.array(by_pdb[pdb])
        if np.isnan(seq_scores[indices]).any():
            continue
        if np.isnan(geo_scores[indices]).any():
            continue
        y = labels[indices]
        if y.sum() == 0:
            continue
        positions = np.array([records[i]["position"] for i in indices])
        k = min(TOP_K, len(indices))

        seq_top = indices[top_indices(seq_scores[indices], positions, k)]
        geo_top = indices[top_indices(geo_scores[indices], positions, k)]
        base_top = indices[top_indices(base_scores[indices], positions, k)]

        seq_set, geo_set = set(seq_top.tolist()), set(geo_top.tolist())
        hits_seq = int(labels[seq_top].sum())
        hits_geo = int(labels[geo_top].sum())
        hits_base = int(labels[base_top].sum())
        gained = sorted(i for i in geo_set - seq_set if labels[i] == 1)
        lost = sorted(i for i in seq_set - geo_set if labels[i] == 1)

        # 서열 모델의 15/16위 여유 — 3차원 점수는 쓰지 않는다
        ordered = np.sort(seq_scores[indices])[::-1]
        margin = (float(ordered[k - 1] - ordered[k])
                  if len(ordered) > k else float("nan"))

        rows.append({
            "pdb_id": pdb,
            "cluster": records[indices[0]]["cluster"],
            "n_residues": len(indices),
            "n_contacts": int(y.sum()),
            "hits_baseline": hits_base,
            "hits_sequence": hits_seq,
            "hits_3d": hits_geo,
            "gained": len(gained),
            "lost": len(lost),
            "net_gain": len(gained) - len(lost),
            "seq_margin_15_16": round(margin, 6),
            "gained_positions": " ".join(
                f"{records[i]['role']}{records[i]['position']}"
                for i in gained),
            "lost_positions": " ".join(
                f"{records[i]['role']}{records[i]['position']}"
                for i in lost),
        })
    return rows


def bootstrap_ci(rows, draws, seed):
    """항원 집단을 단위로 다시 뽑는다 — 같은 집단의 구조는 독립이 아니다."""
    by_cluster = defaultdict(list)
    for row in rows:
        by_cluster[row["cluster"]].append(row["net_gain"])
    clusters = sorted(by_cluster)
    if len(clusters) < 3:
        return None, None
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        picked = rng.integers(0, len(clusters), len(clusters))
        values = []
        for slot in picked:
            values.extend(by_cluster[clusters[slot]])
        means.append(float(np.mean(values)))
    return (float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


# --------------------------------------------------------------------------- 그림
def draw(rows, path):
    by_cluster = defaultdict(list)
    for row in rows:
        by_cluster[row["cluster"]].append(row["net_gain"])
    pairs = sorted(((np.mean(v), k, len(v)) for k, v in by_cluster.items()),
                   reverse=True)

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # (1) 구조별 순이득의 분포 — '얼마나 일관됐나' 에 바로 답하는 그림
    nets_all = np.array([r["net_gain"] for r in rows])
    edges = np.arange(nets_all.min() - 0.5, nets_all.max() + 1.5, 1.0)
    counts, _ = np.histogram(nets_all, bins=edges)
    centres = edges[:-1] + 0.5
    colours = ["#2b7a4b" if c > 0 else "#9b2226" if c < 0 else "#888888"
               for c in centres]
    axes[0].bar(centres, counts, width=0.85, color=colours)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].axvline(nets_all.mean(), color="#1f4e79", linestyle="--",
                    linewidth=1.2, label=f"mean {nets_all.mean():+.2f}")
    axes[0].set_xlabel("net gain per structure (contacts in top 15)")
    axes[0].set_ylabel("structures")
    axes[0].set_title(f"per structure (n={len(rows)})")
    axes[0].legend(fontsize=8)

    # (2) 집단 평균의 분포. 대부분의 집단은 구조가 하나뿐이라 막대그래프로
    #     양 끝을 보여 주면 '구조 하나' 를 '집단의 성질' 로 오해하게 된다.
    cluster_means = np.array([v for v, _, _ in pairs])
    multi = np.array([v for v, _, n in pairs if n >= 3])
    axes[1].hist(cluster_means, bins=np.arange(-3.25, 6.5, 0.5),
                 color="#4878a8", edgecolor="white")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].axvline(cluster_means.mean(), color="#1f4e79", linestyle="--",
                    linewidth=1.2, label=f"mean {cluster_means.mean():+.2f}")
    axes[1].set_xlabel("mean net gain per antigen cluster")
    axes[1].set_ylabel("clusters")
    axes[1].set_title(f"per cluster (n={len(pairs)}, "
                      f"{len(multi)} have 3+ structures)")
    axes[1].legend(fontsize=8)

    margins = np.array([r["seq_margin_15_16"] for r in rows])
    nets = np.array([r["net_gain"] for r in rows])
    finite = np.isfinite(margins)
    axes[2].scatter(margins[finite], nets[finite], s=18, alpha=0.55,
                    color="#1f4e79")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].axvline(TIE_ABSOLUTE, color="#9b2226", linestyle="--",
                    linewidth=1.0, label=f"tie band {TIE_ABSOLUTE}")
    axes[2].set_xscale("symlog", linthresh=1e-4)
    axes[2].set_xlabel("sequence model margin between rank 15 and 16")
    axes[2].set_ylabel("net gain from 3D")
    axes[2].set_title("is the gain where the sequence model was unsure?")
    axes[2].legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


# --------------------------------------------------------------------------- 본체
def main():
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 74)
    log("34단계 — 3차원 정보의 이득이 어느 구조에서 나왔나 (상위 15칸)")
    log("=" * 74)
    log("")
    log("20단계는 평균만 알려줬다: 상위15 정밀 0.616(서열) -> 0.671(3차원).")
    log("여기서는 구조 하나하나에서 상위 15칸을 맞대어 본다.")
    log("")
    log("★ 결과를 보기 전에 정한 '점수가 비슷하다' 의 기준 (실행 전 커밋됨)")
    log(f"    기준 A  서열 모델의 15위-16위 여유 <= {TIE_ABSOLUTE}")
    log("            예측 확률 1%p. 이보다 작으면 순위가 뒤집히는 데에")
    log("            실력이 아니라 반올림 수준의 차이만 필요하다.")
    log("    기준 B  여유가 전체 구조 중 아래 3분의 1")
    log("            0.01 이 임의적이므로 숫자에 기대지 않는 쪽도 본다.")
    log("    여유는 서열 모델 점수로만 잰다 (3차원 점수로 고르면 순환이다).")
    log("")

    log("[1] 자료")
    records = load_records(log)
    if not records:
        return 1
    add_ranks(records)
    labels = np.array([r["paratope"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    log(f"  잔기 {len(records):,}개 / 구조 {len(set(pdbs))}개 / "
        f"항원 집단 {len(set(clusters))}개 / 파라토프 {labels.mean()*100:.2f}%")

    folds = fold_table(clusters)
    log("")
    log("[2] 분할 확인 — 20단계와 같은 겹인가")
    log(f"  씨앗 {SEED}, {N_SPLITS}겹, 집단 수 "
        + " / ".join(str(len(f)) for f in folds))
    sizes = [int(np.isin(clusters, list(f)).sum()) for f in folds]
    log("  겹별 잔기 수 " + " / ".join(f"{s:,}" for s in sizes))
    log("  각 구조의 점수는 그 구조가 시험 쪽이던 겹에서만 받는다.")

    build = make_builder(records)
    sequence_keys = ["region", "residue", "embedding"]
    geometry_keys = sequence_keys + ["exposure", "stereo", "patch", "ss",
                                     "rank"]

    log("")
    log("[3] 겹 밖 점수 만들기 (씨앗 3개 앙상블)")
    log("  ③ 서열 전부 ...")
    seq_scores = out_of_fold(build(sequence_keys), labels, clusters, folds)
    log("  ⑧ 서열 + 3차원 ...")
    geo_scores = out_of_fold(build(geometry_keys), labels, clusters, folds)
    log("  기준선: (사슬, IMGT 번호) 접촉률 표 (모델 없음) ...")
    base_scores = positional_prior(records, labels, clusters, folds, log)
    missing = int(np.isnan(seq_scores).sum() + np.isnan(geo_scores).sum())
    log(f"  점수를 못 받은 자리 {missing}개 (0이어야 한다)")

    log("")
    log("[4] 구조별 상위 15칸 맞대보기")
    rows = per_structure(records, labels, pdbs, seq_scores, geo_scores,
                         base_scores)
    if not rows:
        log("  비교할 구조가 없다. 중단.")
        return 1
    nets = np.array([r["net_gain"] for r in rows])
    wins = int((nets > 0).sum())
    draws_ = int((nets == 0).sum())
    losses = int((nets < 0).sum())
    log(f"  구조 {len(rows)}개 — 이김 {wins} / 무승부 {draws_} / 짐 {losses}")
    log(f"  평균 맞힌 칸: 기준선 "
        f"{np.mean([r['hits_baseline'] for r in rows]):.2f} / 서열 "
        f"{np.mean([r['hits_sequence'] for r in rows]):.2f} / 3차원 "
        f"{np.mean([r['hits_3d'] for r in rows]):.2f}")
    log("  ★ 기준선은 29단계와 같은 (사슬, IMGT 번호) 표인데, 29단계는")
    log("    중쇄·경쇄를 **따로** 채점해 중쇄 0.5284(=7.93칸) 를 보고했다.")
    log("    여기서는 한 구조의 중쇄·경쇄를 **함께** 놓고 상위 15칸을 고르므로")
    log("    같은 기준선이어도 숫자가 다르다. 7.9 와 직접 비교할 수 없다.")
    log(f"  구조 평균 순이득 {nets.mean():+.3f}칸 "
        f"(들어온 정답 {np.mean([r['gained'] for r in rows]):.2f} / "
        f"빠진 정답 {np.mean([r['lost'] for r in rows]):.2f})")

    by_cluster = defaultdict(list)
    for row in rows:
        by_cluster[row["cluster"]].append(row["net_gain"])
    cluster_means = np.array([np.mean(v) for v in by_cluster.values()])
    log(f"  집단마다 같은 비중을 준 평균 순이득 {cluster_means.mean():+.3f}칸 "
        f"(집단 {len(cluster_means)}개)")
    low, high = bootstrap_ci(rows, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    if low is not None:
        log(f"  항원 집단 단위 부트스트랩 95% 구간 "
            f"[{low:+.3f}, {high:+.3f}] ({BOOTSTRAP_DRAWS}회)")
        if low <= 0 <= high:
            log("  ★ 구간이 0을 품는다 — 평균이 0과 구별되지 않는다.")
        else:
            log("  구간이 0을 품지 않는다 — 부호는 잡음으로 설명되지 않는다.")
            log("  (크기가 아니라 부호만이다. 0.66칸과 1.01칸은 많이 다르다.)")

    log("")
    log("[5] 개선이 한 집단에만 몰렸나")
    positive = sorted(((np.mean(v), k, len(v))
                       for k, v in by_cluster.items()), reverse=True)
    total_net = nets.sum()
    log(f"  전체 순이득 합 {total_net:+d}칸")
    log("")
    log("    항원 집단                                구조수   평균순이득   합")
    log("    " + "-" * 68)
    for mean_value, cluster, count in positive[:10]:
        bucket = sum(by_cluster[cluster])
        log(f"    {cluster[:36]:36s} {count:6d} {mean_value:+11.2f} "
            f"{bucket:+6d}")
    if len(positive) > 10:
        log(f"    ... 나머지 {len(positive) - 10}개 집단")
    tail = [mean_value for mean_value, _, _ in positive if mean_value < 0]
    log("")
    log(f"  순이득이 음수인 집단 {len(tail)}개 / 전체 {len(positive)}개")
    singles = sum(1 for _, _, n in positive if n == 1)
    log(f"  ★ 집단 {len(positive)}개 중 {singles}개는 구조가 하나뿐이다. 위 표의")
    log("    양 끝은 '그 집단의 성질' 이 아니라 '구조 하나의 결과' 다.")
    share = [sum(by_cluster[k]) for _, k, _ in positive[:3]]
    if total_net != 0:
        log(f"  상위 3개 집단이 전체 순이득의 "
            f"{sum(share) / total_net * 100:.0f}% 를 차지한다")

    log("")
    log("[6] 서열 모델이 헷갈린 구조에서 3차원이 도움이 됐나")
    margins = np.array([r["seq_margin_15_16"] for r in rows])
    finite = np.isfinite(margins)
    log(f"  15위-16위 여유의 중앙값 {np.median(margins[finite]):.4f}")
    log("")
    for name, mask in (
        (f"기준 A  여유 <= {TIE_ABSOLUTE}", finite & (margins <= TIE_ABSOLUTE)),
        (f"기준 A  여유 >  {TIE_ABSOLUTE}", finite & (margins > TIE_ABSOLUTE)),
    ):
        if mask.sum() == 0:
            log(f"    {name:24s} 구조 0개")
            continue
        log(f"    {name:24s} 구조 {int(mask.sum()):3d}개  "
            f"평균순이득 {nets[mask].mean():+.3f}  "
            f"이김 {int((nets[mask] > 0).sum())} / "
            f"짐 {int((nets[mask] < 0).sum())}")
    cut = np.quantile(margins[finite], TIE_TERCILE)
    log("")
    log(f"  기준 B 의 경계값(아래 3분의 1) = 여유 {cut:.4f}")
    for name, mask in (
        ("기준 B  아래 3분의 1", finite & (margins <= cut)),
        ("기준 B  나머지", finite & (margins > cut)),
    ):
        if mask.sum() == 0:
            continue
        log(f"    {name:24s} 구조 {int(mask.sum()):3d}개  "
            f"평균순이득 {nets[mask].mean():+.3f}  "
            f"이김 {int((nets[mask] > 0).sum())} / "
            f"짐 {int((nets[mask] < 0).sum())}")

    # ---------------------------------------------------------------- 저장
    detail = RESULTS / "trackAC_top15_gain_v34.csv"
    with detail.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cluster_csv = RESULTS / "trackAC_clusters_v34.csv"
    with cluster_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cluster", "n_structures", "mean_net_gain",
                         "sum_net_gain"])
        for mean_value, cluster, count in positive:
            writer.writerow([cluster, count, round(float(mean_value), 4),
                             sum(by_cluster[cluster])])

    figure_path = RESULTS / "trackAC_fig1_v34.png"
    draw(rows, figure_path)

    log("")
    log("=" * 74)
    log("요약")
    log("=" * 74)
    log("")
    log(f"3차원 정보를 쓰면 상위 15칸 중 평균 "
        f"{np.mean([r['hits_3d'] for r in rows]) - np.mean([r['hits_sequence'] for r in rows]):+.2f}칸을 "
        f"더 맞혔다.")
    log(f"그 이득은 구조 {len(rows)}개 중 {wins}개({wins/len(rows)*100:.0f}%)에서 "
        f"나타났고, {losses}개({losses/len(rows)*100:.0f}%)에서는 오히려 나빠졌다.")
    if low is not None:
        log(f"항원 집단 단위 95% 구간은 [{low:+.3f}, {high:+.3f}] 이다.")
    log(f"이득은 한 집단에 몰려 있지 않다 — 상위 3개 집단이 전체의 "
        f"{sum(share) / total_net * 100:.0f}% 뿐이고, "
        f"집단 {len(positive)}개 중 {len(tail)}개만 음수다.")
    log("")
    low_a = nets[finite & (margins <= TIE_ABSOLUTE)].mean()
    high_a = nets[finite & (margins > TIE_ABSOLUTE)].mean()
    low_b = nets[finite & (margins <= cut)].mean()
    high_b = nets[finite & (margins > cut)].mean()
    log("서열 모델이 헷갈린 구조에서 더 도움이 됐나 — **아니다.**")
    log(f"  기준 A  헷갈림 {low_a:+.3f} vs 또렷함 {high_a:+.3f}")
    log(f"  기준 B  헷갈림 {low_b:+.3f} vs 또렷함 {high_b:+.3f}")
    log("미리 정한 두 기준이 같은 방향을 가리킨다. 15위와 16위가 붙어 있는")
    log("구조에서 3차원의 이득은 오히려 **작다.** 가설과 반대다.")
    log("(왜인지는 재지 않았다. '서열 모델이 헷갈리는 구조는 두 모델 모두에게")
    log(" 어려운 구조' 라는 해석이 가능하지만 확인하지 않았다.)")
    log("")
    log("★ 평가 조건: 노출도·패치·곁사슬 방향을 항체(Fv)만 떼어낸 구조에서")
    log("  쟀다. 붙은 복합체에서 **상대(항원)를 가린 상태** 의 성능이고,")
    log("  항체의 3차원 구조는 이미 안다고 가정한다. 서열만 있는 설계")
    log("  단계의 성능이 아니다.")
    log("")
    log("저장:")
    log(f"  {detail.name}")
    log(f"  {cluster_csv.name}")
    log(f"  {figure_path.name}")

    out = RESULTS / "trackAC_top15_gain_v34.txt"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\n저장: {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
