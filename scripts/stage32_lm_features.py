"""
32단계 — 안 썼던 LM 임베딩을 넣으면 오르는가

왜 이걸 재나
------------
30단계 결론에 "필요한 것은 새로운 정보인데 LM 파일은 `.gitignore` 라서
쓸 수 없다" 고 썼다. **거짓이었다.** `v6_antigen_lm.joblib` 은 476 KB 고,
내가 이미 커밋한 `gq_models/` 는 8.1 MB 다. `.gitignore` 의
`results/*.joblib` 한 줄에 걸린 것이고 `gq_models/` 는 이미 예외로 뺐다.
게다가 `stage2_lm_v6_pretrain.py` 는 파이프라인 등록 단계라 25분이면
재생성된다. 즉 **"쓸 수 없다" 가 아니라 "안 썼다"** 였다.

그래서 넣어 보고 재는 것이 맞다.

무엇을 비교하나 — 세 설정
-------------------------
28단계의 모델은 서열을 **아미노산 one-hot 20 + 물리화학 창 8** 로 넣는다.
LM 임베딩 128차원은 **그 자리를 대신할 수도 있고, 더할 수도 있다.**
둘은 다른 질문이므로 셋 다 본다.

  ① 기준 — 지금 쓰는 설정 그대로
  ② ① + LM 128차원          (더하면 오르나)
  ③ ①에서 서열 블록을 빼고 LM  (LM 이 더 좋은 서열 표현인가)

★ 잡음을 같은 계산에서 같이 뽑는다
----------------------------------
29단계에서 "차이를 보고하기 전에 잡음을 재라" 를, 31단계에서 "잡음을
**어디서** 재나도 틀릴 수 있다" 를 배웠다. 그래서 설정마다 씨앗 3개로
따로 돌려 **① 씨앗별 값(= 잡음 범위)** 과 **② 3개 평균 앙상블(= 대표값)**
을 한 번의 계산에서 같이 뽑는다. 앙상블 점수는 겹마다 씨앗 3개의 확률을
평균한 것이므로 28단계의 `cross_validate` 와 같은 뜻이다.

LM 특징의 출처 (18단계와 같게)
------------------------------
  항원: `trackB2_structures_v2.csv` 의 `antigen_seq` 를 LM 에 넣고
        `raw_position - 1` 자리의 은닉층 128차원을 쓴다 (앞 900자만).
  항체: 같은 표의 `heavy_seq` / `light_seq` 를 항체 LM 에 넣고
        `raw_position - 1` 자리를 쓴다.
  창 밖(또는 900자 초과)이면 0 벡터. 18단계가 한 방식 그대로다.

만드는 것: results/trackAA_lm_features_v32.txt (+ .csv)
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

from gqkit import geometry as geo        # noqa: E402
from gqkit import models as md           # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
REPORT = RESULTS / "trackAA_lm_features_v32.txt"
TABLE = RESULTS / "trackAA_lm_features_v32.csv"
ANTIGEN_LM = RESULTS / "v6_antigen_lm.joblib"
ANTIBODY_LM = RESULTS / "v6_antibody_lm.joblib"
TRUNCATE = 900                  # 18단계와 같다
SEEDS = md.SEEDS                # (20261205, 7, 99)

_lines = []


def log(text=""):
    print(text)
    _lines.append(text)


def structures():
    out = {}
    with (RESULTS / "trackB2_structures_v2.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["pdb_id"]] = row
    return out


def embeddings(path, sequence_of, keys, log):
    """
    (키) -> LM 은닉층 128차원.

    `sequence_of` 는 키의 앞부분 -> 서열. `keys` 는 (앞부분, 위치) 꼴.
    18단계와 똑같이 서열 전체를 한 번 통과시키고 위치로 꺼내 쓴다.
    """
    from stage17_epitope_3d_v12 import LoadedLM
    lm = LoadedLM(path)
    cache, missing = {}, 0
    for n, (head, sequence) in enumerate(sorted(sequence_of.items()), start=1):
        if not sequence:
            continue
        hidden, index = lm.positions(sequence[:TRUNCATE])
        if hidden is None:
            continue
        at = {}
        for slot, position in enumerate(index):
            at[position] = hidden[slot]
        cache[head] = at
        if n % 100 == 0:
            log(f"      {n}/{len(sequence_of)} 서열")
    zero = np.zeros(lm.dimension, dtype=np.float32)
    out = np.zeros((len(keys), lm.dimension), dtype=np.float32)
    for i, (head, position) in enumerate(keys):
        found = cache.get(head, {}).get(position - 1)
        if found is None:
            missing += 1
            out[i] = zero
        else:
            out[i] = found
    return out, lm.dimension, missing


def run(matrix, labels, clusters):
    """씨앗별 점수와 3개 평균 앙상블 점수를 한 번에 돌려준다."""
    clusters = np.asarray(clusters)
    per_seed = {seed: np.zeros(len(labels)) for seed in SEEDS}
    ensemble = np.zeros(len(labels))
    for fold in md._folds(clusters):
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 100 or test.sum() < 20:
            continue
        if len(set(labels[train].tolist())) < 2:
            continue
        total = np.zeros(int(test.sum()))
        for seed in SEEDS:
            model = md._fit(matrix[train], labels[train], seed)
            probability = model.predict_proba(matrix[test])[:, 1]
            per_seed[seed][test] = probability
            total += probability
        ensemble[test] = total / len(SEEDS)
    return per_seed, ensemble


def measure(name, configs, labels, clusters, groups, k, records):
    log("")
    log(f"    [{name}]  (씨앗 3개 평균 앙상블 = 대표값)")
    log(f"    설정                              특징     AUC      AP   상위{k}"
        "   | 씨앗 AP 범위")
    log("    " + "-" * 80)
    out = {}
    for title, matrix in configs:
        per_seed, ensemble = run(matrix, labels, clusters)
        found = md.evaluate(labels, ensemble, groups, k=k)
        aps = [md.evaluate(labels, per_seed[s], groups, k=k)["ap"]
               for s in SEEDS]
        spread = float(np.ptp(aps))
        out[title] = (found, spread, aps)
        log(f"    {title:33s} {matrix.shape[1]:>4}  {found['auc']:.4f}  "
            f"{found['ap']:.4f}  {found[f'top{k}_precision']:.4f}"
            f"   | {spread:.4f}")
        records.append({"task": name, "config": title,
                        "features": matrix.shape[1], "auc": found["auc"],
                        "ap": found["ap"],
                        "topk": found[f"top{k}_precision"],
                        "seed_ap_range": spread,
                        "seed_aps": ";".join(f"{a:.4f}" for a in aps)})
    log("    " + "-" * 80)

    titles = [t for t, _ in configs]
    base = out[titles[0]][0]
    noise = max(out[titles[0]][1], out[titles[1]][1])
    for title in titles[1:]:
        found, _spread, _aps = out[title]
        log(f"    {title} − 기준:  AUC {found['auc'] - base['auc']:+.4f}  "
            f"AP {found['ap'] - base['ap']:+.4f}  상위{k} "
            f"{found[f'top{k}_precision'] - base[f'top{k}_precision']:+.4f}")
    step = out[titles[1]][0]["ap"] - base["ap"]
    log("")
    log(f"    ② 의 AP 차이 {step:+.4f} 대 비교할 잡음(①·②의 씨앗 AP 범위 중 "
        f"큰 값) {noise:.4f}")
    if step > noise * 2:
        log("    -> ★ 잡음의 2배를 넘는다. **LM 을 더하면 오른다.**")
    elif step > noise:
        log("    -> 잡음보다 크지만 2배 안이다. **오르되 작다.**")
    elif step > -noise:
        log("    -> 잡음 안이다. **차이를 말할 수 없다.**")
    else:
        log("    -> 잡음 밖으로 내려갔다. **LM 을 더하면 나빠진다.**")
    return out, step, noise


def main():
    log("=" * 80)
    log("32단계 — 안 썼던 LM 임베딩을 넣으면 오르는가")
    log("=" * 80)
    log("")
    log("  30단계 결론에 'LM 은 .gitignore 라서 쓸 수 없다' 고 썼는데 거짓이었다.")
    log("  476 KB 이고 파이프라인 등록 단계로 25분이면 재생성된다.")
    log("  '쓸 수 없다' 가 아니라 '안 썼다' 였으므로, 넣어 보고 잰다.")

    for path in (ANTIGEN_LM, ANTIBODY_LM):
        if not path.exists():
            log("")
            log(f"  ✗ {path.name} 이 없다. 먼저 돌려야 한다:")
            log("      python scripts/stage2_lm_v6_pretrain.py   (약 25분)")
            return 1

    records = []
    record = structures()

    # ------------------------------------------------------------ 에피토프
    log("")
    log("[1] 에피토프")
    rows = md.load_epitope_training(log=lambda s: None, labelling="any_chain")
    md.add_sequence_context(rows)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    log(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
        f"항원 집단 {len(set(clusters))}개")

    log("    항원 LM 통과 중...")
    sequence_of = {pdb: row["antigen_seq"] for pdb, row in record.items()}
    keys = [(r["pdb"], r["position"]) for r in rows]
    lm_block, dimension, missing = embeddings(ANTIGEN_LM, sequence_of, keys,
                                              log)
    log(f"    LM {dimension}차원 / 임베딩을 못 찾아 0 벡터가 된 자리 "
        f"{missing:,}개 ({missing / len(rows) * 100:.2f}%)")
    log("      (앞 900자 밖이거나 창을 못 만든 자리다 — 18단계도 같다)")

    base = md.epitope_features(rows, use_sequence=True)
    no_sequence = np.hstack([
        np.array([[float(r[f]) for f in geo.ANTIGEN_FIELDS] for r in rows],
                 dtype=np.float32),
        np.array([[r["rank_" + key] for key in md.RANK_KEYS] for r in rows],
                 dtype=np.float32)])
    configs = [
        ("① 기준 (28단계 그대로)", base),
        ("② ① + LM 128", np.hstack([base, lm_block])),
        ("③ 서열 블록을 LM 으로 교체", np.hstack([no_sequence, lm_block])),
    ]
    epitope = measure("epitope_3d", configs, labels, clusters, groups, 25,
                      records)

    # ------------------------------------------------------------ 파라토프
    log("")
    log("[2] 파라토프")
    rows = md.load_paratope_training(log=lambda s: None)
    md.add_sequence_context(rows)
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    log(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
        f"항원 집단 {len(set(clusters))}개")

    log("    항체 LM 통과 중...")
    sequence_of = {}
    for pdb, row in record.items():
        for role, key in (("H", "heavy_seq"), ("L", "light_seq")):
            sequence_of[(pdb, role)] = row.get(key) or ""
    keys = [((r["pdb"], r["role"]), r["position"]) for r in rows]
    lm_block, dimension, missing = embeddings(ANTIBODY_LM, sequence_of, keys,
                                              log)
    log(f"    LM {dimension}차원 / 0 벡터가 된 자리 {missing:,}개 "
        f"({missing / len(rows) * 100:.2f}%)")

    base = md.paratope_features(rows, use_geometry=True, use_sequence=True)
    no_sequence = np.hstack([
        md._region_onehot([r["region"] for r in rows]),
        np.array([[float(r["imgt"])] for r in rows], dtype=np.float32),
        np.array([[float(r[f]) for f in geo.ANTIBODY_FIELDS] for r in rows],
                 dtype=np.float32)])
    configs = [
        ("① 기준 (28단계 그대로)", base),
        ("② ① + LM 128", np.hstack([base, lm_block])),
        ("③ 서열 블록을 LM 으로 교체", np.hstack([no_sequence, lm_block])),
    ]
    paratope = measure("paratope_3d", configs, labels, clusters, groups, 15,
                       records)

    # ------------------------------------------------------------ 판정
    log("")
    log("=" * 80)
    log("판정")
    log("=" * 80)
    log("")
    for name, (_out, step, noise) in (("epitope_3d", epitope),
                                      ("paratope_3d", paratope)):
        verdict = ("오른다" if step > noise * 2
                   else "오르되 작다" if step > noise
                   else "말할 수 없다" if step > -noise else "나빠진다")
        log(f"  · {name}: ② − ① 의 AP {step:+.4f}, 씨앗 잡음 {noise:.4f} "
            f"-> **{verdict}**")
    log("")
    log("  ③(서열 블록을 LM 으로 교체)은 'LM 이 더 좋은 서열 표현인가' 를")
    log("  묻는 것이다. ①보다 낮으면 지금 쓰는 one-hot + 물리화학 창이")
    log("  이 과제에서는 LM 임베딩보다 낫다는 뜻이다.")
    log("")
    log("말할 수 없는 것")
    log("  · 이 LM 은 내가 2단계에서 직접 학습시킨 작은 것이다 (은닉 256-128,")
    log("    창 ±8, 표본 60~100만). ESM 같은 큰 모델과 같은 것이 아니다.")
    log("    **'LM 이 도움이 안 된다' 가 아니라 '이 LM 은 도움이 안 된다' 다.**")
    log("  · 씨앗 3개로만 잡음을 쟀다. 29단계에서는 5개를 썼다.")
    log("  · 0 벡터가 된 자리가 있다(앞 900자 밖 등). 그 자리는 LM 특징이")
    log("    없는 것과 같으므로, 전체 이득을 그만큼 과소평가한다.")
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
