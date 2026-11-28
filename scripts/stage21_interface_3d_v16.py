"""
21단계 (v16) — 짝짓기 벽을 양쪽 3차원으로 다시 친다

19단계에서 무엇이 막혔나
-------------------------
"항체 i번과 항원 j번이 서로 닿나?" 를 **서열로** 물었더니,
짝짓기를 전혀 모르는 기준선(두 확률의 곱)을 거의 못 이겼다.

    두 확률의 곱           상위20 정밀도 0.405
    양쪽 특징 + 화학적 상보성   상위20 정밀도 0.457  (+0.052)
    화학적 상보성이 더한 몫     AP +0.008  (거의 없음)

이유가 분명했다. **서열에서 i와 j 사이에 쓸 수 있는 관계는 화학적 상보성 하나**다.
전하가 반대인가, 소수성이 맞나 — 그게 전부였고 그건 거의 쓸모가 없었다.

이번에 다른 것
---------------
18단계(항원)와 20단계(항체)에서 양쪽 **3차원 기하**를 이미 계산해뒀다.
형태가 있으면 서열로는 만들 수 없던 **관계 특징**을 만들 수 있다.

  ★ 노출도 궁합      양쪽이 동시에 드러나 있나 (rsa 곱)
  ★ 형태 상보성      한쪽이 튀어나왔고 다른 쪽이 오목한가
                    (항체 protrusion × 항원 (1-protrusion), 반대 조합도)
  ★ 결합면 궁합      항체의 CDR면 거리 × 항원의 노출도 순위
  ★ 패치 성질 궁합    양쪽 10 Å 패치의 전하 곱(반대면 양수), 소수성 곱, 극성 곱
  ★ 곁사슬 방향 궁합   항체 곁사슬이 바깥을 향함 × 항원 노출도
  ★ 순위 곱          구조 내 백분위의 곱 (양쪽 모두 상위권인가)

기준선도 같이 올라간다
-----------------------
기준선은 그대로 **파라토프 확률 × 에피토프 확률**인데, 이번에는 두 모델이
3차원 특징을 쓴다 (파라토프 AP 0.635, 에피토프 AP 0.264).
**기준선이 세졌으므로 그걸 넘어야 진짜 '짝짓기를 배웠다' 가 된다.**
19단계보다 기준선이 높아진 상태에서 비교하는 것이 공정하다.

솔직한 예상
------------
형태 상보성은 **실제 도킹 없이는 근사**다. 두 단백질을 공간에 맞춰 놓지 않고
각자의 돌출·오목 정도만 비교하는 것이므로 진짜 '맞물림' 을 재는 게 아니다.
올라가면 의미가 있고, 안 올라가도 **"도킹 없이는 여기까지"** 라는 경계를
수치로 그은 것이 된다. 어느 쪽이든 기록한다.

입력 (모두 이미 계산해둔 것 — cif 재탐색 없음):
  results/trackO_pairs_v14.csv          19단계 후보 쌍 + 거리
  results/trackP_antibody_geom_v15.csv  20단계 항체 기하
  results/trackN_geometry_v13.csv       18단계 항원 기하
  results/trackB2_structures_v2.csv, data/processed/pairs_v4.csv
  results/v6_antibody_lm.joblib, v6_antigen_lm.joblib

출력 (results/):
  trackQ_results_v16.csv
  trackQ_fig1_v16.png
  trackQ_report_v16.txt

실행:
  python scripts/stage21_interface_3d_v16.py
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

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, HYDRO, CHARGE, VOLUME, AROMATIC, POLAR,
    LoadedLM, physchem_window,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
PAIRS_CACHE = RESULTS / "trackO_pairs_v14.csv"
AB_GEOM = RESULTS / "trackP_antibody_geom_v15.csv"
AG_GEOM = RESULTS / "trackN_geometry_v13.csv"
STRUCTURES = RESULTS / "trackB2_structures_v2.csv"
PAIRS_CSV = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AB_LM = RESULTS / "v6_antibody_lm.joblib"
AG_LM = RESULTS / "v6_antigen_lm.joblib"

SEED = 20261128
N_SPLITS = 5
GBM_ITERS = 200
TOP_K_PAIRS = 20
ANTIGEN_LIMIT = 900
REGIONS = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4", "VL"]


def main():
    for path in (PAIRS_CACHE, AB_GEOM, AG_GEOM, STRUCTURES, PAIRS_CSV):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            print("먼저 stage19 / stage20 / stage18 을 실행하라.")
            return 1
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("21단계 (v16) — 짝짓기 벽을 양쪽 3차원으로 다시 친다")
    log("=" * 70)
    log("")
    log("19단계: 서열로 물었더니 주변부 곱(상위20 0.405)을 거의 못 이겼다(0.457).")
    log("        서열에서 i-j 사이에 쓸 수 있는 관계는 화학적 상보성 하나였고")
    log("        그것이 더한 몫은 AP +0.008 이었다.")
    log("이번엔 양쪽 3차원 기하가 있으므로 형태 기반 관계 특징을 만든다.")
    log("기준선도 3차원 모델로 세워 공정하게 비교한다.")
    log("")

    # ---------------------------------------------- 입력
    log("[1] 이미 계산해둔 것들 불러오기 (cif 재탐색 없음)")
    with AB_GEOM.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        ab_keys = [f for f in reader.fieldnames
                   if f not in ("pdb_id", "role", "raw_position", "residue",
                                "region", "min_distance", "paratope")]
        ab_geometry, ab_region = {}, {}
        for row in reader:
            key = (row["pdb_id"], row["role"], int(row["raw_position"]))
            ab_geometry[key] = np.array([float(row[k]) for k in ab_keys],
                                        dtype=np.float32)
            ab_region[key] = row["region"]
    log(f"  항체 기하: 특징 {len(ab_keys)}개, {len(ab_geometry):,}자리")

    with AG_GEOM.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        ag_keys = [f for f in reader.fieldnames
                   if f not in ("pdb_id", "antigen_chain", "raw_position",
                                "residue")]
        ag_geometry = {}
        for row in reader:
            ag_geometry[(row["pdb_id"], int(row["raw_position"]))] = \
                np.array([float(row[k]) for k in ag_keys], dtype=np.float32)
    log(f"  항원 기하: 특징 {len(ag_keys)}개, {len(ag_geometry):,}자리")

    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    cluster_of = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        cluster_of.setdefault(row["heavy_entity"], row["antigen_cluster"])

    ab_lm, ag_lm = LoadedLM(AB_LM), LoadedLM(AG_LM)
    embeddings = {}

    def embedding_of(pdb, tag):
        key = (pdb, tag)
        if key in embeddings:
            return embeddings[key]
        record = structures.get(pdb, {})
        if tag == "antigen":
            sequence = (record.get("antigen_seq") or "")[:ANTIGEN_LIMIT]
            model = ag_lm
        else:
            sequence = record.get("heavy_seq" if tag == "H" else "light_seq") or ""
            model = ab_lm
        table = {}
        if sequence:
            hidden, index = model.positions(sequence)
            if hidden is not None:
                for slot, position in enumerate(index):
                    table[position] = hidden[slot]
        embeddings[key] = (table, sequence)
        return embeddings[key]

    # ---------------------------------------------- 레코드
    log("")
    log("[2] 후보 쌍에 양쪽 3차원 특징 붙이기")
    zero_ab = np.zeros(ab_lm.dimension, dtype=np.float32)
    zero_ag = np.zeros(ag_lm.dimension, dtype=np.float32)
    ab_at = {k: i for i, k in enumerate(ab_keys)}
    ag_at = {k: i for i, k in enumerate(ag_keys)}

    records, dropped = [], 0
    with PAIRS_CACHE.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pdb = row["pdb_id"]
            record = structures.get(pdb)
            if record is None:
                dropped += 1
                continue
            cluster = cluster_of.get(record["heavy_entity"])
            if cluster is None:
                dropped += 1
                continue
            role = row["ab_role"]
            ab_position = int(row["ab_position"])
            ag_position = int(row["ag_position"])
            ab_g = ab_geometry.get((pdb, role, ab_position))
            ag_g = ag_geometry.get((pdb, ag_position))
            if ab_g is None or ag_g is None:
                dropped += 1
                continue
            ab_table, ab_sequence = embedding_of(pdb, role)
            ag_table, ag_sequence = embedding_of(pdb, "antigen")
            if (not ab_sequence or ab_position > len(ab_sequence)
                    or not ag_sequence or ag_position > len(ag_sequence)):
                dropped += 1
                continue
            records.append({
                "pdb": pdb, "cluster": cluster,
                "contact": int(row["contact"]),
                "role": role,
                "region": ab_region.get((pdb, role, ab_position), "FR3"),
                "ab_letter": ab_sequence[ab_position - 1],
                "ag_letter": ag_sequence[ag_position - 1],
                "ab_relative": ab_position / max(1, len(ab_sequence)),
                "ag_relative": ag_position / max(1, len(ag_sequence)),
                "ab_window": physchem_window(ab_sequence, ab_position - 1),
                "ag_window": physchem_window(ag_sequence, ag_position - 1),
                "ab_emb": ab_table.get(ab_position - 1, zero_ab),
                "ag_emb": ag_table.get(ag_position - 1, zero_ag),
                "ab_geom": ab_g, "ag_geom": ag_g,
            })

    contact = np.array([r["contact"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    log(f"  쓸 수 있는 쌍 {len(records):,}개 (버린 쌍 {dropped:,}개 — 기하 없음)")
    log(f"  접촉 {contact.mean() * 100:.2f}%, 구조 {len(set(pdbs))}개, "
        f"항원 집단 {len(set(clusters))}개")

    # 주변부 라벨
    paratope, epitope = {}, {}
    for record, flag in zip(records, contact):
        a = (record["pdb"], record["role"], record["ab_relative"])
        b = (record["pdb"], record["ag_relative"])
        paratope[a] = max(paratope.get(a, 0), flag)
        epitope[b] = max(epitope.get(b, 0), flag)
    y_paratope = np.array([paratope[(r["pdb"], r["role"], r["ab_relative"])]
                           for r in records])
    y_epitope = np.array([epitope[(r["pdb"], r["ag_relative"])]
                          for r in records])

    # ---------------------------------------------- 3차원 관계 특징
    log("")
    log("[3] ★ 3차원 관계 특징 만들기 — 서열로는 만들 수 없는 것들")

    def relation_block():
        out = np.zeros((len(records), 14), dtype=np.float32)
        for i, record in enumerate(records):
            ab, ag = record["ab_geom"], record["ag_geom"]
            ab_rsa = ab[ab_at["rsa"]]
            ag_rsa = ag[ag_at["rsa"]]
            ab_pro = ab[ab_at["protrusion"]]
            ag_pro = ag[ag_at["protrusion"]]
            ab_face = ab[ab_at["cdr_face_distance"]]
            ab_out = ab[ab_at["sidechain_outward"]]
            ab_patch_h = ab[ab_at["p10_hydro"]]
            ag_patch_h = ag[ag_at["p10_hydro"]]
            ab_patch_c = ab[ab_at["p10_charge"]]
            ag_patch_c = ag[ag_at["p10_charge"]]
            ab_patch_p = ab[ab_at["p10_polar"]]
            ag_patch_p = ag[ag_at["p10_polar"]]
            ab_patch_r = ab[ab_at["p10_rsa_mean"]]
            ag_patch_r = ag[ag_at["p10_rsa_mean"]]
            out[i] = [
                ab_rsa * ag_rsa,                 # 둘 다 드러나 있나
                min(ab_rsa, ag_rsa),             # 덜 드러난 쪽이 병목
                ab_pro * (2.0 - ag_pro),         # 항체 돌출 × 항원 오목
                ag_pro * (2.0 - ab_pro),         # 반대 조합
                ab_pro * ag_pro,                 # 둘 다 돌출
                -ab_face * ag_rsa,               # CDR면에 가까움 × 항원 노출
                ab_out * ag_rsa,                 # 곁사슬 바깥 × 항원 노출
                -ab_patch_c * ag_patch_c,        # 패치 전하가 반대면 양수
                ab_patch_h * ag_patch_h,         # 패치 소수성 궁합
                abs(ab_patch_h - ag_patch_h),
                ab_patch_p * ag_patch_p,         # 패치 극성 궁합
                ab_patch_r * ag_patch_r,         # 패치 노출도 궁합
                ab_rsa + ag_rsa,
                ab_patch_r + ag_patch_r,
            ]
        return out

    def chemical_block():
        """19단계와 같은 화학적 상보성 (비교용)."""
        out = np.zeros((len(records), 8), dtype=np.float32)
        for i, record in enumerate(records):
            a, b = record["ab_letter"], record["ag_letter"]
            ha, hb = HYDRO.get(a, 0.0), HYDRO.get(b, 0.0)
            ca, cb = CHARGE.get(a, 0.0), CHARGE.get(b, 0.0)
            va, vb = VOLUME.get(a, 130.0), VOLUME.get(b, 130.0)
            out[i] = [-ca * cb, ha * hb, abs(ha - hb), (va + vb) / 200.0,
                      abs(va - vb) / 100.0,
                      1.0 if (a in AROMATIC and b in AROMATIC) else 0.0,
                      1.0 if (a in POLAR and b in POLAR) else 0.0,
                      1.0 if (ca != 0.0 and cb != 0.0) else 0.0]
        return out

    region_index = {name: i for i, name in enumerate(REGIONS)}

    def side_block(side):
        if side == "ab":
            onehot = np.zeros((len(records), len(REGIONS)), dtype=np.float32)
            for i, record in enumerate(records):
                onehot[i, region_index.get(record["region"], 4)] = 1.0
            letters = np.zeros((len(records), 20), dtype=np.float32)
            for i, record in enumerate(records):
                at = AA20.find(record["ab_letter"])
                if at >= 0:
                    letters[i, at] = 1.0
            return np.hstack([
                onehot, letters,
                np.vstack([r["ab_window"] for r in records]),
                np.array([[r["ab_relative"]] for r in records],
                         dtype=np.float32),
                np.vstack([r["ab_emb"] for r in records]),
                np.vstack([r["ab_geom"] for r in records]),
            ])
        letters = np.zeros((len(records), 20), dtype=np.float32)
        for i, record in enumerate(records):
            at = AA20.find(record["ag_letter"])
            if at >= 0:
                letters[i, at] = 1.0
        return np.hstack([
            letters,
            np.vstack([r["ag_window"] for r in records]),
            np.array([[r["ag_relative"]] for r in records], dtype=np.float32),
            np.vstack([r["ag_emb"] for r in records]),
            np.vstack([r["ag_geom"] for r in records]),
        ])

    cache = {}

    def build(keys):
        parts = []
        for key in keys:
            if key not in cache:
                cache[key] = {"ab": lambda: side_block("ab"),
                              "ag": lambda: side_block("ag"),
                              "chem": chemical_block,
                              "relation": relation_block}[key]()
            parts.append(cache[key])
        return np.hstack(parts)

    relation = build(["relation"])
    log(f"    관계 특징 {relation.shape[1]}개")
    log("")
    log("    관계 특징이 신호를 담았나 (접촉 쌍 vs 비접촉 쌍 평균)")
    names = ["노출도 곱", "노출도 최소", "항체돌출×항원오목", "항원돌출×항체오목",
             "둘다 돌출", "CDR면 근접×항원노출", "곁사슬바깥×항원노출",
             "패치 전하 반대", "패치 소수성 곱", "패치 소수성 차",
             "패치 극성 곱", "패치 노출도 곱", "노출도 합", "패치노출 합"]
    log("      특징                        접촉       비접촉       차이")
    log("      " + "-" * 54)
    for column, name in enumerate(names):
        values = relation[:, column]
        positive, negative = values[contact == 1].mean(), values[contact == 0].mean()
        log(f"      {name:24s} {positive:9.3f} {negative:11.3f} "
            f"{positive - negative:+10.3f}")

    # ---------------------------------------------- 교차검증
    unique = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique)
    rng.shuffle(order)
    folds = [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]

    def classify(keys, target=None, shuffle=False):
        matrix = build(keys)
        y = contact if target is None else target
        scores = np.zeros(len(records))
        for fold in folds:
            test = np.isin(clusters, list(fold))
            train = ~test
            if train.sum() < 200 or test.sum() < 50:
                continue
            y_train = y[train]
            if shuffle:
                y_train = y_train.copy()
                np.random.default_rng(SEED).shuffle(y_train)
            if len(set(y_train)) < 2:
                continue
            model = HistGradientBoostingClassifier(
                max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
                l2_regularization=1.0, random_state=SEED)
            model.fit(matrix[train], y_train)
            scores[test] = model.predict_proba(matrix[test])[:, 1]
        return scores

    def measure(scores):
        auc = float(roc_auc_score(contact, scores))
        ap = float(average_precision_score(contact, scores))
        precisions = []
        for pdb in sorted(set(pdbs)):
            mask = pdbs == pdb
            y, s = contact[mask], scores[mask]
            if y.sum() == 0:
                continue
            top = np.argsort(-s)[:TOP_K_PAIRS]
            precisions.append(y[top].sum() / min(TOP_K_PAIRS, len(top)))
        return auc, ap, float(np.mean(precisions))

    log("")
    log("[4] 기준선 — 3차원 파라토프 확률 × 3차원 에피토프 확률")
    paratope_scores = classify(["ab"], target=y_paratope)
    epitope_scores = classify(["ag"], target=y_epitope)
    log(f"    파라토프 모델(3D) AUC = "
        f"{roc_auc_score(y_paratope, paratope_scores):.3f}")
    log(f"    에피토프 모델(3D) AUC = "
        f"{roc_auc_score(y_epitope, epitope_scores):.3f}")
    product = paratope_scores * epitope_scores

    log("")
    log("[5] 설정별 성능 (항원 집단 단위 5겹)")
    log("")
    log("    설정                                      AUC      AP    상위20정밀")
    log("    " + "-" * 66)
    rows_out = []

    def add(name, scores):
        auc, ap, precision = measure(scores)
        log(f"    {name:40s} {auc:.3f}  {ap:.3f}   {precision:.3f}")
        rows_out.append({"config": name, "auc": round(auc, 4),
                         "ap": round(ap, 4),
                         "top20_precision": round(precision, 4)})
        return rows_out[-1]

    add("① 파라토프 확률만 (3D)", paratope_scores)
    add("② 에피토프 확률만 (3D)", epitope_scores)
    base = add("③ ★ 기준선: 두 확률의 곱 (3D)", product)
    add("④ 양쪽 특징 (관계 없이)", classify(["ab", "ag"]))
    chem = add("⑤ + 화학적 상보성 (19단계와 같은 것)",
               classify(["ab", "ag", "chem"]))
    full = add("⑥ ★ + 3차원 관계 특징",
               classify(["ab", "ag", "chem", "relation"]))
    add("⑦ 관계 특징만", classify(["relation"]))
    add("대조: 라벨 섞음", classify(["ab", "ag", "chem", "relation"],
                              shuffle=True))

    with (RESULTS / "trackQ_results_v16.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc", "ap", "top20_precision"])
        writer.writeheader()
        writer.writerows(rows_out)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)
    log("")
    log("  19단계(서열)에서는 이랬다:")
    log("    기준선 상위20 0.405 -> 전체 모델 0.457  (+0.052)")
    log("    화학적 상보성이 더한 몫 AP +0.008")
    log("")
    log("  21단계(양쪽 3차원):")
    log(f"    기준선 상위20 {base['top20_precision']:.3f} -> "
        f"전체 모델 {full['top20_precision']:.3f}  "
        f"({full['top20_precision'] - base['top20_precision']:+.3f})")
    log(f"    3차원 관계 특징이 더한 몫: AUC {full['auc'] - chem['auc']:+.3f}, "
        f"AP {full['ap'] - chem['ap']:+.3f}, "
        f"상위20 {full['top20_precision'] - chem['top20_precision']:+.3f}")
    log("")
    d_ap = full["ap"] - base["ap"]
    d_top = full["top20_precision"] - base["top20_precision"]
    relation_ap = full["ap"] - chem["ap"]
    if relation_ap > 0.02 and d_top > 0.08:
        log("  -> **3차원 관계 특징이 기준선을 분명히 넘는다.**")
        log("     형태를 주면 짝짓기에 손이 닿는다. 서열로는 안 됐던 것이다.")
    elif relation_ap > 0.008:
        log("  -> 3차원 관계 특징이 조금 기여한다. 서열 때(AP +0.008)보다는 낫지만")
        log("     기준선을 크게 넘지는 못한다.")
    else:
        log("  -> **3차원 관계 특징도 거의 기여하지 않는다.**")
        log("     형태를 줘도 '어느 잔기가 어느 잔기와 짝인가' 는 안 풀린다.")
        log("     각자의 돌출·오목 정도를 비교하는 것으로는 부족하고,")
        log("     두 단백질을 공간에 실제로 맞춰 놓는 도킹이 필요하다는 뜻이다.")
    log("")
    log(f"  기준선 대비 전체 변화: AP {d_ap:+.3f}, 상위20 {d_top:+.3f}")
    log("  (기준선 자체가 19단계보다 세졌다 — 양쪽 모델이 3차원을 쓴다.")
    log("   따라서 같은 +0.05 라도 19단계보다 어려운 개선이다.)")

    log("")
    log("한계")
    log("  - 형태 상보성은 **실제 도킹이 아니다.** 두 단백질을 공간에 맞춰 놓지 않고")
    log("    각자의 돌출·오목 정도만 비교한다. 진짜 '맞물림' 을 재는 것이 아니다.")
    log("  - 양쪽 구조가 모두 복합체에서 온 것이므로 유도 적합이 섞여 있다.")
    log("    즉 '이미 맞물린 상태' 의 형태를 보고 있다 — 설계 상황보다 유리하다.")
    log("  - 후보 쌍은 접촉 전부 + 비접촉 30배 표본이다. AP 절대값은 이 비율에")
    log("    의존하므로 설정 간 비교만 유효하다.")
    log("  - 여기 파라토프·에피토프 모델 숫자는 예제 집합이 달라 18·20단계 값과")
    log("    직접 비교할 수 없다.")

    # ---------------------------------------------- 그림
    labels_en = ["(1) paratope only", "(2) epitope only",
                 "(3) product baseline (3D)", "(4) both sides",
                 "(5) + chemical comp", "(6) + 3D relation", "(7) relation only",
                 "shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title in ((axes[0], "ap", "AP"),
                           (axes[1], "top20_precision", "top-20 precision")):
        values = [r[key] for r in rows_out]
        colors = (["#4C72B0", "#4C72B0", "#8172B2"] + ["#55A868"] * 4
                  + ["#C44E52"])
        ax.bar(range(len(values)), values, color=colors[:len(values)])
        ax.axhline(rows_out[2][key], color="#8172B2", ls=":", lw=1.4,
                   label="product baseline (3D)")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels_en[:len(values)], rotation=28, ha="right",
                           fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Interface pairing with 3-D geometry on both sides",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackQ_fig1_v16.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackQ_report_v16.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
