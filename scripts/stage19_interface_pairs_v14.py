"""
19단계 (v14) — 파라토프 × 에피토프: 인터페이스 접촉지도 예측

무엇을 묻는가
--------------
지금까지는 한쪽씩 물었다.
  "항체의 이 자리가 항원과 닿나?"   -> 파라토프 예측, AUC 0.927
  "항원의 이 자리가 항체와 닿나?"   -> 에피토프 예측, AUC 0.789 (17~18단계)

이번에는 **짝**을 묻는다.
  "항체의 i번 잔기와 항원의 j번 잔기가 서로 닿나? 거리가 얼마인가?"

★ 이 과제의 핵심 — 날카로운 기준선이 있다
-------------------------------------------
쌍을 맞히는 가장 단순한 방법은 양쪽을 따로 맞혀서 **곱하는 것**이다.

    점수(i, j) = P(i가 파라토프) × P(j가 에피토프)

이 기준선은 **짝짓기에 대해 아무것도 모른다.** 그저 "양쪽 다 끈끈한 자리면
닿을 확률이 높다" 고 말할 뿐이다. 그런데도 꽤 잘 맞을 것이다 —
파라토프 모델이 0.927, 에피토프 모델이 0.789 이니까.

> ## 쌍 모델이 이 곱을 **이기는가**?
> ## 이기면 짝짓기 정보가 서열에 있다는 뜻이고,
> ## 못 이기면 인터페이스는 양쪽의 '끈끈함' 만으로 설명된다는 뜻이다.

어느 쪽이 나와도 말할 거리가 있다. 그리고 이 기준선을 안 두면
"AUC 0.9 가 나왔다" 고 쓰고 끝낼 위험이 있다 — 곱만 해도 0.9 가 나올 수 있다.

짝짓기 정보로 쓸 수 있는 것은 무엇인가
---------------------------------------
3차원 도킹을 하지 않으면, 서열에서 i와 j 사이에 쓸 수 있는 관계는
**화학적 상보성** 하나다 (전하끼리 끌리나, 소수성끼리 맞나, 크기가 맞나).
그래서 이 실험은 사실상 **"화학적 상보성이 주변부 곱에 무엇을 더하는가"** 를 묻는다.
v7 에서 같은 상보성 특징이 결합 예측에는 도움이 안 됐고 파라토프 예측에는
도움이 됐다(AP +0.032). 이번에는 짝 수준에서 시험한다.

정답
-----
cif 파일 290개에서 **잔기쌍 최소 중원자 거리**를 직접 계산한다.
접촉 기준 4.5 Å — 트랙 B2 와 같은 값을 쓴다 (일관성).

후보 쌍 집합
-------------
구조당 잔기쌍이 약 76,000개(합계 2,100만)라 전수는 쓸 수 없다.
구조마다 **접촉 쌍 전부 + 비접촉 쌍 무작위 30배**를 뽑는다.
-> 양성률이 약 3%로 고정되므로 AP 의 절대값은 이 비율에 의존한다.
   구조 간 비교와 설정 간 비교는 유효하지만, 다른 논문 숫자와 직접 비교는 안 된다.

입력:
  data/raw/structures/*.cif            (이미 받아둔 것)
  results/trackB2_structures_v2.csv
  results/trackN_geometry_v13.csv      (18단계 항원 기하 특징)
  data/processed/pairs_v4.csv
  results/v6_antibody_lm.joblib, v6_antigen_lm.joblib

출력 (results/):
  trackO_pairs_v14.csv       후보 쌍과 거리 (캐시)
  trackO_results_v14.csv     설정별 성능
  trackO_fig1_v14.png
  trackO_report_v14.txt

실행:
  python scripts/stage19_interface_pairs_v14.py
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

from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import roc_auc_score, average_precision_score

from stage17_epitope_3d_v12 import (  # noqa: E402
    AA20, HYDRO, CHARGE, VOLUME, AROMATIC, POLAR, THREE_TO_ONE,
    LoadedLM, chain_sequence, map_observed, physchem_window,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCT_DIR = PROJECT_ROOT / "data" / "raw" / "structures"
STRUCTURES = PROJECT_ROOT / "results" / "trackB2_structures_v2.csv"
GEOMETRY = PROJECT_ROOT / "results" / "trackN_geometry_v13.csv"
PAIRS_CSV = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AB_LM = PROJECT_ROOT / "results" / "v6_antibody_lm.joblib"
AG_LM = PROJECT_ROOT / "results" / "v6_antigen_lm.joblib"
RESULTS = PROJECT_ROOT / "results"
CACHE = RESULTS / "trackO_pairs_v14.csv"

SEED = 20261128
CONTACT_CUTOFF = 4.5          # 트랙 B2 와 같은 기준
NEG_RATIO = 30                # 접촉 쌍 1개당 비접촉 쌍 몇 개
N_SPLITS = 5
GBM_ITERS = 200
TOP_K_PAIRS = 20
ANTIGEN_LIMIT = 900

REGIONS = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4", "VL"]


def pair_distances(log):
    """cif 에서 (항체 잔기, 항원 잔기) 최소 중원자 거리를 계산해 후보 쌍을 만든다."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    from Bio.PDB import MMCIFParser

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"
    parser = MMCIFParser(QUIET=True)
    rng = np.random.default_rng(SEED)

    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = list(csv.DictReader(handle))

    rows, stats = [], Counter()
    for n, record in enumerate(structures):
        pdb = record["pdb_id"]
        path = STRUCT_DIR / f"{pdb}.cif"
        if not path.exists():
            stats["파일없음"] += 1
            continue
        antigen_ids = [c for c in record["antigen_chains"].split(";") if c]
        if not antigen_ids or not record["antigen_seq"]:
            stats["항원없음"] += 1
            continue
        try:
            model = next(parser.get_structure(pdb, str(path)).get_models())
        except Exception:                                   # noqa: BLE001
            stats["파싱실패"] += 1
            continue

        # --- 항체 쪽 (중쇄 H, 경쇄 L)
        antibody = []          # (role, reference_index, residue)
        for role, chain_key, reference in (
                ("H", "heavy_chain", record["heavy_seq"]),
                ("L", "light_chain", record["light_seq"])):
            chain_id = record[chain_key]
            if not chain_id or not reference or chain_id not in model:
                continue
            sequence, residues = chain_sequence(model[chain_id])
            if len(sequence) < 30:
                continue
            mapping = map_observed(aligner, reference[:len(sequence) + 50],
                                   sequence)
            for residue, reference_index in zip(residues, mapping):
                if reference_index is not None:
                    antibody.append((role, reference_index + 1, residue))
        # --- 항원 쪽
        antigen = []
        for chain_id in antigen_ids:
            if chain_id not in model:
                continue
            sequence, residues = chain_sequence(model[chain_id])
            if len(sequence) < 20:
                continue
            mapping = map_observed(
                aligner, record["antigen_seq"][:len(sequence) + 50], sequence)
            for residue, reference_index in zip(residues, mapping):
                if reference_index is not None:
                    antigen.append((chain_id, reference_index + 1, residue))
        if not antibody or not antigen:
            stats["사슬부족"] += 1
            continue

        # --- 원자 좌표를 모아 한 번에 거리 계산
        def atom_block(items):
            coords, owner = [], []
            for slot, (_tag, _position, residue) in enumerate(items):
                for atom in residue:
                    if atom.element == "H":
                        continue
                    coords.append(atom.coord)
                    owner.append(slot)
            return np.asarray(coords, dtype=float), np.asarray(owner)

        ab_coords, ab_owner = atom_block(antibody)
        ag_coords, ag_owner = atom_block(antigen)
        if ab_coords.size == 0 or ag_coords.size == 0:
            stats["원자없음"] += 1
            continue

        atom_distance = cdist(ab_coords, ag_coords)
        matrix = np.full((len(antibody), len(antigen)), np.inf)
        # 잔기쌍별 최소값으로 줄인다
        np.minimum.at(matrix, (ab_owner[:, None], ag_owner[None, :]),
                      atom_distance)

        contacts = np.argwhere(matrix <= CONTACT_CUTOFF)
        if len(contacts) == 0:
            stats["접촉없음"] += 1
            continue
        # 비접촉 쌍을 무작위로 NEG_RATIO 배 뽑는다
        far = np.argwhere(matrix > CONTACT_CUTOFF)
        want = min(len(far), len(contacts) * NEG_RATIO)
        picked = far[rng.choice(len(far), size=want, replace=False)]

        for group, label in ((contacts, 1), (picked, 0)):
            for i, j in group:
                role, ab_position, _ = antibody[i]
                chain_id, ag_position, _ = antigen[j]
                rows.append({
                    "pdb_id": pdb, "ab_role": role,
                    "ab_position": ab_position,
                    "ag_chain": chain_id, "ag_position": ag_position,
                    "distance": round(float(matrix[i, j]), 3),
                    "contact": label,
                })
        stats["성공"] += 1
        if (n + 1) % 40 == 0:
            log(f"    {n + 1}/{len(structures)} 구조  (쌍 {len(rows):,}개)")
    log(f"    처리 결과: {dict(stats)}")
    return rows


def region_of(position, cdr_spans):
    """원본 중쇄 좌표의 위치 -> 영역 이름."""
    for name, (start, end) in cdr_spans.items():
        if start <= position <= end:
            return name
    if not cdr_spans:
        return "FR3"
    if position < cdr_spans.get("CDR1", (999, 0))[0]:
        return "FR1"
    if position < cdr_spans.get("CDR2", (999, 0))[0]:
        return "FR2"
    if position < cdr_spans.get("CDR3", (999, 0))[0]:
        return "FR3"
    return "FR4"


def main():
    for path in (STRUCTURES, PAIRS_CSV, AB_LM, AG_LM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    RESULTS.mkdir(exist_ok=True)
    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("19단계 (v14) — 파라토프 × 에피토프: 인터페이스 접촉지도")
    log("=" * 70)
    log("")
    log("핵심 질문: 쌍 모델이 **주변부 확률의 곱**을 이기는가?")
    log("  점수(i,j) = P(i가 파라토프) × P(j가 에피토프)")
    log("  이 기준선은 짝짓기를 전혀 모르는데도 잘 맞을 것이다.")
    log("  못 이기면 '인터페이스는 양쪽의 끈끈함만으로 설명된다' 는 뜻이다.")
    log("")

    # ---------------------------------------------- 쌍 거리 (캐시)
    log("[1] 잔기쌍 최소 중원자 거리")
    if CACHE.exists():
        with CACHE.open(encoding="utf-8", newline="") as handle:
            pair_rows = list(csv.DictReader(handle))
        log(f"  캐시에서 불러옴: {len(pair_rows):,}행")
    else:
        log("  cif 에서 계산 중 (이미 받아둔 파일만 쓴다)...")
        pair_rows = pair_distances(log)
        if not pair_rows:
            log("  계산된 쌍이 없다. 중단.")
            return 1
        with CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
            writer.writeheader()
            writer.writerows(pair_rows)
        log(f"  저장: {CACHE.name} ({len(pair_rows):,}행)")

    # ---------------------------------------------- 보조 데이터
    log("")
    log("[2] 특징 재료 모으기")
    with STRUCTURES.open(encoding="utf-8", newline="") as handle:
        structures = {r["pdb_id"]: r for r in csv.DictReader(handle)}
    meta_of = {}
    for row in csv.DictReader(PAIRS_CSV.open(encoding="utf-8", newline="")):
        meta_of.setdefault(row["heavy_entity"], row)

    geometry_of, geometry_keys = {}, []
    if GEOMETRY.exists():
        with GEOMETRY.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            geometry_keys = [f for f in reader.fieldnames
                             if f not in ("pdb_id", "antigen_chain",
                                          "raw_position", "residue")]
            for row in reader:
                geometry_of[(row["pdb_id"], int(row["raw_position"]))] = \
                    np.array([float(row[k]) for k in geometry_keys],
                             dtype=np.float32)
        log(f"  18단계 항원 기하 특징 {len(geometry_keys)}개, "
            f"{len(geometry_of):,}자리")
    else:
        log("  경고: trackN_geometry_v13.csv 가 없다. 항원 3차원 특징 없이 진행한다.")
        log("        (먼저 scripts/stage18_epitope_geom_v13.py 를 실행하면 더 좋다)")

    ab_lm, ag_lm = LoadedLM(AB_LM), LoadedLM(AG_LM)

    # 구조별 서열·임베딩·영역
    context = {}
    for pdb, record in structures.items():
        meta = meta_of.get(record["heavy_entity"])
        cdr_spans = {}
        heavy = record["heavy_seq"]
        if meta:
            for name in ("cdr1", "cdr2", "cdr3"):
                cdr = meta.get(name) or ""
                at = heavy.find(cdr) if cdr else -1
                if at >= 0:
                    cdr_spans[name.upper()] = (at + 1, at + len(cdr))
        entry = {
            "heavy": heavy, "light": record["light_seq"] or "",
            "antigen": record["antigen_seq"],
            "cdr_spans": cdr_spans,
            "cluster": meta["antigen_cluster"] if meta else pdb,
        }
        for tag, sequence, model_lm in (("heavy", heavy, ab_lm),
                                        ("light", entry["light"], ab_lm),
                                        ("antigen", entry["antigen"][:ANTIGEN_LIMIT],
                                         ag_lm)):
            table = {}
            if sequence:
                hidden, index = model_lm.positions(sequence)
                if hidden is not None:
                    for slot, position in enumerate(index):
                        table[position] = hidden[slot]
            entry[f"emb_{tag}"] = table
        context[pdb] = entry

    # ---------------------------------------------- 레코드 만들기
    log("")
    log("[3] 특징 만들기")
    zero_ab = np.zeros(ab_lm.dimension, dtype=np.float32)
    zero_ag = np.zeros(ag_lm.dimension, dtype=np.float32)
    zero_geometry = np.zeros(len(geometry_keys), dtype=np.float32) \
        if geometry_keys else np.zeros(0, dtype=np.float32)

    records = []
    for row in pair_rows:
        pdb = row["pdb_id"]
        entry = context.get(pdb)
        if entry is None:
            continue
        role = row["ab_role"]
        ab_position = int(row["ab_position"])
        ag_position = int(row["ag_position"])
        ab_sequence = entry["heavy"] if role == "H" else entry["light"]
        if not ab_sequence or ab_position > len(ab_sequence):
            continue
        if ag_position > len(entry["antigen"]):
            continue
        ab_letter = ab_sequence[ab_position - 1]
        ag_letter = entry["antigen"][ag_position - 1]
        region = "VL" if role == "L" else region_of(ab_position,
                                                    entry["cdr_spans"])
        records.append({
            "pdb": pdb, "cluster": entry["cluster"],
            "contact": int(row["contact"]),
            "distance": float(row["distance"]),
            "ab_letter": ab_letter, "ag_letter": ag_letter,
            "region": region,
            "ab_relative": ab_position / max(1, len(ab_sequence)),
            "ag_relative": ag_position / max(1, len(entry["antigen"])),
            "ab_window": physchem_window(ab_sequence, ab_position - 1),
            "ag_window": physchem_window(entry["antigen"], ag_position - 1),
            "ab_emb": entry["emb_heavy" if role == "H" else "emb_light"].get(
                ab_position - 1, zero_ab),
            "ag_emb": entry["emb_antigen"].get(ag_position - 1, zero_ag),
            "geometry": geometry_of.get((pdb, ag_position), zero_geometry),
        })

    contact = np.array([r["contact"] for r in records])
    distance = np.array([r["distance"] for r in records])
    clusters = np.array([r["cluster"] for r in records])
    pdbs = np.array([r["pdb"] for r in records])
    log(f"  후보 쌍 {len(records):,}개, 접촉 {contact.mean() * 100:.2f}%, "
        f"구조 {len(set(pdbs))}개, 항원 집단 {len(set(clusters))}개")
    log(f"  (접촉 쌍 전부 + 비접촉 {NEG_RATIO}배 표본이므로 양성률이 고정돼 있다.")
    log("   AP 절대값은 이 비율에 의존한다 — 설정 간 비교만 유효하다.)")

    # 주변부 라벨: 그 잔기가 파라토프/에피토프인가
    paratope_label, epitope_label = {}, {}
    for record, is_contact in zip(records, contact):
        ab_key = (record["pdb"], record["region"], record["ab_relative"])
        ag_key = (record["pdb"], record["ag_relative"])
        paratope_label[ab_key] = max(paratope_label.get(ab_key, 0), is_contact)
        epitope_label[ag_key] = max(epitope_label.get(ag_key, 0), is_contact)
    ab_keys = [(r["pdb"], r["region"], r["ab_relative"]) for r in records]
    ag_keys = [(r["pdb"], r["ag_relative"]) for r in records]
    y_paratope = np.array([paratope_label[k] for k in ab_keys])
    y_epitope = np.array([epitope_label[k] for k in ag_keys])
    log(f"  주변부 라벨: 파라토프 {y_paratope.mean() * 100:.1f}%, "
        f"에피토프 {y_epitope.mean() * 100:.1f}%")

    # ---------------------------------------------- 특징 블록
    region_index = {name: i for i, name in enumerate(REGIONS)}

    def letters_onehot(key):
        out = np.zeros((len(records), 20), dtype=np.float32)
        for i, record in enumerate(records):
            at = AA20.find(record[key])
            if at >= 0:
                out[i, at] = 1.0
        return out

    def block_ab():
        region_onehot = np.zeros((len(records), len(REGIONS)), dtype=np.float32)
        for i, record in enumerate(records):
            region_onehot[i, region_index.get(record["region"], 4)] = 1.0
        return np.hstack([
            region_onehot, letters_onehot("ab_letter"),
            np.vstack([r["ab_window"] for r in records]),
            np.array([[r["ab_relative"]] for r in records], dtype=np.float32),
            np.vstack([r["ab_emb"] for r in records]),
        ])

    def block_ag():
        parts = [letters_onehot("ag_letter"),
                 np.vstack([r["ag_window"] for r in records]),
                 np.array([[r["ag_relative"]] for r in records],
                          dtype=np.float32),
                 np.vstack([r["ag_emb"] for r in records])]
        if geometry_keys:
            parts.append(np.vstack([r["geometry"] for r in records]))
        return np.hstack(parts)

    def block_complementarity():
        """★ 짝짓기 정보로 쓸 수 있는 유일한 것 — 화학적 상보성."""
        out = np.zeros((len(records), 8), dtype=np.float32)
        for i, record in enumerate(records):
            a, b = record["ab_letter"], record["ag_letter"]
            ha, hb = HYDRO.get(a, 0.0), HYDRO.get(b, 0.0)
            ca, cb = CHARGE.get(a, 0.0), CHARGE.get(b, 0.0)
            va, vb = VOLUME.get(a, 130.0), VOLUME.get(b, 130.0)
            out[i] = [
                -ca * cb,                                   # 반대 전하면 양수
                ha * hb,                                    # 소수성끼리 맞나
                abs(ha - hb),
                (va + vb) / 200.0,                          # 합친 크기
                abs(va - vb) / 100.0,
                1.0 if (a in AROMATIC and b in AROMATIC) else 0.0,
                1.0 if (a in POLAR and b in POLAR) else 0.0,
                1.0 if (ca != 0.0 and cb != 0.0) else 0.0,
            ]
        return out

    cache_blocks = {}

    def build(keys):
        parts = []
        for key in keys:
            if key not in cache_blocks:
                cache_blocks[key] = {"ab": block_ab, "ag": block_ag,
                                     "comp": block_complementarity}[key]()
            parts.append(cache_blocks[key])
        return np.hstack(parts)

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

    def score_report(scores):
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
        return auc, ap, float(np.mean(precisions)) if precisions else float("nan")

    log("")
    log("[4] 기준선 — 주변부 확률의 곱")
    log("    파라토프 모델과 에피토프 모델을 **같은 학습 겹에서** 따로 학습하고 곱한다.")
    paratope_scores = classify(["ab"], target=y_paratope)
    epitope_scores = classify(["ag"], target=y_epitope)
    log(f"    파라토프 모델 자체 AUC = "
        f"{roc_auc_score(y_paratope, paratope_scores):.3f}")
    log(f"    에피토프 모델 자체 AUC = "
        f"{roc_auc_score(y_epitope, epitope_scores):.3f}")
    product = paratope_scores * epitope_scores

    log("")
    log("[5] 설정별 성능 (항원 집단 단위 5겹 교차검증)")
    log("")
    log("    설정                                      AUC      AP    상위20정밀")
    log("    " + "-" * 66)

    rows_out = []

    def record_row(name, scores):
        auc, ap, precision = score_report(scores)
        log(f"    {name:40s} {auc:.3f}  {ap:.3f}   {precision:.3f}")
        rows_out.append({"config": name, "auc": round(auc, 4),
                         "ap": round(ap, 4),
                         "top20_precision": round(precision, 4)})
        return auc, ap

    record_row("① 파라토프 확률만", paratope_scores)
    record_row("② 에피토프 확률만", epitope_scores)
    base_auc, base_ap = record_row("③ ★ 기준선: 두 확률의 곱", product)
    record_row("④ 항체측 특징만", classify(["ab"]))
    record_row("⑤ 항원측 특징만", classify(["ag"]))
    joint_auc, joint_ap = record_row("⑥ 양쪽 특징 (상보성 없이)",
                                     classify(["ab", "ag"]))
    full_auc, full_ap = record_row("⑦ ★ 양쪽 + 화학적 상보성",
                                   classify(["ab", "ag", "comp"]))
    record_row("대조: 라벨 섞음", classify(["ab", "ag", "comp"], shuffle=True))

    # ---------------------------------------------- 거리 회귀
    log("")
    log("[6] 거리 회귀 — 접촉 여부가 아니라 거리를 맞힌다")
    matrix = build(["ab", "ag", "comp"])
    predicted = np.zeros(len(records))
    for fold in folds:
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 200 or test.sum() < 50:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=GBM_ITERS, learning_rate=0.08, max_depth=6,
            random_state=SEED)
        model.fit(matrix[train], np.log1p(distance[train]))
        predicted[test] = np.expm1(model.predict(matrix[test]))
    rho = float(spearmanr(distance, predicted).statistic)
    error = float(np.mean(np.abs(distance - predicted)))
    log(f"    스피어만 상관 = {rho:.3f},  평균 절대 오차 = {error:.2f} Å")
    near = distance <= 8.0
    log(f"    8 Å 안쪽 쌍만: 상관 {spearmanr(distance[near], predicted[near]).statistic:.3f}, "
        f"오차 {np.mean(np.abs(distance[near] - predicted[near])):.2f} Å")
    log("    (거리 분포가 한쪽으로 치우쳐 있어 전체 상관은 '접촉이냐 아니냐' 를")
    log("     반영하는 쪽이 크다. 가까운 쌍만 떼어 보면 실제 해상도가 보인다.)")
    near_rho = float(spearmanr(distance[near], predicted[near]).statistic)
    near_error = float(np.mean(np.abs(distance[near] - predicted[near])))
    log("")
    if near_rho < 0.3 or near_error > 8.0:
        log("    -> **거리 회귀는 실패했다.** 가까운 쌍에서 상관이 "
            f"{near_rho:.3f} 로 무너지고")
        log(f"       오차가 {near_error:.1f} Å 다 — 재려는 거리(8 Å 이하)보다 오차가 크다.")
        log("       후보 쌍의 97% 가 먼 쌍이라 모델이 큰 값 쪽으로 끌려간다.")
        log("       즉 '닿을 것 같다' 는 말할 수 있어도 '4 Å 인지 6 Å 인지' 는 못 한다.")
        log("       거리 해상도를 얻으려면 가까운 쌍만으로 따로 학습하거나")
        log("       3차원 좌표를 직접 다뤄야 한다. 여기서는 하지 않았다.")
    rows_out.append({"config": "거리 회귀 (스피어만/MAE)",
                     "auc": round(rho, 4), "ap": round(error, 4),
                     "top20_precision": ""})

    with (RESULTS / "trackO_results_v14.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "config", "auc", "ap", "top20_precision"])
        writer.writeheader()
        writer.writerows(rows_out)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정 — 쌍 모델이 주변부 곱을 이겼나")
    log("=" * 70)
    log("")
    log(f"  기준선 (두 확률의 곱)      AUC {base_auc:.3f}  AP {base_ap:.3f}")
    log(f"  양쪽 특징 (상보성 없이)     AUC {joint_auc:.3f}  AP {joint_ap:.3f}")
    log(f"  양쪽 + 화학적 상보성       AUC {full_auc:.3f}  AP {full_ap:.3f}")
    log("")
    log(f"  곱 -> 전체 모델: AUC {full_auc - base_auc:+.3f}, "
        f"AP {full_ap - base_ap:+.3f}")
    log(f"  상보성이 더한 몫: AUC {full_auc - joint_auc:+.3f}, "
        f"AP {full_ap - joint_ap:+.3f}")
    # 지표마다 답이 다를 수 있으므로 세 지표를 각각 본다.
    # 이 탐구에서 '지표를 하나만 보면 반대 결론' 이 이미 세 번 나왔다
    # (8단계 AUC vs AP / 10단계 평균 vs 표준편차 / 트랙C 네 가지 엔트로피).
    base_row = next(r for r in rows_out if r["config"].startswith("③"))
    full_row = next(r for r in rows_out if r["config"].startswith("⑦"))
    d_auc = full_row["auc"] - base_row["auc"]
    d_ap = full_row["ap"] - base_row["ap"]
    d_top = full_row["top20_precision"] - base_row["top20_precision"]
    log("")
    log("  지표별로 답이 다르다 — 셋을 모두 적는다:")
    log(f"    AUC          {base_row['auc']:.3f} -> {full_row['auc']:.3f}  "
        f"({d_auc:+.3f}, 상대 {d_auc / base_row['auc'] * 100:+.1f}%)")
    log(f"    AP           {base_row['ap']:.3f} -> {full_row['ap']:.3f}  "
        f"({d_ap:+.3f}, 상대 {d_ap / base_row['ap'] * 100:+.1f}%)")
    log(f"    상위20 정밀도  {base_row['top20_precision']:.3f} -> "
        f"{full_row['top20_precision']:.3f}  "
        f"({d_top:+.3f}, 상대 {d_top / base_row['top20_precision'] * 100:+.1f}%)")
    log("")
    if d_auc < 0.01 and d_ap / base_row["ap"] > 0.05:
        log("  -> **AUC 는 '개선 없음' 이라 하고 AP·상위20 은 '작게 개선' 이라 한다.**")
        log("     AUC 는 전체 순위를 보는 지표이고 양성률이 3% 뿐이라")
        log("     상위권의 변화가 거의 반영되지 않는다. 실제로 쓸 때 중요한 것은")
        log("     '상위 20개 중 몇 개가 맞나' 이므로 AP·상위20 쪽이 더 유의미하다.")
        log("")
        log("  판정: **쌍 모델이 곱을 조금 이긴다. 그러나 곱이 이미 대부분을 설명한다.**")
        log(f"     곱만으로 상위20 정밀도 {base_row['top20_precision']:.3f} 가 나오고,")
        log(f"     양쪽 특징을 전부 주고 학습해도 {full_row['top20_precision']:.3f} 다.")
        log("     짝짓기 정보가 서열에 **조금** 있지만, 인터페이스의 대부분은")
        log("     '양쪽이 각각 얼마나 끈끈한가' 로 설명된다.")
    elif d_ap / base_row["ap"] > 0.15 and d_auc > 0.02:
        log("  -> **쌍 모델이 곱을 분명히 이긴다.** 짝짓기 정보가 서열에 있다.")
    else:
        log("  -> **곱을 이기지 못한다.** 인터페이스는 양쪽의 끈끈함만으로 설명된다.")
        log("     어느 파라토프 잔기가 어느 에피토프 잔기와 짝을 이루는지는")
        log("     서열에서 알 수 없다. 3차원 도킹 없이는 안 되는 영역이다.")

    log("")
    comp_ap = full_row["ap"] - next(
        r for r in rows_out if r["config"].startswith("⑥"))["ap"]
    log(f"  화학적 상보성이 따로 더한 몫: AUC {full_auc - joint_auc:+.3f}, "
        f"AP {comp_ap:+.3f}")
    if abs(full_auc - joint_auc) < 0.005:
        log("    -> 거의 없다. 작은 개선은 상보성이 아니라 **양쪽 특징을 함께 놓고")
        log("       학습한 것** 에서 왔다 (모델이 스스로 조합을 찾은 것).")
        log("    -> 같은 상보성 특징이 과제마다 달랐다:")
        log("       v7 결합 예측 도움 없음 / 8단계 파라토프 예측 AP +0.032 /")
        log("       여기 짝짓기 거의 없음.")
        log("       파라토프에서 통한 것은 '이 자리가 닿나' 라는 **국소 판단**이었고,")
        log("       짝짓기는 **두 자리의 관계**다. 상보성은 전자에만 쓸모가 있었다.")

    log("")
    log("한계")
    log(f"  - 후보 쌍은 접촉 전부 + 비접촉 {NEG_RATIO}배 표본이다. AP 절대값은")
    log("    이 비율에 의존하므로 설정 간 비교만 유효하다.")
    log("  - 주변부 라벨을 후보 쌍 집합에서 유도했다. 표본에 안 들어온 잔기는")
    log("    주변부 라벨이 없으므로, 파라토프/에피토프 모델의 숫자는")
    log("    8단계·18단계의 값과 직접 비교할 수 없다.")
    log("  - 정답 거리는 결정 구조 하나에서 온 것이다. 용액에서의 흔들림,")
    log("    결정화 인공물, 대체 결합 양식은 반영되지 않는다.")
    log("  - 경쇄는 영역을 VL 하나로 뭉쳤다 (경쇄 CDR 경계를 따로 구하지 않았다).")

    # ---------------------------------------------- 그림
    names = ["(1) paratope only", "(2) epitope only", "(3) product baseline",
             "(4) antibody feats", "(5) antigen feats",
             "(6) both, no comp", "(7) both + comp", "shuffled"]
    plot_rows = [r for r in rows_out if not r["config"].startswith("거리")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title in ((axes[0], "auc", "AUC"), (axes[1], "ap", "AP")):
        values = [r[key] for r in plot_rows]
        colors = (["#4C72B0", "#4C72B0", "#8172B2"] + ["#55A868"] * 4
                  + ["#C44E52"])
        ax.bar(range(len(values)), values, color=colors[:len(values)])
        if key == "auc":
            ax.axhline(0.5, color="#888", ls="--", lw=1)
        ax.axhline(plot_rows[2][key], color="#8172B2", ls=":", lw=1.4,
                   label="product baseline")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(names[:len(values)], rotation=28, ha="right",
                           fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Interface contact-map prediction: can a pair model beat "
                 "the product of marginals?", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "trackO_fig1_v14.png", dpi=150)
    plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackO_report_v14.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
