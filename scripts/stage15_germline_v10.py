"""
15단계 (v10) — 계통(생식세포계열)을 제대로 통제한다

왜 이걸 해야 하는가
--------------------
13단계에서 "두 항체가 같은 표적에 붙는가?" 과제로 AUC 0.73 을 얻고 벽을 넘었다고 적었다.
14단계에서 항원 집단 분할을 8번 해보니 0.562 ± 0.089 로 무너졌고,
**Framework 임베딩만 줘도 0.556** 이 나왔다. 모델은 표적이 아니라 **계통**을 보고 있었다.

13단계의 통제가 왜 불충분했나:
  Framework 4-mer 유사도에 상한을 걸었다. 그런데 4-mer 조성이 달라도
  언어모델 임베딩은 생식세포계열 정체를 그대로 담는다.
  **유사도 상한은 계통을 지우지 못한다.**

이번에 하는 것
---------------
IMGT 생식세포계열 V 유전자 서열에 직접 맞춰 각 항체의 **V 유전자를 배정**한다.
(ANARCI 패키지가 IMGT 서열을 파이썬 모듈로 함께 배포한다 — `anarci.germlines`.
 ANARCI 본체는 hmmscan 바이너리가 없어 못 돌렸고, 그래서 서열만 꺼내 직접 정렬한다.
 설치 시도와 실패는 일지에 기록했다.)

그리고 두 가지 설계로 시험한다.

  설계 1 — 계통 묶음 분할
    V 유전자로 묶어서, **시험 쪽 V 유전자는 학습에 한 번도 안 나오게** 한다.
    모델이 본 적 없는 뼈대를 쓴 항체로 시험하므로 계통을 외워서 맞힐 수 없다.
    (항원 집단 분할도 함께 걸어 이중으로 통제한다.)

  설계 2 ★ 계통 고정 (맞춘 사례-대조)
    **한 쌍 안의 두 항체가 같은 V 유전자**인 경우만 쓴다. 양성도 음성도 그렇게 만든다.
    그러면 쌍 안에서 뼈대가 사실상 같으므로 **Framework 는 라벨에 대해 아무 정보가 없다.**
    여기서 AUC > 0.5 가 나오면 그 신호는 CDR 에서 온 것일 수밖에 없다.
    이것이 결정적 시험이다.

각 설계마다 같은 대조를 돌린다:
  - Framework 임베딩만  (설계 2 에서는 정의상 0.5 여야 한다 = 설계가 작동하는지 확인)
  - CDR 특징만
  - 라벨 섞음
그리고 항원 집단 분할을 여러 번 해서 평균 ± 표준편차로 본다 (14단계의 교훈).

출력 (results/):
  trackK_germline_assignment_v10.csv    항체별 V 유전자 배정 (캐시)
  trackK_assignment_summary_v10.csv     배정 검증 요약
  trackK_designs_v10.csv                설계 1·2 결과
  trackK_fig1_germline_v10.png
  trackK_report_v10.txt

실행:
  python scripts/stage15_germline_v10.py [--splits 8]
"""

import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from stage2_lm_v6_pretrain import WINDOW, onehot, windows_of  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRS = PROJECT_ROOT / "data" / "processed" / "pairs_v4.csv"
AB_LM = PROJECT_ROOT / "results" / "v6_antibody_lm.joblib"
RESULTS = PROJECT_ROOT / "results"
ASSIGN_CACHE = RESULTS / "trackK_germline_assignment_v10.csv"

SEED = 20261127
SPLITS = 6
GBM_ITERS = 160
MAX_POSITIVES = 4000
CDR3_CAP = 0.50
TEST_FRACTION = 0.30
MIN_CLUSTER_SIZE = 3
CONTROL_REPEATS = 3
SHORTLIST = 12                 # k-mer 로 추린 뒤 정식 정렬할 후보 수

for _i, _a in enumerate(sys.argv):
    if _a == "--splits" and _i + 1 < len(sys.argv):
        SPLITS = int(sys.argv[_i + 1])

AA20 = "ACDEFGHIKLMNPQRSTVWY"
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
         "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
         "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
         "Y": -1.3, "V": 4.2}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
          "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
          "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
          "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
AROMATIC = set("FWYH")
POLAR = set("STNQCY")


# ===================================================================== 도구

class LoadedLM:
    def __init__(self, path):
        import joblib
        bundle = joblib.load(path)
        self.weights = bundle["weights"]
        self.biases = bundle["biases"]
        self.dimension = self.weights[-2].shape[1]

    def positions(self, sequence):
        codes, _, index = windows_of(sequence, WINDOW)
        if codes is None:
            return None, None
        activation = onehot(codes)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activation = np.maximum(activation @ weight + bias, 0.0)
        return activation, index

    def pooled(self, sequence, wanted=None):
        hidden, index = self.positions(sequence)
        if hidden is None:
            return np.zeros(self.dimension, dtype=np.float32)
        if wanted is None:
            return hidden.mean(axis=0).astype(np.float32)
        keep = [i for i, position in enumerate(index) if position in wanted]
        if not keep:
            return np.zeros(self.dimension, dtype=np.float32)
        return hidden[keep].mean(axis=0).astype(np.float32)


def physchem(sequence):
    if not sequence:
        return np.zeros(7, dtype=np.float32)
    n = len(sequence)
    return np.array([
        float(np.mean([HYDRO.get(c, 0.0) for c in sequence])),
        float(sum(CHARGE.get(c, 0.0) for c in sequence)),
        float(sum(1 for c in sequence if c in AROMATIC) / n),
        float(sum(1 for c in sequence if c in POLAR) / n),
        float(np.mean([VOLUME.get(c, 130.0) for c in sequence])),
        float(sum(1 for c in sequence if c == "G") / n),
        float(n),
    ], dtype=np.float32)


def composition(sequence):
    counts = Counter(sequence)
    n = max(1, len(sequence))
    return np.array([counts.get(a, 0) / n for a in AA20], dtype=np.float32)


def kmer_counts(sequence, k=3):
    if len(sequence) < k:
        return {}
    out = Counter(sequence[i:i + k] for i in range(len(sequence) - k + 1))
    norm = math.sqrt(sum(v * v for v in out.values())) or 1.0
    return {key: v / norm for key, v in out.items()}


def kmer_cosine(a, b):
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return float(sum(v * large.get(key, 0.0) for key, v in small.items()))


def gbm(seed):
    return HistGradientBoostingClassifier(
        max_iter=GBM_ITERS, learning_rate=0.09, max_depth=6,
        l2_regularization=1.0, random_state=seed)


def evaluate(x_train, y_train, x_test, y_test, seed):
    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        return float("nan"), float("nan")
    model = gbm(seed)
    model.fit(x_train, y_train)
    score = model.predict_proba(x_test)[:, 1]
    return (float(roc_auc_score(y_test, score)),
            float(average_precision_score(y_test, score)))


# ===================================================== 생식세포계열 배정

def load_germline_references():
    """
    ANARCI 가 함께 배포하는 IMGT 생식세포계열 V 서열을 꺼낸다.
    중쇄(H) 만, 모든 종. 대립유전자(*01 등)는 유전자 단위로 합친다
    (대립유전자끼리는 1~2 잔기 차이라 구별이 의미 없고, 우리가 통제하려는 것은 유전자다).
    """
    from anarci.germlines import all_germlines
    heavy = all_germlines["V"]["H"]
    references = {}
    for species, alleles in heavy.items():
        for allele, gapped in alleles.items():
            gene = re.sub(r"\*.*$", "", allele)
            key = f"{species}|{gene}"
            if key in references:
                continue
            references[key] = gapped.replace("-", "").replace(".", "")
    return references


def assign_germlines(records, log):
    """
    각 항체 VH 의 V 영역(CDR3 앞까지)을 생식세포계열 V 서열에 맞춰 유전자를 배정한다.

    두 단계로 한다 (전수 정렬은 느리다):
      1) 4-mer 코사인으로 후보 SHORTLIST 개를 추린다
      2) 추린 후보만 BLOSUM62 전역 정렬로 점수를 내고 1위를 고른다
    best 와 2위의 점수 차(margin)를 함께 기록해 배정 신뢰도를 본다.
    """
    from Bio.Align import PairwiseAligner, substitution_matrices

    references = load_germline_references()
    log(f"  생식세포계열 참조: {len(references)}개 유전자 "
        f"({len(set(k.split('|')[0] for k in references))}종)")

    ref_kmers = {key: kmer_counts(seq, 4) for key, seq in references.items()}
    ref_keys = list(references)

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"
    aligner.target_end_gap_score = 0.0
    aligner.query_end_gap_score = 0.0

    out = {}
    for n, (key, vh, cdr3) in enumerate(records):
        at = vh.find(cdr3) if cdr3 else -1
        v_region = vh[:at] if at > 60 else vh[:95]
        query_kmers = kmer_counts(v_region, 4)
        scored = sorted(ref_keys,
                        key=lambda r: -kmer_cosine(query_kmers, ref_kmers[r]))
        best, best_score, second_score = None, -1e9, -1e9
        for candidate in scored[:SHORTLIST]:
            try:
                score = float(aligner.score(references[candidate], v_region))
            except Exception:
                continue
            if score > best_score:
                best, second_score, best_score = candidate, best_score, score
            elif score > second_score:
                second_score = score
        if best is None:
            continue
        species, gene = best.split("|")
        family = re.match(r"(IGHV\d+)", gene)
        out[key] = {
            "species": species,
            "gene": gene,
            "family": family.group(1) if family else gene,
            "score": best_score,
            "margin": best_score - second_score if second_score > -1e8 else 0.0,
        }
        if (n + 1) % 500 == 0:
            log(f"    {n + 1}/{len(records)} 배정")
    return out


# ===================================================================== 본체

def main():
    for path in (PAIRS, AB_LM):
        if not path.exists():
            print("입력 파일이 없다: " + str(path))
            return 1
    RESULTS.mkdir(exist_ok=True)

    report = []

    def log(text=""):
        print(text)
        report.append(text)

    log("=" * 70)
    log("15단계 (v10) — 계통(생식세포계열)을 제대로 통제한다")
    log("=" * 70)

    with PAIRS.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["vh_seq"] and r["cdr3"]]

    unique = {}
    for row in rows:
        unique.setdefault(row["heavy_entity"], row)
    log(f"고유 항체 {len(unique)}개")

    # ---------------------------------------------- 1) 계통 배정 (캐시)
    log("")
    log("[1] 생식세포계열 V 유전자 배정")
    assignment = {}
    if ASSIGN_CACHE.exists():
        with ASSIGN_CACHE.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                assignment[row["heavy_entity"]] = {
                    "species": row["species"], "gene": row["gene"],
                    "family": row["family"], "score": float(row["score"]),
                    "margin": float(row["margin"])}
        log(f"  캐시에서 불러옴: {len(assignment)}개  ({ASSIGN_CACHE.name})")
    if len(assignment) < len(unique):
        log("  IMGT 서열에 맞춰 정렬 중... (한 번만 하고 캐시에 저장한다)")
        records = [(k, v["vh_seq"].upper(), v["cdr3"]) for k, v in unique.items()
                   if k not in assignment]
        assignment.update(assign_germlines(records, log))
        with ASSIGN_CACHE.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "heavy_entity", "species", "gene", "family", "score", "margin"])
            writer.writeheader()
            for key, value in sorted(assignment.items()):
                writer.writerow({"heavy_entity": key, **value})
        log(f"  저장: {ASSIGN_CACHE.name}")

    # ---------------------------------------------- 2) 배정 검증
    log("")
    log("[2] 배정 검증 — 믿을 만한 배정인가")
    species_count = Counter(a["species"] for a in assignment.values())
    family_count = Counter(a["family"] for a in assignment.values())
    gene_count = Counter(a["gene"] for a in assignment.values())
    margins = np.array([a["margin"] for a in assignment.values()])

    log(f"  배정된 항체 {len(assignment)}개, 서로 다른 유전자 {len(gene_count)}개")
    log(f"  종 분포: {dict(species_count.most_common(5))}")
    log(f"  패밀리 분포: {dict(family_count.most_common(8))}")
    log(f"  1위-2위 점수차: 중앙값 {np.median(margins):.1f}  "
        f"(0 인 비율 {float((margins <= 0).mean()) * 100:.1f}%)")
    log("")
    log("  검증 근거:")
    log("   - 사람 레퍼토리에서 IGHV3 와 IGHV1 이 가장 흔하다는 것이 알려져 있다.")
    top_families = [f for f, _ in family_count.most_common(2)]
    if set(top_families) & {"IGHV3", "IGHV1"}:
        log(f"     -> 실제로 상위 2개가 {top_families} 다. 배정이 상식과 맞는다.")
    else:
        log(f"     -> 상위 2개가 {top_families} 다. 알려진 분포와 다르다. 배정을 의심해야 한다.")
    log("   - PDB 항체에는 마우스/인간화 항체가 많으므로 종이 섞이는 것이 정상이다.")

    with (RESULTS / "trackK_assignment_summary_v10.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["kind", "name", "count"])
        writer.writeheader()
        for name, count in species_count.most_common():
            writer.writerow({"kind": "species", "name": name, "count": count})
        for name, count in family_count.most_common():
            writer.writerow({"kind": "family", "name": name, "count": count})
        for name, count in gene_count.most_common():
            writer.writerow({"kind": "gene", "name": name, "count": count})

    # ---------------------------------------------- 3) 특징
    log("")
    log("[3] 특징 계산")
    lm = LoadedLM(AB_LM)
    feats, info, cdr3_kmer = {}, {}, {}
    for key, row in unique.items():
        if key not in assignment:
            continue
        vh = row["vh_seq"].upper()
        cdr1, cdr2, cdr3 = (row["cdr1"] or ""), (row["cdr2"] or ""), row["cdr3"]
        cdr_positions = set()
        for cdr in (cdr1, cdr2, cdr3):
            at = vh.find(cdr) if cdr else -1
            if at >= 0:
                cdr_positions.update(range(at, at + len(cdr)))
        fr_positions = set(range(len(vh))) - cdr_positions
        feats[key] = {
            "cdrfeat": np.concatenate([
                physchem(cdr3), physchem(cdr1), physchem(cdr2),
                composition(cdr3)]).astype(np.float32),
            "lm_all": lm.pooled(vh),
            "lm_cdr": (lm.pooled(vh, wanted=cdr_positions) if cdr_positions
                       else lm.pooled(vh)),
            "lm_fr": (lm.pooled(vh, wanted=fr_positions) if fr_positions
                      else np.zeros(lm.dimension, dtype=np.float32)),
        }
        cdr3_kmer[key] = kmer_counts(cdr3, 3)
        # [고침] 처음에는 유전자 이름만으로 계통을 묶었다.
        # 그러자 설계 2 의 검증값(Framework 임베딩만)이 0.614 로 0.5 에서 떨어졌다.
        # 원인: IGHV1-69, IGHV1-18, IGHV3-30 처럼 **여러 종에 같은 이름**이 있다.
        # 유전자 이름 9개가 종을 넘나들고, 거기 속한 항체가 676/3462 (19.5%) 였다.
        # 사람 IGHV1-69 와 마우스 IGHV1-69 는 뼈대가 전혀 다르므로, 이름만 맞추면
        # 쌍 안에 사람-마우스 조합이 들어와 Framework 가 다시 단서가 된다.
        # 고침: 계통 정체를 '종|유전자' 로 정의한다.
        info[key] = {"cluster": row["antigen_cluster"],
                     "klass": row["antigen_class"],
                     "pdb": row["pdb_id"],
                     "gene": f"{assignment[key]['species']}|{assignment[key]['gene']}",
                     "gene_name": assignment[key]["gene"],
                     "species": assignment[key]["species"]}
    log(f"  특징 완료: 항체 {len(feats)}개")

    by_cluster = defaultdict(list)
    for key, meta in info.items():
        by_cluster[meta["cluster"]].append(key)
    usable = {c: v for c, v in by_cluster.items() if len(v) >= MIN_CLUSTER_SIZE}
    log(f"  항체 {MIN_CLUSTER_SIZE}개 이상인 항원 집단 {len(usable)}개")

    def pair_matrix(pairs, blocks):
        out = []
        for a, b in pairs:
            parts = []
            for name in blocks:
                va, vb = feats[a][name], feats[b][name]
                parts.append(np.abs(va - vb))
                parts.append((va + vb) * 0.5)
            out.append(np.concatenate(parts))
        return np.vstack(out)

    CONFIGS = [
        ("전체 (CDR특징 + VH전체 임베딩)", ["cdrfeat", "lm_all"]),
        ("대조 A: Framework 임베딩만", ["lm_fr"]),
        ("대조 B: CDR 특징만", ["cdrfeat"]),
        ("CDR 자리 임베딩만", ["lm_cdr"]),
    ]

    # ============================================================ 설계 1
    log("")
    log("=" * 70)
    log("설계 1 — 계통 묶음 분할 (시험 쪽 V 유전자는 학습에 안 나온다)")
    log("=" * 70)
    log("")
    log("항원 집단 분할 **과** V 유전자 분할을 동시에 건다.")
    log("모델이 본 적 없는 뼈대를 쓴 항체로 시험하므로 계통을 외워서 맞힐 수 없다.")
    log("")

    genes_all = sorted({info[k]["gene"] for k in info})
    design_rows = []

    def run_design(name, make_pairs, log_detail=True):
        results = defaultdict(list)
        controls = []
        sizes = []
        for split in range(SPLITS):
            split_rng = np.random.default_rng(SEED + split * 97)
            built = make_pairs(split_rng)
            if built is None:
                continue
            (tr_pos, tr_neg), (te_pos, te_neg) = built
            if min(len(tr_pos), len(te_pos)) < 40:
                continue
            sizes.append((len(tr_pos), len(te_pos)))
            y_train = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
            y_test = np.r_[np.ones(len(te_pos)), np.zeros(len(te_neg))]
            for label, blocks in CONFIGS:
                x_train = pair_matrix(tr_pos + tr_neg, blocks)
                x_test = pair_matrix(te_pos + te_neg, blocks)
                auc, ap = evaluate(x_train, y_train, x_test, y_test, SEED + split)
                if not math.isnan(auc):
                    results[label].append((auc, ap))
            x_train = pair_matrix(tr_pos + tr_neg, ["cdrfeat", "lm_all"])
            x_test = pair_matrix(te_pos + te_neg, ["cdrfeat", "lm_all"])
            for repeat in range(CONTROL_REPEATS):
                shuffled = y_train.copy()
                np.random.default_rng(SEED + repeat).shuffle(shuffled)
                auc, _ = evaluate(x_train, shuffled, x_test, y_test, SEED + repeat)
                if not math.isnan(auc):
                    controls.append(auc)
        if not sizes:
            log("  쌍을 만들 수 없었다. 이 설계로는 시험할 수 없다.")
            return None
        log(f"  분할 {len(sizes)}회 성공  "
            f"(학습 양성 평균 {int(np.mean([s[0] for s in sizes]))}, "
            f"시험 양성 평균 {int(np.mean([s[1] for s in sizes]))})")
        log("")
        log("    설정                              AUC              AP")
        log("    " + "-" * 56)
        summary = {}
        for label, _ in CONFIGS:
            values = results.get(label, [])
            if not values:
                continue
            aucs = np.array([v[0] for v in values])
            aps = np.array([v[1] for v in values])
            log(f"    {label:32s} {aucs.mean():.3f} ± {aucs.std():.3f}   "
                f"{aps.mean():.3f} ± {aps.std():.3f}")
            summary[label] = (aucs.mean(), aucs.std())
            design_rows.append({
                "design": name, "config": label,
                "auc_mean": round(float(aucs.mean()), 4),
                "auc_sd": round(float(aucs.std()), 4),
                "ap_mean": round(float(aps.mean()), 4),
                "n_splits": len(values)})
        if controls:
            values = np.array(controls)
            log(f"    {'대조 C: 라벨 섞음':32s} {values.mean():.3f} ± "
                f"{values.std():.3f}")
            summary["대조 C: 라벨 섞음"] = (values.mean(), values.std())
            design_rows.append({
                "design": name, "config": "대조 C: 라벨 섞음",
                "auc_mean": round(float(values.mean()), 4),
                "auc_sd": round(float(values.std()), 4),
                "ap_mean": "", "n_splits": len(values)})
        return summary

    def make_design1(split_rng):
        order = list(genes_all)
        split_rng.shuffle(order)
        n_test_genes = max(3, int(len(order) * TEST_FRACTION))
        test_genes = set(order[:n_test_genes])

        clusters = sorted(usable)
        split_rng.shuffle(clusters)
        n_test = max(2, int(len(clusters) * TEST_FRACTION))
        test_clusters = set(clusters[:n_test])
        train_clusters = set(clusters[n_test:])

        def build(cluster_set, gene_set, want_in_gene_set):
            positives, negatives = [], []
            members = {}
            for cluster in cluster_set:
                keep = [k for k in usable[cluster]
                        if (info[k]["gene"] in gene_set) == want_in_gene_set]
                if len(keep) >= 2:
                    members[cluster] = keep
            for cluster, keys in members.items():
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        a, b = keys[i], keys[j]
                        if info[a]["pdb"] == info[b]["pdb"]:
                            continue
                        if kmer_cosine(cdr3_kmer[a], cdr3_kmer[b]) >= CDR3_CAP:
                            continue
                        positives.append((a, b))
            split_rng.shuffle(positives)
            positives = positives[:MAX_POSITIVES]
            pool = [(c, k) for c, m in members.items() for k in m]
            if len(pool) < 4:
                return [], []
            tries = 0
            while len(negatives) < len(positives) and tries < len(positives) * 80:
                tries += 1
                ca, a = pool[split_rng.integers(len(pool))]
                cb, b = pool[split_rng.integers(len(pool))]
                if ca == cb or info[a]["klass"] == info[b]["klass"]:
                    continue
                negatives.append((a, b))
            return positives, negatives

        train = build(train_clusters, test_genes, False)   # 학습: 시험 유전자 제외
        test = build(test_clusters, test_genes, True)      # 시험: 시험 유전자만
        if min(len(train[0]), len(test[0])) < 40:
            return None
        return train, test

    summary1 = run_design("설계1 계통묶음분할", make_design1)

    # ============================================================ 설계 2
    log("")
    log("=" * 70)
    log("설계 2 ★ 계통 고정 — 한 쌍 안의 두 항체가 같은 V 유전자")
    log("=" * 70)
    log("")
    log("양성도 음성도 '같은 V 유전자 두 항체' 로만 만든다.")
    log("쌍 안에서 뼈대가 사실상 같으므로 **Framework 는 라벨에 대해 정보가 없다.**")
    log("대조 A(Framework 임베딩만)가 0.5 로 떨어지는지가 설계 작동 확인이다.")
    log("여기서 AUC > 0.5 가 나오면 그 신호는 CDR 에서 온 것일 수밖에 없다.")
    log("")

    by_gene = defaultdict(list)
    for key, meta in info.items():
        by_gene[meta["gene"]].append(key)

    def make_design2(split_rng):
        clusters = sorted(usable)
        split_rng.shuffle(clusters)
        n_test = max(2, int(len(clusters) * TEST_FRACTION))
        test_clusters = set(clusters[:n_test])
        train_clusters = set(clusters[n_test:])

        def build(cluster_set):
            positives, negatives = [], []
            # 양성: 같은 항원 집단 + 같은 V 유전자
            positives_by_gene = defaultdict(list)
            for cluster in cluster_set:
                keys = usable[cluster]
                groups = defaultdict(list)
                for k in keys:
                    groups[info[k]["gene"]].append(k)
                for gene, same in groups.items():
                    for i in range(len(same)):
                        for j in range(i + 1, len(same)):
                            a, b = same[i], same[j]
                            if info[a]["pdb"] == info[b]["pdb"]:
                                continue
                            if kmer_cosine(cdr3_kmer[a], cdr3_kmer[b]) >= CDR3_CAP:
                                continue
                            positives_by_gene[gene].append((a, b))
            for gene in positives_by_gene:
                split_rng.shuffle(positives_by_gene[gene])
            positives = [p for gene in positives_by_gene
                         for p in positives_by_gene[gene]]
            split_rng.shuffle(positives)
            positives = positives[:MAX_POSITIVES]
            # 살아남은 양성의 유전자별 개수를 다시 센다 (상한에서 잘렸을 수 있다)
            kept_by_gene = Counter(info[a]["gene"] for a, _ in positives)

            # 음성: 다른 항원 집단 + 다른 클래스 + 같은 V 유전자
            #
            # [고침] 처음에는 음성의 유전자를 **고르게** 뽑았다.
            # 그러자 설계 작동 확인이 실패했다 — Framework 임베딩만으로 AUC 0.868.
            # 쌍 안에서 유전자를 맞췄는데도 Framework 가 라벨을 맞힌다는 것은,
            # 통제가 'Framework 의 내용' 은 지웠지만 'Framework 가 무엇인지' 는
            # 남겨뒀다는 뜻이다.
            # 원인: 양성은 '같은 항원 집단 + 같은 유전자' 라 희귀해서 몇몇 유전자에
            # 몰리는데, 음성은 유전자를 고르게 뽑았다. 그래서 **유전자 정체 자체가
            # 양성/음성의 표지**가 됐다. 13단계 실험 F 와 같은 종류의 비대칭 누수다.
            # 고침: 양성의 유전자별 개수에 맞춰 음성도 **같은 유전자로 같은 개수**를
            # 뽑는다 (맞춘 사례-대조). 그러면 유전자 분포가 양쪽에서 동일해진다.
            in_split = {k for c in cluster_set for k in usable[c]}
            gene_pool = defaultdict(list)
            for k in in_split:
                gene_pool[info[k]["gene"]].append(k)

            made_by_gene = Counter()
            for gene, want in kept_by_gene.items():
                members = gene_pool.get(gene, [])
                if len(members) < 2:
                    continue
                made, tries = 0, 0
                while made < want and tries < want * 200 + 400:
                    tries += 1
                    a = members[split_rng.integers(len(members))]
                    b = members[split_rng.integers(len(members))]
                    if a == b:
                        continue
                    if info[a]["cluster"] == info[b]["cluster"]:
                        continue
                    if info[a]["klass"] == info[b]["klass"]:
                        continue
                    negatives.append((a, b))
                    made += 1
                made_by_gene[gene] = made

            # 음성을 못 만든 유전자의 양성은 버린다.
            # 안 버리면 그 유전자가 '양성에만 있는 유전자' 가 되어 다시 표지가 된다.
            quota = Counter(made_by_gene)
            trimmed = []
            for a, b in positives:
                gene = info[a]["gene"]
                if quota[gene] > 0:
                    trimmed.append((a, b))
                    quota[gene] -= 1
            return trimmed, negatives

        train, test = build(train_clusters), build(test_clusters)
        if min(len(train[0]), len(test[0])) < 40:
            return None
        if min(len(train[1]), len(test[1])) < 40:
            return None
        return train, test

    summary2 = run_design("설계2 계통고정", make_design2)

    # ============================================================ 설계 3
    log("")
    log("=" * 70)
    log("설계 3 ★★ 계통 고정 + 항원 클래스 고정 (완전 통제)")
    log("=" * 70)
    log("")
    log("설계 2 의 검증이 실패한 이유를 막는다.")
    log("설계 2 에서는 양성이 '같은 항원 집단' 이므로 자동으로 같은 클래스인데")
    log("음성은 '다른 클래스' 였다. 계통이 항원 클래스와 상관되면")
    log("(같은 표적에 같은 V 유전자가 쓰이는 public clonotype 현상이 알려져 있다)")
    log("Framework 가 '클래스' 를 통해 라벨을 맞힐 수 있다.")
    log("")
    log("그래서 음성도 **같은 항원 클래스**에서 뽑는다 (다른 집단, 같은 V 유전자).")
    log("이제 쌍 안에서 계통이 같고, 양성·음성의 클래스 분포도 같다.")
    log("두 경로를 모두 막았다. 여기 남는 것이 있다면 CDR 신호다.")
    log("")

    def make_design3(split_rng):
        clusters = sorted(usable)
        split_rng.shuffle(clusters)
        n_test = max(2, int(len(clusters) * TEST_FRACTION))
        test_clusters = set(clusters[:n_test])
        train_clusters = set(clusters[n_test:])

        def build(cluster_set):
            # 양성: 같은 항원 집단 + 같은 계통. (계통, 클래스) 별로 센다.
            positives_by_key = defaultdict(list)
            for cluster in cluster_set:
                groups = defaultdict(list)
                for k in usable[cluster]:
                    groups[info[k]["gene"]].append(k)
                for gene, same in groups.items():
                    for i in range(len(same)):
                        for j in range(i + 1, len(same)):
                            a, b = same[i], same[j]
                            if info[a]["pdb"] == info[b]["pdb"]:
                                continue
                            if kmer_cosine(cdr3_kmer[a], cdr3_kmer[b]) >= CDR3_CAP:
                                continue
                            positives_by_key[(gene, info[a]["klass"])].append((a, b))
            positives = [p for key in positives_by_key for p in positives_by_key[key]]
            split_rng.shuffle(positives)
            positives = positives[:MAX_POSITIVES]
            want = Counter((info[a]["gene"], info[a]["klass"]) for a, _ in positives)

            # 음성: 같은 계통 + **같은 클래스** + 다른 집단
            in_split = {k for c in cluster_set for k in usable[c]}
            pool = defaultdict(list)
            for k in in_split:
                pool[(info[k]["gene"], info[k]["klass"])].append(k)

            negatives, made = [], Counter()
            for key, count in want.items():
                members = pool.get(key, [])
                if len(members) < 2:
                    continue
                n, tries = 0, 0
                while n < count and tries < count * 200 + 400:
                    tries += 1
                    a = members[split_rng.integers(len(members))]
                    b = members[split_rng.integers(len(members))]
                    if a == b or info[a]["cluster"] == info[b]["cluster"]:
                        continue
                    negatives.append((a, b))
                    n += 1
                made[key] = n

            # 음성을 못 만든 (계통, 클래스) 의 양성은 버린다
            quota = Counter(made)
            trimmed = []
            for a, b in positives:
                key = (info[a]["gene"], info[a]["klass"])
                if quota[key] > 0:
                    trimmed.append((a, b))
                    quota[key] -= 1
            return trimmed, negatives

        train, test = build(train_clusters), build(test_clusters)
        if min(len(train[0]), len(train[1]), len(test[0]), len(test[1])) < 40:
            return None
        return train, test

    summary3 = run_design("설계3 계통+클래스고정", make_design3)

    with (RESULTS / "trackK_designs_v10.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "design", "config", "auc_mean", "auc_sd", "ap_mean", "n_splits"])
        writer.writeheader()
        writer.writerows(design_rows)

    # ---------------------------------------------- 판정
    log("")
    log("=" * 70)
    log("판정")
    log("=" * 70)

    for name, summary in (("설계 1 (계통 묶음 분할)", summary1),
                          ("설계 2 (계통 고정)", summary2),
                          ("설계 3 (계통 + 클래스 고정)", summary3)):
        if not summary:
            continue
        log("")
        log(f"[{name}]")
        full = summary.get("전체 (CDR특징 + VH전체 임베딩)")
        fr = summary.get("대조 A: Framework 임베딩만")
        cdr = summary.get("대조 B: CDR 특징만")
        shuffle = summary.get("대조 C: 라벨 섞음")
        if not (full and shuffle):
            continue

        if fr and (name.startswith("설계 2") or name.startswith("설계 3")):
            # [고침] 처음에는 |fr - 0.5| < 2*sd 로 봤다. sd 가 0.067 이면 허용폭이
            # 0.134 가 되어 0.614 도 '0.5 근처' 로 통과했다. 너무 느슨하다.
            # 기준을 라벨 섞기 대조로 바꾼다 — Framework 단독이 '정보 없음' 이라면
            # 라벨을 섞은 것과 같은 수준이어야 한다.
            log(f"  설계 작동 확인: Framework 임베딩만 = {fr[0]:.3f} ± {fr[1]:.3f}")
            log(f"    기준: 라벨 섞음 {shuffle[0]:.3f} ± {shuffle[1]:.3f} 과 같은 수준인가")
            fr_gap = fr[0] - shuffle[0]
            tolerance = max(shuffle[1], fr[1], 0.02)
            log(f"    차이 {fr_gap:+.3f}, 허용 {tolerance:.3f}")
            if fr_gap <= tolerance:
                log("    -> 라벨 섞음과 같은 수준이다. **쌍 안에서 계통이 지워졌다.**")
                log("       13단계의 4-mer 유사도 상한과 달리 이 통제는 작동한다.")
                log("       따라서 아래 숫자는 계통이 아닌 신호로 읽을 수 있다.")
            else:
                log("    -> 라벨 섞음보다 분명히 높다. **통제가 완전하지 않다.**")
                log("       같은 계통으로 묶었는데도 Framework 가 정보를 준다.")
                log("       남은 경로: 대립유전자 차이, 체세포 초돌연변이, 배정 오류")
                log(f"       (배정 동점률 {float((margins <= 0).mean()) * 100:.1f}% 였다).")
                log("       아래 숫자는 이 몫만큼 깎아서 읽어야 한다.")

        margin = full[0] - shuffle[0]
        # [고침] 처음에는 spread 를 full[1] 하나로 썼다.
        # 분할을 1회만 돌리면 표준편차가 0.000 이 되어 "흔들림의 2배를 넘는다" 가
        # 무조건 통과한다. 14단계에서 분할 1회를 믿은 탓에 틀렸는데 또 같은 구멍을
        # 남길 수는 없다. 분할 수가 적으면 아예 판정하지 않고, 흔들림에는
        # 라벨 섞기 대조의 퍼짐과 최소값 0.02 를 함께 쓴다.
        spread = max(full[1], shuffle[1], 0.02)
        log(f"  전체 모델 {full[0]:.3f} ± {full[1]:.3f}  vs  "
            f"라벨 섞음 {shuffle[0]:.3f} ± {shuffle[1]:.3f}   차이 {margin:+.3f}")
        log(f"  판정에 쓰는 흔들림 = {spread:.3f} "
            f"(전체 {full[1]:.3f} / 섞음 {shuffle[1]:.3f} / 최소 0.020 중 최대)")
        if SPLITS < 3:
            log(f"    -> 분할이 {SPLITS}회뿐이다. **판정하지 않는다.**")
            log("       분할 간 흔들림을 모르면 차이가 신호인지 알 수 없다 (14단계의 교훈).")
            continue
        if margin > 2 * spread and margin > 0.03:
            log("    -> 분할 간 흔들림의 2배를 넘는다. **계통을 통제해도 신호가 남는다.**")
            if cdr:
                log(f"       CDR 특징만으로도 {cdr[0]:.3f} 가 나온다.")
        elif margin > spread:
            log("    -> 흔들림보다는 크지만 2배 안이다. 약한 신호다. 단정하지 않는다.")
        else:
            log("    -> 차이가 분할 간 흔들림 안이다. **계통을 통제하면 신호가 사라진다.**")
            log("       즉 13단계의 결과는 계통으로 설명된다 (14단계 결론과 같다).")

    # ---------------------------------------------- 그림
    if design_rows:
        designs = ["설계1 계통묶음분할", "설계2 계통고정", "설계3 계통+클래스고정"]
        labels_en = {
            "전체 (CDR특징 + VH전체 임베딩)": "full model",
            "대조 A: Framework 임베딩만": "ctrl: framework only",
            "대조 B: CDR 특징만": "ctrl: CDR feats only",
            "CDR 자리 임베딩만": "CDR-site embedding",
            "대조 C: 라벨 섞음": "ctrl: shuffled labels",
        }
        order = list(labels_en)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
        for ax, design in zip(axes, designs):
            rows_d = [r for r in design_rows if r["design"] == design]
            if not rows_d:
                ax.set_visible(False)
                continue
            present = [c for c in order
                       if any(r["config"] == c for r in rows_d)]
            means = [next(r["auc_mean"] for r in rows_d if r["config"] == c)
                     for c in present]
            sds = [next(r["auc_sd"] for r in rows_d if r["config"] == c)
                   for c in present]
            colors = ["#4C72B0" if not c.startswith("대조") else "#C44E52"
                      for c in present]
            ax.bar(range(len(means)), means, yerr=sds, capsize=4, color=colors)
            ax.axhline(0.5, color="#888", ls="--", lw=1)
            ax.set_xticks(range(len(means)))
            ax.set_xticklabels([labels_en[c] for c in present],
                               rotation=25, ha="right", fontsize=8)
            titles = {"설계1 계통묶음분할": "Design 1: unseen V genes",
                      "설계2 계통고정": "Design 2: V gene matched",
                      "설계3 계통+클래스고정": "Design 3: V gene + antigen class matched"}
            ax.set_title(titles[design], fontsize=10)
            ax.set_ylim(0.35, 0.85)
        axes[0].set_ylabel("AUC on unseen antigen clusters")
        fig.suptitle(f"Proper germline control (mean ± sd over {SPLITS} splits)",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(RESULTS / "trackK_fig1_germline_v10.png", dpi=150)
        plt.close(fig)

    log("")
    log(f"결과 저장: {RESULTS}")
    (RESULTS / "trackK_report_v10.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
