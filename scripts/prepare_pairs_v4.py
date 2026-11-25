"""
v4 전처리 — 과제를 '항체만 보고 항원 맞히기'에서 '(항체, 항원) 쌍이 결합하는가'로 바꾼다.

왜 바꾸는가 (v1~v3이 막힌 지점):
  v1~v3의 모델은 **항원을 입력으로 받은 적이 없다.** 항체 서열만 주고
  "이 항체는 9개 항원 중 어디에 붙는가"를 맞히게 했다.
  이 과제는 원리적으로 결합을 배울 수 없다. 항원이 입력에 없으므로
  모델이 할 수 있는 일은 '이 항체가 어느 계통에서 왔는지' 외워서
  그 계통이 많이 나오는 항원을 찍는 것뿐이다.
  v3의 통제 실험이 바로 그것을 보여줬다 (Framework만으로 0.269 -> 통제하면 0.104).

  "AI가 항체-항원 결합을 학습한다"는 말이 성립하려면 모델이
  **두 서열을 함께 보고 둘의 관계를 판단**해야 한다. 그래서 과제를 바꾼다.

    입력:  항체 중쇄 가변영역 서열  +  항원 서열
    출력:  이 둘이 실제로 결합한 쌍인가 (1) 아닌가 (0)

음성(결합하지 않는 쌍)을 어떻게 만드는가 — 이게 이 설계의 핵심이다:
  PDB에는 '결합한 쌍'만 들어 있고 '결합하지 않은 쌍'은 없다.
  그래서 항원을 섞어서 음성을 만든다. 그런데 아무렇게나 섞으면 안 된다.

  순진한 방법의 함정:
    음성 항원을 전체에서 무작위로 뽑으면, 자주 나오는 항원(스파이크 등)이
    양성에도 많고 음성에도 많아져서 빈도가 어긋난다. 그러면 모델은
    '이 항원이 양성에 많이 나오나'만 외워도 점수가 나온다 (= 또 암기).

  v4의 방법 — **짝 바꾸기(permutation)**:
    양성 쌍들의 항원만 서로 맞바꾼다. 그 결과
      · 모든 항체가 양성 1번, 음성 1번씩 등장한다
      · 모든 항원이 양성 1번, 음성 1번씩 등장한다
    즉 **한쪽만 보는 모델은 구조적으로 0.5(찍기)밖에 나올 수 없다.**
    이것이 보장되면, 쌍 모델이 0.5를 넘는 만큼은 '두 서열의 관계'에서 온 것이다.
    (맞바꿀 때 같은 항원 종류끼리는 바꾸지 않는다. 스파이크 항체에 다른 스파이크를
     붙이면 실제로는 결합할 가능성이 높아 거짓 음성이 되기 때문이다.)

v1~v3 방법에서 함께 고친 것:
  ① CDR3 절단 제거 — 정렬 12칸에 의존하지 않고 원본에서 CDR1/CDR2/CDR3을 직접 자른다.
  ② 항원 서열 확보 — 이미 수집한 data/raw/rcsb_entries.jsonl 안에 들어 있었다.
     (v1에서는 항원의 '이름'만 쓰고 서열은 버리고 있었다. 새로 수집하지 않아도 된다.)
  ③ 누수 통제를 분할 기본값으로 — 항체 묶음과 항원 묶음을 따로 만들어 둔다.

출력:
  data/processed/pairs_v4.csv          결합 쌍 (항체, 항원) 원본
  data/processed/antigens_v4.csv       고유 항원 서열 + 묶음 번호
  data/processed/pairs_v4_log.txt      전처리 통계

실행:
  python scripts/prepare_pairs_v4.py
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PATHS, canonical_antigen_class  # noqa: E402

RAW_JSONL = PATHS["data_processed"].parent / "raw" / "rcsb_entries.jsonl"
OUT_DIR = PATHS["data_processed"]
OUT_PAIRS = OUT_DIR / "pairs_v4.csv"
OUT_ANTIGENS = OUT_DIR / "antigens_v4.csv"
OUT_LOG = OUT_DIR / "pairs_v4_log.txt"

# 항체 사슬을 알아보는 말들 (항원 후보에서 빼기 위해)
ANTIBODY_WORDS = ("heavy chain", "light chain", "kappa", "lambda", "vhh",
                  "nanobody", "fab heavy", "fab light", "immunoglobulin",
                  "igg", "antibody", "fv ", "scfv", "single-chain")
HEAVY_WORDS = ("heavy chain", "vhh", "nanobody", "heavy-chain")
LIGHT_WORDS = ("light chain", "kappa", "lambda", "light-chain")

# VH 끝 보존 모티프 (prepare_vh_v1.py 와 같은 규칙을 쓴다)
FR4_MOTIF = re.compile(r"W[GA][QKRHEA]G")
FR4_TAIL = 11
VH_MIN, VH_MAX = 95, 145

ANTIGEN_MIN_LEN = 50
ANTIGEN_MAX_LEN = 1500      # 너무 긴 것은 특징이 희석되므로 자른다 (앞쪽 1500)


# ===================================================================== VH 자르기

def trim_vh(seq):
    matches = list(FR4_MOTIF.finditer(seq))
    if not matches:
        return None
    end = matches[-1].start() + FR4_TAIL
    vh = seq[:end]
    if not (VH_MIN <= len(vh) <= VH_MAX):
        return None
    return vh


# ===================================================================== 원본 CDR

def extract_cdrs(vh):
    """
    원본 VH 서열에서 CDR1 / CDR2 / CDR3 을 직접 잘라낸다.
    정렬 칸 수에 의존하지 않으므로 길이가 그대로 보존된다 (v2~v3의 ① 고침을 끝까지 적용).

    기준점은 항체에서 거의 변하지 않는 세 잔기다 (1단계에서 보존도 1.00으로 확인):
        Cys22  ...  Trp36  ...  Cys96  ...  Trp(FR4)
      CDR1 = Cys22 뒤 4번째부터 Trp36 직전까지
      CDR2 = Trp36 뒤 15번째부터 16잔기 (삽입이 드문 구간이라 고정 창을 쓴다)
      CDR3 = Cys96 다음부터 FR4 의 Trp 직전까지  (= v2의 extract_cdr3 와 같은 규칙)

    못 찾으면 None 을 돌려주고, 쓰는 쪽에서 센다 (버리지 않고 한계로 기록).
    """
    out = {"CDR1": None, "CDR2": None, "CDR3": None}

    # --- CDR3 (가장 중요하고 가장 확실한 기준점을 쓴다)
    matches = list(FR4_MOTIF.finditer(vh))
    if matches:
        motif_start = matches[-1].start()
        cys96 = vh.rfind("C", 0, motif_start)
        if cys96 >= 60:
            cdr3 = vh[cys96 + 1:motif_start]
            if 1 <= len(cdr3) <= 40:
                out["CDR3"] = cdr3

    # --- CDR1
    cys22 = -1
    for i in range(15, min(30, len(vh))):
        if vh[i] == "C":
            cys22 = i
            break
    trp36 = -1
    if cys22 > 0:
        found = vh.find("W", cys22 + 8)
        if 0 < found < cys22 + 30:
            trp36 = found
            cdr1 = vh[cys22 + 4:trp36]
            if 3 <= len(cdr1) <= 15:
                out["CDR1"] = cdr1

    # --- CDR2
    if trp36 > 0:
        start = trp36 + 15
        cdr2 = vh[start:start + 16]
        if len(cdr2) == 16:
            out["CDR2"] = cdr2

    return out


# ===================================================================== 항원 묶음

def cluster_antigens(sequences, threshold=0.7):
    """
    항원 서열을 4-mer 조성의 코사인 유사도로 묶는다.

    왜 쌍별 정렬을 안 쓰는가:
      항원 길이가 51~3423으로 제각각이라 서로 정렬할 수 없고, 1400개를 쌍별로
      정렬하면 너무 오래 걸린다. 4-mer 조성은 '같은 단백질인가'를 가리는 데는
      충분히 쓸 수 있다 (같은 단백질의 변이체끼리는 거의 1.0이 나온다).

    이 묶음은 분할에 쓴다. 시험 세트에 학습 세트와 같은 항원이 들어가지 않게 하려면
    '같은 항원'을 먼저 묶어야 한다.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(4, 4),
                                 lowercase=False, min_df=1)
    features = normalize(vectorizer.fit_transform(sequences))

    n = len(sequences)
    cluster = -np.ones(n, dtype=int)
    current = 0
    for i in range(n):
        if cluster[i] != -1:
            continue
        similarity = (features[i] @ features.T).toarray().ravel()
        members = np.where((similarity >= threshold) & (cluster == -1))[0]
        cluster[members] = current
        current += 1
    return cluster


# ===================================================================== main

def main():
    log_lines = []

    def log(text=""):
        print(text)
        log_lines.append(text)

    if not RAW_JSONL.exists():
        print(f"원본 데이터가 없다: {RAW_JSONL}")
        print("먼저 scripts/collect_pdb_antibodies_v1.py 를 실행하라.")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("=" * 74)
    log("v4 전처리 — (항체, 항원) 결합 쌍 만들기")
    log("=" * 74)

    stats = Counter()
    pairs = []

    with RAW_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            entry = json.loads(line)
            stats["entries"] += 1
            pdb_id = entry.get("rcsb_id", "")
            title = (entry.get("struct") or {}).get("title", "")
            release = ((entry.get("rcsb_accession_info") or {})
                       .get("initial_release_date", "") or "")[:10]

            heavies, antigens = [], []
            for polymer in entry.get("polymer_entities") or []:
                poly = polymer.get("entity_poly") or {}
                if poly.get("rcsb_entity_polymer_type") != "Protein":
                    continue
                sequence = poly.get("pdbx_seq_one_letter_code_can") or ""
                length = poly.get("rcsb_sample_sequence_length") or len(sequence)
                description = ((polymer.get("rcsb_polymer_entity") or {})
                               .get("pdbx_description") or "")
                organisms = polymer.get("rcsb_entity_source_organism") or []
                organism = (organisms[0].get("ncbi_scientific_name", "")
                            if organisms else "")
                lowered = description.lower()

                if any(word in lowered for word in HEAVY_WORDS):
                    heavies.append((polymer.get("rcsb_id", ""), description,
                                    sequence, organism))
                elif any(word in lowered for word in LIGHT_WORDS):
                    continue
                elif any(word in lowered for word in ANTIBODY_WORDS):
                    continue
                elif length >= ANTIGEN_MIN_LEN:
                    antigens.append((polymer.get("rcsb_id", ""), description,
                                     sequence, organism, length))

            if not heavies:
                stats["heavy 없음"] += 1
                continue
            if not antigens:
                stats["항원 없음"] += 1
                continue

            # 항원이 여러 개면 가장 긴 것을 그 구조의 표적으로 본다 (v1과 같은 규칙)
            antigens.sort(key=lambda a: -a[4])
            ag_id, ag_desc, ag_seq, ag_org, ag_len = antigens[0]

            for heavy_id, heavy_desc, heavy_seq, heavy_org in heavies:
                vh = trim_vh(heavy_seq)
                if vh is None:
                    stats["VH 자르기 실패"] += 1
                    continue
                cdrs = extract_cdrs(vh)
                for name in ("CDR1", "CDR2", "CDR3"):
                    if cdrs[name] is None:
                        stats[f"{name} 추출 실패"] += 1
                pairs.append({
                    "pdb_id": pdb_id,
                    "heavy_entity": heavy_id,
                    "vh_seq": vh,
                    "cdr1": cdrs["CDR1"] or "",
                    "cdr2": cdrs["CDR2"] or "",
                    "cdr3": cdrs["CDR3"] or "",
                    "heavy_organism": heavy_org,
                    "antigen_entity": ag_id,
                    "antigen_desc": ag_desc,
                    "antigen_organism": ag_org,
                    "antigen_len": ag_len,
                    "antigen_seq": ag_seq[:ANTIGEN_MAX_LEN],
                    "antigen_class": canonical_antigen_class(ag_desc, ag_org),
                    "entry_title": title,
                    "release_date": release,
                })
                stats["쌍 만듦"] += 1

    log("")
    for key, value in stats.most_common():
        log(f"  {key:20s} {value}")

    # ------------------------------------------------- 중복 제거
    # 같은 (VH 서열, 항원 서열) 조합은 한 번만 쓴다.
    # PDB 에는 같은 항체-항원 복합체가 여러 구조로 올라와 있어서 그대로 두면
    # 학습/시험 양쪽에 같은 쌍이 들어간다 (누수).
    seen = {}
    for row in pairs:
        key = (row["vh_seq"], row["antigen_seq"])
        if key not in seen:
            seen[key] = row
    unique_pairs = list(seen.values())
    log("")
    log(f"  쌍 {len(pairs)}개 -> 중복 제거 후 {len(unique_pairs)}개")
    log(f"  고유 항체 VH {len({r['vh_seq'] for r in unique_pairs})}개")
    log(f"  고유 항원 서열 {len({r['antigen_seq'] for r in unique_pairs})}개")

    cdr3_ok = sum(1 for r in unique_pairs if r["cdr3"])
    cdr3_len = [len(r["cdr3"]) for r in unique_pairs if r["cdr3"]]
    log("")
    log("  [고침 ① 확인] 원본에서 직접 자른 CDR 길이 (정렬 칸에 의존하지 않음)")
    log(f"    CDR3 추출 {cdr3_ok}/{len(unique_pairs)}개, "
        f"길이 평균 {np.mean(cdr3_len):.1f} 최대 {max(cdr3_len)}")
    for name in ("cdr1", "cdr2"):
        lengths = [len(r[name]) for r in unique_pairs if r[name]]
        log(f"    {name.upper()} 추출 {len(lengths)}개, "
            f"길이 평균 {np.mean(lengths):.1f} 최소 {min(lengths)} 최대 {max(lengths)}")

    # ------------------------------------------------- 항원 묶기
    antigen_sequences = sorted({r["antigen_seq"] for r in unique_pairs})
    log("")
    log(f"  고유 항원 {len(antigen_sequences)}개를 4-mer 유사도로 묶는다...")
    antigen_cluster = cluster_antigens(antigen_sequences)
    cluster_of = {seq: int(c) for seq, c in zip(antigen_sequences, antigen_cluster)}
    log(f"    -> 항원 묶음 {len(set(cluster_of.values()))}개")
    sizes = Counter(cluster_of.values())
    log(f"    가장 큰 묶음 크기: "
        f"{[c for _, c in sizes.most_common(5)]}")

    for row in unique_pairs:
        row["antigen_cluster"] = cluster_of[row["antigen_seq"]]

    # ------------------------------------------------- 저장
    fieldnames = ["pdb_id", "heavy_entity", "vh_seq", "cdr1", "cdr2", "cdr3",
                  "heavy_organism", "antigen_entity", "antigen_desc",
                  "antigen_organism", "antigen_len", "antigen_class",
                  "antigen_cluster", "antigen_seq", "entry_title", "release_date"]
    with OUT_PAIRS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unique_pairs)

    with OUT_ANTIGENS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["antigen_cluster", "length",
                                                    "antigen_seq"])
        writer.writeheader()
        for seq in antigen_sequences:
            writer.writerow({"antigen_cluster": cluster_of[seq],
                             "length": len(seq), "antigen_seq": seq})

    log("")
    log(f"  저장: {OUT_PAIRS}")
    log(f"  저장: {OUT_ANTIGENS}")
    OUT_LOG.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
