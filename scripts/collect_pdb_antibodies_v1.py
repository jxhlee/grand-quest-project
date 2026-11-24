"""
1단계 데이터 수집 (v1) — RCSB PDB에서 항체 중쇄 서열과 항원 정보를 모은다.

왜 RCSB PDB인가 (2026-11-24 기록):
  처음에는 CoV-AbDab와 OAS(둘 다 옥스퍼드 OPIG)에서 데이터를 받으려 했지만
  두 사이트가 모두 HTTP 503을 돌려주어 접속하지 못했다. 대안으로 RCSB PDB를 골랐다.
  RCSB를 쓰면 얻는 이점:
    - 중쇄 아미노산 서열          -> 1단계(보존도/엔트로피 분석)
    - 같은 구조에 들어 있는 항원  -> 2단계(결합 대상 분류)의 라벨
    - PDB ID                      -> 3단계(구조 정보 활용)로 바로 연결

수집 방법:
  1) RCSB Search API로 "heavy chain" 설명을 가진 단백질 polymer entity를 검색한다.
     (길이 110~260: Fab 중쇄 / scFv / 단일 가변영역 범위. Fc 전체나 전체 IgG는 제외)
  2) 검색된 entity가 속한 PDB entry 목록을 뽑는다.
  3) RCSB GraphQL API로 entry를 묶음(batch)으로 조회해 그 안의 모든 사슬 정보를 받는다.
  4) 각 사슬 설명을 중쇄 / 경쇄 / 항원으로 분류해 CSV 한 줄로 정리한다.

출력:
  data/raw/rcsb_entries.jsonl           API 원본 응답 (수정하지 않음)
  data/processed/antibody_dataset_v1.csv 정리한 표

실행:
  python scripts/collect_pdb_antibodies_v1.py
"""

import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_JSONL = RAW_DIR / "rcsb_entries.jsonl"
OUT_CSV = PROCESSED_DIR / "antibody_dataset_v1.csv"

# 가변영역 하나가 들어갈 수 있는 길이 범위. 너무 짧으면 조각, 너무 길면 전체 항체다.
MIN_LEN, MAX_LEN = 110, 260
BATCH_SIZE = 50          # GraphQL 한 번에 조회할 entry 수
SEARCH_PAGE = 1000       # Search API 한 번에 받을 결과 수
SLEEP = 0.4              # API 부담을 줄이기 위한 대기 시간(초)

AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def post_json(url, payload, retries=3):
    """JSON을 POST하고 JSON을 받는다. 실패하면 잠시 쉬고 다시 시도한다."""
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            wait = 2 ** attempt
            print(f"    요청 실패({exc}) — {wait}초 후 재시도 {attempt + 1}/{retries}")
            time.sleep(wait)
    raise RuntimeError(f"{url} 요청이 {retries}번 모두 실패했다.")


# ---------------------------------------------------------------- 1) 검색

def search_heavy_chain_entities():
    """중쇄로 보이는 polymer entity ID를 모두 가져온다. 예: '7K43_2'"""
    query = {
        "type": "group",
        "logical_operator": "and",
        "nodes": [
            {"type": "terminal", "service": "full_text",
             "parameters": {"value": "antibody"}},
            {"type": "terminal", "service": "text",
             "parameters": {"attribute": "entity_poly.rcsb_entity_polymer_type",
                            "operator": "exact_match", "value": "Protein"}},
            {"type": "terminal", "service": "text",
             "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length",
                            "operator": "range",
                            "value": {"from": MIN_LEN, "to": MAX_LEN}}},
            {"type": "terminal", "service": "text",
             "parameters": {"attribute": "rcsb_polymer_entity.pdbx_description",
                            "operator": "contains_phrase", "value": "heavy chain"}},
        ],
    }

    ids, start, total = [], 0, None
    while True:
        payload = {
            "query": query,
            "return_type": "polymer_entity",
            "request_options": {
                "paginate": {"start": start, "rows": SEARCH_PAGE},
                "results_content_type": ["experimental"],
            },
        }
        result = post_json(SEARCH_URL, payload)
        if total is None:
            total = result.get("total_count", 0)
            print(f"  검색된 중쇄 entity 수: {total}")
        hits = result.get("result_set", [])
        if not hits:
            break
        ids.extend(hit["identifier"] for hit in hits)
        start += len(hits)
        print(f"  {start}/{total} 수집")
        if start >= total:
            break
        time.sleep(SLEEP)
    return ids


# ---------------------------------------------------------------- 2) 상세 조회

GRAPHQL_QUERY = """
query($ids:[String!]!){
  entries(entry_ids:$ids){
    rcsb_id
    struct{ title }
    rcsb_accession_info{ initial_release_date }
    exptl{ method }
    polymer_entities{
      rcsb_id
      entity_poly{
        pdbx_seq_one_letter_code_can
        rcsb_sample_sequence_length
        rcsb_entity_polymer_type
      }
      rcsb_polymer_entity{ pdbx_description }
      rcsb_entity_source_organism{ ncbi_scientific_name }
    }
  }
}
"""


def fetch_entries(entry_ids):
    """entry를 묶음으로 조회하고 원본 JSON을 jsonl로 저장하면서 리스트로 돌려준다."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    with RAW_JSONL.open("w", encoding="utf-8") as handle:
        for i in range(0, len(entry_ids), BATCH_SIZE):
            batch = entry_ids[i:i + BATCH_SIZE]
            result = post_json(GRAPHQL_URL, {"query": GRAPHQL_QUERY,
                                             "variables": {"ids": batch}})
            if "errors" in result:
                print("    GraphQL 오류:", json.dumps(result["errors"])[:300])
            for entry in (result.get("data", {}).get("entries") or []):
                if entry is None:
                    continue
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                entries.append(entry)
            print(f"  entry {min(i + BATCH_SIZE, len(entry_ids))}/{len(entry_ids)} 조회")
            time.sleep(SLEEP)
    return entries


# ---------------------------------------------------------------- 3) 분류·정리

def classify_chain(description):
    """사슬 설명 문자열을 보고 중쇄 / 경쇄 / 그 외(항원 후보)로 나눈다."""
    text = (description or "").lower()
    if "heavy chain" in text or re.search(r"\bvhh\b|nanobody", text):
        return "heavy"
    if "light chain" in text or "kappa" in text or "lambda" in text:
        return "light"
    return "other"


def clean_seq(seq):
    """표준 20개 아미노산만 남은 서열인지 확인한다. 아니면 None."""
    if not seq:
        return None
    seq = seq.strip().upper()
    if not seq or not set(seq) <= AA20:
        return None
    return seq


def normalize_antigen(description):
    """항원 이름을 라벨로 쓰기 쉽게 다듬는다 (대소문자/공백만 정리)."""
    return re.sub(r"\s+", " ", (description or "").strip())


def build_rows(entries):
    rows, skipped = [], {"항원없음": 0, "중쇄없음": 0, "서열이상": 0}
    for entry in entries:
        pdb_id = entry["rcsb_id"]
        title = ((entry.get("struct") or {}).get("title") or "").strip()
        date = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        methods = ";".join(m.get("method", "") for m in (entry.get("exptl") or []))

        heavies, lights, others = [], [], []
        for ent in (entry.get("polymer_entities") or []):
            poly = ent.get("entity_poly") or {}
            if poly.get("rcsb_entity_polymer_type") != "Protein":
                continue
            desc = ((ent.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
            seq = poly.get("pdbx_seq_one_letter_code_can")
            length = poly.get("rcsb_sample_sequence_length")
            orgs = [o.get("ncbi_scientific_name") for o in (ent.get("rcsb_entity_source_organism") or [])]
            record = {"entity_id": ent["rcsb_id"], "desc": desc, "seq": seq,
                      "length": length, "organism": orgs[0] if orgs else ""}
            kind = classify_chain(desc)
            (heavies if kind == "heavy" else lights if kind == "light" else others).append(record)

        if not heavies:
            skipped["중쇄없음"] += 1
            continue

        # 항원: 중쇄도 경쇄도 아닌 사슬 중 가장 긴 것 하나를 대표로 본다.
        antigens = [o for o in others if (o["length"] or 0) >= 50]
        antigen = max(antigens, key=lambda o: o["length"]) if antigens else None

        for heavy in heavies:
            hseq = clean_seq(heavy["seq"])
            if hseq is None or not (MIN_LEN <= len(hseq) <= MAX_LEN):
                skipped["서열이상"] += 1
                continue
            light = lights[0] if lights else None
            rows.append({
                "pdb_id": pdb_id,
                "heavy_entity": heavy["entity_id"],
                "heavy_desc": heavy["desc"],
                "heavy_len": len(hseq),
                "heavy_seq": hseq,
                "light_seq": clean_seq(light["seq"]) or "" if light else "",
                "heavy_organism": heavy["organism"],
                "antigen_desc": normalize_antigen(antigen["desc"]) if antigen else "",
                "antigen_len": antigen["length"] if antigen else "",
                "antigen_organism": antigen["organism"] if antigen else "",
                "has_antigen": bool(antigen),
                "entry_title": title,
                "release_date": date,
                "method": methods,
            })
            if not antigen:
                skipped["항원없음"] += 1
    return rows, skipped


# ---------------------------------------------------------------- main

def main():
    print("[1/3] RCSB Search API로 중쇄 entity 검색")
    entity_ids = search_heavy_chain_entities()
    entry_ids = sorted({eid.split("_")[0] for eid in entity_ids})
    print(f"  -> 중복 제거한 PDB entry 수: {len(entry_ids)}")

    print("[2/3] GraphQL로 entry 상세 조회")
    entries = fetch_entries(entry_ids)
    print(f"  -> 받은 entry 수: {len(entries)} (원본: {RAW_JSONL})")

    print("[3/3] 중쇄/경쇄/항원 분류 후 CSV 저장")
    rows, skipped = build_rows(entries)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["pdb_id", "heavy_entity", "heavy_desc", "heavy_len", "heavy_seq",
              "light_seq", "heavy_organism", "antigen_desc", "antigen_len",
              "antigen_organism", "has_antigen", "entry_title", "release_date", "method"]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with_ag = sum(1 for r in rows if r["has_antigen"])
    print(f"\n완료: 중쇄 서열 {len(rows)}개 (항원 정보 있음 {with_ag}개)")
    print("건너뛴 경우:", skipped)
    print("저장:", OUT_CSV)


if __name__ == "__main__":
    sys.exit(main())
