"""
학습·저장·예측.

세 모델이 있다.

  paratope_seq   서열만으로 항체 잔기별 파라토프 확률     (27단계 ② 설정)
  paratope_3d    구조까지 쓸 때의 파라토프 확률            (27단계 ⑤ 설정)
  epitope_3d     항원 구조에서 잔기별 에피토프 확률        (18단계 ⑧+잔기 설정)

여기서 중요한 규칙 두 가지.

① **성능은 교차검증으로 재고, 서비스용 모델은 전체로 다시 학습한다.**
   두 개는 다른 모델이다. `gq info` 가 보여주는 숫자는 교차검증 값이고,
   `gq paratope` 가 쓰는 것은 전체 학습 모델이다. 교차검증 값이 전체 학습
   모델의 성능이라고 말할 수는 없지만(더 좋을 것이다), 그보다 나쁘지는
   않다고 볼 근거는 있다 — 데이터가 늘었을 뿐이다.

② **분할은 항원 집단 단위다.** 무작위로 나누면 거의 같은 구조가 학습과
   시험 양쪽에 들어가 성능이 부풀려진다. 18·20·27단계와 같은 분할을 쓴다.

에피토프 모델에서 **언어모델 임베딩과 서열 창을 뺐다.** 18단계에서 ⑦(전부)
0.789 와 ⑧(기하만) 0.752 의 차이가 작았고, 특히 평가 지표인 구조별 상위25
정밀도는 0.270 대 0.260 으로 거의 같았다. 임베딩을 넣으면 LM 파일과 900자
제한이 딸려 오는데 얻는 것이 그만큼이 아니라고 판단했다. 이것은 성능을
조금 포기한 **선택**이고, 교차검증으로 실제 값을 다시 재서 보여준다.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gqkit import geometry as geo  # noqa: E402
from gqkit.numbering import REGION_ORDER  # noqa: E402
from stage17_epitope_3d_v12 import AA20  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = PROJECT_ROOT / "results"
DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = RESULTS / "gq_models"

SEED = 20261205
SEEDS = (20261205, 7, 99)
N_SPLITS = 5
GBM = dict(max_iter=250, learning_rate=0.08, max_depth=6, l2_regularization=1.0)
CONTACT_CUTOFF = 4.5

# 구조 내 순위를 매길 항목 (18단계와 같다)
RANK_KEYS = ["rsa", "sasa", "protrusion", "p10_rsa_mean", "p14_rsa_mean"]

REGION_INDEX = {name: i for i, name in enumerate(REGION_ORDER)}
_FALLBACK_REGION = REGION_INDEX["CDR2"]     # 27단계와 같은 기본값


# ===================================================================== 특징

def _residue_onehot(letters):
    out = np.zeros((len(letters), 20), dtype=np.float32)
    for i, letter in enumerate(letters):
        slot = AA20.find(letter)
        if slot >= 0:
            out[i, slot] = 1.0
    return out


def _region_onehot(names):
    out = np.zeros((len(names), len(REGION_ORDER)), dtype=np.float32)
    for i, name in enumerate(names):
        out[i, REGION_INDEX.get(name, _FALLBACK_REGION)] = 1.0
    return out


PRIOR_SMOOTHING = 20.0      # 자리별 표본이 적을 때 전체 평균으로 끌어당기는 세기


def positional_prior_table(rows, labels, mask, smoothing=PRIOR_SMOOTHING):
    """
    (사슬, IMGT 번호) -> 접촉률 표. **학습 겹에서만** 만들어야 한다.

    표본이 적은 번호는 그대로 쓰면 0% 나 100% 가 되어 과적합한다. 그래서
    전체 평균 쪽으로 끌어당긴다 (경험적 베이즈 수축):

        추정치 = (접촉 수 + s·전체평균) / (잔기 수 + s)

    s = 20 이면 잔기 20개인 번호는 자기 비율과 전체 평균을 반반 섞는다.
    """
    labels = np.asarray(labels)
    fallback = float(labels[mask].mean())
    counts = defaultdict(lambda: [0, 0])
    for i in np.where(mask)[0]:
        key = (rows[i]["role"], rows[i]["imgt"])
        counts[key][0] += 1
        counts[key][1] += int(labels[i])
    table = {}
    for key, (total, positive) in counts.items():
        table[key] = (positive + smoothing * fallback) / (total + smoothing)
    return {"table": table, "fallback": fallback, "smoothing": smoothing}


def _prior_column(rows, prior):
    table, fallback = prior["table"], prior["fallback"]
    return np.array([[table.get((r["role"], r["imgt"]), fallback)]
                     for r in rows], dtype=np.float32)


def paratope_features(rows, use_geometry, prior=None,
                      use_sequence=False):
    """
    rows: [{role, residue, region, imgt, (geometry...)}]
    서열 모드와 구조 모드의 열 순서를 **여기 한 곳에서만** 정한다.
    학습과 예측이 같은 함수를 쓰므로 어긋날 수 없다.

    prior 를 주면 맨 앞에 '이 자리의 과거 접촉률' 열이 하나 붙는다.

    ★ 왜 이 열을 넣었나 — 기준선을 재 보고 알았다. (사슬, IMGT 번호) 접촉률
      표 **하나만으로 AUC 0.9165** 가 나온다. 모델 없이, 아미노산도 3차원도
      안 보고. 그러면 GBM 은 영역 one-hot(14칸)과 번호 1칸에서 그 표를
      **다시 배우는 데** 용량을 쓰고 있었던 셈이다. 표를 직접 주면 그 용량을
      나머지(아미노산·3차원)에 쓸 수 있다.

      표는 반드시 **학습 겹에서만** 만들어야 한다. 전체로 만들면 시험 겹의
      라벨이 표를 통해 새어 든다 (목표 부호화의 전형적 함정).
    """
    blocks = []
    if prior is not None:
        blocks.append(_prior_column(rows, prior))
    blocks += [_region_onehot([r["region"] for r in rows]),
               np.array([[float(r["imgt"])] for r in rows], dtype=np.float32),
               _residue_onehot([r["residue"] for r in rows])]
    if use_sequence:
        blocks.append(np.array(
            [[float(r[f]) for f in SEQ_CONTEXT_FIELDS] for r in rows],
            dtype=np.float32))
    if use_geometry:
        blocks.append(np.array(
            [[float(r[f]) for f in geo.ANTIBODY_FIELDS] for r in rows],
            dtype=np.float32))
    return np.hstack(blocks)


def add_ranks(rows):
    """
    한 구조 안에서의 백분위를 각 행에 넣는다 (키 'rank_<항목>').

    왜 필요한가: 노출도의 절대 수준은 단백질마다 다르다. 작고 둥근 단백질은
    전체가 노출되어 있고 큰 복합체는 대부분 묻혀 있다. 모델이 "이 구조 안에서
    상대적으로 드러난 곳" 을 보게 하려면 구조 내 순위를 줘야 한다.
    18단계에서 이 특징이 AP 를 0.245 -> 0.264 로 올렸다.
    """
    # ★ 순위는 **사슬 안에서** 매긴다. 학습 쪽(any_chain)은 구조마다 사슬
    #   하나만 남기므로 자동으로 사슬 단위였는데, 예측 쪽에서 `--chain A,B,C`
    #   를 받으면 세 사슬을 섞어 순위를 매기게 되어 학습 때와 달라진다.
    #   그래서 양쪽 모두 사슬 단위로 못 박는다.
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("pdb", ""),
                row.get("chain") or row.get("role", ""))].append(row)
    for group in groups.values():
        for key in RANK_KEYS:
            values = np.array([float(r[key]) for r in group])
            order = values.argsort().argsort().astype(np.float64)
            percentile = order / max(1, len(values) - 1)
            for i, row in enumerate(group):
                row["rank_" + key] = float(percentile[i])
    return rows


# 서열 문맥 특징 (±4 창의 물리화학 성질 6개 + 사슬 내 상대위치·길이 2개).
# 언어모델 파일이 필요 없는 것만 골랐다 — 17단계의 physchem_window 와 같다.
SEQ_CONTEXT_FIELDS = ["w_hydro", "w_charge", "w_aromatic", "w_polar",
                      "w_volume", "w_glycine", "relative_position",
                      "chain_length"]


def add_sequence_context(rows):
    """
    사슬마다 잔기를 위치 순으로 늘어놓고 ±4 창의 성질을 계산해 넣는다.

    ★ 학습과 예측이 같은 서열을 보게 하는 것이 핵심이다. 학습 쪽은 기하
      캐시의 `residue` 열을 raw_position 순으로 이어서 서열을 만든다. 예측
      쪽은 구조에서 읽은 관측 서열을 쓴다. 둘은 같다 — 관측 잔기를
      기준위치 순으로 늘어놓은 것이 곧 관측 서열이고, 정렬이 단조라서
      순서가 뒤바뀌지 않는다. 좌표 없는 잔기는 양쪽에서 똑같이 빠진다.
    """
    from stage17_epitope_3d_v12 import physchem_window
    by_chain = defaultdict(list)
    for row in rows:
        by_chain[(row["pdb"],
                  row.get("chain") or row.get("role", ""))].append(row)
    for group in by_chain.values():
        group.sort(key=lambda r: r["position"])
        sequence = "".join(r["residue"] for r in group)
        total = len(sequence)
        for index, row in enumerate(group):
            window = physchem_window(sequence, index)
            for name, value in zip(SEQ_CONTEXT_FIELDS[:6], window):
                row[name] = float(value)
            row["relative_position"] = index / max(1, total - 1)
            row["chain_length"] = float(total)
    return rows


def epitope_features(rows, use_sequence=True):
    """rows 는 add_ranks() (와 use_sequence 면 add_sequence_context()) 를
    이미 거친 것이어야 한다."""
    blocks = [
        _residue_onehot([r["residue"] for r in rows]),
        np.array([[float(r[f]) for f in geo.ANTIGEN_FIELDS] for r in rows],
                 dtype=np.float32),
        np.array([[r["rank_" + k] for k in RANK_KEYS] for r in rows],
                 dtype=np.float32),
    ]
    if use_sequence:
        blocks.append(np.array(
            [[float(r[f]) for f in SEQ_CONTEXT_FIELDS] for r in rows],
            dtype=np.float32))
    return np.hstack(blocks)


# ===================================================================== 학습 데이터

def _clusters():
    """heavy_entity / pdb_id -> 항원 집단. 18·27단계와 같은 출처."""
    by_entity, by_pdb = {}, {}
    with (DATA / "pairs_v4.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_entity.setdefault(row["heavy_entity"], row["antigen_cluster"])
            by_pdb.setdefault(row["pdb_id"], row["antigen_cluster"])
    return by_entity, by_pdb


def _numbering_cache(log=print):
    """
    각 구조의 중쇄·경쇄에 IMGT 번호를 매겨 캐시한다.

    ★ 왜 27단계가 저장한 영역표를 그냥 안 쓰는가 (처음엔 그렇게 했다):
      trackW_regions_v22.csv 의 new_region 열은 **경쇄만** IMGT 로 나눈 것이고
      중쇄는 20단계의 모티프 기반 영역을 그대로 둔 것이다. 27단계에서는
      "경쇄를 쪼개면 좋아지는가" 만 물었으니 그래도 됐다.

      그런데 예측할 때는 pairs_v4.csv 의 cdr1/2/3 문자열이 없다. 새 서열에는
      그런 표가 없으니 중쇄 영역도 IMGT 로 매길 수밖에 없다. 그러면 학습은
      모티프 영역, 예측은 IMGT 영역이 되어 **같은 이름의 다른 좌표**가 모델에
      들어간다. 경고는 안 뜬다. 그래서 학습 쪽을 예측 쪽에 맞춘다 —
      중쇄도 IMGT 로 다시 매긴다.

      이 때문에 아래 교차검증 숫자는 27단계 ⑤(AUC 0.9398)와 정확히 같지
      않다. 중쇄 영역 정의가 다르니 당연하다. 27단계에서 재 보니 두 정의는
      89.0% 일치하고 어긋남의 대부분은 IMGT CDR2(56-65)와 Kabat CDR-H2 의
      정의 차이였다.
    """
    from gqkit import numbering as nb
    path = RESULTS / "gq_numbering_cache_v2.csv"
    if path.exists():
        out = {}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                out[(row["pdb_id"], row["role"], int(row["position"]))] = (
                    row["region"], float(row["imgt"]))
        log(f"    번호 캐시에서 불러옴: {len(out):,}자리 ({path.name})")
        return out

    log("    중쇄·경쇄에 IMGT 번호를 매긴다 (처음 한 번만, 몇 분 걸린다)...")
    structures = {}
    with (RESULTS / "trackB2_structures_v2.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            structures[row["pdb_id"]] = row
    out, rows = {}, []
    for n, (pdb, record) in enumerate(sorted(structures.items()), start=1):
        for role, key in (("H", "heavy_seq"), ("L", "light_seq")):
            sequence = record.get(key) or ""
            if not sequence:
                continue
            result = nb.number(sequence, role)
            if result is None:
                continue
            # ★ 불변영역을 여기서도 잘라낸다. trackB2 의 light_seq 8개는
            #   CL 까지 들어 있어 길이가 216 까지 간다(중쇄는 전부 142 이하).
            #   예측 쪽은 Fab 구조에서 CH1/CL 을 자르므로, 학습 쪽도 같이
            #   잘라야 'FR4' 라는 이름이 양쪽에서 같은 것을 뜻한다.
            fv_end = nb.variable_domain_end(result, len(sequence))
            for position in range(1, len(sequence) + 1):
                region = nb.region_label(result, position, role, fv_end)
                imgt = nb.imgt_value(result, position, region)
                out[(pdb, role, position)] = (region, imgt)
                rows.append({"pdb_id": pdb, "role": role, "position": position,
                             "region": region, "imgt": imgt})
        if n % 50 == 0:
            log(f"      {n}/{len(structures)} 구조")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log(f"    저장: {path.name} ({len(rows):,}자리)")
    return out


def load_paratope_training(log=print):
    """
    20단계가 저장한 기하 캐시(특징·라벨) + IMGT 번호(영역).

    기하와 라벨은 trackP_antibody_geom_v15.csv 에서 그대로 가져온다.
    영역·IMGT 번호는 _numbering_cache() 로 **예측과 같은 방식으로** 다시 매긴다.
    """
    numbering = _numbering_cache(log=log)
    _by_entity, by_pdb = _clusters()
    rows, skipped = [], 0
    with (RESULTS / "trackP_antibody_geom_v15.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pdb, role = row["pdb_id"], row["role"]
            position = int(row["raw_position"])
            cluster = by_pdb.get(pdb)
            found = numbering.get((pdb, role, position))
            if cluster is None or found is None:
                skipped += 1
                continue
            region, imgt = found
            if region == "C":            # 불변영역 — 가변영역 모델의 대상이 아니다
                skipped += 1
                continue
            item = {"pdb": pdb, "role": role, "cluster": cluster,
                    "position": position, "residue": row["residue"],
                    "region": region, "imgt": imgt,
                    "label": int(row["paratope"])}
            for field in geo.ANTIBODY_FIELDS:
                item[field] = float(row[field])
            rows.append(item)
    if skipped:
        log(f"    번호가 없거나 불변영역이라 빠진 잔기 {skipped:,}개")
    return rows


def epitope_contact_cache(log=print):
    """
    항원 잔기별 '항체까지의 최소 거리' 를 **사슬마다 따로** 계산해 캐시한다.

    ★ 왜 다시 계산하나 — 처음엔 18단계의 라벨(trackB2_epitope_v2.csv)을
      그대로 썼다. 그 라벨은 `(pdb, 기준서열 위치)` 단위다. 그런데 18단계가
      저장한 기하 캐시는 **사슬별로** 행이 있다 (204,841행이지만 서로 다른
      기준위치는 83,974개뿐이다 — 같은 위치가 사슬 2~12개에 중복된다).

      스파이크 삼량체처럼 사슬이 여러 개면, 항체가 A 사슬만 건드렸어도
      B·C 사슬의 같은 번호 자리까지 **양성**이 된다. 실제로 기준위치
      83,974개 중 한 사슬에만 나타나는 것은 24,987개(30%)뿐이다.
      즉 라벨의 70%가 중복 위험에 걸려 있었다.

      (18단계 본체는 이 문제가 없었다 — 기하를 `(pdb, 기준위치)` 로 접어
      사슬 하나만 남겼기 때문이다. 대신 계산해 둔 행의 59%를 버렸다.
      나는 전부 쓰면서 라벨을 접은 채로 둔 것이고, 그게 틀렸다.)

    그래서 cif 를 다시 읽어 **관측 잔기 하나하나**에 대해 항체 원자까지의
    최소 거리를 잰다. 이러면 예측할 때 `--antibody-chain` 으로 채점하는
    기준과 **정의가 완전히 같아진다.**
    """
    path = RESULTS / "gq_epitope_contacts.csv"
    if path.exists():
        out = {}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                out[(row["pdb_id"], row["chain"],
                     int(row["raw_position"]))] = float(row["min_distance"])
        log(f"    접촉 캐시에서 불러옴: {len(out):,}자리 ({path.name})")
        return out

    from gqkit import numbering as nb
    from stage17_epitope_3d_v12 import chain_sequence, map_observed

    log("    cif 에서 항원-항체 최소거리를 사슬별로 계산한다 "
        "(처음 한 번만, 10분쯤)...")
    structures = []
    with (RESULTS / "trackB2_structures_v2.csv").open(
            encoding="utf-8", newline="") as handle:
        structures = list(csv.DictReader(handle))
    aligner = nb.aligner()
    struct_dir = PROJECT_ROOT / "data" / "raw" / "structures"

    out, rows, failed = {}, [], 0
    for n, record in enumerate(structures, start=1):
        pdb = record["pdb_id"]
        path_cif = struct_dir / f"{pdb}.cif"
        antigen_ids = [c for c in record["antigen_chains"].split(";") if c]
        antibody_ids = [c for c in (record["heavy_chain"],
                                    record["light_chain"]) if c]
        reference = record["antigen_seq"]
        if not path_cif.exists() or not antigen_ids or not antibody_ids \
                or not reference:
            failed += 1
            continue
        try:
            model = geo.load_model(path_cif)
            distances = geo.contact_labels(model, antigen_ids, antibody_ids)
        except Exception:                                   # noqa: BLE001
            failed += 1
            continue
        for chain_id in antigen_ids:
            if chain_id not in model:
                continue
            sequence, _residues = chain_sequence(model[chain_id])
            if len(sequence) < 20:
                continue
            mapping = map_observed(
                aligner, reference[:len(sequence) + 50], sequence)
            for index, reference_index in enumerate(mapping):
                if reference_index is None:
                    continue
                distance = distances.get((chain_id, index))
                if distance is None:
                    continue
                key = (pdb, chain_id, reference_index + 1)
                out[key] = distance
                rows.append({"pdb_id": pdb, "chain": chain_id,
                             "raw_position": reference_index + 1,
                             "min_distance": round(distance, 3)})
        if n % 50 == 0:
            log(f"      {n}/{len(structures)} 구조  ({len(rows):,}자리)")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log(f"    저장: {path.name} ({len(rows):,}자리, 실패 {failed}개 구조)")
    return out


EPITOPE_LABELS = ("any_chain", "engaged_chain", "per_chain")


def load_epitope_training(log=print, labelling="any_chain"):
    """
    18단계가 저장한 기하 캐시 + 사슬별로 다시 계산한 접촉 거리.

    ★★ 라벨을 **세 번** 바꿨다. 두 번 틀렸고 그 과정을 남긴다.

    ① `per_chain` (두 번째 시도) — 관측 잔기마다 항체까지의 거리를 재서
       라벨을 붙였다. 중복은 없어졌는데 **대칭 잡음**이 생겼다.
       사슬 복사본이 2개 이상인 기준위치 58,987개 중 **3,325개는 일부
       복사본만 닿는다** (1/2, 1/3, 1/4 …). 삼량체에서 항체가 A 사슬에
       붙었으면 화학적으로 똑같은 B·C 의 같은 자리는 **0** 이 된다.
       어느 복사본에 붙는지는 결정 구조의 우연이고, 모델이 구별할 방법이
       **원리적으로 없다.** 양성 기준위치 5,677개 중 59% 가 이 잡음에
       걸린다. 그래서 AP 가 0.273 -> 0.093 으로 무너졌다.

    ② 첫 번째 시도 (`(pdb, 기준위치)` 로 접힌 18단계 라벨 + 사슬별 기하)
       — 반대로 **과대 집계**였다. A 만 닿아도 B·C 가 양성이 됐다.

    ③ `any_chain` (지금 쓰는 것) — 기준위치마다 행을 **하나만** 둔다.
       라벨은 "어느 사슬에서든 닿았나". 중복도 없고 대칭 잡음도 없다.
       묻는 것은 "이 자리가 항원성이 있나" 이고, 26단계에서 답할 수 있는
       질문이라고 확인한 바로 그 질문이다. 양성 비율 6.76%.
       (기하를 어느 사슬에서 가져올지는 **라벨을 보지 않고** 정한다 —
        그 구조에서 관측 잔기가 가장 많은 사슬, 같으면 알파벳 순.)

    ④ `engaged_chain` (비교용) — 구조마다 접촉이 가장 많은 사슬 하나만
       남기고 그 사슬의 per-chain 라벨을 쓴다. 대칭 잡음이 없고 "이 항체
       대 이 프로토머" 라는 더 좁은 질문이 된다. 다만 사슬을 **라벨로**
       고르므로 선택 효과가 있다 — 노출이 좋은 사슬이 뽑힌다.
    """
    if labelling not in EPITOPE_LABELS:
        raise ValueError(f"labelling 은 {EPITOPE_LABELS} 중 하나여야 한다")
    distance_of = epitope_contact_cache(log=log)
    structures = {}
    with (RESULTS / "trackB2_structures_v2.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            structures[row["pdb_id"]] = row
    by_entity, _by_pdb = _clusters()

    per_pdb = defaultdict(list)
    with (RESULTS / "trackN_geometry_v13.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["pdb_id"], row["antigen_chain"],
                   int(row["raw_position"]))
            if key not in distance_of:
                continue        # 거리를 못 잰 자리는 버린다 (라벨이 없다)
            per_pdb[row["pdb_id"]].append(row)

    rows = []
    for pdb, group in per_pdb.items():
        record = structures.get(pdb)
        if record is None:
            continue
        cluster = by_entity.get(record["heavy_entity"])
        if cluster is None:
            continue

        chain_rows = defaultdict(list)
        for row in group:
            chain_rows[row["antigen_chain"]].append(row)

        if labelling == "any_chain":
            # 기하를 가져올 사슬: 관측 잔기가 가장 많은 것 (라벨과 무관)
            main = max(sorted(chain_rows), key=lambda c: len(chain_rows[c]))
            touched = set()
            for chain_id, items in chain_rows.items():
                for row in items:
                    position = int(row["raw_position"])
                    if distance_of[(pdb, chain_id, position)] <= CONTACT_CUTOFF:
                        touched.add(position)
            selected = [(row, 1 if int(row["raw_position"]) in touched else 0)
                        for row in chain_rows[main]]
        elif labelling == "engaged_chain":
            def contacts(chain_id):
                return sum(
                    1 for row in chain_rows[chain_id]
                    if distance_of[(pdb, chain_id,
                                    int(row["raw_position"]))]
                    <= CONTACT_CUTOFF)
            main = max(sorted(chain_rows), key=contacts)
            selected = [
                (row, 1 if distance_of[(pdb, main, int(row["raw_position"]))]
                 <= CONTACT_CUTOFF else 0)
                for row in chain_rows[main]]
        else:                                   # per_chain
            selected = [
                (row, 1 if distance_of[(pdb, row["antigen_chain"],
                                        int(row["raw_position"]))]
                 <= CONTACT_CUTOFF else 0)
                for row in group]

        # 순위는 **구조 안에서** 매긴다 — 예측할 때와 같은 방식이어야 한다.
        add_ranks([row for row, _label in selected])
        for row, label in selected:
            item = {"pdb": pdb, "cluster": cluster,
                    "chain": row["antigen_chain"],
                    "position": int(row["raw_position"]),
                    "residue": row["residue"], "label": label}
            for field in geo.ANTIGEN_FIELDS:
                item[field] = float(row[field])
            for key in RANK_KEYS:
                item["rank_" + key] = row["rank_" + key]
            rows.append(item)
    return rows


# ===================================================================== 평가

def _folds(clusters):
    unique = sorted(set(clusters))
    rng = np.random.default_rng(SEED)
    order = list(unique)
    rng.shuffle(order)
    return [set(order[i::N_SPLITS]) for i in range(N_SPLITS)]


def _fit(matrix, labels, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(random_state=seed, **GBM)
    model.fit(matrix, labels)
    return model


def cross_validate_folds(build, labels, clusters, log=print):
    """
    `build(train_mask)` 가 겹마다 특징 행렬을 새로 만든다.

    고정된 행렬을 받는 cross_validate() 와 나누어 둔 이유: 자리별 접촉률
    열은 **학습 겹의 라벨로** 만들어지므로 겹마다 달라야 한다. 한 번 만들어
    돌려쓰면 그게 곧 누수다.
    """
    clusters = np.asarray(clusters)
    scores = np.zeros(len(labels))
    for n, fold in enumerate(_folds(clusters), start=1):
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 100 or test.sum() < 20:
            continue
        matrix = build(train)
        total = np.zeros(int(test.sum()))
        used = 0
        for seed in SEEDS:
            if len(set(labels[train].tolist())) < 2:
                continue
            model = _fit(matrix[train], labels[train], seed)
            total += model.predict_proba(matrix[test])[:, 1]
            used += 1
        if used:
            scores[test] = total / used
        log(f"      {n}/{N_SPLITS}겹 (학습 {train.sum():,} / 시험 {test.sum():,})")
    return scores


def cross_validate(matrix, labels, clusters, log=print):
    """항원 집단 단위 5겹 + 씨앗 3개 앙상블. 돌려주는 값은 점수 벡터."""
    clusters = np.asarray(clusters)
    scores = np.zeros(len(labels))
    for n, fold in enumerate(_folds(clusters), start=1):
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 100 or test.sum() < 20:
            continue
        total = np.zeros(int(test.sum()))
        used = 0
        for seed in SEEDS:
            if len(set(labels[train].tolist())) < 2:
                continue
            model = _fit(matrix[train], labels[train], seed)
            total += model.predict_proba(matrix[test])[:, 1]
            used += 1
        if used:
            scores[test] = total / used
        log(f"      {n}/{N_SPLITS}겹 (학습 {train.sum():,} / 시험 {test.sum():,})")
    return scores


def positional_prior_scores(rows, labels, clusters):
    """
    ★ 날카로운 기준선 — 모델 없이 **IMGT 번호별 접촉률 표**만 쓴다.

    왜 이걸 재야 하나: paratope_seq 가 서열만으로 AUC 0.926 을 냈다. 특징은
    영역 one-hot(14) + IMGT 번호(1) + 아미노산 one-hot(20) 뿐이다. 그런데
    IMGT 번호별 접촉률을 세어 보면 L38 이 59.3%, H36 이 59.2% 인데 전체
    평균은 8.83% 다. 즉 **"몇 번 자리인가" 만 알아도 꽤 맞힌다.**

    그러면 0.926 중 얼마가 모델의 몫인가? 그걸 가리려면 모델을 빼고
    번호별 접촉률만으로 점수를 매겨 봐야 한다. 학습 겹에서만 표를 만들고
    시험 겹에 적용한다 (안 그러면 누수다).

    표에 없는 번호는 학습 겹의 전체 접촉률로 둔다.
    """
    clusters = np.asarray(clusters)
    scores = np.zeros(len(rows))
    for fold in _folds(clusters):
        test = np.isin(clusters, list(fold))
        train = ~test
        if train.sum() < 100 or test.sum() < 20:
            continue
        table, fallback = {}, float(labels[train].mean())
        counts = defaultdict(lambda: [0, 0])
        for i in np.where(train)[0]:
            key = (rows[i]["role"], rows[i]["imgt"])
            counts[key][0] += 1
            counts[key][1] += int(labels[i])
        for key, (total, positive) in counts.items():
            table[key] = positive / total
        for i in np.where(test)[0]:
            scores[i] = table.get((rows[i]["role"], rows[i]["imgt"]), fallback)
    return scores


def single_feature_scores(rows, field):
    """
    모델 없이 특징 하나만으로 점수를 매긴다. 에피토프 쪽의 기준선이다.

    항원에는 항체 같은 공통 좌표(IMGT)가 없으므로 '번호별 접촉률' 을 쓸 수
    없다. 대신 18단계에서 가장 강했던 항목인 노출도의 **구조 내 순위**를
    그대로 점수로 쓴다. 학습이 전혀 없으므로 누수가 있을 수 없다.
    """
    return np.array([float(r[field]) for r in rows])


def evaluate(labels, scores, groups, k=25):
    """AUC / AP / 구조별 상위k 정밀도 + 그 기준선."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    groups = np.asarray(groups)
    precisions, base_rates = [], []
    for group in np.unique(groups):
        mask = groups == group
        if mask.sum() < k or labels[mask].sum() == 0:
            continue
        order = np.argsort(-scores[mask])[:k]
        precisions.append(float(labels[mask][order].mean()))
        base_rates.append(float(labels[mask].mean()))
    return {
        "n": int(len(labels)), "n_positive": int(labels.sum()),
        "base_rate": float(labels.mean()),
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        f"top{k}_precision": float(np.mean(precisions)) if precisions else 0.0,
        # ★ 구조별로 재서 평균한 정밀도의 기준선은 전체 양성비율이 아니라
        #   구조별 양성비율의 평균이다 (26단계에서 틀렸다가 고친 것).
        f"top{k}_baseline": float(np.mean(base_rates)) if base_rates else 0.0,
        "n_groups": len(precisions),
    }


# ===================================================================== 저장·적재

def save(name, model, meta):
    import joblib
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, MODEL_DIR / f"{name}.joblib")
    return MODEL_DIR / f"{name}.joblib"


def load(name):
    import joblib
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"모델 파일이 없다: {path}\n"
            f"  -> 먼저 'python scripts/gq.py train' 을 돌려야 한다.")
    return joblib.load(path)


def load_prior(name):
    """저장된 자리별 접촉률 표 (없으면 None). 예측 때 특징을 맞추는 데 쓴다."""
    return load(name)["meta"].get("prior")


def predict(name, matrix):
    """저장된 씨앗 앙상블로 확률을 낸다."""
    bundle = load(name)
    models = bundle["model"]
    if not isinstance(models, list):
        models = [models]
    total = np.zeros(len(matrix))
    for model in models:
        total += model.predict_proba(matrix)[:, 1]
    return total / len(models), bundle["meta"]
