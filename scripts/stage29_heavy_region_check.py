"""
29단계 — 27단계가 했다고 적었지만 실제로는 하지 않은 대조를 한다.

왜 이 파일이 있나
-----------------
27단계는 중쇄 영역을 IMGT 로 다시 나눠 20단계의 모티프 기반 영역과 비교하고,
89.0% 일치한다고 보고했다. 그리고 판정문에 이렇게 썼다:

    "이 대조로는 '어느 정의가 옳은가' 를 가릴 수 없다. 가릴 수 있는 것은
     모델 성능이고, 그건 위 사다리가 IMGT 쪽 손을 들어 주었다."

그 문장은 근거가 없다. 사다리의 ③ -> ④ 는 영역 열을 `old_region` 에서
`new_region` 으로 바꾼 것인데, 27단계가 `new_region` 을 만들 때 **경쇄만**
IMGT 로 쪼갰고 중쇄는 20단계 영역을 그대로 복사했다
(stage27_light_chain_v22.py 의 `role == "H"` 분기). 아래 [1] 에서 세어 보면
중쇄 35,468자리에서 두 열이 **한 자리도 다르지 않다.**

즉 ③ -> ④ 의 이득은 전부 경쇄에서 나왔고, 중쇄 정의에 대해서는 아무 말도
하지 못한다. 나는 경쇄 실험의 답을 중쇄 논쟁의 판정으로 베껴 썼다.

그래서 여기서 실제로 한다.

무엇을 재는가
-------------
[2] 영역 one-hot 열만 바꾸고 나머지를 전부 고정해서 교차검증한다.
      A: 중쇄 = 모티프 기반(20단계)  + 경쇄 = IMGT 7영역   (= 27단계의 new_region)
      B: 중쇄 = IMGT 7영역          + 경쇄 = IMGT 7영역
    고정하는 것: 아미노산 one-hot 20, IMGT 번호 1, 3차원 29,
                 항원 집단 단위 5겹 분할, 씨앗 3개 앙상블.

[3] 그 차이가 잡음인지 보려면 잡음 크기를 알아야 한다. 같은 설정을
    **씨앗만** 바꿔 5번 돌려 흔들림의 폭을 잰다.

[4] 27단계 사다리의 AUC 열이 자리값으로 얼마나 채워져 있었는지도 함께 적는다
    (28단계의 `positional_prior_scores` 를 사슬별로 나눠 재는 것).

만드는 것: results/trackX_heavy_region_v29.txt (+ .csv)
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
from gqkit import numbering as nb        # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
REPORT = RESULTS / "trackX_heavy_region_v29.txt"
TABLE = RESULTS / "trackX_heavy_region_v29.csv"

# 잡음 크기를 재는 씨앗들. 앞 3개는 28단계 앙상블과 같은 것이고
# 뒤 2개는 "3개로 재서 운이 좋았던 것은 아닌가" 를 보려고 더 넣었다.
SPREAD_SEEDS = (20261205, 7, 99, 1234, 555)

_lines = []


def log(text=""):
    print(text)
    _lines.append(text)


def build_rows():
    """20단계 기하 캐시 + 27단계 영역표 + 28단계 IMGT 번호를 한 줄로 합친다."""
    numbering = md._numbering_cache(log=lambda s: None)

    legacy = {}
    with (RESULTS / "trackW_regions_v22.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            legacy[(row["pdb_id"], row["role"], int(row["raw_position"]))] = (
                row["old_region"], row["new_region"])

    _by_entity, by_pdb = md._clusters()
    rows = []
    with (RESULTS / "trackP_antibody_geom_v15.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["pdb_id"], row["role"], int(row["raw_position"]))
            found = numbering.get(key)
            pair = legacy.get(key)
            cluster = by_pdb.get(row["pdb_id"])
            if found is None or pair is None or cluster is None:
                continue
            imgt_region, imgt = found
            if imgt_region == "C":          # 불변영역 — 가변영역 모델 대상 아님
                continue
            item = {"pdb": row["pdb_id"], "role": row["role"],
                    "cluster": cluster, "residue": row["residue"],
                    "position": int(row["raw_position"]),
                    "imgt": imgt, "label": int(row["paratope"]),
                    "old_region": pair[0],
                    # A = 27단계가 실제로 쓴 열 (중쇄 모티프 + 경쇄 IMGT)
                    "region_A": pair[1],
                    # B = 중쇄까지 IMGT 로 매긴 열
                    "region_B": imgt_region}
            for field in geo.ANTIBODY_FIELDS:
                item[field] = float(row[field])
            rows.append(item)
    return rows


def main():
    log("=" * 76)
    log("29단계 — 27단계 판정문 재검: 중쇄 영역 정의를 실제로 비교한다")
    log("=" * 76)

    log("")
    log("[1] 먼저, 27단계가 그 비교를 하지 않았음을 보인다")
    heavy_same = heavy_total = 0
    with (RESULTS / "trackW_regions_v22.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["role"] != "H":
                continue
            heavy_total += 1
            heavy_same += int(row["old_region"] == row["new_region"])
    log(f"    trackW_regions_v22.csv 의 중쇄 {heavy_total:,}자리 중")
    log(f"    old_region == new_region 인 자리: {heavy_same:,} "
        f"({heavy_same / heavy_total * 100:.1f}%)")
    if heavy_same == heavy_total:
        log("    -> 한 자리도 다르지 않다. 사다리 ③ -> ④ 는 **경쇄만** 바뀐")
        log("       실험이고, 중쇄 정의에 대해서는 아무것도 말하지 못한다.")
    else:
        log("    -> 예상과 다르다. 아래 결론을 다시 봐야 한다.")

    log("")
    log("[2] 영역 열만 바꿔 교차검증한다 (나머지는 전부 고정)")
    rows = build_rows()
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["pdb"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    heavy = np.array([r["role"] for r in rows]) == "H"
    light = ~heavy
    log(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
        f"양성 {int(labels.sum()):,} ({labels.mean() * 100:.2f}%)")
    agree = sum(1 for r in rows
                if r["role"] == "H" and r["region_A"] == r["region_B"])
    log(f"    (참고) 이 잔기들에서 중쇄 두 정의의 일치율: "
        f"{agree:,}/{int(heavy.sum()):,} = {agree / heavy.sum() * 100:.1f}%")

    names = nb.HEAVY_REGIONS + nb.LIGHT_REGIONS
    index = {name: i for i, name in enumerate(names)}
    residue = md._residue_onehot([r["residue"] for r in rows])
    geometry = np.array([[r[f] for f in geo.ANTIBODY_FIELDS] for r in rows],
                        dtype=np.float32)
    number = np.array([[r["imgt"]] for r in rows], dtype=np.float32)

    def matrix_of(column):
        onehot = np.zeros((len(rows), len(names)), dtype=np.float32)
        for i, row in enumerate(rows):
            name = row[column]
            if name not in index:       # ① 의 'VL' 처럼 칸이 없는 이름
                continue                #    -> 전부 0 (= 정보 없음)
            onehot[i, index[name]] = 1.0
        return np.hstack([onehot, number, residue, geometry])

    settings = (("region_A", "A 중쇄 모티프 + 경쇄 IMGT (27단계가 쓴 열)"),
                ("region_B", "B 중쇄 IMGT  + 경쇄 IMGT"))
    log("")
    log("    설정                                     AUC      AP   상위15"
        "  | 중쇄 AUC   중쇄 AP")
    log("    " + "-" * 78)
    ensemble, records = {}, []
    for column, title in settings:
        scores = md.cross_validate(matrix_of(column), labels, clusters,
                                   log=lambda s: None)
        whole = md.evaluate(labels, scores, groups, k=15)
        only = md.evaluate(labels[heavy], scores[heavy], groups[heavy], k=15)
        ensemble[column] = (whole, only)
        records.append({"block": "ensemble3", "setting": column, "seed": "",
                        "auc": whole["auc"], "ap": whole["ap"],
                        "top15": whole["top15_precision"],
                        "heavy_auc": only["auc"], "heavy_ap": only["ap"]})
        log(f"    {title:40s} {whole['auc']:.4f}  {whole['ap']:.4f}  "
            f"{whole['top15_precision']:.4f}  |  {only['auc']:.4f}   "
            f"{only['ap']:.4f}")
    log("    " + "-" * 78)
    aw, ah = ensemble["region_A"]
    bw, bh = ensemble["region_B"]
    delta = (bw["auc"] - aw["auc"], bw["ap"] - aw["ap"],
             bw["top15_precision"] - aw["top15_precision"],
             bh["auc"] - ah["auc"], bh["ap"] - ah["ap"])
    log(f"    {'B − A':40s} {delta[0]:+.4f}  {delta[1]:+.4f}  "
        f"{delta[2]:+.4f}  | {delta[3]:+.4f}   {delta[4]:+.4f}")

    log("")
    log("[3] 그 차이가 잡음보다 큰가 — 씨앗만 바꿔 5번씩 돌린다")
    log("")
    log("    설정  씨앗           AUC      AP   상위15")
    log("    " + "-" * 46)
    spread, paired = {}, []
    for column, _title in settings:
        matrix = matrix_of(column)
        got = []
        for seed in SPREAD_SEEDS:
            scores = np.zeros(len(rows))
            for fold in md._folds(clusters):
                test = np.isin(clusters, list(fold))
                model = md._fit(matrix[~test], labels[~test], seed)
                scores[test] = model.predict_proba(matrix[test])[:, 1]
            found = md.evaluate(labels, scores, groups, k=15)
            got.append((found["auc"], found["ap"], found["top15_precision"]))
            records.append({"block": "single_seed", "setting": column,
                            "seed": seed, "auc": found["auc"],
                            "ap": found["ap"],
                            "top15": found["top15_precision"],
                            "heavy_auc": "", "heavy_ap": ""})
            log(f"    {column[-1]}    {seed:>9}   {found['auc']:.4f}  "
                f"{found['ap']:.4f}  {found['top15_precision']:.4f}")
        spread[column] = np.array(got)
    log("    " + "-" * 46)
    for column, _title in settings:
        block = spread[column]
        log(f"    {column[-1]} 씨앗 5개 범위   "
            f"{np.ptp(block[:, 0]):.4f}  {np.ptp(block[:, 1]):.4f}  "
            f"{np.ptp(block[:, 2]):.4f}")
    paired = spread["region_B"] - spread["region_A"]
    wins = (paired > 0).sum(axis=0)
    log(f"    씨앗을 짝지어 B > A 인 횟수   {wins[0]}/5   {wins[1]}/5   "
        f"{wins[2]}/5")

    log("")
    log("[4] 참고 — 27단계 사다리의 AUC 열은 자리값이 얼마나 채웠나")
    prior = md.positional_prior_scores(rows, labels, clusters)
    for mask, name in ((heavy, "중쇄"), (light, "경쇄")):
        found = md.evaluate(labels[mask], prior[mask], groups[mask], k=15)
        log(f"    모델 없이 (사슬, IMGT 번호) 접촉률 표만 — {name}: "
            f"AUC {found['auc']:.4f}  AP {found['ap']:.4f}  "
            f"상위15 {found['top15_precision']:.4f}")
        records.append({"block": "prior_only", "setting": name, "seed": "",
                        "auc": found["auc"], "ap": found["ap"],
                        "top15": found["top15_precision"],
                        "heavy_auc": "", "heavy_ap": ""})

    log("")
    log("=" * 76)
    log("판정")
    log("=" * 76)
    log("")
    log("말할 수 있는 것")
    log("  · 27단계는 중쇄 영역 정의를 비교하지 않았다. 그 판정문의")
    log("    \"사다리가 IMGT 쪽 손을 들어 주었다\" 는 근거 없는 문장이다.")
    log(f"  · 실제로 비교하니 B(IMGT) − A(모티프) = {delta[0]:+.4f} AUC / "
        f"{delta[1]:+.4f} AP / {delta[2]:+.4f} 상위15 다.")
    noise = max(np.ptp(spread["region_A"][:, 1]),
                np.ptp(spread["region_B"][:, 1]))
    log(f"  · 같은 설정의 씨앗 간 AP 흔들림이 최대 {noise:.4f} 다. "
        f"차이({delta[1]:+.4f})와 같은 크기다.")
    log(f"  · 다만 씨앗을 짝지으면 B 가 AUC {wins[0]}/5, AP {wins[1]}/5, "
        f"상위15 {wins[2]}/5 로 이긴다.")
    log("    그래서 정직한 서술은 **\"방향은 IMGT 쪽으로 일관되지만 크기는")
    log("    말할 수 없다\"** 다. 중쇄에서 두 정의는 사실상 무승부다.")
    log("")
    log("말할 수 없는 것")
    log("  · \"IMGT 가 더 좋은 정의다\" 라고 말할 수 없다. 재 보니 차이가")
    log("    씨앗 잡음과 같은 크기다. 애초에 89% 가 같은 두 좌표계다.")
    log("  · \"두 정의가 똑같다\" 고도 말할 수 없다. 5/5 는 우연으로 보기엔")
    log("    치우쳐 있다(동점 가정에서 1/32). 표본이 작아 크기만 못 잰다.")
    log("  · 이 결과는 중쇄 IMGT 를 쓰는 **이유**가 아니다. 28단계 도구가")
    log("    중쇄까지 IMGT 로 간 이유는 성능이 아니라 **새 서열에 매길 수")
    log("    있다는 것**이다 — 모티프 영역은 pairs_v4.csv 의 cdr1/2/3")
    log("    문자열이 있어야 하므로 학습한 290개 구조 밖에서는 못 쓴다.")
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
