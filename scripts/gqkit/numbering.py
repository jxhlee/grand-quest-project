"""
IMGT 번호 매기기 — 27단계에서 만든 것을 '서열 하나' 에 쓸 수 있게 감싼 것.

계산 자체는 27단계 코드를 그대로 import 해서 쓴다. 베끼지 않는다 —
베끼면 둘이 갈라지고, 그러면 저장된 모델이 학습 때와 다른 좌표를 받는다.

27단계에서 알게 된 것(여기 동작의 근거):
  anarci 가 함께 배포하는 생식세포계열 서열은 전부 128자 IMGT 간격정렬이다.
  배열 색인이 곧 IMGT 번호다 (IGKV 82개 / IGLV 86개 / IGHV 249개 전부에서
  색인 23 = C, 41 = W, 104 = C 로 확인했다). 그래서 CDR 경계를 추정하지 않고
  IMGT 정의를 그대로 좌표로 쓸 수 있다.

한계(27단계와 같다): ANARCI 본체로 검증한 것이 아니다. `hmmscan` 바이너리가
없어 못 돌린다. 패키지가 배포하는 서열에 직접 정렬해서 번호를 옮긴 것이고,
보존 자리와 CDR3 길이 분포로만 확인했다. IMGT 접합부 번호(111.x/112.x)는
구현하지 않았다 — V 끝과 J 시작 사이는 번호 없이 영역만 CDR3 으로 둔다.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage27_light_chain_v22 import (  # noqa: E402
    HEAVY_REGIONS, IMGT_REGIONS, LIGHT_REGIONS, imgt_region,
    load_germlines, number_chain,
)

__all__ = ["HEAVY_REGIONS", "IMGT_REGIONS", "LIGHT_REGIONS", "imgt_region",
           "number", "guess_chain_type", "aligner", "REGION_ORDER"]

# 특징 벡터에서 영역 one-hot 의 자리 순서. 모델 파일과 짝이므로 바꾸면 안 된다.
REGION_ORDER = HEAVY_REGIONS + LIGHT_REGIONS


@lru_cache(maxsize=1)
def aligner():
    """27단계와 같은 정렬기 (BLOSUM62 전역, 열기 -11 / 늘이기 -1)."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    out = PairwiseAligner()
    out.substitution_matrix = substitution_matrices.load("BLOSUM62")
    out.open_gap_score = -11
    out.extend_gap_score = -1
    out.mode = "global"
    return out


@lru_cache(maxsize=4)
def _germlines(chains):
    """chains 는 ('H',) 또는 ('K', 'L'). 캐시해 둔다 — 적재가 느리다."""
    return load_germlines("V", chains), load_germlines("J", chains)


# 항체 사슬로 인정할 V 유전자 동일성의 하한. 눈대중이 아니라 재서 정했다 —
# 아래 주석의 측정값을 보고 0.55 로 잡았다.
ANTIBODY_IDENTITY = 0.55


def guess_chain_type(sequence):
    """
    서열이 중쇄인지 경쇄인지, 아니면 항체가 아닌지 판별한다.
    중쇄·경쇄 양쪽에 번호를 매겨 보고 V 유전자 동일성이 높은 쪽을 고른다.

    돌려주는 값: ("H" | "L" | None, 중쇄 결과, 경쇄 결과)
                 None 이면 항체 가변영역으로 보이지 않는다는 뜻이다.

    ★ 문턱값을 왜 0.55 로 했나 — 처음엔 문턱값이 **없었다.** 그래서
      1A14 의 항원(인플루엔자 뉴라미니다아제, 388잔기)이 동일성 0.396 으로
      "경쇄 IGKV2D-29*01" 이라고 나왔다. 전역 정렬은 아무 서열에나 점수를
      주므로, 문턱값이 없으면 모든 단백질이 항체가 된다.

      구조 60개(사슬 263개, 실제 역할을 아는 것)에서 재 보았다.

        중쇄 60개   동일성 최소 0.547 / 5백분위 0.708 / 중앙 0.920
        경쇄 56개   동일성 최소 0.700 / 5백분위 0.799 / 중앙 0.943
        항원 147개  동일성 최대 0.531 / 중앙 0.379

      두 분포가 겹치지 않는다 — 항원 최대 0.531 < 항체 최소 0.547.
      0.55 로 자르면 항원 147개 중 0개를 항체라 하고, 항체 116개 중
      1개를 놓친다. (중쇄/경쇄 구분은 116/116 = 100% 맞혔다.)

      보존 자리(C23·C104)를 함께 요구하는 쪽도 시험했는데 **더 나빴다** —
      항체 6개를 놓쳤다. 그 자리가 돌연변이됐거나 좌표가 없는 구조가 있다.
      그래서 앵커 조건은 넣지 않았다.

      간격은 0.531 대 0.547 로 **얇다.** 처음 보는 단백질에서는 틀릴 수
      있다. 그래서 `gq chains` 로 확인하고 --heavy-chain / --chain 으로
      직접 지정하는 길을 열어 두었다.
    """
    heavy = number(sequence, "H")
    light = number(sequence, "L")
    candidates = []
    if heavy is not None:
        candidates.append(("H", heavy["v"]["identity"]))
    if light is not None:
        candidates.append(("L", light["v"]["identity"]))
    if not candidates:
        return None, heavy, light
    best, identity = max(candidates, key=lambda x: x[1])
    if identity < ANTIBODY_IDENTITY:
        return None, heavy, light
    return best, heavy, light


def number(sequence, chain_type):
    """
    서열 하나에 IMGT 번호를 매긴다.

    chain_type  "H" (중쇄) 또는 "L" (경쇄 — kappa/lambda 를 함께 본다)
    돌려주는 값  27단계 number_chain() 의 결과 dict, 실패하면 None
                {v, j, numbers, regions, v_end, j_start, j_source}
    """
    sequence = "".join(sequence.split()).upper()
    chains = ("H",) if chain_type == "H" else ("K", "L")
    v_germlines, j_germlines = _germlines(chains)
    return number_chain(sequence, v_germlines, j_germlines, aligner())


def variable_domain_end(result, length):
    """
    가변영역(Fv)이 끝나는 위치. 그 뒤는 불변영역(CH1 / CL)이다.

    ★ 왜 필요했나 — 이걸 안 하고 Fab 구조를 넣었다가 틀린 걸 봤다.
      7BZ5(SARS-CoV-2 RBD + Fab)의 중쇄는 관측 218잔기다. 27단계의
      number_chain() 은 "J 시작 이후는 전부 FR4" 로 두므로, FR4 가
      106~218 의 **113잔기**가 됐다. 실제 FR4 는 IMGT 118~128, 11잔기다.
      나머지 102잔기는 CH1 불변영역이다.

      이게 왜 조용한 사고인가:
        ① 영역 one-hot 이 'FR4' 로 들어가는데 학습 때 FR4 는 11잔기였다.
        ② 더 나쁜 것 — SASA 는 떼어낸 구조 전체에서 계산한다. 학습 때는
           Fv 만 떼어냈으므로, CH1 을 함께 두면 Fv/CH1 접촉면 잔기의
           노출도가 학습 때와 **다른 값**이 된다.
      그래서 예측 전에 불변영역을 잘라내야 한다.

    경계 잡는 법: IMGT 118~128 로 번호가 붙은 자리가 있으면 그 최대값.
    없으면(J 정렬이 실패해 FR4 모티프로 시작만 잡은 경우) 시작 + 10.
    """
    # ★ 두 번째 고침 — 처음엔 'IMGT 118~128 로 번호가 붙은 자리의 최대값' 으로
    #   했는데 7BZ5 에서 여전히 218 이 나왔다. 원인: number_chain() 은 꼬리
    #   30자에 J 를 정렬해 번호를 **먼저** 넣고, 그 뒤에 길이가 터무니없으면
    #   모티프로 FR4 시작을 다시 잡는다. 즉 모티프로 고친 경우에도 **버려진
    #   J 정렬이 꼬리(CH1)에 붙여 둔 118~128 번호가 numbers 에 남아 있다.**
    #   그 최대값을 쓰면 CH1 끝까지 가변영역이 된다.
    #   그래서 FR4 시작 근처(j_start+12 안)의 번호만 믿는다.
    j_start = result["j_start"]
    numbered = [position for position, number in result["numbers"].items()
                if 118 <= number <= 128 and position <= j_start + 12]
    if numbered:
        return min(length, max(numbered))
    return min(length, j_start + 10)


def region_label(result, position, chain_type, fv_end=None):
    """
    잔기 위치(1부터) -> 특징 벡터에 쓰는 영역 이름. 경쇄는 'L_' 가 붙는다.
    가변영역을 넘어간 자리는 'C'(불변영역)로, 모델에 넣지 않는다.
    """
    if result is None:
        return "FR3" if chain_type == "H" else "L_FR3"
    if fv_end is not None and position > fv_end:
        return "C"
    name = result["regions"].get(position, "FR3")
    # ★ 27단계 number_chain() 은 번호가 안 붙고 V 끝보다 앞인 자리를 전부
    #   FR3 로 둔다. 그런데 **V 정렬이 시작되기 전**의 앞쪽 잔기(발현 태그
    #   잔여물 등)까지 FR3 가 된다. FR3 는 잔기가 가장 많고 접촉이 잦은
    #   자리(IMGT 66 등)를 품은 영역이라 거짓양성을 만든다.
    #   7BZ5 끝에서 끝 검증에서 실제로 봤다 — 중쇄 1번 D(번호 없음)가
    #   'FR3' 로 들어가 상위 5위(점수 0.626)에 올랐고 실제 거리는 6.33Å 였다.
    #   해당하는 자리는 학습 데이터에서 384개(중쇄 158 / 경쇄 226)다.
    #   앞쪽은 FR1 이 맞다.
    if name.endswith("FR3") and result["numbers"]:
        if position < min(result["numbers"]):
            name = "FR1"
    return name if chain_type == "H" else "L_" + name


# 번호가 없는 자리를 나타내는 값 두 가지. **서로 달라야 한다.**
JUNCTION_NUMBER = 111.5     # V 끝 ~ J 시작 사이 (IMGT 가 111.x/112.x 로 번호하는 곳)
UNNUMBERED = -1.0           # 그 밖에 번호를 못 붙인 자리


def imgt_value(result, position, region):
    """
    특징 벡터에 넣을 IMGT 번호. 번호가 없는 자리를 **두 종류로 나눈다.**

    ★ 왜 나누나 — 처음엔 번호 없는 자리를 전부 0 으로 넣었다. 그런데 0 은
      학습 데이터에서 **접합부(CDR3)** 를 뜻하는 값이었다. 접합부의 접촉률은
      47.6% (잔기 3,553개 중 1,690개) 로 전체 평균 8.83% 의 5배가 넘는다.
      즉 **0 은 강한 양성 신호**다.

      그러면 V 정렬이 시작되기도 전의 앞쪽 잔기(발현 태그 잔여물)도 0 이
      되어 접합부처럼 보인다. 7BZ5 끝에서 끝 검증에서 실제로 그랬다 —
      중쇄 1번 D 가 영역 라벨을 FR1 으로 고친 뒤에도 점수 0.573 으로
      상위 15 안에 남았다. 영역 one-hot 은 FR1 이라고 말하는데 숫자 칸은
      접합부라고 말하는, 모순된 입력이었다.

      그래서 접합부는 **111.5** (IMGT 가 그 구간에 매기는 번호대 그대로),
      그 밖의 번호 없는 자리는 **-1** 로 둔다. 둘이 다른 값이면 모델이
      둘을 다른 것으로 다룰 수 있다.
    """
    number = result["numbers"].get(position) if result else None
    if number is not None:
        return float(number)
    plain = region[2:] if region.startswith("L_") else region
    return JUNCTION_NUMBER if plain == "CDR3" else UNNUMBERED


def cdr_positions(result):
    """CDR 에 속하는 위치(1부터)의 집합. cdr_face_distance 기준점에 쓴다."""
    if not result:
        return set()
    return {position for position, name in result["regions"].items()
            if name.startswith("CDR")}


def regions_summary(result, length=None):
    """
    영역별 (이름, 시작, 끝, 잔기수) — 사람이 읽기 위한 것.

    ★ 고침 — 처음엔 영역마다 위치의 min/max 를 그대로 썼다. 그런데 7BZ5 의
      중쇄에서 **FR3 가 1~96** 으로 나왔다. FR1·CDR1·FR2·CDR2 를 전부
      삼킨 구간이다. 원인: 번호가 안 붙은 앞쪽 한 자리(관측 서열 맨 앞의
      여분 잔기)가 number_chain() 의 대비책에서 FR3 로 분류되어 FR3 의
      위치 집합이 {1} ∪ {59..96} 이 됐고, min/max 가 1~96 이 된 것이다.
      잔기별 라벨은 맞았고 **요약 표시만** 틀렸다.

      그래서 min/max 대신 **이어진 구간(run)** 중 가장 긴 것을 보여준다.
      끊긴 자리가 있으면 몇 개가 밖에 있는지 함께 적는다.
    """
    order = [name for name, _, _ in IMGT_REGIONS]
    fv_end = variable_domain_end(result, length or max(result["regions"]))
    buckets = {name: [] for name in order}
    for position in sorted(result["regions"]):
        if position > fv_end:
            continue
        buckets.setdefault(result["regions"][position], []).append(position)
    out = []
    for name in order:
        positions = buckets.get(name) or []
        if not positions:
            out.append((name, None, None, 0, 0))
            continue
        runs, run = [], [positions[0]]
        for position in positions[1:]:
            if position == run[-1] + 1:
                run.append(position)
            else:
                runs.append(run)
                run = [position]
        runs.append(run)
        longest = max(runs, key=len)
        outside = len(positions) - len(longest)
        out.append((name, longest[0], longest[-1], len(longest), outside))
    return out


def mutations(result, sequence):
    """
    배정된 생식세포계열과 다른 자리 = 체세포 과돌연변이(SHM) 추정.

    V 영역만 센다. CDR3·FR4 는 V 유전자에 기준선이 없어서 뺀다
    (24단계에서 확인한 것 — 넣으면 '돌연변이' 가 아니라 '재조합' 을 센다).

    돌려주는 값: [(위치, 생식세포계열 아미노산, 관측 아미노산, 영역, IMGT번호)]
    """
    v = result["v"]
    germline, numbers = v["germline"], v["numbers"]
    number_to_slot = {}
    for slot, imgt in enumerate(numbers):
        number_to_slot.setdefault(imgt, slot)
    out = []
    for position, imgt in sorted(result["numbers"].items()):
        if imgt > 104:                      # V 영역 밖
            continue
        slot = number_to_slot.get(imgt)
        if slot is None or position > len(sequence):
            continue
        observed = sequence[position - 1]
        expected = germline[slot]
        if observed != expected:
            out.append((position, expected, observed,
                        imgt_region(imgt), imgt))
    return out
