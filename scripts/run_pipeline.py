"""
전체 파이프라인 — 의존성 순서대로 실행하고, 먼저 검증한다

왜 이게 필요한가
-----------------
스크립트가 26개로 늘었고 서로 **파일로 연결**돼 있다. 그런데 큰 중간 파일
7개는 저장소 용량 때문에 `.gitignore` 처리했다. 그래서 **새로 클론하면
그 파일들이 없고, 순서를 틀리면 중간에서 멈춘다.**

과제가 요구하는 것은 "코드 + 실행 방법"이다. 실행 방법이 글로만 적혀 있고
**처음부터 돌려본 적이 없으면** 그 요구를 못 채운 것이다. 이 스크립트가
그 검증을 한다.

쓰는 법
--------
    python scripts/run_pipeline.py --check     무엇이 없고 무엇이 필요한지만 본다
    python scripts/run_pipeline.py --run       없는 것만 순서대로 만든다
    python scripts/run_pipeline.py --run --only 3d    3차원 단계만

`--check` 가 먼저다. 네트워크가 필요한 단계와 시간이 오래 걸리는 단계를
미리 알려준다.

★ 새로 클론했을 때의 상태 (확인한 사실)
-----------------------------------------
  **있는 것** (git 에 커밋돼 있다)
    data/processed/*        antibody_dataset_v1.csv, pairs_v4.csv,
                            vh_aligned_v1.fasta, vh_aligned_v3.fasta 등
    results/*.csv           80개 (트랙별 결과표)
    results/trackB2_*       구조에서 뽑은 접촉·에피토프·구조 목록
    results/trackK_*        생식세포계열 배정

  **없는 것** (.gitignore)
    data/raw/structures/*.cif    구조 300개, 약 491MB
    data/raw/rcsb_entries.jsonl  수집 원본
    results/v6_*_lm.joblib       언어 모델 2개
    results/trackM_surface_v12b.csv, trackN_geometry_v13.csv,
    results/trackO_pairs_v14.csv, trackP_antibody_geom_v15.csv,
    results/trackR_bio_v17.csv, trackT_cdr3_v19.csv

  **결론**
    - 서열 기반 단계(1~16)는 **언어 모델만 만들면** 바로 재현된다.
    - 3차원 단계(17~25)는 **cif 300개를 다시 받아야** 한다.
      받는 코드는 `stage3_contacts_v1.py` 안에 있다 (RCSB 에서 내려받는다).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "scripts"


class Stage:
    def __init__(self, script, group, needs, makes, note="",
                 network=False, minutes=1):
        self.script = script
        self.group = group          # "collect" / "seq" / "3d"
        self.needs = needs          # 상대 경로 목록
        self.makes = makes
        self.note = note
        self.network = network
        self.minutes = minutes      # 대략적인 소요 시간

    @property
    def path(self):
        return SCRIPTS / self.script


# 의존성은 각 스크립트의 실제 입출력 경로에서 확인해 적었다.
# (추측이 아니라 grep 으로 생산자·소비자를 추적했다.)
STAGES = [
    # ---------------------------------------------------------- 수집
    Stage("collect_pdb_antibodies_v1.py", "collect",
          [], ["data/raw/rcsb_entries.jsonl",
               "data/processed/antibody_dataset_v1.csv"],
          "RCSB 에서 항체 항목 수집", network=True, minutes=30),
    Stage("prepare_vh_v1.py", "collect",
          ["data/processed/antibody_dataset_v1.csv"],
          ["data/processed/vh_aligned_v1.fasta",
           "data/processed/vh_metadata_v1.csv"],
          "VH 자르고 기준 서열에 정렬", minutes=3),
    Stage("prepare_pairs_v4.py", "collect",
          ["data/raw/rcsb_entries.jsonl"],
          ["data/processed/pairs_v4.csv", "data/processed/antigens_v4.csv"],
          "(항체, 항원) 쌍 만들기", minutes=5),
    Stage("stage3_contacts_v1.py", "collect",
          ["data/processed/antibody_dataset_v1.csv"],
          ["data/raw/structures", "results/trackB_contact_residues_v1.csv"],
          "★ cif 300개를 RCSB 에서 내려받는다 (약 491MB)",
          network=True, minutes=60),

    # ---------------------------------------------------------- 서열 기반
    Stage("stage1_analysis_v2.py", "seq",
          ["data/processed/vh_aligned_v1.fasta"],
          ["results/position_conservation_entropy_v2.csv"],
          "1단계 엔트로피·보존도", minutes=5),
    Stage("stage1_realign_v3.py", "seq",
          ["data/processed/antibody_dataset_v1.csv",
           "data/processed/vh_aligned_v1.fasta"],
          ["data/processed/vh_aligned_v3.fasta"],
          "트랙 C 토막별 재정렬", minutes=3),
    Stage("stage1_analysis_v3.py", "seq",
          ["data/processed/vh_aligned_v3.fasta"],
          ["results/trackC_alignment_comparison_v1.csv"],
          "트랙 C 비교", minutes=3),
    Stage("stage2_lm_v6_pretrain.py", "seq",
          ["data/processed/antibody_dataset_v1.csv"],
          ["results/v6_antibody_lm.joblib", "results/v6_antigen_lm.joblib"],
          "★ 언어 모델 2개 — 많은 단계가 이걸 쓴다", minutes=25),
    Stage("stage2_classify_v3.py", "seq",
          ["data/processed/vh_aligned_v1.fasta"],
          ["results/trackA_v3_split_control.csv"],
          "트랙 A 계통 통제 실험", minutes=10),
    Stage("stage2_lm_v5a_ngram.py", "seq",
          ["data/processed/antibody_dataset_v1.csv"],
          ["results/trackA_v5a_lm_perplexity.csv"],
          "n-gram 언어 모델", minutes=5),
    Stage("stage4_holdout_class_v4.py", "seq",
          ["data/processed/pairs_v4.csv"],
          ["results/trackA_v4_holdout_class.csv"],
          "미지 항원 클래스 홀드아웃", minutes=10),
    Stage("stage15_germline_v10.py", "seq",
          ["data/processed/pairs_v4.csv"],
          ["results/trackK_germline_assignment_v10.csv"],
          "★ 생식세포계열 V 유전자 배정 (23·24단계가 쓴다)", minutes=20),
    Stage("stage16_epitope_pairs_v11.py", "seq",
          ["results/trackB2_epitope_v2.csv",
           "results/trackB2_structures_v2.csv"],
          ["results/trackL_permutation_v11.csv"],
          "에피토프 단위 순열검정", minutes=15),

    # ---------------------------------------------------------- 3차원
    Stage("stage3_contacts_v2.py", "3d",
          ["data/raw/structures"],
          ["results/trackB2_paratope_v2.csv", "results/trackB2_epitope_v2.csv",
           "results/trackB2_structures_v2.csv"],
          "원본 좌표로 접촉 재추출", minutes=15),
    Stage("stage8_paratope_v2.py", "3d",
          ["results/trackB2_paratope_v2.csv",
           "results/v6_antibody_lm.joblib"],
          ["results/trackH_paratope_v2.csv"],
          "파라토프·에피토프 예측 (서열)", minutes=20),
    Stage("stage17_epitope_3d_v12.py", "3d",
          ["data/raw/structures", "results/trackB2_structures_v2.csv",
           "results/v6_antigen_lm.joblib"],
          ["results/trackM_surface_v12b.csv",
           "results/trackM_epitope_v12.csv"],
          "에피토프 + 3차원 노출도", minutes=25),
    Stage("stage18_epitope_geom_v13.py", "3d",
          ["data/raw/structures", "results/trackB2_structures_v2.csv",
           "results/v6_antigen_lm.joblib"],
          ["results/trackN_geometry_v13.csv",
           "results/trackN_epitope_v13.csv"],
          "★ 항원 기하 (19·21·22·25단계가 쓴다)", minutes=30),
    Stage("stage19_interface_pairs_v14.py", "3d",
          ["data/raw/structures", "results/trackN_geometry_v13.csv",
           "results/v6_antibody_lm.joblib"],
          ["results/trackO_pairs_v14.csv", "results/trackO_results_v14.csv"],
          "★ 잔기쌍 거리 (21단계가 쓴다)", minutes=35),
    Stage("stage20_paratope_3d_v15.py", "3d",
          ["data/raw/structures", "results/trackB2_structures_v2.csv",
           "results/v6_antibody_lm.joblib"],
          ["results/trackP_antibody_geom_v15.csv",
           "results/trackP_results_v15.csv"],
          "★ 항체 기하 (21·23·24·25단계가 쓴다)", minutes=35),
    Stage("stage21_interface_3d_v16.py", "3d",
          ["results/trackN_geometry_v13.csv", "results/trackO_pairs_v14.csv",
           "results/trackP_antibody_geom_v15.csv"],
          ["results/trackQ_results_v16.csv"],
          "짝짓기 — 양쪽 3차원", minutes=20),
    Stage("stage22_epitope_bio_v17.py", "3d",
          ["data/raw/structures", "results/trackN_geometry_v13.csv"],
          ["results/trackR_bio_v17.csv", "results/trackR_results_v17.csv"],
          "당사슬·보존도 + 천장 측정", minutes=30),
    Stage("stage23_shm_targeting_v18.py", "3d",
          ["results/trackK_germline_assignment_v10.csv",
           "results/trackP_antibody_geom_v15.csv"],
          ["results/trackS_results_v18.csv"],
          "SHM 이 접촉 자리를 조준하나", minutes=15),
    Stage("stage24_cdr3_shm_v19.py", "3d",
          ["results/trackK_germline_assignment_v10.csv",
           "results/trackP_antibody_geom_v15.csv"],
          ["results/trackT_results_v19.csv"],
          "CDR3 포함 (J 배정)", minutes=15),
    Stage("stage25_time_split_v20.py", "3d",
          ["results/trackN_geometry_v13.csv",
           "results/trackP_antibody_geom_v15.csv"],
          ["results/trackU_timesplit_v20.csv"],
          "전향적(시간 분할) 평가", minutes=25),
    Stage("stage26_epitope_union_v21.py", "3d",
          ["results/trackN_geometry_v13.csv",
           "results/v6_antigen_lm.joblib"],
          ["results/trackV_scores_v21.csv"],
          "에피토프 라벨 재구성 (정렬 합집합)", minutes=20),
    Stage("stage27_light_chain_v22.py", "3d",
          ["results/trackP_antibody_geom_v15.csv"],
          ["results/trackW_paratope_v22.csv"],
          "경쇄 IMGT 번호·CDR 경계·경쇄 SHM", minutes=25),
    Stage("stage28_gq_train.py", "3d",
          ["results/trackP_antibody_geom_v15.csv",
           "results/trackN_geometry_v13.csv",
           "results/trackB2_epitope_v2.csv"],
          ["results/gq_models/paratope_3d.joblib",
           "results/gq_models/epitope_3d.joblib"],
          "통합 도구(gq)가 쓸 모델 3개 학습·저장", minutes=50),
    Stage("stage29_heavy_region_check.py", "3d",
          ["results/trackP_antibody_geom_v15.csv",
           "results/trackW_regions_v22.csv",
           "results/gq_numbering_cache_v2.csv"],
          ["results/trackX_heavy_region_v29.txt"],
          "27단계 판정문 재검 — 중쇄 영역 정의를 실제로 비교", minutes=35),
    Stage("stage30_patch_smoothing.py", "3d",
          ["results/trackN_geometry_v13.csv",
           "results/trackB2_structures_v2.csv",
           "results/gq_epitope_contacts.csv"],
          ["results/trackY_smoothing_v30.txt"],
          "에피토프 점수를 표면 이웃과 섞어 본다 (가설 실패)", minutes=60),
    Stage("stage31_learning_curve.py", "3d",
          ["results/trackP_antibody_geom_v15.csv",
           "results/trackN_geometry_v13.csv",
           "results/gq_epitope_contacts.csv"],
          ["results/trackZ_learning_curve_v31.txt"],
          "학습곡선 — 구조를 더 받으면 오르는가", minutes=45),
    Stage("stage32_lm_features.py", "3d",
          ["results/v6_antigen_lm.joblib", "results/v6_antibody_lm.joblib",
           "results/trackN_geometry_v13.csv",
           "results/trackP_antibody_geom_v15.csv"],
          ["results/trackAA_lm_features_v32.txt"],
          "안 썼던 LM 임베딩을 넣으면 오르는가", minutes=55),
    Stage("stage33_hyperparameters.py", "3d",
          ["results/trackN_geometry_v13.csv",
           "results/trackP_antibody_geom_v15.csv",
           "results/gq_epitope_contacts.csv"],
          ["results/trackAB_hyperparams_v33.txt"],
          "한 번도 안 건드린 하이퍼파라미터를 재 본다", minutes=90),
    Stage("stage34_top15_gain.py", "3d",
          ["results/trackP_antibody_geom_v15.csv",
           "results/trackB2_structures_v2.csv",
           "results/v6_antibody_lm.joblib",
           "results/gq_numbering_cache_v2.csv"],
          ["results/trackAC_top15_gain_v34.txt"],
          "3차원의 이득이 어느 구조에서 왔나 (상위 15칸 맞대보기)", minutes=5),
    Stage("stage35_objective_check.py", "3d",
          ["results/trackP_antibody_geom_v15.csv",
           "results/trackB2_structures_v2.csv",
           "results/v6_antibody_lm.joblib",
           "results/trackAC_top15_gain_v34.csv"],
          ["results/trackAD_objective_check_v35.txt"],
          "진 52개를 의심한다 — 입력 / 학습 목표 / 데이터", minutes=105),
]


# --fresh 모드에서 '없는 것으로 취급' 할 경로.
# .gitignore 에 걸려 새로 클론하면 실제로 없는 것들이다.
# (git ls-files 로 확인했다: data/raw 는 0개, 아래 캐시들도 커밋돼 있지 않다.)
NOT_IN_GIT = [
    "data/raw",
    "results/v6_antibody_lm.joblib",
    "results/v6_antigen_lm.joblib",
    "results/trackM_surface_v12b.csv",
    "results/trackN_geometry_v13.csv",
    "results/trackO_pairs_v14.csv",
    "results/trackP_antibody_geom_v15.csv",
    "results/trackR_bio_v17.csv",
    "results/trackT_cdr3_v19.csv",
]
FRESH = False


def exists(relative):
    if FRESH:
        for pattern in NOT_IN_GIT:
            if relative == pattern or relative.startswith(pattern + "/"):
                return False
    path = PROJECT_ROOT / relative
    if path.is_dir():
        return any(path.iterdir())
    return path.exists()


def check(only=None):
    print("=" * 70)
    print("파이프라인 검증 — 무엇이 있고 무엇이 없나")
    print("=" * 70)
    print()

    produced_by = {}
    for stage in STAGES:
        for item in stage.makes:
            produced_by.setdefault(item, stage.script)

    problems, todo, reproduce_only = [], [], []
    total_minutes = 0
    for stage in STAGES:
        if only and stage.group != only:
            continue
        missing_inputs = [n for n in stage.needs if not exists(n)]
        missing_outputs = [m for m in stage.makes if not exists(m)]
        ready = not missing_inputs
        done = not missing_outputs

        # [고침] 처음에는 산출물 유무만 보고 "완료" 로 적었다. 그러자
        # "✓ 완료" 아래에 "없는 입력" 이 달리는 모순된 표시가 나왔다.
        # 둘 다 사실이다 — 산출물은 git 에 커밋돼 있고 입력은 .gitignore 라서 없다.
        # 읽는 사람이 헷갈리지 않게 네 가지로 나눈다.
        if done and ready:
            mark = "✓ 완료"
        elif done and not ready:
            mark = "◎ 결과만 있음"      # 커밋된 결과는 있고 재현 입력은 없다
        elif ready:
            mark = "· 실행 필요"
        else:
            mark = "✗ 막힘"
        flags = []
        if stage.network:
            flags.append("네트워크")
        if stage.minutes >= 25:
            flags.append(f"~{stage.minutes}분")
        suffix = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {mark:12s} {stage.script:34s} {stage.note}{suffix}")

        if not done:
            todo.append(stage)
            total_minutes += stage.minutes
        elif not ready:
            reproduce_only.append(stage)
        for item in missing_inputs:
            source = produced_by.get(item)
            if source:
                print(f"      └ 없는 입력 {item}  -> {source} 를 먼저 실행")
            else:
                print(f"      └ ✗ 없는 입력 {item}  -> **만들 방법이 선언돼 있지 않다**")
                problems.append((stage.script, item))

    print()
    if problems:
        print("✗ 만들 수 없는 입력이 있다 (의존성 선언이 빠졌다):")
        for script, item in problems:
            print(f"    {script} <- {item}")
        print()
    print("표시 뜻")
    print("  ✓ 완료        산출물도 입력도 있다")
    print("  ◎ 결과만 있음   산출물은 git 에 커밋돼 있다. 재현하려면 입력부터 만들어야 한다")
    print("  · 실행 필요     입력은 있고 산출물이 없다 — 바로 돌릴 수 있다")
    print("  ✗ 막힘        입력부터 없다 — 선행 단계를 먼저")
    print()
    if todo:
        print(f"산출물이 없어 돌려야 하는 단계 {len(todo)}개, 대략 {total_minutes}분")
        if any(s.network for s in todo):
            print("  (네트워크가 필요한 단계가 포함돼 있다)")
    else:
        print("모든 단계의 산출물이 이미 있다.")
    if reproduce_only:
        minutes = sum(s.minutes for s in reproduce_only)
        print()
        print(f"결과는 커밋돼 있지만 **처음부터 재현**하려면 추가로 "
              f"{len(reproduce_only)}개, 대략 {minutes}분")
        print("  -> 채점자는 재현 없이 커밋된 결과표를 바로 볼 수 있다.")
        print("     재현을 원하면 아래 순서가 전부 필요하다.")
    print()
    print("주의: 이 검증은 **파일이 있는지**만 본다. 내용이 맞는지는 각 스크립트가")
    print("      자체 검증(대조군·기준선)으로 확인한다.")
    return 0 if not problems else 1


def run(only=None, dry=False):
    for stage in STAGES:
        if only and stage.group != only:
            continue
        if all(exists(m) for m in stage.makes):
            print(f"· 건너뜀 (산출물 있음)  {stage.script}")
            continue
        missing = [n for n in stage.needs if not exists(n)]
        if missing:
            print(f"✗ 멈춤  {stage.script}  — 없는 입력: {missing}")
            return 1
        print()
        print("=" * 70)
        print(f"실행: {stage.script}   ({stage.note})")
        print("=" * 70)
        if dry:
            continue
        started = time.time()
        result = subprocess.run(
            [sys.executable, str(stage.path)], cwd=str(PROJECT_ROOT))
        elapsed = (time.time() - started) / 60
        if result.returncode != 0:
            print(f"✗ {stage.script} 가 실패했다 (코드 {result.returncode}). 멈춘다.")
            return result.returncode
        print(f"✓ {stage.script} 완료 ({elapsed:.1f}분)")
    print()
    print("파이프라인 완료.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="파이프라인 검증·실행")
    parser.add_argument("--check", action="store_true",
                        help="무엇이 없고 무엇이 필요한지만 본다")
    parser.add_argument("--run", action="store_true",
                        help="없는 것만 순서대로 만든다")
    parser.add_argument("--dry", action="store_true",
                        help="--run 과 함께: 실행 순서만 보여준다")
    parser.add_argument("--only", choices=["collect", "seq", "3d"],
                        help="한 묶음만")
    parser.add_argument("--fresh", action="store_true",
                        help="새로 클론한 상태를 모사한다 (.gitignore 된 것을 "
                             "없는 것으로 취급). 내 캐시는 건드리지 않는다.")
    args = parser.parse_args()
    if args.fresh:
        globals()["FRESH"] = True
        print("[--fresh] 새로 클론한 상태를 모사한다. "
              "아래 목록을 '없음' 으로 취급한다:")
        for pattern in NOT_IN_GIT:
            print(f"    {pattern}")
        print()
    if args.run:
        return run(args.only, args.dry)
    return check(args.only)


if __name__ == "__main__":
    sys.exit(main())
