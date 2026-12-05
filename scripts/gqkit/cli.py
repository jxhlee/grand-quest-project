"""gq 명령줄 앞단."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gqkit import __version__, geometry as geo, models as md, numbering as nb  # noqa: E402

BAR = "=" * 74


# ===================================================================== 입력 도우미

def read_fasta(path):
    names, seqs, name, buf = [], [], None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # ';' 는 FASTA 의 옛 주석 문자이고 '#' 도 흔히 쓴다. 건너뛰지 않으면
        # 주석 글자가 서열에 섞여 들어간다 (예제 파일을 만들다 발견했다).
        if not line or line[0] in ";#":
            continue
        if line.startswith(">"):
            if name is not None:
                names.append(name)
                seqs.append("".join(buf))
            name, buf = line[1:].split()[0] if len(line) > 1 else "seq", []
        else:
            buf.append(line.upper().replace("-", ""))
    if name is not None:
        names.append(name)
        seqs.append("".join(buf))
    return list(zip(names, seqs))


def collect_chains(args):
    """--heavy/--light/--fasta 를 모두 받아 [(이름, 서열, 추정 사슬종류)] 로."""
    out = []
    if getattr(args, "fasta", None):
        for name, sequence in read_fasta(args.fasta):
            out.append([name, sequence, None])
    for flag, forced in (("heavy", "H"), ("light", "L")):
        sequence = getattr(args, flag, None)
        if sequence:
            out.append([forced.lower() + "_arg",
                        "".join(sequence.split()).upper(), forced])
    if not out:
        raise SystemExit("서열이 없다. --fasta 또는 --heavy / --light 를 줘야 한다.")
    return out


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n저장: {path}")


# ===================================================================== number

def cmd_number(args):
    for name, sequence, forced in collect_chains(args):
        print(BAR)
        print(f"{name}   길이 {len(sequence)}")
        print(BAR)
        if forced:
            result = nb.number(sequence, forced)
            kind = forced
        else:
            kind, heavy, light = nb.guess_chain_type(sequence)
            result = heavy if kind == "H" else light
        if result is None:
            print("  번호를 매길 수 없다 — 항체 가변영역이 아닐 수 있다.")
            print("  (V 유전자 정렬 실패. 20자 미만이거나 항체가 아닌 서열)")
            continue
        v, j = result["v"], result["j"]
        print(f"  사슬      {'중쇄 (H)' if kind == 'H' else '경쇄 (L)'}"
              + (f" — {'kappa' if v['chain'] == 'K' else 'lambda'}"
                 if kind == "L" else ""))
        print(f"  V 유전자  {v['gene']}  ({v['species']})  동일성 "
              f"{v['identity'] * 100:.1f}%")
        if j:
            print(f"  J 유전자  {j['gene']}  동일성 {j['identity'] * 100:.1f}%"
                  f"   FR4 시작: {result['j_source']}")
        else:
            print(f"  J 유전자  정렬 실패 — FR4 시작을 "
                  f"{result['j_source']} 로 잡았다")
        print()
        print("  영역      위치        길이  서열")
        print("  " + "-" * 66)
        rows = []
        fv_end = nb.variable_domain_end(result, len(sequence))
        for region, lo, hi, count, outside in nb.regions_summary(
                result, len(sequence)):
            if lo is None:
                print(f"  {region:8s} {'(없음)':>12s}")
                continue
            fragment = "".join(sequence[p - 1] for p in range(lo, hi + 1))
            mark = "*" if region.startswith("CDR") else " "
            note = f"  (+이어지지 않은 자리 {outside}개)" if outside else ""
            print(f" {mark}{region:8s} {lo:>4}-{hi:<4}  {count:>6}  "
                  f"{fragment}{note}")
            rows.append({"name": name, "chain": kind, "region": region,
                         "start": lo, "end": hi, "length": count,
                         "detached": outside, "sequence": fragment})
        if fv_end < len(sequence):
            tail = len(sequence) - fv_end
            print(f"  {'(불변영역)':8s} {fv_end + 1:>4}-{len(sequence):<4}  "
                  f"{tail:>6}  CH1 또는 CL — 가변영역이 아니므로 예측에서 뺀다")
        print("  " + "-" * 66)
        print("  * = CDR (항원과 닿는 고리). IMGT 정의 기준.")
        numbered = sum(1 for p in result["numbers"])
        print(f"  IMGT 번호가 붙은 잔기 {numbered}/{len(sequence)} "
              f"(접합부 111.x/112.x 는 구현하지 않았다 — 영역만 CDR3 으로 둔다)")
        print()
        if args.csv and rows:
            write_csv(args.csv, rows)
    return 0


# ===================================================================== germline

def cmd_germline(args):
    all_rows = []
    for name, sequence, forced in collect_chains(args):
        print(BAR)
        print(f"{name}   길이 {len(sequence)}")
        print(BAR)
        if forced:
            result, kind = nb.number(sequence, forced), forced
        else:
            kind, heavy, light = nb.guess_chain_type(sequence)
            result = heavy if kind == "H" else light
        if result is None:
            print("  생식세포계열을 배정할 수 없다.")
            continue
        v = result["v"]
        changes = nb.mutations(result, sequence)
        print(f"  V 유전자   {v['gene']}  ({v['species']}, "
              f"{'중쇄' if kind == 'H' else 'kappa' if v['chain'] == 'K' else 'lambda'})")
        print(f"  동일성     {v['identity'] * 100:.1f}%  "
              f"(정렬된 자리 {v['covered']}개)")
        print(f"  V 영역 돌연변이  {len(changes)}개")
        print()
        print("  영역별 — V 영역만 센다 (CDR3·FR4 는 V 유전자에 기준선이 없다)")
        print("  영역      잔기수   돌연변이   비율")
        print("  " + "-" * 44)
        per_region = {}
        for position, number in result["numbers"].items():
            if number > 104:
                continue
            region = nb.imgt_region(number)
            per_region.setdefault(region, [0, 0])[0] += 1
        for _position, _expected, _observed, region, _imgt in changes:
            per_region.setdefault(region, [0, 0])[1] += 1
        for region, _start, _end in nb.IMGT_REGIONS:
            if region in ("CDR3", "FR4"):
                continue
            total, mutated = per_region.get(region, [0, 0])
            rate = mutated / total * 100 if total else 0.0
            print(f"  {region:8s} {total:>6}   {mutated:>8}   {rate:>5.1f}%")
            all_rows.append({"name": name, "chain": kind, "v_gene": v["gene"],
                             "region": region, "residues": total,
                             "mutations": mutated, "rate": round(rate, 2)})
        print("  " + "-" * 44)
        if changes:
            print()
            print("  돌연변이 목록 (위치: 생식세포계열 -> 관측, 영역, IMGT번호)")
            line = []
            for position, expected, observed, region, imgt in changes:
                line.append(f"{position}:{expected}>{observed}({region}/{imgt})")
            for i in range(0, len(line), 4):
                print("    " + "  ".join(line[i:i + 4]))
        print()
        print("  주의: 이것은 '배정된 생식세포계열과 다른 자리' 다. 진짜 SHM 이려면")
        print("        그 개체의 실제 생식세포계열을 알아야 하는데 알 수 없다.")
        print("        23·27단계에서도 같은 근사를 썼다.")
        print()
    if args.csv and all_rows:
        write_csv(args.csv, all_rows)
    return 0


# ===================================================================== chains

def cmd_chains(args):
    model = geo.load_model(args.struct)
    print(BAR)
    print(f"{Path(args.struct).name} 의 사슬")
    print(BAR)
    print("  사슬  잔기수  항체?            서열 앞 40자")
    print("  " + "-" * 70)
    for chain_id, sequence, count in geo.list_chains(model, min_length=5):
        kind, heavy, light = (nb.guess_chain_type(sequence)
                              if count >= 20 else (None, None, None))
        if kind == "H":
            note = f"중쇄 ({heavy['v']['gene']})"
        elif kind == "L":
            note = f"경쇄 ({light['v']['gene']})"
        else:
            note = "아니다 (항원?)"
        print(f"  {chain_id:>4}  {count:>6}  {note:16s} {sequence[:40]}")
    print("  " + "-" * 70)
    print(f"  '항체?' 는 V 유전자 동일성이 {nb.ANTIBODY_IDENTITY:.2f} 이상인지로"
          " 판단한 것이다.")
    print("  구조 60개에서 재니 항원 147개 중 0개를 항체라 했고 항체 116개 중 1개를")
    print("  놓쳤다. 다만 간격이 얇다 (항원 최대 0.531 / 항체 최소 0.547).")
    print("  틀렸으면 --heavy-chain / --light-chain / --chain 으로 직접 지정하면 된다.")
    return 0


# ===================================================================== paratope

def _structure_paratope_rows(args):
    model = geo.load_model(args.struct)
    heavy_id = args.heavy_chain
    light_id = args.light_chain
    if heavy_id is None or light_id is None:
        for chain_id, sequence, count in geo.list_chains(model, min_length=20):
            if chain_id in (heavy_id, light_id):
                continue
            kind, _h, _l = nb.guess_chain_type(sequence)
            if kind == "H" and heavy_id is None:
                heavy_id = chain_id
            elif kind == "L" and light_id is None:
                light_id = chain_id
        if heavy_id is None:
            raise SystemExit(
                "중쇄 사슬을 찾을 수 없다. 'gq chains --struct ...' 로 확인한 뒤"
                " --heavy-chain 으로 지정해 달라.")
        print(f"  사슬: 중쇄 {heavy_id}, 경쇄 {light_id or '(없음)'}"
              " (지정하지 않은 쪽은 자동 판별)")

    from stage17_epitope_3d_v12 import chain_sequence
    numbered, keep, fv_end_of = {}, {}, {}
    for role, chain_id in (("H", heavy_id), ("L", light_id)):
        if not chain_id or chain_id not in model:
            continue
        sequence, _residues = chain_sequence(model[chain_id])
        result = nb.number(sequence, role)
        if result is None:
            if role == "H":
                raise SystemExit(
                    f"중쇄 사슬 {chain_id} 에 번호를 매길 수 없다.")
            continue
        numbered[role] = result
        fv_end = nb.variable_domain_end(result, len(sequence))
        fv_end_of[role] = fv_end
        # ★ 불변영역(CH1/CL)을 **SASA 계산 전에** 잘라낸다. 학습 때는 Fv 만
        #   떼어내 노출도를 쟀으므로, 남겨 두면 다른 값이 모델에 들어간다.
        keep[chain_id] = set(range(1, fv_end + 1))
        if fv_end < len(sequence):
            print(f"  {role}쇄 {chain_id}: 관측 {len(sequence)}잔기 중 "
                  f"가변영역 1~{fv_end} 만 쓴다 "
                  f"(뒤 {len(sequence) - fv_end}잔기는 불변영역)")

    rows = geo.antibody_geometry(
        model, heavy_id, light_id,
        cdr_positions=nb.cdr_positions(numbered.get("H")), keep=keep)
    for row in rows:
        result = numbered.get(row["role"])
        row["region"] = nb.region_label(result, row["position"], row["role"],
                                        fv_end_of.get(row["role"]))
    rows = [r for r in rows if r["region"] != "C"]
    for row in rows:
        row["imgt"] = nb.imgt_value(numbered.get(row["role"]),
                                    row["position"], row["region"])
        row["pdb"] = Path(args.struct).stem
    rows = md.add_sequence_context(rows)
    return model, rows, heavy_id, light_id


def cmd_paratope(args):
    if args.struct:
        print(BAR)
        print(f"파라토프 예측 — 구조 모드  ({Path(args.struct).name})")
        print(BAR)
        model, rows, heavy_id, light_id = _structure_paratope_rows(args)
        matrix = md.paratope_features(rows, use_geometry=True,
                                      prior=md.load_prior("paratope_3d"),
                                      use_sequence=True)
        scores, meta = md.predict("paratope_3d", matrix)
        for row, score in zip(rows, scores):
            row["score"] = float(score)
        label = "paratope_3d"
        truth = None
        if args.antigen_chain:
            partner = [c for c in args.antigen_chain.split(",") if c]
            distances = geo.contact_labels(
                model, [r for r in {heavy_id, light_id} if r], partner)
            truth = []
            for row in rows:
                distance = distances.get((row["chain"], row["index"]))
                row["min_distance"] = (round(distance, 2)
                                       if distance is not None else "")
                truth.append(1 if distance is not None
                             and distance <= md.CONTACT_CUTOFF else 0)
    else:
        print(BAR)
        print("파라토프 예측 — 서열 모드 (구조 없이)")
        print(BAR)
        rows = []
        for name, sequence, forced in collect_chains(args):
            if forced:
                result, kind = nb.number(sequence, forced), forced
            else:
                kind, heavy, light = nb.guess_chain_type(sequence)
                result = heavy if kind == "H" else light
            if result is None:
                print(f"  {name}: 번호를 매길 수 없어 건너뛴다.")
                continue
            fv_end = nb.variable_domain_end(result, len(sequence))
            if fv_end < len(sequence):
                print(f"  {name}: 가변영역 1~{fv_end} 만 쓴다 "
                      f"(뒤 {len(sequence) - fv_end}잔기는 불변영역)")
            for position in range(1, fv_end + 1):
                region = nb.region_label(result, position, kind, fv_end)
                rows.append({
                    "pdb": name, "chain": name, "role": kind,
                    "position": position,
                    "residue": sequence[position - 1], "region": region,
                    "imgt": nb.imgt_value(result, position, region)})
        if not rows:
            raise SystemExit("예측할 잔기가 없다.")
        rows = md.add_sequence_context(rows)
        matrix = md.paratope_features(rows, use_geometry=False,
                                      prior=md.load_prior("paratope_seq"),
                                      use_sequence=True)
        scores, meta = md.predict("paratope_seq", matrix)
        for row, score in zip(rows, scores):
            row["score"] = float(score)
        label = "paratope_seq"
        truth = None

    print(f"  모델 {label}  (학습 {meta['n']:,}잔기 / 구조 {meta['n_groups']}개)")
    print(f"  교차검증 성능: AUC {meta['auc']:.3f}  AP {meta['ap']:.3f}  "
          f"상위{meta['k']} 정밀도 {meta['top_precision']:.3f} "
          f"(기준선 {meta['top_baseline']:.3f})")
    print()
    _print_top(rows, args.top, truth,
               columns=[("role", 4), ("position", 4), ("residue", 3),
                        ("region", 8), ("imgt", 4)])
    if args.csv:
        write_csv(args.csv, [
            {k: r.get(k, "") for k in ("chain", "role", "position", "residue",
                                       "region", "imgt", "score",
                                       "min_distance")} for r in rows])
    return 0


# ===================================================================== epitope

def cmd_epitope(args):
    print(BAR)
    print(f"에피토프 예측  ({Path(args.struct).name})")
    print(BAR)
    model = geo.load_model(args.struct)
    if args.chain:
        chain_ids = [c for c in args.chain.split(",") if c]
    else:
        chain_ids = []
        for chain_id, sequence, count in geo.list_chains(model, min_length=20):
            kind, _h, _l = nb.guess_chain_type(sequence)
            if kind is None:
                chain_ids.append(chain_id)
        if not chain_ids:
            raise SystemExit(
                "항원 사슬을 찾을 수 없다 (모든 사슬이 항체로 보인다). "
                "'gq chains' 로 확인한 뒤 --chain 으로 지정해 달라.")
        print(f"  사슬 자동 선택: {','.join(chain_ids)} "
              f"(항체로 보이지 않는 사슬)")
    rows = geo.antigen_geometry(model, chain_ids)
    stem = Path(args.struct).stem
    for row in rows:
        row["pdb"] = stem
    rows = md.add_sequence_context(md.add_ranks(rows))
    matrix = md.epitope_features(rows, use_sequence=True)
    scores, meta = md.predict("epitope_3d", matrix)
    for row, score in zip(rows, scores):
        row["score"] = float(score)

    truth = None
    if args.antibody_chain:
        partner = [c for c in args.antibody_chain.split(",") if c]
        distances = geo.contact_labels(model, chain_ids, partner)
        truth = []
        for row in rows:
            distance = distances.get((row["chain"], row["index"]))
            row["min_distance"] = (round(distance, 2)
                                   if distance is not None else "")
            truth.append(1 if distance is not None
                         and distance <= md.CONTACT_CUTOFF else 0)

    print(f"  모델 epitope_3d  (학습 {meta['n']:,}잔기 / 구조 "
          f"{meta['n_groups']}개)")
    print(f"  교차검증 성능: AUC {meta['auc']:.3f}  AP {meta['ap']:.3f}  "
          f"상위{meta['k']} 정밀도 {meta['top_precision']:.3f} "
          f"(기준선 {meta['top_baseline']:.3f})")
    print()
    _print_top(rows, args.top, truth,
               columns=[("chain", 4), ("position", 4), ("pdb_residue", 5),
                        ("residue", 3)])
    print("  한계: '항원 구조를 알 때' 의 성능이다. 서열만 있는 새 항원에는 못 쓴다.")
    print("        복합체에서 떼어낸 구조이므로 유도 적합이 반영돼 있을 수 있다.")
    if args.csv:
        write_csv(args.csv, [
            {**{k: r.get(k, "") for k in ("chain", "position", "pdb_residue",
                                          "residue", "score", "min_distance")}}
            for r in rows])
    return 0


def _print_top(rows, top, truth, columns):
    order = np.argsort([-r["score"] for r in rows])
    header = "  순위  " + "  ".join(
        f"{name[:width]:<{width}}" for name, width in columns) + "   점수"
    if truth is not None:
        header += "   실제  거리"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for rank, i in enumerate(order[:top], start=1):
        row = rows[i]
        line = f"  {rank:>4}  " + "  ".join(
            f"{str(row.get(name, '')):<{width}}" for name, width in columns)
        line += f"   {row['score']:.3f}"
        if truth is not None:
            line += f"   {'O' if truth[i] else '.':^4}  {row.get('min_distance', ''):>5}"
        print(line)
    print("  " + "-" * (len(header) - 2))
    print(f"  전체 {len(rows)}잔기 중 상위 {min(top, len(rows))}개")
    if truth is not None:
        truth = np.asarray(truth)
        k = min(top, len(rows))
        hit = int(truth[order[:k]].sum())
        print(f"  ★ 실측 대조: 상위 {k}개 중 {hit}개가 실제 접촉 "
              f"(정밀도 {hit / k:.3f}, 이 구조의 접촉 비율 {truth.mean():.3f})")
        print(f"     실제 접촉 잔기 {int(truth.sum())}개 / 재현율 "
              f"{hit / max(1, truth.sum()):.3f}")


# ===================================================================== train

def cmd_train(args):
    print(BAR)
    print("모델 학습 — 교차검증으로 성능을 재고, 전체로 다시 학습해 저장한다")
    print(BAR)
    print("분할은 항원 집단 단위 5겹. 무작위로 나누면 거의 같은 구조가 양쪽에")
    print("들어가 성능이 부풀려진다 (18·20·27단계와 같은 분할).")
    print()

    jobs = []
    if args.only in (None, "paratope"):
        jobs += ["paratope_seq", "paratope_3d"]
    if args.only in (None, "epitope"):
        jobs += ["epitope_3d"]
    if args.only in ("paratope_seq", "paratope_3d", "epitope_3d"):
        jobs = [args.only]

    summary = []
    paratope_rows = None
    for name in jobs:
        print(f"[{name}]")
        is_paratope = name.startswith("paratope")
        if is_paratope:
            if paratope_rows is None:
                paratope_rows = md.add_sequence_context(
                    md.load_paratope_training())
            rows = paratope_rows
            use_geometry = name == "paratope_3d"
            k = 15
        else:
            rows = md.add_sequence_context(
                md.load_epitope_training(labelling=args.epitope_labels))
            k = 25
            print(f"    라벨 방식: {args.epitope_labels}")
        labels = np.array([r["label"] for r in rows])
        groups = np.array([r["pdb"] for r in rows])
        clusters = np.array([r["cluster"] for r in rows])

        if is_paratope:
            def build(train_mask, use_geometry=use_geometry):
                prior = (md.positional_prior_table(rows, labels, train_mask)
                         if args.with_prior else None)
                return md.paratope_features(rows, use_geometry, prior,
                                            use_sequence=True)
            width = build(np.ones(len(rows), dtype=bool)).shape[1]
        else:
            fixed = md.epitope_features(rows, use_sequence=True)
            width = fixed.shape[1]
        print(f"    잔기 {len(rows):,}개 / 구조 {len(set(groups))}개 / "
              f"항원 집단 {len(set(clusters))}개 / 특징 {width}개")
        print(f"    양성 {int(labels.sum()):,}개 ({labels.mean() * 100:.2f}%)")

        # ★ 모델 없는 날카로운 기준선 — 모델의 몫이 얼마인지 가린다
        if is_paratope:
            prior_all = (md.positional_prior_table(
                rows, labels, np.ones(len(rows), dtype=bool))
                if args.with_prior else None)
            prior_scores = md.positional_prior_scores(rows, labels, clusters)
            prior_report = md.evaluate(labels, prior_scores, groups, k=k)
            print(f"    기준선 ① IMGT 번호별 접촉률 표만 (모델 없음): "
                  f"AUC {prior_report['auc']:.4f}  AP {prior_report['ap']:.4f}"
                  f"  상위{k} {prior_report[f'top{k}_precision']:.4f}")
            prior_name = "IMGT 번호별 접촉률 표"
        else:
            prior_all = None
            prior_scores = md.single_feature_scores(rows, "rank_rsa")
            prior_report = md.evaluate(labels, prior_scores, groups, k=k)
            print(f"    기준선 ① 노출도 구조 내 순위 하나만 (학습 없음): "
                  f"AUC {prior_report['auc']:.4f}  AP {prior_report['ap']:.4f}"
                  f"  상위{k} {prior_report[f'top{k}_precision']:.4f}")
            prior_name = "노출도 구조 내 순위"

        # 표를 **넣지 않은** 모델도 재서 표가 실제로 도움이 됐는지 본다
        plain_report = None
        if is_paratope and args.with_prior:
            print("    교차검증 ② 표 없이:")
            plain = md.cross_validate(
                md.paratope_features(rows, use_geometry), labels, clusters,
                log=lambda s: None)
            plain_report = md.evaluate(labels, plain, groups, k=k)
            print(f"      -> AUC {plain_report['auc']:.4f}  "
                  f"AP {plain_report['ap']:.4f}  상위{k} "
                  f"{plain_report[f'top{k}_precision']:.4f}")
            print("    교차검증 ③ 표를 특징으로 넣고 (겹마다 다시 만든다):")
            scores = md.cross_validate_folds(build, labels, clusters,
                                             log=lambda s: print(s))
        elif is_paratope:
            print("    교차검증 ② 서열 문맥 없이:")
            plain = md.cross_validate(
                md.paratope_features(rows, use_geometry, None,
                                     use_sequence=False),
                labels, clusters, log=lambda s: None)
            plain_report = md.evaluate(labels, plain, groups, k=k)
            print(f"      -> AUC {plain_report['auc']:.4f}  "
                  f"AP {plain_report['ap']:.4f}  상위{k} "
                  f"{plain_report[f'top{k}_precision']:.4f}")
            print("    교차검증 ③ 서열 문맥(±4 창 6칸 + 상대위치·길이 2칸) 넣고:")
            scores = md.cross_validate(build(np.ones(len(rows), dtype=bool)),
                                       labels, clusters, log=lambda s: print(s))
        else:
            # 에피토프: 서열 문맥 8칸이 실제로 도움이 되는지 함께 잰다
            print("    교차검증 ② 서열 문맥 없이 (기하 + 아미노산 + 순위):")
            plain = md.cross_validate(
                md.epitope_features(rows, use_sequence=False), labels,
                clusters, log=lambda s: None)
            plain_report = md.evaluate(labels, plain, groups, k=k)
            print(f"      -> AUC {plain_report['auc']:.4f}  "
                  f"AP {plain_report['ap']:.4f}  상위{k} "
                  f"{plain_report[f'top{k}_precision']:.4f}")
            print("    교차검증 ③ 서열 문맥(±4 창 6칸 + 상대위치·길이 2칸) 넣고:")
            scores = md.cross_validate(fixed, labels, clusters,
                                       log=lambda s: print(s))
        report = md.evaluate(labels, scores, groups, k=k)
        print(f"    -> AUC {report['auc']:.4f}  AP {report['ap']:.4f}  "
              f"상위{k} 정밀도 {report[f'top{k}_precision']:.4f} "
              f"(기준선 {report[f'top{k}_baseline']:.4f})")
        # ★ 사슬별로 쪼개 본다 — 27단계의 '경쇄' 결론이 날카로운 기준선을
        #   견디는지 확인하는 자리다. 전체 점수는 중쇄가 지배한다(접촉의 68%).
        if is_paratope:
            roles = np.array([r["role"] for r in rows])
            print("    사슬별 (모델 vs 표만):")
            print("      사슬   잔기수   접촉률   모델 AUC/AP/상위k   "
                  "표만 AUC/AP/상위k")
            for role, title in (("H", "중쇄"), ("L", "경쇄")):
                mask = roles == role
                if mask.sum() < 50 or labels[mask].sum() == 0:
                    continue
                mine = md.evaluate(labels[mask], scores[mask], groups[mask],
                                   k=k)
                theirs = md.evaluate(labels[mask], prior_scores[mask],
                                     groups[mask], k=k)
                print(f"      {title}  {int(mask.sum()):>7,}  "
                      f"{labels[mask].mean() * 100:>5.2f}%   "
                      f"{mine['auc']:.3f} {mine['ap']:.3f} "
                      f"{mine[f'top{k}_precision']:.3f}      "
                      f"{theirs['auc']:.3f} {theirs['ap']:.3f} "
                      f"{theirs[f'top{k}_precision']:.3f}")
                report[f"{role}_auc"] = mine["auc"]
                report[f"{role}_ap"] = mine["ap"]
                report[f"{role}_prior_auc"] = theirs["auc"]
                report[f"{role}_prior_ap"] = theirs["ap"]

        report["prior_name"] = prior_name
        report["prior_auc"] = prior_report["auc"]
        report["prior_ap"] = prior_report["ap"]
        report["prior_top_precision"] = prior_report[f"top{k}_precision"]
        if plain_report is not None:
            report["plain_name"] = "서열 문맥 8칸(±4 창 성질 6 + 상대위치·길이 2)"
            report["plain_auc"] = plain_report["auc"]
            report["plain_ap"] = plain_report["ap"]
            report["plain_top_precision"] = plain_report[f"top{k}_precision"]

        if args.control:
            shuffled = labels.copy()
            np.random.default_rng(md.SEED).shuffle(shuffled)
            control_matrix = (build(np.ones(len(rows), dtype=bool))
                              if is_paratope else fixed)
            control_scores = md.cross_validate(
                control_matrix, shuffled, clusters, log=lambda s: None)
            control = md.evaluate(labels, control_scores, groups, k=k)
            print(f"    대조(라벨 섞어 학습): AUC {control['auc']:.4f}  "
                  f"상위{k} 정밀도 {control[f'top{k}_precision']:.4f}")
            report["control_auc"] = control["auc"]
            report["control_top_precision"] = control[f"top{k}_precision"]

        print("    전체 데이터로 다시 학습 (씨앗 3개)...")
        serve_matrix = (md.paratope_features(rows, use_geometry, prior_all,
                                            use_sequence=True)
                        if is_paratope else fixed)
        ensemble = [md._fit(serve_matrix, labels, seed) for seed in md.SEEDS]
        meta = dict(report)
        meta["prior"] = prior_all
        meta.update({"k": k, "name": name, "n_features": serve_matrix.shape[1],
                     "n_groups": len(set(groups)),
                     "n_clusters": len(set(clusters)),
                     "top_precision": report[f"top{k}_precision"],
                     "top_baseline": report[f"top{k}_baseline"],
                     "gq_version": __version__, "seeds": list(md.SEEDS)})
        path = md.save(name, ensemble, meta)
        print(f"    저장: {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
        print()
        summary.append((name, meta))

    print(BAR)
    print("요약")
    print(BAR)
    print(f"  {'모델':14s} {'특징':>4} {'AUC':>7} {'AP':>7} {'상위k':>7}"
          f"   | 모델 없는 기준선 대비 몫")
    print("  " + "-" * 72)
    for name, meta in summary:
        print(f"  {name:14s} {meta['n_features']:>4} {meta['auc']:>7.4f} "
              f"{meta['ap']:>7.4f} {meta['top_precision']:>7.4f}"
              f"   | AUC {meta['auc'] - meta['prior_auc']:+.4f}"
              f"  AP {meta['ap'] - meta['prior_ap']:+.4f}"
              f"  상위k {meta['top_precision'] - meta['prior_top_precision']:+.4f}")
    print()
    print("  ★ 오른쪽 열을 먼저 읽어야 한다. AUC 는 자리값만으로도 대부분 나온다.")
    return 0


# ===================================================================== verify

def cmd_verify(args):
    """
    이 패키지의 기하 계산이 18·20단계가 저장한 값과 같은지 한 칸씩 비교한다.

    이것이 이 도구에서 가장 중요한 검사다. 모델은 18·20단계가 만든 특징으로
    학습했는데, 예측할 때는 이 패키지가 계산한 특징을 받는다. 둘이 조금이라도
    다르면 예측은 **조용히** 엉망이 된다. 틀려도 경고가 안 뜬다.
    """
    from stage17_epitope_3d_v12 import chain_sequence, map_observed
    print(BAR)
    print("기하 계산 재현 검사 — 18·20단계 저장값과 한 칸씩 비교")
    print(BAR)

    structures = {}
    with (md.RESULTS / "trackB2_structures_v2.csv").open(
            encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            structures[row["pdb_id"]] = row
    pairs = {}
    with (md.DATA / "pairs_v4.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pairs.setdefault(row["heavy_entity"], row)

    aligner = nb.aligner()
    failures = 0

    for kind, cache, fields in (
            ("항원 (18단계)", "trackN_geometry_v13.csv", geo.ANTIGEN_FIELDS),
            ("항체 (20단계)", "trackP_antibody_geom_v15.csv", geo.ANTIBODY_FIELDS)):
        print(f"\n[{kind}]  {cache}")
        with (md.RESULTS / cache).open(encoding="utf-8", newline="") as handle:
            stored = list(csv.DictReader(handle))
        present = sorted({r["pdb_id"] for r in stored})
        targets = present[:args.count]
        want = {}
        for row in stored:
            if row["pdb_id"] not in targets:
                continue
            key = (row["pdb_id"], row.get("role", row.get("antigen_chain")),
                   int(row["raw_position"]))
            want[key] = row
        print(f"    구조 {len(targets)}개 / 비교 대상 {len(want):,}행")

        worst = {field: 0.0 for field in fields}
        compared, unmatched = 0, 0
        for pdb in targets:
            record = structures.get(pdb)
            path = md.PROJECT_ROOT / "data" / "raw" / "structures" / f"{pdb}.cif"
            if record is None or not path.exists():
                continue
            model = geo.load_model(path)
            if fields is geo.ANTIGEN_FIELDS:
                chain_ids = [c for c in record["antigen_chains"].split(";") if c]
                rows = geo.antigen_geometry(model, chain_ids)
                reference = record["antigen_seq"]
                maps = {}
                for chain_id in chain_ids:
                    if chain_id not in model:
                        continue
                    sequence, _residues = chain_sequence(model[chain_id])
                    if len(sequence) < 20:
                        continue
                    maps[chain_id] = map_observed(
                        aligner, reference[:len(sequence) + 50], sequence)
                keyed = [(r["chain"], r) for r in rows]
            else:
                heavy_id = record["heavy_chain"]
                light_id = record["light_chain"] or None
                # 20단계와 **같은** CDR 구간을 쓴다 (pairs_v4 의 cdr1/2/3 문자열)
                meta = pairs.get(record["heavy_entity"])
                spans = {}
                if meta:
                    heavy_sequence = record["heavy_seq"]
                    for name in ("cdr1", "cdr2", "cdr3"):
                        fragment = meta.get(name) or ""
                        at = heavy_sequence.find(fragment) if fragment else -1
                        if at >= 0:
                            spans[name.upper()] = (at + 1, at + len(fragment))
                heavy_observed, _residues = chain_sequence(model[heavy_id])
                heavy_map = map_observed(
                    aligner, record["heavy_seq"][:len(heavy_observed) + 50],
                    heavy_observed)
                cdr_set = set()
                for position, reference_index in enumerate(heavy_map, start=1):
                    if reference_index is None:
                        continue
                    for span in spans.values():
                        if span[0] <= reference_index + 1 <= span[1]:
                            cdr_set.add(position)
                rows = geo.antibody_geometry(model, heavy_id, light_id,
                                             cdr_positions=cdr_set)
                maps = {"H": heavy_map}
                if light_id and light_id in model:
                    light_observed, _r = chain_sequence(model[light_id])
                    if len(light_observed) >= 30:
                        maps["L"] = map_observed(
                            aligner,
                            record["light_seq"][:len(light_observed) + 50],
                            light_observed)
                keyed = [(r["role"], r) for r in rows]

            for key_name, row in keyed:
                mapping = maps.get(key_name)
                if mapping is None:
                    continue
                reference_index = mapping[row["index"]]
                if reference_index is None:
                    continue
                stored_row = want.get((pdb, key_name, reference_index + 1))
                if stored_row is None:
                    unmatched += 1
                    continue
                compared += 1
                for field in fields:
                    worst[field] = max(
                        worst[field],
                        abs(float(row[field]) - float(stored_row[field])))

        differing = {f: d for f, d in worst.items() if d > 1e-9}
        print(f"    비교한 행 {compared:,}개 / 저장본에 짝이 없던 행 {unmatched}개")
        if differing:
            failures += 1
            print("    ✗ 값이 다른 항목이 있다:")
            for field, value in sorted(differing.items(), key=lambda x: -x[1]):
                print(f"        {field:20s} 최대 차이 {value:.6g}")
        else:
            print(f"    ✓ {len(fields)}개 특징 전부 완전 일치 (최대 차이 0)")

    print()
    print(BAR)
    if failures:
        print("✗ 재현 실패. 이 상태로 예측하면 학습 때와 다른 특징을 모델에 넣는다.")
        return 1
    print("✓ 재현 성공 — 이 도구가 계산하는 특징은 모델이 학습한 특징과 같다.")
    print(BAR)
    return 0


# ===================================================================== info

def cmd_info(args):
    print(BAR)
    print(f"gq {__version__} — 모델 카드")
    print(BAR)
    print()
    print("이 도구는 27단계까지의 실험 중 **새 입력에 쓸 수 있는 것만** 묶은 것이다.")
    print("아래 숫자는 전부 항원 집단 단위 5겹 교차검증 값이다. 같은 항원의 구조가")
    print("학습과 시험에 함께 들어가지 않게 나눈 것이다.")
    print()
    missing = []
    for name, description in (
            ("paratope_seq", "서열만으로 항체 파라토프"),
            ("paratope_3d", "구조까지 쓸 때의 파라토프"),
            ("epitope_3d", "항원 구조에서 에피토프")):
        try:
            meta = md.load(name)["meta"]
        except FileNotFoundError:
            missing.append(name)
            print(f"[{name}] {description}")
            print("    아직 학습하지 않았다 -> python scripts/gq.py train")
            print()
            continue
        print(f"[{name}] {description}")
        print(f"    학습   잔기 {meta['n']:,}개 / 구조 {meta['n_groups']}개 / "
              f"항원 집단 {meta['n_clusters']}개 / 특징 {meta['n_features']}개")
        print(f"    양성   {meta['n_positive']:,}개 ({meta['base_rate'] * 100:.2f}%)")
        print(f"    AUC    {meta['auc']:.4f}")
        print(f"    AP     {meta['ap']:.4f}   (양성이 드물 때 AUC 보다 정직한 지표)")
        print(f"    상위{meta['k']} 정밀도  {meta['top_precision']:.4f}  "
              f"— 구조별 기준선 {meta['top_baseline']:.4f} 대비 "
              f"{meta['top_precision'] / max(1e-9, meta['top_baseline']):.2f}배")
        if "plain_auc" in meta:
            print(f"    ↑ {meta.get('plain_name', '한 블록')}을 빼면 "
                  f"AUC {meta['plain_auc']:.4f} / AP {meta['plain_ap']:.4f} "
                  f"/ 상위{meta['k']} {meta['plain_top_precision']:.4f}"
                  f"  (그 블록의 몫: AP "
                  f"{meta['ap'] - meta['plain_ap']:+.4f})")
        if "prior_auc" in meta:
            print(f"    기준선 모델 없이 {meta['prior_name']}만 쓰면 "
                  f"AUC {meta['prior_auc']:.4f} / AP {meta['prior_ap']:.4f} "
                  f"/ 상위{meta['k']} {meta['prior_top_precision']:.4f}")
            print(f"           -> 모델이 더 얻은 것: AUC "
                  f"{meta['auc'] - meta['prior_auc']:+.4f}  AP "
                  f"{meta['ap'] - meta['prior_ap']:+.4f}  상위{meta['k']} "
                  f"{meta['top_precision'] - meta['prior_top_precision']:+.4f}")
        if "control_auc" in meta:
            print(f"    대조   라벨을 섞어 학습하면 AUC {meta['control_auc']:.4f} "
                  f"/ 상위{meta['k']} {meta['control_top_precision']:.4f}")
        print()
    print(BAR)
    print("한계 — 쓰기 전에 읽어야 하는 것")
    print(BAR)
    print("""
  1. 점수는 확률이 아니라 **순위를 매기는 값**이다. 0.8 이 '80% 확률로 닿는다'
     는 뜻이 아니다. 구조 안에서 상대적으로 높은 곳을 보는 데 쓴다.

  2. 에피토프 모델은 **항원 구조가 있을 때만** 쓸 수 있다. 서열만 있는 새
     항원에는 못 쓴다 (기하 특징을 계산할 수 없다). 18단계에서 서열만 쓰면
     AUC 0.732 였고, 그 설정은 이 도구에 넣지 않았다.

  3. 학습에 쓴 구조는 전부 **항체-항원 복합체**에서 떼어낸 것이다. 결합한
     상태의 모양이므로 유도 적합(induced fit)이 이미 반영돼 있다. 결합하지
     않은 상태의 구조에 쓰면 성능이 떨어질 수 있고, 그건 측정하지 않았다.

  4. 좌표가 없는 잔기(disordered)는 빠진다. 유연한 고리가 빠지므로 '쉬운
     쪽만 남은' 평가일 수 있다.

  5. 2차구조는 DSSP 가 아니라 CA 거리 대리지표다 (i±2,3,4 거리). 나선과
     병풍의 구분이 거칠다.

  6. IMGT 번호는 ANARCI 본체로 검증한 것이 아니다. hmmscan 바이너리가 없어
     못 돌린다. anarci 가 배포하는 간격정렬 서열에 직접 정렬해 번호를 옮긴
     것이고, 보존 자리(C23·W41·C104)와 CDR3 길이 분포로만 확인했다.

  7. 접합부 IMGT 번호(111.x/112.x)는 구현하지 않았다. V 끝과 J 시작 사이는
     번호 없이 영역만 CDR3 으로 둔다.

  8. 다량체 항원은 다른 사슬에 덮인 면이 '묻힘' 으로 계산된다.

  9. **이 도구는 항체를 설계하지 않는다.** 어디가 닿을지를 순위로 매기는
     것까지가 측정된 능력이다. 서열을 만들어 내는 실험(5·10·11단계)은
     검증을 통과하지 못해 넣지 않았다.""")
    print()
    print("  재현: python scripts/gq.py verify   (기하 계산이 학습 때와 같은지)")
    print("        python scripts/run_pipeline.py --check  (전체 단계 산출물)")
    if missing:
        print()
        print(f"  아직 학습하지 않은 모델: {', '.join(missing)}")
    return 0


# ===================================================================== 앞단

def build_parser():
    parser = argparse.ArgumentParser(
        prog="gq", description="항체·항원 잔기 수준 분석 도구 "
                               "(그랜드퀘스트 1~27단계에서 검증된 것만)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""예시
  gq number   --heavy EVQLQQSGPELVKPGASVKMSCKASGYTFTSYVMHWVKQKPGQGLEWIGYINPYSDGTNYNEKFKGKATLTSDKSSSTAYMELSSLTSEDSAVYYCARLTTVVEGAMDYWGQGTSVTVSS
  gq number   --fasta my_antibody.fasta
  gq germline --fasta my_antibody.fasta
  gq chains   --struct data/raw/structures/7K43.cif
  gq paratope --fasta my_antibody.fasta                      (서열만)
  gq paratope --struct 7K43.cif --heavy-chain H --light-chain L
  gq epitope  --struct 7K43.cif --chain A
  gq epitope  --struct 7K43.cif --chain A --antibody-chain H,L   (실측과 대조)
  gq info
  gq verify
""")
    parser.add_argument("--version", action="version",
                        version=f"gq {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_sequence_args(p):
        p.add_argument("--fasta", help="FASTA 파일 (사슬 종류는 자동 판별)")
        p.add_argument("--heavy", help="중쇄 서열을 직접")
        p.add_argument("--light", help="경쇄 서열을 직접")
        p.add_argument("--csv", help="결과를 CSV 로 저장할 경로")

    p = sub.add_parser("number", help="IMGT 번호·영역·CDR (서열만 있으면 된다)")
    add_sequence_args(p)
    p.set_defaults(func=cmd_number)

    p = sub.add_parser("germline", help="V/J 유전자 배정과 영역별 돌연변이")
    add_sequence_args(p)
    p.set_defaults(func=cmd_germline)

    p = sub.add_parser("chains", help="구조 파일의 사슬 목록 (항체/항원 추정)")
    p.add_argument("--struct", required=True, help="mmCIF 또는 PDB 파일")
    p.set_defaults(func=cmd_chains)

    p = sub.add_parser("paratope", help="항체 잔기별 '항원과 닿을 것 같은' 순위")
    add_sequence_args(p)
    p.add_argument("--struct", help="구조 파일 (주면 3차원 모델을 쓴다)")
    p.add_argument("--heavy-chain", help="구조에서 중쇄 사슬 id")
    p.add_argument("--light-chain", help="구조에서 경쇄 사슬 id")
    p.add_argument("--antigen-chain",
                   help="실측 대조용 — 항원 사슬 id (쉼표로 여러 개). "
                        "예측에는 쓰지 않고 맞았는지 채점만 한다")
    p.add_argument("--top", type=int, default=20, help="몇 개까지 보여줄까 (기본 20)")
    p.set_defaults(func=cmd_paratope)

    p = sub.add_parser("epitope", help="항원 잔기별 '항체가 붙을 것 같은' 순위")
    p.add_argument("--struct", required=True, help="mmCIF 또는 PDB 파일")
    p.add_argument("--chain", help="항원 사슬 id (쉼표로 여러 개). 생략하면 추정")
    p.add_argument("--antibody-chain",
                   help="실측 대조용 — 항체 사슬 id (쉼표로 여러 개)")
    p.add_argument("--top", type=int, default=25, help="몇 개까지 (기본 25)")
    p.add_argument("--csv", help="결과를 CSV 로 저장할 경로")
    p.set_defaults(func=cmd_epitope)

    p = sub.add_parser("train", help="모델을 학습해 저장한다 (느리다)")
    p.add_argument("--only", help="paratope | epitope | 모델 이름 하나")
    p.add_argument("--control", action="store_true",
                   help="라벨을 섞은 대조도 함께 돌린다 (시간이 두 배)")
    p.add_argument("--with-prior", action="store_true",
                   help="파라토프에 'IMGT 번호별 접촉률 표' 열을 넣는다. "
                        "재서 보니 도움이 안 됐다(AP ±0.001) — 기본은 끔")
    p.add_argument("--epitope-labels", default="any_chain",
                   choices=list(md.EPITOPE_LABELS),
                   help="에피토프 라벨 방식. any_chain(기본) = 기준위치마다 "
                        "행 하나, '어느 사슬에서든 닿았나'. "
                        "engaged_chain = 접촉이 가장 많은 사슬만. "
                        "per_chain = 사슬별 행 (대칭 잡음이 있다)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("verify", help="기하 계산이 학습 때와 같은지 검사")
    p.add_argument("--count", type=int, default=4,
                   help="구조 몇 개로 검사할까 (기본 4)")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("info", help="모델 카드 — 성능과 한계")
    p.set_defaults(func=cmd_info)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)
