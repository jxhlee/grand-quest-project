"""
28단계 — 통합 도구(gq)의 모델을 학습해 저장한다.

이 파일은 얇은 껍데기다. 실제 내용은 `scripts/gqkit/` 에 있고, 사람이 쓸 때는
`python scripts/gq.py train` 으로 바로 부른다. 여기 둔 이유는 하나다 —
run_pipeline.py 가 단계를 `python <스크립트>` 로만 실행하므로, 모델 파일이
재현 체인 안에 들어오려면 인자 없이 돌아가는 입구가 필요하다.

만드는 것: results/gq_models/{paratope_seq,paratope_3d,epitope_3d}.joblib
"""

import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gqkit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["train", "--control"]))
