#!/usr/bin/env python
"""
gq — 이 프로젝트의 통합 명령줄 도구.

    python scripts/gq.py --help
    python scripts/gq.py info

실험 스크립트(stage1~27)는 '데이터셋 전체를 돌려 표를 찍는' 연구용이다.
이 파일은 그 반대다 — **내 입력에 대해 답을 준다.**
"""

import sys
from pathlib import Path

# 윈도우 콘솔은 기본 인코딩이 cp949 라서 '—' 같은 글자에서 터진다.
# 처음 돌렸을 때 --help 조차 UnicodeEncodeError 로 죽었다. 여기서 먼저 고친다.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):            # 파이프로 묶였을 때 등
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gqkit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
