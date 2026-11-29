"""FireChain 실시간 실행: python scripts/live.py [--no-gk2a] [--no-open] [--days N] [--replay 2025-03-24T06:00]

--replay: 과거 시각(UTC)을 지금처럼 재현 (보관 FIRMS·천리안·ERA5 사용) — 산불이 없는 날 시험·발표용
--notify-replay: 재현 모드에서도 텔레그램 알림을 '[재현 테스트]'로 보냄 (기본은 실시간에서만 전송)
텔레그램 알림: 주의 이상(24시간 예측 면적 ≥ 5km²) 확인 산불이 새로 생기거나 등급이 오르면 1회 전송

1) NASA FIRMS 실시간 화재점(최근 N일) → 상시 열원 제외 → 진행 중 산불 자동 탐지
2) 천리안 2A호 최근 6시간 → ConvLSTM으로 FIRMS가 아직 못 잡은 새 화재 후보
3) 산불별 기상 예보(Open-Meteo) + 학습된 확산 모델 → 12/24/36/48시간 확산 + 불확실성 경계
4) live/FireChain_live.html 생성 후 브라우저로 열기
"""
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from firechain.live import run   # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--log" in args:                      # 작업 스케줄러(pythonw, 창 없음)용: 출력을 파일에 기록
        lp = Path(args[args.index("--log") + 1])
        lp.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(lp, "a", encoding="utf-8", buffering=1)
        print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} 자동 실행 =====")
    days = int(args[args.index("--days") + 1]) if "--days" in args else 3
    replay = datetime.fromisoformat(args[args.index("--replay") + 1]) if "--replay" in args else None
    out = run(with_gk2a="--no-gk2a" not in args, days=days, replay=replay,
              notify_replay="--notify-replay" in args)
    if "--no-open" not in args:
        os.startfile(out)
