"""NASA FIRMS 위성 화재 탐지점 (VIIRS/MODIS 표준처리 SP) — 한반도, 기간 지정.

키는 .env 의 FIRMS_MAP_KEY 에서 읽음 (코드·결과에 키를 남기지 않음).
사용: python scripts/fetch_firms.py data/raw 2025-03-01 2025-04-30
"""
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BBOX = "124.5,33.0,131.0,39.0"
SOURCES = ["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP", "MODIS_SP"]


def load_key():
    env = Path(__file__).resolve().parent.parent / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("FIRMS_MAP_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(".env 에 FIRMS_MAP_KEY 가 없습니다")


def main():
    root, d0, d1 = Path(sys.argv[1]) / "firms", date.fromisoformat(sys.argv[2]), date.fromisoformat(sys.argv[3])
    root.mkdir(parents=True, exist_ok=True)
    key = load_key()
    for src in (sys.argv[4:] or SOURCES):
        header, rows, d = None, [], d0
        while d <= d1:
            n = min(5, (d1 - d).days + 1)          # API 허용 범위 1..5일
            url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{BBOX}/{n}/{d.isoformat()}"
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    lines = r.read().decode().strip().splitlines()
            except urllib.error.HTTPError:          # 해당 기간 자료 없는 위성 (예: NOAA-21 2023년 이전)
                lines = []
            if lines and not lines[0].startswith("latitude"):
                lines = []
            if lines:
                header = header or lines[0]
                rows += lines[1:]
            d += timedelta(days=n)
            time.sleep(0.5)
        out = root / f"{src}_korea_{d0:%Y%m%d}_{d1:%Y%m%d}.csv"
        out.write_text("\n".join([header or ""] + rows) + "\n", encoding="utf-8")
        print(f"{src}: {len(rows)}개 탐지점 → {out.name}", flush=True)


if __name__ == "__main__":
    main()
