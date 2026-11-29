"""공식 산불 기록(산림청 진화자원이력·산불통계, 2026) 대비 위성 탐지율·감지 지연 평가.

1) 리 단위 주소 → 좌표 (OpenStreetMap Nominatim, 공개 지명만 전송, 1초 1건, 캐시)
2) 각 산불: 발생~진화(+2h) 시간창 안에서 위치 4km 이내 NASA VIIRS 화재점이 있으면 '탐지'
   → 면적 구간별 탐지율, 발생 시각 대비 첫 탐지 지연
3) 반대로 남한 육지의 VIIRS 화재점(상시 열원 제외) 중 어떤 산불 기록과도 맞지 않는 것 → 산불 외 열원 비율
사용: python scripts/eval_official.py
"""
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E          # noqa: E402
from firechain import real as R            # noqa: E402
from firechain.notify import in_south_korea  # noqa: E402
from firechain.xlsx import read_xlsx       # noqa: E402

FS = R.RAW / "fire_stats"
GEO = E.CACHE / "geocode.json"
SIDO = {"서울": "서울특별시", "부산": "부산광역시", "대구": "대구광역시", "인천": "인천광역시", "광주": "광주광역시",
        "대전": "대전광역시", "울산": "울산광역시", "세종": "세종특별자치시", "경기": "경기도", "강원": "강원특별자치도",
        "충북": "충청북도", "충남": "충청남도", "전북": "전북특별자치도", "전남": "전라남도", "전남광주": "전라남도",
        "경북": "경상북도", "경남": "경상남도", "제주": "제주특별자치도"}


def log(*a):
    print(*a, flush=True)


def nominatim(q):
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        dict(q=q, format="json", limit=1, countrycodes="kr", **{"accept-language": "ko"}))
    req = urllib.request.Request(url, headers={"User-Agent": "FireChain-research/0.1 (student wildfire study)"})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read())
            return (float(d[0]["lat"]), float(d[0]["lon"])) if d else None
        except Exception:
            time.sleep(5 * (k + 1))
    return None


def geocode(addr, cache):
    """'충남 태안 원북 방갈' → 리 → 읍면 → 시군 순으로 좁혀 가며 검색. (좌표, 정밀도) 반환."""
    if addr in cache:
        return cache[addr]
    parts = addr.split()
    sido = SIDO.get(parts[0], parts[0])
    rest = parts[1:]
    out = None
    for n, level in ((len(rest), "리"), (len(rest) - 1, "읍면"), (1, "시군")):
        if n < 1:
            continue
        q = " ".join([sido] + rest[:n])
        res = nominatim(q)
        time.sleep(1.1)                       # Nominatim 사용 정책: 초당 1건 이하
        if res:
            out = dict(lat=res[0], lon=res[1], level=level, q=q)
            break
    cache[addr] = out
    return out


def km(a, b, c, d):
    return math.hypot((a - c) * 111.0, (b - d) * 111.0 * math.cos(math.radians(a)))


def main(times_file="진화자원이력.xlsx", stats_file="산불통계.xlsx", years=(2026,), out_name="official_eval_2026.json"):
    rows = list(read_xlsx(FS / times_file).values())[0][1:]
    stats = list(read_xlsx(FS / stats_file).values())[0][1:]
    area = {}
    for d, place, cause, ha in stats:            # 날짜+읍면까지 일치로 면적·원인 연결
        area.setdefault((d[:10], " ".join(place.split()[:3])), []).append((float(ha or 0), cause))
    fires = []
    for addr, t0, t1, heli, crew, equip, *stage in rows:
        k = (t0[:10], " ".join(addr.split()[:3]))
        ha, cause = (area[k].pop(0) if area.get(k) else (None, None))
        fires.append(dict(addr=addr, t0=datetime.fromisoformat(t0) - timedelta(hours=9),   # KST → UTC
                          t1=datetime.fromisoformat(t1) - timedelta(hours=9) if t1 and t1 != "-" else None,
                          ha=ha, cause=cause, heli=int(heli or 0)))
    fires = [f for f in fires if f["t0"].year in years]
    log(f"[1] {min(years)}~{max(years)}년 산불 {len(fires)}건 (면적 연결 {sum(f['ha'] is not None for f in fires)}건) 주소 → 좌표")
    cache = json.loads(GEO.read_text(encoding="utf-8")) if GEO.exists() else {}
    for i, f in enumerate(fires):
        f["geo"] = geocode(f["addr"], cache)
        if (i + 1) % 50 == 0:
            GEO.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            log(f"    {i + 1}/{len(fires)}")
    GEO.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    ok = [f for f in fires if f["geo"]]
    log(f"    좌표 변환 {len(ok)}/{len(fires)} (리 {sum(f['geo']['level'] == '리' for f in ok)}, "
        f"읍면 {sum(f['geo']['level'] == '읍면' for f in ok)}, 시군 {sum(f['geo']['level'] == '시군' for f in ok)})")

    log("[2] NASA VIIRS 화재점과 대조")
    pts = [p for p in R.firms_points(("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP",
                                       "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"))
           if p[0].year in years]
    persist = E.persistent_cells(R.firms_points())
    pts = [p for p in pts if E.CELL_KEY(p) not in persist and in_south_korea(p[1], p[2])]
    log(f"    대상 기간 남한 VIIRS 화재점(상시 열원 제외) {len(pts)}개, 마지막 {max(p[0] for p in pts):%m-%d}")
    last_pt = max(p[0] for p in pts)
    matched = set()
    R_KM = 4.0
    for f in ok:
        if f["t0"] > last_pt:
            f["det"] = None
            continue
        end = (f["t1"] or f["t0"] + timedelta(hours=6)) + timedelta(hours=2)
        hits = [(p[0], i) for i, p in enumerate(pts) if f["t0"] - timedelta(hours=1) <= p[0] <= end
                and km(f["geo"]["lat"], f["geo"]["lon"], p[1], p[2]) <= R_KM]
        f["det"] = min(hits)[0] if hits else False
        matched |= {i for _, i in hits}
    bins = [("1ha 미만", 0, 1), ("1~10ha", 1, 10), ("10ha 이상", 10, 1e9)]
    res = {}
    for name, lo, hi in bins + [("전체", 0, 1e9)]:
        sel = [f for f in ok if f.get("det") is not None and f["ha"] is not None and lo <= f["ha"] < hi]
        det = [f for f in sel if f["det"]]
        lat = sorted((f["det"] - f["t0"]).total_seconds() / 60 for f in det)
        res[name] = dict(n=len(sel), detected=len(det), rate=round(len(det) / max(len(sel), 1), 3),
                         median_latency_min=round(lat[len(lat) // 2]) if lat else None,
                         dur_median_min=round(sorted(((f["t1"] or f["t0"]) - f["t0"]).total_seconds() / 60
                                                     for f in sel)[len(sel) // 2]) if sel else None)
        log(f"    {name:8s} 산불 {len(sel):4d}건 · VIIRS 탐지 {len(det):3d}건 ({res[name]['rate']:.1%})"
            + (f" · 첫 탐지 지연 중앙값 {res[name]['median_latency_min']}분" if lat else "")
            + (f" · 진화까지 중앙값 {res[name]['dur_median_min']}분" if sel else ""))
    unmatched = len(pts) - len(matched)
    log(f"[3] 산불 기록과 안 맞는 남한 VIIRS 화재점 {unmatched}/{len(pts)} ({unmatched / len(pts):.0%}) — 논밭·쓰레기 소각, 건물 화재 등")
    out = dict(n_fires=len(fires), geocoded=len(ok), radius_km=R_KM, by_area=res,
               viirs_points_2026=len(pts), viirs_unmatched=unmatched,
               fires=[dict(addr=f["addr"], t0_utc=f["t0"].isoformat(), ha=f["ha"], cause=f["cause"],
                           geo=f["geo"], detected_utc=(f["det"].isoformat() if f.get("det") else f.get("det")))
                      for f in fires])
    (ROOT / "outputs" / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                                                             encoding="utf-8")
    log(f"완료 → outputs/{out_name}")


if __name__ == "__main__":
    if "--all" in sys.argv:      # 2022~2026 전체 (진화자원이력 (1), 산불통계 (1))
        main("진화자원이력 (1).xlsx", "산불통계 (1).xlsx", tuple(range(2022, 2027)), "official_eval_2022_2026.json")
    else:
        main()
