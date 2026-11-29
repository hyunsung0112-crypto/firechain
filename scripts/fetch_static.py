"""계정 없이 받을 수 있는 보조 자료 다운로드 (한반도 / 의성 산불 2025-03).

- Copernicus DEM GLO-30      : s3://copernicus-dem-30m (지형·경사)
- ESA WorldCover 2021 10m    : s3://esa-worldcover   (토지피복 → 연료 유형 대용)
- Open-Meteo ERA5 시간별     : archive-api.open-meteo.com (기온·습도·바람·강수)
- Sentinel-2 L2A (Earth Search STAC) : 산불 전/후 B8A·B12·SCL → dNBR 연소 경계
사용: python scripts/fetch_static.py data/raw [dem|worldcover|weather|s2 ...]
"""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIRE_BBOX = [128.35, 36.15, 129.60, 36.85]          # 의성·안동·청송·영양·영덕 일대 (lon/lat)


def get(url, dst, timeout=300):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(str(dst) + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}"
    Path(str(dst) + ".part").replace(dst)
    return f"ok {dst.stat().st_size / 1e6:.1f}MB"


def run(jobs, n=4):
    with ThreadPoolExecutor(n) as ex:
        for (url, dst), st in zip(jobs, ex.map(lambda j: get(*j), jobs)):
            if not st.startswith("HTTP 404"):
                print(f"  {Path(dst).name}: {st}", flush=True)


def dem(root):
    print("[DEM] Copernicus GLO-30 (한반도 남부 1°타일, 바다 타일은 없음)")
    jobs = []
    for lat in range(33, 39):
        for lon in range(124, 131):
            nm = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            jobs.append((f"https://copernicus-dem-30m.s3.amazonaws.com/{nm}/{nm}.tif", root / "dem" / f"{nm}.tif"))
    run(jobs)


def worldcover(root):
    print("[WorldCover] ESA 2021 v200 (3°타일)")
    jobs = []
    for t in ["N33E123", "N33E126", "N33E129", "N36E123", "N36E126", "N36E129"]:
        nm = f"ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
        jobs.append((f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{nm}",
                     root / "worldcover" / nm))
    run(jobs)


def weather(root):
    print("[Weather] Open-Meteo ERA5 시간별, 화재 지역 0.1° 격자, 2025-03-15~03-31")
    lats = [round(36.1 + 0.1 * i, 2) for i in range(9)]
    lons = [round(128.3 + 0.1 * j, 2) for j in range(14)]
    pts = [(a, b) for a in lats for b in lons]
    out = []
    for k in range(0, len(pts), 40):
        sub = pts[k:k + 40]
        q = urllib.parse.urlencode(dict(
            latitude=",".join(str(p[0]) for p in sub), longitude=",".join(str(p[1]) for p in sub),
            start_date="2025-03-15", end_date="2025-03-31", timezone="UTC",
            hourly="temperature_2m,relative_humidity_2m,dew_point_2m,wind_speed_10m,wind_direction_10m,"
                   "wind_gusts_10m,precipitation,soil_moisture_0_to_7cm"))
        with urllib.request.urlopen("https://archive-api.open-meteo.com/v1/archive?" + q, timeout=300) as r:
            d = json.loads(r.read())
        out += d if isinstance(d, list) else [d]
    dst = root / "weather" / "era5_openmeteo_uiseong_202503.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out), encoding="utf-8")
    print(f"  {dst.name}: {len(out)}개 지점, {dst.stat().st_size / 1e6:.1f}MB")


def s2(root):
    print("[Sentinel-2] Earth Search STAC: 산불 전(03-01~03-21) / 후(03-29~04-20), 구름<20%")
    for tag, dt in [("pre", "2025-03-01T00:00:00Z/2025-03-21T23:59:59Z"),
                    ("post", "2025-03-29T00:00:00Z/2025-04-20T23:59:59Z")]:
        q = urllib.parse.urlencode(dict(collections="sentinel-2-l2a", bbox=",".join(map(str, FIRE_BBOX)),
                                        datetime=dt, limit=100))
        with urllib.request.urlopen("https://earth-search.aws.element84.com/v1/search?" + q, timeout=120) as r:
            feats = json.loads(r.read())["features"]
        best = {}
        # 구름 + 관측폭 밖(자료 없음) 비율이 가장 작은 장면
        cc = lambda f: f["properties"].get("eo:cloud_cover", 100.0) + f["properties"].get("s2:nodata_pixel_percentage", 0.0)
        for f in feats:   # MGRS 타일별 구름 최소 장면
            if f["properties"].get("eo:cloud_cover", 100.0) >= 20 or not all(b in f["assets"] for b in ("nir08", "swir22", "scl")):
                continue
            tile = f["properties"].get("grid:code", f["id"].split("_")[1])
            if tile not in best or cc(f) < cc(best[tile]):
                best[tile] = f
        meta, jobs = [], []
        for tile, f in sorted(best.items()):
            p = f["properties"]
            print(f"  {tag} {tile}: {f['id']} 구름 {p['eo:cloud_cover']:.1f}%")
            meta.append(dict(id=f["id"], tile=tile, datetime=p["datetime"], cloud=p["eo:cloud_cover"],
                             bbox=f["bbox"], epsg=p.get("proj:epsg")))
            for band in ("nir08", "swir22", "scl"):   # B8A, B12, 장면분류
                href = f["assets"][band]["href"]
                jobs.append((href, root / "sentinel2" / tag / f"{f['id']}_{band}.tif"))
        (root / "sentinel2").mkdir(parents=True, exist_ok=True)
        (root / "sentinel2" / f"{tag}_scenes.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        run(jobs)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for what in (sys.argv[2:] or ["weather", "dem", "worldcover", "s2"]):
        globals()[what](root)
