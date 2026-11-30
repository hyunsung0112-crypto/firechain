"""실제 산불 사건 → 500m 격자 학습 자료.

- FIRMS VIIRS 화재점에서 상시 열원(제철소·시멘트 공장 등) 제거 후 시공간 군집 → 산불 사건
- 관측 시각별 누적 연소 발자국 (500m 격자)
- 정적 입력: ESA WorldCover 연료 4분류 비율, Copernicus DEM 고도
- 기상: ERA5 (Open-Meteo) 사건 중심점 시간별 풍향·풍속·습도
- 검증: Sentinel-2 dNBR 최종 연소 지역 (의성)
"""
import glob
import json
import math
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile

imagecodecs.floatpred_decode  # 지연 로딩 강제 (스레드에서 DEM 디코딩 시 간헐적 DelayedImportError 방지)
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, label

from . import real as R

RES_LAT, RES_LON = 0.0045, 0.0056      # ≈ 500m × 500m (36°N)
CELL_KM = 0.5
CACHE = R.RAW.parent / "cache"


# ---------------- 사건 추출 ----------------
CELL_KEY = lambda p: (int((p[1] - 33) / 0.05), int((p[2] - 124.5) / 0.05))


def persistent_cells(pts, persist_days=15):
    """여러 해 봄철 15일 이상 탐지된 0.05° 칸(+이웃) = 상시 열원(제철소·시멘트·발전소 등)."""
    days = defaultdict(set)
    for p in pts:
        days[CELL_KEY(p)].add(p[0].date())
    persist = set()
    for k, v in days.items():
        if len(v) >= persist_days:
            persist |= {(k[0] + a, k[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    return persist


def detect_events(pts, min_pts=60, persist_days=15, min_obs=4, persist=None):
    key = CELL_KEY
    if persist is None:
        persist = persistent_cells(pts, persist_days)
    fp = [p for p in pts if key(p) not in persist]
    if not fp:
        return []
    d0 = min(p[0] for p in fp).date().toordinal()
    D = max(p[0] for p in fp).date().toordinal() - d0 + 2
    cube = np.zeros((D, 130, 140), bool)
    for p in fp:
        i, j = key(p)
        cube[p[0].date().toordinal() - d0, i, j] = True
    lab, _ = label(binary_dilation(cube, structure=np.ones((3, 1, 1))), structure=np.ones((3, 3, 3)))
    ev = defaultdict(list)
    for p in fp:
        i, j = key(p)
        ev[lab[p[0].date().toordinal() - d0, i, j]].append(p)
    out = []
    for v in ev.values():
        obs = {(p[0] + timedelta(minutes=5)).replace(minute=0) for p in v}
        if len(v) < min_pts or len(obs) < min_obs:
            continue
        la = np.array([p[1] for p in v]); lo = np.array([p[2] for p in v])
        t0 = min(p[0] for p in v)
        out.append(dict(id=f"{t0:%Y%m%d}_{la.mean():.2f}N{lo.mean():.2f}E", pts=v, n=len(v), t0=t0,
                        t1=max(p[0] for p in v), lat=float(la.mean()), lon=float(lo.mean()),
                        bbox=(la.min() - 0.08, la.max() + 0.08, lo.min() - 0.08, lo.max() + 0.08)))
    return sorted(out, key=lambda e: -e["n"])


# ---------------- 격자 / 발자국 ----------------
class EvGrid:
    def __init__(self, bbox):
        self.lat_top, self.lon_left = bbox[1], bbox[2]
        self.H = int(math.ceil((bbox[1] - bbox[0]) / RES_LAT))
        self.W = int(math.ceil((bbox[3] - bbox[2]) / RES_LON))
        self.H, self.W = self.H + (-self.H) % 4, self.W + (-self.W) % 4    # U-Net 배수
        self.lat = self.lat_top - (np.arange(self.H) + 0.5) * RES_LAT
        self.lon = self.lon_left + (np.arange(self.W) + 0.5) * RES_LON

    def index(self, lat, lon):
        return (np.floor((self.lat_top - np.asarray(lat)) / RES_LAT).astype(int),
                np.floor((np.asarray(lon) - self.lon_left) / RES_LON).astype(int))

    def inside(self, i, j):
        return (i >= 0) & (i < self.H) & (j >= 0) & (j < self.W)


def footprints(ev, g):
    """관측 시각(위성 통과)마다 누적 연소 발자국 (T,H,W)."""
    pts = sorted(ev["pts"], key=lambda p: p[0])
    groups = []
    for p in pts:                       # 같은 위성 통과(20분 이내) 묶기
        if groups and (p[0] - groups[-1][-1][0]).total_seconds() <= 1200:
            groups[-1].append(p)
        else:
            groups.append([p])
    times, F = [], []
    acc = np.zeros((g.H, g.W), bool)
    for grp in groups:
        i, j = g.index([p[1] for p in grp], [p[2] for p in grp])
        ok = g.inside(i, j)
        acc[i[ok], j[ok]] = True
        times.append(grp[0][0])
        # VIIRS 375m 점 → 1칸 팽창 + 닫기 + 내부 채우기 (활성 전선 안쪽 = 이미 연소). S2 dNBR과 IoU 최대 설정
        m = np.pad(binary_dilation(acc, iterations=1), 4)
        F.append(binary_fill_holes(binary_closing(m, iterations=2))[4:-4, 4:-4])
    return times, np.array(F)


def footprint_at(times, F, t):
    k = np.searchsorted(np.array(times, dtype="datetime64[s]"), np.datetime64(t), side="right") - 1
    return F[k] if k >= 0 else np.zeros(F.shape[1:], bool)


def target_at(times, F, t, tol_h=3):
    if not times:
        return None
    d = [abs((x - t).total_seconds()) for x in times]
    k = int(np.argmin(d))
    return F[k] if d[k] <= tol_h * 3600 else None


# ---------------- 정적 입력 ----------------
def _tiles_for(g, pattern_fn):
    out = []
    for p in pattern_fn():
        t = tifffile.TiffFile(p)
        tie, sc = t.pages[0].tags["ModelTiepointTag"].value, t.pages[0].tags["ModelPixelScaleTag"].value
        h, w = t.series[0].shape
        top, left, bot, right = tie[4], tie[3], tie[4] - h * sc[1], tie[3] + w * sc[0]
        if bot < g.lat_top and top > g.lat[-1] and right > g.lon_left and left < g.lon[-1]:
            out.append((p, t, tie, sc))
    return out


def _accum(g, tiles, level, fn, ncls=None):
    acc = np.zeros((ncls or 1, g.H, g.W)); cnt = np.zeros((g.H, g.W))
    for _, t, tie, sc in tiles:
        arr = t.series[0].levels[level].asarray(maxworkers=1)
        f = t.series[0].shape[0] / arr.shape[0]
        la = tie[4] - (np.arange(arr.shape[0]) + 0.5) * sc[1] * f
        lo = tie[3] + (np.arange(arr.shape[1]) + 0.5) * sc[0] * f
        ri = np.floor((g.lat_top - la) / RES_LAT).astype(int)
        ci = np.floor((lo - g.lon_left) / RES_LON).astype(int)
        rs, cs = np.flatnonzero((ri >= 0) & (ri < g.H)), np.flatnonzero((ci >= 0) & (ci < g.W))
        if not len(rs) or not len(cs):
            continue
        sub = arr[rs[0]:rs[-1] + 1, cs[0]:cs[-1] + 1]
        RI, CI = np.meshgrid(ri[rs[0]:rs[-1] + 1], ci[cs[0]:cs[-1] + 1], indexing="ij")
        v = fn(sub.ravel())
        if ncls:
            np.add.at(acc, (v, RI.ravel(), CI.ravel()), 1)
        else:
            np.add.at(acc[0], (RI.ravel(), CI.ravel()), v)
        np.add.at(cnt, (RI.ravel(), CI.ravel()), 1)
    return acc / np.maximum(cnt, 1)


def static_inputs(g, eid):
    """(5,H,W): 연료 비율 [비연소, 초지·농경, 관목, 산림] + 고도(km)."""
    c = CACHE / f"ev_static_{eid}_{g.H}x{g.W}_{g.lat_top:.3f}_{g.lon_left:.3f}.npz"   # 격자 범위별 캐시
    if c.exists():
        return np.load(c)["s"]
    lut = np.zeros(256, int)
    lut[[30, 40, 100]] = 1; lut[20] = 2; lut[[10, 95]] = 3
    fuel = _accum(g, _tiles_for(g, lambda: sorted(glob.glob(str(R.RAW / "worldcover" / "*.tif")))), 3,
                  lambda v: lut[v], 4)
    fuel[0] += 1 - fuel.sum(0)                     # 자료 없음(바다 등) = 비연소
    elev = _accum(g, _tiles_for(g, lambda: sorted(glob.glob(str(R.RAW / "dem" / "*.tif")))), 1, lambda v: v)[0]
    s = np.concatenate([fuel, (elev / 1000)[None]]).astype(np.float32)
    c.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(c, s=s)
    return s


# ---------------- 기상 (ERA5 via Open-Meteo, 사건 중심점) ----------------
def weather(ev, live=False):
    """live=True: Open-Meteo 예보 API (지난 2일 + 앞으로 3일) — 실시간 예측용."""
    c = CACHE / f"ev_weather_{ev['id']}{'_live' if live else ''}.json"
    if live:
        q = urllib.parse.urlencode(dict(latitude=round(ev["lat"], 3), longitude=round(ev["lon"], 3), timezone="UTC",
                                        past_days=2, forecast_days=3,
                                        hourly="relative_humidity_2m,wind_speed_10m,wind_direction_10m,"
                                               "wind_gusts_10m,precipitation"))
        c.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen("https://api.open-meteo.com/v1/forecast?" + q, timeout=120) as r:
            c.write_text(r.read().decode(), encoding="utf-8")
    elif not c.exists():
        q = urllib.parse.urlencode(dict(
            latitude=round(ev["lat"], 3), longitude=round(ev["lon"], 3), timezone="UTC",
            start_date=(ev["t0"] - timedelta(days=2)).date().isoformat(),
            end_date=(ev["t1"] + timedelta(days=3)).date().isoformat(),
            hourly="relative_humidity_2m,wind_speed_10m,wind_direction_10m"))
        import time
        for k in range(6):                     # 요청 한도(429)·일시 오류 시 재시도
            try:
                with urllib.request.urlopen("https://archive-api.open-meteo.com/v1/archive?" + q, timeout=120) as r:
                    c.write_text(r.read().decode(), encoding="utf-8")
                break
            except Exception:
                if k == 5:
                    raise
                time.sleep(10 * (k + 1))
    d = json.loads(c.read_text(encoding="utf-8"))["hourly"]
    t = [datetime.fromisoformat(x) for x in d["time"]]
    sp = np.array(d["wind_speed_10m"], float) / 3.6          # km/h → m/s
    fr = np.deg2rad(np.array(d["wind_direction_10m"], float))
    u, v = -sp * np.sin(fr), -sp * np.cos(fr)                # 바람이 불어가는 방향 (동, 북)
    return t, np.array(d["relative_humidity_2m"], float) / 100, u, v


def weather_window(w, t, hours=24):
    tt, rh, u, v = w
    m = np.array([(t <= x < t + timedelta(hours=hours)) for x in tt])
    if not m.any():
        m = np.array([abs((x - t).total_seconds()) < 3600 for x in tt])
    return float(np.nanmean(rh[m])), float(np.nanmean(u[m])), float(np.nanmean(v[m]))


# ---------------- Sentinel-2 dNBR ----------------
def latlon_to_utm(lat, lon, zone=52):
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    lon0 = np.deg2rad(zone * 6 - 183)
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    T, C = np.tan(lat) ** 2, ep2 * np.cos(lat) ** 2
    A = np.cos(lat) * (lon - lon0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * lat)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * lat) - (35 * e2 ** 3 / 3072) * np.sin(6 * lat))
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000
    y = k0 * (M + N * np.tan(lat) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                                     + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
    return x, y


def s2_burned(g, thr=0.27):
    """산불 전/후 Sentinel-2 dNBR > thr (중간 이상 피해) 비율 → (H,W) 연소 비율, 유효 마스크."""
    LA, LO = np.meshgrid(g.lat, g.lon, indexing="ij")
    X, Y = latlon_to_utm(LA, LO)
    burn = np.full((g.H, g.W), np.nan)
    root = R.RAW / "sentinel2"
    pre = json.loads((root / "pre_scenes.json").read_text(encoding="utf-8"))
    post = json.loads((root / "post_scenes.json").read_text(encoding="utf-8"))
    for sp in pre:
        so = next((s for s in post if s["tile"] == sp["tile"]), None)
        if so is None:
            continue
        rd = lambda tag, sid, b: tifffile.imread(str(root / tag / f"{sid}_{b}.tif"))
        t = tifffile.TiffFile(str(root / "pre" / f"{sp['id']}_nir08.tif"))
        tie, sc = t.pages[0].tags["ModelTiepointTag"].value, t.pages[0].tags["ModelPixelScaleTag"].value
        nbr = []
        for tag, sid in (("pre", sp["id"]), ("post", so["id"])):
            n8, s12 = rd(tag, sid, "nir08").astype(float), rd(tag, sid, "swir22").astype(float)
            scl = rd(tag, sid, "scl")
            scl = np.repeat(np.repeat(scl, n8.shape[0] // scl.shape[0], 0), n8.shape[1] // scl.shape[1], 1) \
                if scl.shape != n8.shape else scl
            v = (n8 - s12) / np.maximum(n8 + s12, 1)
            v[~np.isin(scl, [4, 5, 6, 7])] = np.nan     # 식생·나지·물·미분류만 사용 (구름·그림자 제외)
            nbr.append(v)
        dnbr = nbr[0] - nbr[1]
        b = 25                                          # 20m × 25 = 500m 블록 평균
        h, w = (dnbr.shape[0] // b) * b, (dnbr.shape[1] // b) * b
        with np.errstate(invalid="ignore"):
            blk = np.nanmean((dnbr[:h, :w] > thr).astype(float).reshape(h // b, b, w // b, b)
                             + np.where(np.isnan(dnbr[:h, :w]), np.nan, 0).reshape(h // b, b, w // b, b),
                             axis=(1, 3))
        ci = np.floor((X - tie[3]) / (sc[0] * b)).astype(int)
        ri = np.floor((tie[4] - Y) / (sc[1] * b)).astype(int)
        ok = (ri >= 0) & (ri < blk.shape[0]) & (ci >= 0) & (ci < blk.shape[1]) & np.isnan(burn)
        burn[ok] = blk[ri[ok], ci[ok]]
    return burn
