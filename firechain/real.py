"""실데이터 로더: GK-2A 보정·좌표, 정적 컨텍스트(지형·토지피복), FIRMS 라벨."""
import csv
import glob
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import median_filter

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
IR_CH = ["sw038", "ir112", "ir123"]
C1, C2 = 1.191042e-5, 1.4387752          # Planck (mW m-2 sr-1 cm4, K cm)

# 의성 산불 (2025-03-22 11:25 KST = 02:25 UTC, 의성군 안평면 괴산리) — 평가 전용 영역
UISEONG_BOX = dict(lat=(36.0, 37.0), lon=(128.2, 129.8))
IGNITION_UTC = datetime(2025, 3, 22, 2, 25)


# ---------------- GK-2A ----------------
GK2A_DIR = RAW / "gk2a"          # 실시간 모드에서는 data/live/gk2a 로 바꿔 씀


def gk2a_path(t, ch):
    return GK2A_DIR / t.strftime("%Y%m%d") / f"gk2a_{ch}_{t:%Y%m%d%H%M}_korea.npz"


def load_bt(t, ch):
    """원시 카운트 → 복사휘도 → 유효온도 → 밝기온도(K). 없으면 None."""
    p = gk2a_path(t, ch)
    if not p.exists():
        return None
    z = np.load(p)
    a = json.loads(str(z["attrs"]))
    cnt = (z["counts"] & 0x3FFF).astype(np.float64)
    rad = a["DN_to_Radiance_Gain"] * cnt + a["DN_to_Radiance_Offset"]
    nu = 1e4 / float(a["channel_center_wavelength"])
    teff = C2 * nu / np.log1p(C1 * nu ** 3 / np.clip(rad, 1e-6, None))
    tb = a["Teff_to_Tbb_c0"] + a["Teff_to_Tbb_c1"] * teff + a["Teff_to_Tbb_c2"] * teff ** 2
    tb[(z["counts"] >> 14) >= 2] = np.nan        # 품질 플래그: 영역밖/오류
    return tb.astype(np.float32)


def grid_attrs():
    p = sorted((RAW / "gk2a").glob("*/gk2a_sw038_*.npz") or GK2A_DIR.glob("*/gk2a_sw038_*.npz"))[0]
    z = np.load(p)
    return json.loads(str(z["attrs"])), int(z["line0"]), int(z["col0"]), z["counts"].shape


def latlon_to_linecol(lat, lon, a):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    req, rpol, h = a["earth_equatorial_radius"], a["earth_polar_radius"], a["nominal_satellite_height"]
    c_lat = np.arctan((rpol ** 2 / req ** 2) * np.tan(lat))
    rl = rpol / np.sqrt(1 - ((req ** 2 - rpol ** 2) / req ** 2) * np.cos(c_lat) ** 2)
    r1 = h - rl * np.cos(c_lat) * np.cos(lon - a["sub_longitude"])
    r2 = -rl * np.cos(c_lat) * np.sin(lon - a["sub_longitude"])
    r3 = rl * np.sin(c_lat)
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    x, y = np.rad2deg(np.arctan(-r2 / r1)), np.rad2deg(np.arcsin(r3 / rn))
    return a["loff"] + y * a["lfac"] / 2 ** 16, a["coff"] + x * a["cfac"] / 2 ** 16


def linecol_to_latlon(line, col, a):
    x = np.deg2rad((col - a["coff"]) * 2 ** 16 / a["cfac"])
    y = np.deg2rad((line - a["loff"]) * 2 ** 16 / a["lfac"])
    req, rpol, h = a["earth_equatorial_radius"], a["earth_polar_radius"], a["nominal_satellite_height"]
    k = req ** 2 / rpol ** 2
    cx, cy = np.cos(x) * np.cos(y), np.cos(y) ** 2 + k * np.sin(y) ** 2
    sd = np.sqrt(np.clip((h * cx) ** 2 - cy * (h ** 2 - req ** 2), 0, None))
    sn = (h * cx - sd) / cy
    s1, s2, s3 = h - sn * cx, sn * np.sin(x) * np.cos(y), sn * np.sin(y)
    lon = np.rad2deg(np.arctan(s2 / s1) + a["sub_longitude"])
    lat = np.rad2deg(np.arctan(k * s3 / np.hypot(s1, s2)))
    return lat, lon


class Grid:
    """GK-2A 2km 한반도 크롭 격자 (적외 채널 공통)."""

    def __init__(self):
        self.a, self.l0, self.c0, self.shape = grid_attrs()
        L, C = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        self.lat, self.lon = linecol_to_latlon(L + self.l0, C + self.c0, self.a)

    def index(self, lat, lon):
        l, c = latlon_to_linecol(np.asarray(lat, float), np.asarray(lon, float), self.a)
        return np.round(l - self.l0).astype(int), np.round(c - self.c0).astype(int)

    def box_mask(self, box):
        return ((self.lat >= box["lat"][0]) & (self.lat <= box["lat"][1]) &
                (self.lon >= box["lon"][0]) & (self.lon <= box["lon"][1]))


def _accumulate(grid, files, level, fn, nclass=None):
    H, W = grid.shape
    acc = np.zeros((nclass or 1, H, W))
    cnt = np.zeros((H, W))
    for p in files:
        t = tifffile.TiffFile(p)
        tie = t.pages[0].tags["ModelTiepointTag"].value
        scale = t.pages[0].tags["ModelPixelScaleTag"].value
        arr = t.series[0].levels[level].asarray()
        f = t.series[0].shape[0] / arr.shape[0]
        lat = tie[4] - (np.arange(arr.shape[0]) + 0.5) * scale[1] * f
        lon = tie[3] + (np.arange(arr.shape[1]) + 0.5) * scale[0] * f
        LO, LA = np.meshgrid(lon, lat)
        li, ci = grid.index(LA.ravel(), LO.ravel())
        ok = (li >= 0) & (li < H) & (ci >= 0) & (ci < W)
        v = fn(arr.ravel()[ok])
        if nclass:
            np.add.at(acc, (v, li[ok], ci[ok]), 1)
        else:
            np.add.at(acc[0], (li[ok], ci[ok]), v)
        np.add.at(cnt, (li[ok], ci[ok]), 1)
    return acc / np.maximum(cnt, 1), cnt > 0


def static_layers(grid, cache=RAW.parent / "cache" / "static_gk2a.npz"):
    """토지피복(연료 4분류 비율) + 고도 + 경사 + 육지 마스크 → (7,H,W)."""
    cache = Path(cache)
    if cache.exists():
        return np.load(cache)["stat"]
    # ESA WorldCover → 0 비연소(건물·나지·물·습지·영구빙설), 1 초지·농경, 2 관목, 3 산림
    lut = np.zeros(256, int)
    lut[[30, 40, 100]] = 1
    lut[20] = 2
    lut[[10, 95]] = 3
    fuel, _ = _accumulate(grid, sorted(glob.glob(str(RAW / "worldcover" / "*.tif"))), 4, lambda v: lut[v], 4)
    elev, has = _accumulate(grid, sorted(glob.glob(str(RAW / "dem" / "*.tif"))), 2, lambda v: v)
    elev = elev[0]
    gy, gx = np.gradient(elev, 2000.0)
    slope = np.hypot(gy, gx)
    land = has & (fuel[0] < 0.9)
    stat = np.concatenate([fuel, (elev / 1000)[None], (slope * 10)[None], land[None]]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, stat=stat)
    return stat


# ---------------- 시간 ----------------
def cos_sza(t, lat, lon):
    doy = t.timetuple().tm_yday
    dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    hour = (t.hour + t.minute / 60 + lon / 15) % 24
    ha = np.deg2rad(15 * (hour - 12))
    la = np.deg2rad(lat)
    return (np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)).astype(np.float32)


def features(t, grid, prev=None):
    """하나의 시각 → 정규화 특징 (6,H,W): BT3.8, BT11.2, BT12.3, BTD, split-window, cos(SZA)."""
    bt = [load_bt(t, ch) for ch in IR_CH]
    if any(b is None for b in bt):
        return None
    b7, b14, b15 = bt
    btd = b7 - b14
    # 파생 특징: 주변(7x7 중앙값) 대비 3.8μm 이상치, BTD 이상치 — 서브픽셀 소형 화재 신호
    a7 = b7 - median_filter(np.nan_to_num(b7, nan=280), 7)
    ad = btd - median_filter(np.nan_to_num(btd, nan=0), 7)
    f = np.stack([(b7 - 290) / 20, (b14 - 280) / 20, (b15 - 279) / 20, (btd - 5) / 10,
                  (b14 - b15) / 2, cos_sza(t, grid.lat, grid.lon), a7 / 5, ad / 5])
    return np.nan_to_num(f, nan=0.0).astype(np.float32), b7, b14


# ---------------- FIRMS 라벨 ----------------
def firms_points(sources=("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP")):
    pts = []
    for s in sources:
        for p in glob.glob(str(RAW / "firms" / f"{s}_*.csv")):
            for r in csv.DictReader(open(p, encoding="utf-8")):
                if r.get("confidence", "n") == "l":
                    continue
                t = datetime.strptime(r["acq_date"] + r["acq_time"].zfill(4), "%Y-%m-%d%H%M")
                pts.append((t, float(r["latitude"]), float(r["longitude"]), s))
    return pts


def label_frames(grid, pts):
    """VIIRS 통과 시각을 가장 가까운 정시로 반올림 → {정시: 화재 픽셀 마스크}."""
    out = {}
    for t, la, lo, _ in pts:
        h = (t + timedelta(minutes=30)).replace(minute=0, second=0)
        li, ci = grid.index(la, lo)
        if 0 <= li < grid.shape[0] and 0 <= ci < grid.shape[1]:
            out.setdefault(h, np.zeros(grid.shape, bool))[li, ci] = True
    return out


def overpass_hours(pts):
    """VIIRS 위성이 실제로 지나간 정시 (화재 0개여도 관측이 있었던 시각을 추정하기 위해 전 기간 탐지점 사용)."""
    return sorted({(t + timedelta(minutes=30)).replace(minute=0, second=0) for t, *_ in pts})
