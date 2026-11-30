"""Layer 3 실데이터: 확산 예측 → 위험 마을·대피 우선순위, 소방서 출동(실제 도로 주행시간), 방화선 후보(도로·임도).

자료 (모두 공개, 키 불필요)
  - 마을·소방서·도로·임도: OpenStreetMap (Overpass API) — 사건 영역별 캐시
  - 주행 시간: OSRM 공개 경로 서버 (실제 도로망, 교통 상황은 반영 안 됨)
판단 기준
  - 화재 도달 시각: 보수적 = 90% 등각 경계가 처음 덮는 예측 시각, 점 추정 = 확률 ≥0.5가 처음 덮는 시각
  - 대피 우선순위: 보수적 도달 시각이 빠른 마을부터
  - 출동: 각 위험 마을에 '도달 전에 도착 가능한' 가장 빠른 소방서 (도착 여유 = 도달 시각 − 주행 시간)
  - 방화선 후보: 도로·임도 칸 중 아직 불이 안 닿았고(12h 점 추정 밖) 48h 경계 안, 불→위험 마을 방향에 있는 곳
    (실제 진화 효과 기록이 없어 효과를 점수화하지 않음 — 데모의 XGBoost 효과 모델은 합성 자료 전용)
"""
import json
import math
import time
import urllib.parse
import urllib.request

import numpy as np

from . import events as E

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
OSRM = "https://router.project-osrm.org/table/v1/driving/"
UA = {"User-Agent": "FireChain-research/0.1 (student wildfire study)"}
ROAD_TYPES = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|track"


def _overpass(q):
    last = None
    for k in range(3):                       # 실시간 1시간 주기를 막지 않도록 짧게 (실패 시 다음 회차에 다시)
        ep = OVERPASS[k % len(OVERPASS)]
        try:
            req = urllib.request.Request(ep, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())["elements"]
        except Exception as e:
            last = e
            time.sleep(5)
    raise RuntimeError(f"Overpass 실패: {last}")


def osm_layers(key, s, n, w, e, pad=0.25):
    """사건 영역(남 s, 북 n, 서 w, 동 e) → 마을(영역 안), 소방서(영역 + 약 25km), 도로·임도 선분. 캐시."""
    c = E.CACHE / f"osm_{key}.json"
    if c.exists():
        return json.loads(c.read_text(encoding="utf-8"))
    bb = f"{s},{w},{n},{e}"
    bp = f"{s - pad},{w - pad},{n + pad},{e + pad}"
    el = _overpass(f'[out:json][timeout:80];(node["place"~"^(city|town|village|hamlet|suburb|quarter|neighbourhood)$"]({bb});'
                   f'nwr["amenity"="fire_station"]({bp}););out center;')
    places, stations = [], []
    for x in el:
        t = x.get("tags", {})
        la, lo = (x["lat"], x["lon"]) if "lat" in x else (x["center"]["lat"], x["center"]["lon"])
        name = t.get("name:ko") or t.get("name")
        if not name:
            continue
        if t.get("amenity") == "fire_station":
            stations.append(dict(name=name, lat=la, lon=lo))
        else:
            places.append(dict(name=name, lat=la, lon=lo, kind=t["place"]))
    roads = []
    for x in _overpass(f'[out:json][timeout:80];way["highway"~"^({ROAD_TYPES})$"]({bb});out geom;'):
        if "geometry" in x:
            roads.append([x["tags"].get("highway"), [[p["lat"], p["lon"]] for p in x["geometry"]]])
    out = dict(places=places, stations=stations, roads=roads)
    c.parent.mkdir(parents=True, exist_ok=True)
    c.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def road_mask(g, roads, kinds=None):
    """도로 선분 → 격자 칸 (선분을 칸 크기 절반 간격으로 샘플)."""
    m = np.zeros((g.H, g.W), bool)
    for kind, pts in roads:
        if kinds and kind not in kinds:
            continue
        for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
            n = max(2, int(math.hypot((c - a) / E.RES_LAT, (d - b) / E.RES_LON) * 2) + 1)
            i, j = g.index(np.linspace(a, c, n), np.linspace(b, d, n))
            ok = g.inside(i, j)
            m[i[ok], j[ok]] = True
    return m


def drive_minutes(srcs, dsts):
    """OSRM 표: srcs × dsts 주행 시간(분). 실패 시 직선거리×1.4 / 40km/h 로 대체 (표시에 '추정')."""
    pts = srcs + dsts
    coords = ";".join(f"{p['lon']:.5f},{p['lat']:.5f}" for p in pts)
    q = (f"{OSRM}{coords}?sources={';'.join(map(str, range(len(srcs))))}"
         f"&destinations={';'.join(map(str, range(len(srcs), len(pts))))}")
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=60) as r:
                d = json.loads(r.read().decode())
            if d.get("code") == "Ok":
                return np.array([[np.nan if v is None else v / 60 for v in row] for row in d["durations"]]), "도로"
        except Exception:
            time.sleep(3 * (k + 1))
    km = np.array([[_km(a, b) for b in dsts] for a in srcs])
    return km * 1.4 / 40 * 60, "추정"


def _km(a, b):
    return math.hypot((a["lat"] - b["lat"]) * 111.0, (a["lon"] - b["lon"]) * 111.0 * math.cos(math.radians(a["lat"])))


def arrival_hours(p, cur, thr90, horizons):
    """칸별 도달 시각(h): 보수적(90% 등각 경계)·점 추정(p≥0.5). 도달 안 하면 inf, 이미 탐 = 0."""
    cons = np.full(cur.shape, np.inf)
    pt = np.full(cur.shape, np.inf)
    for i in reversed(range(len(horizons))):
        cons[p[i] >= thr90[i]] = horizons[i]
        pt[p[i] >= 0.5] = horizons[i]
    cons[cur] = 0
    pt[cur] = 0
    return cons, pt


def plan(key, g, p, cur, thr90, horizons, max_villages=12, n_stations=8, n_lines=5):
    """한 산불의 대응 계획 dict. p: (len(horizons),H,W) 확률, cur: 현재 연소 칸."""
    osm = osm_layers(key, float(g.lat[-1]), float(g.lat[0]), float(g.lon[0]), float(g.lon[-1]))
    cons, pt = arrival_hours(p, cur, thr90, horizons)
    if not cur.any():
        return None
    cy, cx = np.argwhere(cur).mean(0)
    center = dict(lat=float(g.lat[int(round(cy))]), lon=float(g.lon[int(round(cx))]))
    vill, burning, possible = [], [], 0
    seen = set()
    for pl in osm["places"]:
        i, j = g.index(pl["lat"], pl["lon"])
        if not g.inside(i, j) or pl["name"] in seen:
            continue
        seen.add(pl["name"])
        i0, i1, j0, j1 = max(0, i - 1), min(g.H, i + 2), max(0, j - 1), min(g.W, j + 2)   # 마을 주변 1칸(≈500m)
        hc, hp = float(cons[i0:i1, j0:j1].min()), float(pt[i0:i1, j0:j1].min())
        if hp == 0:
            burning.append(pl["name"])
        elif np.isfinite(hp):        # 점 추정으로 48h 안에 닿을 마을 (의성 평가: 도달 전 경보 선행 중앙값 36h)
            k = horizons.index(int(hp))
            vill.append(dict(name=pl["name"], kind=pl["kind"], lat=round(pl["lat"], 4), lon=round(pl["lon"], 4),
                             arrive_h=hp, arrive_from_h=0 if k == 0 else horizons[k - 1], burning=False))
        elif np.isfinite(hc):        # 90% 경계 안 (넓어서 경보엔 안 씀 — 정밀도 10%)
            possible += 1
    vill.sort(key=lambda v: v["arrive_h"])
    vill = vill[:max_villages]

    st = sorted(osm["stations"], key=lambda s: _km(s, center))[:n_stations]
    disp, src = [], None
    if st:
        mins, src = drive_minutes(st, [center] + vill)
        to_fire = mins[:, 0]
        for k, v in enumerate(vill):
            col = mins[:, k + 1]
            if np.all(np.isnan(col)):
                continue
            b = int(np.nanargmin(col))
            v["station"], v["drive_min"] = st[b]["name"], round(float(col[b]))
            v["margin_min"] = round(v["arrive_from_h"] * 60 - col[b])   # 최악(도달 구간 시작) 기준, 음수 = 즉시 출동
        order = np.argsort(np.where(np.isnan(to_fire), 1e9, to_fire))
        disp = [dict(name=st[i]["name"], lat=st[i]["lat"], lon=st[i]["lon"], to_fire_min=round(float(to_fire[i])))
                for i in order if np.isfinite(to_fire[i])]

    lines = []
    roads = road_mask(g, osm["roads"])
    h48 = horizons.index(48) if 48 in horizons else -1
    zone = roads & ~cur & (pt > 12) & (p[h48] >= thr90[h48])
    if zone.any() and vill:
        tgt = vill
        ti, tj = g.index([v["lat"] for v in tgt], [v["lon"] for v in tgt])
        ys, xs = np.nonzero(zone)
        # 불 중심→마을 선분과 가까울수록(가로막는 위치) 높은 점수
        best = np.full(len(ys), np.inf)
        for a, b in zip(ti, tj):
            seg = np.array([a - cy, b - cx], float)
            L = max(np.hypot(*seg), 1e-6)
            tproj = np.clip(((ys - cy) * seg[0] + (xs - cx) * seg[1]) / L ** 2, 0, 1)
            d = np.hypot(ys - (cy + tproj * seg[0]), xs - (cx + tproj * seg[1]))
            best = np.minimum(best, d)
        order = np.argsort(best)
        chosen = []
        for k in order:
            if best[k] > 6:                      # 3km 이상 벗어나면 제외
                break
            if all(math.hypot(ys[k] - a, xs[k] - b) > 4 for a, b in chosen):     # 2km 간격
                chosen.append((ys[k], xs[k]))
            if len(chosen) >= n_lines:
                break
        for a, b in chosen:
            lines.append(dict(lat=round(float(g.lat[a]), 4), lon=round(float(g.lon[b]), 4),
                              arrive_pt_h=None if not np.isfinite(pt[a, b]) else float(pt[a, b]),
                              arrive_cons_h=float(cons[a, b])))
    return dict(center=center, villages=vill, burning_villages=burning[:30], n_burning=len(burning),
                n_possible_90=possible, stations=disp[:5], firelines=lines, drive_source=src,
                n_places=len(osm["places"]), n_station_db=len(osm["stations"]))
