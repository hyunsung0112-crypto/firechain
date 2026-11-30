"""FireChain 실시간 모드: FIRMS 실시간 화재점 + 천리안 2A호 최신 영상 → 감지·확산 예측."""
import base64
import csv
import gzip
import importlib.util
import io
import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from . import events as E
from . import notify as N
from . import real as R
from .detect import FireDetector
from .notify import in_south_korea as in_kr
from .spread import SpreadNet

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "live"
NRT = ["VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT", "VIIRS_SNPP_NRT"]


def log(*a):
    print(*a, flush=True)


def pack(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a, np.uint8).tobytes(), 9)).decode()


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_key():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("FIRMS_MAP_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(".env 에 FIRMS_MAP_KEY 가 없습니다")


# ---------------- 1. FIRMS 실시간 ----------------
def firms_nrt(days=3):
    key, pts = load_key(), []
    for s in NRT:
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{s}/124.5,33.0,131.0,39.0/{days}"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                txt = r.read().decode()
        except urllib.error.URLError:
            continue
        for row in csv.DictReader(io.StringIO(txt)):
            if not row.get("acq_date") or row.get("confidence", "n") == "l":
                continue
            t = datetime.strptime(row["acq_date"] + row["acq_time"].zfill(4), "%Y-%m-%d%H%M")
            pts.append((t, float(row["latitude"]), float(row["longitude"]), s))
    return pts


def persistent():
    c = E.CACHE / "persistent_cells.json"
    if c.exists():
        return {tuple(x) for x in json.loads(c.read_text())}
    p = E.persistent_cells(R.firms_points())
    c.parent.mkdir(parents=True, exist_ok=True)
    c.write_text(json.dumps(sorted(p)))
    return p


# ---------------- 2. 천리안 2A호 조기 감지 ----------------
def gk2a_candidates(now, nrt_pts, persist, tau, replay=False):
    """최근 6시간 GK-2A로 ConvLSTM 감지 → FIRMS가 아직 못 잡은 새 화재 후보."""
    from concurrent.futures import ThreadPoolExecutor
    fg = _script("fetch_gk2a")
    R.GK2A_DIR = R.RAW / "gk2a" if replay else LIVE / "gk2a"
    now = now.replace(tzinfo=None, second=0, microsecond=0)
    get = (lambda t, ch: "ok" if R.gk2a_path(t, ch).exists() else "없음") if replay else \
          (lambda t, ch: fg.fetch_one(R.GK2A_DIR, t, ch)[2])
    last = now.replace(minute=now.minute // 10 * 10) - timedelta(minutes=20)
    for _ in range(9):                         # 최신 영상이 아직 안 올라왔으면 10분씩 거슬러 올라감
        if all(get(last, ch) in ("ok", "skip") for ch in R.IR_CH):
            break
        last -= timedelta(minutes=10)
    hours = [last.replace(minute=0) - timedelta(hours=k) for k in range(5, -1, -1)]
    if last.minute:
        hours = hours[1:] + [last]

    def avail(t):                              # 정시 영상이 빠진 경우 ±20분 이내 가장 가까운 영상으로 대체
        for dm in (0, 10, -10, 20, -20):
            tt = t + timedelta(minutes=dm)
            if tt <= last and all(get(tt, ch) in ("ok", "skip") for ch in R.IR_CH):
                return tt
        return None

    with ThreadPoolExecutor(6) as ex:
        hours = list(ex.map(avail, hours))
    if any(t is None for t in hours):
        log(f"    천리안 2A호 영상 부족 → 조기 감지 생략 ({sum(t is not None for t in hours)}/6 시각)")
        return [], None
    g = R.Grid()
    stat = R.static_layers(g)
    fr = [R.features(t, g)[0] for t in hours]
    det = FireDetector(cdyn=8, cstat=7, ch=16)
    v2 = ROOT / "outputs" / "real_layer1_v2_convlstm.pt"            # 사계절 재학습 모델 우선
    det.load_state_dict(torch.load(v2 if v2.exists() else ROOT / "outputs" / "real_layer1_convlstm.pt"))
    det.eval()
    with torch.no_grad():
        p = torch.sigmoid(det(torch.tensor(np.stack(fr))[None], torch.tensor(stat)[None]))[0].numpy()
    near = np.zeros(g.shape, bool)
    recent = [q for q in nrt_pts if (now - q[0]).total_seconds() < 24 * 3600]
    if recent:
        li, ci = g.index([q[1] for q in recent], [q[2] for q in recent])
        ok = (li >= 0) & (li < g.shape[0]) & (ci >= 0) & (ci < g.shape[1])
        near[li[ok], ci[ok]] = True
    from scipy.ndimage import binary_dilation
    near = binary_dilation(near, iterations=3)
    cand = []
    for y, x in np.argwhere((p > tau) & (stat[6] > 0) & ~near):
        la, lo = float(g.lat[y, x]), float(g.lon[y, x])
        if E.CELL_KEY((None, la, lo)) in persist:
            continue
        cand.append(dict(lat=round(la, 3), lon=round(lo, 3), p=round(float(p[y, x]), 3)))
    cand.sort(key=lambda c: -c["p"])
    return cand[:30], hours[-1]


# ---------------- 3. 확산 예측 ----------------
SEASONS = ["봄", "여름", "가을", "겨울"]


def season_of(t):
    return {3: 0, 4: 0, 5: 0, 6: 1, 7: 1, 8: 1, 9: 2, 10: 2, 11: 2}.get(t.month, 3)


def load_spread_model():
    """v1(봄 대형 산불) + v2(사계절·작은 불) + v3(v2 + 돌풍·최소습도·강수), 있는 것만.
    반환: (v1, m1, v2 or None, m2 or None, v3 or None, m3 or None)."""
    o = ROOT / "outputs"
    rd = lambda n: json.loads((o / n).read_text(encoding="utf-8"))
    v1 = SpreadNet(cstat=8)
    v1.load_state_dict(torch.load(o / "real_layer2_spreadnet.pt"))
    out = [v1.eval(), rd("real_layer2_metrics.json"), None, None, None, None]
    for i, (pt, mj, cs) in enumerate((("real_layer2_v2_spreadnet.pt", "real_layer2_v2_metrics.json", 10),
                                      ("real_layer2_v3_spreadnet.pt", "real_layer2_v3_metrics.json", 13))):
        if (o / pt).exists():
            m = SpreadNet(cstat=cs)
            m.load_state_dict(torch.load(o / pt))
            out[2 + 2 * i], out[3 + 2 * i] = m.eval(), rd(mj)
    return tuple(out)


_mods = {}
SMALL_KM2 = 5.0   # v3가 없을 때: 작은 불 v2, 큰 불 max(v1, v2)


def gust_rh_rain(ev, t, live):
    """v3 추가 입력: t부터 24시간을 덮는 한국 날짜들의 최대 돌풍(m/s)·최소 습도(%)·강수 합(mm).
    실시간 = Open-Meteo 예보, 과거 재현 = 기상청 ASOS 실측(학습과 같은 자료). 못 구하면 None."""
    if not live:
        try:
            if "v3" not in _mods:
                _mods["v3"] = _script("real_layer2_v3")
            return _mods["v3"].asos_features(ev, t)
        except Exception:
            return None
    c = E.CACHE / f"ev_weather_{ev['id']}_live.json"
    d = json.loads(c.read_text(encoding="utf-8"))["hourly"]
    if "wind_gusts_10m" not in d:
        return None
    k0 = t + timedelta(hours=9)
    days = {(k0 + timedelta(hours=h)).date() for h in (0, 12, 24)}
    sel = [i for i, x in enumerate(d["time"]) if (datetime.fromisoformat(x) + timedelta(hours=9)).date() in days]
    g = [d["wind_gusts_10m"][i] for i in sel if d["wind_gusts_10m"][i] is not None]
    rh = [d["relative_humidity_2m"][i] for i in sel if d["relative_humidity_2m"][i] is not None]
    rn = [d["precipitation"][i] for i in sel if d["precipitation"][i] is not None]
    if not g or not rh:
        return None
    return max(g) / 3.6, min(rh), sum(rn)


def live_sample(es, t, season_ch=False):
    times, Fp = es["times"], es["F"]
    hist = np.stack([E.footprint_at(times, Fp, t - timedelta(hours=o)) for o in (24, 12, 6, 0)])
    rh, u, v = E.weather_window(es["w"], t, 24)
    H, W = hist.shape[1:]
    wy, wx = -v / 10, u / 10
    stat = np.concatenate([es["st"], np.full((1, H, W), rh), np.full((1, H, W), wy),
                           np.full((1, H, W), wx)]).astype(np.float32)
    if season_ch:
        import math
        a = 2 * math.pi * (t.timetuple().tm_yday - 1) / 365.25
        stat = np.concatenate([stat, np.full((1, H, W), math.sin(a), np.float32), np.full((1, H, W), math.cos(a), np.float32)])
    return hist.astype(np.float32), stat, (wy * 10, wx * 10), rh


def overview(persist):
    """한반도 육지 윤곽 (0.025° 경위도 격자) — 개요 지도 배경."""
    c = E.CACHE / "overview_land.npy"
    if c.exists():
        return np.load(c)
    R.GK2A_DIR = R.RAW / "gk2a"
    g = R.Grid()
    land = R.static_layers(g)[6] > 0
    la = 39.0 - (np.arange(240) + 0.5) * 0.025
    lo = 124.5 + (np.arange(260) + 0.5) * 0.025
    LO, LA = np.meshgrid(lo, la)
    li, ci = g.index(LA.ravel(), LO.ravel())
    li, ci = np.clip(li, 0, g.shape[0] - 1), np.clip(ci, 0, g.shape[1] - 1)
    m = land[li, ci].reshape(240, 260)
    np.save(c, m)
    return m


def run(with_gk2a=True, days=3, replay=None, notify_replay=False):
    """replay: 과거 시각(UTC)을 '지금'으로 보고 보관 자료로 실시간 모드를 재현 (시험·발표용)."""
    now = replay.replace(tzinfo=timezone.utc) if replay else datetime.now(timezone.utc)
    m1 = json.loads((ROOT / "outputs" / "real_layer1_metrics.json").read_text(encoding="utf-8"))
    v1m, m2, v2m, m2b, v3m, m3 = load_spread_model()
    ver = 3 if v3m is not None else 2 if v2m is not None else 1
    if ver == 3:                                   # 화면 등각 경계도 v3 보정값 사용
        m2 = dict(m2, conformal_thresholds=m3["conformal_thresholds"])
    season = SEASONS[season_of(now)]
    thr = m2["conformal_thresholds"]
    persist = persistent()
    if replay:
        log(f"[1] 재현 모드: {replay:%Y-%m-%d %H:%M} UTC 기준 보관 FIRMS 화재점 (이전 {days}일)")
        pts = [p for p in R.firms_points() if replay - timedelta(days=days) <= p[0] <= replay]
    else:
        log(f"[1] NASA FIRMS 실시간 화재점 (최근 {days}일)")
        pts = firms_nrt(days)
    filt = [p for p in pts if E.CELL_KEY(p) not in persist]
    log(f"    {len(pts)}개 중 상시 열원 제외 {len(filt)}개")
    evs = E.detect_events(pts, min_pts=3, min_obs=1, persist=persist)
    evs = [e for e in evs if (now.replace(tzinfo=None) - e["t1"]).total_seconds() < 36 * 3600]
    log(f"    진행 중 산불 후보 {len(evs)}건 (최근 36시간 내 탐지)")

    cand, gk_t = [], None
    if with_gk2a:
        log("[2] 천리안 2A호 최근 6시간 → ConvLSTM 조기 감지")
        try:
            v2m_ = ROOT / "outputs" / "real_layer1_v2_metrics.json"
            tau1 = json.loads(v2m_.read_text(encoding="utf-8"))["tau"] if (ROOT / "outputs" / "real_layer1_v2_convlstm.pt").exists() else m1["tau"]
            cand, gk_t = gk2a_candidates(now, pts, persist, tau1, replay=bool(replay))
            log(f"    FIRMS 미탐지 새 화재 후보 {len(cand)}개")
        except Exception as e:                       # 네트워크 등 실패해도 예측은 계속
            log(f"    조기 감지 실패: {e}")

    warn, risk, strikes = None, None, []
    now_kst = now.replace(tzinfo=None) + timedelta(hours=9)
    if not replay:
        try:
            from . import kma
            strikes = kma.lightning_update(now_kst)
            log(f"    낙뢰(기상청): 최근 48시간 {len(strikes)}회 누적")
            for c in cand:                         # 조기감지 후보 6km 안 3시간 내 지면 낙뢰 = 낙뢰 발화 가능성
                c["ltg3h"] = kma.strikes_near(strikes, c["lat"], c["lon"], now_kst, km=6, hours=3)
        except Exception as ex:
            log(f"    낙뢰 조회 실패: {ex}")
        try:
            from . import kma
            warn = kma.current_warnings()
            risk = kma.forest_risk()
            log(f"    산불위험예보: 시군구 {len(risk or {})}곳")
            if warn:
                log("    기상특보: " + (", ".join(k for k in warn if k != "time") or "건조·강풍 특보 없음"))
        except Exception as ex:
            log(f"    기상특보 조회 실패: {ex}")
    log("[3] 확산 예측 (기상 예보 사용)")
    log("    확산 모델 " + {3: "v3 (예보 돌풍·습도·강수 입력, 못 받으면 v2/v1 방식)",
                        2: "작은 불 v2 / 큰 불 max(v1, v2)", 1: "v1"}[ver])
    out_ev = []
    for ev in evs[:12]:
        g = E.EvGrid(ev["bbox"])
        times, Fp = E.footprints(ev, g)
        try:                                   # 한 산불에서 실패해도 나머지는 계속 처리
            es = dict(times=times, F=Fp, st=E.static_inputs(g, ev["id"]), w=E.weather(ev, live=not replay))
        except Exception as ex:
            log(f"    {ev['id']}: 입력 자료 준비 실패 → 건너뜀 ({ex})")
            continue
        t = times[-1]
        hist, stat, wind, rh = live_sample(es, t, season_ch=True)
        small = float((hist[-1] > 0.5).sum()) * 0.25 < SMALL_KM2
        with torch.no_grad():
            run_m = lambda m, st: torch.sigmoid(m(torch.tensor(hist)[None], torch.tensor(st)[None]))[0].numpy()
            p1 = run_m(v1m, stat[:8])
            x3 = gust_rh_rain(ev, t, live=not replay) if v3m is not None else None
            if x3 is not None:
                H_, W_ = stat.shape[1:]
                extra = np.stack([np.full((H_, W_), x3[0] / 20), np.full((H_, W_), x3[1] / 100),
                                  np.full((H_, W_), np.log1p(x3[2]) / 3)]).astype(np.float32)
                p, used = run_m(v3m, np.concatenate([stat, extra])), "v3"
            elif v2m is None:
                p, used = p1, "v1"
            else:
                p2 = run_m(v2m, stat)
                p, used = (p2, "v2") if small else (np.maximum(p1, p2), "max(v1,v2)")
        a24 = float(((hist[-1] > 0.5) | (p[m2["horizons_h"].index(24)] >= 0.5)).sum()) * 0.25
        wl, place, rk = [], None, None
        if warn:
            try:
                from . import kma
                wl, place = kma.warnings_for(ev["lat"], ev["lon"], warn)
                rk = kma.risk_for(place, risk)
            except Exception:
                pass
        ltg = kma.strikes_near(strikes, ev["lat"], ev["lon"], now_kst) if strikes else 0
        lvl = min(3, N.level(a24) + (1 if any(w.endswith("경보") for w in wl) else 0))   # 건조·강풍 '경보' 지역이면 한 단계 상향
        plan = None
        if lvl >= 1 and in_kr(ev["lat"], ev["lon"]):          # 주의 이상: 위험 마을·출동·방화선 (실패해도 계속)
            try:
                from . import dispatch_real
                plan = dispatch_real.plan(ev["id"], g, p, hist[-1] > 0.5, thr["0.9"], m2["horizons_h"], max_villages=8)
            except Exception as ex:
                log(f"    {ev['id']}: 대응 계획 실패 ({ex})")
        out_ev.append(dict(id=ev["id"], a24=round(a24, 2), level=lvl, warnings=wl, place=place, risk=rk, model=used, lightning24=ltg, plan=plan, lat=round(ev["lat"], 3), lon=round(ev["lon"], 3), n=ev["n"],
                           first=ev["t0"].strftime("%Y-%m-%dT%H:%M"), last=t.strftime("%Y-%m-%dT%H:%M"),
                           H=g.H, W=g.W, lat0=float(g.lat[0]), lat1=float(g.lat[-1]),
                           lon0=float(g.lon[0]), lon1=float(g.lon[-1]),
                           forest=pack(np.clip(es["st"][3] * 255, 0, 255)),
                           nonburn=pack(np.clip(es["st"][0] * 255, 0, 255)),
                           cur=pack(hist[-1] > 0.5), prob=pack(np.clip(p * 255, 0, 255)),
                           area=round(float((hist[-1] > 0.5).sum()) * 0.25, 2),
                           wind=[round(float(x), 2) for x in wind], rh=round(rh, 2),
                           pts=[[round(q[1], 4), round(q[2], 4), q[0].strftime("%Y-%m-%dT%H:%M")] for q in ev["pts"]]))
        log(f"    {ev['id']}: 화재점 {ev['n']}개, 관측 면적 {out_ev[-1]['area']}km², 모델 {used}"
            + (f" (돌풍 {x3[0]:.1f}m/s·최소습도 {x3[1]:.0f}%·강수 {x3[2]:.1f}mm)" if x3 else ""))

    data = dict(now=now.strftime("%Y-%m-%dT%H:%M"), replay=bool(replay), gk2a_time=gk_t.strftime("%Y-%m-%dT%H:%M") if gk_t else None,
                horizons=m2["horizons_h"], thr=thr, kma_warn=warn, model_version=ver, season=season, events=out_ev, candidates=cand,
                hotspots=[[round(p[1], 3), round(p[2], 3), int(E.CELL_KEY(p) in persist)] for p in pts],
                land=pack(overview(persist)), with_gk2a=with_gk2a,
                metrics=dict(l1_f1=m1["uiseong_pixel"]["convlstm"]["f1"][0], l2_f1=m2["growth_f1"]["firechain"]))
    tpl = (ROOT / "live" / "template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out = ROOT / "live" / "FireChain_live.html"
    out.write_text(html, encoding="utf-8")
    log(f"[4] 화면 생성 → {out}")
    try:
        n = N.process(out_ev, replay=bool(replay), force=notify_replay)
        has = bool(N.env().get("TELEGRAM_CHAT_ID"))
        log((f"[5] 텔레그램 알림 메시지 1건 전송 (산불 {n}건)" if n else "[5] 새로 알릴 산불 없음")
            if has else "[5] 텔레그램 미설정 (scripts/telegram_setup.py)")
    except Exception as e:
        log(f"[5] 텔레그램 알림 실패: {e}")
    return out
