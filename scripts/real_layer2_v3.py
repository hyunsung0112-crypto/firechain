"""Layer 2 v3: v2(사계절·계절 입력) + 기상청 ASOS 실측 일자료 3채널.

추가 입력 (가장 가까운 ASOS 관측소, 예측 시점부터 24시간에 걸친 한국 날짜 기준):
  - 일 최대순간풍속 (maxInsWs, m/s) / 20
  - 일 최소상대습도 (minRhm, %) / 100
  - 일 강수량 합 (sumRn, mm) → log1p / 3
과거 사례에서는 '실측값을 예보로 가정'(완벽한 예보) — 실시간에서는 예보로 대체해야 함.
출력: outputs/real_layer2_v3_spreadnet.pt, outputs/real_layer2_v3_metrics.json
"""
import importlib.util
import json
import math
import shutil
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E          # noqa: E402
from firechain import notify as N          # noqa: E402
from firechain.spread import SpreadNet     # noqa: E402

spec = importlib.util.spec_from_file_location("V2", ROOT / "scripts" / "real_layer2_v2.py")
V2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V2)

STN = [s for s in json.loads((E.CACHE / "kma_stations.json").read_text(encoding="utf-8")) if s["type"] == "ASOS"]
DAILY = "https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
_mem = {}


def nearest_asos(lat, lon):
    return min(STN, key=lambda s: math.hypot((s["lat"] - lat) * 111, (s["lon"] - lon) * 111 * math.cos(math.radians(lat))))


def asos_daily(stn, d0, d1):
    """{YYYY-MM-DD: (최대순간풍속, 최소습도, 강수)} — 관측소·연도별 캐시."""
    out = {}
    for y in range(d0.year, d1.year + 1):
        key = (stn, y)
        if key not in _mem:
            c = E.CACHE / f"asos_daily_{stn}_{y}.json"
            if not c.exists():
                k = N.env()["DATA_GO_KR_KEY"]
                q = urllib.parse.urlencode(dict(serviceKey=k, pageNo=1, numOfRows=400, dataType="JSON", dataCd="ASOS",
                                                dateCd="DAY", startDt=f"{y}0101",
                                                endDt=min(f"{y}1231", (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")),
                                                stnIds=str(stn)))
                items = []
                for a in range(4):
                    try:
                        with urllib.request.urlopen(f"{DAILY}?{q}", timeout=60) as r:
                            res = json.loads(r.read().decode())["response"]
                        if res["header"]["resultCode"] == "00":
                            items = res["body"]["items"]["item"]
                        break
                    except Exception:
                        time.sleep(3 * (a + 1))
                f = lambda v: float(v) if v not in (None, "") else None
                c.write_text(json.dumps({it["tm"]: [f(it.get("maxInsWs")), f(it.get("minRhm")), f(it.get("sumRn"))]
                                         for it in items}), encoding="utf-8")
            _mem[key] = json.loads(c.read_text(encoding="utf-8"))
        out.update(_mem[key])
    return out


def asos_features(ev, t):
    """예측 시점 t(UTC)부터 24시간을 덮는 한국 날짜들의 최대 돌풍·최소습도·강수합."""
    s = nearest_asos(ev["lat"], ev["lon"])
    k0 = t + timedelta(hours=9)
    days = sorted({(k0 + timedelta(hours=h)).strftime("%Y-%m-%d") for h in (0, 12, 24)})
    d = asos_daily(s["id"], (k0 - timedelta(days=1)).date(), (k0 + timedelta(days=1)).date())
    vals = [d[x] for x in days if x in d]
    gust = max([v[0] for v in vals if v[0] is not None] or [8.0])
    rh = min([v[1] for v in vals if v[1] is not None] or [40.0])
    rn = sum(v[2] for v in vals if v[2] is not None)
    return gust, rh, rn


def channels(H, W, gust, rh, rn):
    return np.stack([np.full((H, W), gust / 20, np.float32), np.full((H, W), rh / 100, np.float32),
                     np.full((H, W), math.log1p(rn) / 3, np.float32)])


_orig_sample = V2.sample_v2
_orig_series = V2.L2.event_series


def event_series_v3(ev):
    es = _orig_series(ev)
    es["ev"] = ev
    return es


def sample_v3(es, t):
    s = _orig_sample(es, t)
    if s is None:
        return None
    H, W = s["hist"].shape[1:]
    try:
        g, rh, rn = asos_features(es["ev"], t)
    except Exception:
        g, rh, rn = 8.0, 40.0, 0.0
    s["stat"] = np.concatenate([s["stat"], channels(H, W, g, rh, rn)])
    s["asos"] = (g, rh, rn)
    return s


_orig_synth = V2.synth_v2


def synth_v3(rng, stage, n):
    out = _orig_synth(rng, stage, n)
    for s in out:                                         # 합성 세계: 바람 세기·습도와 맞춘 가상 관측값
        H, W = s["hist"].shape[1:]
        sp = float(np.hypot(*s["wind"])) * 10
        rh = float(s["stat"][5].mean()) * 100
        s["stat"] = np.concatenate([s["stat"], channels(H, W, sp * 1.8, rh * 0.8, 0.0)])
    return out


def main():
    v3dir = ROOT / "outputs" / "v3tmp"
    v3dir.mkdir(exist_ok=True)
    shutil.copy(ROOT / "outputs" / "real_layer2_spreadnet.pt", v3dir / "real_layer2_spreadnet.pt")
    V2.L2.event_series = event_series_v3
    V2.sample_v2 = sample_v3
    V2.synth_v2 = synth_v3
    V2.SpreadNet = lambda cstat=10: SpreadNet(cstat=13 if cstat == 10 else cstat)   # v1(cstat=8) 비교용은 그대로
    V2.OUT = v3dir
    V2.main()
    m = json.loads((v3dir / "real_layer2_v2_metrics.json").read_text(encoding="utf-8"))
    m["version"] = 3
    m["inputs_added"] = "ASOS 일 최대순간풍속·최소습도·강수 (가장 가까운 관측소, 실측=완벽 예보 가정)"
    v2m = json.loads((ROOT / "outputs" / "real_layer2_v2_metrics.json").read_text(encoding="utf-8"))
    m["compare_v2"] = dict(heldout_24h_v2=v2m["heldout_24h"]["v2"], uiseong_growth_f1_v2=v2m["uiseong_growth_f1"]["v2"])
    (ROOT / "outputs" / "real_layer2_v3_metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy(v3dir / "real_layer2_v2_spreadnet.pt", ROOT / "outputs" / "real_layer2_v3_spreadnet.pt")
    shutil.rmtree(v3dir, ignore_errors=True)
    print("v3 완료: 의성 F1", m["uiseong_growth_f1"]["v2"], "(v2:", v2m["uiseong_growth_f1"]["v2"], ")", flush=True)


if __name__ == "__main__":
    main()
