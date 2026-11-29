"""기상청 기상특보(공공데이터포털) — 현재 발효 중인 건조·강풍 특보를 산불 위치와 대조.

과거 특보는 API가 최근 6일까지만 제공해서 실시간 모드에서만 사용.
"""
import json
import re
import time
import urllib.parse
import urllib.request

from . import notify as N
from .events import CACHE

WRN = "https://apis.data.go.kr/1360000/WthrWrnInfoService/getPwnStatus"


def current_warnings():
    """{'건조주의보': '…지역 목록 문자열…', '건조경보': …, '강풍주의보': …, '강풍경보': …, 'time': 'YYYYMMDDHHMM'}"""
    key = N.env().get("DATA_GO_KR_KEY")
    if not key:
        return None
    q = urllib.parse.urlencode(dict(serviceKey=key, pageNo=1, numOfRows=10, dataType="JSON"))
    with urllib.request.urlopen(f"{WRN}?{q}", timeout=60) as r:
        d = json.loads(r.read().decode())
    items = d["response"]["body"]["items"]["item"]
    it = items[0] if isinstance(items, list) else items
    text = it.get("t6", "") or ""
    out = {"time": it.get("tmEf") or it.get("tmFc")}
    for m in re.finditer(r"o\s*((건조|강풍)(주의보|경보))\s*:\s*(.*?)(?=\r?\n\s*o\s|\Z)", text, re.S):
        out[m.group(1)] = re.sub(r"\s+", " ", m.group(4)).strip()
    return out


def place_names(lat, lon):
    """좌표 → (시도, 시군) 이름 (OpenStreetMap Nominatim 역지오코딩, 캐시)."""
    c = CACHE / "reverse_geocode.json"
    cache = json.loads(c.read_text(encoding="utf-8")) if c.exists() else {}
    k = f"{lat:.2f},{lon:.2f}"
    if k not in cache:
        url = "https://nominatim.openstreetmap.org/reverse?" + urllib.parse.urlencode(
            dict(lat=lat, lon=lon, format="json", zoom=10, **{"accept-language": "ko"}))
        req = urllib.request.Request(url, headers={"User-Agent": "FireChain-research/0.1 (student wildfire study)"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                a = json.loads(r.read()).get("address", {})
            cache[k] = [a.get("province") or a.get("state") or a.get("city", ""),
                        a.get("county") or a.get("city") or a.get("town") or a.get("borough", "")]
        except Exception:
            return None
        time.sleep(1.1)
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache[k]


def warnings_for(lat, lon, warn):
    """산불 위치의 시군 이름(‘시/군’ 뗀 형태)이 특보 지역 문자열에 있으면 그 특보 이름 목록."""
    if not warn:
        return [], None
    pn = place_names(lat, lon)
    if not pn or not pn[1]:
        return [], None
    stem = re.sub(r"(특별시|광역시|특별자치시|시|군|구)$", "", pn[1].split()[0])
    hits = [k for k in ("건조경보", "강풍경보", "건조주의보", "강풍주의보") if k in warn and stem and stem in warn[k]]
    return hits, " ".join(x for x in pn if x)


# ---------------- 산림청 산불위험예보 (시군구별 산불위험지수) ----------------
RISK = "https://apis.data.go.kr/1400377/forestPointV2/forestPointListSigunguSearchV2"


def risk_grade(v):
    """산불위험지수 등급 (산림청 기준 근사: 낮음 ~50, 보통 51~65, 높음 66~85, 매우높음 86~)."""
    return "매우높음" if v >= 86 else "높음" if v >= 66 else "보통" if v >= 51 else "낮음"


def forest_risk():
    """{(시도, 시군구): dict(mean, max, date)} — 오늘 분석값."""
    key = N.env().get("DATA_GO_KR_KEY")
    if not key:
        return None
    out = {}
    for page in range(1, 4):
        q = urllib.parse.urlencode(dict(serviceKey=key, pageNo=page, numOfRows=200, _type="json"))
        with urllib.request.urlopen(f"{RISK}?{q}", timeout=60) as r:
            items = json.loads(r.read().decode())["response"]["body"]["items"]
        items = (items or {}).get("item", [])
        items = items if isinstance(items, list) else [items]
        for it in items:
            out[(it.get("doname", ""), it.get("sigun", ""))] = dict(mean=it.get("meanavg"), max=it.get("maxi"),
                                                                     date=it.get("analdate"))
        if len(items) < 200:
            break
    return out


def risk_for(place, risk):
    """역지오코딩 지명('경상북도 경주시') → 그 시군구 산불위험지수."""
    if not place or not risk:
        return None
    sigun = place.split()[-1]
    prov = place.split()[0][:2] if len(place.split()) > 1 else ""
    stem = re.sub(r"(시|군|구)$", "", sigun)
    cands = [((do, sg), v) for (do, sg), v in risk.items() if sg and (sg == sigun or sg.startswith(stem))]
    same = [c for c in cands if prov and c[0][0].startswith(prov)]       # 같은 시도 우선 (예: 강원 고성 vs 경남 고성)
    for (do, sg), v in (same or cands)[:1]:
        return dict(v, sigun=f"{do} {sg}".strip(), grade=risk_grade(v["max"] or 0))
    return None


# ---------------- 기상청 낙뢰관측 (최근 자료만 제공 → 매 실행마다 누적 저장) ----------------
LGT = "https://apis.data.go.kr/1360000/LgtInfoService/getLgt"


def lightning_update(now_kst, keep_h=48, max_back_h=24):
    """5분 단위로 지난 실행 이후 낙뢰를 받아 data/live/lightning.json 에 누적. 반환: [(시각KST, 위도, 경도, 강도, 종류)]."""
    from datetime import datetime, timedelta
    key = N.env().get("DATA_GO_KR_KEY")
    store = N.ROOT / "data" / "live" / "lightning.json"
    d = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {"last": None, "strikes": []}
    end = now_kst.replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % 5 + 5)
    start = max(datetime.fromisoformat(d["last"]) if d["last"] else end - timedelta(hours=max_back_h),
                end - timedelta(hours=max_back_h))
    t = start + timedelta(minutes=5)
    seen = {s[5] for s in d["strikes"] if len(s) > 5}
    while key and t <= end:
        for lt in ("1", "2"):                         # 1 대지방전(지면 낙뢰), 2 구름방전
            q = urllib.parse.urlencode(dict(serviceKey=key, pageNo=1, numOfRows=1000, dataType="JSON",
                                            lgtType=lt, dateTime=t.strftime("%Y%m%d%H%M")))
            try:
                with urllib.request.urlopen(f"{LGT}?{q}", timeout=30) as r:
                    res = json.loads(r.read().decode())["response"]
            except Exception:
                continue
            if res["header"]["resultCode"] != "00":
                continue
            items = res["body"]["items"]["item"]
            for it in items if isinstance(items, list) else [items]:
                sid = it.get("strokesId")
                if sid in seen:
                    continue
                seen.add(sid)
                tm = datetime.strptime(it["dateTime"][:14], "%Y%m%d%H%M%S")
                d["strikes"].append([tm.isoformat(), float(it["wgs84Lat"]), float(it["wgs84Lon"]),
                                     float(it.get("intensity") or 0), int(lt), sid])
        t += timedelta(minutes=5)
    d["last"] = end.isoformat()
    cut = (end - timedelta(hours=keep_h)).isoformat()
    d["strikes"] = [s for s in d["strikes"] if s[0] >= cut]
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(d), encoding="utf-8")
    return d["strikes"]


def strikes_near(strikes, lat, lon, now_kst, km=10.0, hours=24, ground_only=True):
    import math
    from datetime import timedelta
    cut = (now_kst - timedelta(hours=hours)).isoformat()
    n = 0
    for tm, la, lo, _, typ, *_ in strikes:
        if tm < cut or (ground_only and typ != 1):
            continue
        if math.hypot((la - lat) * 111, (lo - lon) * 111 * math.cos(math.radians(lat))) <= km:
            n += 1
    return n
