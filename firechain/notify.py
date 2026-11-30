"""텔레그램 봇 알림: 확인된 산불 중 '주의' 이상(24시간 예측 면적 ≥ 5km²)만, 새 산불·등급 상승 시 1회."""
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "data" / "live" / "notified.json"
LEVELS = ["관심", "주의", "경계", "심각"]


# 군사분계선(MDL) 근사 꺾은선 (경도, 위도) — 서쪽 한강 하구 → 판문점 → 철원 → 화천·양구 → 동해안 고성
_MDL = [(126.10, 37.70), (126.55, 37.76), (126.68, 37.95), (126.95, 38.02), (127.20, 38.27), (127.60, 38.30),
        (128.00, 38.32), (128.30, 38.55), (128.40, 38.62)]


def in_south_korea(lat, lon):
    """대략적인 남한 판정 (경보 대상 지역). 북한·일본(쓰시마·규슈) 제외, 백령도·울릉도 포함. 경계 부근 수 km 오차 가능."""
    if 37.6 <= lat <= 38.05 and 124.55 <= lon <= 124.95:      # 백령·대청·소청도
        return True
    if 37.4 <= lat <= 37.6 and 130.75 <= lon <= 131.0:        # 울릉도
        return True
    if lon > 129.6 or lon < 124.9:                            # 일본 / 서해 먼바다
        return False
    if lat < 34.8 and lon > 129.0:                            # 쓰시마
        return False
    if lon < _MDL[0][0]:
        return lat < 37.6
    for (x0, y0), (x1, y1) in zip(_MDL, _MDL[1:]):
        if x0 <= lon <= x1:
            return lat < y0 + (y1 - y0) * (lon - x0) / (x1 - x0)
    return lat < _MDL[-1][1]


def level(a24):
    return 3 if a24 >= 100 else 2 if a24 >= 30 else 1 if a24 >= 5 else 0


def env():
    out = {}
    p = ROOT / ".env"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def api(token, method, **params):
    """네트워크가 가끔 연결을 끊어서 최대 5번 재시도."""
    import time
    data = urllib.parse.urlencode(params).encode()
    for k in range(5):
        try:
            with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/{method}", data=data, timeout=30) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if k == 4:
                raise
            time.sleep(2 + 3 * k)


def send(text):
    e = env()
    tok, chat = e.get("TELEGRAM_BOT_TOKEN"), e.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return False
    api(tok, "sendMessage", chat_id=chat, text=text, disable_web_page_preview="true")
    return True


def kst(t):
    return (datetime.fromisoformat(t) + timedelta(hours=9)).strftime("%m-%d %H:%M")


def event_block(ev):
    wy, wx = ev["wind"]
    return "\n".join([
        f"■ [{LEVELS[ev['level']]}] {ev.get('place') or ''} {ev['lat']:.3f}N {ev['lon']:.3f}E".replace("  ", " "),
        f"https://maps.google.com/?q={ev['lat']:.4f},{ev['lon']:.4f}",
        f"현재 {ev['area']:.1f}km² → 24시간 뒤 예측 {ev['a24']:.1f}km²",
        f"최근 위성 관측 {kst(ev['last'])} KST · 바람 {(wy ** 2 + wx ** 2) ** 0.5:.1f}m/s · 습도 {round(ev['rh'] * 100)}%",
    ] + ([f"⚠ 기상특보 발효 중: {', '.join(ev['warnings'])}"] if ev.get("warnings") else [])
      + ([f"산불위험지수(산림청) 최고 {ev['risk']['max']} · {ev['risk']['grade']}"] if ev.get("risk") else [])
      + ([f"⚡ 최근 24시간 반경 10km 지면 낙뢰 {ev['lightning24']}회"] if ev.get("lightning24") else [])
      + plan_lines(ev.get("plan")))


def plan_lines(P):
    if not P:
        return []
    out = []
    if P.get("n_burning"):
        out.append(f"🏠 이미 화선 안 마을 {P['n_burning']}곳: {', '.join(P['burning_villages'][:5])}")
    if P.get("villages"):
        out.append("🏠 48시간 안 위험 마을: " + ", ".join(
            f"{v['name']}({v['arrive_from_h']}~{v['arrive_h']:.0f}h)" for v in P["villages"][:5]))
    if P.get("stations"):
        out.append("🚒 가까운 출동: " + ", ".join(f"{s['name']} {s['to_fire_min']}분" for s in P["stations"][:3]))
    return out


def process(events, replay=False, force=False, max_list=5):
    """새 산불(주의 이상) 또는 등급이 오른 산불을 메시지 1건으로 묶어 전송. 알린 산불 수 반환."""
    if replay and not force:
        return 0
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    key = lambda ev: f"{'replay_' if replay else ''}{ev['id']}"
    new = [ev for ev in events if ev["level"] >= 1 and state.get(key(ev), -1) < ev["level"]
           and in_south_korea(ev["lat"], ev["lon"])]                 # 경보는 남한 지역만 (화면에는 모두 표시)
    if not new:
        return 0
    new.sort(key=lambda ev: (-ev["level"], -ev["a24"]))
    head = f"{'[재현 테스트] ' if replay else ''}🔥 FireChain 산불 알림 · 새로 확인·등급 상승 {len(new)}건"
    body = [event_block(ev) for ev in new[:max_list]]
    if len(new) > max_list:
        body.append(f"…외 {len(new) - max_list}건 (화면: FireChain_실시간.bat)")
    text = "\n\n".join([head] + body + ["※ 연구용 시스템의 참고 정보이며 공식 산불 경보가 아닙니다."])
    if send(text):
        for ev in new:
            state[key(ev)] = ev["level"]
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        return len(new)
    return 0
