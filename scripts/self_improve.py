"""FireChain 자가 발전 루프 (매주 자동 실행): 새 위성 자료로 감지 모델을 이어 학습하고, 더 나을 때만 교체.

1) NASA FIRMS 실시간(NRT) 화재점 최근 10일 → data/raw/firms/ 에 누적 저장 (정답 자료)
2) 아직 안 쓴 남한 화재 시각(상시 열원 제외)을 골라 천리안 영상(6시간 묶음) 다운로드
   새 시각 5개 중 1개는 검증용으로 영구 보관 (학습에 절대 안 씀)
3) 현재 모델(챔피언)에서 이어 학습 → 도전 모델
4) 고정 검증 시각(기존 37개 + 누적 검증 시각)에서, 배경 오탐을 기상청 방식 재현(연속 확인)과 같게 맞춘 뒤
   VIIRS 화재 화소 탐지율 비교
5) 교체 조건: 전체 검증 탐지율 +0.5%p 이상 AND 기존 검증 시각에서 1%p 넘게 떨어지지 않음(잊어버림 방지)
   교체하면 이전 모델은 outputs/selflearn/models/ 에 백업 → 실시간 프로그램이 다음 회차부터 새 모델 사용
6) 기록 outputs/selflearn/history.json, 로그 outputs/selflearn/log.txt, 텔레그램 요약
사용: pythonw scripts/self_improve.py   (작업 스케줄러 'FireChain 주간 자가 학습')
     python scripts/self_improve.py --dry  (다운로드·선택만, 학습 안 함)
"""
import importlib.util
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E              # noqa: E402
from firechain import notify as N              # noqa: E402
from firechain import real as R                # noqa: E402
from firechain.detect import FireDetector, T_WIN  # noqa: E402
from firechain.notify import in_south_korea    # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L1 = _load("real_layer1_v2")
fg = _load("fetch_gk2a")
OUT = ROOT / "outputs"
SL = OUT / "selflearn"
REG = SL / "auto_hours.json"
HIST = SL / "history.json"
CHAMP = OUT / "real_layer1_v2_convlstm.pt"
CHAMP_M = OUT / "real_layer1_v2_metrics.json"
BBOX = "124.5,33.0,131.0,39.0"
MAX_NEW = 30           # 한 주에 추가할 라벨 시각 최대 수
GAIN = 0.005           # 교체에 필요한 최소 향상 (탐지율 0.5%p)
FORGET = 0.01          # 기존 검증 시각에서 허용하는 최대 하락 (1%p)


def log(*a):
    msg = " ".join(str(x) for x in a)
    SL.mkdir(parents=True, exist_ok=True)
    with open(SL / "log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}\n")
    try:
        print(msg, flush=True)
    except Exception:          # pythonw: 콘솔 없음
        pass


L1.log = log


def fetch_nrt(now):
    """최근 10일 NRT 화재점을 5일 단위로 받아 누적 저장 (파일명에 기간, 이미 있으면 덮어씀)."""
    key = N.env()["FIRMS_MAP_KEY"]
    n = 0
    for src in L1.NRT:
        for d0 in (now.date() - timedelta(days=9), now.date() - timedelta(days=4)):
            url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{BBOX}/5/{d0.isoformat()}"
            for k in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=120) as r:
                        txt = r.read().decode()
                    break
                except Exception:
                    txt = None
                    time.sleep(10 * (k + 1))
            if txt and txt.startswith("latitude"):
                d1 = d0 + timedelta(days=4)
                p = R.RAW / "firms" / f"{src}_korea_auto_{d0:%Y%m%d}_{d1:%Y%m%d}.csv"
                p.write_text(txt, encoding="utf-8")
                n += txt.count("\n") - 1
    return n


def select_new(now, reg):
    """아직 안 쓴 화재 시각: 남한·상시 열원 제외 VIIRS NRT 점이 있는 정시 (영상 6시간 확보 위해 6시간 이전까지)."""
    persist = E.persistent_cells(R.firms_points())
    pts = [p for p in R.firms_points(L1.NRT) if now - timedelta(days=10) <= p[0] <= now - timedelta(hours=6)
           and E.CELL_KEY(p) not in persist and in_south_korea(p[1], p[2])]
    byh = defaultdict(int)
    for t, *_ in pts:
        byh[(t + timedelta(minutes=30)).replace(minute=0, second=0)] += 1
    used = {r["hour"] for r in reg}
    new = sorted((h for h in byh if h.isoformat() not in used), key=lambda h: -byh[h])[:MAX_NEW]
    return sorted(new), byh


def download(hours):
    jobs = sorted({(h - timedelta(hours=k), ch) for h in hours for k in range(T_WIN) for ch in R.IR_CH})

    def safe(j):
        for k in range(3):
            try:
                return fg.fetch_one(R.GK2A_DIR, *j)[2]
            except Exception:
                time.sleep(5 * (k + 1))
        return "없음(오류)"
    with ThreadPoolExecutor(16) as ex:
        st = list(ex.map(safe, jobs))
    return len(jobs), st.count("ok"), sum(s.startswith("없음") for s in st)


def main(dry=False):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    SL.mkdir(parents=True, exist_ok=True)
    (SL / "models").mkdir(exist_ok=True)
    reg = json.loads(REG.read_text(encoding="utf-8")) if REG.exists() else []
    hist = json.loads(HIST.read_text(encoding="utf-8")) if HIST.exists() else []
    log(f"===== 자가 학습 시작 (누적 자동 라벨 시각 {len(reg)}개) =====")

    log(f"[1] NASA FIRMS 실시간 화재점 저장: {fetch_nrt(now)}개")
    new, byh = select_new(now, reg)
    n_val0 = sum(r["val"] for r in reg)
    for i, h in enumerate(new):                         # 새 시각 5개마다 1개는 영구 검증용
        reg.append(dict(hour=h.isoformat(), val=(len(reg) + 1) % 5 == 0, points=byh[h], added=now.date().isoformat()))
    log(f"[2] 새 화재 시각 {len(new)}개 (검증용 {sum(r['val'] for r in reg) - n_val0}) → 천리안 영상 다운로드")
    if new:
        n, ok, miss = download(new)
        log(f"    영상 {n}개: 새로 받음 {ok}, 없음 {miss}")
    REG.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    if dry:
        log("--dry: 학습 생략")
        return
    if not new:
        log("새 자료 없음 → 이번 주 학습 생략")
        notify(f"🔁 FireChain 주간 자가 학습: 새 화재 자료가 없어 건너뜀 (누적 {len(reg)}시각)")
        return

    torch.manual_seed(len(reg))
    rng = np.random.default_rng(len(reg))
    c = L1.setup(L1.SP + L1.NRT)
    base = L1.base_hours(c)
    auto = {datetime.fromisoformat(r["hour"]): r["val"] for r in reg}
    is_val = lambda h, n: auto[h] if h in auto else n % 5 == 0          # 기존 검증 규칙 그대로 + 자동 검증 시각
    log(f"[3] 학습 자료: 기존 {len(base)}시각 + 자동 {len(auto)}시각")
    t0 = time.time()
    data, val, usable = L1.collect(c, base + list(auto), is_val, rng)
    log(f"    학습 패치 {len(data['X'])}, 검증 시각 {len(val)} (자동 {sum(v['h'] in auto for v in val)})")
    chal = L1.train(data, CHAMP, 8, 3e-4, rng, t0)

    champ = FireDetector(cdyn=8, cstat=7, ch=16)
    champ.load_state_dict(torch.load(CHAMP))
    champ.eval()
    base_val = [v for v in val if v["h"] not in auto]
    e_ch, e_new = L1.evaluate(c, champ, val), L1.evaluate(c, chal, val)
    b_ch, b_new = L1.evaluate(c, champ, base_val), L1.evaluate(c, chal, base_val)
    promote = e_new["hit"] >= e_ch["hit"] + GAIN and b_new["hit"] >= b_ch["hit"] - FORGET
    log(f"[4] 검증 {e_ch['n_val']}시각 (VIIRS 화소 {e_ch['n_pix']}), 배경 오탐 = 기상청 재현 {e_ch['kma_bg']}화소/시각")
    log(f"    챔피언 {e_ch['hit']:.1%} (τ {e_ch['tau']:.3f}) · 도전 {e_new['hit']:.1%} (τ {e_new['tau']:.3f}) · 기상청 재현 {e_ch['kma_hit']:.1%}")
    log(f"    기존 검증만: 챔피언 {b_ch['hit']:.1%} · 도전 {b_new['hit']:.1%}")
    stamp = now.strftime("%Y%m%d")
    rec = dict(date=now.isoformat(timespec="minutes"), new_hours=len(new), total_auto=len(reg), n_val=e_ch["n_val"],
               champion=dict(hit=e_ch["hit"], tau=e_ch["tau"], base_hit=b_ch["hit"]),
               challenger=dict(hit=e_new["hit"], tau=e_new["tau"], base_hit=b_new["hit"]),
               kma_final_hit=e_ch["kma_hit"], promoted=promote)
    if promote:
        shutil.copy(CHAMP, SL / "models" / f"convlstm_until_{stamp}.pt")
        torch.save(chal.state_dict(), CHAMP)
        m = json.loads(CHAMP_M.read_text(encoding="utf-8"))
        m.setdefault("self_improve", []).append(dict(date=stamp, tau_old=m["tau"], tau=e_new["tau"], val_hit=e_new["hit"]))
        m["tau"] = e_new["tau"]
        CHAMP_M.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"✔ 교체: 새 모델 사용 (이전 모델 백업 selflearn/models/convlstm_until_{stamp}.pt)")
    else:
        torch.save(chal.state_dict(), SL / "models" / f"challenger_{stamp}_rejected.pt")
        log("✘ 유지: 도전 모델이 기준을 못 넘음 (보관만)")
    hist.append(rec)
    HIST.write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    notify(f"🔁 FireChain 주간 자가 학습\n새 화재 시각 {len(new)}개 추가 (누적 {len(reg)})\n"
           f"검증 탐지율: 기존 모델 {e_ch['hit']:.1%} → 새 모델 {e_new['hit']:.1%} (기상청 재현 {e_ch['kma_hit']:.1%}, 같은 오탐)\n"
           + ("✔ 새 모델로 교체" if promote else "✘ 기준 미달 → 기존 모델 유지"))
    log("===== 끝 =====")


def notify(text):
    try:
        N.send(text)
    except Exception as e:
        log(f"텔레그램 실패: {e}")


if __name__ == "__main__":
    try:
        main(dry="--dry" in sys.argv)
    except Exception as e:
        import traceback
        log("오류: " + traceback.format_exc())
        notify(f"⚠ FireChain 주간 자가 학습 오류: {type(e).__name__}: {e}"[:500])
        raise
