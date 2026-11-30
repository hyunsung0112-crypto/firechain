"""감지 모델 재학습용 천리안 2A호 영상 — 2023-02 ~ 2025-12 사계절 (2026년 평가 산불과 겹치지 않음).

라벨 시각 선택 (NASA VIIRS SP, 남한 육지, 상시 열원 제외):
  - 산림청 공식 산불 중 VIIRS가 잡은 2023~2025 산불의 탐지 시각 (전부)
  - 월마다 낮 통과 3일 + 밤 통과 1일 (화재점 많은 날 2 + 적은 날 1 — 작은 불 포함)
각 라벨 시각 h → h-5h ~ h 1시간 간격 6장 (ConvLSTM 입력)
출력: outputs/gk2a_train_selection.json, 영상 data/raw/gk2a/
사용: python scripts/fetch_gk2a_train.py [스레드수]
"""
import importlib.util
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E            # noqa: E402
from firechain import real as R              # noqa: E402
from firechain.notify import in_south_korea  # noqa: E402

spec = importlib.util.spec_from_file_location("fg", ROOT / "scripts" / "fetch_gk2a.py")
fg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fg)
CH = ["sw038", "ir112", "ir123"]
T0, T1 = datetime(2023, 2, 1), datetime(2026, 1, 1)


def select():
    persist = E.persistent_cells(R.firms_points())
    pts = [p for p in R.firms_points() if T0 <= p[0] < T1 and E.CELL_KEY(p) not in persist
           and in_south_korea(p[1], p[2])]
    byhour = defaultdict(int)
    for t, *_ in pts:
        byhour[(t + timedelta(minutes=30)).replace(minute=0, second=0)] += 1
    labels = {}
    off = json.loads((ROOT / "outputs" / "official_eval_2022_2026.json").read_text(encoding="utf-8"))
    for f in off["fires"]:
        d = f.get("detected_utc")
        if d and T0 <= datetime.fromisoformat(d) < T1:
            h = (datetime.fromisoformat(d) + timedelta(minutes=30)).replace(minute=0, second=0)
            labels[h] = "공식 산불"
    rng = random.Random(0)
    bymonth = defaultdict(lambda: {"day": [], "night": []})
    for h, n in byhour.items():
        kind = "day" if 2 <= h.hour <= 7 else "night" if 15 <= h.hour <= 20 else None
        if kind:
            bymonth[(h.year, h.month)][kind].append((n, h))
    for (y, m), d in sorted(bymonth.items()):
        day = sorted(d["day"], reverse=True)
        pick = [h for _, h in day[:2]] + ([rng.choice(day[2:])[1]] if len(day) > 2 else [])
        if d["night"]:
            pick.append(max(d["night"])[1])
        for h in pick:
            labels.setdefault(h, "월별 표본")
    return labels, byhour


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    labels, byhour = select()
    times = set()
    for h in labels:
        times |= {h - timedelta(hours=k) for k in range(6)}
    sel = [dict(hour=h.isoformat(), why=w, viirs_points=byhour.get(h, 0)) for h, w in sorted(labels.items())]
    (ROOT / "outputs" / "gk2a_train_selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1),
                                                                encoding="utf-8")
    jobs = [(t, c) for t in sorted(times) for c in CH]
    print(f"라벨 시각 {len(labels)}개 (공식 산불 {sum(w == '공식 산불' for w in labels.values())}) → "
          f"영상 시각 {len(times)}개, 파일 {len(jobs)}개", flush=True)
    def safe(j):
        for k in range(3):
            try:
                return fg.fetch_one(ROOT / "data" / "raw" / "gk2a", *j)
            except Exception as e:
                err = e
                time.sleep(5 * (k + 1))
        return j[1], f"{j[0]:%Y%m%d%H%M}", f"없음(오류 {type(err).__name__})", 0

    t_start, done, miss, total = time.time(), 0, 0, 0
    with ThreadPoolExecutor(threads) as ex:
        for ch, stamp, st, nb in ex.map(safe, jobs):
            done += 1
            total += nb
            miss += st.startswith("없음")
            if done % 50 == 0 or done == len(jobs):
                el = time.time() - t_start
                print(f"[{done}/{len(jobs)}] 없음 {miss} · 전송 {total / 1e6:.0f}MB · {el / 60:.0f}분 경과 · "
                      f"남은 예상 {el / done * (len(jobs) - done) / 60:.0f}분", flush=True)
    print("완료", flush=True)


if __name__ == "__main__":
    main()
