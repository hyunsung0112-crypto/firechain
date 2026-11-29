"""2026년 공식 산불(산림청 진화자원이력) 발생 시각 전후의 천리안 2A호 영상 다운로드 → FireChain 감지 평가용.

선택: 1ha 이상 전부 + 1ha 미만 무작위 30건 (outputs/official_eval_2026.json 기준, 좌표 변환된 것)
시각: 발생 -5h ~ +2h 1시간 간격 + 발생 직후 +10/+20/+30분 (10분 간격)
사용: python scripts/fetch_gk2a_fires.py [작은불_개수]
"""
import importlib.util
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("fg", ROOT / "scripts" / "fetch_gk2a.py")
fg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fg)
CH = ["sw038", "ir112", "ir123"]


def main():
    n_small = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    ev = json.loads((ROOT / "outputs" / "official_eval_2026.json").read_text(encoding="utf-8"))
    fires = [f for f in ev["fires"] if f["geo"] and f["ha"] is not None]
    big = [f for f in fires if f["ha"] >= 1]
    small = [f for f in fires if f["ha"] < 1]
    random.Random(0).shuffle(small)
    sel = big + small[:n_small]
    times = set()
    for f in sel:
        t0 = datetime.fromisoformat(f["t0_utc"])
        base = t0.replace(minute=0, second=0)
        times |= {base + timedelta(hours=k) for k in range(-5, 3)}
        tm = t0.replace(minute=t0.minute // 10 * 10, second=0)
        times |= {tm + timedelta(minutes=m) for m in (10, 20, 30)}
    (ROOT / "outputs" / "gk2a_fire_selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")
    jobs = [(t, c) for t in sorted(times) for c in CH]
    print(f"산불 {len(sel)}건 (1ha 이상 {len(big)}, 미만 {min(n_small, len(small))}) → 시각 {len(times)}개, 파일 {len(jobs)}개", flush=True)
    t_start, done, miss, total = time.time(), 0, 0, 0
    with ThreadPoolExecutor(12) as ex:
        for ch, stamp, st, nb in ex.map(lambda j: fg.fetch_one(ROOT / "data" / "raw" / "gk2a", *j), jobs):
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
