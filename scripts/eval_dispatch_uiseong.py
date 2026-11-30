"""Layer 3 실데이터 평가: 의성 산불(2025-03) 마을 위험 경보 — 확산 v3 예측으로 '불이 닿을 마을'을 얼마나 미리 맞혔나.

각 위성 관측 시각 t 마다 (그 시점까지의 관측만 사용):
  예측 위험 마을 = +24h 예측 경계 안(마을 주변 500m)에 들고 아직 불이 안 닿은 마을
  실제 = t+24h 관측 연소 영역(VIIRS 발자국)에 실제로 들어간 마을
비교 기준: 단순 팽창(현재 불 경계를 v2 학습에서 맞춘 거리만큼 넓힘)
경보 선행 시간: 실제로 불이 닿은 마을마다 '처음 경보(48h 예측 경계 안)'부터 실제 도달까지 시간
마을: OpenStreetMap place (city·town·village·hamlet 등). 출력: outputs/dispatch_uiseong.json
"""
import importlib.util
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import dispatch_real as D    # noqa: E402
from firechain import events as E           # noqa: E402
from firechain import real as R             # noqa: E402
from firechain.spread import SpreadNet      # noqa: E402

spec = importlib.util.spec_from_file_location("V3", ROOT / "scripts" / "real_layer2_v3.py")
V3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V3)
L2 = V3.V2.L2
OUT = ROOT / "outputs"


def log(*a):
    print(*a, flush=True)


def main():
    pts = R.firms_points()
    persist = E.persistent_cells(pts)
    evs = E.detect_events(pts, min_pts=5, min_obs=2, persist=persist)
    ev = next(e for e in evs if e["t0"].year == 2025 and e["t0"].month == 3 and abs(e["lat"] - 36.43) < 0.3)
    es = L2.event_series(ev)
    g, times, F = es["g"], es["times"], es["F"]
    log(f"[1] 의성 사건 {ev['id']}: 격자 {g.H}×{g.W}, 위성 관측 {len(times)}회")
    osm = D.osm_layers(f"eval_{ev['id']}", float(g.lat[-1]), float(g.lat[0]), float(g.lon[0]), float(g.lon[-1]))
    seen, vil = set(), []
    for p in osm["places"]:
        i, j = g.index(p["lat"], p["lon"])
        if g.inside(i, j) and p["name"] not in seen:
            seen.add(p["name"]); vil.append((p, int(i), int(j)))
    log(f"    OSM 마을 {len(vil)}곳, 소방서 {len(osm['stations'])}곳, 도로·임도 {len(osm['roads'])}개")

    def near(mask):
        """마을별: 주변 1칸(≈500m) 안에 mask 가 있는가."""
        m = binary_dilation(mask, iterations=1)
        return np.array([m[i, j] for _, i, j in vil])

    model = SpreadNet(cstat=13)
    model.load_state_dict(torch.load(OUT / "real_layer2_v3_spreadnet.pt")); model.eval()
    m3 = json.loads((OUT / "real_layer2_v3_metrics.json").read_text(encoding="utf-8"))
    thr90 = m3["conformal_thresholds"]["0.9"]
    radii = m3["dilation_radii_cells"]
    HZ = m3["horizons_h"]
    k24, k48 = HZ.index(24), HZ.index(48)

    # 마을별 실제 도달 시각 (처음 연소 발자국에 들어간 관측 시각)
    arrive = [None] * len(vil)
    for t, f in zip(times, F):
        hit = near(f)
        for n in np.flatnonzero(hit):
            if arrive[n] is None:
                arrive[n] = t
    log(f"    실제로 불이 닿은 마을 {sum(a is not None for a in arrive)}곳")

    cnt = {k: [0, 0, 0] for k in ("v3_점추정", "v3_90%경계", "단순팽창")}
    first_warn = {k: [None] * len(vil) for k in ("v3_점추정", "v3_90%경계", "단순팽창")}
    n_t = 0
    for t in times:
        s = V3.sample_v3(es, t)
        if s is None:
            continue
        cur = s["hist"][-1] > 0.5
        p = L2.predict(model, s)
        burning = near(cur)
        tgt = E.target_at(times, F, t + timedelta(hours=24))
        pred = {"v3_점추정": near((p[k24] >= 0.5) | cur),
                "v3_90%경계": near((p[k24] >= thr90[k24]) | cur),
                "단순팽창": near(binary_dilation(cur, iterations=max(1, int(radii[k24]))))}
        warn48 = {"v3_점추정": near((p[k48] >= 0.5) | cur), "v3_90%경계": near((p[k48] >= thr90[k48]) | cur),
                  "단순팽창": near(binary_dilation(cur, iterations=max(1, int(radii[k48]))))}
        for k, w in warn48.items():
            for n in np.flatnonzero(w & ~burning):
                if first_warn[k][n] is None:
                    first_warn[k][n] = t
        if tgt is None:
            continue
        n_t += 1
        actual = near(tgt) & ~burning
        for k, pr in pred.items():
            pr = pr & ~burning
            cnt[k][0] += int((pr & actual).sum()); cnt[k][1] += int((pr & ~actual).sum()); cnt[k][2] += int((~pr & actual).sum())

    res = {}
    for k, (tp, fp, fn) in cnt.items():
        lead = [(arrive[n] - first_warn[k][n]).total_seconds() / 3600 for n in range(len(vil))
                if arrive[n] is not None and first_warn[k][n] is not None and first_warn[k][n] < arrive[n]]
        reached = [n for n in range(len(vil)) if arrive[n] is not None and arrive[n] > times[0]]
        warned_before = sum(1 for n in reached if first_warn[k][n] is not None and first_warn[k][n] < arrive[n])
        res[k] = dict(tp=tp, fp=fp, fn=fn, recall=round(tp / max(tp + fn, 1), 3), precision=round(tp / max(tp + fp, 1), 3),
                      warned_before_arrival=f"{warned_before}/{len(reached)}",
                      median_lead_h=round(float(np.median(lead)), 1) if lead else None)
        log(f"    {k:10s} +24h 마을 경보: 재현율 {res[k]['recall']:.0%} · 정밀도 {res[k]['precision']:.0%} (맞힘 {tp}, 헛경보 {fp}, 놓침 {fn})"
            f" · 도달 전 경보 {warned_before}/{len(reached)}곳, 선행 시간 중앙값 {res[k]['median_lead_h']}h")

    # 예시 출동 계획: 3/25 00 UTC 무렵(동쪽 급확산 직전) — 도로 주행시간 포함
    t_ex = max(t for t in times if t <= times[0].replace(day=25, hour=0, minute=0))
    s = V3.sample_v3(es, t_ex)
    p = L2.predict(model, s)
    example = D.plan(f"eval_{ev['id']}", g, p, s["hist"][-1] > 0.5, thr90, HZ, max_villages=10)
    log(f"[3] 예시 대응 계획 {t_ex:%m-%d %H:%M} UTC: 위험 마을 {len(example['villages'])}곳, 출동 소방서 {len(example['stations'])}곳, "
        f"방화선 후보 {len(example['firelines'])}곳, 이미 불 안 {example['n_burning']}곳 (주행시간: {example['drive_source']})")
    for v in example["villages"][:6]:
        log(f"    {v['name']}: 예상 도달 {v['arrive_from_h']}~{v['arrive_h']:.0f}h · "
            f"{v.get('station')} {v.get('drive_min')}분 · 여유 {v.get('margin_min')}분")
    out = dict(event=ev["id"], n_villages=len(vil), n_forecasts=n_t, horizon_h=24,
               village_alert=res, example_time_utc=t_ex.isoformat(), example_plan=example,
               note="마을 위치 OpenStreetMap, 실제 연소 = VIIRS 화재점 발자국(500m). 주행시간 OSRM(교통 미반영).")
    (OUT / "dispatch_uiseong.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("완료 → outputs/dispatch_uiseong.json")


if __name__ == "__main__":
    main()
