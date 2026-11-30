"""2026년 공식 산불 대비 감지 비교: 기상청 FF 재현 vs FireChain ConvLSTM vs NASA VIIRS.

입력: outputs/gk2a_fire_selection.json (scripts/fetch_gk2a_fires.py 가 고른 산불, 발생 시각·좌표·면적·VIIRS 탐지)
      천리안 2A호 영상 (발생 -5h~+2h 1시간 간격 + 발생 직후 10/20/30분)
판정: 발생 후 2시간 이내, 산불 위치 반경(주소 정밀도: 리 5km·읍면 8km·시군 15km) 안에 탐지 화소가 있으면 '탐지'
      발생 전(-5h~-1h) 같은 반경 탐지 = 국지 오경보, 남한 육지 전체 화소 수 = 배경 오탐 규모
출력: outputs/detection_compare_2026.json, outputs/detection_compare_2026.png
"""
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E          # noqa: E402
from firechain import kma_ff as K          # noqa: E402
from firechain import real as R            # noqa: E402
from firechain.detect import FireDetector  # noqa: E402
from firechain.notify import in_south_korea  # noqa: E402

OUT = ROOT / "outputs"
RAD = {"리": 5.0, "읍면": 8.0, "시군": 15.0}
WIN_H = 2


def log(*a):
    print(*a, flush=True)


def main():
    sel = json.loads((OUT / "gk2a_fire_selection.json").read_text(encoding="utf-8"))
    g = R.Grid()
    stat = R.static_layers(g)
    land = stat[6] > 0
    south = np.vectorize(in_south_korea)(g.lat, g.lon) & land
    excl = np.zeros(g.shape, bool)                 # 산업열(상시 열원) 화소
    for i, j in E.persistent_cells(R.firms_points()):
        li, ci = g.index(33 + (i + 0.5) * 0.05, 124.5 + (j + 0.5) * 0.05)
        if 0 <= li < g.shape[0] and 0 <= ci < g.shape[1]:
            excl[max(0, li - 2):li + 3, max(0, ci - 2):ci + 3] = True
    dets = {}                                       # v1(2025년 3월 1주일) + v2(사계절 재학습, 있으면)
    for key, pt, mj in (("convlstm", "real_layer1_convlstm.pt", "real_layer1_metrics.json"),
                        ("convlstm_v2", "real_layer1_v2_convlstm.pt", "real_layer1_v2_metrics.json")):
        if (OUT / pt).exists():
            d_ = FireDetector(cdyn=8, cstat=7, ch=16)
            d_.load_state_dict(torch.load(OUT / pt))
            dets[key] = (d_.eval(), json.loads((OUT / mj).read_text(encoding="utf-8"))["tau"])
    st_t = torch.tensor(stat)[None]
    cache = {}

    def frame(t):
        if t not in cache:
            r = R.features(t, g)
            cache[t] = None if r is None else (r[0], r[1], r[2], R.cos_sza(t, g.lat, g.lon))
        return cache[t]

    def convlstm(t, key="convlstm"):
        det, tau = dets[key]
        base = t.replace(minute=0)
        hs = [base - timedelta(hours=k) for k in range(5, 0, -1)] + ([t] if t.minute else [base])
        if t.minute == 0:
            hs = [base - timedelta(hours=k) for k in range(5, -1, -1)]
        fr = [frame(x) for x in hs]
        if any(f is None for f in fr):
            return None
        with torch.no_grad():
            return torch.sigmoid(det(torch.tensor(np.stack([f[0] for f in fr]))[None], st_t))[0].numpy() > tau

    kcache = {}

    def kma(t):
        if t not in kcache:
            f = frame(t)
            kcache[t] = None if f is None else K.detect(f[1], f[2], f[3], land, excl)
        return kcache[t]

    rows, bg = [], {"kma_final": [], "kma_single": [], **{k: [] for k in dets}}
    for n, f in enumerate(sel):
        t0 = datetime.fromisoformat(f["t0_utc"])
        la, lo = f["geo"]["lat"], f["geo"]["lon"]
        rad = RAD.get(f["geo"]["level"], 10.0)
        region = np.hypot((g.lat - la) * 111, (g.lon - lo) * 111 * math.cos(math.radians(la))) <= rad
        base = t0.replace(minute=0, second=0)
        hourly = [base + timedelta(hours=k) for k in range(-5, 3)]
        tm = t0.replace(minute=t0.minute // 10 * 10, second=0)
        times = sorted(set(hourly) | {tm + timedelta(minutes=m) for m in (10, 20, 30)})
        times = [t for t in times if frame(t) is not None]
        first = {}
        pre_fa = {k: False for k in bg}
        prev = None
        for t in times:
            ks = kma(t)
            kf = K.with_persistence(ks, prev)
            prev = ks
            res = {"kma_single": ks, "kma_final": kf, **{k: convlstm(t, k) for k in dets}}
            for k, m in res.items():
                if m is None:
                    continue
                hit = bool((m & region).any())
                if t < t0 - timedelta(minutes=30):
                    pre_fa[k] |= hit
                elif t0 <= t <= t0 + timedelta(hours=WIN_H) and hit and k not in first:
                    first[k] = (t - t0).total_seconds() / 60
                if t in hourly:
                    bg[k].append(int((m & south).sum()))
        vi = f.get("detected_utc")
        if vi:
            dv = (datetime.fromisoformat(vi) - t0).total_seconds() / 60
            if dv <= WIN_H * 60:
                first["viirs"] = dv
        rows.append(dict(addr=f["addr"], t0_utc=f["t0_utc"], ha=f["ha"], level=f["geo"]["level"],
                         first_min=first, pre_fire_alarm=pre_fa, n_frames=len(times)))
        if (n + 1) % 10 == 0:
            log(f"    {n + 1}/{len(sel)}")

    methods = [("kma_final", "기상청 방식 재현(연속 확인)"), ("kma_single", "기상청 방식 재현(단일 영상)"),
               ("convlstm", "FireChain ConvLSTM v1"), ("convlstm_v2", "FireChain ConvLSTM v2(사계절)"),
               ("viirs", "NASA VIIRS")]
    methods = [m for m in methods if m[0] in dets or not m[0].startswith("convlstm")]
    bins = [("1ha 미만", 0, 1), ("1ha 이상", 1, 1e9), ("전체", 0, 1e9)]
    summary = {}
    for bname, lo_, hi_ in bins:
        sub = [r for r in rows if lo_ <= r["ha"] < hi_ and r["n_frames"] >= 6]
        summary[bname] = {"n": len(sub)}
        for k, _ in methods:
            lat = sorted(r["first_min"][k] for r in sub if k in r["first_min"])
            summary[bname][k] = dict(rate=round(len(lat) / max(len(sub), 1), 3), detected=len(lat),
                                     median_latency_min=round(lat[len(lat) // 2]) if lat else None)
            if k != "viirs":
                summary[bname][k]["pre_fire_alarm_rate"] = round(
                    np.mean([r["pre_fire_alarm"][k] for r in sub]) if sub else 0, 3)
    summary["background_pixels_per_hour"] = {k: round(float(np.mean(v)), 1) if v else None for k, v in bg.items()}
    out = dict(window_h=WIN_H, radius_km=RAD, tau={k: v[1] for k, v in dets.items()}, summary=summary, fires=rows,
               note="기상청 방식은 ATBD 재현(구름 판정 단순화, 나대지·도심 2차 검사 생략, 연속 확인은 10분/1시간 간격). "
                    "VIIRS는 극궤도 통과 시각에만 관측.")
    (OUT / "detection_compare_2026.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for bname, _, _ in bins:
        s = summary[bname]
        log(f"  [{bname}] 산불 {s['n']}건")
        for k, name in methods:
            v = s[k]
            log(f"    {name:22s} 탐지 {v['detected']:3d}건 ({v['rate']:.1%}) 지연 중앙값 {v['median_latency_min']}분"
                + (f" · 발생 전 국지 오경보 {v.get('pre_fire_alarm_rate', 0):.0%}" if k != "viirs" else ""))
    log(f"  남한 육지 시간당 탐지 화소 수(오탐 규모): {summary['background_pixels_per_hour']}")

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(bins))
    cols = {"kma_final": "#888888", "kma_single": "#bbbbbb", "convlstm": "#9cc3f0", "convlstm_v2": "#2a7de1",
            "viirs": "#e19a2a"}
    bw = 0.8 / len(methods)
    for i, (k, name) in enumerate(methods):
        ax[0].bar(x + (i - (len(methods) - 1) / 2) * bw, [summary[b][k]["rate"] * 100 for b, _, _ in bins], bw,
                  label=name, color=cols[k])
    ax[0].set_xticks(x, [f"{b}\n(n={summary[b]['n']})" for b, _, _ in bins]); ax[0].set_ylabel("발생 2시간 내 탐지율 (%)")
    ax[0].legend(fontsize=9); ax[0].set_title("2026년 산림청 공식 산불 대비 위성 탐지율")
    lat = [[r["first_min"][k] for r in rows if k in r["first_min"]] for k, _ in methods]
    ax[1].boxplot([v if v else [np.nan] for v in lat], vert=False); ax[1].set_yticks(range(1, len(methods) + 1), [n for _, n in methods])
    ax[1].set_xlabel("발생 후 첫 탐지까지 (분)"); ax[1].set_title("감지 시간 (탐지된 산불만)")
    fig.tight_layout()
    fig.savefig(OUT / "detection_compare_2026.png", dpi=110)
    log("완료 → outputs/detection_compare_2026.json")


if __name__ == "__main__":
    main()
