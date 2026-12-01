"""사례 분석: 2026-12-01 경주 강동면 다산리 → 포항 연일읍 달전리 산불 (발생 12:55 KST = 03:55 UTC, 영향 5.88ha).

천리안 2A호 10분 영상으로 기상청 방식 재현·FireChain ConvLSTM v2가 언제 처음 잡았는지, NASA VIIRS(13:48 KST)와 비교.
판정 반경: 발생지~VIIRS 화재점 중심 5km. 발생 전(-5h~-10분) 같은 반경 탐지 = 국지 오경보.
출력: outputs/case_pohang_20261201.json
"""
import importlib.util
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E          # noqa: E402
from firechain import kma_ff as K          # noqa: E402
from firechain import real as R            # noqa: E402
from firechain.detect import FireDetector  # noqa: E402

spec = importlib.util.spec_from_file_location("fg", ROOT / "scripts" / "fetch_gk2a.py")
fg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fg)

T0 = datetime(2026, 12, 1, 3, 55)               # 발생 (UTC)
VIIRS = datetime(2026, 12, 1, 4, 48)
VPTS = [(36.0367, 129.2815), (36.0404, 129.2809), (36.0411, 129.2865)]
LAT, LON, RAD = 36.035, 129.28, 5.0


def main():
    hourly = [datetime(2026, 11, 30, 22) + timedelta(hours=k) for k in range(8)]          # 22~05 UTC
    tenmin = [datetime(2026, 12, 1, 3, 0) + timedelta(minutes=10 * k) for k in range(13)]  # 03:00~05:00
    times = sorted(set(hourly) | set(tenmin))
    jobs = [(t, c) for t in times for c in R.IR_CH]
    with ThreadPoolExecutor(12) as ex:
        st = list(ex.map(lambda j: fg.fetch_one(R.GK2A_DIR, *j)[2], jobs))
    print(f"영상 {len(jobs)}개: 받음 {st.count('ok')}, 이미 있음 {st.count('skip')}, 없음 {sum(s.startswith('없음') for s in st)}", flush=True)

    g = R.Grid()
    stat = R.static_layers(g)
    land = stat[6] > 0
    excl = np.zeros(g.shape, bool)
    for i, j in E.persistent_cells(R.firms_points()):
        li, ci = g.index(33 + (i + 0.5) * 0.05, 124.5 + (j + 0.5) * 0.05)
        if 0 <= li < g.shape[0] and 0 <= ci < g.shape[1]:
            excl[max(0, li - 2):li + 3, max(0, ci - 2):ci + 3] = True
    region = np.hypot((g.lat - LAT) * 111, (g.lon - LON) * 111 * math.cos(math.radians(LAT))) <= RAD
    det = FireDetector(cdyn=8, cstat=7, ch=16)
    det.load_state_dict(torch.load(ROOT / "outputs" / "real_layer1_v2_convlstm.pt")); det.eval()
    tau = json.loads((ROOT / "outputs" / "real_layer1_v2_metrics.json").read_text(encoding="utf-8"))["tau"]
    st_t = torch.tensor(stat)[None]
    F = {t: R.features(t, g) for t in times}

    def convlstm(t):
        base = t.replace(minute=0)
        hs = [base - timedelta(hours=k) for k in range(5, 0, -1)] + [t if t.minute else base]
        if t.minute == 0:
            hs = [base - timedelta(hours=k) for k in range(5, -1, -1)]
        fr = [F.get(x) for x in hs]
        if any(f is None for f in fr):
            return None, None
        with torch.no_grad():
            p = torch.sigmoid(det(torch.tensor(np.stack([f[0] for f in fr]))[None], st_t))[0].numpy()
        return p > tau, float(p[region].max())

    rows, prev = [], None
    for t in times:
        if F[t] is None:
            rows.append(dict(t_kst=(t + timedelta(hours=9)).strftime("%m-%d %H:%M"), missing=True)); continue
        _, b7, b14 = F[t]
        ks = K.detect(b7, b14, R.cos_sza(t, g.lat, g.lon), land, excl)
        kf = K.with_persistence(ks, prev) if prev is not None else np.zeros_like(ks)
        prev = ks
        cl, pmax = convlstm(t)
        y, x = np.unravel_index(np.argmax(np.where(region, b7, 0)), g.shape)
        rows.append(dict(t_kst=(t + timedelta(hours=9)).strftime("%m-%d %H:%M"), after_min=round((t - T0).total_seconds() / 60),
                         kma_single=bool((ks & region).any()), kma_final=bool((kf & region).any()),
                         convlstm_v2=None if cl is None else bool((cl & region).any()),
                         convlstm_p=None if pmax is None else round(pmax, 3),
                         bt38_max=round(float(b7[y, x]), 1), bt38_anom=round(float(F[t][0][6][y, x] * 5), 1)))
    first = {}
    for k in ("kma_single", "kma_final", "convlstm_v2"):
        hit = [r for r in rows if not r.get("missing") and r["after_min"] >= 0 and r.get(k)]
        first[k] = hit[0]["after_min"] if hit else None
    pre = {k: any(r.get(k) for r in rows if not r.get("missing") and r["after_min"] < -10)
           for k in ("kma_single", "kma_final", "convlstm_v2")}
    first["viirs"] = round((VIIRS - T0).total_seconds() / 60)
    out = dict(fire="2026-12-01 경주 강동면 다산리→포항 연일읍 달전리", ignition_kst="12:55", area_ha=5.88,
               radius_km=RAD, tau=tau, first_detect_min=first, pre_fire_alarm=pre, frames=rows)
    (ROOT / "outputs" / "case_pohang_20261201.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("시각(KST)  발생후  기상청단일 기상청연속 ConvLSTMv2(최대확률)  3.8μm최고  주변대비", flush=True)
    for r in rows:
        if r.get("missing"):
            print(f"{r['t_kst']}  영상 없음"); continue
        f = lambda v: "●" if v else ("-" if v is not None else "?")
        print(f"{r['t_kst']}  {r['after_min']:5d}분   {f(r['kma_single'])}        {f(r['kma_final'])}        "
              f"{f(r['convlstm_v2'])} ({r['convlstm_p']})        {r['bt38_max']}K   +{r['bt38_anom']}K")
    print("첫 탐지(발생 후 분):", first, "· 발생 전 오경보:", pre)


if __name__ == "__main__":
    main()
