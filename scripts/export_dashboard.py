"""학습된 Layer 1·2 모델 결과를 대시보드용 데이터로 내보내기 → dashboard/data.json"""
import base64
import gzip
import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E          # noqa: E402
from firechain import real as R            # noqa: E402
from firechain.detect import FireDetector  # noqa: E402
from firechain.spread import SpreadNet     # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pack(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a, np.uint8).tobytes(), 9)).decode()


def main():
    L1, L2 = load("real_layer1"), load("real_layer2")
    m1 = json.loads((ROOT / "outputs" / "real_layer1_metrics.json").read_text(encoding="utf-8"))
    m2 = json.loads((ROOT / "outputs" / "real_layer2_metrics.json").read_text(encoding="utf-8"))

    # ---------- Layer 2: 의성 500m 격자 ----------
    evs = E.detect_events(R.firms_points())
    ev = next(e for e in evs if e["t0"].year == 2025 and abs(e["lat"] - 36.43) < 0.3)
    es = L2.event_series(ev)
    g = es["g"]
    model = SpreadNet(cstat=8)
    model.load_state_dict(torch.load(ROOT / "outputs" / "real_layer2_spreadnet.pt"))
    model.eval()
    thr = {k: v for k, v in m2["conformal_thresholds"].items()}
    frames = []
    for t in es["times"]:
        s = L2.event_sample(es, t)
        if s is None:
            continue
        p = L2.predict(model, s)
        frames.append(dict(
            t=t.strftime("%Y-%m-%dT%H:%M"), cur=pack(s["hist"][-1] > 0.5),
            prob=pack(np.clip(p * 255, 0, 255).astype(np.uint8)),
            tgt=pack(s["tgt"] > 0.5), tmask=[int(x) for x in s["tmask"]],
            wind=[round(float(x) * 10, 2) for x in s["wind"]],            # m/s (남·동 성분)
            rh=round(float(s["stat"][5].mean()), 2)))
    s2 = np.nan_to_num(E.s2_burned(g)) > 0.3
    l2 = dict(H=g.H, W=g.W, lat0=float(g.lat[0]), lat1=float(g.lat[-1]), lon0=float(g.lon[0]), lon1=float(g.lon[-1]),
              forest=pack(np.clip(es["st"][3] * 255, 0, 255)), nonburn=pack(np.clip(es["st"][0] * 255, 0, 255)),
              s2=pack(s2), horizons=m2["horizons_h"], thr=thr, frames=frames,
              firms_final=pack(es["F"][-1]))

    # ---------- Layer 1: GK-2A 2km, 의성 영역 ----------
    gr = R.Grid()
    stat = R.static_layers(gr)
    det = FireDetector(cdyn=8, cstat=7, ch=16)
    det.load_state_dict(torch.load(ROOT / "outputs" / "real_layer1_convlstm.pt"))
    det.eval()
    ub = gr.box_mask(R.UISEONG_BOX)
    ys, xs = np.where(ub)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    feats, raw = {}, {}
    for t in L1.hours(datetime(2025, 3, 21, 18), datetime(2025, 3, 22, 14)):
        r = R.features(t, gr)
        if r is not None:
            feats[t], raw[t] = r[0], (r[1], r[2])
    tau = m1["tau"]
    l1f = []
    for t in sorted(feats):
        win = L1.window(feats, t)
        if win is None:
            continue
        with torch.no_grad():
            p = torch.sigmoid(det(torch.tensor(win)[None], torch.tensor(stat)[None]))[0].numpy()
        b7, b14 = raw[t]
        l1f.append(dict(t=t.strftime("%Y-%m-%dT%H:%M"),
                        bt=pack(np.clip((np.nan_to_num(b7[sl], nan=270) - 260) * 3, 0, 255)),
                        prob=pack(np.clip(p[sl] * 255, 0, 255)),
                        ctx=pack(L1.contextual_rule(b7, b14)[sl] > 0.5),
                        fix=pack(L1.fixed_rule(b7, b14)[sl] > 0.5)))
    li, ci = gr.index([36.38], [128.60])
    l1 = dict(H=int(ys.max() - ys.min() + 1), W=int(xs.max() - xs.min() + 1), tau=tau, frames=l1f,
              ign=[int(li[0] - ys.min()), int(ci[0] - xs.min())], metrics=m1)
    out = dict(ignition="2025-03-22T02:25", l1=l1, l2=l2, l2metrics=m2,
               generated=datetime.now().strftime("%Y-%m-%d %H:%M"))
    d = ROOT / "dashboard"
    d.mkdir(exist_ok=True)
    (d / "data.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"frames L2 {len(frames)}, L1 {len(l1f)}, size {(d / 'data.json').stat().st_size / 1e6:.2f}MB")


if __name__ == "__main__":
    main()
