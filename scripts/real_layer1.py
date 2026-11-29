"""실데이터 Layer 1: GK-2A 1시간 시퀀스 ConvLSTM 화재 감지 — 2025년 3월 한반도.

학습: 3/22~3/26 VIIRS 통과 시각 라벨 (의성 평가 영역 제외)
검증: 3/27~3/28 (의성 제외) → 임계값 선택
평가: 의성 산불 영역 (학습에 전혀 쓰지 않음) — 픽셀 정확도, 발화 후 감지 지연
사용: python scripts/real_layer1.py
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
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, median_filter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from firechain import real as R                       # noqa: E402
from firechain.detect import FireDetector, T_WIN      # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs"
P = 48
VAL_FROM = datetime(2025, 3, 27)


def log(*a):
    print(*a, flush=True)


def hours(t0, t1, step=60):
    t, out = t0, []
    while t <= t1:
        out.append(t)
        t += timedelta(minutes=step)
    return out


def window(feats, t, last=None):
    """t 시각에서 끝나는 1시간 간격 T_WIN 프레임 (last가 있으면 마지막 프레임을 10분 자료로 교체)."""
    base = t.replace(minute=0)
    ts = [base - timedelta(hours=k) for k in range(T_WIN - 1, -1, -1)]
    if last is not None:
        ts = ts[1:]
    fr = [feats.get(x) for x in ts]
    if any(f is None for f in fr):
        return None
    if last is not None:
        fr.append(last)
    return np.stack(fr)


def fixed_rule(b7, b14):
    return ((b7 > 320) & (b7 - b14 > 12)).astype(np.float32)


def contextual_rule(b7, b14):
    btd = b7 - b14
    d7 = b7 - median_filter(np.nan_to_num(b7, nan=280), 7)
    dd = btd - median_filter(np.nan_to_num(btd, nan=0), 7)
    return ((d7 > 6) & (dd > 4) & (b7 > 295)).astype(np.float32)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    g = R.Grid()
    stat = R.static_layers(g)
    land = stat[6] > 0
    ubox = g.box_mask(R.UISEONG_BOX)
    pts = R.firms_points()
    labels = R.label_frames(g, pts)

    log("[1] GK-2A 프레임 로드 (1시간 간격)")
    feats, raw = {}, {}
    for t in hours(datetime(2025, 3, 21, 20), datetime(2025, 3, 28, 12)):
        r = R.features(t, g)
        if r is not None:
            feats[t], raw[t] = r[0], (r[1], r[2])
    log(f"    {len(feats)}개 프레임")

    lab_hours = [h for h in sorted(labels) if window(feats, h) is not None]
    tr_h = [h for h in lab_hours if h < VAL_FROM]
    va_h = [h for h in lab_hours if h >= VAL_FROM]
    ignore = {h: binary_dilation(labels[h], iterations=1) & ~labels[h] for h in lab_hours}

    # ---------- 학습 패치 (의성 영역과 겹치는 패치 제외) ----------
    H, W = g.shape
    X, S, Y, M = [], [], [], []
    for h in tr_h:
        win = window(feats, h)
        pos = np.argwhere(labels[h] & ~ubox)
        cands = [pos[i] for i in rng.choice(len(pos), min(20, len(pos)), replace=False)] if len(pos) else []
        lp = np.argwhere(land)
        cands += [lp[i] for i in rng.choice(len(lp), 8, replace=False)]
        for cy, cx in cands:
            y0 = int(np.clip(cy - P // 2 + rng.integers(-10, 11), 0, H - P))
            x0 = int(np.clip(cx - P // 2 + rng.integers(-10, 11), 0, W - P))
            sl = (slice(y0, y0 + P), slice(x0, x0 + P))
            if ubox[sl].any():
                continue
            X.append(win[:, :, sl[0], sl[1]]); S.append(stat[:, sl[0], sl[1]])
            Y.append(labels[h][sl]); M.append(~ignore[h][sl])
    X, S = torch.tensor(np.array(X)), torch.tensor(np.array(S))
    Y, M = torch.tensor(np.array(Y), dtype=torch.float32), torch.tensor(np.array(M), dtype=torch.float32)
    log(f"[2] 학습 패치 {len(X)}개 (라벨 시각 {len(tr_h)}개, 양성 픽셀 {int(Y.sum())}개), 검증 시각 {len(va_h)}개")

    model = FireDetector(cdyn=8, cstat=7, ch=16)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    EP = 60
    for ep in range(EP):
        perm = torch.randperm(len(X))
        tot = 0.0
        model.train()
        for i in range(0, len(X), 16):
            idx = perm[i:i + 16]
            x, s, y, m = X[idx], S[idx], Y[idx], M[idx]
            if rng.random() < 0.5:
                x, s, y, m = x.flip(-1), s.flip(-1), y.flip(-1), m.flip(-1)
            if rng.random() < 0.5:
                x, s, y, m = x.flip(-2), s.flip(-2), y.flip(-2), m.flip(-2)
            l = F.binary_cross_entropy_with_logits(model(x, s), y, pos_weight=torch.tensor(50.0), reduction="none")
            loss = (l * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if (ep + 1) % 10 == 0:
            log(f"    epoch {ep + 1}/{EP} loss={tot / len(X):.4f}")
    model.eval()

    st = torch.tensor(stat)[None]

    @torch.no_grad()
    def prob(win):
        return torch.sigmoid(model(torch.tensor(win)[None], st))[0].numpy()

    def pixel_scores(hs, region):
        ys, ps, fx, cx = [], [], [], []
        for h in hs:
            ok = region & land & ~ignore[h]
            ys.append(labels[h][ok]); ps.append(prob(window(feats, h))[ok])
            b7, b14 = raw[h]
            fx.append(fixed_rule(b7, b14)[ok]); cx.append(contextual_rule(b7, b14)[ok])
        return [np.concatenate(v) for v in (ys, ps, fx, cx)]

    def f1(y, p):
        tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
        return float(2 * tp / max(2 * tp + fp + fn, 1)), int(tp), int(fp), int(fn)

    # ---------- 임계값: 화재 없는 육지에서 프레임 오경보율 ≤ 10% (의성 영역 제외, 학습·검증 시각) ----------
    allp = R.firms_points(("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP", "MODIS_SP"))
    eval_t = [t for t in sorted(feats) if window(feats, t) is not None]
    bg = {}
    for t in eval_t:      # 화재 없는 배경 = ±12시간 내 어떤 FIRMS 화재점에서도 10km(5픽셀) 이상 떨어진 육지
        m = np.zeros(g.shape, bool)
        near = [p for p in allp if abs((p[0] - t).total_seconds()) <= 12 * 3600]
        if near:
            li, ci = g.index([p[1] for p in near], [p[2] for p in near])
            ok = (li >= 0) & (li < H) & (ci >= 0) & (ci < W)
            m[li[ok], ci[ok]] = True
        bg[t] = land & ~binary_dilation(m, iterations=5)
    pmax = {t: prob(window(feats, t)) for t in eval_t}
    def fa_rate(tau_, region):
        return float(np.mean([(pmax[t][bg[t] & region] > tau_).any() for t in eval_t]))
    # 동일 오경보율 비교: 의성 밖에서 문맥 임계값과 같은(이하) 배경 오경보율이 되는 최소 τ
    fa_ctx_out = float(np.mean([(contextual_rule(*raw[t])[bg[t] & ~ubox] > 0.5).any() for t in eval_t]))
    taus = np.concatenate([np.linspace(0.05, 0.99, 95), np.linspace(0.991, 0.9999, 30)])
    tau = next((float(t) for t in taus if fa_rate(t, ~ubox) <= fa_ctx_out), 0.9999)
    yv, pv, _, _ = pixel_scores(va_h, ~ubox)
    log(f"[3] 임계값 τ={tau:.4f}: 의성 밖 배경 오경보율 ConvLSTM {fa_rate(tau, ~ubox):.1%} "
        f"≤ 문맥 임계값 {fa_ctx_out:.1%}, 검증 F1={f1(yv, pv > tau)[0]:.3f}")
    fa_bg = {"convlstm": fa_rate(tau, ubox)}
    for k, rule in (("contextual", contextual_rule), ("fixed_threshold", fixed_rule)):
        fa_bg[k] = float(np.mean([(rule(*raw[t])[bg[t] & ubox] > 0.5).any() for t in eval_t]))

    # ---------- 의성 영역 픽셀 평가 ----------
    ue_h = [h for h in lab_hours if h >= R.IGNITION_UTC]
    yu, pu, fu, cu = pixel_scores(ue_h, ubox)
    M_ = dict(tau=tau, n_train_patches=len(X), train_hours=len(tr_h), val_hours=len(va_h),
              uiseong_eval_hours=len(ue_h), uiseong_pos_pixels=int(yu.sum()))
    M_["uiseong_pixel"] = {
        "convlstm": dict(auc=float(roc_auc_score(yu, pu)), f1=f1(yu, pu > tau)),
        "contextual": dict(f1=f1(yu, cu > 0.5)),
        "fixed_threshold": dict(f1=f1(yu, fu > 0.5))}
    log(f"[4] 의성 픽셀 평가 (VIIRS 라벨 {len(ue_h)}개 시각, 양성 {int(yu.sum())}픽셀)")
    for k, v in M_["uiseong_pixel"].items():
        log(f"    {k:16s} " + " ".join(f"{a}={b if not isinstance(b, float) else round(b, 3)}" for a, b in v.items()))

    # ---------- 발화 후 감지 지연 ----------
    upts = [p for p in pts if R.UISEONG_BOX["lat"][0] <= p[1] <= R.UISEONG_BOX["lat"][1]
            and R.UISEONG_BOX["lon"][0] <= p[2] <= R.UISEONG_BOX["lon"][1] and p[0] >= R.IGNITION_UTC]
    first_day = [p for p in upts if p[0] < R.IGNITION_UTC + timedelta(hours=24)]
    clat, clon = np.mean([p[1] for p in first_day]), np.mean([p[2] for p in first_day])
    dist = np.hypot((g.lat - clat) * 111.0, (g.lon - clon) * 111.0 * math.cos(math.radians(clat)))
    region = dist <= 15
    pre = [t for t in feats if t < R.IGNITION_UTC and window(feats, t) is not None]

    def det_maps(t, win, b7, b14):
        return dict(convlstm=prob(win) > tau, contextual=contextual_rule(b7, b14) > 0.5,
                    fixed_threshold=fixed_rule(b7, b14) > 0.5)

    fa = {k: 0 for k in ("convlstm", "contextual", "fixed_threshold")}
    for t in pre:
        for k, m in det_maps(t, window(feats, t), *raw[t]).items():
            fa[k] += int((m & ubox).any())
    first, first10 = {}, {}
    for t in sorted(x for x in feats if x >= R.IGNITION_UTC and window(feats, x) is not None):
        for k, m in det_maps(t, window(feats, t), *raw[t]).items():
            if k not in first and (m & region).any():
                first[k] = t
    for t in hours(datetime(2025, 3, 22, 2, 30), datetime(2025, 3, 22, 5, 0), 10):   # 10분 자료
        r = R.features(t, g)
        if r is None:
            continue
        win = window(feats, t, last=r[0]) if t.minute else window(feats, t)
        if win is None:
            continue
        for k, m in det_maps(t, win, r[1], r[2]).items():
            if k not in first10 and (m & region).any():
                first10[k] = t
    firms_all = R.firms_points(("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP", "MODIS_SP"))
    for src in ("MODIS_SP", "VIIRS"):
        ts = [p[0] for p in firms_all if src.split("_")[0] in p[3] and p[0] >= R.IGNITION_UTC
              and dist[np.clip(g.index(p[1], p[2])[0], 0, H - 1), np.clip(g.index(p[1], p[2])[1], 0, W - 1)] <= 15]
        if ts:
            first[f"FIRMS_{src}"] = min(ts)
    lat_h = lambda t: round((t - R.IGNITION_UTC).total_seconds() / 3600, 2)
    M_["latency_h_hourly"] = {k: lat_h(v) for k, v in first.items()}
    M_["latency_h_10min"] = {k: lat_h(v) for k, v in first10.items()}
    M_["pre_ignition_false_alarm_frames"] = {k: f"{v}/{len(pre)}" for k, v in fa.items()}
    M_["uiseong_background_false_alarm_rate"] = fa_bg
    M_["fire_region"] = dict(lat=round(float(clat), 3), lon=round(float(clon), 3), radius_km=15)
    log("[5] 의성 발화(02:25 UTC) 후 감지 지연 (시간)")
    log(f"    1시간 자료: {M_['latency_h_hourly']}")
    log(f"    10분 자료 : {M_['latency_h_10min']}")
    log(f"    발화 전 오경보 프레임: {M_['pre_ignition_false_alarm_frames']}")
    log(f"    의성 영역 배경 오경보율 (전체 {len(eval_t)}프레임): " + str({k: round(v, 3) for k, v in fa_bg.items()}))

    OUT.mkdir(exist_ok=True)
    (OUT / "real_layer1_metrics.json").write_text(json.dumps(M_, ensure_ascii=False, indent=2, default=str),
                                                  encoding="utf-8")
    figure(g, feats, raw, prob, window, tau, ubox, region, first, first10, upts, M_)
    torch.save(model.state_dict(), OUT / "real_layer1_convlstm.pt")
    log(f"완료 → {OUT / 'real_layer1.png'}")


def figure(g, feats, raw, prob, window, tau, ubox, region, first, first10, upts, M_):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))
    ys, xs = np.where(ubox)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    t = first.get("convlstm", R.IGNITION_UTC.replace(minute=0) + timedelta(hours=2))
    a = ax[0]
    a.imshow(raw[t][0][sl], cmap="inferno", vmin=270, vmax=340)
    a.contour(prob(window(feats, t))[sl], levels=[tau], colors="cyan", linewidths=1.5)
    a.contour(region[sl], levels=[0.5], colors="white", linestyles=":", linewidths=1)
    li, ci = g.index([p[1] for p in upts], [p[2] for p in upts])
    a.scatter(ci - xs.min(), li - ys.min(), s=2, c="lime", alpha=0.3)
    a.set_title(f"(a) GK-2A 3.8μm {t:%m-%d %H:%M} UTC\n청록: ConvLSTM 감지, 녹색점: 이후 VIIRS 화재점")
    a = ax[1]
    names = {"convlstm": "FireChain ConvLSTM", "contextual": "문맥 임계값", "fixed_threshold": "고정 임계값",
             "FIRMS_MODIS_SP": "NASA MODIS (극궤도)", "FIRMS_VIIRS": "NASA VIIRS (극궤도)"}
    keys = [k for k in names if k in first]
    vals = [(first[k] - R.IGNITION_UTC).total_seconds() / 3600 for k in keys]
    a.barh(range(len(keys)), vals, color=["#2a7de1" if k == "convlstm" else "#aaaaaa" for k in keys])
    for i, k in enumerate(keys):
        s = f"{vals[i]:.1f}h"
        if k in first10:
            s += f"  (10분 자료: {(first10[k] - R.IGNITION_UTC).total_seconds() / 3600:.2f}h)"
        a.text(vals[i] + 0.2, i, s, va="center", fontsize=9)
    a.set_yticks(range(len(keys)), [names[k] for k in keys]); a.invert_yaxis()
    a.set_xlabel("발화(3/22 02:25 UTC) 후 첫 감지까지 시간"); a.set_xlim(0, max(vals) * 1.45)
    a.set_title("(b) 의성 산불 감지 지연 (반경 15km)")
    a = ax[2]
    up = M_["uiseong_pixel"]
    ks = ["convlstm", "contextual", "fixed_threshold"]
    a.bar(range(3), [up[k]["f1"][0] for k in ks], color=["#2a7de1", "#aaaaaa", "#aaaaaa"])
    a.set_xticks(range(3), [names[k] for k in ks]); a.set_ylabel("픽셀 F1 (VIIRS 기준)")
    a.set_title(f"(c) 의성 영역 픽셀 정확도 (학습 미사용)\nConvLSTM AUC={up['convlstm']['auc']:.3f}")
    fig.suptitle("FireChain Layer 1 실데이터 — 천리안 2A호 · 2025년 3월 의성 산불", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "real_layer1.png", dpi=110)


if __name__ == "__main__":
    main()
