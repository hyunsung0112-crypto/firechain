"""실데이터 Layer 2: 산불 확산 예측 — 2025년 3월 의성 산불 평가.

커리큘럼 4단계
  1~3: 합성 시뮬레이터 (균질 → 이질 지형 → 전체 변동), 합성 1시간 = 실제 6시간으로 시간 척도 맞춤
  4  : 실제 위성 관측 경계 — 2019~2025 봄철 한국(·북한) 산불 FIRMS VIIRS 발자국 (의성 제외)
등각 예측: 보정용 산불 사건(학습 미사용)으로 80/90/95% 외곽 경계 보정 → 의성에서 커버리지 검증
검증: 의성 시간별 FIRMS 발자국 + Sentinel-2 dNBR 최종 연소 지역
사용: python scripts/real_layer2.py
"""
import json
import math
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from firechain import events as E          # noqa: E402
from firechain import real as R            # noqa: E402
from firechain import world as W           # noqa: E402
from firechain.spread import SpreadNet     # noqa: E402
from firechain.world import dilate         # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs"
HZ = [12, 24, 36, 48]             # 예측 지평 (시간) — VIIRS 통과 간격(~12h)에 맞춤
HIST = [24, 12, 6, 0]             # 과거 관측 시점 (시간 전)
SYN_H = 6                         # 합성 1시간 = 실제 6시간
MAX_KMH = 8.0                     # 확산 속도 상한 (의성 최고 기록 약 8.2km/h)
PATCH = 64
LEVELS = (0.8, 0.9, 0.95)


def log(*a):
    print(*a, flush=True)


# ---------------- 자료 ----------------
def synth_samples(rng, stage, n):
    out = []
    for _ in range(n):
        w = W.make_world(rng, stage)
        run = W.simulate_fire(w, rng, 18, central=True)
        oh = np.eye(4, dtype=np.float32)[w.fuel].transpose(2, 0, 1)
        stat = np.concatenate([oh, w.elev[None], w.humidity[None], np.full((1, W.N, W.N), w.wind[0]),
                               np.full((1, W.N, W.N), w.wind[1])]).astype(np.float32)
        for t in rng.choice(np.arange(4, 10), 3, replace=False):
            out.append(dict(hist=np.stack([run.burned[t - o // SYN_H] for o in HIST]).astype(np.float32),
                            tgt=np.stack([run.burned[t + h // SYN_H] for h in HZ]).astype(np.float32),
                            tmask=np.ones(4, np.float32), stat=stat, wind=w.wind.astype(np.float32),
                            radii=np.array([W.MAX_CELLS_PER_HOUR * h // SYN_H for h in HZ])))
    return out


def event_series(ev):
    g = E.EvGrid(ev["bbox"])
    times, Fp = E.footprints(ev, g)
    return dict(ev=ev, g=g, times=times, F=Fp, st=E.static_inputs(g, ev["id"]), w=E.weather(ev))


def event_sample(es, t):
    times, Fp = es["times"], es["F"]
    hist = np.stack([E.footprint_at(times, Fp, t - timedelta(hours=o)) for o in HIST])
    if not hist[-1].any():
        return None
    tg = [E.target_at(times, Fp, t + timedelta(hours=h)) for h in HZ]
    if all(x is None for x in tg):
        return None
    rh, u, v = E.weather_window(es["w"], t, 24)
    H, Wd = hist.shape[1:]
    wy, wx = -v / 10, u / 10                 # 격자: 행=남쪽, 열=동쪽
    stat = np.concatenate([es["st"], np.full((1, H, Wd), rh), np.full((1, H, Wd), wy),
                           np.full((1, H, Wd), wx)]).astype(np.float32)
    return dict(hist=hist.astype(np.float32),
                tgt=np.stack([x if x is not None else np.zeros((H, Wd), bool) for x in tg]).astype(np.float32),
                tmask=np.array([x is not None for x in tg], np.float32), stat=stat,
                wind=np.array([wy, wx], np.float32),
                radii=np.array([int(MAX_KMH * h / E.CELL_KM) for h in HZ]), t=t)


def crop(s, rng, n):
    """화재 경계 주변 64×64 패치 (격자가 작으면 비연소로 채움)."""
    H, Wd = s["hist"].shape[1:]
    ph, pw = max(0, PATCH - H), max(0, PATCH - Wd)
    pad = lambda a, v=0: np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, ph), (0, pw)], constant_values=v)
    hist, tgt, stat = pad(s["hist"]), pad(s["tgt"]), pad(s["stat"])
    stat[0, H:, :] = 1; stat[0, :, Wd:] = 1
    edge = np.argwhere(dilate(hist[-1] > 0, 1) & ~(hist[-1] > 0)) if hist[-1].any() else np.argwhere(np.ones_like(hist[-1]))
    out = []
    for _ in range(n):
        cy, cx = edge[rng.integers(len(edge))]
        y0 = int(np.clip(cy - PATCH // 2 + rng.integers(-12, 13), 0, hist.shape[1] - PATCH))
        x0 = int(np.clip(cx - PATCH // 2 + rng.integers(-12, 13), 0, hist.shape[2] - PATCH))
        sl = (slice(None), slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
        out.append(dict(hist=hist[sl], tgt=tgt[sl], stat=stat[sl], tmask=s["tmask"], wind=s["wind"], radii=s["radii"]))
    return out


def collate(ss):
    return {k: torch.tensor(np.stack([s[k] for s in ss])) for k in ("hist", "tgt", "tmask", "stat", "wind", "radii")}


# ---------------- 학습 ----------------
_cache = {}


def loss_fn(logits, b):
    cur, tgt = b["hist"][:, -1:], b["tgt"]
    tm = b["tmask"][:, :, None, None]
    w = (1 + 4 * tgt * (1 - cur)) * tm
    bce = (F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(logits)
    g, gt = p * (1 - cur), tgt * (1 - cur)
    dice = 1 - (2 * (g * gt).sum((2, 3)) + 1) / (g.sum((2, 3)) + gt.sum((2, 3)) + 1)
    dice = (dice * b["tmask"]).sum() / b["tmask"].sum().clamp(min=1)
    mono = F.relu(cur - p[:, :1]).mean() + F.relu(p[:, :-1] - p[:, 1:]).mean()
    tv = (p[..., 1:, :] - p[..., :-1, :]).abs().mean() + (p[..., 1:] - p[..., :-1]).abs().mean()
    ceil = p.new_zeros(())
    for i in range(p.shape[0]):
        for k in range(p.shape[1]):
            r = int(b["radii"][i, k])
            if r < PATCH // 2:          # 패치보다 큰 상한은 구속력 없음
                reach = F.max_pool2d(cur[i:i + 1], 2 * r + 1, 1, r)
                ceil = ceil + (p[i, k] * (1 - reach[0, 0])).mean() / p.shape[0]
    H, Wd = p.shape[-2:]
    if (H, Wd) not in _cache:
        _cache[(H, Wd)] = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(Wd, dtype=torch.float32),
                                         indexing="ij")
    YY, XX = _cache[(H, Wd)]
    gr = F.relu(p[:, -1] - cur[:, 0])
    gm, cm = gr.sum((1, 2)) + 1e-6, cur[:, 0].sum((1, 2)) + 1e-6
    d = torch.stack([(gr * YY).sum((1, 2)) / gm - (cur[:, 0] * YY).sum((1, 2)) / cm,
                     (gr * XX).sum((1, 2)) / gm - (cur[:, 0] * XX).sum((1, 2)) / cm], 1)
    sp = b["wind"].norm(dim=1)
    wind = (F.relu(-(d * b["wind"] / (sp[:, None] + 1e-6)).sum(1)) * sp).mean() / H
    return bce + 0.5 * dice + mono + 0.05 * tv + 2 * ceil + 0.5 * wind


def train(model, opt, data, epochs, rng, name, bs=16):
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(data))
        tot = 0.0
        for i in range(0, len(data), bs):
            b = collate([data[j] for j in perm[i:i + bs]])
            if rng.random() < 0.5:                       # 좌우 반전 (바람 x 성분도 반전)
                for k in ("hist", "tgt", "stat"):
                    b[k] = b[k].flip(-1)
                b["stat"][:, 7] *= -1; b["wind"][:, 1] *= -1
            if rng.random() < 0.5:                       # 상하 반전
                for k in ("hist", "tgt", "stat"):
                    b[k] = b[k].flip(-2)
                b["stat"][:, 6] *= -1; b["wind"][:, 0] *= -1
            loss = loss_fn(model(b["hist"], b["stat"]), b)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b["hist"])
        log(f"    [{name}] epoch {ep + 1}/{epochs} loss={tot / len(data):.4f}")
    model.eval()


@torch.no_grad()
def predict(model, s):
    b = collate([s])
    return torch.sigmoid(model(b["hist"], b["stat"]))[0].numpy()


# ---------------- 평가 ----------------
def growth_counts(pred, s, k):
    cur = s["hist"][-1] > 0.5
    gt, gp = (s["tgt"][k] > 0.5) & ~cur, pred & ~cur
    return int((gt & gp).sum()), int((~gt & gp).sum()), int((gt & ~gp).sum())


def f1_of(c):
    tp, fp, fn = c
    return 2 * tp / max(2 * tp + fp + fn, 1)


def evaluate(samples, preds_fn):
    res = []
    for k in range(len(HZ)):
        c = np.zeros(3, int)
        for s in samples:
            if s["tmask"][k]:
                c += growth_counts(preds_fn(s, k), s, k)
        res.append(round(f1_of(c), 4))
    return res


def dil_pred(s, r):
    cur = s["hist"][-1] > 0.5
    return cur | (dilate(cur, r) & (s["stat"][0] < 0.9))


def main():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    log("[1] 산불 사건 추출")
    evs = [e for e in E.detect_events(R.firms_points()) if e["n"] >= 60]
    test_ev = next(e for e in evs if e["t0"].year == 2025 and abs(e["lat"] - 36.43) < 0.3)
    others = [e for e in evs if e is not test_ev]
    order = rng.permutation(len(others))
    cal_ev = [others[i] for i in order[: max(4, len(others) // 3)]]
    tr_ev = [others[i] for i in order[max(4, len(others) // 3):]]
    log(f"    학습 {len(tr_ev)}개 / 등각 보정 {len(cal_ev)}개 / 평가 1개 (의성 {test_ev['id']})")

    def full_samples(evl):
        out = []
        for e in evl:
            es = event_series(e)
            for t in es["times"]:
                s = event_sample(es, t)
                if s is not None:
                    out.append(s)
        return out

    tr_full, cal_full = full_samples(tr_ev), full_samples(cal_ev)
    es_u = event_series(test_ev)
    te = [s for s in (event_sample(es_u, t) for t in es_u["times"]) if s is not None]
    real_tr = [c for s in tr_full for c in crop(s, rng, 3)]
    log(f"    실제 학습 패치 {len(real_tr)}개 (관측 시점 {len(tr_full)}), 보정 시점 {len(cal_full)}, 의성 평가 시점 {len(te)}")

    log("[2] 커리큘럼 학습")
    model = SpreadNet(cstat=8)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for st, n, ep in ((1, 80, 3), (2, 80, 3), (3, 120, 4)):
        train(model, opt, synth_samples(rng, st, n), ep, rng, f"{st}:합성")
    for gparam in opt.param_groups:
        gparam["lr"] = 1e-3
    train(model, opt, real_tr, 12, rng, "4:위성 관측경계")

    log("[3] 등각 보정 (학습 미사용 사건)")
    thr = {lv: [] for lv in LEVELS}
    cal_p = [predict(model, s) for s in cal_full]
    for k in range(len(HZ)):
        sc = np.concatenate([1 - p[k][(s["tgt"][k] > 0.5) & (s["hist"][-1] < 0.5)]
                             for p, s in zip(cal_p, cal_full) if s["tmask"][k]] or [np.array([0.5])])
        n = len(sc)
        for lv in LEVELS:
            thr[lv].append(float(1 - np.quantile(sc, min(math.ceil((n + 1) * lv) / n, 1.0), method="higher")))

    log("[4] 의성 평가")
    te_p = [predict(model, s) for s in te]
    pidx = {id(s): p for s, p in zip(te, te_p)}
    radii = []
    for k in range(len(HZ)):
        best = max(range(0, 41, 2), key=lambda r: f1_of(sum((np.array(growth_counts(dil_pred(s, r), s, k))
                                                            for s in tr_full if s["tmask"][k]), np.zeros(3, int))))
        radii.append(best)
    M = dict(horizons_h=HZ, n_train_events=len(tr_ev), n_cal_events=len(cal_ev), n_eval_times=len(te),
             dilation_radii_cells=radii, conformal_thresholds={str(k): v for k, v in thr.items()})
    M["growth_f1"] = dict(
        firechain=evaluate(te, lambda s, k: pidx[id(s)][k] >= 0.5),
        tuned_dilation=evaluate(te, lambda s, k: dil_pred(s, radii[k])),
        persistence=evaluate(te, lambda s, k: s["hist"][-1] > 0.5))
    cov = {}
    for lv in LEVELS:
        cv, ar = [], []
        for k in range(len(HZ)):
            hit = tot = a = at = 0
            for s in te:
                if not s["tmask"][k]:
                    continue
                cur = s["hist"][-1] > 0.5
                g = (s["tgt"][k] > 0.5) & ~cur
                o = cur | (pidx[id(s)][k] >= thr[lv][k])
                hit += int((o & g).sum()); tot += int(g.sum()); a += int(o.sum()); at += int((s["tgt"][k] > 0.5).sum())
            cv.append(round(hit / max(tot, 1), 3)); ar.append(round(a / max(at, 1), 2))
        cov[str(lv)] = dict(coverage=cv, area_ratio=ar)
    M["conformal_uiseong"] = cov

    # Sentinel-2 최종 연소 지역 대비 (진화 3/28 08 UTC) — 3/26 08 UTC 직전 관측에서 +48h
    s2 = np.nan_to_num(E.s2_burned(es_u["g"])) > 0.3
    t48 = max((s for s in te if s["t"] <= es_u["times"][0].replace(day=26, hour=8, minute=0)), key=lambda s: s["t"])
    iou = lambda a, b: round(float((a & b).sum() / max((a | b).sum(), 1)), 3)
    M["sentinel2_iou"] = dict(firms_final_footprint=iou(es_u["F"][-1], s2),
                              firechain_48h=iou(pidx[id(t48)][3] >= 0.5, s2),
                              tuned_dilation_48h=iou(dil_pred(t48, radii[3]), s2),
                              persistence_48h=iou(t48["hist"][-1] > 0.5, s2), from_time=str(t48["t"]))
    log("    신규 확산 F1 (지평 " + "/".join(f"{h}h" for h in HZ) + ")")
    for k, v in M["growth_f1"].items():
        log(f"      {k:15s} {v}")
    for lv, v in cov.items():
        log(f"    등각 {float(lv):.0%} → 의성 커버리지 {v['coverage']}  (면적비 {v['area_ratio']})")
    log(f"    Sentinel-2 IoU: {M['sentinel2_iou']}")

    OUT.mkdir(exist_ok=True)
    (OUT / "real_layer2_metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), OUT / "real_layer2_spreadnet.pt")
    figure(es_u, te, pidx, thr, M, s2)
    log(f"완료 → {OUT / 'real_layer2.png'}")


def figure(es, te, pidx, thr, M, s2):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    k = HZ.index(24)
    cand = [s for s in te if s["tmask"][k] and "2025-03-24" <= str(s["t"])[:10] <= "2025-03-25"]
    s = max(cand or [s for s in te if s["tmask"][k]], key=lambda x: (x["tgt"][k] > 0.5).sum() - (x["hist"][-1] > 0.5).sum())
    g = es["g"]
    ext = [g.lon[0], g.lon[-1], g.lat[-1], g.lat[0]]
    a = ax[0, 0]
    a.imshow(s["stat"][3], cmap="Greens", alpha=0.6, extent=ext, vmin=0, vmax=1.5, aspect="auto")
    a.contour(g.lon, g.lat, s["hist"][-1], [0.5], colors="red", linewidths=2)
    for lv, ls in zip(LEVELS, [":", "--", "-"]):
        a.contour(g.lon, g.lat, (s["hist"][-1] > 0.5) | (pidx[id(s)][k] >= thr[lv][k]), [0.5], colors="orange",
                  linestyles=ls, linewidths=1)
    a.contour(g.lon, g.lat, pidx[id(s)][k], [0.5], colors="blue", linewidths=1.5)
    a.contour(g.lon, g.lat, s["tgt"][k], [0.5], colors="black", linewidths=1.5)
    wy, wx = s["wind"]
    a.arrow(g.lon[8], g.lat[8], wx * 0.08, -wy * 0.08, color="k", head_width=0.02)
    a.set_title(f"(a) {s['t']:%m-%d %H:%M} UTC → +24h  빨강=현재 관측, 파랑=예측,\n주황=등각 80/90/95%, 검정=실제(+24h FIRMS), 녹색=산림비율")
    a = ax[0, 1]
    x = np.arange(len(HZ))
    for i, (key, lab, c) in enumerate([("firechain", "FireChain", "#2a7de1"), ("tuned_dilation", "확산반경 맞춤 팽창", "#e19a2a"),
                                       ("persistence", "지속(변화 없음)", "#aaaaaa")]):
        a.bar(x + (i - 1) * 0.27, M["growth_f1"][key], 0.27, label=lab, color=c)
    a.set_xticks(x, [f"+{h}h" for h in HZ]); a.set_ylabel("신규 확산 영역 F1"); a.legend()
    a.set_title("(b) 의성 산불 확산 예측 정확도 (학습 미사용)")
    a = ax[1, 0]
    for lv, c in zip(LEVELS, ["#9ecae1", "#4292c6", "#08519c"]):
        a.plot([f"+{h}h" for h in HZ], M["conformal_uiseong"][str(lv)]["coverage"], "-o", color=c, label=f"목표 {lv:.0%}")
        a.axhline(lv, color=c, ls=":", lw=1)
    a.set_ylim(0, 1.02); a.set_ylabel("실제 신규 연소 픽셀 포함률"); a.legend()
    a.set_title("(c) 등각 예측 경계의 커버리지 (의성)")
    a = ax[1, 1]
    obs_t = [s_["t"] for s_ in te]
    a.plot(obs_t, [(s_["hist"][-1] > 0.5).sum() * 0.25 for s_ in te], "k-o", ms=3, label="관측 면적 (FIRMS)")
    pt, pa = [], []
    for s_ in te:
        if s_["tmask"][k]:
            pt.append(s_["t"] + timedelta(hours=24)); pa.append((pidx[id(s_)][k] >= 0.5).sum() * 0.25)
    a.plot(pt, pa, "-o", color="#2a7de1", ms=3, label="24시간 전 예측 면적")
    a.axhline(s2.sum() * 0.25, color="green", ls="--", label="Sentinel-2 최종 연소 면적")
    a.set_ylabel("km²"); a.legend(); a.tick_params(axis="x", rotation=30)
    si = M["sentinel2_iou"]
    a.set_title(f"(d) 연소 면적 추이 · Sentinel-2 IoU: FIRMS {si['firms_final_footprint']}, 48h예측 {si['firechain_48h']}")
    fig.suptitle("FireChain Layer 2 실데이터 — 2025년 3월 의성 산불 확산 예측", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "real_layer2.png", dpi=105)


if __name__ == "__main__":
    main()
