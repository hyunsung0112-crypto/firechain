"""실데이터 Layer 1 v2: 사계절 천리안 2A호로 ConvLSTM 감지 모델 재학습.

자료: scripts/fetch_gk2a_train.py 가 고른 2023-02 ~ 2025-12 라벨 시각 (낮·밤, 사계절, 공식 산불 포함)
      + 기존 2025년 3월 1주일 (의성 산불 영역·기간은 평가용으로 제외)
라벨: NASA VIIRS 화재점 (상시 열원 칸은 손실에서 제외)
학습 패치: 화재 주변 + 무작위 육지 + '뜨거운데 불 아닌' 화소 주변(어려운 음성: 맨땅·햇빛 반사)
임계값: 검증 시각에서 남한 육지 배경 오탐 화소 수가 기상청 방식 재현(연속 확인)과 같아지는 τ
         → 같은 오탐 수준에서 탐지율을 비교할 수 있게
평가: scripts/eval_detection_2026.py (2026년 공식 산불, 학습에 쓰지 않음)
출력: outputs/real_layer1_v2_convlstm.pt, outputs/real_layer1_v2_metrics.json
함수(setup·collect·train·evaluate)는 scripts/self_improve.py 가 재사용.
"""
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E              # noqa: E402
from firechain import kma_ff as K              # noqa: E402
from firechain import real as R                # noqa: E402
from firechain.detect import FireDetector, T_WIN  # noqa: E402
from firechain.notify import in_south_korea    # noqa: E402

OUT = ROOT / "outputs"
P = 48
UISEONG_PERIOD = (datetime(2025, 3, 21), datetime(2025, 4, 6))
SP = ("VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_SP")
NRT = ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT")


def log(*a):
    print(*a, flush=True)


def setup(sources=SP):
    g = R.Grid()
    H, W = g.shape
    stat = R.static_layers(g)
    land = stat[6] > 0
    allpts = R.firms_points(sources)
    persist = E.persistent_cells(R.firms_points())
    pts = [p for p in allpts if E.CELL_KEY(p) not in persist]
    excl = np.zeros(g.shape, bool)
    for i, j in persist:
        li, ci = g.index(33 + (i + 0.5) * 0.05, 124.5 + (j + 0.5) * 0.05)
        if 0 <= li < H and 0 <= ci < W:
            excl[max(0, li - 2):li + 3, max(0, ci - 2):ci + 3] = True
    return dict(g=g, stat=stat, land=land, south=np.vectorize(in_south_korea)(g.lat, g.lon) & land,
                ubox=g.box_mask(R.UISEONG_BOX), allpts=allpts, labels=R.label_frames(g, pts), excl=excl, near={})


def fire_free(c, t):
    """±12시간 안 어떤 FIRMS 화재점(상시 열원 포함)에서도 10km 이상 떨어진 육지."""
    if t not in c["near"]:
        g = c["g"]
        H, W = g.shape
        m = np.zeros(g.shape, bool)
        near = [p for p in c["allpts"] if abs((p[0] - t).total_seconds()) <= 12 * 3600]
        if near:
            li, ci = g.index([p[1] for p in near], [p[2] for p in near])
            ok = (li >= 0) & (li < H) & (ci >= 0) & (ci < W)
            m[li[ok], ci[ok]] = True
        c["near"][t] = c["land"] & ~binary_dilation(m, iterations=5) & ~c["excl"]
    return c["near"][t]


def collect(c, hours, is_val, rng):
    """라벨 시각 → 학습 패치(X,S,Y,M) + 검증 시각 목록. is_val(h, n): n = 사용 가능한 시각의 1부터 센 순번."""
    g, stat, land = c["g"], c["stat"], c["land"]
    H, W = g.shape
    fcache = {}

    def feat(t):
        if t not in fcache:
            fcache[t] = R.features(t, g)
        return fcache[t]

    usable, X, S, Y, M, val = [], [], [], [], [], []
    t_start = time.time()
    for n, h in enumerate(sorted(set(hours))):
        fr = [feat(h - timedelta(hours=k)) for k in range(T_WIN - 1, -1, -1)]
        for k in list(fcache):                      # 메모리: 현재 창에 쓰는 프레임만 유지
            if k < h - timedelta(hours=T_WIN):
                del fcache[k]
        if any(f is None for f in fr):
            continue
        usable.append(h)
        win = np.stack([f[0] for f in fr])
        lab = c["labels"].get(h, np.zeros(g.shape, bool))
        ign = (binary_dilation(lab, iterations=1) & ~lab) | c["excl"]
        if is_val(h, len(usable)):
            ks = K.detect(fr[-1][1], fr[-1][2], R.cos_sza(h, g.lat, g.lon), land, c["excl"])
            kp = K.detect(fr[-2][1], fr[-2][2], R.cos_sza(h - timedelta(hours=1), g.lat, g.lon), land, c["excl"])
            val.append(dict(h=h, win=win, kma=K.with_persistence(ks, kp), kma1=ks, lab=lab, bg=fire_free(c, h) & c["south"]))
            continue
        hide = c["ubox"] if UISEONG_PERIOD[0] <= h < UISEONG_PERIOD[1] else np.zeros(g.shape, bool)
        pos = np.argwhere(lab & ~hide)
        cands = [pos[i] for i in rng.choice(len(pos), min(12, len(pos)), replace=False)] if len(pos) else []
        lp = np.argwhere(land)
        cands += [lp[i] for i in rng.choice(len(lp), 6, replace=False)]
        a7 = win[-1, 6] * fire_free(c, h)                    # 어려운 음성: 불 없는 곳 중 3.8μm 이상치 상위
        hot = np.argsort(a7.ravel())[::-1][:200]
        cands += [np.unravel_index(hot[i], g.shape) for i in rng.choice(200, 4, replace=False)]
        for cy, cx in cands:
            y0 = int(np.clip(cy - P // 2 + rng.integers(-10, 11), 0, H - P))
            x0 = int(np.clip(cx - P // 2 + rng.integers(-10, 11), 0, W - P))
            sl = (slice(y0, y0 + P), slice(x0, x0 + P))
            if hide[sl].any():
                continue
            X.append(win[:, :, sl[0], sl[1]].astype(np.float16)); S.append(stat[:, sl[0], sl[1]])
            Y.append(lab[sl]); M.append(~ign[sl])
        if (n + 1) % 25 == 0:
            log(f"    {n + 1}/{len(set(hours))} ({(time.time() - t_start) / 60:.0f}분)")
    T = lambda a, dt=None: torch.tensor(np.array(a), dtype=dt) if dt else torch.tensor(np.array(a))
    return dict(X=T(X), S=T(S), Y=T(Y, torch.float32), M=T(M, torch.float32)), val, usable


def train(data, init, epochs, lr, rng, t_start=None):
    t_start = t_start or time.time()
    X, S, Y, M = data["X"], data["S"], data["Y"], data["M"]
    model = FireDetector(cdyn=8, cstat=7, ch=16)
    model.load_state_dict(torch.load(init))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        tot = 0.0
        model.train()
        for i in range(0, len(X), 16):
            idx = perm[i:i + 16]
            x, s, y, m = X[idx].float(), S[idx], Y[idx], M[idx]
            if rng.random() < 0.5:
                x, s, y, m = x.flip(-1), s.flip(-1), y.flip(-1), m.flip(-1)
            if rng.random() < 0.5:
                x, s, y, m = x.flip(-2), s.flip(-2), y.flip(-2), m.flip(-2)
            l = F.binary_cross_entropy_with_logits(model(x, s), y, pos_weight=torch.tensor(30.0), reduction="none")
            loss = (l * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        log(f"    epoch {ep + 1}/{epochs} loss={tot / len(X):.4f} ({(time.time() - t_start) / 60:.0f}분)")
    return model.eval()


def hits(c, maps, val):
    """VIIRS 화재 화소(남한, 상시 열원 제외) 중 2픽셀(4km) 안에 탐지가 있는 비율 — 화소 단위 탐지율."""
    tp = n = 0
    for m, v in zip(maps, val):
        lab = v["lab"] & c["south"] & ~c["excl"]
        if lab.any():
            d = binary_dilation(m, iterations=2)
            tp += int((lab & d).sum()); n += int(lab.sum())
    return round(tp / max(n, 1), 4), n


def evaluate(c, model, val, tau=None):
    """τ 없으면 배경 오탐을 기상청 재현(연속 확인)에 맞춰 고름. 반환: τ, 탐지율, 배경 오탐."""
    st = torch.tensor(c["stat"])[None]
    with torch.no_grad():
        probs = [torch.sigmoid(model(torch.tensor(v["win"])[None], st))[0].numpy() for v in val]
    kma_bg = float(np.mean([(v["kma"] & v["bg"]).sum() for v in val]))
    bgc = lambda t: float(np.mean([((p > t) & v["bg"]).sum() for p, v in zip(probs, val)]))
    if tau is None:
        taus = np.concatenate([np.linspace(0.3, 0.99, 70), np.linspace(0.991, 0.9999, 30)])
        tau = next((float(t) for t in taus if bgc(t) <= kma_bg), float(taus[-1]))
    return dict(tau=tau, hit=hits(c, [p > tau for p in probs], val)[0], bg=round(bgc(tau), 2),
                kma_hit=hits(c, [v["kma"] for v in val], val)[0], kma_bg=round(kma_bg, 2),
                kma1_hit=hits(c, [v["kma1"] for v in val], val)[0],
                kma1_bg=round(float(np.mean([(v["kma1"] & v["bg"]).sum() for v in val])), 2),
                n_val=len(val), n_pix=hits(c, [v["kma"] for v in val], val)[1])


def base_hours(c):
    sel = json.loads((OUT / "gk2a_train_selection.json").read_text(encoding="utf-8"))
    hours = [datetime.fromisoformat(s["hour"]) for s in sel]
    hours += [h for h in c["labels"] if datetime(2025, 3, 22) <= h < datetime(2025, 3, 29)]   # 기존 1주일
    return sorted(set(hours))


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    c = setup()
    hours = base_hours(c)
    log(f"[1] 라벨 시각 {len(hours)}개 → 6시간 영상 묶음 준비")
    t_start = time.time()
    data, val, usable = collect(c, hours, lambda h, n: n % 5 == 0, rng)
    months = sorted({h.month for h in usable})
    log(f"    사용 가능 {len(usable)}개 (월 {months}), 학습 패치 {len(data['X'])}, 검증 시각 {len(val)}, 양성 화소 {int(data['Y'].sum())}")
    log("[2] 학습")
    model = train(data, OUT / "real_layer1_convlstm.pt", 25, 1e-3, rng, t_start)   # 기존 모델에서 이어 학습
    log("[3] 임계값: 검증 시각 남한 육지 배경 오탐 = 기상청 방식 재현(연속 확인)")
    ev = evaluate(c, model, val)
    old = FireDetector(cdyn=8, cstat=7, ch=16)
    old.load_state_dict(torch.load(OUT / "real_layer1_convlstm.pt"))
    ev_old = evaluate(c, old.eval(), val, json.loads((OUT / "real_layer1_metrics.json").read_text(encoding="utf-8"))["tau"])
    log(f"    τ={ev['tau']:.4f} · 배경 오탐 화소/시각: v2 {ev['bg']}, 기상청 연속 {ev['kma_bg']}, 기상청 단일 {ev['kma1_bg']}, v1 {ev_old['bg']}")
    log(f"    검증 VIIRS 화재 화소 탐지율: v2 {ev['hit']:.1%}, 기상청 연속 {ev['kma_hit']:.1%}, 기상청 단일 {ev['kma1_hit']:.1%}, v1 {ev_old['hit']:.1%}")
    M_ = dict(version=2, tau=ev["tau"], n_label_hours=len(usable), months=months, n_train_patches=len(data["X"]),
              n_val_hours=len(val), pos_pixels=int(data["Y"].sum()),
              val_hours=[h.isoformat() for h in (v["h"] for v in val)],
              val_bg_pixels_per_hour=dict(convlstm_v2=ev["bg"], kma_final=ev["kma_bg"], kma_single=ev["kma1_bg"], convlstm_v1=ev_old["bg"]),
              val_viirs_pixel_hit_rate=dict(convlstm_v2=ev["hit"], kma_final=ev["kma_hit"], kma_single=ev["kma1_hit"], convlstm_v1=ev_old["hit"]),
              note="임계값은 검증 시각 남한 육지 배경 오탐 화소 수를 기상청 방식 재현(연속 확인)에 맞춤. "
                   "2023-02 이전 천리안 자료는 공개 저장소에 없음.")
    (OUT / "real_layer1_v2_metrics.json").write_text(json.dumps(M_, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    torch.save(model.state_dict(), OUT / "real_layer1_v2_convlstm.pt")
    log("완료 → outputs/real_layer1_v2_convlstm.pt")


if __name__ == "__main__":
    main()
