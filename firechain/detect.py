"""Layer 1: ConvLSTM 기반 화재 감지 (1시간 간격 GOES 시퀀스 + 정적 컨텍스트)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import (N, dilate, goes_features, make_world, render_goes, simulate_fire,
                    static_context)

T_WIN = 6   # 입력 시퀀스 길이 (시간)


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(self, x, h, c):
        i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class FireDetector(nn.Module):
    def __init__(self, cdyn=6, cstat=7, ch=16):
        super().__init__()
        self.cell = ConvLSTMCell(cdyn + cstat, ch)
        self.head = nn.Sequential(nn.Conv2d(ch + cstat, 16, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 1, 1))

    def forward(self, seq, stat):           # seq (B,T,C,H,W), stat (B,S,H,W)
        B, T, _, H, W = seq.shape
        h = seq.new_zeros(B, self.cell.ch, H, W)
        c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.cell(torch.cat([seq[:, t], stat], 1), h, c)
        return self.head(torch.cat([h, stat], 1)).squeeze(1)


def build_scene(rng, fire=True, central=False, pre=None, hours_after=10):
    w = make_world(rng, 3)
    pre = int(rng.integers(6, 9)) if pre is None else pre
    run = simulate_fire(w, rng, pre + hours_after, ign_hour=pre, ignite=fire, central=central)
    frames = render_goes(w, run, rng)
    return dict(world=w, run=run, frames=frames, feats=goes_features(frames),
                stat=static_context(w), ign=pre, fire=fire)


def make_training_set(scenes, rng):
    X, S, Y = [], [], []
    for sc in scenes:
        if sc["fire"]:
            ts = rng.choice(np.arange(sc["ign"] - 1, sc["ign"] + 6), 4, replace=False)
        else:
            ts = rng.choice(np.arange(T_WIN - 1, sc["feats"].shape[0]), 2, replace=False)
        for t in ts:
            X.append(sc["feats"][t - T_WIN + 1:t + 1])
            S.append(sc["stat"])
            Y.append(sc["run"].active[t])
    return (torch.tensor(np.array(X)), torch.tensor(np.array(S)),
            torch.tensor(np.array(Y), dtype=torch.float32))


def train_detector(X, S, Y, epochs=6, bs=16, lr=2e-3, log=print):
    model = FireDetector()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pw = torch.tensor(15.0)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(model(X[idx], S[idx]), Y[idx], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        log(f"    epoch {ep + 1}/{epochs}  loss={tot / len(X):.4f}")
    return model.eval()


@torch.no_grad()
def scene_probs(model, sc):
    ts = np.arange(T_WIN - 1, sc["feats"].shape[0])
    x = torch.tensor(np.stack([sc["feats"][t - T_WIN + 1:t + 1] for t in ts]))
    s = torch.tensor(np.repeat(sc["stat"][None], len(ts), 0))
    return ts, torch.sigmoid(model(x, s)).numpy()


def baseline_probs(sc):
    """운영형 정적 임계값: ch7 > 315K 그리고 BTD(ch7-ch14) > 12K."""
    ts = np.arange(T_WIN - 1, sc["frames"].shape[0])
    f = sc["frames"][ts]
    return ts, ((f[:, 0] > 315) & (f[:, 0] - f[:, 1] > 12)).astype(np.float32)


def detection_eval(probs, scenes, tau, max_lag=8):
    lats, fa = [], []
    for (ts, pm), sc in zip(probs, scenes):
        lat = None
        for i, t in enumerate(ts):
            if not sc["fire"] or t < sc["ign"]:
                fa.append(bool((pm[i] > tau).any()))
            elif lat is None and t <= sc["ign"] + max_lag:
                if (pm[i][dilate(sc["run"].burned[t], 2)] > tau).any():
                    lat = int(t - sc["ign"])
        if sc["fire"]:
            lats.append(lat)
    det = [l for l in lats if l is not None]
    censored = [l if l is not None else max_lag + 1 for l in lats]
    return dict(mean_latency_h=float(np.mean(det)) if det else float("nan"),
                mean_latency_censored_h=float(np.mean(censored)),
                detect_rate=len(det) / max(len(lats), 1), false_alarm_rate=float(np.mean(fa)),
                latencies=censored)


def select_tau(probs, scenes, max_fa=0.05):
    for tau in np.linspace(0.3, 0.999, 300):
        if detection_eval(probs, scenes, tau)["false_alarm_rate"] <= max_fa:
            return float(tau)
    return 0.999


def select_pixel_tau(probs, scenes):
    best, best_f1 = 0.5, -1
    for tau in np.linspace(0.2, 0.98, 40):
        tp = fp = fn = 0
        for (ts, pm), sc in zip(probs, scenes):
            if not sc["fire"]:
                fp += int((pm > tau).sum())
                continue
            y = sc["run"].active[ts]
            p = pm > tau
            tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best, best_f1 = float(tau), f1
    return best, best_f1


def detector_footprints(model, sc, tau_pix):
    """활성 화재 감지를 누적해 관측 연소 경계(발자국) 시계열 생성 → Layer 2 입력."""
    ts, pm = scene_probs(model, sc)
    fp = np.zeros((sc["feats"].shape[0], N, N), bool)
    acc = np.zeros((N, N), bool)
    for i, t in enumerate(ts):
        acc |= pm[i] > tau_pix
        fp[t] = acc
    return fp
