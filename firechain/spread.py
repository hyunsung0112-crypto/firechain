"""Layer 2: 시간 주의(temporal attention) 인코더 + U-Net 확산 예측, 물리 기반 손실, 등각 예측."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import MAX_CELLS_PER_HOUR, N, dilate

HORIZONS = [1, 2, 4, 6]   # 예측 시간 지평 (시간)
K_HIST = 4                # 과거 관측 프레임 수


def spread_static(world):
    oh = np.eye(4, dtype=np.float32)[world.fuel].transpose(2, 0, 1)
    wy, wx = world.wind
    return np.concatenate([oh, world.elev[None], world.humidity[None],
                           np.full((1, N, N), wy), np.full((1, N, N), wx)]).astype(np.float32)


def make_samples(world, fp, truth, t_list):
    """fp: 입력·학습 타깃 발자국 시계열 (시뮬레이터 정답 또는 위성 관측), truth: 평가용 정답."""
    out = []
    stat = spread_static(world)
    for t in t_list:
        out.append(dict(
            hist=np.stack([fp[max(t - j, 0)] for j in range(K_HIST - 1, -1, -1)]).astype(np.float32),
            stat=stat, wind=world.wind.astype(np.float32),
            tgt=np.stack([fp[t + h] for h in HORIZONS]).astype(np.float32),
            true_tgt=np.stack([truth[t + h] for h in HORIZONS]),
            true_cur=truth[t].copy(), fuel=world.fuel))
    return out


def collate(samples):
    return {k: torch.tensor(np.stack([s[k] for s in samples])) for k in ("hist", "stat", "wind", "tgt")}


class TemporalAttentionEncoder(nn.Module):
    """프레임별 공유 CNN 인코딩 후 최신 프레임을 query로 픽셀 단위 시간 주의 집계."""

    def __init__(self, c=16, k=K_HIST):
        super().__init__()
        self.c = c
        self.enc = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(c, c, 3, padding=1), nn.ReLU())
        self.tpos = nn.Parameter(torch.zeros(1, k, c, 1, 1))
        self.q, self.k, self.v = (nn.Conv2d(c, c, 1) for _ in range(3))

    def forward(self, x):                       # x (B,K,H,W)
        B, K, H, W = x.shape
        f = self.enc(x.reshape(B * K, 1, H, W)).view(B, K, self.c, H, W) + self.tpos
        q = self.q(f[:, -1])
        k = self.k(f.flatten(0, 1)).view(B, K, self.c, H, W)
        v = self.v(f.flatten(0, 1)).view(B, K, self.c, H, W)
        a = torch.softmax((q.unsqueeze(1) * k).sum(2) / math.sqrt(self.c), dim=1)   # (B,K,H,W)
        return (a.unsqueeze(2) * v).sum(1), a


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.ReLU())


class SpreadNet(nn.Module):
    def __init__(self, cstat=8, c=16):
        super().__init__()
        self.tae = TemporalAttentionEncoder(c)
        self.e1, self.e2, self.e3 = _block(c + cstat + 1, 24), _block(24, 48), _block(48, 64)
        self.u2, self.d2 = nn.ConvTranspose2d(64, 48, 2, 2), _block(96, 48)
        self.u1, self.d1 = nn.ConvTranspose2d(48, 24, 2, 2), _block(48, 24)
        self.out = nn.Conv2d(24, len(HORIZONS), 1)

    def forward(self, hist, stat):
        z, _ = self.tae(hist)
        cur = hist[:, -1:]
        e1 = self.e1(torch.cat([z, stat, cur], 1))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1) + 4 * (2 * cur - 1)      # 지속성(persistence) 사전값


_YY, _XX = torch.meshgrid(torch.arange(N, dtype=torch.float32), torch.arange(N, dtype=torch.float32),
                          indexing="ij")


def physics_terms(p, cur, wind):
    """단조성 · 연속성 · 확산 속도 상한 · 바람 정렬 페널티."""
    mono = F.relu(cur - p[:, :1]).mean() + F.relu(p[:, :-1] - p[:, 1:]).mean()
    tv = (p[..., 1:, :] - p[..., :-1, :]).abs().mean() + (p[..., 1:] - p[..., :-1]).abs().mean()
    ceil = 0.0
    for i, h in enumerate(HORIZONS):
        r = MAX_CELLS_PER_HOUR * h
        reach = F.max_pool2d(cur, 2 * r + 1, 1, r)
        ceil = ceil + (p[:, i:i + 1] * (1 - reach)).mean()
    g = F.relu(p[:, -1] - cur[:, 0])
    gm, cm = g.sum((1, 2)) + 1e-6, cur[:, 0].sum((1, 2)) + 1e-6
    d = torch.stack([(g * _YY).sum((1, 2)) / gm - (cur[:, 0] * _YY).sum((1, 2)) / cm,
                     (g * _XX).sum((1, 2)) / gm - (cur[:, 0] * _XX).sum((1, 2)) / cm], 1)
    sp = wind.norm(dim=1)
    u = wind / (sp[:, None] + 1e-6)
    wind_l = (F.relu(-(d * u).sum(1)) * sp).mean() / N
    return mono, tv, ceil, wind_l


LAMBDA = dict(mono=1.0, tv=0.05, ceil=2.0, wind=0.5)


def spread_loss(logits, b, lam=LAMBDA):
    cur = b["hist"][:, -1:]
    tgt = b["tgt"]
    w = 1 + 4 * tgt * (1 - cur)                     # 확산(신규 연소) 영역 가중
    bce = F.binary_cross_entropy_with_logits(logits, tgt, weight=w)
    p = torch.sigmoid(logits)
    g, gt = p * (1 - cur), tgt * (1 - cur)
    dice = 1 - (2 * (g * gt).sum((2, 3)) + 1) / (g.sum((2, 3)) + gt.sum((2, 3)) + 1)
    mono, tv, ceil, wl = physics_terms(p, cur, b["wind"])
    return bce + 0.5 * dice.mean() + lam["mono"] * mono + lam["tv"] * tv + lam["ceil"] * ceil + lam["wind"] * wl


def train_stage(model, opt, samples, epochs, bs=16, log=print, name=""):
    data = collate(samples)
    n = len(samples)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = {k: v[idx] for k, v in data.items()}
            loss = spread_loss(model(b["hist"], b["stat"]), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        log(f"    [{name}] epoch {ep + 1}/{epochs}  loss={tot / n:.4f}")
    model.eval()


@torch.no_grad()
def predict(model, samples, bs=64):
    out = []
    for i in range(0, len(samples), bs):
        b = collate(samples[i:i + bs])
        out.append(torch.sigmoid(model(b["hist"], b["stat"])).numpy())
    return np.concatenate(out)


# ---------------- 등각 예측 (split conformal) ----------------
LEVELS = (0.8, 0.9, 0.95)


def conformal_thresholds(probs, samples, levels=LEVELS):
    """비순응 점수 s = 1 - p (실제 신규 연소 픽셀). 수준별·지평별 확률 임계값 반환."""
    thr = {lv: [] for lv in levels}
    for i in range(len(HORIZONS)):
        s = np.concatenate([1 - probs[j, i][s_["true_tgt"][i] & (s_["hist"][-1] < 0.5)]
                            for j, s_ in enumerate(samples)])
        n = len(s)
        for lv in levels:
            q = np.quantile(s, min(math.ceil((n + 1) * lv) / n, 1.0), method="higher")
            thr[lv].append(float(1 - q))
    return thr


def outer_set(prob_h, cur, t):
    return cur | (prob_h >= t)


def conformal_coverage(probs, samples, thr):
    res = {}
    for lv, ts in thr.items():
        cov, area = [], []
        for i in range(len(HORIZONS)):
            hit = tot = a = at = 0
            for j, s in enumerate(samples):
                cur = s["hist"][-1] > 0.5
                g = s["true_tgt"][i] & ~cur
                o = outer_set(probs[j, i], cur, ts[i])
                hit += int((o & g).sum()); tot += int(g.sum())
                a += int(o.sum()); at += int(s["true_tgt"][i].sum())
            cov.append(hit / max(tot, 1)); area.append(a / max(at, 1))
        res[lv] = dict(coverage=cov, area_ratio=area)
    return res


# ---------------- 평가 / 기준선 ----------------
def growth_metrics(pred, samples):
    """pred (n,4,N,N) bool. 정답 대비 신규 확산 영역 F1, 전체 IoU."""
    f1s, ious = [], []
    for i in range(len(HORIZONS)):
        tp = fp = fn = inter = uni = 0
        for j, s in enumerate(samples):
            cur = s["true_cur"]
            gt, gp = s["true_tgt"][i] & ~cur, pred[j, i] & ~cur
            tp += int((gt & gp).sum()); fp += int((~gt & gp).sum()); fn += int((gt & ~gp).sum())
            inter += int((pred[j, i] & s["true_tgt"][i]).sum()); uni += int((pred[j, i] | s["true_tgt"][i]).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1)); ious.append(inter / max(uni, 1))
    return dict(growth_f1=f1s, iou=ious)


def persistence_pred(samples):
    return np.stack([np.repeat((s["hist"][-1] > 0.5)[None], len(HORIZONS), 0) for s in samples])


def dilation_pred(samples, radii):
    out = []
    for s in samples:
        cur = s["hist"][-1] > 0.5
        out.append(np.stack([cur | (dilate(cur, r) & (s["fuel"] > 0)) for r in radii]))
    return np.stack(out)


def fit_dilation_radii(samples):
    radii = []
    for i in range(len(HORIZONS)):
        best = max(range(0, 13), key=lambda r: growth_metrics(
            dilation_pred(samples, [r] * len(HORIZONS)), samples)["growth_f1"][i])
        radii.append(best)
    return radii


def physics_violations(probs, samples):
    p = probs >= 0.5
    mono = np.mean([(p[:, i] & ~p[:, i + 1]).sum() / max(p[:, i].sum(), 1) for i in range(len(HORIZONS) - 1)])
    ceil = []
    for i, h in enumerate(HORIZONS):
        bad = tot = 0
        for j, s in enumerate(samples):
            reach = dilate(s["hist"][-1] > 0.5, MAX_CELLS_PER_HOUR * h)
            bad += int((p[j, i] & ~reach).sum()); tot += int(p[j, i].sum())
        ceil.append(bad / max(tot, 1))
    return dict(monotonicity=float(mono), speed_ceiling=float(np.mean(ceil)))
