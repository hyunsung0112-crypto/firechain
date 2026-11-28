"""Layer 3: XGBoost 방화선 효과 모델 + 시간창 제약 라우팅 최적화."""
import numpy as np
from xgboost import XGBClassifier

from .spread import HORIZONS
from .world import N, dilate

FEATURES = ["fuel", "slope", "wind_speed", "downwind", "lead_time_h", "road_dist", "humidity"]
FUEL_PEN = np.array([3.0, 0.2, 0.8, 1.6])
HPREV = [0] + HORIZONS[:-1]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def true_hold_logit(fuel, slope, wind, downwind, lead, road, hum):
    """'연방 방화선 효율성 기록'을 만드는 숨은 정답 규칙 (모델은 이것을 모름)."""
    z = (0.3 + 0.9 * np.clip(lead, -1, 4) - FUEL_PEN[fuel] - 8 * slope * (1 + 0.5 * (fuel == 3))
         - 1.6 * wind * np.clip(downwind, 0, None) - 0.06 * road + 2.5 * (hum - 0.3))
    return np.where(lead < 0, -5.0, z)


def make_fireline_records(rng, n=6000):
    fuel = rng.choice([1, 2, 3], n, p=[0.35, 0.35, 0.3])
    slope = rng.gamma(2, 0.015, n)
    wind = rng.uniform(0, 1, n)
    down = rng.uniform(-1, 1, n)
    lead = rng.uniform(-1, 6, n)
    road = rng.uniform(0, 30, n)
    hum = rng.uniform(0.1, 0.6, n)
    X = np.column_stack([fuel, slope, wind, down, lead, road, hum])
    y = (rng.random(n) < sigmoid(true_hold_logit(fuel, slope, wind, down, lead, road, hum))).astype(int)
    return X, y


def train_effectiveness_model(X, y, seed=0):
    m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.9, eval_metric="logloss", random_state=seed)
    m.fit(X, y)
    return m


def arrival_windows(prob, cur, thr90):
    """등각 90% 외곽 경계 → 보수적 마감시각, p>=0.5 → 점 추정 도달시각."""
    deadline = np.full((N, N), float(HORIZONS[-1]))
    pt = np.full((N, N), 8.0)
    for i in reversed(range(len(HORIZONS))):
        deadline[cur | (prob[i] >= thr90[i])] = HPREV[i]
        pt[cur | (prob[i] >= 0.5)] = (HPREV[i] + HORIZONS[i]) / 2
    outer = cur | (prob[-1] >= thr90[-1])
    inner = cur | (prob[-1] >= 0.5)
    return deadline, pt, outer, inner


def candidate_sites(world, cur, outer, rng, n=40, gap=2):
    zone = dilate(outer, 3) & ~cur & (world.fuel > 0)
    ys, xs = np.nonzero(zone)
    order = rng.permutation(len(ys))
    chosen = []
    for k in order:
        if all(max(abs(ys[k] - a), abs(xs[k] - b)) > gap for a, b in chosen):
            chosen.append((ys[k], xs[k]))
        if len(chosen) >= n:
            break
    return np.array(chosen, int).reshape(-1, 2)


def site_features(world, cur, sites):
    ys, xs = sites[:, 0], sites[:, 1]
    if cur.any():
        cy, cx = np.argwhere(cur).mean(0)
    else:
        cy = cx = N / 2
    dy, dx = ys - cy, xs - cx
    nrm = np.hypot(dy, dx) + 1e-6
    sp = world.wind_speed
    down = (dy * world.wind[0] + dx * world.wind[1]) / (nrm * sp) if sp > 1e-6 else np.zeros(len(ys))
    return dict(fuel=world.fuel[ys, xs], slope=world.slope[ys, xs], wind=np.full(len(ys), sp),
                down=down, road=world.road_dist[ys, xs], hum=world.humidity[ys, xs])


def feat_matrix(sf, idx, lead):
    return np.column_stack([sf["fuel"][idx], sf["slope"][idx], sf["wind"][idx], sf["down"][idx],
                            lead, sf["road"][idx], sf["hum"][idx]])


def crew_bases(world):
    return [(world.road_row, 0), (world.road_row, N - 1), (0, world.road_col)]


def plan_routes(sites, bases, value_fn, deadlines=None, speed=8.0, build=0.75, shift=6.0,
                gap=2, pick="ratio", rng=None):
    """탐욕 삽입형 VRPTW 휴리스틱: (가치 / 소요시간) 최대인 (팀, 지점)을 반복 배정."""
    K = len(bases)
    pos = np.array(bases, float)
    time = np.zeros(K)
    routes = [[] for _ in range(K)]
    avail = np.ones(len(sites), bool)
    while avail.any():
        js = np.flatnonzero(avail)
        d = np.hypot(sites[js, 0][None] - pos[:, :1], sites[js, 1][None] - pos[:, 1:])
        c = time[:, None] + d / speed + build
        ok = c <= shift
        if deadlines is not None:
            ok &= c <= deadlines[js][None]
        if not ok.any():
            break
        kk, jj = np.nonzero(ok)
        cc = c[kk, jj]
        if pick == "random":
            b = rng.integers(len(kk))
        else:
            v = value_fn(js[jj], cc)
            b = int(np.argmax(v / (cc - time[kk])))
            if v[b] <= 1e-3:
                break
        k, j = kk[b], js[jj[b]]
        routes[k].append((int(j), float(cc[b])))
        time[k], pos[k] = cc[b], sites[j]
        avail &= np.maximum(abs(sites[:, 0] - sites[j, 0]), abs(sites[:, 1] - sites[j, 1])) > gap
    return routes


def evaluate_plan(routes, sf, true_arrival, engage_h=12):
    vals, viol, unengaged = [], 0, 0
    for route in routes:
        for j, c in route:
            a = true_arrival[j]
            if not np.isfinite(a) or a > engage_h:
                vals.append(0.0); unengaged += 1
            elif c > a:
                vals.append(0.0); viol += 1
            else:
                vals.append(float(sigmoid(true_hold_logit(sf["fuel"][j], sf["slope"][j], sf["wind"][j],
                                                          sf["down"][j], a - c, sf["road"][j], sf["hum"][j]))))
    n = len(vals)
    return dict(n_lines=n, total_held=float(np.sum(vals)), mean_eff=float(np.mean(vals)) if n else 0.0,
                violation_rate=viol / n if n else 0.0, unengaged_rate=unengaged / n if n else 0.0)
