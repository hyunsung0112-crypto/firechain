"""합성 세계 생성기 / 셀룰러 오토마타 화재 확산 시뮬레이터 / GOES 유사 4채널 위성 관측 생성기.

실제 GOES ABI 데이터와 연방 화재 기록 대신 데모용 합성 데이터를 만든다.
  ch7  (3.9um)  : 화재에 매우 민감한 중적외 밝기온도
  ch14 (11.2um) : 장파 적외 밝기온도
  ch15 (12.3um) : split-window (연기/수증기 민감)
  ch2  (0.64um) : 가시광 반사도 (연기 플룸)
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import (binary_dilation, distance_transform_edt, gaussian_filter,
                           shift as nd_shift, sobel)

N = 48                      # 격자 크기 (셀)
SUB = 2                     # 시간당 시뮬레이션 서브스텝
MAX_CELLS_PER_HOUR = SUB    # CA 구조상 물리적 최대 확산 속도 (체비셰프 셀/시간)
FUEL_NAMES = ["비연소", "초지", "관목", "산림"]
FUEL_RATE = np.array([0.0, 1.0, 0.7, 0.45])
FUEL_INT = np.array([0.0, 0.5, 0.8, 1.0])
FUEL_ALBEDO = np.array([0.28, 0.17, 0.12, 0.08])
BURN_DUR = np.array([0, 2, 4, 7])          # 서브스텝 단위 연소 지속
NEIGH = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


def smooth_noise(rng, sigma):
    z = gaussian_filter(rng.standard_normal((N, N)), sigma, mode="reflect")
    return (z - z.min()) / (z.max() - z.min() + 1e-9)


def shift0(a, dy, dx):
    """out[y, x] = a[y-dy, x-dx], 경계 밖은 0."""
    out = np.zeros_like(a)
    H, W = a.shape
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        a[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def dilate(mask, r):
    if r <= 0:
        return mask.copy()
    return binary_dilation(mask, structure=np.ones((3, 3), bool), iterations=int(r))


@dataclass
class World:
    elev: np.ndarray
    fuel: np.ndarray
    humidity: np.ndarray
    lightning: np.ndarray
    wind: np.ndarray            # (wy, wx), 크기 0~1
    road_row: int
    road_col: int
    roads: np.ndarray = field(init=False)

    def __post_init__(self):
        self.roads = np.zeros((N, N), bool)
        self.roads[self.road_row, :] = True
        self.roads[:, self.road_col] = True
        gy, gx = np.gradient(self.elev)
        self.slope = np.hypot(gy, gx)
        self.road_dist = distance_transform_edt(~self.roads)

    @property
    def wind_speed(self):
        return float(np.hypot(*self.wind))


def make_world(rng, stage=3):
    """stage 1: 평지·균질연료·무풍 / 2: 이질 지형·약풍 / 3: 전체 변동성"""
    if stage == 1:
        elev = np.zeros((N, N))
        fuel = np.full((N, N), int(rng.integers(1, 4)))
        humidity = np.full((N, N), rng.uniform(0.2, 0.4))
        wind = np.zeros(2)
    else:
        elev = smooth_noise(rng, 7)
        fuel = np.digitize(smooth_noise(rng, 4), [0.15, 0.45, 0.72])
        humidity = 0.12 + 0.45 * smooth_noise(rng, 10)
        sp = rng.uniform(0.0, 0.35 if stage == 2 else 1.0)
        ang = rng.uniform(0, 2 * np.pi)
        wind = np.array([sp * np.sin(ang), sp * np.cos(ang)])
    lightning = smooth_noise(rng, 6) ** 2
    return World(elev, fuel, humidity, lightning, wind,
                 int(rng.integers(5, N - 5)), int(rng.integers(5, N - 5)))


@dataclass
class FireRun:
    burned: np.ndarray    # (H+1, N, N) 시간별 누적 연소 발자국
    active: np.ndarray    # (H+1, N, N) 시간별 활성 화염
    arrival: np.ndarray   # (N, N) 화재 도달 시각 (시간, 미도달 inf)
    ign_hour: int
    ign_pt: tuple


def pick_ignition(world, rng, central):
    m = np.zeros((N, N), bool)
    if central:
        m[N // 4:3 * N // 4, N // 4:3 * N // 4] = True
    else:
        m[4:N - 4, 4:N - 4] = True
    w = (world.lightning + 0.05) * (world.fuel > 0) * m
    if w.sum() == 0:
        world.fuel[N // 2, N // 2] = 1
        return (N // 2, N // 2)
    idx = rng.choice(N * N, p=w.ravel() / w.sum())
    return tuple(int(v) for v in divmod(idx, N))


def simulate_fire(world, rng, hours, ign_hour=0, ignite=True, central=False, base=0.30):
    burn = np.zeros((N, N), int)
    burned = np.zeros((N, N), bool)
    arrival = np.full((N, N), np.inf)
    rate = base * FUEL_RATE[world.fuel] * (1.25 - world.humidity)
    pdir = []
    for dy, dx in NEIGH:   # 방향별 점화 확률 (바람·경사 반영) 미리 계산
        d = np.hypot(dy, dx)
        wf = np.exp(1.6 * (world.wind[0] * dy / d + world.wind[1] * dx / d))
        dz = world.elev - shift0(world.elev, dy, dx)
        sf = np.exp(np.clip(12 * dz, -1, 1.5))
        pdir.append(np.clip(rate * wf * sf / d, 0, 1))
    pt = pick_ignition(world, rng, central) if ignite else None
    B, A = [], []
    for s in range(hours * SUB + 1):
        if ignite and s == ign_hour * SUB:
            burn[pt] = BURN_DUR[world.fuel[pt]]
            burned[pt] = True
            arrival[pt] = s / SUB
        if s % SUB == 0:
            B.append(burned.copy())
            A.append(burn > 0)
        if s == hours * SUB:
            break
        burning = burn > 0
        if not burning.any():
            continue
        not_p = np.ones((N, N))
        src_f = burning.astype(float)
        for (dy, dx), p in zip(NEIGH, pdir):
            not_p *= 1 - shift0(src_f, dy, dx) * p
        new = (~burned) & (world.fuel > 0) & (rng.random((N, N)) < 1 - not_p)
        burn[burning] -= 1
        burn[new] = BURN_DUR[world.fuel[new]]
        burned |= new
        arrival[new] = (s + 1) / SUB
    return FireRun(np.array(B), np.array(A), arrival, ign_hour, pt)


def render_goes(world, run, rng, cloud_prob=0.2):
    """시간별 GOES 유사 스캔 (H+1, 4, N, N): [ch7, ch14, ch15, ch2]."""
    H1 = run.burned.shape[0]
    frames = np.zeros((H1, 4, N, N), np.float32)
    smoke = np.zeros((N, N))
    sh = rng.uniform(0, 24)
    alb = FUEL_ALBEDO[world.fuel] + 0.02 * world.elev
    for k in range(H1):
        fire = run.active[k] * FUEL_INT[world.fuel]
        smoke = 0.7 * nd_shift(smoke, (world.wind[0] * 1.5, world.wind[1] * 1.5), order=1,
                               mode="constant") + gaussian_filter(fire, 1.0)
        smoke = gaussian_filter(smoke, 0.6)
        cl = np.zeros((N, N))
        if rng.random() < cloud_prob:
            cl = np.clip((smooth_noise(rng, 5) - 0.55) * 3, 0, 1)
        hot = gaussian_filter(fire, 1.3) * (1 - 0.8 * cl)   # PSF: 소형 화재는 서브픽셀로 희석
        bg = 293 + 10 * (1 - world.humidity) + 3 * (1 - world.elev) + 4 * np.sin(2 * np.pi * (k + sh) / 24)
        c7 = bg + 85 * hot + 2 * smoke - 35 * cl + rng.normal(0, 1.2, (N, N))
        c14 = bg - 3 + 9 * hot - 1.5 * smoke - 35 * cl + rng.normal(0, 0.8, (N, N))
        c15 = c14 - 1.0 - 1.2 * smoke + 1.0 * cl + rng.normal(0, 0.5, (N, N))
        c2 = alb + 0.25 * smoke + 0.5 * cl + rng.normal(0, 0.01, (N, N))
        frames[k] = np.stack([c7, c14, c15, c2])
    return frames


def goes_features(frames):
    """정규화된 4채널 + 파생 특징 (밝기온도 차 BTD, 연기 가장자리) → (T, 6, N, N)."""
    c7, c14, c15, c2 = frames[:, 0], frames[:, 1], frames[:, 2], frames[:, 3]
    btd = c7 - c14
    split = c14 - c15
    edge = np.stack([np.hypot(sobel(gaussian_filter(s, 0.8), 0), sobel(gaussian_filter(s, 0.8), 1))
                     for s in split])
    return np.stack([(c7 - 300) / 15, (c14 - 295) / 15, (c15 - 294) / 15, (c2 - 0.15) / 0.08,
                     (btd - 5) / 8, edge / 2], axis=1).astype(np.float32)


def static_context(world):
    """연료 유형(one-hot 4) + 지형 경사 + 습도 + 낙뢰 활동 → (7, N, N)."""
    oh = np.eye(4, dtype=np.float32)[world.fuel].transpose(2, 0, 1)
    return np.concatenate([oh, 20 * world.slope[None], world.humidity[None],
                           world.lightning[None]]).astype(np.float32)
