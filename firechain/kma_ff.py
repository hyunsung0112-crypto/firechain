"""기상청 천리안 2A호 산불탐지(FF) 알고리즘 재현 — GK2A L2 ATBD(국문, 산불탐지) 표 2.6 기준.

재현 범위
  - 온도 기본도: T_SWIR(3.8μm), ΔT = T_SWIR − T_TIR(11.2μm)에 15×15 중앙값 필터 (2.4.4)
  - 절대 산불: 주간 T_SWIR > 350K, 야간 > 320K (주야 구분: 태양천정각 85°)
  - 산불 후보: T_SWIR − T^b > 2K 이고 ΔT − ΔT^b > 2K
  - 문맥 검사: 주변 7×7 (유효 화소 비율 ≤25% 또는 개수 ≤8 이면 한 칸씩 넓혀 최대 15×15),
    주변 중앙값·RMSD 대비 주간 2.5σ·6.2σ·4.0K·2.5K / 야간 2.0σ·4.0σ·2.0K·2.0K (2.4.5, 표 2.6)
  - 산업열 지역: FIRMS 상시 열원 칸으로 대체
  - 연속성: 직전 시각에도 탐지된 화소만 최종 (기상청은 2분 전, 여기서는 사용 가능한 직전 프레임)
단순화 (원 알고리즘과 다른 점)
  - 기상청 구름탐지(CLD) 대신 T_TIR < 240K 이거나 주변(15×15 중앙값)보다 8K 이상 차가운 화소를 구름으로 간주
    (고정 265K는 겨울밤 맑은 땅까지 구름으로 가려서 바꿈)
  - 나대지·도심·해안 2차 검사(NDVI·NBR 필요)와 야간 ρ0.86 조건은 가시·근적외 채널이 없어 생략
"""
import numpy as np
from scipy.ndimage import median_filter

DAY = dict(abs=350.0, k_swir=2.5, k_dt=6.2, d_swir=4.0, d_dt=2.5)
NIGHT = dict(abs=320.0, k_swir=2.0, k_dt=4.0, d_swir=2.0, d_dt=2.0)


def detect(t_swir, t_tir, cos_sza, land, exclude=None, cloud_k=240.0, cloud_drop=8.0):
    """한 시각의 산불 화소 마스크 (연속성 검사 전). exclude: 산업열(상시 열원) 화소."""
    t_swir = np.nan_to_num(t_swir, nan=0.0)
    t_tir = np.nan_to_num(t_tir, nan=0.0)
    dt = t_swir - t_tir
    cloud = (t_tir < cloud_k) | (t_tir < median_filter(t_tir, 15) - cloud_drop)
    valid = land & ~cloud & (t_swir > 0)
    fill_s = np.where(valid, t_swir, np.nanmedian(t_swir[valid]) if valid.any() else 290.0)
    fill_d = np.where(valid, dt, np.nanmedian(dt[valid]) if valid.any() else 5.0)
    tb, dtb = median_filter(fill_s, 15), median_filter(fill_d, 15)
    day = cos_sza > np.cos(np.deg2rad(85))
    absfire = valid & np.where(day, t_swir > DAY["abs"], t_swir > NIGHT["abs"])
    pot = valid & (t_swir - tb > 2) & (dt - dtb > 2)
    bgok = valid & ~pot                                   # 통계 계산용 배경 (후보·구름·물 제외)
    fire = absfire.copy()
    H, W = t_swir.shape
    for y, x in np.argwhere(pot & ~absfire):
        th = DAY if day[y, x] else NIGHT
        for r in range(3, 8):                             # 7×7 → … → 15×15
            y0, y1, x0, x1 = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
            m = bgok[y0:y1, x0:x1]
            n, tot = int(m.sum()), m.size
            if n > 8 and n / tot > 0.25:
                break
        if n < 3:
            continue
        s = t_swir[y0:y1, x0:x1][m]
        d = dt[y0:y1, x0:x1][m]
        ms, md = np.median(s), np.median(d)
        rs = max(np.sqrt(np.mean((s - ms) ** 2)), 1e-3)
        rd = max(np.sqrt(np.mean((d - md) ** 2)), 1e-3)
        if ((t_swir[y, x] - ms) / rs > th["k_swir"] and (dt[y, x] - md) / rd > th["k_dt"]
                and t_swir[y, x] - ms > th["d_swir"] and dt[y, x] - md > th["d_dt"]):
            fire[y, x] = True
    if exclude is not None:
        fire &= ~exclude
    return fire


def with_persistence(cur, prev):
    """기상청: 직전 시각 산출물에서도 산불이면 최종 표출 (인접 1화소 허용)."""
    if prev is None:
        return np.zeros_like(cur)
    from scipy.ndimage import binary_dilation
    return cur & binary_dilation(prev, iterations=1)
