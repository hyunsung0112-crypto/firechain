"""Layer 2 v2: 사계절·작은 산불까지 학습 + 계절 입력 + 계절별 불확실성 경계(Mondrian 등각 예측).

v1과 달라진 점
  - 학습 자료: 2019~2026 사계절 FIRMS VIIRS, 화재점 5개 이상·위성 관측 2회 이상 산불 (v1: 봄철, 60개 이상)
  - 입력: 계절(연중 날짜 sin·cos) 채널 2개 추가 → cstat 10
  - 불확실성 경계: 계절별로 따로 보정 (보정 산불 절반으로 맞추고 나머지 절반으로 검증)
  - 평가: 의성(봄 대형) + 보정 산불의 계절·크기별 성능, 작은 불 과장 정도를 v1과 비교
출력: outputs/real_layer2_v2_spreadnet.pt, outputs/real_layer2_v2_metrics.json (v1 파일·데모 대시보드는 그대로)
"""
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firechain import events as E          # noqa: E402
from firechain import real as R            # noqa: E402
from firechain.spread import SpreadNet     # noqa: E402

spec = importlib.util.spec_from_file_location("L2", ROOT / "scripts" / "real_layer2.py")
L2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L2)
HZ, LEVELS, log = L2.HZ, L2.LEVELS, L2.log
SEASONS = ["봄", "여름", "가을", "겨울"]
OUT = ROOT / "outputs"


def season_of(t):
    return {3: 0, 4: 0, 5: 0, 6: 1, 7: 1, 8: 1, 9: 2, 10: 2, 11: 2}.get(t.month, 3)


def season_channels(t, H, W):
    a = 2 * math.pi * (t.timetuple().tm_yday - 1) / 365.25
    return np.stack([np.full((H, W), math.sin(a), np.float32), np.full((H, W), math.cos(a), np.float32)])


def sample_v2(es, t):
    s = L2.event_sample(es, t)
    if s is None:
        return None
    H, W = s["hist"].shape[1:]
    s["stat"] = np.concatenate([s["stat"], season_channels(t, H, W)])
    s["season"] = season_of(t)
    return s


def synth_v2(rng, stage, n):
    out = L2.synth_samples(rng, stage, n)
    for s in out:
        a = rng.uniform(0, 2 * math.pi)
        H, W = s["hist"].shape[1:]
        s["stat"] = np.concatenate([s["stat"], np.stack([np.full((H, W), math.sin(a), np.float32),
                                                         np.full((H, W), math.cos(a), np.float32)])])
    return out


def build(evl, rng, max_t=6):
    out = []
    for i, e in enumerate(evl):
        try:
            es = L2.event_series(e)
        except Exception as ex:
            log(f"    건너뜀 {e['id']}: {ex}")
            continue
        ts = list(es["times"])
        if len(ts) > max_t:                         # 큰 산불이 학습을 독점하지 않게 사건당 시점 수 제한
            ts = [ts[k] for k in sorted(rng.choice(len(ts), max_t, replace=False))]
        for t in ts:
            s = sample_v2(es, t)
            if s is not None:
                s["eid"] = e["id"]
                out.append(s)
        if (i + 1) % 50 == 0:
            log(f"    사건 {i + 1}/{len(evl)} 준비")
    return out


def area(m):
    return float(m.sum()) * 0.25


def group_stats(samples, preds, k):
    """계절·크기별: 신규 확산 F1, 예측/실제 면적비, 작은 불 과장률(예측≥5km² 인데 실제<5km²)."""
    res = defaultdict(lambda: dict(c=np.zeros(3, int), pa=[], ta=[], fa=0, n_small=0))
    for s, p in zip(samples, preds):
        if not s["tmask"][k]:
            continue
        small = area(s["hist"][-1] > 0.5) < 5
        for key in (SEASONS[s["season"]], "작은 불(<5km²)" if small else "큰 불(≥5km²)", "전체"):
            r = res[key]
            r["c"] += L2.growth_counts(p[k] >= 0.5, s, k)
            pa, ta = area((s["hist"][-1] > 0.5) | (p[k] >= 0.5)), area(s["tgt"][k] > 0.5)
            r["pa"].append(pa); r["ta"].append(ta)
            if small:
                r["n_small"] += 1
                r["fa"] += int(pa >= 5 and ta < 5)
    return {g: dict(n=len(r["pa"]), growth_f1=round(L2.f1_of(r["c"]), 3),
                    area_ratio=round(float(np.sum(r["pa"]) / max(np.sum(r["ta"]), 1e-6)), 2),
                    small_overpredict=round(r["fa"] / r["n_small"], 3) if r["n_small"] else None)
            for g, r in res.items()}


def main():
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    torch.set_num_threads(8)
    log("[1] 사계절 산불 사건 추출 (화재점 ≥5, 위성 관측 ≥2회)")
    pts = R.firms_points()
    persist = E.persistent_cells(pts)
    evs = E.detect_events(pts, min_pts=5, min_obs=2, persist=persist)
    test_ev = next(e for e in evs if e["t0"].year == 2025 and e["t0"].month == 3 and abs(e["lat"] - 36.43) < 0.3)
    others = [e for e in evs if e is not test_ev]
    by_season = defaultdict(int)
    for e in others:
        by_season[SEASONS[season_of(e["t0"])]] += 1
    log(f"    사건 {len(evs)}개 (계절별 {dict(by_season)})")
    if len(others) > 900:
        others = [others[i] for i in rng.choice(len(others), 900, replace=False)]
    order = rng.permutation(len(others))
    n_cal = len(others) // 3
    cal_ev, tr_ev = [others[i] for i in order[:n_cal]], [others[i] for i in order[n_cal:]]

    log(f"[2] 입력 자료 준비 (학습 {len(tr_ev)} / 보정 {len(cal_ev)} 사건)")
    tr, cal = build(tr_ev, rng), build(cal_ev, rng)
    es_u = L2.event_series(test_ev)
    te = [s for s in (sample_v2(es_u, t) for t in es_u["times"]) if s is not None]
    for s in te:
        s["eid"] = test_ev["id"]
    patches = []
    for s in tr:
        big = area(s["hist"][-1] > 0.5) >= 5
        patches += L2.crop(s, rng, 3 if big else 1)
    log(f"    학습 패치 {len(patches)}, 보정 시점 {len(cal)}, 의성 평가 시점 {len(te)}")

    log("[3] 커리큘럼 학습")
    model = SpreadNet(cstat=10)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for st, n, ep in ((1, 80, 3), (2, 80, 3), (3, 120, 4)):
        L2.train(model, opt, synth_v2(rng, st, n), ep, rng, f"{st}:합성")
    for gp in opt.param_groups:
        gp["lr"] = 1e-3
    L2.train(model, opt, patches, 8, rng, "4:사계절 위성 관측경계")

    log("[4] 계절별 등각 보정 (보정 산불 A로 맞추고 B로 검증)")
    ids = sorted({s["eid"] for s in cal})
    rng.shuffle(ids)
    half = set(ids[: len(ids) // 2])
    calA = [s for s in cal if s["eid"] in half]
    calB = [s for s in cal if s["eid"] not in half]
    pA = [L2.predict(model, s) for s in calA]
    pB = [L2.predict(model, s) for s in calB]

    def thresholds(samples, preds):
        thr = {lv: [] for lv in LEVELS}
        for k in range(len(HZ)):
            sc = [1 - p[k][(s["tgt"][k] > 0.5) & (s["hist"][-1] < 0.5)] for p, s in zip(preds, samples) if s["tmask"][k]]
            sc = np.concatenate(sc) if sc else np.array([])
            for lv in LEVELS:
                if len(sc) < 50:
                    thr[lv].append(None)
                    continue
                n = len(sc)
                thr[lv].append(float(1 - np.quantile(sc, min(math.ceil((n + 1) * lv) / n, 1.0), method="higher")))
        return thr

    glob_thr = thresholds(calA, pA)
    season_thr = {}
    for si, sn in enumerate(SEASONS):
        idx = [i for i, s in enumerate(calA) if s["season"] == si]
        t = thresholds([calA[i] for i in idx], [pA[i] for i in idx])
        season_thr[sn] = {str(lv): [t[lv][k] if t[lv][k] is not None else glob_thr[lv][k] for k in range(len(HZ))]
                          for lv in LEVELS}

    def coverage(samples, preds, thr_fn):
        out = {}
        for lv in LEVELS:
            cv = []
            for k in range(len(HZ)):
                hit = tot = 0
                for s, p in zip(samples, preds):
                    if not s["tmask"][k]:
                        continue
                    cur = s["hist"][-1] > 0.5
                    g = (s["tgt"][k] > 0.5) & ~cur
                    o = cur | (p[k] >= thr_fn(s, lv, k))
                    hit += int((o & g).sum()); tot += int(g.sum())
                cv.append(round(hit / max(tot, 1), 3) if tot else None)
            out[str(lv)] = cv
        return out

    sthr = lambda s, lv, k: season_thr[SEASONS[s["season"]]][str(lv)][k]
    cov_B = {SEASONS[si]: coverage([s for s in calB if s["season"] == si],
                                   [p for s, p in zip(calB, pB) if s["season"] == si], sthr) for si in range(4)}
    te_p = [L2.predict(model, s) for s in te]
    cov_u = coverage(te, te_p, sthr)

    log("[5] 평가: v2 vs v1 (같은 보정 산불 B, 의성)")
    v1 = SpreadNet(cstat=8)
    v1.load_state_dict(torch.load(OUT / "real_layer2_spreadnet.pt"))
    v1.eval()

    def pred_v1(s):
        return L2.predict(v1, dict(s, stat=s["stat"][:8]))

    pB1 = [pred_v1(s) for s in calB]
    k24 = HZ.index(24)
    radii = []
    for k in range(len(HZ)):
        radii.append(max(range(0, 41, 2), key=lambda r: L2.f1_of(sum((np.array(L2.growth_counts(L2.dil_pred(s, r), s, k))
                                                                     for s in tr if s["tmask"][k]), np.zeros(3, int)))))
    te_p1 = [pred_v1(s) for s in te]
    P2 = {id(s): p for s, p in zip(te, te_p)}
    P1 = {id(s): p for s, p in zip(te, te_p1)}
    M = dict(version=2, horizons_h=HZ, n_events=len(evs), n_train_events=len(tr_ev), n_cal_events=len(cal_ev),
             n_train_patches=len(patches), events_by_season=dict(by_season), dilation_radii_cells=radii,
             conformal_thresholds={str(k): v for k, v in glob_thr.items()},
             conformal_thresholds_by_season=season_thr,
             coverage_heldout_by_season=cov_B, coverage_uiseong=cov_u,
             heldout_24h=dict(v2=group_stats(calB, pB, k24), v1=group_stats(calB, pB1, k24)),
             uiseong_growth_f1=dict(v2=L2.evaluate(te, lambda s, k: P2[id(s)][k] >= 0.5),
                                    v1=L2.evaluate(te, lambda s, k: P1[id(s)][k] >= 0.5),
                                    tuned_dilation=L2.evaluate(te, lambda s, k: L2.dil_pred(s, radii[k]))))
    for name in ("v1", "v2"):
        log(f"    [{name}] 보정 산불 B, +24h")
        for g, v in M["heldout_24h"][name].items():
            log(f"      {g:12s} n={v['n']:4d} F1={v['growth_f1']:.3f} 면적비={v['area_ratio']:.2f} 작은불 과장률={v['small_overpredict']}")
    log(f"    의성 F1 v1 {M['uiseong_growth_f1']['v1']}  v2 {M['uiseong_growth_f1']['v2']}  팽창 {M['uiseong_growth_f1']['tuned_dilation']}")
    for sn, v in cov_B.items():
        log(f"    {sn} 90% 경계 커버리지(검증 B) {v['0.9']}")
    log(f"    의성 90% 커버리지 {cov_u['0.9']}")
    (OUT / "real_layer2_v2_metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), OUT / "real_layer2_v2_spreadnet.pt")
    log("완료")


if __name__ == "__main__":
    main()
