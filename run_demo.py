"""FireChain 데모 엔드투엔드 실행: python run_demo.py [--quick]"""
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from firechain import detect as D
from firechain import dispatch as X
from firechain import spread as S
from firechain import world as W

OUT = Path(__file__).parent / "outputs"


def log(*a):
    print(*a, flush=True)


def main(quick=False):
    t_start = time.time()
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    sc_ = 0.35 if quick else 1.0
    n = lambda k: max(6, int(k * sc_))
    OUT.mkdir(exist_ok=True)
    M = {}

    # ================= Layer 1: 감지 =================
    log("\n[Layer 1] GOES 유사 시퀀스 생성 + ConvLSTM 학습")
    mk = lambda k: [D.build_scene(rng, fire=(i % 5 != 0)) for i in range(k)]
    tr, va, te = mk(n(180)), mk(n(45)), mk(n(75))
    det = D.train_detector(*D.make_training_set(tr, rng), epochs=6, log=log)
    pv = [D.scene_probs(det, s) for s in va]
    tau = D.select_tau(pv, va, max_fa=0.05)
    tau_pix, pix_f1 = D.select_pixel_tau(pv, va)
    pt_ = [D.scene_probs(det, s) for s in te]
    m_model = D.detection_eval(pt_, te, tau)
    m_base = D.detection_eval([D.baseline_probs(s) for s in te], te, 0.5)
    M["layer1"] = dict(tau_scene=tau, tau_pixel=tau_pix, pixel_f1=pix_f1,
                       convlstm={k: v for k, v in m_model.items() if k != "latencies"},
                       static_threshold={k: v for k, v in m_base.items() if k != "latencies"})
    log(f"  ConvLSTM   : 평균 지연 {m_model['mean_latency_h']:.2f}h, 감지율 {m_model['detect_rate']:.0%}, "
        f"오경보 {m_model['false_alarm_rate']:.1%}")
    log(f"  정적임계값 : 평균 지연 {m_base['mean_latency_h']:.2f}h, 감지율 {m_base['detect_rate']:.0%}, "
        f"오경보 {m_base['false_alarm_rate']:.1%}")

    # ================= Layer 2: 확산 예측 =================
    log("\n[Layer 2] 4단계 커리큘럼 데이터 생성")
    t_rel = np.arange(2, 9)

    def sim_samples(stage, k, per=3):
        out = []
        for _ in range(k):
            w = W.make_world(rng, stage)
            r = W.simulate_fire(w, rng, 14, central=True)
            out += S.make_samples(w, r.burned, r.burned, rng.choice(t_rel, per, replace=False))
        return out

    def chain_samples(k, per=3, hours_after=14, fixed_t=None, keep=False):
        out, scenes = [], []
        for _ in range(k):
            sc = D.build_scene(rng, central=True, pre=6, hours_after=hours_after)
            fp = D.detector_footprints(det, sc, tau_pix)
            ts = [sc["ign"] + fixed_t] if fixed_t else sc["ign"] + rng.choice(t_rel, per, replace=False)
            out += S.make_samples(sc["world"], fp, sc["run"].burned, ts)
            if keep:
                scenes.append((sc, fp, ts[0]))
        return (out, scenes) if keep else out

    st1, st2, st3 = sim_samples(1, n(110)), sim_samples(2, n(110)), sim_samples(3, n(150))
    st4 = chain_samples(n(100))   # 실제(위성) 관측 경계: Layer 1 감지 누적 발자국
    replay = [st3[i] for i in rng.choice(len(st3), min(150, len(st3)), replace=False)]
    curriculum = [("1:균질 합성", st1, 3), ("2:이질 지형", st2, 3), ("3:전체 변동", st3, 4),
                  ("4:위성 관측경계", st4 + replay, 4)]
    model = S.SpreadNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for name, data, ep in curriculum:
        log(f"  커리큘럼 단계 {name}  (샘플 {len(data)})")
        S.train_stage(model, opt, data, ep, log=log, name=name)

    log("  등각 예측 보정 / 테스트")
    cal = chain_samples(n(60))
    p_cal = S.predict(model, cal)
    thr = S.conformal_thresholds(p_cal, cal)
    test_chain = chain_samples(n(60), per=2)
    test_clean = sim_samples(3, n(60), per=2)
    radii = S.fit_dilation_radii(st3[:120])
    M["layer2"] = {"horizons_h": S.HORIZONS, "dilation_radii": radii}
    for tag, ts_ in (("clean_input", test_clean), ("satellite_input", test_chain)):
        p = S.predict(model, ts_)
        M["layer2"][tag] = dict(
            firechain=S.growth_metrics(p >= 0.5, ts_),
            persistence=S.growth_metrics(S.persistence_pred(ts_), ts_),
            tuned_dilation=S.growth_metrics(S.dilation_pred(ts_, radii), ts_),
            physics_violation=S.physics_violations(p, ts_))
    p_tc = S.predict(model, test_chain)
    M["layer2"]["conformal"] = {str(k): v for k, v in S.conformal_coverage(p_tc, test_chain, thr).items()}
    M["layer2"]["conformal_thresholds"] = {str(k): v for k, v in thr.items()}
    for tag in ("clean_input", "satellite_input"):
        r = M["layer2"][tag]
        log(f"  [{tag}] 신규확산 F1 by 지평 {S.HORIZONS}h")
        for k in ("firechain", "tuned_dilation", "persistence"):
            log(f"     {k:15s} " + " ".join(f"{v:.3f}" for v in r[k]["growth_f1"]))
    for lv, v in M["layer2"]["conformal"].items():
        log(f"  등각 {float(lv):.0%} 목표 → 실측 커버리지 " + " ".join(f"{c:.3f}" for c in v["coverage"]))

    # ================= Layer 3: 배치 =================
    log("\n[Layer 3] 방화선 효과 XGBoost + 시간창 라우팅")
    Xr, yr = X.make_fireline_records(rng, 6000)
    eff = X.train_effectiveness_model(Xr[:5000], yr[:5000])
    auc = roc_auc_score(yr[5000:], eff.predict_proba(Xr[5000:])[:, 1])
    log(f"  XGBoost 방화선 효과 모델 holdout AUC = {auc:.3f}")
    _, scenes = chain_samples(n(30), hours_after=20, fixed_t=3, keep=True)
    names = ["FireChain (XGB+등각 시간창)", "XGB 제거 (개수 최대화)", "불확실성 제거 (점예측 시간창)",
             "시간창 제거", "최근접 배치", "무작위"]
    agg = {k: [] for k in names}
    example = None
    for sc, fp, t in scenes:
        w = sc["world"]
        smp = S.make_samples(w, fp, sc["run"].burned, [t])
        prob = S.predict(model, smp)[0]
        cur = fp[t]
        deadline, ptarr, outer, inner = X.arrival_windows(prob, cur, thr[0.9])
        sites = X.candidate_sites(w, cur, outer, rng)
        if len(sites) < 5:
            continue
        sf = X.site_features(w, cur, sites)
        weng = np.where(inner[sites[:, 0], sites[:, 1]], 1.0,
                        np.where(outer[sites[:, 0], sites[:, 1]], 0.7, 0.3))
        dl, pa = deadline[sites[:, 0], sites[:, 1]], ptarr[sites[:, 0], sites[:, 1]]
        true_arr = sc["run"].arrival[sites[:, 0], sites[:, 1]] - t
        xgb_v = lambda js, cs: eff.predict_proba(X.feat_matrix(sf, js, pa[js] - cs))[:, 1] * weng[js]
        bases = X.crew_bases(w)
        plans = {
            names[0]: X.plan_routes(sites, bases, xgb_v, dl),
            names[1]: X.plan_routes(sites, bases, lambda js, cs: weng[js], dl),
            names[2]: X.plan_routes(sites, bases, xgb_v, pa),
            names[3]: X.plan_routes(sites, bases, xgb_v, None),
            names[4]: X.plan_routes(sites, bases, lambda js, cs: np.ones(len(js)), None),
            names[5]: X.plan_routes(sites, bases, None, None, pick="random", rng=rng),
        }
        for k, rt in plans.items():
            agg[k].append(X.evaluate_plan(rt, sf, true_arr))
        if example is None and cur.sum() > 20:
            example = dict(sc=sc, fp=fp, t=t, prob=prob, outer=outer, sites=sites, sf=sf, plan=plans[names[0]],
                           bases=bases, xgb=xgb_v(np.arange(len(sites)), np.full(len(sites), 1.5)))
    M["layer3"] = dict(xgb_auc=auc, n_scenarios=len(agg[names[0]]), ablations={})
    log(f"  {'방식':32s} 평균효과  총보유선  위반율  미교전율  선수")
    for k in names:
        r = agg[k]
        s = {m: float(np.mean([x[m] for x in r])) for m in r[0]}
        M["layer3"]["ablations"][k] = s
        log(f"  {k:32s} {s['mean_eff']:.3f}   {s['total_held']:6.2f}   {s['violation_rate']:.1%}  "
            f"{s['unengaged_rate']:.1%}   {s['n_lines']:.1f}")

    M["runtime_s"] = time.time() - t_start
    (OUT / "metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(te, pt_, tau, m_model, m_base, test_chain, p_tc, thr, example, M, names)
    log(f"\n완료 ({M['runtime_s']:.0f}s). 결과: {OUT / 'metrics.json'}, {OUT / 'firechain_demo.png'}")


def make_figure(te, pt_, tau, m_model, m_base, test_chain, p_tc, thr, ex, M, names):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 3, figsize=(17, 10.5))

    # (a) 소형 화재의 GOES 3.9um 장면 + ConvLSTM 확률
    si = next(k for k, s in enumerate(te) if s["fire"])
    sc = te[si]
    i = list(pt_[si][0]).index(sc["ign"] + 1)
    a = ax[0, 0]
    a.imshow(sc["frames"][sc["ign"] + 1, 0], cmap="inferno")
    a.contour(pt_[si][1][i], levels=[tau], colors="cyan", linewidths=1.5)
    a.contour(sc["run"].burned[sc["ign"] + 1], levels=[0.5], colors="lime", linewidths=1)
    a.set_title("(a) 발화 +1h GOES 3.9μm\n청록: ConvLSTM 감지, 녹색: 실제 화재")
    # (b) 감지 지연 분포
    a = ax[0, 1]
    bins = np.arange(-0.5, 10.5, 1)
    a.hist([m_model["latencies"], m_base["latencies"]], bins=bins, label=[
        f"FireChain ConvLSTM (평균 {m_model['mean_latency_censored_h']:.2f}h)",
        f"정적 임계값 (평균 {m_base['mean_latency_censored_h']:.2f}h)"], color=["#2a7de1", "#aaaaaa"])
    a.set_xlabel("발화 후 감지까지 시간 (h, 9=미감지)"); a.set_ylabel("화재 수"); a.legend()
    a.set_title(f"(b) 감지 지연  (오경보율 {m_model['false_alarm_rate']:.1%} vs {m_base['false_alarm_rate']:.1%})")
    # (c) 확산 F1
    a = ax[0, 2]
    r = M["layer2"]["satellite_input"]
    x = np.arange(len(S.HORIZONS))
    for k, (lab, c) in enumerate([("firechain", "#2a7de1"), ("tuned_dilation", "#e19a2a"), ("persistence", "#aaaaaa")]):
        a.bar(x + (k - 1) * 0.27, r[lab]["growth_f1"], 0.27, label=lab, color=c)
    a.set_xticks(x, [f"+{h}h" for h in S.HORIZONS]); a.set_ylabel("신규 확산 영역 F1")
    a.set_title("(c) 확산 예측 (위성 관측 입력)"); a.legend()
    # (d) 확산 + 등각 경계
    a = ax[1, 0]
    if ex:
        w = ex["sc"]["world"]
        a.imshow(w.fuel, cmap="Greens", alpha=0.5, vmin=0, vmax=4)
        cur = ex["fp"][ex["t"]]
        a.contour(cur, [0.5], colors="red", linewidths=2)
        for lv, ls in zip(S.LEVELS, [":", "--", "-"]):
            a.contour(S.outer_set(ex["prob"][-1], cur, thr[lv][-1]), [0.5], colors="orange", linestyles=ls)
        a.contour(ex["sc"]["run"].burned[ex["t"] + 6], [0.5], colors="black", linewidths=1.2)
        a.contour(ex["prob"][-1], [0.5], colors="blue", linewidths=1.2)
        a.arrow(5, 5, w.wind[1] * 6, w.wind[0] * 6, color="k", head_width=1.2)
    a.set_title("(d) +6h 확산: 빨강=현재 관측, 파랑=예측,\n주황=등각 80/90/95% 경계, 검정=실제")
    # (e) 배치
    a = ax[1, 1]
    if ex:
        a.imshow(w.fuel, cmap="Greens", alpha=0.5, vmin=0, vmax=4)
        a.imshow(np.ma.masked_where(~w.roads, w.roads), cmap="gray_r", alpha=0.6)
        a.contour(cur, [0.5], colors="red", linewidths=2)
        a.contour(ex["outer"], [0.5], colors="orange", linestyles="--")
        s = a.scatter(ex["sites"][:, 1], ex["sites"][:, 0], c=ex["xgb"], cmap="RdYlGn", s=30, vmin=0, vmax=1,
                      edgecolors="k", linewidths=0.4)
        for k, route in enumerate(ex["plan"]):
            pts = [ex["bases"][k]] + [tuple(ex["sites"][j]) for j, _ in route]
            ys, xs = zip(*pts)
            a.plot(xs, ys, "-o", lw=2, ms=4, label=f"팀 {k + 1} ({len(route)}개 지점)")
        a.set_xlim(-1, W.N); a.set_ylim(W.N, -1); a.legend(fontsize=8, loc="lower right")
        plt.colorbar(s, ax=a, fraction=0.046, label="XGB 방화선 유지확률")
    a.set_title("(e) 팀 배치 경로 (등각 90% 시간창)")
    # (f) 절제
    a = ax[1, 2]
    ab = M["layer3"]["ablations"]
    vals = [ab[k]["mean_eff"] for k in names]
    a.barh(range(len(names)), vals, color=["#2a7de1"] + ["#aaaaaa"] * (len(names) - 1))
    for k, v in enumerate(vals):
        a.text(v + 0.005, k, f"{v:.3f}  (위반 {ab[names[k]]['violation_rate']:.0%})", va="center", fontsize=8)
    a.set_yticks(range(len(names)), names); a.invert_yaxis(); a.set_xlabel("배치 방화선의 평균 실제 유지확률")
    a.set_title("(f) 라우팅 절제 비교"); a.set_xlim(0, max(vals) * 1.35)
    fig.suptitle("FireChain 데모 — 감지 → 확산 예측 → 인력 배치 (합성 데이터)", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "firechain_demo.png", dpi=110)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
