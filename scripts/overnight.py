"""밤샘 자동 실행: 천리안 다운로드 완료 대기 → 평가·학습 → 결과 요약(RESULTS.md) → GitHub 푸시 → 텔레그램 요약.

사용: pythonw scripts/overnight.py   (창 없이, 로그는 outputs/overnight_log.txt)
안전장치: 커밋 전 .env 의 모든 키 문자열이 올라갈 파일에 들어 있지 않은지 검사, 있으면 푸시 중단.
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "outputs" / "overnight_log.txt"
GIT = r"C:\Program Files\Git\cmd\git.exe"
PY = sys.executable.replace("pythonw.exe", "python.exe")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}\n")


def run(args, timeout, name):
    log(f"▶ {name} 시작")
    t = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        try:
            r = subprocess.run([PY] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                               env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
            log(f"   시간 초과 ({timeout // 60}분)")
    log(f"{'✔' if ok else '✘'} {name} {'완료' if ok else '실패'} ({(time.time() - t) / 60:.0f}분)")
    return ok


def git(*a):
    return subprocess.run([GIT, *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def load(name):
    p = ROOT / "outputs" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def results_md():
    d, o, v3 = load("detection_compare_2026.json"), load("official_eval_2022_2026.json"), load("real_layer2_v3_metrics.json")
    v2, v1 = load("real_layer2_v2_metrics.json"), load("real_layer2_metrics.json")
    L = [f"# FireChain 결과 요약\n\n자동 생성 {datetime.now():%Y-%m-%d %H:%M}. 세부 수치는 `outputs/*.json`.\n"]
    if o:
        L.append("## 공식 산불 기록(산림청 2022~2026) 대비 NASA VIIRS 탐지율\n\n| 산불 크기 | 건수 | VIIRS 탐지율 | 첫 탐지 지연(중앙값) |\n|---|---|---|---|")
        for k, v in o["by_area"].items():
            L.append(f"| {k} | {v['n']} | {v['rate']:.1%} | {v['median_latency_min']}분 |")
        L.append(f"\n남한 VIIRS 화재점(상시 열원 제외) 중 산불 기록과 맞지 않는 비율: {o['viirs_unmatched'] / max(o['viirs_points_2026'], 1):.0%}\n")
    if d:
        names = {"kma_final": "기상청 방식 재현(연속 확인)", "kma_single": "기상청 방식 재현(단일 영상)",
                 "convlstm": "FireChain ConvLSTM v1(3월 1주일)", "convlstm_v2": "FireChain ConvLSTM v2(사계절)",
                 "viirs": "NASA VIIRS"}
        names = {k: n for k, n in names.items() if k in d["summary"]["전체"]}
        L.append("## 감지 비교 (2026년 공식 산불, 발생 후 2시간 이내)\n\n| 방법 | 1ha 미만 | 1ha 이상 | 전체 | 지연 중앙값(전체) |\n|---|---|---|---|---|")
        s = d["summary"]
        for k, n in names.items():
            L.append(f"| {n} | {s['1ha 미만'][k]['rate']:.1%} | {s['1ha 이상'][k]['rate']:.1%} | {s['전체'][k]['rate']:.1%} | "
                     f"{s['전체'][k]['median_latency_min']}분 |")
        L.append(f"\n산불 수: 1ha 미만 {s['1ha 미만']['n']}, 1ha 이상 {s['1ha 이상']['n']}. "
                 f"남한 육지 시간당 탐지 화소(오탐 규모): {s['background_pixels_per_hour']}. {d['note']}\n")
        L.append("![감지 비교](outputs/detection_compare_2026.png)\n")
    l1v2 = load("real_layer1_v2_metrics.json")
    if l1v2:
        bgp, hr = l1v2["val_bg_pixels_per_hour"], l1v2["val_viirs_pixel_hit_rate"]
        L.append("## 감지 모델 v2 (사계절 재학습)\n\n"
                 f"2023-02~2025-12 라벨 시각 {l1v2['n_label_hours']}개(12개월 모두), 학습 패치 {l1v2['n_train_patches']}개. "
                 "임계값은 검증 시각에서 남한 육지 배경 오탐 화소 수를 기상청 방식 재현(연속 확인)과 같게 맞춤.\n\n"
                 "| 방법 | 검증 VIIRS 화재 화소 탐지율 | 배경 오탐 화소/시각 |\n|---|---|---|")
        for k, n in (("convlstm_v2", "FireChain ConvLSTM v2"), ("convlstm_v1", "FireChain ConvLSTM v1"),
                     ("kma_final", "기상청 방식 재현(연속 확인)"), ("kma_single", "기상청 방식 재현(단일 영상)")):
            L.append(f"| {n} | {hr[k]:.1%} | {bgp[k]} |")
        L.append("")
    dp = load("dispatch_uiseong.json")
    if dp:
        L.append(f"## 대응 계획: 의성 산불 마을 경보 (+24h, OpenStreetMap 마을 {dp['n_villages']}곳)\n\n"
                 "| 방법 | 재현율 | 정밀도 | 도달 전 경보 | 선행 시간 중앙값 |\n|---|---|---|---|---|")
        for k, v in dp["village_alert"].items():
            L.append(f"| {k} | {v['recall']:.0%} | {v['precision']:.0%} | {v['warned_before_arrival']} | {v['median_lead_h']}h |")
        L.append("\n실시간 프로그램은 '주의' 이상 산불에 위험 마을(점추정 48h), 가장 빠른 119안전센터(OSRM 도로 주행시간), "
                 "방화선 후보(도로·임도)를 표시. 90% 경계는 정밀도가 낮아 경보에 쓰지 않음.\n")
    if v1 and v2:
        L.append("## 확산 예측 (의성 2025, 신규 연소 F1, +12/24/36/48h)\n")
        L.append(f"- v1(봄 대형 산불): {v1['growth_f1']['firechain']}")
        L.append(f"- v2(사계절·작은 불): {v2['uiseong_growth_f1']['v2']}")
        if v3:
            L.append(f"- v3(+ASOS 돌풍·습도·강수): {v3['uiseong_growth_f1']['v2']}")
        L.append(f"- 단순 팽창: {v2['uiseong_growth_f1']['tuned_dilation']}")
        if v3:
            L.append(f"\n학습 미사용 산불 +24h — v2 작은 불 과장률 {v2['heldout_24h']['v2']['전체']['small_overpredict']}, "
                     f"v3 {v3['heldout_24h']['v2']['전체']['small_overpredict']}; "
                     f"F1 v2 {v2['heldout_24h']['v2']['전체']['growth_f1']}, v3 {v3['heldout_24h']['v2']['전체']['growth_f1']}\n")
    L.append("## 한계\n\n- 기상청 산불탐지는 원 산출물이 아니라 ATBD를 재현한 것(구름 판정 단순화, 나대지·도심 2차 검사 생략, 연속 확인 간격 10분/1시간).\n"
             "- 천리안 공개 저장소(NOAA)는 2023-02부터라 감지 v2 학습은 2023-02~2025-12.\n"
             "- 2026년 감지 비교는 66건이라 1건 차이가 약 1.5%p.\n"
             "- 대응 계획의 주행시간은 교통 미반영, 마을 위치는 OpenStreetMap.\n- 확산 v3의 ASOS 입력은 과거 실측을 완벽한 예보로 가정.\n"
             "- 위험 등급 기준(5·30·100km²)은 임의 설정.\n")
    (ROOT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def safe_to_push():
    keys = [l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines()
            if "=" in l and not l.lstrip().startswith("#") and len(l.split("=", 1)[1].strip()) >= 12]
    if git("check-ignore", ".env").returncode != 0:
        return False, ".env 가 무시 목록에 없음"
    staged = git("diff", "--cached", "--name-only").stdout.split()
    for f in staged:
        p = ROOT / f
        if p.is_file() and p.stat().st_size < 20_000_000:
            txt = p.read_bytes().decode("utf-8", errors="ignore")
            for k in keys:
                if k in txt:
                    return False, f"키 문자열 발견: {f}"
    return True, f"{len(staged)}개 파일 검사 통과"


def main():
    log("===== 밤샘 자동 실행 시작 =====")
    dl = ROOT / "outputs" / "gk2a_fires_log.txt"
    for _ in range(12 * 30):                         # 최대 12시간 대기
        if dl.exists() and "완료" in dl.read_text(encoding="utf-8", errors="ignore"):
            break
        time.sleep(120)
    log("천리안 다운로드 완료 확인" if "완료" in dl.read_text(encoding="utf-8", errors="ignore") else "다운로드 대기 시간 초과 — 받은 것만으로 진행")
    run(["scripts/eval_detection_2026.py"], 4 * 3600, "감지 비교 (기상청 재현 vs FireChain vs VIIRS)")
    run(["scripts/eval_official.py", "--all"], 5 * 3600, "공식 산불 평가 2022~2026")
    run(["scripts/real_layer2_v3.py"], 4 * 3600, "확산 모델 v3 학습")
    summary = results_md()
    log("RESULTS.md 작성")
    gi = ROOT / ".gitignore"
    extra = ["live/FireChain_live.html", "outputs/*_log.txt", "outputs/v3tmp/", "outputs/gk2a_fire_selection_full.json"]
    cur = gi.read_text(encoding="utf-8")
    gi.write_text(cur + "".join(f"{e}\n" for e in extra if e not in cur), encoding="utf-8")
    git("add", "-A")
    ok, why = safe_to_push()
    log(f"키 검사: {why}")
    pushed = False
    if ok:
        msg = ("실데이터 FireChain: 감지 비교(기상청 FF 재현 vs ConvLSTM vs VIIRS), 공식 산불 평가 2022~2026, "
               "확산 v2·v3, 실시간 프로그램·알림\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
        c = git("commit", "-m", msg)
        log(f"커밋: {c.stdout.strip()[:200]} {c.stderr.strip()[:200]}")
        p = git("push")
        pushed = p.returncode == 0
        log(f"푸시 {'성공' if pushed else '실패'}: {p.stderr.strip()[:300]}")
    else:
        git("reset")
        log("키 검사 실패 → 커밋·푸시 중단")
    try:
        sys.path.insert(0, str(ROOT))
        from firechain import notify
        lines = [l for l in summary.splitlines() if l.startswith("|") and "---" not in l][:14]
        notify.send("🌙 FireChain 밤샘 작업 끝\n" + ("GitHub 업로드 완료" if pushed else "GitHub 업로드 안 됨 (로그 확인)")
                    + "\n\n" + "\n".join(lines)[:3500])
    except Exception as e:
        log(f"텔레그램 실패: {e}")
    log("===== 끝 =====")


if __name__ == "__main__":
    main()
