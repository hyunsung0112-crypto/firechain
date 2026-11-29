# FireChain 데모

감지 → 확산 예측 → 인력 배치를 하나로 잇는 3계층 산불 대응 시스템의 **합성 데이터 데모**입니다.

```
python run_demo.py          # 전체 (~2분, CPU)
python run_demo.py --quick  # 축소판
```
결과: `outputs/metrics.json`, `outputs/firechain_demo.png`

| 계층 | 파일 | 구현 내용 |
|---|---|---|
| 데이터 | `firechain/world.py` | 합성 지형·연료·습도·낙뢰, 바람·경사 반영 CA 화재 시뮬레이터, GOES 유사 4채널(3.9/11.2/12.3µm, 0.64µm) 1시간 스캔(PSF 희석·연기·구름), BTD·연기 가장자리 파생 특징 |
| 1 감지 | `firechain/detect.py` | 6시간 시퀀스 ConvLSTM + 정적 컨텍스트, 정적 임계값(ch7>315K & BTD>12K) 기준선, 오경보 5% 이하로 임계값 선택, 감지 누적으로 관측 경계 생성 |
| 2 확산 | `firechain/spread.py` | 시간 주의 인코더 + U-Net, +1/2/4/6h 예측, 물리 손실(단조성·연속성·속도 상한·바람 정렬), 4단계 커리큘럼(균질 → 이질 → 전체 → Layer 1 위성 관측 경계), split conformal 80/90/95% |
| 3 배치 | `firechain/dispatch.py` | 합성 "방화선 효과 기록"으로 학습한 XGBoost, 등각 90% 경계에서 얻은 보수적 도달 시각을 시간창으로 쓰는 탐욕형 VRPTW, 절제 기준선 5종 |

## 실시간 프로그램

`FireChain_실시간.bat` 더블클릭, 또는 `python scripts/live.py`. 실행할 때마다 최신 자료로 아래를 수행하고 `live/FireChain_live.html`을 엽니다.

1. NASA FIRMS 실시간 화재점(최근 3일) → 상시 열원(제철소·시멘트 등) 제외 → 진행 중 산불 자동 탐지
2. 천리안 2A호 최근 6시간 영상 → ConvLSTM으로 FIRMS가 아직 못 잡은 새 화재 후보
3. 산불별 기상 예보(Open-Meteo) + 학습된 확산 모델 → +12/24/36/48시간 확산과 불확실성 경계

옵션: `--no-gk2a`(천리안 감지 끄기, 빠름) · `--days N` · `--replay 2025-03-24T06:00`(과거 시각을 지금처럼 재현, 보관 자료 사용) · `--no-open`.
필요: `.env`의 `FIRMS_MAP_KEY`, `outputs/`의 학습된 모델(`scripts/real_layer1.py`, `scripts/real_layer2.py`로 생성).

데모(의성 산불 되짚기) 대시보드는 `dashboard/`에 따로 있습니다.

**한계:** 모든 데이터는 합성입니다. 실제 GOES, LANDFIRE, NIFC 기록을 쓰지 않으며, 공개 벤치마크와 직접 비교한 수치도 아닙니다. 등각 보장은 픽셀 단위로 교환 가능하다는 가정에 기댄 근사입니다.
