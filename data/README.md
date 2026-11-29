# 실데이터 (한국 · 2025년 3월 의성 산불 사례)

모두 계정 없이 받을 수 있는 공개 자료이며 원본 그대로 `raw/` 아래에 있습니다. 다운로드를 다시 실행하면 이미 받은 파일은 건너뜁니다.

| 폴더 | 내용 | 출처 | 스크립트 |
|---|---|---|---|
| `raw/gk2a/YYYYMMDD/` | 천리안 2A호 AMI L1B 원시 카운트. 한반도(33–39N, 124.5–131E)만 잘라 `.npz`로 저장했고, 보정 계수와 투영 속성은 `attrs`에 들어 있음. 채널: sw038(3.8µm), ir105, ir112, ir123, vi006(0.5km) | `s3://noaa-gk2a-pds` (NOAA–기상청) | `scripts/fetch_gk2a.py` |
| `raw/dem/` | Copernicus DEM GLO-30 1° 타일 (바다만 있는 타일은 없음) | `s3://copernicus-dem-30m` | `scripts/fetch_static.py dem` |
| `raw/worldcover/` | ESA WorldCover 2021 10m 토지피복 3° 타일 6개 (연료 유형 대용) | `s3://esa-worldcover` | `… worldcover` |
| `raw/weather/` | ERA5 시간별 기상(기온, 습도, 이슬점, 10m 바람과 돌풍, 강수, 토양수분). 화재 지역 0.1° 격자 126개 지점, 2025-03-15~31 UTC | Open-Meteo archive API | `… weather` |
| `raw/firms/` | NASA FIRMS 위성 화재 탐지점 (VIIRS SNPP·NOAA-20·NOAA-21, MODIS 표준처리) 한반도 2025-03-01~04-30. CSV, 시각은 UTC | FIRMS API (`.env`의 `FIRMS_MAP_KEY`) | `scripts/fetch_firms.py` |
| `raw/sentinel2/{pre,post}/` | Sentinel-2 L2A B8A(nir08), B12(swir22), SCL. 산불 전 2025-03-14, 후 04-08/04-11. MGRS 52SDF·52SEF 타일. dNBR로 연소 경계를 만들 때 사용 | Earth Search STAC (AWS) | `… s2` |

GK-2A 수집 범위 (UTC 기준, 의성 산불 발화는 2025-03-22 02시 무렵):
- A: 3/21 20:00 → 3/23 00:00, 1시간 간격, 5채널
- B: 3/22 01:00 → 05:00, 10분 간격, sw038·ir112·ir123 (발화 직후 감지 비교용)
- C: 3/23 01:00 → 3/28 12:00, 1시간 간격, sw038·ir112·ir123 (확산 추적용)

## 계정이나 API 키가 있어야 해서 받지 못한 것
| 자료 | 어디서 | 필요한 것 |
|---|---|---|
| 산림청 임상도 (실제 연료 유형) | https://fgis.forest.go.kr | 회원가입 / 신청 |
| 환경부 토지피복지도 (세분류) | https://egis.me.go.kr | 회원가입 |
| 기상청 낙뢰, ASOS/AWS 관측, LDAPS | https://data.kma.go.kr | 회원가입 |
| 낙뢰·산불이력 API, 국토지리정보원 DEM | https://www.data.go.kr | API 키 |
| GK-2A 산불탐지 산출물 (운영 기준선) | https://nmsc.kma.go.kr | 신청 |
| VIIRS/MODIS 화재 탐지점 | https://firms.modaps.eosdis.nasa.gov | 무료 MAP_KEY |
| 방화선·진화 효과 기록 | 공개 자료 없음 | — |
