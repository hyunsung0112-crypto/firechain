"""GK-2A AMI L1B 전구(FD) 자료에서 한반도 영역만 HTTP 범위요청으로 잘라 저장.

출처: NOAA Open Data Dissemination - s3://noaa-gk2a-pds (계정 불필요)
사용: python scripts/fetch_gk2a.py OUT_DIR START END STEP_MIN [채널...]
  예) python scripts/fetch_gk2a.py data/raw/gk2a 2025-03-21T20:00 2025-03-22T12:00 10
"""
import io
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np

BASE = "https://noaa-gk2a-pds.s3.amazonaws.com/AMI/L1B/FD"
RES = {"vi006": "fd005ge", "vi004": "fd010ge", "vi005": "fd010ge", "vi008": "fd010ge"}
DEFAULT_CH = ["sw038", "ir105", "ir112", "ir123", "vi006"]
BOX = dict(lat=(33.0, 39.0), lon=(124.5, 131.0))   # 한반도(남한 중심)


class RangeFile(io.RawIOBase):
    """HTTP Range 요청 기반 읽기 전용 파일 (블록 캐시)."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.nbytes = 0

    def close(self): pass                      # h5py를 두 번 여닫으며 같은 캐시를 다시 쓰기 위해
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            a, b = i * self.block, min((i + 1) * self.block, self.size) - 1
            for k in range(4):
                try:
                    req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        self.cache[i] = r.read()
                    break
                except Exception:
                    if k == 3:
                        raise
                    time.sleep(2 * (k + 1))
            self.nbytes += len(self.cache[i])
        return self.cache[i]

    def prefetch(self, a, b):
        """[a, b) 바이트를 한 번의 범위 요청으로 받아 블록 캐시에 채움 (h5py 잠금 밖에서 호출 → 스레드 병렬)."""
        i0, i1 = a // self.block, (min(b, self.size) - 1) // self.block
        todo = [i for i in range(i0, i1 + 1) if i not in self.cache]
        if not todo:
            return
        lo, hi = todo[0] * self.block, min((todo[-1] + 1) * self.block, self.size) - 1
        for k in range(4):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                break
            except Exception:
                if k == 3:
                    raise
                time.sleep(2 * (k + 1))
        self.nbytes += len(data)
        for i in range(todo[0], todo[-1] + 1):
            self.cache[i] = data[(i - todo[0]) * self.block:(i - todo[0] + 1) * self.block]

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out = bytearray()
        while len(out) < n:
            p = self.pos + len(out)
            i = p // self.block
            out += self._blk(i)[p - i * self.block:][:n - len(out)]
        buf[:n] = out
        self.pos += n
        return n


def latlon_to_linecol(lat, lon, a):
    """CGMS LRIT/HRIT 정규 정지궤도 투영 (GK-2A 파일 속성 사용)."""
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    req, rpol, h = a["earth_equatorial_radius"], a["earth_polar_radius"], a["nominal_satellite_height"]
    c_lat = np.arctan((rpol ** 2 / req ** 2) * np.tan(lat))
    rl = rpol / np.sqrt(1 - ((req ** 2 - rpol ** 2) / req ** 2) * np.cos(c_lat) ** 2)
    r1 = h - rl * np.cos(c_lat) * np.cos(lon - a["sub_longitude"])
    r2 = -rl * np.cos(c_lat) * np.sin(lon - a["sub_longitude"])
    r3 = rl * np.sin(c_lat)
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    x = np.rad2deg(np.arctan(-r2 / r1))
    y = np.rad2deg(np.arcsin(r3 / rn))      # GK-2A 파일은 lfac<0, 북쪽 y>0 (image_upperleft_y>0)
    col = a["coff"] + x * a["cfac"] / 2 ** 16
    line = a["loff"] + y * a["lfac"] / 2 ** 16
    return line, col


def _attrs(f):
    out = {}
    for k, v in list(f.attrs.items()) + list(f["image_pixel_values"].attrs.items()):
        if k in ("DIMENSION_LIST", "_NCProperties"):
            continue
        if isinstance(v, bytes):
            out[k] = v.decode(errors="ignore")
        elif isinstance(v, np.ndarray) and v.size == 1:
            out[k] = v.item()
        elif isinstance(v, (int, float, np.number)):
            out[k] = float(v)
    return out


def fetch_one(out_dir, t, ch):
    stamp = t.strftime("%Y%m%d%H%M")
    dst = Path(out_dir) / t.strftime("%Y%m%d") / f"gk2a_{ch}_{stamp}_korea.npz"
    if dst.exists():
        return ch, stamp, "skip", 0
    url = f"{BASE}/{t:%Y%m/%d/%H}/gk2a_ami_le1b_{ch}_{RES.get(ch, 'fd020ge')}_{stamp}.nc"
    try:
        rf = RangeFile(url)
    except urllib.error.HTTPError as e:
        return ch, stamp, f"없음({e.code})", 0
    rf.prefetch(0, 1 << 20)                       # 헤더·청크 색인 (h5py 밖에서)
    with h5py.File(io.BufferedReader(rf, 1 << 16), "r") as f:
        a = _attrs(f)
        la, lo = np.meshgrid(np.linspace(*BOX["lat"], 25), np.linspace(*BOX["lon"], 25))
        ln, cl = latlon_to_linecol(la, lo, a)
        l0, l1 = int(np.floor(ln.min())) - 2, int(np.ceil(ln.max())) + 2
        c0, c1 = int(np.floor(cl.min())) - 2, int(np.ceil(cl.max())) + 2
        d = f["image_pixel_values"]
        need = []
        try:                                       # 필요한 압축 청크의 바이트 위치
            cy, cx = d.chunks
            for k in range(d.id.get_num_chunks()):
                ci = d.id.get_chunk_info(k)
                y, x = ci.chunk_offset
                if y < l1 and y + cy > l0 and x < c1 and x + cx > c0:
                    need.append((ci.byte_offset, ci.byte_offset + ci.size))
        except Exception:
            need = []
    if need:                                       # h5py 잠금 밖에서 한 번에 받기 → 스레드 병렬 효과
        rf.prefetch(min(n[0] for n in need), max(n[1] for n in need))
    with h5py.File(io.BufferedReader(rf, 1 << 16), "r") as f:
        img = f["image_pixel_values"][l0:l1, c0:c1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, counts=img, line0=l0, col0=c0, attrs=json.dumps(a))
    return ch, stamp, "ok", rf.nbytes


def main():
    out, start, end, step = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    chans = sys.argv[5:] or DEFAULT_CH
    t, t_end = datetime.fromisoformat(start), datetime.fromisoformat(end)
    jobs = []
    while t <= t_end:
        jobs += [(t, c) for c in chans]
        t += timedelta(minutes=step)
    total, t0 = 0, time.time()
    with ThreadPoolExecutor(12) as ex:
        for i, (ch, stamp, st, nb) in enumerate(ex.map(lambda j: fetch_one(out, *j), jobs)):
            total += nb
            if st != "ok" or i % 20 == 0:
                print(f"[{i + 1}/{len(jobs)}] {stamp} {ch}: {st}  누적 {total / 1e6:.0f}MB  {time.time() - t0:.0f}s",
                      flush=True)
    print(f"완료: {len(jobs)}건, 전송 {total / 1e6:.0f}MB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
