"""Laptop side of the Pico Hall sensor (see PROTOCOL.md): background reader + calibration.

Used by calibrate.py and grip_daemon.py. Pure Python (runs with /usr/bin/python3).

    s = HallSensor()            # auto-finds the MicroPython board
    s.start(); s.tare()
    smp = s.latest()            # Sample or None; smp.age_ms() tells freshness
    cal = Calibration.load()    # calib.json from calibrate.py
    newtons = cal.force(smp.delta_mv)
"""

from __future__ import annotations

import glob
import json
import math
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent
CALIB_FILE = HERE / "calib.json"


@dataclass
class Sample:
    seq: int
    mv: float
    delta_mv: float
    contact: int
    do: int
    host_t: float  # time.monotonic() when received

    def age_ms(self) -> float:
        return (time.monotonic() - self.host_t) * 1000.0


def find_port() -> str:
    ports = sorted(glob.glob("/dev/serial/by-id/*MicroPython*"))
    if not ports:
        raise RuntimeError("no MicroPython board under /dev/serial/by-id/ (plug in the Pico or pass a port)")
    return ports[0]


class HallSensor:
    """Reads the Pico stream in a thread; latest() is always the newest sample."""

    def __init__(self, port: str | None = None):
        self.port = port or find_port()
        self._ser = serial.Serial(self.port, 115200, timeout=0.05)
        self._lock = threading.Lock()
        self._latest: Sample | None = None
        self._infos: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.dropped = 0
        self.received = 0
        self._last_seq: int | None = None

    def start(self) -> "HallSensor":
        self._ser.reset_input_buffer()
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        self._ser.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                line = self._ser.readline().decode(errors="replace").strip()
            except serial.SerialException:
                time.sleep(0.05)  # unplugged: latest() goes stale -> callers fall back
                continue
            if line.startswith("D,"):
                try:
                    _, seq, _t, mv, d, contact, do = line.split(",")
                    smp = Sample(int(seq), float(mv), float(d), int(contact), int(do), time.monotonic())
                except ValueError:
                    continue
                with self._lock:
                    if self._last_seq is not None and smp.seq > self._last_seq + 1:
                        self.dropped += smp.seq - self._last_seq - 1
                    self._last_seq = smp.seq
                    self._latest = smp
                    self.received += 1
            elif line.startswith("I,"):
                with self._lock:
                    self._infos.append(line)

    def latest(self) -> Sample | None:
        with self._lock:
            return self._latest

    def send(self, cmd: str) -> None:
        self._ser.write(("\n" + cmd + "\n").encode())  # leading \n flushes junk echoed into the Pico at port open

    def request(self, cmd: str, reply_prefix: str, timeout: float = 3.0) -> str | None:
        with self._lock:
            self._infos.clear()
        self.send(cmd)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                for i, line in enumerate(self._infos):
                    if line.startswith("I," + reply_prefix):
                        return self._infos.pop(i)
            time.sleep(0.01)
        return None

    def tare(self) -> str | None:
        """Zero the sensor. Nothing may touch the finger pad during the ~0.5 s."""
        return self.request("TARE", "TARE")

    def mean_delta(self, seconds: float) -> tuple[float, float, int]:
        """Average delta_mv over a window -> (mean, std, n)."""
        vals, last = [], None
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            s = self.latest()
            if s and s.seq != last:
                vals.append(s.delta_mv)
                last = s.seq
            time.sleep(0.002)
        if not vals:
            return float("nan"), float("nan"), 0
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        return m, sd, len(vals)


class SimSensor:
    """Stand-in for tests without hardware: force comes from a callback (e.g. simulated gripper)."""

    def __init__(self, force_fn, mv_per_n: float = 40.0, noise_mv: float = 0.4):
        self.force_fn, self.mv_per_n, self.noise_mv = force_fn, mv_per_n, noise_mv
        self.dropped = self.received = 0
        self.port = "sim"
        self._seq = 0
        self.dead = False  # test hook: True = stream stopped

    def start(self) -> "SimSensor":
        return self

    def close(self) -> None:
        pass

    def tare(self) -> str:
        return "I,TARE,sim"

    def latest(self) -> Sample:
        if self.dead:
            return Sample(self._seq, 1650.0, 0.0, 0, 0, time.monotonic() - 1.0)
        self._seq += 1
        self.received += 1
        d = self.force_fn() * self.mv_per_n + random.gauss(0, self.noise_mv)
        return Sample(self._seq, 1650 + d, d, int(abs(d) > 2.0), 0, time.monotonic())


class Calibration:
    """delta_mv -> newtons, piecewise-linear through measured points (no curve-fit surprises)."""

    def __init__(self, sign: int, points: list[tuple[float, float]]):
        self.sign = 1 if sign >= 0 else -1
        self.points = sorted(points)  # (signed_mv * sign, newtons), increasing

    @classmethod
    def load(cls, path: Path = CALIB_FILE) -> "Calibration":
        d = json.loads(Path(path).read_text())
        return cls(d["sign"], [tuple(p) for p in d["points"]])

    @classmethod
    def identity(cls, mv_per_n: float = 40.0) -> "Calibration":
        """For simulation only."""
        return cls(1, [(0.0, 0.0), (mv_per_n * 10, 10.0)])

    def save(self, path: Path = CALIB_FILE, extra: dict | None = None) -> None:
        d = {"sign": self.sign, "points": self.points, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        d.update(extra or {})
        Path(path).write_text(json.dumps(d, indent=2) + "\n")

    def force(self, delta_mv: float) -> float:
        x = delta_mv * self.sign
        pts = self.points
        if x <= pts[0][0]:
            return max(0.0, pts[0][1])
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return max(0.0, y0 + (y1 - y0) * (x - x0) / (x1 - x0 or 1e-9))
        (x0, y0), (x1, y1) = pts[-2], pts[-1]  # beyond the last point: extrapolate the last segment
        return max(0.0, y1 + (y1 - y0) * (x - x1) / (x1 - x0 or 1e-9))
