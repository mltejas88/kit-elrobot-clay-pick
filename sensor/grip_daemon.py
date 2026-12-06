#!/usr/bin/env python3
"""Gripper force controller ("grip daemon") for the ElRobot: Hall sensor (Pico) -> motor 8 via Station.

The VLA (or you, in keyboard mode) only says CLOSE / OPEN. This loop decides HOW HARD:
close slowly until contact, ramp to the target force, hold it, react to slip, never above F_MAX.
It owns motor 8 only while active; on any fault it stops writing and reports FAULT, so the
caller can fall back to plain VLA gripper control (see README.md).

    /usr/bin/python3 sensor/grip_daemon.py --sim              # everything simulated
    /usr/bin/python3 sensor/grip_daemon.py                    # DRY RUN: real gripper state + sensor, prints writes
    /usr/bin/python3 sensor/grip_daemon.py --live             # REAL: writes motor 8 (teleop must be OFF)
    ... --set f_target_n=0.4 --set f_max_n=1.0  --sim-sensor  --port /dev/ttyACM2
    ... --units mv --mv-sign -1 --set f_target_n=15 --set f_max_n=40     # no calibration: millivolts

--units n  (default): force in newtons via calib.json (calibrate.py).
--units mv          : no calibration; "force" = sensor delta in mV (x --mv-sign, negatives -> 0).
                      All *_n settings, ramp_n_per_s and ki are then in mV. Set --mv-sign to the sign
                      delta_mv has when the pad is pressed (phase 0 "press" test).

Keyboard (type + Enter):  c close | o open | + / - target force | t tare (open only) | r reset fault | q quit
UDP for the VLA runner:   send JSON to 127.0.0.1:47011  {"intent": "close"|"open"} | {"own": false}
                          status JSON 25 Hz to 127.0.0.1:47012  {"state", "force_n", "grip_ok", "fault", ...}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "robot"))  # robot/release.py (Station helpers)

from hall import CALIB_FILE, Calibration, HallSensor, SimSensor  # noqa: E402

REG_GOAL, REG_TORQUE_LIMIT, REG_POS, REG_TORQUE_EN = 0x2A, 0x30, 0x38, 0x28
CMD_PORT, STATUS_PORT = 47011, 47012


@dataclass
class Config:
    motor_id: int = 8
    close_dir: int = -1           # closing makes the raw position SMALLER (from the recordings)
    open_norm: float = 0.95       # open position, fraction of the gripper range
    min_norm: float = 0.03        # never command beyond this (fully closed)
    close_speed: float = 0.05     # range fraction per second while searching for contact (slow!)
    open_speed: float = 0.30      # range fraction per second when opening
    contact_n: float = 0.05       # force that counts as contact (also the Pico contact flag)
    f_target_n: float = 0.30      # hold force: set to ~1.3 x F_MIN from the lift tests
    f_max_n: float = 0.80         # NEVER exceed: set below F_MAX (first visible clay mark)
    ramp_n_per_s: float = 1.0     # force ramp after contact (no step)
    ki: float = 0.20              # range fraction per (N x s): position integrator gain
    max_step: float = 0.004       # max goal change per cycle (range fraction)
    hold_tol: float = 0.10        # |F - target| < 10 % ...
    settle_s: float = 0.20        # ... for this long -> HOLD (grip_ok)
    slip_frac: float = 0.60       # F drops below 60 % of target in HOLD -> slip
    slip_boost: float = 1.20      # raise target by 20 % per slip, capped at f_max_n
    grasp_torque_limit: int = 300  # servo torque cap during the grasp (0..1000), safety backstop
    close_timeout_s: float = 8.0  # no contact in this time -> FAIL
    sensor_stale_ms: float = 50.0
    station_stale_ms: float = 200.0
    foreign_tol_raw: int = 40     # goal register differs from ours this much for 0.3 s -> someone else writes motor 8
    rate_hz: float = 50.0


# defaults when --units mv: same behaviour, values in millivolts (sensor delta) instead of newtons
MV_DEFAULTS = {"contact_n": 3.0, "f_target_n": 15.0, "f_max_n": 40.0, "ramp_n_per_s": 50.0, "ki": 0.001}


class MvScale:
    """--units mv: 'force' is the signed sensor delta in mV (pressing = positive after --mv-sign)."""

    def __init__(self, sign: int):
        self.sign = 1 if sign >= 0 else -1

    def force(self, delta_mv: float) -> float:
        return max(0.0, delta_mv * self.sign)


# ----------------------------------------------------------------------------- gripper I/O
@dataclass
class GState:
    pos: int
    goal: int
    torque_limit: int
    torque_on: bool
    rmin: int
    rmax: int
    t: float  # monotonic time of the state

    def age_ms(self) -> float:
        return (time.monotonic() - self.t) * 1000.0


class StationGripper:
    """Reads follower motor 8 from Station's st3215/inference stream; writes registers through Station."""

    def __init__(self, cfg: Config, live: bool):
        import release  # noqa: PLC0415  (Station helpers, sets up sys.path for norma-core)

        self.r, self.cfg, self.live = release, cfg, live
        self.bus = release.FOLLOWER
        self.client = None
        self._state: GState | None = None
        self._q: asyncio.Queue = asyncio.Queue()
        self._last_print = 0.0

    async def start(self) -> None:
        self.client = await self.r.new_station_client("localhost", logging.getLogger("grip"))
        self.client.follow("st3215/inference", self._q)
        asyncio.create_task(self._consume())
        for _ in range(100):
            if self._state:
                return
            await asyncio.sleep(0.02)
        raise RuntimeError("no state for the follower gripper from Station (running? arm powered?)")

    async def _consume(self) -> None:
        st3215 = self.r.st3215
        while True:
            batch = [await self._q.get()]
            while not self._q.empty():
                batch.append(self._q.get_nowait())
            for entry in reversed(batch):  # newest first; stop at the first one with our bus
                st = st3215.InferenceStateReader(memoryview(bytes(entry.Data)))
                found = False
                for bus in st.get_buses() or []:
                    sn = bus.get_bus().get_serial_number()
                    sn = sn.decode() if isinstance(sn, bytes) else sn
                    if sn != self.bus:
                        continue
                    for m in bus.get_motors() or []:
                        if m.get_id() == self.cfg.motor_id:
                            s = bytes(m.get_state())
                            u16 = lambda a: int.from_bytes(s[a:a + 2], "little")  # noqa: E731
                            self._state = GState(u16(REG_POS) & 0x0FFF, u16(REG_GOAL) & 0x0FFF, u16(REG_TORQUE_LIMIT),
                                                 bool(s[REG_TORQUE_EN]), m.get_range_min(), m.get_range_max(),
                                                 time.monotonic())
                            found = True
                if found:
                    break

    def state(self) -> GState | None:
        return self._state

    async def write(self, addr: int, value: int) -> None:
        if not self.live:
            now = time.monotonic()
            if now - self._last_print > 0.5:  # dry run: show (rate-limited) what would be written
                self._last_print = now
                print(f"\n  [dry-run] would write motor {self.cfg.motor_id} reg 0x{addr:02X} = {value}")
            return
        await self.r.send_commands(self.client, [self.r.write_cmd(self.bus, self.cfg.motor_id, addr,
                                                                  int(value).to_bytes(2, "little"))])


class SimGripper:
    """Simulated servo + clay: position follows the goal; an object sits at OBJECT_NORM."""

    OBJECT_NORM, STIFFNESS_N, SPEED_RAW = 0.62, 25.0, 400.0

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rmin, self.rmax = 1387, 2709
        self.pos = self.goal = float(self.rmin + 0.95 * (self.rmax - self.rmin))
        self.limit = 1000
        self._t = time.monotonic()
        self.object_present = True

    async def start(self) -> None:
        pass

    def _step(self) -> None:
        now = time.monotonic()
        dt, self._t = now - self._t, now
        d = self.goal - self.pos
        self.pos += max(-self.SPEED_RAW * dt, min(self.SPEED_RAW * dt, d))

    def norm(self) -> float:
        return (self.pos - self.rmin) / (self.rmax - self.rmin)

    def force(self) -> float:
        self._step()
        pen = (self.OBJECT_NORM - self.norm()) if self.object_present else 0.0  # closing lowers norm
        return max(0.0, pen * self.STIFFNESS_N)

    def state(self) -> GState:
        self._step()
        return GState(int(self.pos), int(self.goal), self.limit, True, self.rmin, self.rmax, time.monotonic())

    async def write(self, addr: int, value: int) -> None:
        if addr == REG_GOAL:
            self.goal = float(value)
        elif addr == REG_TORQUE_LIMIT:
            self.limit = value


# ----------------------------------------------------------------------------- controller
class GripController:
    def __init__(self, cfg: Config, grip, sensor, cal: Calibration):
        self.cfg, self.grip, self.sensor, self.cal = cfg, grip, sensor, cal
        self.state = "IDLE"           # IDLE (not owning) / OPEN / CLOSING / SQUEEZE / HOLD / RELEASE / FAULT
        self.fault: str | None = None
        self.result: str | None = None  # last grasp outcome: ok / no_contact / slip_limit / over_force
        self.intent = "open"
        self.goal_norm: float | None = None
        self.f_ref = 0.0
        self.f_target = cfg.f_target_n
        self.force = 0.0
        self.settled_since: float | None = None
        self.close_started = 0.0
        self.slips = 0
        self.taring_until = 0.0
        self.orig_limit: int | None = None
        self._last_goal_raw: int | None = None
        self._foreign_since: float | None = None

    # --- helpers
    def _raw(self, norm: float, g: GState) -> int:
        return int(round(g.rmin + norm * (g.rmax - g.rmin)))

    def _norm(self, raw: int, g: GState) -> float:
        return (raw - g.rmin) / max(g.rmax - g.rmin, 1)

    async def _set_goal(self, norm: float, g: GState) -> None:
        norm = max(self.cfg.min_norm, min(self.cfg.open_norm, norm))
        self.goal_norm = norm
        raw = self._raw(norm, g)
        if raw != self._last_goal_raw:
            self._last_goal_raw = raw
            await self.grip.write(REG_GOAL, raw)

    async def take_ownership(self) -> None:
        g = self.grip.state()
        self.orig_limit = g.torque_limit if g.torque_limit > 0 else 1000
        self.goal_norm = self._norm(g.pos, g)  # start from where the gripper IS (no jump)
        self._last_goal_raw = None
        self.state, self.fault, self.intent = "OPEN", None, "open"

    async def release_ownership(self, why: str | None = None) -> None:
        """Stop writing motor 8 (fallback: the VLA takes it from its current position)."""
        g = self.grip.state()
        if g and self.state != "IDLE":
            await self._set_goal(self._norm(g.pos, g), g)  # hold where it is ...
            if self.orig_limit:
                await self.grip.write(REG_TORQUE_LIMIT, self.orig_limit)  # ... with normal strength
        self.state = "FAULT" if why else "IDLE"
        self.fault = why

    def tare_async(self) -> None:
        self.taring_until = time.monotonic() + 1.0  # TARE pauses the stream ~0.5 s: don't call it stale
        threading.Thread(target=self.sensor.tare, daemon=True).start()

    # --- one control cycle
    async def tick(self, dt: float) -> None:
        cfg, now = self.cfg, time.monotonic()
        g = self.grip.state()
        smp = self.sensor.latest()
        if self.state in ("IDLE", "FAULT"):
            if smp:
                self.force = self.cal.force(smp.delta_mv)
            return

        # safety checks -> FAULT (= stop writing, caller falls back to plain VLA)
        if g is None or g.age_ms() > cfg.station_stale_ms:
            return await self.release_ownership("station_state_stale")
        if now > self.taring_until:
            if smp is None or smp.age_ms() > cfg.sensor_stale_ms:
                return await self.release_ownership("sensor_stale")
            if smp.mv < 100 or smp.mv > 3200:
                return await self.release_ownership("sensor_saturated_or_disconnected")
        live = getattr(self.grip, "live", True)  # dry run writes nothing, so the register can't match
        if live and self._last_goal_raw is not None and abs(g.goal - self._last_goal_raw) > cfg.foreign_tol_raw:
            self._foreign_since = self._foreign_since or now
            if now - self._foreign_since > 0.3:
                return await self.release_ownership("foreign_writer_on_motor8 (teleop on?)")
        else:
            self._foreign_since = None

        if now < self.taring_until:
            return  # hold still while taring
        self.force = F = self.cal.force(smp.delta_mv)
        contact = F >= cfg.contact_n or smp.contact == 1
        step = lambda amount: max(-cfg.max_step, min(cfg.max_step, amount))  # noqa: E731

        if F > cfg.f_max_n and self.state in ("CLOSING", "SQUEEZE", "HOLD"):
            self.result = "over_force"  # abort the grasp: open, never squeeze again on its own
            self.state = "RELEASE"
            await self._set_goal(self.goal_norm - cfg.close_dir * cfg.max_step * 2, g)  # back off (open)
            return

        if self.state == "OPEN":
            if self.goal_norm < cfg.open_norm:
                await self._set_goal(self.goal_norm + cfg.open_speed * dt, g)
            if self.intent == "close":
                self.tare_async()
                await self.grip.write(REG_TORQUE_LIMIT, cfg.grasp_torque_limit)
                self.state, self.close_started, self.slips, self.result = "CLOSING", now, 0, None
                self.f_target = cfg.f_target_n

        elif self.state == "CLOSING":
            if self.intent == "open":
                self.state = "RELEASE"
            elif contact:
                self.state, self.f_ref, self.settled_since = "SQUEEZE", F, None
            elif now - self.close_started > cfg.close_timeout_s or self.goal_norm <= cfg.min_norm + 1e-3:
                self.result = "no_contact"
                self.state = "RELEASE"
            else:
                await self._set_goal(self.goal_norm + cfg.close_dir * cfg.close_speed * dt, g)

        elif self.state in ("SQUEEZE", "HOLD"):
            if self.intent == "open":
                self.state = "RELEASE"
                return
            self.f_ref = min(self.f_target, self.f_ref + cfg.ramp_n_per_s * dt)
            err = self.f_ref - F  # >0: too little force -> close more
            mv = step(cfg.ki * err * dt)
            mv = min(mv, cfg.close_speed * dt)  # never close faster than the slow approach (no lunge after a force drop)
            await self._set_goal(self.goal_norm + cfg.close_dir * mv, g)
            ok = abs(F - self.f_target) <= cfg.hold_tol * self.f_target
            if self.state == "SQUEEZE":
                if ok and self.f_ref >= self.f_target:
                    self.settled_since = self.settled_since or now
                    if now - self.settled_since >= cfg.settle_s:
                        self.state, self.result = "HOLD", "ok"
                else:
                    self.settled_since = None
            elif F < cfg.slip_frac * self.f_target:  # HOLD: force collapsed -> slip
                self.slips += 1
                new = min(self.f_target * cfg.slip_boost, cfg.f_max_n)
                if new <= self.f_target + 1e-9:
                    self.result = "slip_limit"  # already at f_max: cannot squeeze more without damage
                self.f_target = self.f_ref = new
                self.state, self.settled_since = "SQUEEZE", None

        elif self.state == "RELEASE":
            await self.grip.write(REG_TORQUE_LIMIT, self.orig_limit or 1000)
            await self._set_goal(self.goal_norm - cfg.close_dir * cfg.open_speed * dt, g)
            if self.goal_norm >= cfg.open_norm - 1e-3:
                self.state = "OPEN"
                if self.intent == "close":  # re-close only on a NEW close command
                    self.intent = "open"

    def status(self) -> dict:
        smp = self.sensor.latest()
        return {"t": time.time(), "state": self.state, "owner": self.state not in ("IDLE", "FAULT"),
                "grip_ok": self.state == "HOLD", "result": self.result, "fault": self.fault,
                "force_n": round(self.force, 4), "f_target_n": round(self.f_target, 4),
                "units": "mv" if isinstance(self.cal, MvScale) else "n",
                "goal_norm": None if self.goal_norm is None else round(self.goal_norm, 4),
                "slips": self.slips, "sensor_age_ms": None if smp is None else round(smp.age_ms(), 1)}


# ----------------------------------------------------------------------------- main
class Udp(asyncio.DatagramProtocol):
    def __init__(self, on_msg):
        self.on_msg = on_msg

    def datagram_received(self, data, addr):
        try:
            self.on_msg(json.loads(data.decode()))
        except (ValueError, UnicodeDecodeError):
            pass


def parse_cfg(sets: list[str], units: str = "n") -> Config:
    cfg = Config()
    if units == "mv":
        for k, v in MV_DEFAULTS.items():
            setattr(cfg, k, v)
    names = {f.name: f.type for f in fields(Config)}
    for s in sets:
        k, _, v = s.partition("=")
        if k not in names:
            sys.exit(f"unknown setting {k}; known: {', '.join(names)}")
        setattr(cfg, k, type(getattr(cfg, k))(v))
    if cfg.f_target_n >= cfg.f_max_n:
        sys.exit("f_target_n must be below f_max_n")
    return cfg


async def amain(a) -> None:
    cfg = parse_cfg(a.set, a.units)
    unit = "mV" if a.units == "mv" else "N"
    step_kb = 2.0 if a.units == "mv" else 0.05  # +/- key step
    loop = asyncio.get_running_loop()

    if a.sim:
        grip = SimGripper(cfg)
        sensor = SimSensor(grip.force)
        cal = MvScale(1) if a.units == "mv" else Calibration.identity(sensor.mv_per_n)
    else:
        if a.units == "mv":
            cal = MvScale(a.mv_sign)
        elif a.sim_sensor:
            cal = Calibration.identity(40.0)
        elif not CALIB_FILE.exists():
            sys.exit(f"no {CALIB_FILE}: run calibrate.py first, or use --units mv")
        else:
            cal = Calibration.load(CALIB_FILE)
        grip = StationGripper(cfg, live=a.live)
        sensor = SimSensor(lambda: 0.0) if a.sim_sensor else HallSensor(a.port)
    sensor.start()
    await grip.start()
    g = grip.state()
    mode = "SIMULATION" if a.sim else ("LIVE - writes motor 8" if a.live else "DRY RUN (no writes)")
    print(f"mode: {mode}\nsensor: {sensor.port}   gripper pos {g.pos} (range {g.rmin}-{g.rmax}), "
          f"torque {'on' if g.torque_on else 'off'}, limit {g.torque_limit}")
    print(f"units: {unit}" + (f" (sensor delta x {a.mv_sign:+d}, no calibration)" if a.units == "mv" else " (calib.json)"))
    print("config:", json.dumps(asdict(cfg)))
    if a.live and not a.yes:
        if input("Station teleop OFF and the arm safe? type yes: ").strip() != "yes":
            sys.exit("aborted")

    ctl = GripController(cfg, grip, sensor, cal)
    await ctl.take_ownership()

    def on_cmd(msg: dict) -> None:
        if msg.get("intent") in ("close", "open"):
            ctl.intent = msg["intent"]
        if isinstance(msg.get("target"), (int, float)):  # hold force for the NEXT close (phase 2 tests), <= f_max
            ctl.cfg.f_target_n = max(ctl.cfg.contact_n, min(float(msg["target"]), 0.9 * ctl.cfg.f_max_n))
            print(f"target -> {ctl.cfg.f_target_n:g}")
        if msg.get("own") is False:
            asyncio.ensure_future(ctl.release_ownership())
        if msg.get("own") is True and ctl.state in ("IDLE", "FAULT"):
            asyncio.ensure_future(ctl.take_ownership())

    await loop.create_datagram_endpoint(lambda: Udp(on_cmd), local_addr=("127.0.0.1", CMD_PORT))
    status_tx, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, remote_addr=("127.0.0.1", STATUS_PORT))

    keys: asyncio.Queue = asyncio.Queue()
    if not a.no_keyboard:
        def kb():
            for line in sys.stdin:
                loop.call_soon_threadsafe(keys.put_nowait, line.strip().lower())
            loop.call_soon_threadsafe(keys.put_nowait, "q")
        threading.Thread(target=kb, daemon=True).start()
        print("keys: c close | o open | + / - target | t tare | r reset fault | q quit")

    script = list(a.script.split(",")) if a.script else []  # e.g. "2:c,8:o,12:q" for tests
    t0 = last = time.monotonic()
    last_status = last_print = 0.0
    period = 1.0 / cfg.rate_hz
    while True:
        now = time.monotonic()
        while script and now - t0 >= float(script[0].split(":")[0]):
            keys.put_nowait(script.pop(0).split(":")[1])
        while not keys.empty():
            k = keys.get_nowait()
            if k == "q":
                await ctl.release_ownership()
                st = ctl.status()
                print(f"\nquit - last state {st}")
                sensor.close()
                return
            if k == "c":
                ctl.intent = "close"
            elif k == "o":
                ctl.intent = "open"
            elif k in ("+", "-"):
                ctl.f_target = max(step_kb, min(cfg.f_max_n * 0.95, ctl.f_target + (step_kb if k == "+" else -step_kb)))
                cfg.f_target_n = ctl.f_target
            elif k == "t" and ctl.state == "OPEN":
                ctl.tare_async()
            elif k == "x" and hasattr(sensor, "dead"):  # test: simulated sensor stops
                sensor.dead = True
            elif k == "r" and ctl.state == "FAULT":
                await ctl.take_ownership()
        await ctl.tick(now - last)
        last = now
        if now - last_status >= 0.04:
            last_status = now
            status_tx.sendto(json.dumps(ctl.status()).encode())
        if now - last_print >= (0.5 if a.sim or a.log else 0.2):
            last_print = now
            s = ctl.status()
            line = (f"{s['state']:8} F {s['force_n']:7.3f} {unit}  target {s['f_target_n']:.2f}  goal {s['goal_norm']}  "
                    f"result {s['result']}  fault {s['fault']}  sensor_age {s['sensor_age_ms']} ms")
            print(line if (a.sim or a.log) else "\r" + line.ljust(120), end="\n" if (a.sim or a.log) else "", flush=True)
        await asyncio.sleep(max(0.0, period - (time.monotonic() - now)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="really write motor 8 through Station")
    ap.add_argument("--yes", action="store_true", help="skip the live confirmation")
    ap.add_argument("--sim", action="store_true", help="simulate gripper + clay + sensor")
    ap.add_argument("--sim-sensor", action="store_true", help="real Station state, fake sensor (force 0)")
    ap.add_argument("--port", default=None, help="Pico serial port (default: auto)")
    ap.add_argument("--units", choices=["n", "mv"], default="n",
                    help="n = newtons via calib.json; mv = raw sensor delta in millivolts (no calibration)")
    ap.add_argument("--mv-sign", type=int, choices=[1, -1], default=1,
                    help="--units mv: sign of delta_mv when the pad is pressed (from the phase 0 press test)")
    ap.add_argument("--set", action="append", default=[], help="override a Config value, e.g. f_target_n=0.4")
    ap.add_argument("--no-keyboard", action="store_true")
    ap.add_argument("--script", default="", help="timed keys for tests, e.g. '1:c,6:o,9:q'")
    ap.add_argument("--log", action="store_true", help="one status line per 0.5 s instead of a live line")
    a = ap.parse_args()
    if a.live and (a.sim or a.sim_sensor):
        sys.exit("--live needs the real sensor and the real gripper")
    try:
        asyncio.run(amain(a))
    except KeyboardInterrupt:
        print("\ninterrupted (motor 8 keeps its last goal)")


if __name__ == "__main__":
    main()
