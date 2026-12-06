#!/usr/bin/env python3
"""Phase 4: grip + lift test WITHOUT the VLA. Joints 1-7 follow taught poses; grip_daemon.py grips.

Answers "does the force grip hold the clay while the arm moves, without marks?" before the VLA is involved.

1. Teach poses (Station teleop may be ON while teaching - this only reads):
       /usr/bin/python3 sensor/lift_test.py teach pregrasp   # above the clay, jaws open around it
       /usr/bin/python3 sensor/lift_test.py teach grasp      # lowered: clay between the pads
       /usr/bin/python3 sensor/lift_test.py teach lift       # raised (e.g. 5-10 cm above grasp)
       /usr/bin/python3 sensor/lift_test.py teach place      # optional: where to put it down
       /usr/bin/python3 sensor/lift_test.py show
   Then bring the arm to its rest pose, stop teleop, hold it: /usr/bin/python3 ~/KIT/release.py --hold
2. Start the grip daemon (other terminal): grip_daemon.py --live --units mv ... (or --sim for a dry test)
3. Run:
       /usr/bin/python3 sensor/lift_test.py run              # DRY RUN: plans + daemon talk, arm not moved
       /usr/bin/python3 sensor/lift_test.py run --live --trials 3 --hold-s 5

Sequence per trial: pregrasp -> grasp -> CLOSE (wait for grip_ok) -> lift -> hold N s (watch force/slip)
-> place (or back to grasp) -> OPEN -> lift/pregrasp. Joints move slowly (--speed ticks/s).
Ctrl-C stops sending: the arm holds its last goal, the gripper stays as the daemon has it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "robot"))  # robot/release.py (Station helpers + norma-core paths)
import release  # noqa: E402

from target.gen_python.protobuf.station import commands, drivers  # noqa: E402

POSES = HERE / "lift_poses.json"
ARM_IDS = [1, 2, 3, 4, 5, 6, 7]
GRIP_CMD_ADDR, STATUS_PORT = ("127.0.0.1", 47011), 47012
REG_GOAL, REG_POS = 0x2A, 0x38


class Follower:
    """Latest follower joint state from Station (continuous)."""

    def __init__(self):
        self.pos: dict[int, int] = {}
        self.rng: dict[int, tuple[int, int]] = {}
        self.t = 0.0

    async def start(self):
        self.client = await release.new_station_client("localhost", logging.getLogger("lift"))
        self.q: asyncio.Queue = asyncio.Queue()
        self.client.follow("st3215/inference", self.q)
        asyncio.create_task(self._run())
        for _ in range(100):
            if len(self.pos) >= 7:
                return self
            await asyncio.sleep(0.02)
        raise SystemExit("no follower state from Station (running? arm powered?)")

    async def _run(self):
        st3215 = release.st3215
        while True:
            batch = [await self.q.get()]
            while not self.q.empty():
                batch.append(self.q.get_nowait())
            for entry in reversed(batch):
                st = st3215.InferenceStateReader(memoryview(bytes(entry.Data)))
                hit = False
                for bus in st.get_buses() or []:
                    sn = bus.get_bus().get_serial_number()
                    sn = sn.decode() if isinstance(sn, bytes) else sn
                    if sn != release.FOLLOWER:
                        continue
                    for m in bus.get_motors() or []:
                        s = bytes(m.get_state())
                        self.pos[m.get_id()] = int.from_bytes(s[REG_POS:REG_POS + 2], "little") & 0x0FFF
                        self.rng[m.get_id()] = (m.get_range_min(), m.get_range_max())
                    self.t, hit = time.monotonic(), True
                if hit:
                    break

    async def send_goals(self, goals: dict[int, int]):
        ids = sorted(goals)
        sync = release.st3215.ST3215SyncWriteCommand(
            address=REG_GOAL,
            motors=[release.st3215.ST3215SyncWriteCommand_MotorWrite(motor_id=i, value=int(goals[i]).to_bytes(2, "little"))
                    for i in ids])
        cmd = release.st3215.Command(target_bus_serial=release.FOLLOWER, sync_write=sync)
        await release.send_commands(self.client, [commands.DriverCommand(
            type=drivers.StationCommandType.STC_ST3215_COMMAND, body=cmd.encode())])


class Grip:
    """UDP link to grip_daemon.py."""

    def __init__(self):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.rx.bind(("127.0.0.1", STATUS_PORT))
        except OSError as e:
            raise SystemExit(f"UDP {STATUS_PORT} busy ({e}): is the hybrid runner open?")
        self.rx.setblocking(False)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.st: dict = {}
        self.t = 0.0

    def poll(self) -> dict:
        while True:
            try:
                data, _ = self.rx.recvfrom(4096)
            except BlockingIOError:
                return self.st
            try:
                self.st, self.t = json.loads(data), time.monotonic()
            except ValueError:
                pass

    def alive(self) -> bool:
        self.poll()
        return self.t > 0 and time.monotonic() - self.t < 0.3

    def send(self, **m):
        self.tx.sendto(json.dumps(m).encode(), GRIP_CMD_ADDR)

    async def wait(self, cond, timeout: float, intent: str | None = None) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if intent:
                self.send(intent=intent)
            s = self.poll()
            if not self.alive() or s.get("fault"):
                return False
            if cond(s):
                return True
            await asyncio.sleep(0.05)
        return False


async def move_to(f: Follower, name: str, target: dict[int, int], speed: float, live: bool) -> bool:
    start = {i: f.pos[i] for i in ARM_IDS}
    dist = max(abs(target[i] - start[i]) for i in ARM_IDS)
    dur = max(dist / speed, 0.3)
    print(f"  -> {name}: max {dist} ticks in {dur:.1f} s" + ("" if live else "  [dry-run: not moving]"))
    if not live:
        return True
    t0 = time.monotonic()
    while True:
        k = min(1.0, (time.monotonic() - t0) / dur)
        k = k * k * (3 - 2 * k)  # smooth start/stop
        await f.send_goals({i: round(start[i] + (target[i] - start[i]) * k) for i in ARM_IDS})
        if k >= 1.0:
            break
        await asyncio.sleep(0.04)
    end = time.monotonic() + 2.0
    while time.monotonic() < end:  # let it arrive
        err = max(abs(f.pos[i] - target[i]) for i in ARM_IDS)
        if err <= 30:
            return True
        await asyncio.sleep(0.05)
    print(f"     !! not reached (max error {max(abs(f.pos[i] - target[i]) for i in ARM_IDS)} ticks) - load/obstacle?")
    return False


async def run(a) -> None:
    poses = json.loads(POSES.read_text()) if POSES.exists() else {}
    need = ["pregrasp", "grasp", "lift"]
    missing = [p for p in need if p not in poses]
    if missing:
        raise SystemExit(f"teach these poses first: {missing} (lift_test.py teach NAME)")
    P = {n: {int(k): v for k, v in p.items()} for n, p in poses.items()}
    f = await Follower().start()
    g = Grip()
    await asyncio.sleep(0.3)
    if not g.alive():
        raise SystemExit("grip_daemon.py is not running (no status on UDP 47012)")
    s = g.poll()
    if s.get("fault") or not s.get("owner"):
        raise SystemExit(f"grip daemon not ready: state {s.get('state')} fault {s.get('fault')}")
    units = "mV" if s.get("units") == "mv" else "N"
    print(f"grip daemon: {s.get('state')} ({units})   mode: {'LIVE' if a.live else 'DRY RUN'}")
    if a.live and not a.yes and input("Teleop OFF, follower holding, clay in place? type yes: ").strip() != "yes":
        raise SystemExit("aborted")

    results = []
    for trial in range(1, a.trials + 1):
        print(f"\n=== trial {trial}/{a.trials} ===")
        r = {"trial": trial, "grip_ok": False, "held": False, "slips": 0, "f_min": None, "f_max": None, "note": ""}
        g.send(intent="open")
        await g.wait(lambda s: s.get("state") == "OPEN", 10)
        await move_to(f, "pregrasp", P["pregrasp"], a.speed, a.live)
        await move_to(f, "grasp", P["grasp"], a.speed / 2, a.live)
        print("  CLOSE: waiting for a stable grip ...")
        r["grip_ok"] = await g.wait(lambda s: s.get("grip_ok") or s.get("result") == "no_contact", a.grip_timeout, "close")
        r["grip_ok"] = r["grip_ok"] and bool(g.poll().get("grip_ok"))
        if not r["grip_ok"]:
            r["note"] = f"no grip: result {g.poll().get('result')} fault {g.poll().get('fault')}"
            print("  " + r["note"])
            g.send(intent="open")
            await g.wait(lambda s: s.get("state") == "OPEN", 10)
            await move_to(f, "pregrasp", P["pregrasp"], a.speed, a.live)
            results.append(r)
            continue
        print(f"  grip OK at {g.poll().get('force_n')} {units}")
        await move_to(f, "lift", P["lift"], a.speed / 2, a.live)
        forces, t_end = [], time.monotonic() + a.hold_s
        while time.monotonic() < t_end:  # hold in the air, watch force + slip
            s = g.poll()
            if s.get("fault") or not g.alive():
                r["note"] = f"daemon fault while lifted: {s.get('fault')}"
                break
            if isinstance(s.get("force_n"), (int, float)):
                forces.append(s["force_n"])
            g.send(intent="close")
            await asyncio.sleep(0.05)
        s = g.poll()
        r["slips"], r["held"] = s.get("slips", 0), bool(s.get("grip_ok")) and not r["note"]
        if forces:
            r["f_min"], r["f_max"] = round(min(forces), 3), round(max(forces), 3)
        print(f"  held {a.hold_s:.0f} s: grip_ok={r['held']} force {r['f_min']}..{r['f_max']} {units} slips {r['slips']}")
        await move_to(f, "place" if "place" in P else "grasp", P.get("place", P["grasp"]), a.speed / 2, a.live)
        g.send(intent="open")
        await g.wait(lambda s: s.get("state") == "OPEN", 10, "open")
        await move_to(f, "lift", P["lift"], a.speed, a.live)
        results.append(r)

    print("\n=== results ===")
    print(f" trial  grip  held  force min..max ({units})  slips  note")
    for r in results:
        print(f" {r['trial']:5}  {'yes' if r['grip_ok'] else 'NO ':4}  {'yes' if r['held'] else 'NO ':4}  "
              f"{str(r['f_min']):>7}..{str(r['f_max']):<8}           {r['slips']:5}  {r['note']}")
    print("Check the clay for marks after each trial: that is the real pass/fail.")


async def teach(name: str) -> None:
    f = await Follower().start()
    await asyncio.sleep(0.2)
    poses = json.loads(POSES.read_text()) if POSES.exists() else {}
    poses[name] = {str(i): f.pos[i] for i in ARM_IDS}
    POSES.write_text(json.dumps(poses, indent=2) + "\n")
    print(f"saved pose '{name}': {poses[name]}  -> {POSES}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teach", "show", "run"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--live", action="store_true", help="really move joints 1-7")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--hold-s", type=float, default=5.0, help="seconds held in the air")
    ap.add_argument("--speed", type=float, default=250.0, help="max joint speed, ticks/s (~22 deg/s)")
    ap.add_argument("--grip-timeout", type=float, default=12.0)
    a = ap.parse_args()
    if a.cmd == "show":
        print(POSES.read_text() if POSES.exists() else "no poses yet")
    elif a.cmd == "teach":
        if not a.name:
            sys.exit("teach needs a pose name: pregrasp | grasp | lift | place")
        asyncio.run(teach(a.name))
    else:
        try:
            asyncio.run(run(a))
        except KeyboardInterrupt:
            print("\nstopped: arm holds its last goal")


if __name__ == "__main__":
    main()
