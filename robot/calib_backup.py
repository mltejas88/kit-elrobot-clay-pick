#!/usr/bin/env python3
"""Back up ElRobot calibration (leader + follower) — read-only, Station must be running.

A calibration lives in TWO places:
  1. each servo's EEPROM  - position offset + ElRobot settings (P/I/D, max torque, protection)
  2. Station's data       - each motor's calibrated range (st3215/meta queue in station_data)

This script saves both, plus station.yaml, into
    ~/KIT/calibration_backups/<YYYYmmdd-HHMMSS>/
        calibration.json   decoded per-motor values + raw EEPROM bytes (0x00-0x27)
        st3215_meta/       copy of Station's calibration queue (ranges, frozen flags)
        station.yaml       Station config at backup time
        RESTORE.md         how to restore

    /usr/bin/python3 robot/calib_backup.py
"""
import os
import asyncio
import json
import logging
import shutil
import sys
import time
from pathlib import Path

KIT = Path(os.environ.get("ELROBOT_HOME", Path.home() / "KIT"))  # backups go to $ELROBOT_HOME/calibration_backups
NC = Path(os.environ.get("NORMA_CORE", Path.home() / "KIT" / "norma-core"))
sys.path.insert(0, str(NC / "software" / "station" / "shared"))
sys.path.insert(0, str(NC))
from station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

ROLES = {"5B79016925": "follower", "5B61037136": "leader"}


def u16(b, a):
    return int.from_bytes(b[a:a + 2], "little")


def s_offset(v):  # offset register: bit 11 = sign
    return -(v & 0x7FF) if v & 0x800 else v & 0x7FF


async def read_buses():
    client = await new_station_client("localhost", logging.getLogger("backup"))
    q = asyncio.Queue()
    client.follow("st3215/inference", q)
    deadline = time.time() + 5
    while time.time() < deadline:
        entry = await asyncio.wait_for(q.get(), timeout=5)
        st = st3215.InferenceStateReader(memoryview(bytes(entry.Data)))
        buses = {}
        for bus in st.get_buses() or []:
            sn = bus.get_bus().get_serial_number()
            sn = sn.decode() if isinstance(sn, bytes) else sn
            motors = {}
            for m in bus.get_motors() or []:
                s = bytes(m.get_state())
                motors[m.get_id()] = {
                    "range_min": m.get_range_min(),
                    "range_max": m.get_range_max(),
                    "range_freezed": bool(m.get_range_freezed()) if hasattr(m, "get_range_freezed") else None,
                    "offset_raw": u16(s, 0x1F),
                    "offset_steps": s_offset(u16(s, 0x1F)),
                    "p": s[0x15], "d": s[0x16], "i": s[0x17],
                    "max_torque": u16(s, 0x10),
                    "protection_current": u16(s, 0x1C),
                    "overload_torque": s[0x24],
                    "mode": s[0x21],
                    "min_angle_limit": u16(s, 0x09),
                    "max_angle_limit": u16(s, 0x0B),
                    "voltage_v": s[0x3E] / 10,
                    "position_at_backup": u16(s, 0x38) & 0x0FFF,
                    "eeprom_0x00_0x27_hex": s[0x00:0x28].hex(),
                }
            buses[sn] = {"role": ROLES.get(sn, "unknown"), "motors": dict(sorted(motors.items()))}
        if len(buses) >= 1 and all(len(b["motors"]) == 8 for b in buses.values()):
            return buses
    raise RuntimeError("could not read all buses with 8 motors from Station")


RESTORE = """# Restore ElRobot calibration from this backup

Calibration = (1) servo EEPROM offset + settings, (2) Station ranges (st3215/meta).
A power loss does NOT erase either (EEPROM and station_data are persistent).
You need this backup only if: Station's data folder is deleted/reinstalled,
"Reset" was clicked on the Calibrate page, or a servo was replaced/reset.

## A. Station lost its ranges (servos still fine)
1. Stop Station:            pkill -x station
2. Move the current queue:  mv ~/KIT/station/station_data/<id>/st3215/meta ~/KIT/station/meta.broken
3. Copy the backup back:    cp -r st3215_meta ~/KIT/station/station_data/<id>/st3215/meta
4. Start Station and check: IK API /arms -> calibrated: true; teleop_check.py diffs small.

## B. A servo lost its EEPROM settings / was replaced
Easiest: `/usr/bin/python3 robot/calib_restore.py` (dry run) then `--apply`, then restart Station and re-run to verify.
Compare `calibration.json` (offset_raw, p/i/d, max_torque, protection_current,
overload_torque) with the live values. Re-writing EEPROM needs: unlock (0x37=0),
write the register(s), lock (0x37=1) - ask before doing this. If in doubt,
re-run calibration (follower: Auto Calibrate; leader: manual) and Save.

## C. Moving to another computer
Copy station.yaml + st3215_meta into the new Station's data folder (same
bus serials). Servo EEPROM travels with the arms.
"""


async def main():
    buses = await read_buses()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = KIT / "calibration_backups" / stamp
    out.mkdir(parents=True)

    (out / "calibration.json").write_text(json.dumps(
        {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "buses": buses}, indent=2))

    metas = list((KIT / "station" / "station_data").glob("*/st3215/meta"))
    if metas:
        shutil.copytree(metas[0], out / "st3215_meta")
    shutil.copy2(KIT / "station" / "station.yaml", out / "station.yaml")
    (out / "RESTORE.md").write_text(RESTORE)

    print(f"Backup written to {out}")
    for sn, b in buses.items():
        print(f"\n{b['role'].upper()} {sn}")
        print("  mot  range(min-max)  span  ~deg  offset  P/I/D  maxTq")
        for mid, m in b["motors"].items():
            span = (m["range_max"] - m["range_min"]) % 4096
            print(f"  {mid:3d}  {m['range_min']:4d}-{m['range_max']:4d}  {span:5d} {span*360/4096:5.0f}  "
                  f"{m['offset_steps']:+6d}  {m['p']}/{m['i']}/{m['d']}  {m['max_torque']}")
    print(f"\nFiles: {', '.join(p.name for p in sorted(out.iterdir()))}")


if __name__ == "__main__":
    asyncio.run(main())
