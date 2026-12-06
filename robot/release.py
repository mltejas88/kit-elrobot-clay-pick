#!/usr/bin/env python3
"""Gently release (torque OFF) ElRobot motors through NormaCore Station.

Instead of cutting torque at once (arm drops), the holding torque limit is
ramped down over ~3 s so the arm sinks slowly, then torque is switched off and
the torque limit restored to 1000 (so later moves have full strength).

Station must be running (it owns the serial port). Uses station_py from the
norma-core checkout - run with the system python:

    /usr/bin/python3 robot/release.py              # all motors 1-8, gentle
    /usr/bin/python3 robot/release.py 8 1          # only gripper + base
    /usr/bin/python3 robot/release.py --instant    # no ramp (arm drops!)
    /usr/bin/python3 robot/release.py --check      # only print torque state
    /usr/bin/python3 robot/release.py --hold       # SAFE torque on: hold where it is (no motion)
    Acts on the FOLLOWER by default; add --leader for the leader arm.
"""
import os
import asyncio
import logging
import sys
from pathlib import Path

NC = Path(os.environ.get("NORMA_CORE", Path.home() / "KIT" / "norma-core"))  # path to a norma-core checkout
sys.path.insert(0, str(NC / "software" / "station" / "shared"))
sys.path.insert(0, str(NC))

from station_py import new_station_client, send_commands  # noqa: E402
from target.gen_python.protobuf.station import commands, drivers  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
log = logging.getLogger("release")

REG_TORQUE_ENABLE = 0x28
REG_TORQUE_LIMIT = 0x30   # RAM, 2 bytes, 0..1000
REG_POS = 0x38
RAMP = [700, 450, 300, 200, 120, 60, 25, 0]   # torque-limit steps
RAMP_DT = 0.4                                  # seconds per step  (~3.2 s total)


FOLLOWER, LEADER = "5B79016925", "5B61037136"


async def latest_state(client, timeout=3.0, serial=None):
    """Return (bus_serial, {motor_id: state_bytes}) from the newest inference frame
    (only the bus with this serial number if given)."""
    q = asyncio.Queue()
    client.follow("st3215/inference", q)
    end = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < end:
        entry = await asyncio.wait_for(q.get(), timeout=timeout)
        state = st3215.InferenceStateReader(memoryview(bytes(entry.Data)))
        for bus in state.get_buses() or []:
            info = bus.get_bus()
            motors = bus.get_motors() or []
            if info and motors:
                sn = info.get_serial_number()
                sn = sn.decode() if isinstance(sn, bytes) else sn
                if serial and sn != serial:
                    continue
                return sn, {m.get_id(): bytes(m.get_state()) for m in motors}
    raise RuntimeError("no ST3215 bus state from Station (is it running and the arm powered?)")


def write_cmd(bus, motor, addr, value: bytes):
    c = st3215.Command(target_bus_serial=bus,
                       write=st3215.ST3215WriteCommand(motor_id=motor, address=addr, value=value))
    return commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND, body=c.encode())


def describe(states, ids):
    rows = []
    for m in ids:
        s = states.get(m)
        if not s:
            rows.append(f"  motor {m}: no data")
            continue
        tq = s[REG_TORQUE_ENABLE]
        lim = int.from_bytes(s[REG_TORQUE_LIMIT:REG_TORQUE_LIMIT + 2], "little")
        pos = int.from_bytes(s[REG_POS:REG_POS + 2], "little") & 0x0FFF
        rows.append(f"  motor {m}: torque={'ON ' if tq else 'off'} limit={lim:4d} pos={pos}")
    return "\n".join(rows)


async def main():
    args = sys.argv[1:]
    instant, check = "--instant" in args, "--check" in args
    ids = [int(a) for a in args if a.isdigit()] or list(range(1, 9))

    client = await new_station_client("localhost", log)
    want = LEADER if "--leader" in args else FOLLOWER
    bus, states = await latest_state(client, serial=want)
    print(f"Bus {bus} ({'leader' if bus == LEADER else 'follower'}) - before:\n{describe(states, ids)}")
    if check:
        return

    if "--hold" in args:
        # Safe hold: goal = present position, then torque on (plain per-motor writes).
        # Writing the goal alone already enables torque on these servos.
        await send_commands(client, [write_cmd(bus, m, 0x2A,
                            (int.from_bytes(states[m][REG_POS:REG_POS + 2], "little") & 0x0FFF).to_bytes(2, "little"))
                            for m in ids])
        await asyncio.sleep(0.2)
        await send_commands(client, [write_cmd(bus, m, REG_TORQUE_ENABLE, bytes([1])) for m in ids])
        await asyncio.sleep(0.8)
        _, states = await latest_state(client, serial=bus)
        print(f"After hold:\n{describe(states, ids)}")
        off = [m for m in ids if states.get(m) and not states[m][REG_TORQUE_ENABLE]]
        print("RESULT:", "all holding ✅" if not off else f"NOT holding: {off} ❌")
        return

    if not instant:
        print(f"Ramping torque limit down over ~{len(RAMP) * RAMP_DT:.1f} s (arm sinks slowly)...")
        for lim in RAMP:
            await send_commands(client, [write_cmd(bus, m, REG_TORQUE_LIMIT, lim.to_bytes(2, "little")) for m in ids])
            await asyncio.sleep(RAMP_DT)

    await send_commands(client, [write_cmd(bus, m, REG_TORQUE_ENABLE, bytes([0])) for m in ids])
    await asyncio.sleep(0.3)
    # restore full torque limit (RAM) so the next "torque on" has normal strength
    await send_commands(client, [write_cmd(bus, m, REG_TORQUE_LIMIT, (1000).to_bytes(2, "little")) for m in ids])
    await asyncio.sleep(0.6)

    _, states = await latest_state(client, serial=bus)
    print(f"After:\n{describe(states, ids)}")
    still_on = [m for m in ids if states.get(m) and states[m][REG_TORQUE_ENABLE]]
    print("RESULT:", "all released ✅" if not still_on else f"still ON: {still_on} ❌")


if __name__ == "__main__":
    asyncio.run(main())
