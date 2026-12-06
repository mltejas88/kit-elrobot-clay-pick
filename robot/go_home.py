#!/usr/bin/env python3
"""Move the ElRobot FOLLOWER smoothly to a rest pose through NormaCore Station.

    /usr/bin/python3 robot/go_home.py              # to the recorded episode START pose (use before run_policy)
    /usr/bin/python3 robot/go_home.py --pose homemd   # to the home.md pose instead
    /usr/bin/python3 robot/go_home.py --time 6     # slower
    /usr/bin/python3 robot/go_home.py --dry-run    # only print current pose and the plan

Station must be running and mirroring OFF (otherwise the leader keeps driving the follower).
Goal = present position first, then torque on (no jump), then a smooth (min-jerk) path to home at 20 Hz.
"""
import asyncio
import sys
import time

import release as R
from station_py import new_station_client, send_commands
from target.gen_python.protobuf.drivers.st3215 import st3215
from target.gen_python.protobuf.station import commands, drivers

POSES = {
    # median first frame of all recorded episodes (dataset + dataset1): the pose the policy was trained to start from
    "start": [2018, 1090, 3090, 1034, 1945, 1073, 1636, 2575],
    # home.md (captured 2026-12-05 11:20): shoulder/elbow at the OPPOSITE ends and gripper closed - not a policy start pose
    "homemd": [2022, 3006, 1004, 1015, 1901, 1068, 1641, 1420],
}
IDS = list(range(1, 9))
REG_GOAL = 0x2A
HZ = 20


def sync_goals(bus, goals):
    sync = st3215.ST3215SyncWriteCommand(address=REG_GOAL, motors=[
        st3215.ST3215SyncWriteCommand_MotorWrite(motor_id=m, value=int(g).to_bytes(2, "little")) for m, g in zip(IDS, goals)])
    return commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND,
                                  body=st3215.Command(target_bus_serial=bus, sync_write=sync).encode())


async def main():
    T = float(sys.argv[sys.argv.index("--time") + 1]) if "--time" in sys.argv else 4.0
    HOME = POSES[sys.argv[sys.argv.index("--pose") + 1]] if "--pose" in sys.argv else POSES["start"]
    client = await new_station_client("localhost", R.log)
    bus, states = await R.latest_state(client, serial=R.FOLLOWER)
    cur = [int.from_bytes(states[m][R.REG_POS:R.REG_POS + 2], "little") & 0x0FFF for m in IDS]
    print("current:", cur, "\nhome:   ", HOME, "\nmove:   ", [h - c for h, c in zip(HOME, cur)])
    if "--dry-run" in sys.argv:
        return
    # hold where it is (goal = present), then torque on -> no jump
    await send_commands(client, [sync_goals(bus, cur)])
    await send_commands(client, [R.write_cmd(bus, m, R.REG_TORQUE_ENABLE, bytes([1])) for m in IDS])
    n = int(T * HZ)
    t0 = time.perf_counter()
    for k in range(1, n + 1):
        s = k / n
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5                        # min-jerk: starts and stops gently
        await send_commands(client, [sync_goals(bus, [round(c + s * (h - c)) for c, h in zip(cur, HOME)])])
        await asyncio.sleep(max(0.0, t0 + k / HZ - time.perf_counter()))
    await asyncio.sleep(1.0)
    _, states = await R.latest_state(client, serial=bus)
    now = [int.from_bytes(states[m][R.REG_POS:R.REG_POS + 2], "little") & 0x0FFF for m in IDS]
    print("reached:", now, "\nerror:  ", [n_ - h for n_, h in zip(now, HOME)])


if __name__ == "__main__":
    asyncio.run(main())
