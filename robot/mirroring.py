#!/usr/bin/env python3
"""Start/stop leader->follower mirroring through NormaCore Station (same as the UI toggle).
    /usr/bin/python3 robot/mirroring.py stop
    /usr/bin/python3 robot/mirroring.py start"""
import os
import asyncio, logging, sys
from pathlib import Path
NC = Path(os.environ.get("NORMA_CORE", Path.home() / "KIT" / "norma-core"))  # path to a norma-core checkout
sys.path.insert(0, str(NC / "software" / "station" / "shared")); sys.path.insert(0, str(NC))
from station_py import new_station_client, send_commands  # noqa: E402
from target.gen_python.protobuf.station import commands, drivers  # noqa: E402
from target.gen_python.protobuf.drivers.motors_mirroring import mirroring as mm  # noqa: E402
FOLLOWER, LEADER = "5B79016925", "5B61037136"
log = logging.getLogger("mirroring")


async def main(action):
    client = await new_station_client("localhost", log)
    bus = lambda s: mm.MirroringBus(type=mm.BusType.MBT_ST3215, unique_id=s)
    cmd = mm.Command(type=mm.CommandType.CT_STOP_MIRROR if action == "stop" else mm.CommandType.CT_START_MIRROR,
                     source=bus(LEADER), targets=[bus(FOLLOWER)])
    await send_commands(client, [commands.DriverCommand(type=drivers.StationCommandType.STC_MOTOR_MIRRORING_COMMAND, body=cmd.encode())])
    print(f"sent {action} mirroring: leader {LEADER} -> follower {FOLLOWER}")

asyncio.run(main(sys.argv[1]))
