#!/usr/bin/env python3
"""Restore servo EEPROM calibration (offset + ElRobot settings) from a calib_backup.py backup.

Station must be running. Default = DRY RUN (only shows differences).

    /usr/bin/python3 robot/calib_restore.py              # compare live vs newest backup
    /usr/bin/python3 robot/calib_restore.py --apply      # write back the differing registers
    /usr/bin/python3 robot/calib_restore.py --backup DIR # use a specific backup folder

Restored registers (EEPROM): max torque 0x10, protection current 0x1C, offset 0x1F,
overload torque 0x24, P/D/I 0x15-0x17. A motor is only written while its torque is OFF
(changing the offset with torque on can make the joint jump) - motors with torque on are skipped.
Station ranges (st3215/meta) are compared too; if those differ, see RESTORE.md case A.
"""
import os
import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release import latest_state, write_cmd, new_station_client, send_commands, st3215  # noqa: E402

KIT = Path(os.environ.get("ELROBOT_HOME", Path.home() / "KIT"))
REGS = {  # name: (address, length)
    "max_torque": (0x10, 2),
    "p_d_i": (0x15, 3),
    "protection_current": (0x1C, 2),
    "offset": (0x1F, 2),
    "overload_torque": (0x24, 1),
}
LOCK = 0x37


async def all_buses(client):
    """{serial: {id: (state_bytes, range_min, range_max)}} for every bus."""
    q = asyncio.Queue()
    client.follow("st3215/inference", q)
    out = {}
    for _ in range(20):
        entry = await asyncio.wait_for(q.get(), timeout=5)
        st = st3215.InferenceStateReader(memoryview(bytes(entry.Data)))
        for bus in st.get_buses() or []:
            sn = bus.get_bus().get_serial_number()
            sn = sn.decode() if isinstance(sn, bytes) else sn
            out[sn] = {m.get_id(): (bytes(m.get_state()), m.get_range_min(), m.get_range_max())
                       for m in bus.get_motors() or []}
        if len(out) >= 2:
            break
    return out


async def main():
    args = sys.argv[1:]
    apply = "--apply" in args
    if "--backup" in args:
        bdir = Path(args[args.index("--backup") + 1]).expanduser()
    else:
        bdir = sorted((KIT / "calibration_backups").glob("*/calibration.json"))[-1].parent
    bfile = bdir if bdir.is_file() else bdir / "calibration.json"   # --backup accepts a folder or a .json file
    backup = json.loads(bfile.read_text())["buses"]
    bdir = bfile
    print(f"Backup: {bdir}\nMode:   {'APPLY' if apply else 'dry run (add --apply to write)'}\n")

    client = await new_station_client("localhost", logging.getLogger("restore"))
    live = await all_buses(client)
    todo, range_diff = [], []

    for sn, b in backup.items():
        if sn not in live:
            print(f"{b['role']} {sn}: NOT connected - skipped")
            continue
        for mid_s, m in b["motors"].items():
            mid = int(mid_s)
            if mid not in live[sn]:
                print(f"{b['role']} motor {mid}: not found")
                continue
            s, rmin, rmax = live[sn][mid]
            want = bytes.fromhex(m["eeprom_0x00_0x27_hex"])
            if (rmin, rmax) != (m["range_min"], m["range_max"]):
                range_diff.append(f"{b['role']} motor {mid}: Station range {rmin}-{rmax}, backup {m['range_min']}-{m['range_max']}")
            def same(n, a, ln):
                if n == "offset":   # servo keeps only 12 bits: 0x09C7 == 0xF9C7 (same -1593 mod 4096)
                    return (int.from_bytes(s[a:a + ln], "little") & 0xFFF) == (int.from_bytes(want[a:a + ln], "little") & 0xFFF)
                return s[a:a + ln] == want[a:a + ln]
            diffs = [(n, a, want[a:a + ln]) for n, (a, ln) in REGS.items() if not same(n, a, ln)]
            if not diffs:
                continue
            for n, a, v in diffs:
                print(f"{b['role']:8} motor {mid}: {n:18} live {s[a:a + len(v)].hex()}  backup {v.hex()}")
            if s[0x28]:
                print(f"{b['role']:8} motor {mid}: torque is ON - skipped (release it first)")
                continue
            todo.append((sn, b["role"], mid, diffs))

    if range_diff:
        print("\nStation ranges differ (restore st3215_meta, RESTORE.md case A):")
        print("\n".join("  " + r for r in range_diff))
    if not todo:
        print("\nServo EEPROM matches the backup - nothing to write." if not range_diff else "")
        return
    if not apply:
        print(f"\n{len(todo)} motor(s) differ. Run again with --apply to restore.")
        return

    for sn, role, mid, diffs in todo:
        # one command at a time: unlock -> registers -> lock (a batched lock was lost in testing)
        for addr, val in [(LOCK, bytes([0]))] + [(a, v) for _, a, v in diffs] + [(LOCK, bytes([1]))]:
            await send_commands(client, [write_cmd(sn, mid, addr, val)])
            await asyncio.sleep(0.3)
        print(f"wrote {role} motor {mid}: {', '.join(n for n, _, _ in diffs)}")

    await asyncio.sleep(1.0)
    live = await all_buses(client)
    for sn, role, mid, _ in todo:
        s = live[sn][mid][0]
        print(f"{role} motor {mid}: lock={'ON' if s[0x37] else 'OFF (re-run --apply)'}"
              f"  pos now {int.from_bytes(s[0x38:0x3A], 'little') & 0xFFF}")
    print("\nStation caches servo EEPROM and does not re-read it after a write, so to VERIFY:\n"
          "  ~/KIT/run_station.sh restart && /usr/bin/python3 robot/calib_restore.py\n"
          "(should say: Servo EEPROM matches the backup)")


if __name__ == "__main__":
    asyncio.run(main())
