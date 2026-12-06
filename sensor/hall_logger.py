#!/usr/bin/env python3
"""Phase 0 logger for the Pico Hall front-end (pico/main.py): live view + CSV + summary.

    cd ~/lerobot
    uv run python sensor/hall_logger.py --test idle  --seconds 10
    uv run python sensor/hall_logger.py --test press --seconds 20
    uv run python sensor/hall_logger.py --test motor --seconds 30
    uv run python sensor/hall_logger.py --test drift --seconds 300

--test is just a label for the CSV + which hints the summary prints. TARE is sent at
the start (nothing may touch the finger then), unless --no-tare. Ctrl+C ends early.
CSV: sensor/logs/<test>_<time>.csv
"""

import argparse
import csv
import glob
import statistics
import sys
import time
from pathlib import Path

import serial

LOGS = Path(__file__).resolve().parent / "logs"
SAT_LOW_MV, SAT_HIGH_MV = 100.0, 3200.0  # near the ADC rails = saturated or disconnected


def find_port() -> str:
    ports = sorted(glob.glob("/dev/serial/by-id/*MicroPython*"))
    if not ports:
        sys.exit("No MicroPython board under /dev/serial/by-id/ - plug in the Pico or pass --port")
    return ports[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="idle", help="idle | press | motor | drift | any label")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--port", default=None)
    ap.add_argument("--no-tare", action="store_true")
    a = ap.parse_args()

    port = a.port or find_port()
    ser = serial.Serial(port, 115200, timeout=0.1)
    ser.reset_input_buffer()
    print(f"port {port}")

    def send(cmd: str) -> None:
        ser.write(("\n" + cmd + "\n").encode())  # leading \n flushes junk echoed into the Pico at port open

    def wait_info(prefix: str, timeout: float = 3.0) -> str | None:
        end = time.time() + timeout
        while time.time() < end:
            line = ser.readline().decode(errors="replace").strip()
            if line.startswith("I," + prefix):
                return line
        return None

    send("INFO")
    info = wait_info("INFO")
    if not info:
        sys.exit("No reply from the Pico: is pico/main.py running? (power-cycle it)")
    print(info)
    if not a.no_tare:
        print("TARE: nothing may touch the finger for 0.5 s ...")
        send("TARE")
        print(wait_info("TARE") or "TARE reply missing")

    LOGS.mkdir(exist_ok=True)
    out = LOGS / f"{a.test}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    rows, mv_vals, d_vals = 0, [], []
    dropped, last_seq, contacts, do_changes, last_do = 0, None, 0, 0, None
    t_start = time.time()
    last_print = 0.0
    print(f"logging '{a.test}' for {a.seconds:.0f} s -> {out}   (Ctrl+C to stop)\n")
    try:
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["host_t", "seq", "t_us", "mv", "delta_mv", "contact", "do"])
            while time.time() - t_start < a.seconds:
                line = ser.readline().decode(errors="replace").strip()
                if not line.startswith("D,"):
                    if line.startswith("I,"):
                        print("\n" + line)
                    continue
                try:
                    _, seq, t_us, mv, d, contact, do = line.split(",")
                    seq, mv, d, contact, do = int(seq), float(mv), float(d), int(contact), int(do)
                except ValueError:
                    continue
                now = time.time()
                w.writerow([f"{now:.4f}", seq, t_us, mv, d, contact, do])
                rows += 1
                mv_vals.append(mv)
                d_vals.append(d)
                if last_seq is not None and seq > last_seq + 1:
                    dropped += seq - last_seq - 1
                last_seq = seq
                contacts += contact
                if last_do is not None and do != last_do:
                    do_changes += 1
                last_do = do
                if now - last_print > 0.2:
                    last_print = now
                    bar = "#" * min(40, int(abs(d) / 2))
                    print(f"\r  {mv:8.2f} mV   delta {d:+8.2f} mV   contact {contact}  DO {do}  {bar:<40}",
                          end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()

    if rows < 10:
        sys.exit("\nToo few samples received.")
    dur = time.time() - t_start
    std = statistics.pstdev(mv_vals)
    print(f"\n\n=== summary '{a.test}' ({rows} samples, {dur:.1f} s) ===")
    print(f"rate            {rows / dur:7.1f} Hz      dropped samples {dropped}")
    print(f"voltage         mean {statistics.mean(mv_vals):8.2f} mV   min {min(mv_vals):8.2f}   max {max(mv_vals):8.2f}")
    print(f"delta (vs zero) min {min(d_vals):+8.2f} mV   max {max(d_vals):+8.2f} mV   span {max(d_vals) - min(d_vals):.2f} mV")
    print(f"noise (std)     {std:7.3f} mV over the whole run")
    print(f"contact flag    {100 * contacts / rows:5.1f} % of samples     DO changes {do_changes}")
    if min(mv_vals) < SAT_LOW_MV or max(mv_vals) > SAT_HIGH_MV:
        print("!! reading near a rail: saturated (magnet too close/strong) or wiring problem")

    hints = {
        "idle": f"-> contact threshold should sit ~5x the noise: about {5 * std:.2f} mV. "
                "Want: rate ~200 Hz, 0 dropped, contact ~0 %.",
        "press": "-> note the SIGN of delta when pressed (magnet polarity) and the max delta. "
                 "Want: clear change, no saturation, back to ~0 after release.",
        "motor": "-> span here = baseline shift from the gripper motor/position (no object!). "
                 "Want: span well below the contact threshold, else shield/move the sensor or compensate.",
        "drift": "-> span over minutes = temperature/time drift. TARE before each grasp covers it if small.",
    }
    print(hints.get(a.test, ""))
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
