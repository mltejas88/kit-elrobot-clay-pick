#!/usr/bin/env python3
"""Phase 1: calibrate the Hall finger sensor, sensor mV -> newtons, with known weights.

Lay the finger so the sensor pad faces UP and is level. Place known masses on the pad
(weigh them first on the kitchen scale: coins, nuts, small cups of water...). For each
one, type its grams and press Enter: the sensor is averaged for 2 s. Go up, then back
down (hysteresis). Saves calib.json used by grip_daemon.py.

    /usr/bin/python3 sensor/calibrate.py
    /usr/bin/python3 sensor/calibrate.py --port /dev/ttyACM2

Tip: cover the clay's range: about 2 g ... 200 g (0.02 ... 2 N). Use a small rigid plate
the size of a clay contact patch, so the load spreads like a real grasp.
"""

import argparse
import sys

from hall import CALIB_FILE, Calibration, HallSensor

G = 9.81 / 1000.0  # newtons per gram


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--seconds", type=float, default=2.0)
    a = ap.parse_args()

    s = HallSensor(a.port).start()
    print(f"sensor on {s.port}")
    input("Pad facing up, NOTHING on it (plate removed). Enter to TARE ... ")
    print(s.tare() or "!! no TARE reply - check the Pico")
    base, base_sd, n = s.mean_delta(a.seconds)
    print(f"zero check: {base:+.2f} mV (noise {base_sd:.2f} mV, {n} samples)\n")

    plate = input("Mass of the plate you put under the weights, in grams (0 if none): ").strip()
    plate_g = float(plate or 0)
    pts: list[tuple[float, float, float]] = [(base, 0.0, base_sd)]
    print("Now for each load: put it on (plate + weights), wait until still, type TOTAL grams on the")
    print("weights (without the plate), Enter. Empty line = finish. Go up, then down again.\n")
    while True:
        txt = input("grams on the plate (Enter = done): ").strip()
        if not txt:
            break
        try:
            grams = float(txt) + plate_g
        except ValueError:
            print("  number please")
            continue
        m, sd, n = s.mean_delta(a.seconds)
        newtons = grams * G
        pts.append((m, newtons, sd))
        print(f"  {grams:7.1f} g = {newtons:6.3f} N  ->  delta {m:+8.2f} mV  (noise {sd:.2f} mV, {n} samples)")
    s.close()

    if len(pts) < 4:
        sys.exit("Need at least 3 loads. Nothing saved.")

    # sign = direction the reading moves under load
    heaviest = max(pts, key=lambda p: p[1])
    sign = 1 if heaviest[0] >= 0 else -1
    # merge loading/unloading points of the same force (hysteresis -> average)
    by_n: dict[float, list[float]] = {}
    for mv, nw, _ in pts:
        by_n.setdefault(round(nw, 4), []).append(mv * sign)
    merged = sorted((sum(v) / len(v), nw) for nw, v in by_n.items())
    # monotonic check: more force must give more signal
    bad = [(a, b) for a, b in zip(merged, merged[1:]) if b[0] <= a[0]]
    hyst = max((max(v) - min(v) for v in by_n.values() if len(v) > 1), default=0.0)

    print("\n force N   signal mV (sign-corrected, avg of up/down)")
    for mv, nw in merged:
        print(f"  {nw:6.3f}   {mv:8.2f}")
    sens = (merged[-1][0] - merged[0][0]) / max(merged[-1][1] - merged[0][1], 1e-9)
    noise = max(p[2] for p in pts)
    print(f"\nsign {sign:+d}   sensitivity ~{sens:.1f} mV/N   noise {noise:.2f} mV "
          f"-> resolution ~{noise / max(sens, 1e-9):.3f} N   hysteresis up/down max {hyst:.2f} mV")
    if bad:
        print("!! signal does not rise with force between", bad, "- redo those points (pad settling?)")
    cal = Calibration(sign, [(mv, nw) for mv, nw in merged])
    cal.save(CALIB_FILE, {"sensitivity_mv_per_n": sens, "noise_mv": noise, "hysteresis_mv": hyst,
                          "raw_points": [[mv, nw] for mv, nw, _ in pts]})
    print(f"saved {CALIB_FILE}")


if __name__ == "__main__":
    main()
