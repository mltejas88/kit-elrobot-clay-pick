# Hall-sensor grip-force module

**Status: implemented and bench-tested, but not connected to the gripper in the final robot runs.**
The final runs used plain position control of the gripper. Everything here is ready for when the sensor is mounted
in the jaw ([`../hardware/gripper/`](../hardware/gripper/)).

## Idea
The learned policy decides **when** to grip; this module decides **how hard**:
close slowly until contact → ramp to a small target force → hold → react to slip → never exceed `f_max`.
If anything fails (sensor unplugged, timeout), it releases motor 8 and the plain policy takes over.

```
KY-024 (AH49E) ─► Raspberry Pi Pico ─USB serial─► grip_daemon.py (laptop, 50 Hz) ─station─► motor 8
                                                     ▲ UDP 47011 intent (close/open)   │ UDP 47012 status
                                                     │                                 ▼
                                   policy/run_policy_hybrid.py (policy drives joints 1–7, grasp gate, fallback)
```

## Files
| File | What |
|---|---|
| `PROTOCOL.md` | Pico ↔ laptop serial protocol |
| `pico/main.py` | reference MicroPython firmware (streams the sensor at ~200 Hz) |
| `hall.py` | shared: serial reader, calibration, simulated sensor |
| `hall_logger.py` | hardware checks: noise, press, motor interference, drift (CSV) |
| `calibrate.py` | known weights → `calib.json` (mV → newtons) |
| `phase2.py` | clay force limits: one grip per target force |
| `grip_daemon.py` | the force controller (+ fault handling, keyboard, UDP interface) |
| `lift_test.py` | grip + lift with taught poses, without the policy |
| `sample_logs/` | example sensor logs (idle, press) |

Uses the robot helpers in [`../robot/`](../robot/) (`release.py`) and needs `pyserial`.

## What was tested
- Sensor on the Pico: rest ≈ 1806 mV, noise ≈ 1.4–2.4 mV; a firm press **lowers** the voltage by 250–650 mV (→ `--mv-sign -1`).
- **Live grasp on clay with the daemon:** contact detected, stable **HOLD** at 40–55 mV (peak 73 mV), clean release.
  ```bash
  python grip_daemon.py --live --units mv --mv-sign -1 --set contact_n=12 --set f_target_n=40 --set f_max_n=120 --set close_timeout_s=15 --log
  ```
- `grip_daemon.py --sim` (simulated gripper, clay and sensor) and `run_policy_hybrid.py` in dry-run mode.

**Not done:** clay force limits on the final jaw, the lift test, and robot runs with the hybrid runner.

## Usage
```bash
python grip_daemon.py --sim                 # everything simulated
python grip_daemon.py                       # real sensor + gripper state, DRY RUN (prints what it would write)
python grip_daemon.py --live --units mv ... # REAL: writes motor 8 (teleop must be OFF)
```
Keys (type + Enter): `c` close, `o` open, `+`/`-` target force, `t` tare, `r` reset fault, `q` quit.
