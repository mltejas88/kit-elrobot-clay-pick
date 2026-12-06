# Pico <-> laptop protocol (Hall gripper sensor) - contract v1

The Pico firmware (any language: MicroPython, C SDK, Arduino) must follow this; the laptop
side (`hall.py`, `hall_logger.py`, `calibrate.py`, `grip_daemon.py`) depends on it.
Reference implementation: `pico/main.py`.

## Transport
- USB CDC serial (shows up as `/dev/ttyACM*` / `/dev/serial/by-id/...`). Baud value is ignored.
- ASCII lines ending in `\n` (`\r\n` is fine). Max 120 characters per line.
- The Pico streams continuously from power-up; the laptop may connect at any time.

## Pico -> laptop
### Data line, at a fixed rate (default 200 Hz)
```
D,<seq>,<t_us>,<mv>,<delta_mv>,<contact>,<do>
```
| Field | Type | Meaning |
|---|---|---|
| `seq` | int | +1 per data line (gaps = dropped lines). Any start value. |
| `t_us` | int | Pico microsecond timer (may wrap; laptop uses its own clock) |
| `mv` | float, 2 decimals | sensor voltage in mV, averaged over the oversampling window |
| `delta_mv` | float | `mv - zero_mv` (zero set by TARE). Sign = magnet polarity, not fixed. |
| `contact` | 0/1 | `abs(delta_mv) > thr_mv`, thr_mv = max(K x noise_std, 2.0 mV) |
| `do` | 0/1 | KY-024 digital output (comparator), raw pin level |

### Info line (replies, events)
```
I,<WORD>,<key=value,...>
```
Required replies: `I,INFO,...`, `I,TARE,zero_mv=..,noise_mv=..,thr_mv=..`, `I,PONG`,
`I,ERR,<text>`. Any other `I,` line is allowed and ignored by the laptop.

## Laptop -> Pico (commands, one per line)
| Command | Effect | Reply |
|---|---|---|
| `TARE` | average ~0.5 s, set zero_mv + noise_mv + thr_mv. Data lines may pause during it. | `I,TARE,...` |
| `K <float>` | contact threshold multiplier | `I,INFO,...` |
| `RATE <hz>` | data rate, 10..500 | `I,INFO,...` |
| `OS <n>` | ADC oversampling count | `I,INFO,...` |
| `INFO` | report settings | `I,INFO,rate_hz=..,oversample=..,k=..,zero_mv=..,noise_mv=..,thr_mv=..` |
| `PING` | liveness | `I,PONG` |

Unknown commands -> `I,ERR,...`, never a crash. A TARE at boot is recommended.

## Rules
- **The Pico never drives the servo.** It only measures. (The gripper servo is on Station's bus.)
- **KY-024 powered from 3.3 V** (Pico 3V3 OUT), AO -> GP26/ADC0, ground -> AGND. Never 5 V.
- Calibration (mV -> newtons) lives on the **laptop** (`calib.json`), so the firmware stays simple.
- Timing: the laptop treats the sensor as **lost if no data line arrives for 50 ms** and
  falls back to plain VLA gripper control. Keep the rate steady (no long blocking work).
