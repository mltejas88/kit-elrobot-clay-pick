# Robot helpers (ElRobot via the NormaCore station)

All talk to a running [NormaCore station](https://github.com/norma-core/norma-core) and use its Python client from a
norma-core checkout: set `NORMA_CORE=/path/to/norma-core` (default `~/KIT/norma-core`).
Set the leader/follower bus serials at the top of `release.py` (see the station web UI, bus card).

| Script | What |
|---|---|
| `go_home.py` | smooth (min-jerk) move of the follower to the **recorded start pose** (the median first frame of the training episodes). Holds where it is first, then torque on, so it never jumps. `--time 6` slower, `--dry-run` only prints the distance. |
| `mirroring.py` | `stop` / `start` leader → follower teleop through the station (must be **off** while the policy runs) |
| `release.py` | read the follower state, torque on/off (`--hold` = hold in place, `--check` = only print) |
| `calib_backup.py` / `calib_restore.py` | back up / restore the station's servo calibration (`$ELROBOT_HOME/calibration_backups`) |

**Why the start pose matters:** the policy was trained on episodes that all start from the same pose. Starting far
from it (e.g. after an aborted run) makes the first predicted moves large, and the runner's safety check rejects them.

**Do not recalibrate casually:** the policy sees joint positions normalised to each joint's calibrated range. A new
calibration changes those numbers for the same physical pose, so the trained model would aim wrong. Restore the
backup instead.
