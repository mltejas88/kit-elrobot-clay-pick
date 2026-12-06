# Changes to NormaCore's SmolVLA runner and trainer

Modified copies of files from [`norma-core/software/ai/smolvla_py/scripts/`](https://github.com/norma-core/norma-core)
(based on commit `78dd9f3`, 2026-12-03). `norma-core.patch` contains the changes to `run_policy.py` and `train.py`
as a diff against that commit; `run_policy_hybrid.py` is a new file. Licence: Apache-2.0 (as upstream,
[`LICENSE-Apache-2.0.md`](LICENSE-Apache-2.0.md)).

Install: copy the three files into `smolvla_py/scripts/` (or `git apply norma-core.patch` in the norma-core repo).

## `run_policy.py`
| Option | What |
|---|---|
| `--swap-cameras` | the station orders cameras by USB enumeration, which can flip after a replug; swap them back so the model sees the training order |
| `--exec-steps N` | execute N steps of each predicted 50-step action chunk before predicting again. Predicting every tick and executing only the first step made the arm wander; 10 works well. |
| **`--interp-hz 50`** | **smooth mode:** goals are sent at 50 Hz, linearly interpolated between the 10 Hz plan steps, so the servos never reach a goal and stop (the old runner sent one goal per 100 ms → visible stop-and-go). The next chunk is **predicted in the background** while the current one runs (inference ≈170 ms on an RTX 4060), and it is placed on the timeline at the time its camera frame was taken, so stale steps are skipped. |
| `--switch-fade S` | smooth mode: cross-fade S seconds from the old plan into the new one |
| `--no-send` | smooth mode: predict and print, send nothing (dry run) |
| bf16 autocast | prediction runs in bf16 like training (the original crashed with mixed dtypes) |

The safety check (`--max-delta-ticks`, default 200) still applies: a plan that would jump too far from the current
position is rejected.

```bash
python scripts/run_policy.py --checkpoint <model> --task "pick up the clay undeformed and place it on the black box" \
  --bus-serial <follower serial> --motor-ids 1,2,3,4,5,6,7,8 --exec-steps 10 --interp-hz 50 [--swap-cameras]
```

## `train.py`
- `--stats-from <stats.safetensors>`: reuse the normalisation stats of a previous model when continuing training.

## `run_policy_hybrid.py` (new)
The policy drives joints 1–7 and gives an open/close **intent**; [`../sensor/grip_daemon.py`](../sensor/grip_daemon.py)
closes the gripper by **force**. After "close", the arm waits until the daemon reports a stable grip, then continues.
`--grip vla | force | auto` (auto = force if the sensor is healthy, otherwise fall back to the plain policy).
Tested in simulation and dry runs; not used in the final robot runs (the sensor was not connected to the gripper).
