# kit-elrobot-clay-pick

**Teaching an ElRobot arm to pick up a clay ball and place it on a box with a vision-language-action model (SmolVLA), built by Team SAT at a robotics hackathon.**

## ![Youtube Video](https://youtu.be/m3rLYcw-57k)

![ElRobot follower arm with the 3D-printed PLA jaws, the black box and the clay balls](docs/images/robot_with_printed_gripper.jpg)

> Task given to the robot: *"pick up the clay undeformed and place it on the black box"*

---

## What is in this repository

| Folder | What |
|---|---|
| [`hardware/gripper/`](hardware/gripper/) | 3D-printed **PLA one-piece jaw** with a Fin Ray-style flexure face and a pocket for a **KY-024 Hall sensor** board: parametric CAD source, STEP, print-ready STL, renders |
| [`sensor/`](sensor/) | **Hall-sensor grip-force module**: Raspberry Pi Pico firmware, calibration, and a 50 Hz force controller for the gripper motor |
| [`robot/`](robot/) | helper scripts for the ElRobot via the NormaCore station: move to the start pose, teleop on/off, torque, calibration backup/restore |
| [`data/`](data/) | dataset tools: per-episode audit with contact sheets, camera-order fix, building the clean training set |
| [`training/`](training/) | how the policy was trained (laptop RTX 4060 and a Colab A100 notebook) |
| [`policy/`](policy/) | our changes to NormaCore's SmolVLA runner/trainer: **smooth 50 Hz control with background prediction**, camera swap, chunk execution, force-gripper hybrid runner |
| [`docs/`](docs/) | [recording guide](docs/recording-guide.md), [results and lessons learned](docs/results.md), images |

## System overview

```
 leader arm ──teleop──► follower arm (ElRobot, 8 × ST3215 servos)
                              │            ▲
  wrist camera + scene camera │            │ goal positions (50 Hz, interpolated)
                              ▼            │
                     NormaCore station ────┘
                       │  records joints + 2 camera images at 10 Hz
                       ▼
          dataset (parquet) ──► audit + clean ──► SmolVLA fine-tune (from lerobot/smolvla_base)
                                                         │
                     run_policy.py (smooth mode) ◄───────┘
```

## Hardware

- **Robot:** NormaCore **ElRobot** leader + follower (8 ST3215 servos each; joint 8 = gripper), driven through the **NormaCore station**.
- **Cameras:** a **wrist camera** on the gripper and a fixed **scene camera** looking at the table (640×480, stored as 224×224 JPEG).
- **Gripper:** a 3D-printed **PLA** one-piece jaw that slides onto the stock ElRobot gripper (no screws, same rack and carriage).
  The face is a thin **Fin Ray-style flexure** profile with teeth, plus a closed pocket that holds a complete **KY-024 linear Hall sensor** board, with the sensor at the fingertip. Details: [`hardware/gripper/`](hardware/gripper/).
  > PLA is rigid: this is **not a soft gripper**. A TPU version was designed but not built; the thin flexures only give a little compliance.

| Printed jaws mounted on the gripper | Stock ElRobot jaw (left) vs. our printed jaw (right) |
|---|---|
| ![](hardware/gripper/images/printed_jaws_mounted_top.jpg) | ![](hardware/gripper/images/stock_vs_printed_jaw.jpg) |

![KY-024 sensor jaw: CAD render](hardware/gripper/images/render_jaw_ky024.png)

### Hall-sensor force gripping (implemented, not connected in the final runs)
A KY-024 Hall sensor on a Raspberry Pi Pico measures how hard the jaws press. [`sensor/grip_daemon.py`](sensor/grip_daemon.py) uses it to control the gripper motor by **force**:
close slowly until contact → ramp to a small target force → hold → react to slip → never exceed a maximum.
[`policy/run_policy_hybrid.py`](policy/run_policy_hybrid.py) combines it with the learned policy (the policy moves joints 1–7 and decides *when* to grip; the daemon decides *how hard*), with an automatic fallback to the plain policy.

**Status:** the sensor, firmware, calibration tools and force controller were implemented and tested on the bench (a live grasp on clay held at a stable force and released cleanly). **In the final runs the sensor could not be connected to the gripper**, so the robot used plain position control of the gripper. The functionality is ready to use with `--grip force` once the sensor is mounted.

## Data

- Recorded by teleoperation with the leader arm, through the NormaCore station.
- **57 clean single-ball episodes** (≈15,900 frames at 10 Hz, ≈4.4 min): 1 ball on the table → one pick → placed on the box. The box position and angle and the ball position vary.
- Every episode was checked automatically (grasps, idle gaps) **and by eye** on contact sheets; failed or mixed episodes (2 balls, extra objects, hand in view) were removed.
- 8 joints (normalised 0–1 within each joint's calibrated range) + 2 camera images per frame.

![Scene camera during one recorded episode](docs/images/episode_scene_camera.jpg)

![Scene and wrist camera](docs/images/camera_views_scene_wrist.jpg)

How to record and export episodes that train well: **[docs/recording-guide.md](docs/recording-guide.md)**.
The dataset and model weights are not in this repository (size). <!-- TODO: link (e.g. Hugging Face) or "available on request" -->

## Training

- Model: **SmolVLA** (HuggingFace), fine-tuned from `lerobot/smolvla_base` with NormaCore's `smolvla_py` trainer.
- On a laptop **RTX 4060 (8 GB)**: batch 16, 9,000 steps (~1 h 50 min), then continued for +3,000 steps at a lower learning rate (same normalisation stats).

![Training loss](docs/images/training_loss.png)

Commands and settings: [`training/`](training/).

## Running on the robot

```bash
python robot/mirroring.py stop          # teleop off: the leader must not drive the follower
python robot/go_home.py                 # smooth move to the recorded start pose
# in norma-core/software/ai/smolvla_py, with policy/run_policy.py copied into scripts/:
python scripts/run_policy.py --checkpoint <model folder> \
  --task "pick up the clay undeformed and place it on the black box" \
  --bus-serial <follower bus serial> --motor-ids 1,2,3,4,5,6,7,8 \
  --exec-steps 10 --interp-hz 50 [--swap-cameras]
```
- `--interp-hz 50`: goals are sent at 50 Hz, interpolated between the 10 Hz plan steps, and the next action chunk is predicted in the background, so there is no stop-and-go.
- `--swap-cameras`: the station orders the cameras by USB enumeration, which can flip after a replug. **Check the order every session**; the model must see the cameras in the same order as in its training data.

## Results (honest)

- The arm **moves smoothly** toward the ball from the start pose and approaches it consistently.
- **Grasping is not reliable yet:** near the ball the policy hesitates and circles instead of committing to the grasp.
- Main lessons: data consistency matters more than model tricks; episode cutting and camera order silently break training; the 10 Hz stop-and-go control was fixed by 50 Hz interpolation with background prediction.

Details and next steps: [docs/results.md](docs/results.md).

## Team

**Team SAT**, December 2026

- Tejas Mysore Lakshmikanth
- Shreekar Kulkarni
- Shreyas Attigodu Shivashankar
- Akanksh Sukumara

## Credits and licences

- [NormaCore](https://github.com/norma-core/norma-core): ElRobot hardware, station, `smolvla_py` (MIT; `smolvla_py` is Apache-2.0).
- [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) / [LeRobot](https://github.com/huggingface/lerobot) by HuggingFace.
- Files in [`policy/`](policy/) are modified versions of NormaCore's `smolvla_py` scripts and stay under **Apache-2.0** ([`policy/LICENSE-Apache-2.0.md`](policy/LICENSE-Apache-2.0.md)).
- Everything else in this repository: **MIT** ([LICENSE](LICENSE)).
