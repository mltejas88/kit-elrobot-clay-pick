# Dataset tools

Recordings come from the NormaCore station's `dataset-generator` as parquet files (one row per frame at 10 Hz:
8 joints with `position_norm` / `goal_norm` and their calibrated ranges, 2 JPEG images, task text, episode id).

| Tool | What |
|---|---|
| `audit_episodes.py` | per episode: length, number of grasps, idle gaps (a hand resetting the scene), gripper start/end, plus a **contact sheet** (8 frames per episode) to check by eye |
| `swap_cameras.py` | swap the two camera images in every frame → new file (when the station's camera order flipped) |
| `build_data.py` | build the training set: merge files, drop failed episodes, set one task sentence, hold out a few episodes |

```bash
python audit_episodes.py ~/datasets/batch3.parquet --cam 0 --out batch3.jpg
python swap_cameras.py in.parquet out.parquet
DATASETS=~/datasets python build_data.py      # edit the SRC / VAL lists at the top first
```

## The dataset used
| | |
|---|---|
| Episodes | **57** clean single-ball pick-and-place episodes (54 train + 3 held out) |
| Frames | ≈15,900 at 10 Hz (≈4.4 min) |
| Cameras | scene camera first, wrist camera second; 224 × 224 JPEG |
| Task text | `pick up the clay undeformed and place it on the black box` (one sentence for all) |
| Removed | failed grasps, 2-ball episodes, episodes with a second object, hand resets |

A file was only used after checking **every episode by eye** on its contact sheet. Recording rules that avoid most
problems are in [`../docs/recording-guide.md`](../docs/recording-guide.md).
