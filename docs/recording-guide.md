# Recording episodes that train well (ElRobot + NormaCore station)

## How the station cuts episodes
The station records continuously. Episodes are only cut **when you export** (`dataset-generator`, or the export
dialog in the station web UI) between a **start tag** and an **end tag**:

- an episode **starts** when the leader arm starts moving;
- it **ends** only when **both** are true: at least *"Episode duration, seconds"* have passed **and** the leader has
  been **still for 5 s**;
- it is **discarded** if it has fewer than *min commands* (100) leader movements, or a frame gap > 0.5 s.

So *episode duration* is a **minimum**, not the episode length. Rule we used:

> **Rest ≥ 10 s between demos, and set the duration a few seconds below your shortest demo.**
> Example: demos of 17–36 s → duration 14; demos of 34–54 s → duration 30.

Too high, and a short demo plus your hand reset plus the next demo merge into one episode (this happened to us with
the default of 45 s). Too low, and a 5 s pause in the middle of a demo splits it in two.
Put the **end tag at least 6 s after the last demo**, or the last demo is lost.

## Per episode
1. Leader and follower in the **start pose**, gripper open; ball on the table; **hands out of view**.
2. Wait ~5 s without touching the leader.
3. One smooth demo: above the ball → straight down → close → lift → over the box → down → open → back to the start pose.
4. Leader completely still for ≥ 10 s while you reset the ball (without touching the leader).

## Consistency (matters more than the number of demos)
- Fix the scene camera (tape it); same lighting as when testing; clear the table.
- Vary systematically: ball on a grid of ~10 marked spots, box in 2–3 positions and angles.
- Same speed, same grip strength, no corrections in mid-air. Pause ~0.5 s before closing and before opening.
- Keep tasks separate: one task sentence per task (1 ball vs 2 balls), exactly the same text every time.
- Check the first 5 episodes before recording 50 more (`data/audit_episodes.py`).

## Camera order
The station orders cameras by USB enumeration, so the order can **flip after a replug or restart** (the frames
carry no camera id). All training files must have the same order (`data/swap_cameras.py` fixes a file), and at run
time `--swap-cameras` must match. Check one frame every session.

## Do not recalibrate between recording and testing
Joint values are normalised to each joint's calibrated range; a recalibration changes them for the same pose.
