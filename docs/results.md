# Results and lessons learned

## What works
- Recording, cleaning and training pipeline from teleop to a running policy, on a laptop GPU.
- The policy, started from the recorded start pose, **moves toward the ball smoothly** and approaches it.
- **Smooth control:** sending interpolated goals at 50 Hz with background prediction removed the stop-and-go of the
  original 10 Hz runner. (Extra smoothing of the predicted plans and cubic interpolation were also tried and felt
  worse, so they were dropped.)

## What does not work yet
- **Grasping is not reliable:** near the ball the arm hesitates and circles instead of committing to the grasp.
  The coarse reach is learned first; the precise final approach and the moment to close are learned last.
- The Hall-sensor force gripping is implemented and was bench-tested, but the sensor could not be connected to the
  gripper for the final runs.
- PLA jaw instead of a soft gripper: compliance comes only from thin flexures.

## Training runs
| Run | Data | Steps (batch) | Outcome on the robot |
|---|---|---|---|
| earlier model | 28 older episodes (mixed: 1–2 balls, extra objects) | 20,000 | some reaching, unreliable |
| fine-tuned on more, uncleaned data | + new episodes with 2 demos each | short | worse than before |
| simulation pre-training (Isaac Lab) + real | 250 simulated + real | – | worse (the simulation did not match the real arm and jaws) |
| **from `smolvla_base`, clean data** | 57 clean 1-ball episodes | 9,000 + 3,000 (16) | reaches the ball smoothly, grasp not reliable |

## Lessons
1. **Data consistency beats quantity and model tricks.** Our first datasets mixed 1- and 2-ball demos, extra objects,
   regrasps and hand resets inside episodes; adding them made the model worse.
2. **Check episodes by eye.** Automatic counts (grasps, idle gaps) find suspects; contact sheets settle it.
3. **The station's "episode duration" is a minimum**, not a length (see the recording guide).
4. **Camera order can flip silently** after a replug; early robot tests were invalid because of it.
5. **10 Hz position goals look jerky** on servos; interpolate and predict in the background.
6. **Validation loss was not a useful guide**; test checkpoints on the robot.

## Next steps
- Train longer (≈25–30k steps total at batch 16, or on a bigger GPU).
- 20–30 extra demos focused on the final approach (stop above, straight down, close, pause), plus recovery demos
  that start next to the ball.
- Mount the Hall sensor and run `policy/run_policy_hybrid.py --grip force`.
- A real soft (TPU) finger.
