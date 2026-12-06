# Training

Model: [SmolVLA](https://huggingface.co/docs/lerobot/smolvla), fine-tuned from `lerobot/smolvla_base` with
NormaCore's trainer (`norma-core/software/ai/smolvla_py/scripts/train.py`, plus our `--stats-from` option from
[`../policy/train.py`](../policy/train.py)).

## Why from the base model
An earlier model was fine-tuned from older, mixed data (2-ball episodes, extra objects, the other camera order).
Continuing from it made the results worse, so we trained from `smolvla_base` on the clean data only.

## Laptop (RTX 4060, 8 GB)
Measured: batch 16 uses 5.9 GB at ≈1.3–1.6 steps/s; batch 24 uses 7.3 GB (too tight); batch 32 runs out of memory.

```bash
cd norma-core/software/ai/smolvla_py
# 1. from the base model: 9,000 steps, ~1 h 50 min
python -u scripts/train.py --base-checkpoint lerobot/smolvla_base \
  --parquets data/val_3ep.parquet data/train.parquet \
  --batch-size 16 --steps 9000 --warmup-steps 500 --decay-steps 9000 --lr 1e-4 \
  --save-every 3000 --num-workers 4 --log-every 100 --output checkpoints/clay-9k

# 2. continue: SAME stats (--stats-from), lower learning rate, NEW output folder
python -u scripts/train.py --base-checkpoint checkpoints/clay-9k/final \
  --stats-from checkpoints/clay-9k/final/stats.safetensors \
  --parquets data/val_3ep.parquet data/train.parquet \
  --batch-size 16 --steps 3000 --warmup-steps 200 --decay-steps 3000 --lr 3e-5 \
  --save-every 1500 --num-workers 4 --log-every 100 --output checkpoints/clay-9k-plus3k
```
Run long trainings detached (`setsid nohup ... &`) so closing the terminal does not stop them.

| Run | Steps | Final training loss |
|---|---|---|
| from `smolvla_base` | 9,000 | 0.060 |
| continued | +3,000 | 0.053 |

![loss](../docs/images/training_loss.png)

**Notes**
- 12,000 steps at batch 16 is ≈13 passes over the data, far less than the usual SmolVLA recipe (20,000 steps at
  batch 64 ≈ 85 passes). Longer training is the first thing to try for a more precise grasp.
- Always continue with `--stats-from` the previous model's stats; new stats change the normalisation.
- The validation error on held-out episodes was not a useful guide (simply "standing still" scored well);
  compare checkpoints on the robot.

## Colab (A100)
[`train_scratch_colab.ipynb`](train_scratch_colab.ipynb): mounts Drive, unpacks a zip with the trainer code + data,
trains 20,000 steps at batch 64 from `smolvla_base`, and copies checkpoints back to Drive.
