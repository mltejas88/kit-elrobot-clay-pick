"""Clean 1-ball training data (scene camera first), task text unified. Originals in ~/datasets are only read."""
import os
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path
D = Path(os.environ.get("DATASETS", Path.home() / "datasets"))
TASK = "pick up the clay undeformed and place it on the black box"
SRC = [  # file, episodes to drop (by index in file)
    ("elrobot_clay1ball_clean_9ep_from_dataset1_scenefirst.parquet", []),
    ("dataset_1ball_firstbatch.parquet", []),
    ("dataset_1ball_secondbatch.parquet", [2]),      # failed: ball never grasped
    ("dataset_1ball_thirdbatch.parquet", []),
]
VAL = {("dataset_1ball_firstbatch.parquet", 5), ("dataset_1ball_secondbatch.parquet", 13), ("dataset_1ball_thirdbatch.parquet", 7)}
train, val, schema = [], [], None
for f, drop in SRC:
    t = pq.read_table(D / f); schema = schema or t.schema
    ep = t.column("episode_start_ns").to_numpy(); u = np.unique(ep)
    for i, e in enumerate(u):
        if i in drop: continue
        sub = t.take(pa.array(np.flatnonzero(ep == e)))
        sub = sub.set_column(sub.schema.get_field_index("task"), "task", pa.array([TASK] * sub.num_rows, type=sub.schema.field("task").type))
        (val if (f, i) in VAL else train).append(sub.cast(schema))
pq.write_table(pa.concat_tables(val), "data/val_3ep.parquet")
pq.write_table(pa.concat_tables(train), "data/train.parquet")
print("train episodes", len(train), "frames", sum(x.num_rows for x in train), "| val episodes", len(val))
