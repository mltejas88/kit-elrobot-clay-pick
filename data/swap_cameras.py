"""Swap the two camera images in every frame of a norma-core parquet dataset (writes a NEW file).

The NormaCore station orders cameras by USB enumeration, which can flip after a replug. All files used for one
training run must have the same order. Joints, timing and task text are unchanged.

    python3 swap_cameras.py in.parquet out.parquet
"""
import sys

import pyarrow as pa
import pyarrow.parquet as pq

src, dst = sys.argv[1], sys.argv[2]
if src == dst:
    sys.exit("output must be a different file")
t = pq.read_table(src)
imgs = t.column("images").to_pylist()
assert all(len(r) == 2 for r in imgs), "expects exactly 2 images per frame"
col = pa.array([[r[1], r[0]] for r in imgs], type=t.schema.field("images").type)
pq.write_table(t.set_column(t.schema.get_field_index("images"), t.schema.field("images"), col), dst)
print(f"{t.num_rows} frames, cameras swapped -> {dst}")
