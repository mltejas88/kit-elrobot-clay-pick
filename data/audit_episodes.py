"""Check every episode of a norma-core parquet dataset and render a contact sheet per file.

Per episode: length, number of grasps (gripper closes by >= 0.12 and reopens), motion segments (an idle gap of
>= 3 s usually means a hand reset the scene inside the episode), gripper value at start/end.
Contact sheet: 8 evenly spaced frames of camera --cam per episode (one row per episode) -> check by eye that each
episode is exactly one complete task.

    python3 audit_episodes.py ~/datasets/dataset_1ball_thirdbatch.parquet --cam 0 --out audit.jpg
"""
import argparse
import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

IDLE_GAP, DIP = 30, 0.12   # frames at 10 Hz, gripper goal_norm


def grasps(g):
    n, hi, lo = 0, g[0], None
    for v in g:
        if lo is None:
            hi = max(hi, v)
            if hi - v > DIP:
                lo = v
        else:
            lo = min(lo, v)
            if v - lo > DIP:
                n += 1; hi = v; lo = None
    return n


def segments(goal):
    mv = np.r_[0, np.abs(np.diff(goal, axis=0)).sum(1)]
    idx = np.flatnonzero(np.convolve(mv, np.ones(10), "same") > 0.01)
    if len(idx) == 0:
        return []
    segs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > IDLE_GAP:
            segs.append((s, prev)); s = i
        prev = i
    return segs + [(s, prev)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--cam", type=int, default=0, help="camera index for the contact sheet")
    ap.add_argument("--out", default="audit.jpg")
    a = ap.parse_args()
    t = pq.read_table(a.parquet, columns=["episode_start_ns", "joints", "images"])
    ep = t.column(0).to_numpy()
    G = np.array([[j["goal_norm"] for j in r] for r in t.column(1).to_pylist()])
    rows = []
    for ei, e in enumerate(np.unique(ep)):
        r = np.flatnonzero(ep == e); g = G[r]
        print(f"ep{ei:3d}  {len(r) / 10:5.1f}s  grasps={grasps(g[:, -1])}  segments={len(segments(g))}  "
              f"grip start={g[0, -1]:.2f} end={g[-1, -1]:.2f}")
        W = Image.new("RGB", (160 * 8, 160)); d = ImageDraw.Draw(W)
        for k, c in enumerate(np.linspace(0, 1, 8)):
            im = t.column(2)[int(r[int(c * (len(r) - 1))])].as_py()
            W.paste(Image.open(io.BytesIO(im[a.cam]["jpeg"])).resize((160, 160)), (160 * k, 0))
        d.text((3, 3), f"ep{ei}", fill=(255, 0, 0)); rows.append(W)
    S = Image.new("RGB", (160 * 8, 160 * len(rows)))
    for i, w in enumerate(rows):
        S.paste(w, (0, 160 * i))
    S.save(a.out); print("contact sheet ->", a.out)


if __name__ == "__main__":
    main()
