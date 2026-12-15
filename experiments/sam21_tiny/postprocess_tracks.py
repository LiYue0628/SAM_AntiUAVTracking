"""Offline track post-processing for MOT-format predictions (round 3, item 4).

Fills short gaps inside each track by linear interpolation of the box and drops
very short tracks. This is an *offline* step: it uses future observations, so its
results must be reported separately from the online tracker.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np


def load(path):
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    return rows[:, :6] if len(rows) else np.zeros((0, 6))


def process(rows, max_gap, min_length):
    out, filled, dropped = [], 0, 0
    for tid in np.unique(rows[:, 1]):
        track = rows[rows[:, 1] == tid]
        track = track[np.argsort(track[:, 0])]
        if len(track) < min_length:
            dropped += len(track)
            continue
        out.append(track)
        for a, b in zip(track[:-1], track[1:]):
            gap = int(b[0] - a[0]) - 1
            if 0 < gap <= max_gap:
                for k in range(1, gap + 1):
                    t = k / (gap + 1)
                    box = a[2:6] * (1 - t) + b[2:6] * t
                    out.append(np.array([[a[0] + k, tid, *box]]))
                    filled += 1
    out = np.concatenate(out) if out else np.zeros((0, 6))
    out = out[np.lexsort((out[:, 1], out[:, 0]))]
    return out, filled, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="directory with <seq>.txt and <seq>.json")
    parser.add_argument("--out", type=Path, required=True, help="output predictions directory")
    parser.add_argument("--max-gap", type=int, default=15, help="fill gaps of at most this many frames")
    parser.add_argument("--min-length", type=int, default=0, help="drop tracks with fewer observations")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    total_filled = total_dropped = 0
    for path in sorted(args.pred.glob("*.txt")):
        rows, filled, dropped = process(load(path), args.max_gap, args.min_length)
        total_filled += filled
        total_dropped += dropped
        with open(args.out / path.name, "w", encoding="utf-8") as f:
            for frame, tid, x, y, w, h in rows:
                f.write(f"{int(frame)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
        shutil.copy(path.with_suffix(".json"), args.out / path.with_suffix(".json").name)
    print(f"filled {total_filled} boxes, dropped {total_dropped} boxes")


if __name__ == "__main__":
    main()
