"""Build a self-contained HTML viewer that plays one infrared sequence with tracking results.

Example (repository root):
  python experiments/sam21_tiny/build_viewer.py --data <split dir> --sequence MultiUAV-007 \
      --pred "最终配置=<run>/predictions" --pred "第一轮=<run>/predictions" --out viewer.html
Frames are embedded as JPEG, so the file opens offline in any browser. It contains dataset
images: check the dataset's terms before sharing it.
"""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import box_iou, geometric_matches
from run_baseline import read_mot

TEMPLATE = Path(__file__).with_name("viewer_template.html")


def rounded(rows):
    return [[int(t), *(round(float(v), 1) for v in box)] for t, *box in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--pred", action="append", required=True, metavar="NAME=DIR",
                        help="prediction directory; repeat to compare runs (the first is shown by default)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--quality", type=int, default=72, help="JPEG quality")
    args = parser.parse_args()

    paths = sorted((args.data / "TrainFrames" / args.sequence).glob("*.png"), key=lambda p: int(p.stem))
    paths = paths[:args.max_frames]
    labels = read_mot(args.data / "TrainLabels" / f"{args.sequence}.txt")
    frames, gts = [], []
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        height, width = image.shape
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        assert ok, path
        frames.append(base64.b64encode(jpeg).decode())
        gts.append(labels.get(int(path.stem), []))

    runs = []
    for item in args.pred:
        name, directory = item.split("=", 1)
        pred = read_mot(Path(directory) / f"{args.sequence}.txt")
        boxes, hits = [], []
        for path, gt in zip(paths, gts):
            found = pred.get(int(path.stem), [])
            matches = geometric_matches(box_iou(gt, found)) if gt and found else {}
            matched = set(matches.values())
            boxes.append([row + [int(j in matched)] for j, row in enumerate(rounded(found))])
            hits.append(len(matches))
        runs.append(dict(name=name, boxes=boxes, hits=hits))

    payload = dict(sequence=args.sequence, width=width, height=height, ids=[int(p.stem) for p in paths],
                   gt=[rounded(g) for g in gts], runs=runs, frames=frames)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", text, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"{args.out}: {len(paths)} frames, {args.out.stat().st_size/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
