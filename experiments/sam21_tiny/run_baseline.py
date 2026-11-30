"""Run the SAM 2.1 Tiny first-frame box-prompt baseline on MOT-style PNG videos."""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sam2.build_sam import build_sam2_video_predictor
from sam2.utils.misc import _load_img_as_tensor


def read_mot(path):
    rows = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row and (len(row) < 7 or float(row[6]) > 0):
                rows[int(row[0])].append((int(row[1]), *map(float, row[2:6])))
    return rows


class PngFrames:
    """Read frames on demand using the upstream RGB resize and normalization."""

    def __init__(self, video_path, image_size, **_):
        self.paths = sorted(Path(video_path).glob("*.png"), key=lambda p: int(p.stem))
        with Image.open(self.paths[0]) as image:
            self.width, self.height = image.size
        self.image_size = image_size
        self.mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image, _, _ = _load_img_as_tensor(str(self.paths[index]), self.image_size)
        return (image - self.mean) / self.std


def mask_boxes(logits):
    mask = logits[:, 0] > 0
    active_x = mask.any(dim=1)
    active_y = mask.any(dim=2)
    valid = active_x.any(dim=1)
    ax, ay = active_x.int(), active_y.int()
    x0, y0 = ax.argmax(dim=1), ay.argmax(dim=1)
    height, width = mask.shape[-2:]
    x1 = width - ax.flip([1]).argmax(dim=1)
    y1 = height - ay.flip([1]).argmax(dim=1)
    return torch.stack((valid, x0, y0, x1 - x0, y1 - y0), dim=1).cpu().tolist()


def infer(model, frames, labels, destination, state_on_cpu, max_frames):
    first_frame = int(frames.paths[0].stem)
    prompts = labels[first_frame]
    assert prompts, f"No boxes on first frame: {frames.paths[0]}"

    with patch("sam2.sam2_video_predictor_legacy.load_video_frames",
               return_value=(frames, frames.height, frames.width)):
        state = model.init_state(str(frames.paths[0].parent), offload_video_to_cpu=True,
                                 offload_state_to_cpu=state_on_cpu)
    for track_id, x, y, w, h in prompts:
        model.add_new_points_or_box(state, 0, track_id, box=np.array([x, y, x + w, y + h]))

    # Forward-only inference with a single conditioning frame. Older non-conditioning
    # frames are outside both the memory-feature and object-pointer windows.
    keep = max(model.num_maskmem * model.memory_temporal_stride_for_eval,
               model.max_obj_ptrs_in_encoder)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    count = min(max_frames, len(frames)) if max_frames else len(frames)
    partial = destination.with_suffix(".partial")
    with partial.open("w", newline="") as f:
        writer = csv.writer(f)
        for index, ids, logits in model.propagate_in_video(state, max_frame_num_to_track=count - 1):
            frame_id = int(frames.paths[index].stem)
            for track_id, (valid, x, y, w, h) in zip(ids, mask_boxes(logits)):
                if valid:
                    writer.writerow((frame_id, track_id, x, y, w, h, 1, -1, -1, -1))
            expired = index - keep
            state["output_dict"]["non_cond_frame_outputs"].pop(expired, None)
            for outputs in state["output_dict_per_obj"].values():
                outputs["non_cond_frame_outputs"].pop(expired, None)
            if (index + 1) % 100 == 0:
                f.flush()
                print(f"{destination.stem}: {index + 1}/{count}, "
                      f"{(index + 1)/(time.perf_counter()-started):.2f} FPS", flush=True)
    elapsed = time.perf_counter() - started
    result = dict(sequence=destination.stem, frames=count, first_frame=first_frame,
                  prompted_ids=[item[0] for item in prompts], seconds=elapsed,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    meta = destination.with_suffix(".json")
    meta.write_text(json.dumps(result, indent=2), encoding="utf-8")
    partial.replace(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/sam2.1_hiera_tiny.pt")
    parser.add_argument("--sequence", nargs="+")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--image-size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--state-on-cpu", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(args.checkpoint),
        hydra_overrides_extra=[
            "++model._target_=sam2.sam2_video_predictor_legacy.SAM2VideoPredictor",
            f"++model.image_size={args.image_size}",
        ],
    )
    model.fill_hole_area = 0
    sequences = sorted(args.sequence or [p.stem for p in (args.data / "TrainLabels").glob("*.txt")])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name in sequences:
            dest = args.out / f"{name}.txt"
            if dest.exists() and dest.with_suffix(".json").exists():
                continue
            frames = PngFrames(args.data / "TrainFrames" / name, model.image_size)
            labels = read_mot(args.data / "TrainLabels" / f"{name}.txt")
            print(f"Running {name}: {len(frames)} frames, "
                  f"{len(labels[int(frames.paths[0].stem)])} initial prompts", flush=True)
            print(json.dumps(infer(model, frames, labels, dest, args.state_on_cpu, args.max_frames)),
                  flush=True)


if __name__ == "__main__":
    main()
