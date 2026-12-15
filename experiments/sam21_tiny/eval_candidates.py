"""Single-frame candidate detection P/R/F1 (box IoU >= 0.5) for pretrained vs fine-tuned decoders.

Runs exactly the detection stage of `run_discovery.py` (grid point prompts, size filter, NMS) on
sampled validation frames. Candidates are collected once at a low quality floor; thresholding
after greedy NMS equals NMS after thresholding, so all thresholds are swept from one pass.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import box_iou, geometric_matches
from run_baseline import ROOT, PngFrames, build_sam2_video_predictor, mask_boxes, read_mot
from run_discovery import bright_spot_prompts, decode_detections, load_detection_heads

THRESHOLDS = (.15, .25, .35, .45, .55, .65, .75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(r"D:\1A_liyue\code\CVPR_spilt_data_sampled_large\val"))
    parser.add_argument("--out", type=Path, required=True, help="CSV path")
    parser.add_argument("--decoder", type=Path, nargs="*", default=[],
                        help="fine-tuned checkpoints; the pretrained decoder is always included")
    parser.add_argument("--image-size", type=int, choices=(256, 512), default=512)
    parser.add_argument("--grid", type=int, default=48)
    parser.add_argument("--every", type=int, default=25, help="frame stride within each sequence")
    parser.add_argument("--floor", type=float, default=.1)
    parser.add_argument("--box-head", type=Path, nargs="*", default=[],
                        help="box_head.py checkpoints; each is evaluated with the last --decoder")
    parser.add_argument("--prompts", nargs="*", choices=("spots",), default=[],
                        help="extra infrared bright-spot prompts on top of the grid")
    parser.add_argument("--spot-k", type=int, default=128)
    parser.add_argument("--last-only", action="store_true",
                        help="evaluate only the last configuration (e.g. fine-tuned decoder + box head)")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(ROOT / "checkpoints/sam2.1_hiera_tiny.pt"),
        hydra_overrides_extra=[f"++model.image_size={args.image_size}"], apply_postprocessing=False)
    axis = (torch.arange(args.grid, device=model.device)+.5) * (model.image_size/args.grid)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x.flatten(), y.flatten()), dim=1)
    configs = [("pretrained", None, None, "iou", None)]
    for path in args.decoder:
        decoder, prompt = load_detection_heads(model, path)
        configs += [(f"{path.parent.name}/{path.stem}", decoder, prompt, mode, None) for mode in ("iou", "iou_obj")]
    if args.box_head:
        from box_head import load_box_head
        for path in args.box_head:
            configs.append((f"{configs[-1][0]}+{path.parent.name}/{path.stem}", configs[-1][1], configs[-1][2],
                            "iou_obj", load_box_head(path, model.device)))
    if args.last_only:
        configs = configs[-1:]
    counts = {(name, mode, t): [0, 0, 0] for name, _, _, mode, _ in configs for t in THRESHOLDS}
    seconds = {(name, mode): 0. for name, _, _, mode, _ in configs}
    frames_used = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for label in sorted((args.data / "TrainLabels").glob("*.txt")):
            labels = read_mot(label)
            frames = PngFrames(args.data / "TrainFrames" / label.stem, model.image_size)
            sx, sy = frames.width/model.image_size, frames.height/model.image_size
            for index in range(0, len(frames), args.every):
                gt = labels.get(int(frames.paths[index].stem), [])
                image = frames[index][None].to(device=model.device, dtype=torch.float32)
                _, *features = model._prepare_backbone_features(model.forward_image(image))
                frames_used += 1
                points = grid
                if "spots" in args.prompts:
                    points = torch.cat((grid, bright_spot_prompts(image, args.spot_k)))
                for name, decoder, prompt, mode, head in configs:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    out = decode_detections(model, features[0], features[2], points, args.floor,
                                            decoder, mode, prompt, return_scores=True, box_head=head)
                    masks, scores = out[:2]
                    torch.cuda.synchronize()
                    seconds[name, mode] += time.perf_counter() - started
                    boxes = mask_boxes(masks[:, None].float()-.5) if len(masks) else []
                    if head is not None and len(masks):
                        boxes = [(1, x0, y0, x1-x0, y1-y0) for x0, y0, x1, y1 in out[2].cpu().tolist()]
                    pred = [(0, bx*sx, by*sy, bw*sx, bh*sy) for _, bx, by, bw, bh in boxes]
                    scores = scores.float().cpu().numpy()
                    for t in THRESHOLDS:
                        kept = [p for p, s in zip(pred, scores) if s >= t]
                        tp = len(geometric_matches(box_iou(gt, kept))) if gt and kept else 0
                        c = counts[name, mode, t]
                        c[0] += tp
                        c[1] += len(kept) - tp
                        c[2] += len(gt) - tp
            print(f"{label.stem} done ({frames_used} frames)", flush=True)
    rows = []
    for (name, mode, t), (tp, fp, fn) in counts.items():
        p, r = tp/max(1, tp+fp), tp/max(1, tp+fn)
        rows.append(dict(decoder=name, score=mode, threshold=t, frames=frames_used, GT=tp+fn, Pred=tp+fp,
                         TP=tp, precision=round(p, 4), recall=round(r, 4),
                         F1=round(2*p*r/max(1e-9, p+r), 4),
                         decode_ms_per_frame=round(1000*seconds[name, mode]/frames_used, 1)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = {}
    for row in rows:
        key = (row["decoder"], row["score"])
        if key not in best or row["F1"] > best[key]["F1"]:
            best[key] = row
    print(json.dumps(list(best.values()), indent=1))


if __name__ == "__main__":
    main()
