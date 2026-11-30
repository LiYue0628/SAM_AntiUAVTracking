"""Evaluate automatic SAM 2 discoveries and tracks against all annotated objects."""

import argparse
import json
from pathlib import Path

import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity

from evaluate import box_iou, geometric_matches, save_csv, score_input, score_row
from run_baseline import read_mot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--allow-truncated", action="store_true",
                        help="score only the first N frames of runs made with --max-frames")
    args = parser.parse_args()
    motion = json.loads(args.motion.read_text(encoding="utf-8")) if args.motion else {}
    metrics = [HOTA(), CLEAR({"PRINT_CONFIG": False}), Identity({"PRINT_CONFIG": False})]
    protocols = {"automatic": [{} for _ in metrics], "automatic_after_first": [{} for _ in metrics]}
    seq_rows, frame_rows, birth_rows = [], [], []
    for label in sorted((args.data / "TrainLabels").glob("*.txt")):
        name = label.stem
        destination = args.out / "predictions" / f"{name}.txt"
        if args.allow_partial and not destination.exists():
            continue
        meta = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
        paths = (args.data / "TrainFrames" / name).glob("*.png")
        ids = sorted(int(path.stem) for path in paths)
        if args.allow_truncated:
            ids = ids[:meta["frames"]]  # runs made with --max-frames
        assert meta["frames"] == len(ids) and meta["first_frame"] == ids[0], name
        pred, labels = read_mot(destination), read_mot(label)
        assert set(pred).issubset(ids), name
        gts = [labels.get(frame, []) for frame in ids]
        predictions = [pred.get(frame, []) for frame in ids]
        motion_values = [v for v in motion.get(name, {}).values() if v is not None]
        for protocol, start in (("automatic", 0), ("automatic_after_first", 1)):
            data = score_input(gts[start:], predictions[start:])
            results = [metric.eval_sequence(data) for metric in metrics]
            for index, result in enumerate(results):
                protocols[protocol][index][name] = result
            seq_rows.append(dict(
                protocol=protocol, sequence=name, frames=data["num_timesteps"],
                gt_boxes=data["num_gt_dets"], predicted_boxes=data["num_tracker_dets"],
                mean_density=round(data["num_gt_dets"]/data["num_timesteps"], 3),
                motion_valid_pct=round(100*len(motion_values)/len(ids), 2),
                motion_p90_px=round(float(np.percentile(motion_values, 90)), 3) if motion_values else "",
                fps=round(meta["frames"]/meta["seconds"], 2), peak_mib=round(meta["peak_allocated_mib"], 1),
                **score_row(results)))
        first_gt_frame, gt_observations, first_match = {}, {}, {}
        for frame, gt, found in zip(ids, gts, predictions):
            matches = geometric_matches(box_iou(gt, found))
            for index, (tid, *_) in enumerate(gt):
                first_gt_frame.setdefault(tid, frame)
                gt_observations[tid] = gt_observations.get(tid, 0) + 1
                if index in matches:
                    first_match.setdefault(tid, gt_observations[tid])
            background = motion.get(name, {}).get(str(frame))
            frame_rows.append(dict(sequence=name, frame=frame, gt=len(gt), pred=len(found),
                                   matches=len(matches), motion_px="" if background is None else background))
        new_gt_ids = [tid for tid, first in first_gt_frame.items() if first != ids[0]]
        birth_rows.append(dict(sequence=name, new_gt_ids=len(new_gt_ids),
                               matched_on_first_visible=sum(first_match.get(tid) == 1 for tid in new_gt_ids),
                               matched_in_first_10_visible=sum(first_match.get(tid, 999999) <= 10
                                                               for tid in new_gt_ids),
                               matched_any_time=sum(tid in first_match for tid in new_gt_ids),
                               new_predicted_ids=sum(frame > ids[0] for frame, _ in meta["births"])))
        print(f"Scored {name}", flush=True)
    summary = []
    for protocol, sets in protocols.items():
        combined = [metric.combine_sequences(result) for metric, result in zip(metrics, sets)]
        rows = [r for r in seq_rows if r["protocol"] == protocol]
        summary.append(dict(protocol=protocol, sequences=len(rows), frames=sum(r["frames"] for r in rows),
                            gt_boxes=sum(r["gt_boxes"] for r in rows),
                            predicted_boxes=sum(r["predicted_boxes"] for r in rows),
                            mean_sequence_mota=round(float(np.mean([r["MOTA"] for r in rows])), 4),
                            **score_row(combined)))
    for filename, rows in (("summary", summary), ("per_sequence", seq_rows),
                           ("per_frame", frame_rows), ("new_entries", birth_rows)):
        save_csv(args.out / f"{filename}.csv", rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
