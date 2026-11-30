"""Score SAM 2.1 predictions and quantify crowding and background motion."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.datasets._base_dataset import _BaseDataset
from trackeval.metrics import CLEAR, HOTA, Identity

from run_baseline import read_mot

SCORES = ("HOTA", "AssA", "DetA", "LocA", "MOTA", "MOTP", "IDF1", "IDP", "IDR",
          "CLR_Pr", "CLR_Re", "CLR_TP", "CLR_FP", "CLR_FN", "IDSW", "Frag")
COUNTS = {"CLR_TP", "CLR_FP", "CLR_FN", "IDSW", "Frag"}


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def box_iou(gt, pred):
    gt_boxes = np.array([row[1:] for row in gt], dtype=float).reshape(-1, 4)
    pred_boxes = np.array([row[1:] for row in pred], dtype=float).reshape(-1, 4)
    return _BaseDataset._calculate_box_ious(gt_boxes, pred_boxes, box_format="xywh")


def score_input(gt_frames, pred_frames):
    gt_ids = {tid: i for i, tid in enumerate(sorted({r[0] for f in gt_frames for r in f}))}
    pred_ids = {tid: i for i, tid in enumerate(sorted({r[0] for f in pred_frames for r in f}))}
    return dict(num_timesteps=len(gt_frames), num_gt_ids=len(gt_ids), num_tracker_ids=len(pred_ids),
                num_gt_dets=sum(map(len, gt_frames)), num_tracker_dets=sum(map(len, pred_frames)),
                gt_ids=[np.asarray([gt_ids[r[0]] for r in f], dtype=int) for f in gt_frames],
                tracker_ids=[np.asarray([pred_ids[r[0]] for r in f], dtype=int) for f in pred_frames],
                similarity_scores=[box_iou(g, p) for g, p in zip(gt_frames, pred_frames)])


def score_row(results):
    flat = {key: value for result in results for key, value in result.items()}
    return {key: int(flat[key]) if key in COUNTS else round(100*float(np.mean(flat[key])), 4)
            for key in SCORES}


def estimate_motion(paths, labels):
    """Background affine displacement at the image center, in pixels per sampled frame."""
    previous = None
    previous_labels = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        value = None
        if previous is not None:
            mask = np.full(previous.shape, 255, np.uint8)
            for _, x, y, w, h in previous_labels:
                cv2.rectangle(mask, (int(x)-8, int(y)-8), (int(x+w)+8, int(y+h)+8), 0, -1)
            points = cv2.goodFeaturesToTrack(previous, 200, .012, 12, mask=mask)
            if points is not None and len(points) >= 12:
                tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, image, points, None)
                if tracked is not None:
                    back, back_status, _ = cv2.calcOpticalFlowPyrLK(image, previous, tracked, None)
                    if back is not None:
                        good = (status.ravel() == 1) & (back_status.ravel() == 1)
                        good &= np.linalg.norm((points-back).reshape(-1, 2), axis=1) <= 1.0
                        if np.count_nonzero(good) >= 12:
                            fit, inliers = cv2.estimateAffinePartial2D(points[good], tracked[good],
                                                                       ransacReprojThreshold=1.5)
                            if fit is not None and inliers.sum() >= 12 and inliers.mean() >= .5:
                                center = np.array((image.shape[1]/2, image.shape[0]/2))
                                value = float(np.linalg.norm(fit[:, :2] @ center + fit[:, 2]-center))
        yield int(path.stem), value
        previous, previous_labels = image, labels.get(int(path.stem), [])


def geometric_matches(iou):
    priority = min(iou.shape) + 1
    g_index, p_index = linear_sum_assignment(np.where(iou >= .5, priority+iou, 0.0),
                                              maximize=True)
    return {g: p for g, p in zip(g_index, p_index) if iou[g, p] >= .5}


def frame_diagnostics(gt, pred, unprompted):
    """Separate same-ID hits, matches to a different prompt ID, and unmatched objects."""
    iou = box_iou(gt, pred)
    matched = geometric_matches(iou)
    assigned = set(matched.values())
    unmatched_predictions = [i for i in range(len(pred)) if i not in assigned]
    unprompted_matches = geometric_matches(box_iou(unprompted, [pred[i] for i in unmatched_predictions]))
    other_predictions = [i for j, i in enumerate(unmatched_predictions)
                         if j not in unprompted_matches.values()]
    overlap = int(np.count_nonzero((iou[:, other_predictions] >= .5).any(axis=0)))
    close = np.zeros(len(gt), dtype=bool)
    if len(gt) > 1:
        box = np.asarray([row[1:] for row in gt], dtype=float)
        centers = box[:, :2] + box[:, 2:]/2
        dist = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        np.fill_diagonal(dist, np.inf)
        close = dist.min(axis=1) <= 2*np.sqrt(box[:, 2]*box[:, 3])
    groups = defaultdict(lambda: [0, 0, 0, 0])
    for index, (track_id, *_) in enumerate(gt):
        same = index in matched and pred[matched[index]][0] == track_id
        wrong = index in matched and pred[matched[index]][0] != track_id
        for group in ("all", "close" if close[index] else "separated"):
            values = groups[group]
            values[0] += 1
            values[1] += same
            values[2] += wrong
            values[3] += index not in matched
    return groups, len(matched), len(unprompted_matches), overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motion-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    motion_path = args.out / "background_motion.json"
    label_paths = sorted((args.data / "TrainLabels").glob("*.txt"))
    if not motion_path.exists():
        motion = {}
        for label in label_paths:
            frames = args.data / "TrainFrames" / label.stem
            paths = sorted(frames.glob("*.png"), key=lambda x: int(x.stem))
            motion[label.stem] = {str(frame): value for frame, value in
                                  estimate_motion(paths, read_mot(label))}
            print(f"Background motion: {label.stem} ({len(paths)} frames)", flush=True)
        motion_path.write_text(json.dumps(motion), encoding="utf-8")
    if args.motion_only:
        return
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    metrics = [HOTA(), CLEAR({"PRINT_CONFIG": False}), Identity({"PRINT_CONFIG": False})]
    per_mode = {mode: [{} for _ in metrics] for mode in ("prompted", "all_gt")}
    sequence_rows = []
    frame_rows = []
    strata = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for label in label_paths:
        name = label.stem
        prediction = args.out / "predictions" / f"{name}.txt"
        if args.allow_partial and not prediction.exists():
            continue
        prediction_rows = read_mot(prediction)
        meta = json.loads(prediction.with_suffix(".json").read_text(encoding="utf-8"))
        frame_ids = sorted(map(int, motion[name]))
        assert meta["frames"] == len(frame_ids) and frame_ids[0] == meta["first_frame"], name
        assert set(prediction_rows).issubset(frame_ids), name
        gt = read_mot(label)
        prompt_ids = set(meta["prompted_ids"])
        assert prompt_ids == {row[0] for row in gt[frame_ids[0]]}, name
        frame_ids = frame_ids[1:]
        pred = [prediction_rows.get(f, []) for f in frame_ids]
        gt_all = [gt.get(f, []) for f in frame_ids]
        gt_prompted = [[r for r in rows if r[0] in prompt_ids] for rows in gt_all]
        motion_values = [motion[name][str(f)] for f in frame_ids
                         if motion[name][str(f)] is not None]
        for mode, gt_mode in (("prompted", gt_prompted), ("all_gt", gt_all)):
            data = score_input(gt_mode, pred)
            outputs = []
            for index, metric in enumerate(metrics):
                result = metric.eval_sequence(data)
                per_mode[mode][index][name] = result
                outputs.append(result)
            sequence_rows.append(dict(
                protocol=mode, sequence=name, frames=len(frame_ids), initial_ids=len(prompt_ids),
                gt_ids=data["num_gt_ids"], gt_boxes=data["num_gt_dets"],
                predicted_boxes=data["num_tracker_dets"],
                mean_density=round(data["num_gt_dets"]/len(frame_ids), 3),
                motion_valid_pct=round(100*len(motion_values)/len(frame_ids), 2),
                motion_p90_px=round(float(np.percentile(motion_values, 90)), 3) if motion_values else "",
                fps=round(meta["frames"]/meta["seconds"], 2),
                peak_mib=round(meta["peak_allocated_mib"], 1), **score_row(outputs)))
        for index, (frame_id, g, p, all_boxes) in enumerate(zip(frame_ids, gt_prompted, pred, gt_all)):
            unprompted = [r for r in all_boxes if r[0] not in prompt_ids]
            groups, matches, on_unprompted, overlap = frame_diagnostics(g, p, unprompted)
            displacement = motion[name][str(frame_id)]
            density = "1–9" if len(g) < 10 else "10–24" if len(g) < 25 else "25+"
            speed = ("unavailable" if displacement is None else "<1 px" if displacement < 1
                     else "1–3 px" if displacement < 3 else "≥3 px")
            frame_rows.append(dict(sequence=name, frame=frame_id, gt=len(g), pred=len(p),
                                   matches=matches, same_id=groups["all"][1],
                                   wrong_id=groups["all"][2], close=groups["close"][0],
                                   unprompted_gt=len(unprompted), pred_on_unprompted=on_unprompted,
                                   unmatched_pred_overlapping_prompted=overlap,
                                   motion_px="" if displacement is None else round(displacement, 4)))
            strata["density", density] += groups["all"]
            strata["motion", speed] += groups["all"]
            strata["time", ("first third", "middle third", "last third")[3*index//len(frame_ids)]] += (
                groups["all"]
            )
            for group in ("close", "separated"):
                strata["proximity", group] += groups[group]
        print(f"Scored {name}", flush=True)
    summary = []
    for mode, mode_results in per_mode.items():
        combined = [metric.combine_sequences(result) for metric, result in zip(metrics, mode_results)]
        rows = [r for r in sequence_rows if r["protocol"] == mode]
        summary.append(dict(protocol=mode, sequences=len(rows), frames=sum(r["frames"] for r in rows),
                            gt_boxes=sum(r["gt_boxes"] for r in rows),
                            predicted_boxes=sum(r["predicted_boxes"] for r in rows),
                            mean_sequence_mota=round(float(np.mean([r["MOTA"] for r in rows])), 4),
                            **score_row(combined)))
    stratum_rows = []
    for (factor, group), (total, same, wrong, unmatched) in sorted(strata.items()):
        if total:
            stratum_rows.append(dict(factor=factor, group=group, gt_boxes=total, same_id=same,
                                     wrong_id=wrong, unmatched=unmatched,
                                     same_id_pct=round(100*same/total, 3),
                                     wrong_id_pct=round(100*wrong/total, 3),
                                     unmatched_pct=round(100*unmatched/total, 3)))
    for name, rows in (("summary", summary), ("per_sequence", sequence_rows),
                       ("per_frame", frame_rows), ("strata", stratum_rows)):
        save_csv(args.out / f"{name}.csv", rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
