"""Attribute identity breaks of the automatic SAM 2.1 tracker using per-frame diagnostics.

Inputs are the outputs of `run_discovery.py --diagnostics`: `<seq>.txt`, `<seq>.json` and
`<seq>.diag.jsonl` (per live track: memory-predicted box, object score, best mask IoU with any
observation, and the Hungarian assignment). GT and predictions are matched per frame with
one-to-one box IoU >= 0.5 (same rule as the evaluation scripts).

Per GT trajectory, every time it is matched again after its previous match, we compare the
predicted ID with the ID of the previous match. A change is an identity break; it is
attributed by the state of the previous track A at the break frame:

  A_deleted        A was deleted (>= MAX_MISSES consecutive unassigned frames) before the break.
  A_no_object      A alive, but its memory prediction is empty (object score <= 0).
  A_drifted        A alive, memory prediction box IoU with the GT < 0.3 (prediction left target).
  A_gate           Prediction on the target, but mask IoU with the target's observation < gate.
  A_competition    Prediction on the target and mask IoU >= gate, but Hungarian gave the
                   observation to another track (or A took another observation).

The new ID B is labelled `B_new` (born at this frame) or `B_existing` (an older track took
over: swap / hijack). Gaps (frames the GT was unmatched before re-matching) are split into
detection misses: no candidate (max box IoU < 0.1), poorly localized candidate (0.1-0.5), or
the overlapping candidate was assigned to another GT.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluate import box_iou, estimate_motion, geometric_matches
from run_baseline import read_mot
from run_discovery import IOU_GATE

CAUSES = ("A_merged", "A_deleted", "A_no_object", "A_drifted", "A_gate", "A_competition")


def xywh_iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0., min(ax0+aw, bx0+bw) - max(ax0, bx0))
    iy = max(0., min(ay0+ah, by0+bh) - max(ay0, by0))
    inter = ix*iy
    return inter/max(1e-9, aw*ah + bw*bh - inter)


def bin_of(value, edges, labels):
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def analyse_sequence(name, data, pred_dir, motion_on):
    meta = json.loads((pred_dir/f"{name}.json").read_text(encoding="utf-8"))
    diag = [json.loads(line) for line in (pred_dir/f"{name}.diag.jsonl").open(encoding="utf-8")]
    labels = read_mot(data/"TrainLabels"/f"{name}.txt")
    births = {tid: frame for frame, tid in meta["births"]}
    frame_ids = [d["frame"] for d in diag]
    motion = {}
    if motion_on:
        paths = sorted((data/"TrainFrames"/name).glob("*.png"), key=lambda p: int(p.stem))[:len(diag)]
        motion = dict(estimate_motion(paths, labels))

    events, gaps, fn_rows = [], [], Counter()
    state = {}  # gt id -> (last matched index, pred id, gt box at that time)
    unmatched_run = defaultdict(list)  # gt id -> miss causes since last match
    per_frame_tracks = []
    for index, d in enumerate(diag):
        gt = labels.get(d["frame"], [])
        obs = [tuple(o) for o in d["obs"]]
        iou = box_iou(gt, obs) if gt and obs else np.zeros((len(gt), len(obs)))
        match = geometric_matches(iou) if gt and obs else {}
        tracks = {row[0]: row for row in d["tracks"]}
        per_frame_tracks.append(tracks)
        boxes = np.asarray([r[1:] for r in gt], dtype=float).reshape(-1, 4)
        centers = boxes[:, :2] + boxes[:, 2:]/2
        sizes = np.sqrt(boxes[:, 2]*boxes[:, 3])
        if len(gt) > 1:
            dist = np.linalg.norm(centers[:, None]-centers[None], axis=2)
            np.fill_diagonal(dist, np.inf)
            nn_ratio = dist.min(1)/np.maximum(sizes, 1)
        else:
            nn_ratio = np.full(len(gt), np.inf)
        for g, (gid, *box) in enumerate(gt):
            if g not in match:
                best = iou[g].max() if iou.shape[1] else 0.
                if best >= .5:
                    cause = "taken_by_other_gt"
                elif best >= .1:
                    cause = "poor_localization"
                else:
                    cause = "no_candidate"
                fn_rows[cause] += 1
                if gid in state:
                    unmatched_run[gid].append(cause)
                continue
            pid = obs[match[g]][0]
            if gid in state:
                last_index, last_pid, last_box = state[gid]
                gap = index - last_index - 1
                last_center = np.array(last_box[:2]) + np.array(last_box[2:])/2
                disp = float(np.linalg.norm(centers[g] - last_center))/max(1., sizes[g])
                misses = Counter(unmatched_run[gid])
                common = dict(sequence=name, frame=d["frame"], gt_id=gid, gap=gap,
                              size_px=round(float(sizes[g]), 2), disp_per_size=round(disp, 3),
                              nn_dist_per_size=round(float(nn_ratio[g]), 3),
                              motion_px="" if motion.get(d["frame"]) is None else round(motion[d["frame"]], 2),
                              miss_no_candidate=misses["no_candidate"],
                              miss_poor_localization=misses["poor_localization"],
                              miss_taken=misses["taken_by_other_gt"])
                if gap:
                    gaps.append(dict(common, same_id=int(pid == last_pid)))
                if pid != last_pid:
                    row = tracks.get(last_pid)
                    a_box = row[2] if row else None
                    if last_pid in d.get("merged", ()):
                        cause = "A_merged"
                        a_iou_gt = xywh_iou(a_box, box) if a_box else 0.
                    elif row is None:
                        cause = "A_deleted"
                        a_iou_gt = ""
                    else:
                        a_iou_gt = xywh_iou(a_box, box) if a_box else 0.
                        if a_box is None:
                            cause = "A_no_object"
                        elif a_iou_gt < .3:
                            cause = "A_drifted"
                        elif row[6] != -1:
                            # A was assigned another observation (neighbour / clutter).
                            cause = "A_competition"
                        elif row[5] < IOU_GATE:
                            # On target, but no observation reached the mask-IoU gate.
                            cause = "A_gate"
                        else:
                            cause = "A_competition"
                    # Was the winning track B also predicting this target (duplicate tracks)?
                    b_row = tracks.get(pid)
                    b_iou_gt = xywh_iou(b_row[2], box) if b_row and b_row[2] else 0.
                    events.append(dict(common, prev_id=last_pid, new_id=pid,
                                       b_box_iou_gt=round(b_iou_gt, 3),
                                       duplicate=int(row is not None and a_iou_gt != "" and a_iou_gt >= .3
                                                     and b_iou_gt >= .3),
                                       new_kind="B_new" if births.get(pid) == d["frame"] else "B_existing",
                                       cause=cause,
                                       a_age=row[1] if row else "",
                                       a_obj_score=row[3] if row else "",
                                       a_box_iou_gt="" if a_iou_gt == "" else round(a_iou_gt, 3),
                                       a_best_mask_iou=row[5] if row else "",
                                       a_assigned=row[6] if row else ""))
            state[gid] = (index, pid, box)
            unmatched_run[gid] = []
    return events, gaps, fn_rows, len(diag)


def save(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(r"D:\1A_liyue\code\CVPR_spilt_data_sampled_large\val"))
    parser.add_argument("--pred", type=Path, required=True, help="directory with *.txt/*.json/*.diag.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-motion", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    events, gaps, fns, frames = [], [], Counter(), 0
    names = sorted(p.name[:-len(".diag.jsonl")] for p in args.pred.glob("*.diag.jsonl"))
    per_seq = []
    for name in names:
        e, g, f, n = analyse_sequence(name, args.data, args.pred, not args.no_motion)
        events += e
        gaps += g
        fns += f
        frames += n
        c = Counter(r["cause"] for r in e)
        per_seq.append(dict(sequence=name, frames=n, breaks=len(e), **{k: c[k] for k in CAUSES},
                            reid_after_gap=round(np.mean([r["same_id"] for r in g]), 4) if g else ""))
        print(f"{name}: {len(e)} breaks", flush=True)
    save(args.out/"break_events.csv", events)
    save(args.out/"gap_events.csv", gaps)
    save(args.out/"per_sequence.csv", per_seq)

    summary = dict(sequences=len(names), frames=frames, breaks=len(events),
                   breaks_consecutive=sum(r["gap"] == 0 for r in events),
                   breaks_after_gap=sum(r["gap"] > 0 for r in events),
                   cause=dict(Counter(r["cause"] for r in events)),
                   cause_x_newkind={f"{a}|{b}": n for (a, b), n in
                                    Counter((r["cause"], r["new_kind"]) for r in events).items()},
                   false_negative_causes=dict(fns),
                   duplicate_track_breaks=sum(r["duplicate"] for r in events),
                   duplicate_by_cause=dict(Counter(r["cause"] for r in events if r["duplicate"])))
    # Re-identification success after a detection gap, by gap length.
    edges, names_ = (2, 4, 8, 16, 1e9), ("1", "2-3", "4-7", "8-15", ">=16")
    by_gap = defaultdict(list)
    for r in gaps:
        by_gap[bin_of(r["gap"], edges, names_)].append(r["same_id"])
    summary["reid_success_by_gap"] = {k: dict(n=len(v), rate=round(float(np.mean(v)), 4))
                                      for k, v in sorted(by_gap.items(), key=lambda kv: names_.index(kv[0]))}

    # Break rate per matched transition, stratified by context (consecutive matches included).
    def strat(key, edges, labels):
        out = {}
        for label in labels:
            br = [r for r in events if bin_of(r[key], edges, labels) == label]
            out[label] = dict(breaks=len(br), **{c: sum(r["cause"] == c for r in br) for c in CAUSES})
        return out
    summary["breaks_by_size_px"] = strat("size_px", (8, 12, 16, 24, 1e9), ("<8", "8-12", "12-16", "16-24", ">=24"))
    summary["breaks_by_disp_per_size"] = strat("disp_per_size", (.25, .5, 1, 2, 1e9),
                                               ("<0.25", "0.25-0.5", "0.5-1", "1-2", ">=2"))
    summary["breaks_by_nn_dist_per_size"] = strat("nn_dist_per_size", (2, 4, 8, 1e9), ("<2", "2-4", "4-8", ">=8"))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
