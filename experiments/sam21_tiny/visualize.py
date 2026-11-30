"""Render sequence scores and side-by-side ground-truth/prediction examples."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import save_csv
from run_baseline import read_mot


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sequence_chart(rows, output, image_size, automatic=False):
    rows.sort(key=lambda r: float(r["HOTA"]))
    names = [r["sequence"].removeprefix("MultiUAV-") for r in rows]
    y = np.arange(len(rows))
    fig, (ax_main, ax_motion) = plt.subplots(1, 2, sharey=True, figsize=(10, 7),
                                            width_ratios=[3, 1], layout="constrained")
    for key, marker, color in (("HOTA", "o", "#176b83"), ("AssA", "s", "#b76a27"),
                               ("IDF1", "^", "#684983")):
        ax_main.scatter([float(r[key]) for r in rows], y, marker=marker, label=key,
                        color=color, s=29, zorder=3)
    ax_main.set(xlim=(0, 102), yticks=y, yticklabels=names, xlabel="TrackEval score (%)",
                ylabel="MultiUAV sequence")
    ax_main.grid(alpha=.2)
    ax_main.legend(loc="lower right")
    points = [(float(r["motion_p90_px"]), i) for i, r in enumerate(rows)
              if r["motion_p90_px"] and float(r["motion_valid_pct"]) >= 20]
    if points:
        ax_motion.scatter(*zip(*points), color="#176b83", s=22)
    ax_motion.set(xlabel="Background motion\n90th percentile (px/frame)")
    ax_motion.grid(alpha=.2)
    title = ("automatic discovery and mask-IoU association" if automatic
             else "first-frame prompts, prompted-track scoring")
    fig.suptitle(f"SAM 2.1 Tiny | {title}, {image_size} px")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def strata_chart(rows, output):
    factors = ["density", "proximity", "motion", "time"]
    orders = [["1–9", "10–24", "25+"], ["close", "separated"],
              ["<1 px", "1–3 px", "≥3 px", "unavailable"],
              ["first third", "middle third", "last third"]]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4), sharey=True, layout="constrained")
    for ax, factor, order in zip(axes, factors, orders):
        indexed = {r["group"]: r for r in rows if r["factor"] == factor}
        entries = [indexed[g] for g in order if g in indexed]
        values = [float(r["same_id_pct"]) for r in entries]
        x = np.arange(len(entries))
        ax.bar(x, values, color="#176b83", width=.65)
        ax.set(xticks=x, xticklabels=[f'{r["group"]}\n{int(r["gt_boxes"]):,}' for r in entries],
               ylim=(0, 105), title=factor.capitalize())
        ax.grid(axis="y", alpha=.2)
        for i, value in enumerate(values):
            ax.text(i, value+1.3, f"{value:.1f}", ha="center", fontsize=9)
    axes[0].set_ylabel("Same-ID match at IoU ≥ 0.5 (%)")
    fig.supxlabel("Number of annotated target instances under each label")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def track_color(track_id):
    hue = np.uint8([[[int(track_id * 137.5) % 180, 215, 255]]])
    return tuple(int(value) for value in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])


def draw_boxes(image, rows):
    for track_id, x, y, w, h in rows:
        color = track_color(track_id)
        pt = (int(round(x)), int(round(y)))
        end = (int(round(x+w)), int(round(y+h)))
        cv2.rectangle(image, pt, end, color, 1, cv2.LINE_AA)
        cv2.putText(image, str(track_id), (pt[0], max(pt[1]-3, 9)),
                    cv2.FONT_HERSHEY_SIMPLEX, .33, color, 1, cv2.LINE_AA)


def paint_frame(path, gt, pred, stats, caption):
    image = cv2.imread(str(path))
    left, right = image.copy(), image.copy()
    draw_boxes(left, gt)
    draw_boxes(right, pred)
    height, width = image.shape[:2]
    canvas = np.full((height+80, width*2+12, 3), (25, 25, 25), dtype=np.uint8)
    canvas[40:height+40, :width] = left
    canvas[40:height+40, width+12:] = right
    identity = (f" | same-ID {stats['same_id']} | wrong-ID {stats['wrong_id']}"
                if "same_id" in stats else "")
    pred_label = "predictions" if identity else "predictions (tracker IDs)"
    for text, position in [
        (f'{caption}  |  GT: {len(gt)}', (12, 27)),
        (f'SAM 2.1 Tiny: {len(pred)} {pred_label}', (width+24, 27)),
        (f"Frame {stats['frame']} | matches {stats['matches']}{identity} | "
         f"background motion {stats['motion_px'] or 'NA'} px/frame",
         (12, height+66)),
    ]:
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, .59,
                    (232, 232, 232), 1, cv2.LINE_AA)
    return canvas


def select_cases(rows):
    weak = min(rows, key=lambda row: float(row["HOTA"]))
    strong = max(rows, key=lambda row: float(row["HOTA"]))
    rest = [r for r in rows if r["sequence"] not in {weak["sequence"], strong["sequence"]}]
    selected = [("lowest_hota", weak), ("highest_hota", strong)]
    usable = [r for r in rest if r["motion_p90_px"] and float(r["motion_valid_pct"]) >= 20]
    if usable:
        motion = max(usable, key=lambda row: float(row["motion_p90_px"]))
        selected.append(("large_background_motion", motion))
        rest.remove(motion)
    if rest:
        dense = max(rest, key=lambda row: float(row["mean_density"]))
        selected.append(("high_density", dense))
        rest.remove(dense)
    dense_sequences = [r for r in rest if float(r["mean_density"]) >= 10]
    if dense_sequences:
        selected.append(("low_association_dense", min(dense_sequences,
                                                      key=lambda row: float(row["AssA"]))))
    return selected


def select_window(rows, case, length=100):
    if len(rows) <= length:
        return rows
    if case == "large_background_motion":
        values = np.array([float(row["motion_px"] or 0) for row in rows])
    elif case == "high_density":
        values = np.array([float(row.get("close", row["gt"])) for row in rows])
    elif case == "low_association_dense":
        values = np.array([int(row.get("wrong_id", int(row["gt"])-int(row["matches"]))) for row in rows])
    else:
        values = np.array([int(row.get("same_id", row["matches"]))/max(1, int(row["gt"])) for row in rows])
        if case == "lowest_hota":
            values = -values
    start = int(np.argmax(np.convolve(values, np.ones(length), mode="valid")))
    return rows[start:start+length]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visual-dir", type=Path)
    parser.add_argument("--automatic", action="store_true")
    args = parser.parse_args()
    video_output = args.visual_dir or args.out / "visualizations"
    video_output.mkdir(parents=True, exist_ok=True)
    protocol = "automatic" if args.automatic else "prompted"
    seq_rows = [r for r in load_csv(args.out / "per_sequence.csv") if r["protocol"] == protocol]
    settings = args.out / "predictions" / "settings.json"
    image_size = json.loads(settings.read_text(encoding="utf-8"))["image_size"] if args.automatic else 512
    sequence_chart(seq_rows, video_output / "sequence_scores.png", image_size, args.automatic)
    if not args.automatic:
        strata_chart(load_csv(args.out / "strata.csv"), video_output / "strata.png")
    frame_rows = defaultdict(list)
    for row in load_csv(args.out / "per_frame.csv"):
        frame_rows[row["sequence"]].append(row)
    case_rows = []
    contact = []
    for case, seq in select_cases(seq_rows):
        name = seq["sequence"]
        labels = read_mot(args.data / "TrainLabels" / f"{name}.txt")
        first = min(labels)
        prompt_ids = {r[0] for r in labels[first]}
        pred = read_mot(args.out / "predictions" / f"{name}.txt")
        rows = select_window(frame_rows[name], case)
        file_prefix = f"{case}_{name}"
        mp4 = video_output / f"{file_prefix}.mp4"
        preview = video_output / f"{file_prefix}.png"
        writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 12, (1292, 592))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {mp4}")
        try:
            for i, row in enumerate(rows):
                frame = int(row["frame"])
                image = args.data / "TrainFrames" / name / f"{frame:06d}.png"
                gt_rows = labels.get(frame, [])
                if not args.automatic:
                    gt_rows = [r for r in gt_rows if r[0] in prompt_ids]
                rendered = paint_frame(image, gt_rows, pred.get(frame, []), row, f"{name} | {case}")
                writer.write(rendered)
                if i == len(rows)//2:
                    cv2.imwrite(str(preview), rendered)
                    contact.append(rendered)
        finally:
            writer.release()
        case_rows.append(dict(case=case, sequence=name, first_frame=rows[0]["frame"],
                              last_frame=rows[-1]["frame"], HOTA=seq["HOTA"],
                              video=mp4.name, image=preview.name))
    cv2.imwrite(str(video_output / "case_comparison.png"), cv2.vconcat(contact))
    save_csv(video_output / "case_index.csv", case_rows)


if __name__ == "__main__":
    main()
