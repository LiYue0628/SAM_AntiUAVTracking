"""Render a side-by-side comparison MP4 and README-friendly GIF from a built viewer HTML.

Usage (repository root):
  python experiments/sam21_tiny/make_demo_video.py \
      --html docs/demo/MultiUAV-115.html \
      --mp4 assets/demo_MultiUAV-115.mp4 \
      --gif assets/demo_MultiUAV-115.gif
"""

import argparse
import base64
import colorsys
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Palette matching viewer_template.html
BG = (16, 20, 19)
PANEL = (24, 30, 28)
LINE = (44, 53, 50)
TEXT = (230, 235, 232)
MUTED = (150, 163, 157)
ACCENT = (242, 181, 68)   # gold
CORAL = (255, 107, 94)    # baseline / miss
WHITE = (235, 240, 237)

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
FONT_BOLD_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]


def load_font(size, bold=False):
    for p in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def track_color(track_id):
    h = ((track_id * 137.508) % 360.0) / 360.0
    r, g, b = colorsys.hls_to_rgb(h, 0.64, 0.85)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def load_viewer_data(html_path):
    text = Path(html_path).read_text(encoding="utf-8")
    m = re.search(r"const D = (\{.*?\});\n", text, re.S)
    if not m:
        raise ValueError(f"Could not locate embedded viewer data in {html_path}")
    return json.loads(m.group(1))


def decode_jpeg_rgb(b64_str):
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode embedded JPEG frame")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def build_trail_index(run_boxes, start_hist, end_frame):
    trails = defaultdict(list)
    for f in range(start_hist, end_frame + 1):
        for b in run_boxes[f]:
            tid, x, y, w, h = b[0], b[1], b[2], b[3], b[4]
            trails[tid].append((f, x + w * 0.5, y + h * 0.5))
    return trails


def draw_panel_frame(base_rgb, boxes, trails, frame_idx, trail_len, font_id):
    # Draw semi-transparent trails with OpenCV for speed, then boxes/labels
    overlay = base_rgb.copy()
    for b in boxes:
        tid = b[0]
        pts = [p for p in trails[tid] if frame_idx - trail_len < p[0] <= frame_idx]
        if len(pts) < 2:
            continue
        col = track_color(tid)
        for i in range(1, len(pts)):
            if pts[i][0] - pts[i - 1][0] <= trail_len:
                p0 = (int(round(pts[i - 1][1])), int(round(pts[i - 1][2])))
                p1 = (int(round(pts[i][1])), int(round(pts[i][2])))
                cv2.line(overlay, p0, p1, col, 1, cv2.LINE_AA)
    blended = cv2.addWeighted(overlay, 0.7, base_rgb, 0.3, 0)

    img = Image.fromarray(blended)
    draw = ImageDraw.Draw(img)
    for b in boxes:
        tid, x, y, w, h = b[0], b[1], b[2], b[3], b[4]
        col = track_color(tid)
        x0, y0, x1, y1 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tx, ty = x0, max(0, y0 - 12)
        label = str(tid)
        draw.text((tx + 1, ty + 1), label, font=font_id, fill=(0, 0, 0))
        draw.text((tx, ty), label, font=font_id, fill=col)
    return img


def draw_timeline(draw, rect, gt_counts, final_hits, base_hits, frame_idx, start_f, end_f, font_sm):
    x0, y0, x1, y1 = rect
    draw.rectangle([x0, y0, x1, y1], fill=PANEL, outline=LINE, width=1)

    n = len(gt_counts)
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 10
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    pw, ph = px1 - px0, py1 - py0
    top = max(1, max(gt_counts))

    def to_xy(i, v):
        x = px0 + (i / max(1, n - 1)) * pw
        y = py1 - (v / top) * ph
        return x, y

    # Highlight active demo window
    wx0 = to_xy(start_f, 0)[0]
    wx1 = to_xy(end_f, 0)[0]
    draw.rectangle([wx0, py0, wx1, py1], fill=(34, 42, 39))

    # Faint horizontal grid lines
    for frac in (0.5, 1.0):
        gy = py1 - frac * ph
        draw.line([(px0, gy), (px1, gy)], fill=(38, 46, 43), width=1)

    # Polylines
    draw.line([to_xy(i, v) for i, v in enumerate(gt_counts)], fill=MUTED, width=2)
    draw.line([to_xy(i, v) for i, v in enumerate(base_hits)], fill=CORAL, width=2)
    draw.line([to_xy(i, v) for i, v in enumerate(final_hits)], fill=ACCENT, width=2)

    # Playhead
    hx = to_xy(frame_idx, 0)[0]
    draw.line([(hx, y0 + 20), (hx, y1 - 2)], fill=WHITE, width=2)

    # Legend
    lx, ly = x0 + 14, y0 + 4
    items = [
        (MUTED, "标注目标数 (GT)"),
        (ACCENT, "最终配置命中数"),
        (CORAL, "预训练基线命中数"),
    ]
    for col, label in items:
        draw.rectangle([lx, ly + 5, lx + 12, ly + 9], fill=col)
        draw.text((lx + 16, ly), label, font=font_sm, fill=TEXT)
        lx += int(draw.textlength(label, font=font_sm)) + 34

    # Window note on right
    note = f"演示片段：第 {start_f + 1}–{end_f + 1} 帧（共 {end_f - start_f + 1} 帧，高亮区）"
    nw = draw.textlength(note, font=font_sm)
    draw.text((x1 - 14 - nw, ly), note, font=font_sm, fill=MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", type=Path, default=Path("docs/demo/MultiUAV-115.html"))
    parser.add_argument("--mp4", type=Path, default=Path("assets/demo_MultiUAV-115.mp4"))
    parser.add_argument("--gif", type=Path, default=Path("assets/demo_MultiUAV-115.gif"))
    parser.add_argument("--check-frame", type=Path, default=None)
    parser.add_argument("--start", type=int, default=120)
    parser.add_argument("--length", type=int, default=180)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--trail-len", type=int, default=30)
    parser.add_argument("--gif-width", type=int, default=800)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument("--gif-fps", type=float, default=8.0)
    parser.add_argument("--gif-colors", type=int, default=96)
    args = parser.parse_args()

    data = load_viewer_data(args.html)
    n_frames = len(data["ids"])
    w_img, h_img = data["width"], data["height"]
    run_names = [r["name"] for r in data["runs"]]
    print(f"Loaded {data['sequence']}: {n_frames} frames, {w_img}x{h_img}, runs={run_names}")

    # Expected: 0 = final online, 1 = round 1, 2 = pretrained
    final_run = data["runs"][0]
    base_run = data["runs"][2]

    start_f = max(0, min(args.start, n_frames - 1))
    end_f = min(n_frames - 1, start_f + args.length - 1)
    hist_start = max(0, start_f - args.trail_len)

    base_trails = build_trail_index(base_run["boxes"], hist_start, end_f)
    final_trails = build_trail_index(final_run["boxes"], hist_start, end_f)

    gt_counts = [len(g) for g in data["gt"]]
    final_hits = final_run["hits"]
    base_hits = base_run["hits"]

    # Canvas geometry (even dimensions)
    margin = 16
    gap = 16
    canvas_w = margin * 2 + w_img * 2 + gap   # 1328
    canvas_h = 720
    header_h = 46
    panel_title_y = 48
    img_y = 78
    stats_y = img_y + h_img                   # 590
    stats_h = 26
    tl_rect = (margin, stats_y + stats_h + 10, canvas_w - margin, canvas_h - 10)  # 626..710

    font_title = load_font(18, bold=True)
    font_sub = load_font(14, bold=True)
    font_sm = load_font(12, bold=False)
    font_id = load_font(11, bold=True)

    args.mp4.parent.mkdir(parents=True, exist_ok=True)
    args.gif.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    used_codec = None
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        candidate = cv2.VideoWriter(str(args.mp4), fourcc, args.fps, (canvas_w, canvas_h))
        if candidate.isOpened():
            writer = candidate
            used_codec = codec
            break
        candidate.release()
    if writer is None:
        raise RuntimeError(f"Could not open video writer for {args.mp4}")
    print(f"Using video codec: {used_codec}")

    gif_frames = []
    mid_f = (start_f + end_f) // 2
    mean_gt = sum(gt_counts) / max(1, len(gt_counts))

    try:
        for idx, f in enumerate(range(start_f, end_f + 1)):
            base_rgb = decode_jpeg_rgb(data["frames"][f])
            left_img = draw_panel_frame(base_rgb, base_run["boxes"][f], base_trails, f, args.trail_len, font_id)
            right_img = draw_panel_frame(base_rgb, final_run["boxes"][f], final_trails, f, args.trail_len, font_id)

            canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
            draw = ImageDraw.Draw(canvas)

            # Header
            draw.line([(0, header_h - 1), (canvas_w, header_h - 1)], fill=LINE, width=1)
            title = f"红外反无人机多目标跟踪演示：{data['sequence']}（每帧平均 {mean_gt:.1f} 个目标）"
            draw.text((margin, 12), title, font=font_title, fill=TEXT)
            pos_txt = f"第 {f + 1:03d} / {n_frames} 帧"
            pw_txt = draw.textlength(pos_txt, font=font_sub)
            draw.text((canvas_w - margin - pw_txt, 14), pos_txt, font=font_sub, fill=ACCENT)

            # Panel titles
            lx0 = margin
            rx0 = margin + w_img + gap
            draw.rectangle([lx0, panel_title_y + 7, lx0 + 10, panel_title_y + 17], fill=CORAL)
            draw.text((lx0 + 16, panel_title_y + 2),
                      "预训练 SAM 2.1（基线）  |  HOTA 11.9 · AssA 3.5 · IDSW 6044",
                      font=font_sub, fill=TEXT)

            draw.rectangle([rx0, panel_title_y + 7, rx0 + 10, panel_title_y + 17], fill=ACCENT)
            draw.text((rx0 + 16, panel_title_y + 2),
                      "最终配置（在线，第三轮）  |  HOTA 55.5 · AssA 40.2 · MOTA 96.7 · IDSW 87",
                      font=font_sub, fill=TEXT)

            # Paste frames + borders
            canvas.paste(left_img, (lx0, img_y))
            canvas.paste(right_img, (rx0, img_y))
            draw.rectangle([lx0 - 1, img_y - 1, lx0 + w_img, img_y + h_img], outline=LINE, width=1)
            draw.rectangle([rx0 - 1, img_y - 1, rx0 + w_img, img_y + h_img], outline=LINE, width=1)

            # Stats bars
            gt_n = gt_counts[f]
            for px0, r_boxes, r_hit in (
                (lx0, base_run["boxes"][f], base_hits[f]),
                (rx0, final_run["boxes"][f], final_hits[f]),
            ):
                draw.rectangle([px0, stats_y, px0 + w_img, stats_y + stats_h], fill=PANEL, outline=LINE, width=1)
                pred_n = len(r_boxes)
                fp_n = pred_n - r_hit
                fn_n = gt_n - r_hit
                st = f"标注 GT: {gt_n:2d}   |   输出框: {pred_n:2d}   |   命中: {r_hit:2d}   |   误检: {fp_n:2d}   |   漏检: {fn_n:2d}"
                draw.text((px0 + 12, stats_y + 4), st, font=font_sm, fill=TEXT)

            # Timeline chart
            draw_timeline(draw, tl_rect, gt_counts, final_hits, base_hits, f, start_f, end_f, font_sm)

            # Write MP4 frame
            bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
            writer.write(bgr)

            if args.check_frame and f == mid_f:
                args.check_frame.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(args.check_frame)

            # Collect GIF frame
            if idx % args.gif_stride == 0:
                gh = int(round(canvas_h * (args.gif_width / canvas_w)))
                small = canvas.resize((args.gif_width, gh), Image.Resampling.LANCZOS)
                q = small.quantize(colors=args.gif_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                gif_frames.append(q)
    finally:
        writer.release()

    duration_ms = int(round(1000.0 / args.gif_fps))
    gif_frames[0].save(
        args.gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"MP4: {args.mp4} ({args.mp4.stat().st_size / 2**20:.2f} MiB, {end_f - start_f + 1} frames)")
    print(f"GIF: {args.gif} ({args.gif.stat().st_size / 2**20:.2f} MiB, {len(gif_frames)} frames)")
    if args.check_frame and args.check_frame.exists():
        print(f"Check frame: {args.check_frame}")


if __name__ == "__main__":
    main()
