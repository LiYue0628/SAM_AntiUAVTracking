"""SAM 2.1 automatic mask discovery, video memory, and external mask-IoU association."""

import argparse
import copy
import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import nms

from run_baseline import ROOT, PngFrames, build_sam2_video_predictor, mask_boxes

IOU_GATE = .2
MAX_MISSES = 8


@dataclass
class Track:
    last_seen: int
    kf: object = None
    outputs: dict = field(default_factory=lambda: {
        "cond_frame_outputs": {}, "non_cond_frame_outputs": {},
    })


def decode_detections(model, vision, sizes, grid, quality, decoder=None, score_mode="iou",
                      prompt_encoder=None, return_scores=False, box_head=None):
    """Run SAM's image-mask decoder on a uniform grid of foreground prompts."""
    image_size = model.image_size
    min_side, max_side = image_size//128, image_size//8
    point_batch = 256 if image_size == 256 else 128
    maps = [feat.permute(1, 2, 0).reshape(1, -1, *size) for feat, size in zip(vision, sizes)]
    image_embedding = maps[-1] + model.no_mem_embed.permute(1, 2, 0).reshape(1, -1, 1, 1)
    decoder = decoder or model.sam_mask_decoder
    prompt_encoder = prompt_encoder or model.sam_prompt_encoder
    image_pe = prompt_encoder.get_dense_pe()
    candidate_logits, candidate_scores, candidate_tokens = [], [], []
    for points in grid.split(point_batch):
        labels = torch.ones((len(points), 1), dtype=torch.int, device=grid.device)
        sparse, dense = prompt_encoder(points=(points[:, None], labels), boxes=None,
                                                  masks=None)
        masks, scores, tokens, objectness = decoder(
            image_embeddings=image_embedding, image_pe=image_pe,
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=True, repeat_image=True, high_res_features=maps[:-1],
        )
        if score_mode == "iou_obj":
            scores = scores * torch.sigmoid(objectness.float())
        # Reject obvious background regions cheaply at the decoder resolution.
        # A second size check uses the actual input-resolution binary masks.
        small = masks > 0
        width = small.any(dim=-2).sum(dim=-1)
        height = small.any(dim=-1).sum(dim=-1)
        keep = ((scores >= quality) &
                (width >= 1) & (height >= 1) &
                (width <= max_side//4+2) & (height <= max_side//4+2))
        candidate_logits.append(masks[keep])
        candidate_scores.append(scores[keep])
        if box_head is not None:
            candidate_tokens.append(tokens[keep])
    def result(masks, scores, boxes):
        out = (masks,) + ((scores,) if return_scores else ()) + ((boxes,) if box_head is not None else ())
        return out if len(out) > 1 else masks

    logits = torch.cat(candidate_logits)
    if not len(logits):
        empty = torch.empty((0, image_size, image_size), dtype=torch.bool, device=grid.device)
        return result(empty, torch.empty(0, device=grid.device), torch.empty((0, 4), device=grid.device))
    scores = torch.cat(candidate_scores)
    all_tokens = torch.cat(candidate_tokens) if box_head is not None else None
    # Upsample in chunks: with a low quality floor there can be thousands of candidates,
    # and a single float32 interpolation would exhaust GPU memory.
    kept_masks, kept_scores, kept_index = [], [], []
    for start, (chunk, chunk_scores) in enumerate(zip(logits.split(256), scores.split(256))):
        masks = F.interpolate(chunk[:, None].float(), (image_size, image_size),
                              mode="bilinear", align_corners=False)[:, 0] > 0
        width, height = masks.any(dim=1).sum(dim=1), masks.any(dim=2).sum(dim=1)
        keep = (width >= min_side) & (height >= min_side) & (width <= max_side) & (height <= max_side)
        kept_masks.append(masks[keep])
        kept_scores.append(chunk_scores[keep])
        kept_index.append(keep.nonzero()[:, 0] + 256*start)
    masks, scores, index = torch.cat(kept_masks), torch.cat(kept_scores), torch.cat(kept_index)
    if not len(masks):
        return result(masks, scores, torch.empty((0, 4), device=grid.device))
    x, y = masks.any(dim=1).int(), masks.any(dim=2).int()
    boxes = torch.stack((x.argmax(1), y.argmax(1), image_size - x.flip([1]).argmax(1),
                         image_size - y.flip([1]).argmax(1)), dim=1)
    kept = nms(boxes.float(), scores.float(), iou_threshold=.5)
    refined = None
    if box_head is not None:
        # Sub-pixel box refinement of the surviving candidates (box_head.py); masks unchanged.
        source = index[kept]
        refined = box_head(maps[0], maps[1], logits[source], all_tokens[source],
                           boxes[kept].float(), image_size).float()
    return result(masks[kept], scores[kept], refined)


def load_detection_heads(model, path):
    """Fine-tuned decoder (and prompt encoder) copies used only for candidate detection.

    Memory-based tracking keeps the pretrained modules, so fine-tuning cannot perturb it.
    """
    state = torch.load(path, map_location=model.device)
    decoder = copy.deepcopy(model.sam_mask_decoder).eval()
    decoder.load_state_dict(state["sam_mask_decoder"])
    prompt = model.sam_prompt_encoder
    if "sam_prompt_encoder" in state:
        prompt = copy.deepcopy(prompt).eval()
        prompt.load_state_dict(state["sam_prompt_encoder"])
    return decoder, prompt


FIXES = ("dedup", "stage2", "suppress", "merge", "age", "merge_obs", "kf")
DEDUP_IOMIN = .5      # observation vs higher-scored observation: same target
OVERLAP_IOMIN = .3    # observation vs a live track's prediction: belongs to that track
MERGE_IOU = .5        # two live tracks predicting the same mask: duplicates
AGE_BONUS = .1        # Hungarian tie-break towards older tracks (saturates at 50 frames)


class BoxKalman:
    """Constant-velocity Kalman filter on (cx, cy, w, h) in model-input pixels."""

    def __init__(self, box):
        self.x = np.r_[box, 0., 0.]
        size = max(4., float(np.sqrt(box[2]*box[3])))
        self.P = np.diag([size, size, size, size, 4*size, 4*size])**2 / 4
        self.F = np.eye(6)
        self.F[0, 4] = self.F[1, 5] = 1
        self.H = np.eye(4, 6)
        self.updates = 1

    def predict(self):
        size = max(4., float(np.sqrt(max(self.x[2], 1)*max(self.x[3], 1))))
        q = np.r_[[.05*size]*4, [.1*size]*2]**2
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(q)
        return self.x[:4]

    def update(self, box):
        size = max(4., float(np.sqrt(box[2]*box[3])))
        R = np.diag([.1*size]*4)**2
        y = np.asarray(box) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.updates += 1

    @property
    def center(self):
        return self.x[:2]

    @property
    def size(self):
        return max(2., float(np.sqrt(max(self.x[2], 1)*max(self.x[3], 1))))


def cxcywh(masks):
    """(cx, cy, w, h) of boolean masks (N,H,W) as a numpy array; empty masks give zeros."""
    rows = mask_boxes(masks[:, None].float()-.5)
    return np.array([[x+w/2, y+h/2, w, h] if v else [0, 0, 0, 0] for v, x, y, w, h in rows],
                    dtype=float).reshape(-1, 4)


def mask_overlap(left, right):
    """Pairwise mask IoU and intersection-over-min-area between boolean mask stacks."""
    a, b = left.flatten(1).float(), right.flatten(1).float()
    with torch.autocast("cuda", enabled=False):
        inter = a @ b.T
    area_a, area_b = a.sum(1)[:, None], b.sum(1)[None, :]
    iou = inter/(area_a + area_b - inter).clamp_min(1)
    iomin = inter/torch.minimum(area_a, area_b).clamp_min(1)
    return iou.cpu().numpy(), iomin.cpu().numpy()


def mask_centers(masks):
    """Centers and equivalent side lengths of boolean masks, in input pixels."""
    h, w = masks.shape[-2:]
    m = masks.float()
    area = m.sum((1, 2)).clamp_min(1)
    ys = torch.arange(h, device=m.device, dtype=torch.float32)
    xs = torch.arange(w, device=m.device, dtype=torch.float32)
    cy = (m.sum(2)*ys).sum(1)/area
    cx = (m.sum(1)*xs).sum(1)/area
    return torch.stack((cx, cy), 1).cpu().numpy(), area.sqrt().cpu().numpy()


def associate(predicted, observed, ages=None):
    if not len(predicted) or not len(observed):
        return [], None
    iou, _ = mask_overlap(predicted, observed)
    priority = min(iou.shape) + 2
    valid = iou >= IOU_GATE
    score = priority + iou
    if ages is not None:
        score = score + AGE_BONUS*np.minimum(np.asarray(ages, dtype=float), 50)[:, None]/50
    rows, cols = linear_sum_assignment(np.where(valid, score, 0), maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]], iou


def predict_track(model, index, features, memory, count):
    vision, pos, sizes = features
    return model.track_step(
        frame_idx=index, is_init_cond_frame=False, current_vision_feats=vision,
        current_vision_pos_embeds=pos, feat_sizes=sizes, point_inputs=None,
        mask_inputs=None, output_dict=memory, num_frames=count, run_mem_encoder=False,
    )


def encode_observations(model, index, features, masks, count):
    # SAM 2.1's mask-input path encodes the supplied observation directly.
    # Batch this path while keeping each track's stored memory independent.
    vision, pos, sizes = features
    for batch in masks.split(32):
        n = len(batch)
        encoded = model.track_step(
            frame_idx=index, is_init_cond_frame=True, point_inputs=None,
            current_vision_feats=[item.expand(-1, n, -1) for item in vision],
            current_vision_pos_embeds=[item.expand(-1, n, -1) for item in pos],
            feat_sizes=sizes, mask_inputs=batch[:, None].float(),
            output_dict={}, num_frames=count, run_mem_encoder=True,
        )
        encoding = [item[:1].clone() for item in encoded["maskmem_pos_enc"]]
        for row in range(n):
            yield dict(maskmem_features=encoded["maskmem_features"][row:row+1].clone(),
                       maskmem_pos_enc=encoding, obj_ptr=encoded["obj_ptr"][row:row+1].clone())


KF_DRIFT = 2.        # memory prediction further than this many target sizes from the KF: drift
KF_GATE = 2.         # re-association gate in target sizes (grows with time unseen)


def kf_stage(tracks, candidates, observed, assignments, index, counters):
    """Associate still-unassigned observations to unassigned tracks by Kalman-predicted boxes."""
    taken = set(assignments.values())
    free_t = [t for t in candidates if t not in taken]
    free_o = [j for j in range(len(observed)) if j not in assignments]
    if not free_t or not free_o:
        return
    ob = cxcywh(observed[free_o])
    cost = np.full((len(free_t), len(free_o)), np.inf)
    for a, tid in enumerate(free_t):
        kf = tracks[tid].kf
        unseen = index - tracks[tid].last_seen
        gate = KF_GATE*kf.size*(1 + .1*min(unseen, 30))
        osize = np.sqrt(np.maximum(ob[:, 2]*ob[:, 3], 1))
        ratio = osize/kf.size
        dist = np.linalg.norm(ob[:, :2] - kf.center, axis=1)
        ok = (dist <= gate) & (ratio > .5) & (ratio < 2)
        cost[a, ok] = dist[ok]/gate
    valid = np.isfinite(cost)
    if not valid.any():
        return
    r, c = linear_sum_assignment(np.where(valid, 2 - np.where(valid, cost, 0), 0), maximize=True)
    for a, b in zip(r, c):
        if valid[a, b]:
            assignments[free_o[b]] = free_t[a]
            counters["kf_reassoc"] += 1


def track_video(model, frames, grid, quality, max_frames, prediction, decoder=None,
                score_mode="iou", diagnostics=False, fixes=(), max_misses=MAX_MISSES, box_head=None):
    tracks = {}
    next_id = 1
    count = min(max_frames, len(frames)) if max_frames else len(frames)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    births = []
    counters = dict(dedup=0, stage2=0, suppressed=0, merged=0, kf_reassoc=0, kf_drift=0)
    births_at, last_seen = {}, {}
    partial = prediction.with_suffix(".partial")
    keep_window = max(model.num_maskmem * model.memory_temporal_stride_for_eval,
                      model.max_obj_ptrs_in_encoder)
    diag = prediction.with_suffix(".diag.partial").open("w") if diagnostics else None
    sx, sy = frames.width/model.image_size, frames.height/model.image_size
    with partial.open("w", newline="") as f:
        writer = csv.writer(f)
        for index in range(count):
            frame = int(frames.paths[index].stem)
            image = frames[index][None].to(device=model.device, dtype=torch.float32)
            _, *features = model._prepare_backbone_features(model.forward_image(image))
            observed = decode_detections(model, features[0], features[2], grid, quality,
                                         decoder=(decoder or (None, None))[0], score_mode=score_mode,
                                         prompt_encoder=(decoder or (None, None))[1], box_head=box_head)
            refined = None
            if box_head is not None:
                observed, refined = observed
            if "dedup" in fixes and len(observed) > 1:
                # Observations arrive sorted by score (NMS order). Drop a candidate whose mask
                # is mostly inside a higher-scored one: box NMS at 0.5 misses these on ~10 px
                # targets, and each surviving duplicate would seed a duplicate track.
                _, iomin = mask_overlap(observed, observed)
                keep = []
                for j in range(len(observed)):
                    if all(iomin[j, k] < DEDUP_IOMIN for k in keep):
                        keep.append(j)
                counters["dedup"] += len(observed) - len(keep)
                observed = observed[keep]
                refined = refined[keep] if refined is not None else None
            if "kf" in fixes:
                for track in tracks.values():
                    track.kf.predict()
            active_ids = [t for t in tracks if index-tracks[t].last_seen < MAX_MISSES]
            lost_ids = [t for t in tracks if index-tracks[t].last_seen >= MAX_MISSES]
            assignments = {}
            track_rows = []
            merged = []
            suppressed = set()
            if active_ids and (len(observed) or diag or "merge" in fixes or "kf" in fixes):
                outs = [predict_track(model, index, features, tracks[tid].outputs, count)
                        for tid in active_ids]
                predicted = torch.cat([o["pred_masks_high_res"][:, 0] > 0 for o in outs])
                all_ids, all_predicted, all_outs = active_ids, predicted, outs
                if "kf" in fixes:
                    # Drift suppression: a memory prediction far from the Kalman prediction
                    # (after the filter has a velocity estimate) is not trusted for association.
                    boxes_p = cxcywh(predicted)
                    for i, tid in enumerate(active_ids):
                        kf = tracks[tid].kf
                        if kf.updates >= 3 and boxes_p[i, 2] > 0:
                            dist = np.linalg.norm(boxes_p[i, :2] - kf.center)
                            if dist > max(KF_DRIFT*kf.size, 6.):
                                predicted[i] = False
                                counters["kf_drift"] += 1
                if ("merge" in fixes or "merge_obs" in fixes) and len(active_ids) > 1:
                    # Duplicate tracks: keep one, delete the other. "merge" keeps the older
                    # (lower id); "merge_obs" keeps the one whose prediction best matches an
                    # observation this frame (older wins ties / when nothing is observed).
                    tiou, _ = mask_overlap(predicted, predicted)
                    order = np.argsort(active_ids)
                    if "merge_obs" in fixes and len(observed):
                        fit = mask_overlap(predicted, observed)[0].max(1)
                        order = sorted(range(len(active_ids)), key=lambda i: (-round(float(fit[i]), 3),
                                                                               active_ids[i]))
                    alive = []
                    for i in order:
                        i = int(i)
                        if not predicted[i].any() or all(tiou[i, k] < MERGE_IOU for k in alive):
                            alive.append(i)
                        else:
                            merged.append(active_ids[i])
                    alive.sort()
                    for tid in merged:
                        del tracks[tid]
                    counters["merged"] += len(merged)
                    active_ids = [active_ids[i] for i in alive]
                    predicted = predicted[alive]
                ages = [index - births_at.get(tid, index) for tid in active_ids] if "age" in fixes else None
                pairs, iou = (associate(predicted, observed, ages)
                              if len(observed) and len(active_ids) else ([], None))
                assignments = {j: active_ids[i] for i, j in pairs}
                if len(observed) and len(active_ids) and ({"stage2", "suppress"} & set(fixes)):
                    _, iomin = mask_overlap(predicted, observed)
                    taken = {a for a, _ in pairs}
                    free_t = [i for i in range(len(active_ids)) if i not in taken]
                    free_o = [j for j in range(len(observed)) if j not in assignments]
                    if "stage2" in fixes and free_t and free_o:
                        # Second stage for tiny targets: mask IoU fails on 1-2 px offsets, so
                        # accept containment (IoMin) or a center distance within one box size.
                        pc, ps = mask_centers(predicted[free_t])
                        oc, osz = mask_centers(observed[free_o])
                        empty = ~predicted[free_t].flatten(1).any(1).cpu().numpy()
                        dist = np.linalg.norm(pc[:, None]-oc[None], axis=2)
                        sub = iomin[np.ix_(free_t, free_o)]
                        ok = (sub >= OVERLAP_IOMIN) | (dist <= np.maximum(ps[:, None], osz[None]))
                        ok &= ~empty[:, None]
                        if ok.any():
                            r, c = linear_sum_assignment(np.where(ok, 2 - dist/(1+dist.max()), 0),
                                                         maximize=True)
                            for a, b in zip(r, c):
                                if ok[a, b]:
                                    assignments[free_o[b]] = active_ids[free_t[a]]
                                    counters["stage2"] += 1
                    if "kf" in fixes:
                        kf_stage(tracks, active_ids + lost_ids, observed, assignments, index, counters)
                    if "suppress" in fixes:
                        # An unassigned observation lying on a live track's prediction is a
                        # duplicate of that target: no new track, no output box.
                        for j in range(len(observed)):
                            if j not in assignments and (iomin[:, j] >= OVERLAP_IOMIN).any():
                                suppressed.add(j)
                        counters["suppressed"] += len(suppressed)
                elif len(observed) and "kf" in fixes and lost_ids:
                    kf_stage(tracks, lost_ids, observed, assignments, index, counters)
                if diag:
                    # Log every track that predicted this frame (merged ones show assigned=-1).
                    active_ids, predicted, outs = all_ids, all_predicted, all_outs
                    pairs = [(active_ids.index(t), j) for j, t in assignments.items() if t in active_ids]
                    if len(observed) and len(active_ids):
                        iou, _ = mask_overlap(predicted, observed)
                    # Per live track: memory-predicted box (original pixels), object score,
                    # best mask IoU with any observation, and the assigned observation.
                    pbox = mask_boxes(predicted[:, None].float()-.5)
                    assigned = {i: j for i, j in pairs}
                    for i, tid in enumerate(active_ids):
                        valid, x, y, w, h = pbox[i]
                        best = int(iou[i].argmax()) if iou is not None and iou.shape[1] else -1
                        track_rows.append([
                            tid, index-last_seen.get(tid, index),
                            [round(x*sx, 2), round(y*sy, 2), round(w*sx, 2), round(h*sy, 2)] if valid else None,
                            round(float(outs[i]["object_score_logits"].float().item()), 3),
                            best, round(float(iou[i, best]), 4) if best >= 0 else 0.0,
                            assigned.get(i, -1)])
            if not active_ids and lost_ids and len(observed) and "kf" in fixes:
                kf_stage(tracks, lost_ids, observed, assignments, index, counters)
            if suppressed:
                kept = [j for j in range(len(observed)) if j not in suppressed]
                assignments = {kept.index(j): t for j, t in assignments.items() if j not in suppressed}
                observed = observed[kept]
                refined = refined[kept] if refined is not None else None
            obs_boxes = cxcywh(observed) if len(observed) else None
            if refined is not None and len(observed):
                r = refined.cpu().numpy()
                obs_boxes = np.c_[(r[:, :2] + r[:, 2:])/2, r[:, 2:] - r[:, :2]]
            updates = encode_observations(model, index, features, observed, count) if len(observed) else ()
            for observation, updated in enumerate(updates):
                track_id = assignments.get(observation)
                new = track_id is None
                if new:
                    track_id = next_id
                    next_id += 1
                    tracks[track_id] = Track(index)
                    if "kf" in fixes:
                        tracks[track_id].kf = BoxKalman(obs_boxes[observation])
                    births.append((frame, track_id))
                    births_at[track_id] = index
                track = tracks[track_id]
                key = "cond_frame_outputs" if new else "non_cond_frame_outputs"
                track.outputs[key][index] = updated
                if "kf" in fixes and not new:
                    track.kf.update(obs_boxes[observation])
                track.last_seen = index
                last_seen[track_id] = index
                assignments[observation] = track_id
            deleted = []
            for track_id, track in list(tracks.items()):
                if index-track.last_seen >= max_misses:
                    del tracks[track_id]
                    deleted.append(track_id)
                else:
                    track.outputs["non_cond_frame_outputs"].pop(index-keep_window, None)
            # Return predictions to the original, anisotropically resized frame coordinates.
            boxes = mask_boxes(observed[:, None].float()-.5) if len(observed) else []
            if refined is not None and len(observed):
                boxes = [(1, x0, y0, x1-x0, y1-y0) for x0, y0, x1, y1 in refined.cpu().tolist()]
            for j, (_, x, y, w, h) in enumerate(boxes):
                writer.writerow((frame, assignments[j], x*sx, y*sy, w*sx, h*sy, 1, -1, -1, -1))
            if diag:
                diag.write(json.dumps(dict(
                    frame=frame, obs=[[assignments[j], round(x*sx, 2), round(y*sy, 2), round(w*sx, 2),
                                       round(h*sy, 2)] for j, (_, x, y, w, h) in enumerate(boxes)],
                    tracks=track_rows, deleted=deleted, merged=merged), separators=(",", ":")) + "\n")
            if (index+1) % 100 == 0:
                f.flush()
                print(f"{prediction.stem}: {index+1}/{count}, "
                      f"{(index+1)/(time.perf_counter()-started):.2f} FPS, "
                      f"{len(tracks)} live tracks", flush=True)
    meta = dict(sequence=prediction.stem, frames=count, first_frame=int(frames.paths[0].stem),
                births=births, fix_counters=counters, seconds=time.perf_counter()-started,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    prediction.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    if diag:
        diag.close()
        prediction.with_suffix(".diag.partial").replace(prediction.with_suffix(".diag.jsonl"))
    partial.replace(prediction)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequence", nargs="+")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--image-size", type=int, choices=(256, 512), default=512)
    parser.add_argument("--grid", type=int, default=48)
    parser.add_argument("--quality", type=float, default=.35)
    parser.add_argument("--decoder", type=Path,
                        help="Fine-tuned mask-decoder state for candidate detection only")
    parser.add_argument("--score", choices=("iou", "iou_obj"), default="iou")
    parser.add_argument("--fix", nargs="*", choices=FIXES, default=[],
                        help="association fixes: dedup/stage2/suppress (no duplicate births), "
                             "merge (duplicate tracks), age (tie-break to older tracks)")
    parser.add_argument("--box-head", type=Path, help="box_head.py checkpoint for box refinement")
    parser.add_argument("--max-misses", type=int, default=MAX_MISSES,
                        help="delete a track after this many unassigned frames (memory prediction "
                             "stops after MAX_MISSES; with --fix kf only the Kalman state is kept)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Write per-frame track/association diagnostics (*.diag.jsonl)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(ROOT / "checkpoints/sam2.1_hiera_tiny.pt"),
        hydra_overrides_extra=[f"++model.image_size={args.image_size}"],
        apply_postprocessing=False,
    )
    assert model.image_size == args.image_size
    axis = (torch.arange(args.grid, device=model.device)+.5) * (model.image_size/args.grid)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x.flatten(), y.flatten()), dim=1)
    sequences = args.sequence or sorted(p.name for p in (args.data / "TrainFrames").iterdir() if p.is_dir())
    decoder = load_detection_heads(model, args.decoder) if args.decoder else None
    config = dict(image_size=model.image_size, grid=args.grid, quality=args.quality,
                  mask_iou_gate=IOU_GATE, max_misses=MAX_MISSES, max_frames=args.max_frames)
    if args.decoder:
        config.update(decoder=str(args.decoder), score=args.score)
    if args.fix:
        config.update(fix=sorted(args.fix))
    if args.max_misses != MAX_MISSES:
        config.update(max_misses=args.max_misses)
    box_head = None
    if args.box_head:
        from box_head import load_box_head
        box_head = load_box_head(args.box_head, model.device)
        config.update(box_head=str(args.box_head))
    manifest = args.out / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Existing settings differ: {manifest}")
    manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name in sequences:
            destination = args.out / f"{name}.txt"
            if destination.exists() and destination.with_suffix(".json").exists():
                continue
            frames = PngFrames(args.data / "TrainFrames" / name, model.image_size)
            print(f"Running {name}: {len(frames)} frames", flush=True)
            result = track_video(model, frames, grid, args.quality, args.max_frames, destination,
                                 decoder, args.score, args.diagnostics, tuple(args.fix),
                                 args.max_misses, box_head)
            print(json.dumps({**result, "births": len(result["births"])}), flush=True)


if __name__ == "__main__":
    main()
