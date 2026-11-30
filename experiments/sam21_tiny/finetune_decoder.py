"""Fine-tune SAM 2.1 Tiny's point-prompted mask decoder as a single-frame UAV candidate detector.

The image encoder (Hiera + FPN + conv_s0/s1) is frozen and run without gradients. Only a small
set of decoder (and optionally prompt-encoder) parameters is updated. Supervision comes from
MOT boxes only:

* Positive prompts: points inside GT boxes. Mask loss is box-projection Dice (BoxInst style)
  on the best of the three multimask outputs; IoU-head targets are the box IoU between each
  output's mask box and the GT box; the object-score head is pushed to 1.
* Negative prompts: a jittered grid matching the inference grid, excluding points inside or
  near any GT box. Their IoU-head targets and object scores are pushed to 0, which is what the
  inference-time quality threshold uses to reject background clutter.

The saved checkpoint is consumed by `run_discovery.py --decoder` (detection copy only) and by
`eval_candidates.py`.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from run_baseline import ROOT, build_sam2_video_predictor, read_mot
from sam2.utils.misc import _load_img_as_tensor

MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]

# Trainable parameter groups (names relative to the SAM2Base model).
PRESETS = {
    # Output heads + upscaling + output tokens: ~0.5M params.
    "heads": ("sam_mask_decoder.iou_prediction_head", "sam_mask_decoder.pred_obj_score_head",
              "sam_mask_decoder.output_hypernetworks_mlps", "sam_mask_decoder.output_upscaling",
              "sam_mask_decoder.iou_token", "sam_mask_decoder.mask_tokens",
              "sam_mask_decoder.obj_score_token"),
    # heads + the last token->image attention of the two-way transformer + point embeddings.
    "heads_attn": ("sam_mask_decoder.iou_prediction_head", "sam_mask_decoder.pred_obj_score_head",
                   "sam_mask_decoder.output_hypernetworks_mlps", "sam_mask_decoder.output_upscaling",
                   "sam_mask_decoder.iou_token", "sam_mask_decoder.mask_tokens",
                   "sam_mask_decoder.obj_score_token",
                   "sam_mask_decoder.transformer.final_attn_token_to_image",
                   "sam_mask_decoder.transformer.norm_final_attn",
                   "sam_mask_decoder.transformer.layers.1",
                   "sam_prompt_encoder.point_embeddings"),
}


class Frames(Dataset):
    def __init__(self, root, image_size, stride=1, train=True, seed=0, limit_per_seq=None):
        self.items = []
        for label in sorted((root / "TrainLabels").glob("*.txt")):
            rows = read_mot(label)
            paths = sorted((root / "TrainFrames" / label.stem).glob("*.png"), key=lambda p: int(p.stem))
            paths = paths[::stride]
            if limit_per_seq:
                rng = random.Random(seed)
                paths = sorted(rng.sample(paths, min(limit_per_seq, len(paths))), key=lambda p: int(p.stem))
            self.items += [(p, rows.get(int(p.stem), [])) for p in paths]
        self.image_size, self.train = image_size, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, rows = self.items[index]
        image, height, width = _load_img_as_tensor(str(path), self.image_size)
        boxes = torch.tensor([r[1:] for r in rows], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]  # xyxy, original pixels
        scale = torch.tensor([self.image_size/width, self.image_size/height]*2)
        boxes = (boxes*scale).clamp(0, self.image_size)
        boxes = boxes[(boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)]
        if self.train:
            if random.random() < .5:
                image = image.flip(-1)
                boxes[:, [0, 2]] = self.image_size - boxes[:, [2, 0]]
            # Mild global gain/bias jitter for thermal intensity variation.
            image = (image*random.uniform(.85, 1.15) + random.uniform(-.05, .05)).clamp(0, 1)
        image = (image.float() - MEAN)/STD
        return image, boxes, str(path), (height, width)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch], [b[3] for b in batch]


def sample_prompts(boxes, image_size, grid, max_pos, pos_per_box, device):
    """Return points (P,2), labels (P,) with 1=positive/0=negative, and GT index for positives."""
    step = image_size/grid
    axis = (torch.arange(grid, device=device)+.5)*step
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    neg = torch.stack((x.flatten(), y.flatten()), 1) + (torch.rand(grid*grid, 2, device=device)-.5)*step
    neg = neg.clamp(0, image_size-1e-3)
    if len(boxes):
        b = boxes.to(device)
        # Drop grid points inside or near any target (a ring of half the box size): those
        # prompts legitimately segment the target, so they are neither positive nor negative.
        size = (b[:, 2:] - b[:, :2]).clamp_min(4)
        margin = size*.5 + 2
        lo, hi = b[:, :2] - margin, b[:, 2:] + margin
        near = ((neg[:, None] >= lo[None]) & (neg[:, None] < hi[None])).all(-1)
        neg = neg[~near.any(1)]
        # Positives: uniform points inside the box, like an inference grid point landing on it.
        order = torch.randperm(len(b), device=device)[:max_pos]
        sel = b[order].repeat_interleave(pos_per_box, 0)
        frac = torch.rand(len(sel), 2, device=device)
        pos = sel[:, :2] + frac*(sel[:, 2:] - sel[:, :2])
        pos_idx = order.repeat_interleave(pos_per_box)
    else:
        pos, pos_idx = neg.new_zeros(0, 2), torch.zeros(0, dtype=torch.long, device=device)
    return pos, pos_idx, neg


def dice(pred, target, eps=1.):
    inter = (pred*target).sum(-1)
    return 1 - (2*inter + eps)/(pred.sum(-1) + target.sum(-1) + eps)


def mask_box(binary):
    """xyxy boxes of boolean masks (N,H,W); empty masks give zeros and valid=False."""
    xs, ys = binary.any(-2), binary.any(-1)
    valid = xs.any(-1)
    w, h = binary.shape[-1], binary.shape[-2]
    x0 = xs.int().argmax(-1)
    x1 = w - xs.flip(-1).int().argmax(-1)
    y0 = ys.int().argmax(-1)
    y1 = h - ys.flip(-1).int().argmax(-1)
    return torch.stack((x0, y0, x1, y1), -1).float(), valid


def pair_iou(a, b):
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area = lambda t: (t[..., 2:] - t[..., :2]).clamp_min(0).prod(-1)
    return inter/(area(a) + area(b) - inter).clamp_min(1e-6)


def run_decoder(model, decoder, prompt_encoder, maps, points, image_embedding):
    labels = torch.ones((len(points), 1), dtype=torch.int, device=points.device)
    sparse, dense = prompt_encoder(points=(points[:, None], labels), boxes=None, masks=None)
    return decoder(image_embeddings=image_embedding, image_pe=prompt_encoder.get_dense_pe(),
                   sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                   multimask_output=True, repeat_image=True, high_res_features=maps)


def frame_loss(model, image_embedding, maps, boxes, args):
    device = image_embedding.device
    S = model.image_size
    pos, pos_idx, neg = sample_prompts(boxes, S, args.train_grid, args.max_pos, args.pos_per_box, device)
    if len(neg) > args.max_neg:
        neg = neg[torch.randperm(len(neg), device=device)[:args.max_neg]]
    points = torch.cat((pos, neg))
    masks, iou_pred, _, obj = run_decoder(model, model.sam_mask_decoder, model.sam_prompt_encoder,
                                          maps, points, image_embedding)
    iou_pred, obj = iou_pred.float(), obj.float()[:, 0]
    P = len(pos)
    stats = {}
    loss_obj_neg = F.binary_cross_entropy_with_logits(obj[P:], torch.zeros_like(obj[P:]))
    # Background prompts: every output's quality score should be 0.
    loss_iou_neg = iou_pred[P:].pow(2).mean()
    loss = args.w_score*(loss_iou_neg + loss_obj_neg)
    stats.update(iou_neg=iou_pred[P:].max(1).values.mean().item())
    if P:
        gt = boxes.to(device)[pos_idx]
        logits = F.interpolate(masks[:P].float(), (S, S), mode="bilinear", align_corners=False)
        prob = logits.sigmoid()
        ar = torch.arange(S, device=device, dtype=torch.float32)+.5
        tx = ((ar[None] >= gt[:, 0:1]) & (ar[None] < gt[:, 2:3])).float()[:, None]  # (P,1,S)
        ty = ((ar[None] >= gt[:, 1:2]) & (ar[None] < gt[:, 3:4])).float()[:, None]
        proj = dice(prob.amax(-2), tx) + dice(prob.amax(-1), ty)  # (P,3)
        best = proj.argmin(1)
        loss_mask = proj.gather(1, best[:, None]).mean()
        with torch.no_grad():
            mb, valid = mask_box(logits > 0)
            target = pair_iou(mb, gt[:, None].expand_as(mb))*valid
        loss_iou_pos = (iou_pred[:P] - target).pow(2).mean()
        loss_obj_pos = F.binary_cross_entropy_with_logits(obj[:P], torch.ones_like(obj[:P]))
        loss = loss + args.w_mask*loss_mask + args.w_score*(loss_iou_pos + loss_obj_pos)
        stats.update(mask=loss_mask.item(), box_iou=target.gather(1, best[:, None]).mean().item(),
                     iou_pos=iou_pred[:P].gather(1, best[:, None]).mean().item())
    return loss, stats


@torch.no_grad()
def encode(model, images):
    out = model.forward_image(images)
    _, vision, _, sizes = model._prepare_backbone_features(out)
    B = images.shape[0]
    maps = [feat.permute(1, 2, 0).reshape(B, -1, *size) for feat, size in zip(vision, sizes)]
    embedding = maps[-1] + model.no_mem_embed.permute(1, 2, 0).reshape(1, -1, 1, 1)
    return embedding, maps[:-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(r"D:\1A_liyue\code\CVPR_spilt_data_sampled_large"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, choices=(256, 512), default=512)
    parser.add_argument("--trainable", choices=tuple(PRESETS), default="heads_attn")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-grid", type=int, default=24, help="jittered negative grid per side")
    parser.add_argument("--max-neg", type=int, default=96)
    parser.add_argument("--max-pos", type=int, default=24, help="GT boxes sampled per frame")
    parser.add_argument("--pos-per-box", type=int, default=2)
    parser.add_argument("--w-mask", type=float, default=1.)
    parser.add_argument("--w-score", type=float, default=2.)
    parser.add_argument("--stride", type=int, default=2, help="train frame stride")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(ROOT / "checkpoints/sam2.1_hiera_tiny.pt"),
        hydra_overrides_extra=[f"++model.image_size={args.image_size}"], apply_postprocessing=False)
    model.eval()
    model.requires_grad_(False)
    prefixes = PRESETS[args.trainable]
    params = [p for n, p in model.named_parameters() if n.startswith(prefixes)]
    for p in params:
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in params)
    n_dec = sum(p.numel() for p in model.sam_mask_decoder.parameters())
    print(f"trainable {n_train/1e6:.3f}M params (mask decoder total {n_dec/1e6:.3f}M)", flush=True)
    model.sam_mask_decoder.train()

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warm = min(200, args.steps//10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s+1)/warm if s < warm else .5*(1+math.cos(math.pi*(s-warm)/max(1, args.steps-warm))))
    data = Frames(args.data/"train", args.image_size, stride=args.stride)
    loader = DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    (args.out/"args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(f"train frames {len(data)}", flush=True)
    log = (args.out/"train_log.jsonl").open("a")
    step, started = 0, time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    running = {}
    while step < args.steps:
        for images, boxes, _, _ in loader:
            images = images.to(model.device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embedding, maps = encode(model, images)
            total = 0.
            # Backward per frame (gradient accumulation) so only one decoder graph is alive.
            for i, b in enumerate(boxes):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, stats = frame_loss(model, embedding[i:i+1], [m[i:i+1] for m in maps], b, args)
                (loss/len(boxes)).backward()
                total += loss.item()/len(boxes)
                for k, v in stats.items():
                    running.setdefault(k, []).append(v)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            sched.step()
            step += 1
            running.setdefault("loss", []).append(total)
            if step % args.log_every == 0 or step == 1:
                row = {k: round(float(np.mean(v)), 4) for k, v in running.items()}
                row.update(step=step, lr=sched.get_last_lr()[0], sec=round(time.perf_counter()-started, 1),
                           peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row)+"\n"), log.flush()
                running = {}
            if step % args.save_every == 0 or step == args.steps:
                save(model, args, args.out/f"decoder_step{step}.pt")
            if step >= args.steps:
                break
    save(model, args, args.out/"decoder_last.pt")


def save(model, args, path):
    state = {"sam_mask_decoder": model.sam_mask_decoder.state_dict(),
             "image_size": args.image_size, "trainable": args.trainable}
    if any(p.startswith("sam_prompt_encoder") for p in PRESETS[args.trainable]):
        state["sam_prompt_encoder"] = model.sam_prompt_encoder.state_dict()
    torch.save(state, path)


if __name__ == "__main__":
    main()
