"""Train the box-regression head (box_head.py) on top of the frozen fine-tuned detection decoder.

Candidates are produced exactly as at inference (point prompt -> 3 multimask outputs -> mask box
from bilinearly upsampled logits > 0). Every output whose mask box overlaps its GT box
(IoU >= 0.1) is a training sample; the head regresses the GT box (GIoU + size-normalized L1).
Validation reports mean box IoU and the share of candidates reaching IoU >= 0.5, before/after.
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
from torch.utils.data import DataLoader
from torchvision.ops import generalized_box_iou_loss

from box_head import BoxHead
from finetune_decoder import Frames, collate, encode, mask_box, pair_iou
from run_baseline import ROOT, build_sam2_video_predictor
from run_discovery import load_detection_heads


def candidates(model, decoder, prompt, embedding, maps, boxes, per_box, max_boxes):
    """Positive-prompt candidates for one frame: low-res logits, tokens, mask boxes, GT boxes."""
    S, device = model.image_size, embedding.device
    b = boxes.to(device)
    if not len(b):
        return None
    b = b[torch.randperm(len(b), device=device)[:max_boxes]]
    sel = b.repeat_interleave(per_box, 0)
    pts = sel[:, :2] + torch.rand(len(sel), 2, device=device)*(sel[:, 2:] - sel[:, :2])
    labels = torch.ones((len(pts), 1), dtype=torch.int, device=device)
    with torch.no_grad():
        sparse, dense = prompt(points=(pts[:, None], labels), boxes=None, masks=None)
        masks, _, tokens, _ = decoder(image_embeddings=embedding, image_pe=prompt.get_dense_pe(),
                                      sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                      multimask_output=True, repeat_image=True, high_res_features=maps)
        logits = masks.flatten(0, 1).float()                       # (P*3, h, w)
        tokens = tokens.flatten(0, 1)
        gt = sel.repeat_interleave(3, 0)
        up = F.interpolate(logits[:, None], (S, S), mode="bilinear", align_corners=False)[:, 0] > 0
        mb, valid = mask_box(up)
        wh = mb[:, 2:] - mb[:, :2]
        valid &= (wh >= S//128).all(1) & (wh <= S//8).all(1)
        iou = pair_iou(mb, gt)
        keep = valid & (iou >= .1)
    if not keep.any():
        return None
    return logits[keep], tokens[keep], mb[keep], gt[keep], iou[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(r"D:\1A_liyue\code\CVPR_spilt_data_sampled_large"))
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--per-box", type=int, default=2)
    parser.add_argument("--max-boxes", type=int, default=32)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(ROOT / "checkpoints/sam2.1_hiera_tiny.pt"),
        hydra_overrides_extra=["++model.image_size=512"], apply_postprocessing=False)
    model.eval().requires_grad_(False)
    decoder, prompt = load_detection_heads(model, args.decoder)
    decoder.requires_grad_(False), prompt.requires_grad_(False)
    head = BoxHead().to(model.device)
    print(f"box head {sum(p.numel() for p in head.parameters())/1e6:.3f}M params", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s+1)/warm if s < warm else .5*(1+math.cos(math.pi*(s-warm)/max(1, args.steps-warm))))
    train = DataLoader(Frames(args.data/"train", 512, stride=2), batch_size=args.batch, shuffle=True,
                       num_workers=2, collate_fn=collate, drop_last=True, persistent_workers=True)
    val = Frames(args.data/"val", 512, stride=25, train=False)
    log = (args.out/"train_log.jsonl").open("a")
    step, started, running = 0, time.perf_counter(), []

    def run_head(images, boxes, train_mode):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            embedding, maps = encode(model, images)
            out = []
            for i, b in enumerate(boxes):
                c = candidates(model, decoder, prompt, embedding[i:i+1], [m[i:i+1] for m in maps], b,
                               args.per_box, args.max_boxes)
                if c is None:
                    continue
                logits, tokens, mb, gt, iou0 = c
                pred = head(maps[0][i:i+1], maps[1][i:i+1], logits, tokens, mb, 512)
                out.append((pred.float(), gt, iou0))
        return out

    def evaluate():
        head.eval()
        before, after = [], []
        with torch.no_grad():
            for k in range(0, len(val), 8):
                items = [val[j] for j in range(k, min(k+8, len(val)))]
                images, boxes, _, _ = collate(items)
                torch.manual_seed(k)
                for pred, gt, iou0 in run_head(images.to(model.device), boxes, False):
                    before.append(iou0.cpu()), after.append(pair_iou(pred, gt).cpu())
        head.train()
        b, a = torch.cat(before), torch.cat(after)
        return dict(val_n=len(b), val_iou_before=round(b.mean().item(), 4), val_iou_after=round(a.mean().item(), 4),
                    val_ge05_before=round((b >= .5).float().mean().item(), 4),
                    val_ge05_after=round((a >= .5).float().mean().item(), 4),
                    val_poor_fixed=round(((b < .5) & (a >= .5)).sum().item()/max(1, (b < .5).sum().item()), 4),
                    val_good_broken=round(((b >= .5) & (a < .5)).sum().item()/max(1, (b >= .5).sum().item()), 4))

    row = dict(step=0, **evaluate())
    print(json.dumps(row), flush=True), log.write(json.dumps(row)+"\n")
    while step < args.steps:
        for images, boxes, _, _ in train:
            out = run_head(images.to(model.device, non_blocking=True), boxes, True)
            if not out:
                continue
            pred = torch.cat([o[0] for o in out])
            gt = torch.cat([o[1] for o in out])
            size = (gt[:, 2:] - gt[:, :2]).clamp_min(1).repeat(1, 2)
            loss = generalized_box_iou_loss(pred, gt, reduction="mean") + (F.smooth_l1_loss(
                pred/size, gt/size, beta=.1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step(), sched.step()
            step += 1
            running.append(loss.item())
            if step % 100 == 0:
                row = dict(step=step, loss=round(float(np.mean(running)), 4), sec=round(time.perf_counter()-started),
                           peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                running = []
                if step % args.val_every == 0 or step == args.steps:
                    row.update(evaluate())
                    torch.save({"box_head": head.state_dict(), "decoder": str(args.decoder)},
                               args.out/f"box_head_step{step}.pt")
                print(json.dumps(row), flush=True), log.write(json.dumps(row)+"\n"), log.flush()
            if step >= args.steps:
                break
    torch.save({"box_head": head.state_dict(), "decoder": str(args.decoder)}, args.out/"box_head_last.pt")


if __name__ == "__main__":
    main()
