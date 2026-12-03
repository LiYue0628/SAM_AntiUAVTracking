"""Box-regression head that refines SAM candidate boxes for tiny targets.

SAM's mask logits come out at 1/4 input resolution (128 x 128 for a 512 input), i.e. about
5 original pixels per cell for ~12 px targets, so mask-derived boxes are often off by a few
pixels in either direction. The head reads RoI-aligned stride-4/stride-8 image features and the
candidate's own mask logits around the mask box, plus the candidate's mask token, and predicts
(dx/w, dy/h, log(w'/w), log(h'/h)) relative to the mask box. Everything else stays frozen.
"""

import torch
import torch.nn as nn
from torchvision.ops import roi_align

ROI = 7
EXPAND = 2.       # RoI = mask box scaled by this factor around its center
MIN_SIDE = 8.     # minimum RoI side in input pixels


class BoxHead(nn.Module):
    def __init__(self, c0=32, c1=64, token_dim=256, hidden=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c0 + c1 + 1, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.mlp = nn.Sequential(
            nn.Linear(64*ROI*ROI + token_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 4))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)  # starts as the identity (mask box)

    def forward(self, feat0, feat1, logits, tokens, boxes, image_size):
        """feat0 (1,C0,S/4,S/4), feat1 (1,C1,S/8,S/8), logits (N,h,w) low-res mask logits,
        tokens (N,D), boxes (N,4) xyxy mask boxes in input pixels. Returns refined xyxy boxes."""
        cxcy = (boxes[:, :2] + boxes[:, 2:])/2
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1.)
        side = (wh*EXPAND).clamp_min(MIN_SIDE)
        rois = torch.cat((cxcy - side/2, cxcy + side/2), 1).float()
        idx = torch.zeros(len(rois), 1, device=rois.device)
        r = torch.cat((idx, rois), 1)
        a = roi_align(feat0.float(), r, ROI, spatial_scale=feat0.shape[-1]/image_size, aligned=True)
        b = roi_align(feat1.float(), r, ROI, spatial_scale=feat1.shape[-1]/image_size, aligned=True)
        # each candidate's own logits: batch index = candidate index
        own = torch.cat((torch.arange(len(rois), device=rois.device, dtype=torch.float32)[:, None], rois), 1)
        m = roi_align(logits[:, None].float(), own, ROI, spatial_scale=logits.shape[-1]/image_size,
                      aligned=True)
        x = self.conv(torch.cat((a, b, m.tanh()), 1)).flatten(1)
        d = self.mlp(torch.cat((x, tokens.float()), 1))
        d = torch.cat((d[:, :2].clamp(-1, 1), d[:, 2:].clamp(-1, 1)), 1)
        c = cxcy + d[:, :2]*wh
        s = wh*d[:, 2:].exp()
        return torch.cat((c - s/2, c + s/2), 1)


def load_box_head(path, device):
    state = torch.load(path, map_location=device)
    head = BoxHead().to(device).eval()
    head.load_state_dict(state["box_head"])
    return head
