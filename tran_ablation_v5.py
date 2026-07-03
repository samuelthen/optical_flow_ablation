#!/usr/bin/env python3
"""
train_ablation.py  —  Ablation Study for QuantaMonoNet
=======================================================

FIVE CONDITIONS — sufficient to prove unconstrained DCN is best for SPAD
burst photography at ultra-low photon counts (3.25 PPP, B=7):

  A) No alignment        --align_mode no_align
       11-frame raw PUS values concatenated and projected. No displacement
       field. Establishes the temporal-pooling floor — proves DCN adds
       value beyond naive aggregation.
       Uses same raw_expand(raw_pus) value path as B/C/D/E so the only
       variable between conditions is alignment strategy.

  B) RAFT warp           --align_mode raft_warp
       Pretrained RAFT on GT color RGB at full H×W resolution warps raw
       SPAD pixel values at H/2×W/2 (flow downsampled ×0.5).
       Strongest clean-image RAFT warp baseline — better flow than any
       learned estimator could achieve at this PPP.
       If B < A: warping is harmful regardless of flow quality, ruling out
       "just use a better flow estimator."

  C) RAFT-guided DCN     --align_mode raft_dcn
       SOTA (BSRT/Burstormer paradigm): RAFT flow used as offset prior
       for DCN, learned residual corrections on top. Strongest possible
       flow-guided DCN — exactly what a reviewer would suggest as SOTA.
       If C < D: even the best flow prior hurts at this PPP, proving
       any brightness-constancy constraint is counterproductive.

  D) Unconstrained DCN   --align_mode dcn_raw  [full method]
       FPM-guided DCN, offset path from FPM features, value path from raw
       SPAD frames. No flow supervision or prior. Wins because it learns
       a relaxed photon-routing operator free of brightness-constancy.

  E) DCN + Offset-Fidelity Loss  --align_mode dcn_offset_loss
       Same architecture as D at inference (no RAFT dependency).
       During training, RAFT flow from clean GT RGB is used as an auxiliary
       offset-fidelity loss (Chan et al. AAAI 2021, Eq. 4–5): offsets that
       deviate from optical flow by > t pixels are penalised with weight λ.
       This soft constraint stabilises offset learning without enforcing
       brightness-constancy as a hard prior.
       Key comparison: E vs D isolates whether training-time flow guidance
       helps or hurts at 3.25 PPP once the hard warp constraint is removed.
       Expected: D ≈ E or D > E (any flow bias costs; condition C tests the
       hard prior version and should already show this).

HYPOTHESIS
==========
  At 3.25 PPP the flow SNR (Eq. 9) falls below 1 in low-contrast regions.
  Even clean-image RAFT warps move high-variance Binomial samples without
  reducing their variance. Even using flow as a soft DCN prior biases
  offsets toward brightness-constancy correspondences that are noise-
  dominated at this photon regime.

  Expected ranking: D ≥ E > A > C > B  (or D > E > C > A > B)
  (D ≥ E closes the loop: even the soft training-time prior from E hurts
   slightly vs. completely unconstrained D, confirming the thesis.)

  Key falsifiable results:
    B < A  →  hard pixel-space warping is harmful regardless of flow quality
    C < D  →  soft flow prior (SOTA) also hurts — the constraint is the
               problem, not the implementation
    D > A  →  unconstrained photon routing adds value beyond naive pooling
    D ≥ E  →  even training-time flow regularisation is net-negative at
               3.25 PPP; brightness-constancy is harmful in any form

ALL CONDITIONS share identical:
  - PixelUnshuffle(2) stem: full H×W → 4-ch H/2×W/2 before FPM
  - raw_expand(raw_pus) value path (4-ch PUS → c1)
  - NAFNet encoder-decoder backbone operating at H/2×W/2
  - ReferenceEnrichmentGate
  - Loss, optimizer, scheduler, augmentation

CONSTANT SETTINGS
=================
  --epochs 100 --steps_per_epoch 2000 --batch 4 --lr 2e-4
  --base_c 32 --n_blocks 2 --n_fpm 2 --crop 256 --img_size 768
  --workers 4 --eval_frac 0.1 --seed 42
"""

import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
cv2.setNumThreads(0)   # prevent OpenCV thread pool contention with DataLoader workers
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import deform_conv2d as tv_deform_conv2d
import sys
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

_TQDM_DISABLE = not sys.stderr.isatty()

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SEQ_LEN  = 11
HALF_WIN = SEQ_LEN // 2
PPP      = 3.25
BINS     = 7

RUN_LABELS = {
    "no_align"        : "A_no_align",
    "raft_warp"       : "B_raft_warp",
    "raft_dcn"        : "C_raft_dcn",
    "dcn_raw"         : "D_dcn_raw",
    "dcn_offset_loss" : "E_dcn_offset_loss",   # NEW — Condition E
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SPAD FORWARD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def simulate_mono(seq_rgb: np.ndarray, ppp: float, bins: int,
                  center_idx: int) -> dict:
    T, H, W, _ = seq_rgb.shape
    x_lin    = np.power(np.clip(seq_rgb, 0.0, 1.0), 2.2)
    lum      = x_lin.sum(axis=-1)
    mean_lum = np.maximum(lum.mean(), 1e-8)
    alpha    = ppp / mean_lum
    scaled   = x_lin * alpha

    spad_mono = []
    for t in range(T):
        lam = scaled[t].sum(axis=-1)
        p   = np.clip(1.0 - np.exp(-lam / float(bins)), 0.0, 1.0)
        spad_mono.append(
            np.random.binomial(n=bins, p=p).astype(np.float32) / bins)

    target_scaled = scaled[center_idx].sum(axis=-1).astype(np.float32)
    pct99         = float(np.percentile(target_scaled, 99)) + 1e-8
    target_01     = np.clip(target_scaled / pct99, 0.0, 1.0).astype(np.float32)

    return {
        "spad_mono_seq": np.stack(spad_mono, axis=0),
        "target_scaled": target_scaled,
        "target_01"    : target_01,
        "gain_center"  : float(alpha),
        "pct99"        : pct99,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DATASET
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    scene_key  : str
    frame_paths: List[str]
    center_idx : int


def _read_rgb(path: str, size: tuple) -> np.ndarray:
    from PIL import Image
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        raise FileNotFoundError(path) from e
    w, h = img.size
    if h != w:
        sq   = min(h, w)
        left = (w - sq) // 2
        top  = (h - sq) // 2
        img  = img.crop((left, top, left + sq, top + sq))
    tw, th = size
    if img.size != (tw, th):
        img = img.resize((tw, th), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def _augment(seq: np.ndarray, crop: int, rng: random.Random,
             rotate: bool, flip: bool, tflip: bool) -> np.ndarray:
    T, H, W, _ = seq.shape
    if 0 < crop < min(H, W):
        y0  = rng.randint(0, H - crop)
        x0  = rng.randint(0, W - crop)
        seq = seq[:, y0:y0+crop, x0:x0+crop, :]
    if rotate and rng.random() < 0.5:
        seq = np.rot90(seq, k=rng.randint(1, 3), axes=(1, 2)).copy()
    if flip:
        if rng.random() < 0.5: seq = seq[:, :, ::-1, :].copy()
        if rng.random() < 0.5: seq = seq[:, ::-1, :, :].copy()
    if tflip and rng.random() < 0.5:
        seq = seq[::-1].copy()
    return seq


def _worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def _scenes_with_min_pngs(root_dir, min_n):
    found = []
    for d, _, files in os.walk(root_dir):
        if sum(1 for f in files if f.lower().endswith(".png")) >= min_n:
            found.append(d)
    return sorted(found)


def _sorted_pngs(d):
    return sorted(
        os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".png"))


def build_train_eval_samples(root_dir, eval_frac=0.1, seed=42,
                              min_frames=SEQ_LEN):
    dirs = _scenes_with_min_pngs(root_dir, min_frames)
    if not dirs:
        raise RuntimeError(f"No scenes with >= {min_frames} PNGs under {root_dir}")
    rng  = random.Random(seed)
    dirs = dirs[:]
    rng.shuffle(dirs)
    if len(dirs) == 1:
        train_dirs, eval_dirs = dirs, []
    else:
        n_eval     = max(1, min(int(round(len(dirs) * eval_frac)), len(dirs)-1))
        eval_dirs  = dirs[:n_eval]
        train_dirs = dirs[n_eval:]
    train_samples = [
        Sample(os.path.relpath(d, root_dir), _sorted_pngs(d), HALF_WIN)
        for d in train_dirs]
    eval_samples = [
        Sample(os.path.relpath(d, root_dir),
               _sorted_pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
        for d in eval_dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)]
    print(f"[split] train_scenes={len(train_dirs)}  eval_scenes={len(eval_dirs)}  "
          f"train_samples={len(train_samples)}  eval_samples={len(eval_samples)}")
    return train_samples, eval_samples


def build_test_samples(test_root):
    dirs = _scenes_with_min_pngs(test_root, SEQ_LEN)
    if not dirs:
        raise RuntimeError(f"No scenes under {test_root}")
    samples = [
        Sample(os.path.relpath(d, test_root),
               _sorted_pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
        for d in dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)]
    print(f"[test] {len(dirs)} scenes → {len(samples)} samples")
    return samples


class QuantaMonoDataset(Dataset):
    """
    Returns:
      spad_mono_seq : (T, H, W)      — 3-bit SPAD frames, full resolution
      clean_rgb_seq : (T, 3, H, W)   — gamma-space RGB [0,1] for RAFT flow
      target_scaled : (H, W)         — GT linear luma, raw scale
      target_01     : (H, W)         — GT linear luma, normalised [0,1]
      gain_center   : scalar
      pct99         : scalar
    """
    def __init__(self, samples, image_size=768, ppp=PPP, bins=BINS,
                 augment=False, crop_size=256, seed=42,
                 random_pick=False, samples_per_scene=1):
        self.samples           = samples
        self.image_size        = image_size
        self.ppp               = ppp
        self.bins              = bins
        self.augment           = augment
        self.crop_size         = crop_size
        self.random_pick       = random_pick
        self.samples_per_scene = max(1, int(samples_per_scene))
        self.rng               = random.Random(seed)

    def __len__(self):
        return len(self.samples) * self.samples_per_scene \
               if self.random_pick else len(self.samples)

    def _select_paths(self, frame_paths):
        if self.random_pick and len(frame_paths) >= SEQ_LEN:
            pick = sorted(self.rng.sample(range(len(frame_paths)), SEQ_LEN))
            return [frame_paths[i] for i in pick], HALF_WIN
        return frame_paths[:SEQ_LEN], HALF_WIN

    def _load_seq_with_fallback(self, frame_paths, size):
        frames, fallback_count = [], 0
        h, w = size[1], size[0]
        for p in frame_paths:
            try:
                fr = _read_rgb(p, size)
            except Exception:
                fallback_count += 1
                fr = frames[-1].copy() if frames \
                     else np.zeros((h, w, 3), dtype=np.float32)
            frames.append(fr)
        return np.stack(frames, axis=0), fallback_count

    def __getitem__(self, idx):
        seq, s = None, None
        for _ in range(20):
            s = self.samples[idx % len(self.samples)] \
                if self.random_pick else self.samples[idx]
            frame_paths, _ = self._select_paths(s.frame_paths)
            sz             = (self.image_size, self.image_size)
            seq_try, n_fb  = self._load_seq_with_fallback(frame_paths, sz)
            if not self.random_pick or n_fb <= 2:
                seq = seq_try
                break
            idx = self.rng.randint(0, len(self.samples)-1)

        if seq is None:
            raise RuntimeError("Failed to build sample after max retries")

        if self.augment:
            seq = _augment(seq, self.crop_size, self.rng, True, True, True)

        sim = simulate_mono(seq, self.ppp, self.bins, HALF_WIN)

        # Full RGB sequence for RAFT — gamma-space PNG values so distribution
        # matches RAFT's training data. Shape: (T, 3, H, W) float32 [0,1].
        clean_rgb = seq.transpose(0, 3, 1, 2).astype(np.float32)

        return {
            "spad_mono_seq" : torch.from_numpy(sim["spad_mono_seq"]),
            "clean_rgb_seq" : torch.from_numpy(clean_rgb),
            "target_scaled" : torch.from_numpy(sim["target_scaled"]),
            "target_01"     : torch.from_numpy(sim["target_01"]),
            "gain_center"   : torch.tensor(sim["gain_center"], dtype=torch.float32),
            "pct99"         : torch.tensor(sim["pct99"],       dtype=torch.float32),
            "scene"         : s.scene_key,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  NAFNet BLOCKS
# ─────────────────────────────────────────────────────────────────────────────
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c, dw_expand=2, ffn_expand=2):
        super().__init__()
        dw_c, ffn_c = c * dw_expand, c * ffn_expand
        self.norm1   = nn.LayerNorm(c)
        self.conv1   = nn.Conv2d(c, dw_c, 1)
        self.dw_conv = nn.Conv2d(dw_c, dw_c, 3, padding=1, groups=dw_c)
        self.sg      = SimpleGate()
        self.sca     = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(dw_c//2, dw_c//2, 1))
        self.conv2   = nn.Conv2d(dw_c//2, c, 1)
        self.beta    = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.norm2   = nn.LayerNorm(c)
        self.conv3   = nn.Conv2d(c, ffn_c, 1)
        self.sg2     = SimpleGate()
        self.conv4   = nn.Conv2d(ffn_c//2, c, 1)
        self.gamma   = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x   = self.norm1(inp.permute(0,2,3,1)).permute(0,3,1,2)
        x   = self.sg(self.dw_conv(self.conv1(x)))
        x   = x * self.sca(x)
        inp = inp + self.conv2(x) * self.beta
        x   = self.norm2(inp.permute(0,2,3,1)).permute(0,3,1,2)
        inp = inp + self.conv4(self.sg2(self.conv3(x))) * self.gamma
        return inp


class DownBlock(nn.Module):
    def __init__(self, c_in, c_out, n_blocks):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(c_in) for _ in range(n_blocks)])
        self.down   = nn.Sequential(nn.PixelUnshuffle(2),
                                    nn.Conv2d(c_in*4, c_out, 3, padding=1))

    def forward(self, x):
        x = self.blocks(x)
        return self.down(x), x


class UpBlockAdd(nn.Module):
    def __init__(self, c_in, c_skip, c_out, n_blocks):
        assert c_in == 2*c_out and c_skip == c_out
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(c_in, c_in*2, 1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(c_out) for _ in range(n_blocks)])

    def forward(self, x, skip):
        return self.blocks(self.up(x) + skip)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  REFERENCE ENRICHMENT GATE
# ─────────────────────────────────────────────────────────────────────────────
class ReferenceEnrichmentGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, padding=1, groups=2*c),
            nn.Conv2d(2*c, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, fused, centre):
        w = torch.sigmoid(self.gate(torch.cat([fused, centre], dim=1)))
        return w * fused + (1.0 - w) * centre


# ─────────────────────────────────────────────────────────────────────────────
# 5.  RAFT HELPERS  (shared by conditions B, C, and E)
# ─────────────────────────────────────────────────────────────────────────────

def _load_raft():
    """Load pretrained RAFT large, frozen. Shared by RAFT conditions."""
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    weights = Raft_Large_Weights.DEFAULT
    model   = raft_large(weights=weights)
    for p in model.parameters():
        p.requires_grad_(False)
    model._raft_transforms = weights.transforms()
    return model


def _raft_flows(raft_model, clean_rgb: torch.Tensor,
                center: int) -> torch.Tensor:
    """
    Shared RAFT inference for RAFTWarpFusion, RAFTDCNFusion, and
    FJDDCNOffsetLossFusion (training-time offset loss only for the latter).

    Uses full-resolution color RGB frames (not grayscale, not half-res):
      - Color gives more discriminative structure at edges and
        low-luminance regions than grayscale — stronger flow baseline.
      - torchvision transforms normalize [0,1] → [-1,1] internally.
      - Direction: raft_model(ctr, nbr) → flow FROM ctr TO nbr,
        correct for backward warping with grid_sample.

    clean_rgb : (B, T, 3, H, W) gamma-corrected RGB [0,1]
    Returns   : (B, T-1, 2, H, W) — (dy, dx) at full H×W resolution
    """
    B, T, _, H, W = clean_rgb.shape
    transforms = raft_model._raft_transforms

    ctr_01  = clean_rgb[:, center]                        # (B, 3, H, W)
    ctr_in, _ = transforms(ctr_01, ctr_01)
    ctr_in  = ctr_in.to(clean_rgb.device)

    flows = []
    with torch.no_grad():
        for t in range(T):
            if t == center:
                continue
            nbr_01 = clean_rgb[:, t]
            _, nbr_in = transforms(ctr_01, nbr_01)
            nbr_in = nbr_in.to(clean_rgb.device)
            # raft_model(ctr, nbr) → flow from ctr→nbr (backward warp convention)
            flow_preds = raft_model(ctr_in, nbr_in)
            flow = flow_preds[-1]                          # (B, 2, H, W): (dx, dy)
            # Reorder to (dy, dx) for grid_sample
            flows.append(torch.stack([flow[:, 1], flow[:, 0]], dim=1))

    return torch.stack(flows, dim=1)   # (B, T-1, 2, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FUSION MODULES
# ─────────────────────────────────────────────────────────────────────────────

class DCNv2Pack(nn.Module):
    """
    Modulated deformable conv using torchvision.ops.deform_conv2d.
    Matches BasicSR DCNv2Pack: offset (B,2*dg*K,H,W), mask (B,dg*K,H,W).
    """
    def __init__(self, in_c, out_c, kernel_size=3, padding=1,
                 deformable_groups=8):
        super().__init__()
        self.padding           = padding
        self.deformable_groups = deformable_groups
        self.weight = nn.Parameter(
            torch.zeros(out_c, in_c, kernel_size, kernel_size))
        self.bias   = nn.Parameter(torch.zeros(out_c))
        nn.init.kaiming_uniform_(self.weight, a=0.1)

    def forward(self, x, offset, mask):
        return tv_deform_conv2d(
            x, offset, self.weight, self.bias,
            padding=(self.padding, self.padding),
            mask=torch.sigmoid(mask),
        )


class NaiveConcatFusion(nn.Module):
    """
    Condition A — No alignment.

    Uses raw_expand(raw_pus) value path — same as B/C/D/E — so the only
    variable between A and B/C/D/E is the alignment strategy, not the
    feature representation. Without this, A vs B/C/D/E conflates alignment
    benefit with value-path benefit.
    """
    def __init__(self, T, c1):
        super().__init__()
        # Value path: same raw_expand as B/C/D/E for a fair comparison
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.proj       = nn.Conv2d(T * c1, c1, 1)

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        fused      = self.proj(torch.cat(value_list, dim=1))
        return fused, value_list


class RAFTWarpFusion(nn.Module):
    """
    Condition B — Clean-image RAFT warp baseline.

    RAFT (frozen) estimates flow from GT color RGB at full H×W.
    Flow is downsampled ×0.5 to H/2×W/2 and used to warp raw 4-ch PUS frames.
    Only raw_expand and pbff are trained.

    Note: feat_list is received but intentionally unused — this condition
    is a pure warp, FPM provides no useful gradient here. The FPM computation
    in the model stem is shared infrastructure; its parameters are still
    updated via the raft_dcn and dcn_raw conditions when those are run.
    """
    def __init__(self, T=SEQ_LEN, c1=32):
        super().__init__()
        self.T          = T
        self.center     = T // 2
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self._raft      = _load_raft()

    def train(self, mode=True):
        super().train(mode)
        self._raft.eval()
        return self

    def forward(self, feat_list, raw_pus_list, clean_rgb=None):
        B, _, Hh, Wh = raw_pus_list[0].shape
        H, W = Hh * 2, Wh * 2

        # Flow at full resolution, downsampled ×0.5 for PUS scale warp
        flows_full = _raft_flows(self._raft, clean_rgb, self.center)
        flows = F.interpolate(
            flows_full.view(B * (self.T - 1), 2, H, W),
            size=(Hh, Wh), mode="bilinear", align_corners=False,
        ).view(B, self.T - 1, 2, Hh, Wh) * 0.5  # scale magnitudes ×0.5

        gy, gx = torch.meshgrid(
            torch.arange(Hh, device=raw_pus_list[0].device,
                         dtype=raw_pus_list[0].dtype),
            torch.arange(Wh, device=raw_pus_list[0].device,
                         dtype=raw_pus_list[0].dtype),
            indexing="ij",
        )

        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned.append(self.raw_expand(raw_pus_list[t]))
            else:
                flow = flows[:, nbr_idx]
                ny   = (gy + flow[:, 0]) / (Hh - 1) * 2 - 1
                nx   = (gx + flow[:, 1]) / (Wh - 1) * 2 - 1
                warped = F.grid_sample(
                    raw_pus_list[t], torch.stack([nx, ny], dim=-1),
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                )
                aligned.append(self.raw_expand(warped))
                nbr_idx += 1

        fused = self.pbff(torch.cat(aligned, dim=1))
        return fused, aligned


class RAFTDCNFusion(nn.Module):
    """
    Condition C — RAFT-guided DCN (SOTA baseline, BSRT/Burstormer paradigm).

    RAFT flow from noiseless GT color RGB is used as the DCN offset prior.
    Learned residual corrections on top via DCNv2Pack.

    At training start: offset path is initialised with RAFT flow as prior,
    DCN sampling weights are kaiming-initialised. This is NOT a pure warp —
    it is a RAFT-biased deformable convolution with learned 3×3 weights.
    The residual offset is zero-initialised so it starts at zero correction,
    gradually learning to refine from the RAFT prior.

    If C < D: proves that even the best possible flow prior as a soft
    constraint hurts at 3.25 PPP — the brightness-constancy bias is the
    problem regardless of implementation quality.
    """
    def __init__(self, T=SEQ_LEN, c1=32, deformable_groups=8):
        super().__init__()
        self.T      = T
        self.c1     = c1
        self.center = T // 2
        self._raft  = _load_raft()

        K  = 3 * 3
        dg = deformable_groups

        self.offset_conv1 = nn.Conv2d(c1 * 2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg * K * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, kernel_size=3, padding=1,
                                    deformable_groups=deformable_groups)
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    def train(self, mode=True):
        super().train(mode)
        self._raft.eval()
        return self

    def _offset_mask_with_prior(self, nbr_feat, ctr_feat,
                                 flow_prior) -> Tuple[torch.Tensor, torch.Tensor]:
        K, dg  = 9, self.dcn.deformable_groups
        B, _, H, W = nbr_feat.shape
        x   = self.lrelu(self.offset_conv1(
                  torch.cat([nbr_feat, ctr_feat], dim=1)))
        out = self.offset_conv2(x)
        res_offset = out[:, :2 * dg * K]
        mask       = out[:, 2 * dg * K:]

        # Tile RAFT prior across dg*K offset pairs.
        # torchvision layout: [dy_0, dx_0, dy_1, dx_1, ...]
        dy = flow_prior[:, 0:1].expand(B, dg * K, H, W)
        dx = flow_prior[:, 1:2].expand(B, dg * K, H, W)
        prior_tiled = torch.stack([dy, dx], dim=2).reshape(B, 2 * dg * K, H, W)

        return prior_tiled + res_offset, mask

    def forward(self, feat_list, raw_pus_list, clean_rgb=None):
        B, _, Hh, Wh = feat_list[0].shape
        H, W = Hh * 2, Wh * 2

        flows_full = _raft_flows(self._raft, clean_rgb, self.center)
        flows = F.interpolate(
            flows_full.view(B * (self.T - 1), 2, H, W),
            size=(Hh, Wh), mode="bilinear", align_corners=False,
        ).view(B, self.T - 1, 2, Hh, Wh) * 0.5

        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]

        aligned_list, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned_list.append(ctr_value)
                continue
            offset, mask = self._offset_mask_with_prior(
                feat_list[t], ctr_feat, flows[:, nbr_idx])
            aligned_list.append(self.dcn(value_list[t], offset, mask))
            nbr_idx += 1

        fused = ctr_value + self.pbff(
            torch.cat(aligned_list, dim=1) * self.beta)
        return fused, value_list


class FJDDCNFusion(nn.Module):
    """
    Condition D — Unconstrained FPM-Guided DCN (full method).

    Offset path: pairwise cat(nbr_feat, ctr_feat) → offset + mask.
    Value path:  raw 4-ch PUS frames, preserving linear Binomial statistics.
    No flow prior or supervision — offsets are completely unconstrained,
    allowing the model to learn a relaxed photon-routing operator.
    """
    def __init__(self, T=SEQ_LEN, c1=32, deformable_groups=8):
        super().__init__()
        self.T      = T
        self.c1     = c1
        self.center = T // 2

        K  = 3 * 3
        dg = deformable_groups

        self.offset_conv1 = nn.Conv2d(c1 * 2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg * K * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn = DCNv2Pack(c1, c1, kernel_size=3, padding=1,
                             deformable_groups=deformable_groups)
        self.pbff = nn.Conv2d(T * c1, c1, 1)
        self.beta = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    def _offset_mask(self, nbr_feat, ctr_feat):
        K, dg = 9, self.dcn.deformable_groups
        x   = self.lrelu(self.offset_conv1(
                  torch.cat([nbr_feat, ctr_feat], dim=1)))
        out = self.offset_conv2(x)
        return out[:, :2*dg*K], out[:, 2*dg*K:]

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]

        aligned_list = []
        for t in range(self.T):
            if t == self.center:
                aligned_list.append(ctr_value)
                continue
            offset, mask = self._offset_mask(feat_list[t], ctr_feat)
            aligned_list.append(self.dcn(value_list[t], offset, mask))

        fused = ctr_value + self.pbff(
            torch.cat(aligned_list, dim=1) * self.beta)
        return fused, value_list


class FJDDCNOffsetLossFusion(nn.Module):
    """
    Condition E — FPM-Guided DCN with Offset-Fidelity Loss (Chan et al. AAAI 2021).

    ARCHITECTURE  (identical to Condition D at inference):
      Offset path: pairwise cat(nbr_feat, ctr_feat) → offset + mask.
      Value path:  raw 4-ch PUS frames, preserving linear Binomial statistics.
      No RAFT dependency at inference — the frozen RAFT model is only
      instantiated and called during training to provide the flow prior for
      the auxiliary offset-fidelity loss.

    OFFSET-FIDELITY LOSS (Chan et al. AAAI 2021, Eq. 4–5):
      For each neighbour frame n, penalise offsets that deviate from the
      corresponding RAFT flow by more than t pixels:

        L_n = Σ_i Σ_j  H(|Δp_n,ij − f_ij| − t) · |Δp_n,ij − f_ij|

      where H is the Heaviside step function (1 when argument ≥ 0, else 0),
      f is the optical flow at half-resolution, Δp is the learned DCN offset
      tiled across all dg×K offset pairs, and t is the tolerance threshold.

      Total auxiliary loss:
        L_offset = λ · (1/(T−1)) · Σ_n L_n

      The λ and t hyperparameters are exposed via --offset_loss_lambda and
      --offset_loss_t (defaults: λ=1.0, t=10.0 per Chan et al.).

    WHY THIS IS INTERESTING:
      Condition C uses RAFT flow as a hard offset prior baked into the DCN
      forward pass at every step. Condition E instead uses it purely as a
      training-time regulariser — the learned offsets are free at inference
      and only receive a soft nudge during optimisation. If E < D, it confirms
      that brightness-constancy is harmful in *any* form, even as a weak
      training signal, strengthening the thesis. If E > D, it confirms that
      unconstrained DCN suffers from offset instability at 3.25 PPP and the
      training-time regulariser is beneficial — matching Chan et al.'s findings
      for EDVR-L in the high-light regime.
    """

    def __init__(self, T=SEQ_LEN, c1=32, deformable_groups=8,
                 offset_loss_t: float = 10.0, offset_loss_lambda: float = 1.0):
        super().__init__()
        self.T                  = T
        self.c1                 = c1
        self.center             = T // 2
        self.offset_loss_t      = offset_loss_t
        self.offset_loss_lambda = offset_loss_lambda

        K  = 3 * 3
        dg = deformable_groups

        # ── Offset / mask prediction (same as FJDDCNFusion) ──────────────────
        self.offset_conv1 = nn.Conv2d(c1 * 2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg * K * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        # ── Value path and aggregation (same as FJDDCNFusion) ────────────────
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn = DCNv2Pack(c1, c1, kernel_size=3, padding=1,
                             deformable_groups=deformable_groups)
        self.pbff = nn.Conv2d(T * c1, c1, 1)
        self.beta = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

        # ── Frozen RAFT — only used at training time for the offset loss ──────
        self._raft = _load_raft()

    # Keep RAFT frozen even if someone calls model.train()
    def train(self, mode=True):
        super().train(mode)
        self._raft.eval()
        return self

    def _offset_mask(self, nbr_feat: torch.Tensor,
                     ctr_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        K, dg = 9, self.dcn.deformable_groups
        x   = self.lrelu(self.offset_conv1(
                  torch.cat([nbr_feat, ctr_feat], dim=1)))
        out = self.offset_conv2(x)
        return out[:, :2 * dg * K], out[:, 2 * dg * K:]

    def _compute_offset_fidelity_loss(
            self,
            offsets_list: List[torch.Tensor],
            flows: torch.Tensor,
    ) -> torch.Tensor:
        """
        Chan et al. AAAI 2021 offset-fidelity loss.

        offsets_list : list of (B, 2*dg*K, Hh, Wh) — one per neighbour frame,
                       ordered by temporal position (skipping center).
        flows        : (B, T-1, 2, Hh, Wh) — RAFT flows at half-resolution,
                       ordered to match offsets_list.

        Returns scalar loss tensor.
        """
        dg = self.dcn.deformable_groups
        total = flows.new_zeros(1)

        for nbr_idx, offset in enumerate(offsets_list):
            B, two_dg_K, Hh, Wh = offset.shape
            dg_K = two_dg_K // 2          # = dg * K  (e.g. 8*9=72)

            flow = flows[:, nbr_idx]       # (B, 2, Hh, Wh): [dy, dx]

            # Tile flow to match every (dy_k, dx_k) offset pair
            dy = flow[:, 0:1].expand(B, dg_K, Hh, Wh)
            dx = flow[:, 1:2].expand(B, dg_K, Hh, Wh)
            # Interleave: [dy_0, dx_0, dy_1, dx_1, ...] → (B, 2*dg_K, Hh, Wh)
            flow_tiled = torch.stack([dy, dx], dim=2).reshape(B, two_dg_K, Hh, Wh)

            diff      = torch.abs(offset - flow_tiled)           # (B,2*dg_K,Hh,Wh)
            # Heaviside H(diff - t): 1 where deviation exceeds threshold t
            heaviside = (diff > self.offset_loss_t).detach().float()
            total     = total + (heaviside * diff).mean()

        n_nbr = max(len(offsets_list), 1)
        return self.offset_loss_lambda * total / n_nbr

    def forward(
            self,
            feat_list: List[torch.Tensor],
            raw_pus_list: List[torch.Tensor],
            clean_rgb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        """
        Returns
        -------
        fused      : (B, c1, Hh, Wh)
        value_list : list of T tensors  (B, c1, Hh, Wh)
        aux_loss   : scalar tensor during training (offset-fidelity loss),
                     None during eval or when clean_rgb is not provided.
        """
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]

        # ── Compute RAFT flows for the offset loss (training only) ────────────
        flows = None
        if self.training and clean_rgb is not None:
            B, _, Hh, Wh = feat_list[0].shape
            H, W = Hh * 2, Wh * 2
            flows_full = _raft_flows(self._raft, clean_rgb, self.center)
            flows = F.interpolate(
                flows_full.view(B * (self.T - 1), 2, H, W),
                size=(Hh, Wh), mode="bilinear", align_corners=False,
            ).view(B, self.T - 1, 2, Hh, Wh) * 0.5  # scale magnitudes to Hh×Wh

        # ── DCN alignment (identical to FJDDCNFusion.forward) ─────────────────
        offsets_list: List[torch.Tensor] = []
        aligned_list: List[torch.Tensor] = []

        for t in range(self.T):
            if t == self.center:
                aligned_list.append(ctr_value)
                continue
            offset, mask = self._offset_mask(feat_list[t], ctr_feat)
            offsets_list.append(offset)
            aligned_list.append(self.dcn(value_list[t], offset, mask))

        fused = ctr_value + self.pbff(
            torch.cat(aligned_list, dim=1) * self.beta)

        # ── Offset-fidelity auxiliary loss (training only) ────────────────────
        aux_loss: Optional[torch.Tensor] = None
        if self.training and flows is not None and offsets_list:
            aux_loss = self._compute_offset_fidelity_loss(offsets_list, flows)

        return fused, value_list, aux_loss


# ─────────────────────────────────────────────────────────────────────────────
# 7.  FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):

    VALID_MODES = ("no_align", "raft_warp", "raft_dcn", "dcn_raw",
                   "dcn_offset_loss")   # ← Condition E added

    def __init__(self, T=SEQ_LEN, base_c=32, n_blocks=2, n_fpm=2,
                 align_mode="dcn_raw",
                 offset_loss_t: float = 10.0,
                 offset_loss_lambda: float = 1.0):
        super().__init__()
        assert align_mode in self.VALID_MODES, f"Unknown align_mode: {align_mode}"

        self.T          = T
        self.center     = T // 2
        self.align_mode = align_mode

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8

        self.pus       = nn.PixelUnshuffle(2)
        self.stem_conv = nn.Conv2d(4, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        if align_mode == "no_align":
            self.fusion_block = NaiveConcatFusion(T, c1)
        elif align_mode == "raft_warp":
            self.fusion_block = RAFTWarpFusion(T, c1)
        elif align_mode == "raft_dcn":
            self.fusion_block = RAFTDCNFusion(T, c1)
        elif align_mode == "dcn_raw":
            self.fusion_block = FJDDCNFusion(T, c1)
        elif align_mode == "dcn_offset_loss":                # ← Condition E
            self.fusion_block = FJDDCNOffsetLossFusion(
                T, c1,
                offset_loss_t=offset_loss_t,
                offset_loss_lambda=offset_loss_lambda,
            )

        self.reg = ReferenceEnrichmentGate(c1)

        self.down1 = DownBlock(c1, c2, n_blocks)
        self.down2 = DownBlock(c2, c3, n_blocks)
        self.down3 = DownBlock(c3, c4, n_blocks)
        self.mid   = nn.Sequential(*[NAFBlock(c4) for _ in range(n_blocks * 2)])
        self.up3   = UpBlockAdd(c4, c3, c3, n_blocks)
        self.up2   = UpBlockAdd(c3, c2, c2, n_blocks)
        self.up1   = UpBlockAdd(c2, c1, c1, n_blocks)

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1 * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(c1, 1, 3, padding=1),
        )

    def forward(
            self,
            spad: torch.Tensor,
            clean_rgb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        spad      : (B, T, H, W)       — full-res 3-bit SPAD frames [0,1]
        clean_rgb : (B, T, 3, H, W)    — required for raft_warp / raft_dcn /
                                          dcn_offset_loss (training only)

        Returns
        -------
        pred     : (B, 1, H, W)  — reconstructed luma at full resolution
        aux_loss : scalar tensor (offset-fidelity loss) for dcn_offset_loss
                   during training, None for all other conditions/modes.
        """
        raw_pus_list, feat_list = [], []
        for t in range(self.T):
            raw_t  = spad[:, t].unsqueeze(1)
            pus_t  = self.pus(raw_t)
            feat_t = self.fpm(self.stem_conv(pus_t))
            raw_pus_list.append(pus_t)
            feat_list.append(feat_t)

        # ── Dispatch to fusion block ──────────────────────────────────────────
        if self.align_mode in ("raft_warp", "raft_dcn"):
            fused, value_list = self.fusion_block(
                feat_list, raw_pus_list, clean_rgb=clean_rgb)
            aux_loss = None
        elif self.align_mode == "dcn_offset_loss":          # ← Condition E
            fused, value_list, aux_loss = self.fusion_block(
                feat_list, raw_pus_list, clean_rgb=clean_rgb)
        else:
            fused, value_list = self.fusion_block(feat_list, raw_pus_list)
            aux_loss = None

        center_payload = value_list[self.center]
        fused = self.reg(fused, center_payload)

        x, s1 = self.down1(fused)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x      = self.mid(x)
        x      = self.up3(x, s3)
        x      = self.up2(x, s2)
        x      = self.up1(x, s1)

        return torch.clamp(self.head(x), min=0.0), aux_loss


# ─────────────────────────────────────────────────────────────────────────────
# 8.  LOSSES
# ─────────────────────────────────────────────────────────────────────────────
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, gt):
        return torch.mean(torch.sqrt((pred - gt)**2 + self.eps**2))


def grad_loss(pred, gt):
    def _d(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]
    pdx, pdy = _d(pred); gdx, gdy = _d(gt)
    return F.l1_loss(pdx, gdx) + F.l1_loss(pdy, gdy)


# ─────────────────────────────────────────────────────────────────────────────
# 9.  METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_psnr(pred, gt, max_val=1.0):
    mse = F.mse_loss(pred, gt).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(max_val**2 / mse)


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(pred, gt, data_range=1.0))


def _safe_mean(lst):
    return float(np.mean(lst)) if lst else float("nan")


def _to_01(raw, pct99):
    return torch.clamp(raw / (pct99.view(-1,1,1,1).to(raw.device) + 1e-8), 0., 1.)


# ─────────────────────────────────────────────────────────────────────────────
# 10.  TRAIN / EVAL
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scaler, criterion,
                    device, epoch, max_steps=0,
                    use_wandb=False, current_step=0):
    model.train()
    total, n    = 0.0, 0
    # Condition E needs clean RGB at training time (for RAFT offset loss);
    # conditions B and C always need it.
    needs_rgb = model.align_mode in ("raft_warp", "raft_dcn", "dcn_offset_loss")

    pbar = tqdm(loader, desc=f"Ep {epoch:03d} [{RUN_LABELS[model.align_mode]}]",
                leave=False, disable=_TQDM_DISABLE,
                total=max_steps if max_steps > 0 else len(loader))

    for batch in pbar:
        spad  = batch["spad_mono_seq"].to(device)
        gt_s  = batch["target_scaled"].unsqueeze(1).to(device)
        gt_01 = batch["target_01"].unsqueeze(1).to(device)
        pct99 = batch["pct99"].to(device)
        rgb   = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda"):
            pred, aux_loss = model(spad, clean_rgb=rgb)
            pred_c = torch.clamp(pred, max=pct99.view(-1,1,1,1) * 1.1)

            # Primary reconstruction loss (same for all conditions)
            main_loss = (criterion(pred_c, gt_s)
                         + 0.1 * grad_loss(pred_c, gt_s)
                         + 0.5 * criterion(_to_01(pred, pct99), gt_01))

            # Add offset-fidelity loss for Condition E (already scaled by λ)
            loss = main_loss + (aux_loss if aux_loss is not None else 0.0)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item(); n += 1; current_step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if use_wandb and WANDB_AVAILABLE:
            log_dict = {"train/loss": loss.item(),
                        "train/main_loss": main_loss.item()}
            if aux_loss is not None:
                log_dict["train/offset_fidelity_loss"] = aux_loss.item()
            wandb.log(log_dict, step=current_step)
        if max_steps > 0 and n >= max_steps:
            break

    return total / max(n, 1), current_step


@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval()
    psnr_vals, ssim_vals = [], []
    # Condition E does NOT call RAFT at eval time (self.training=False),
    # but we still pass RGB so the tensor is available if ever needed.
    # Conditions B and C always need it.
    needs_rgb = model.align_mode in ("raft_warp", "raft_dcn", "dcn_offset_loss")

    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False,
                                    disable=_TQDM_DISABLE)):
        spad  = batch["spad_mono_seq"].to(device)
        gt_01 = batch["target_01"].unsqueeze(1).to(device)
        pct99 = batch["pct99"].to(device)
        rgb   = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        with autocast("cuda"):
            # aux_loss is always None during eval; unpack and discard
            pred, _ = model(spad, clean_rgb=rgb)

        p01 = _to_01(pred, pct99)
        for b in range(p01.shape[0]):
            p = p01[b, 0].float().cpu()
            g = gt_01[b, 0].float().cpu()
            psnr_vals.append(compute_psnr(p.unsqueeze(0).unsqueeze(0),
                                          g.unsqueeze(0).unsqueeze(0)))
            ssim_vals.append(compute_ssim(p.numpy(), g.numpy()))

        if max_batches > 0 and (bi + 1) >= max_batches:
            break

    return {"psnr": _safe_mean(psnr_vals), "ssim": _safe_mean(ssim_vals)}


def _print_results(res, split="EVAL"):
    print(f"\n+----------------------------------------------+")
    print(f"|  {split:<44s}|")
    print(f"|  PSNR  :  {res['psnr']:>7.4f} dB                       |")
    print(f"|  SSIM  :  {res['ssim']:>7.4f}                          |")
    print(f"+----------------------------------------------+")


@torch.no_grad()
def log_viz_wandb(model, test_loader, device, max_samples=1):
    if not WANDB_AVAILABLE:
        return
    model.eval()
    needs_rgb = model.align_mode in ("raft_warp", "raft_dcn", "dcn_offset_loss")
    viz_images, n_samples = [], 0

    for batch in test_loader:
        if n_samples >= max_samples:
            break
        spad  = batch["spad_mono_seq"].to(device)
        gt_01 = batch["target_01"].unsqueeze(1).to(device)
        pct99 = batch["pct99"].to(device)
        rgb   = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        # For Condition E viz, show RAFT flow even though it's only used
        # at training time — re-compute it explicitly here for inspection.
        raft_flows_viz = None
        if needs_rgb and rgb is not None:
            # Conditions B and C store _raft on fusion_block directly;
            # Condition E also has _raft on fusion_block.
            if hasattr(model.fusion_block, "_raft"):
                raft_flows_viz = _raft_flows(
                    model.fusion_block._raft, rgb, model.center)
                nbr_order  = [t for t in range(model.T) if t != model.center]
                prefer_t   = model.center - 1 if model.center > 0 else nbr_order[0]
                flow_idx   = nbr_order.index(prefer_t) if prefer_t in nbr_order else 0

        with autocast("cuda"):
            pred, _ = model(spad, clean_rgb=rgb)  # aux_loss=None in eval
        p01 = _to_01(pred, pct99)

        for b in range(min(spad.shape[0], max_samples - n_samples)):
            spad_c = np.clip(spad[b, SEQ_LEN//2].float().cpu().numpy(), 0, 1)
            pred_c = np.clip(p01[b, 0].float().cpu().numpy(), 0, 1)
            gt_c   = np.clip(gt_01[b, 0].float().cpu().numpy(), 0, 1)

            to_rgb8 = lambda x: np.repeat((x*255).astype(np.uint8)[...,None],3,axis=2)
            panels  = [to_rgb8(spad_c), to_rgb8(pred_c), to_rgb8(gt_c)]
            caption = f"Sample {n_samples+1}: SPAD | Pred | GT"

            if raft_flows_viz is not None:
                flow = raft_flows_viz[b, flow_idx].detach().float().cpu().numpy()
                mag, ang = cv2.cartToPolar(flow[1], flow[0], angleInDegrees=False)
                mag_n = mag / (np.percentile(mag, 99) + 1e-8)
                hsv   = np.zeros((*flow[0].shape, 3), dtype=np.uint8)
                hsv[...,0] = np.uint8(ang * 90.0 / np.pi)
                hsv[...,1] = 255
                hsv[...,2] = np.uint8(np.clip(mag_n, 0, 1) * 255)
                flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                flow_rgb = cv2.resize(flow_rgb, (spad_c.shape[1], spad_c.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)
                panels.append(flow_rgb)
                caption += " | RAFT flow (training prior)"

            viz_images.append(wandb.Image(
                np.concatenate(panels, axis=1), caption=caption))
            n_samples += 1

    if viz_images:
        wandb.log({"viz/samples": viz_images})


# ─────────────────────────────────────────────────────────────────────────────
# 11.  ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--test_root", type=str, default="")
    p.add_argument("--ckpt_dir",  type=str, default="./runs/ablation")
    p.add_argument("--ckpt",      type=str, default="")
    p.add_argument("--eval_frac", type=float, default=0.1)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--steps_per_epoch", type=int,   default=2000)
    p.add_argument("--save_every",      type=int,   default=5)
    p.add_argument("--eval_batches",    type=int,   default=16)
    p.add_argument("--batch",           type=int,   default=4)
    p.add_argument("--lr",              type=float, default=2e-4)
    p.add_argument("--workers",         type=int,   default=4)
    p.add_argument("--crop",            type=int,   default=256)
    p.add_argument("--img_size",        type=int,   default=768)
    p.add_argument("--ppp",             type=float, default=PPP)
    p.add_argument("--bins",            type=int,   default=BINS)
    p.add_argument("--samples_per_scene", type=int, default=1)
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)
    p.add_argument("--align_mode", type=str, default="dcn_raw",
                   choices=QuantaMonoNet.VALID_MODES)
    # ── Condition E hyperparameters (Chan et al. AAAI 2021 Eq. 4–5) ──────────
    p.add_argument(
        "--offset_loss_t", type=float, default=10.0,
        help="Offset-fidelity loss tolerance threshold t in pixels "
             "(Condition E only; offsets within t px of flow are not penalised). "
             "Chan et al. default: 10.0")
    p.add_argument(
        "--offset_loss_lambda", type=float, default=1.0,
        help="Offset-fidelity loss weight λ (Condition E only). "
             "Chan et al. default: 1.0")
    # ─────────────────────────────────────────────────────────────────────────
    p.add_argument("--eval_only",     action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-ablation")
    p.add_argument("--wandb_run",     type=str, default="")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--viz_every",     type=int, default=10)
    args = p.parse_args()
    if not args.eval_only and not args.data_root:
        p.error("--data_root required for training")
    if args.eval_only and not args.test_root and not args.data_root:
        p.error("--eval_only needs --test_root or --data_root")
    return args


# ─────────────────────────────────────────────────────────────────────────────
# 12.  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def _make_loader(ds, batch_size, shuffle, num_workers, drop_last=False):
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True, drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = not args.eval_only

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_label = RUN_LABELS[args.align_mode]
    print(f"[device] {device}  [condition] {run_label}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(project=args.wandb_project,
                   name=args.wandb_run or run_label, config=vars(args))

    model = QuantaMonoNet(
        T=SEQ_LEN, base_c=args.base_c, n_blocks=args.n_blocks,
        n_fpm=args.n_fpm, align_mode=args.align_mode,
        offset_loss_t=args.offset_loss_t,           # Condition E hyperparam
        offset_loss_lambda=args.offset_loss_lambda, # Condition E hyperparam
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()
                   if p.requires_grad) / 1e6
    print(f"[model] {run_label}  trainable={n_params:.2f}M")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[loaded] {args.ckpt}")

    # ── eval-only path: resolve test source and exit after evaluation ──────
    if args.eval_only:
        resolved_test = args.test_root
        if not resolved_test and args.data_root:
            candidate = os.path.join(args.data_root, "test")
            resolved_test = candidate if os.path.isdir(candidate) else ""
        if not resolved_test and args.data_root:
            # fall back to eval split from training data
            _, eval_samples = build_train_eval_samples(
                args.data_root, eval_frac=args.eval_frac, seed=args.seed)
            src = eval_samples
        else:
            src = build_test_samples(resolved_test)
        res = evaluate(model,
                       _make_loader(
                           QuantaMonoDataset(src, image_size=args.img_size,
                                             ppp=args.ppp, bins=args.bins),
                           1, False, args.workers),
                       device, args.eval_batches)
        _print_results(res, f"TEST | {run_label}")
        if use_wandb:
            wandb.log({"eval/psnr": res["psnr"], "eval/ssim": res["ssim"]})
            wandb.finish()
        return

    # ── training path ────────────────────────────────────────────────────
    data_train_root = args.data_root
    if os.path.isdir(os.path.join(args.data_root, "train")):
        data_train_root = os.path.join(args.data_root, "train")

    resolved_test_root = args.test_root or (
        os.path.join(args.data_root, "test")
        if args.data_root and os.path.isdir(
            os.path.join(args.data_root, "test")) else "")

    train_samples, eval_samples = build_train_eval_samples(
        data_train_root, eval_frac=args.eval_frac, seed=args.seed)

    effective_sps = args.samples_per_scene
    if args.steps_per_epoch > 0 and len(train_samples) > 0:
        min_sps = math.ceil(
            (args.steps_per_epoch * args.batch) / len(train_samples))
        if effective_sps < min_sps:
            print(f"[auto] samples_per_scene: {effective_sps} → {min_sps}")
            effective_sps = min_sps

    def _ds(samples, aug, random_pick=False):
        return QuantaMonoDataset(
            samples, image_size=args.img_size, ppp=args.ppp, bins=args.bins,
            augment=aug, crop_size=args.crop, seed=args.seed,
            random_pick=random_pick, samples_per_scene=effective_sps,
        )

    train_loader = _make_loader(
        _ds(train_samples, True, random_pick=True),
        args.batch, True, args.workers, drop_last=True)
    steps_ep = args.steps_per_epoch if args.steps_per_epoch > 0 \
               else len(train_loader)

    test_loader = None
    if eval_samples:
        test_loader = _make_loader(_ds(eval_samples, False), 1, False,
                                   args.workers)
    elif resolved_test_root:
        test_loader = _make_loader(
            _ds(build_test_samples(resolved_test_root), False),
            1, False, args.workers)

    criterion = CharbonnierLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.9))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler    = GradScaler("cuda")

    start_epoch = 1
    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        start_epoch = ck.get("epoch", 0) + 1
        if "optimizer" in ck: optimizer.load_state_dict(ck["optimizer"])
        if "scheduler" in ck: scheduler.load_state_dict(ck["scheduler"])

    log_path    = os.path.join(args.ckpt_dir, "train_log.csv")
    best_psnr   = 0.0
    global_step = args.start_step or (start_epoch - 1) * steps_ep

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scaler, criterion,
            device, epoch, max_steps=steps_ep,
            use_wandb=use_wandb, current_step=global_step)
        scheduler.step()

        test_psnr = test_ssim = float("nan")
        if test_loader is not None:
            res = evaluate(model, test_loader, device, args.eval_batches)
            test_psnr, test_ssim = res["psnr"], res["ssim"]

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  PSNR={test_psnr:.3f}  "
              f"SSIM={test_ssim:.4f}  lr={lr_now:.1e}  "
              f"{time.time()-t0:.0f}s")

        if use_wandb:
            wandb.log({"epoch": epoch, "train/loss_epoch": train_loss,
                       "test/psnr": test_psnr, "test/ssim": test_ssim,
                       "train/lr": lr_now}, step=global_step)
            if args.viz_every > 0 and epoch % args.viz_every == 0 \
                    and test_loader is not None:
                log_viz_wandb(model, test_loader, device, max_samples=1)

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{test_psnr:.4f},"
                    f"{test_ssim:.4f},{lr_now:.2e}\n")

        is_best = test_psnr > best_psnr
        if is_best:
            best_psnr = test_psnr

        state = {"epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(),
                 "best_psnr": best_psnr, "args": vars(args)}
        torch.save(state, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best:
            torch.save(state, os.path.join(args.ckpt_dir, "best_model.pth"))
        elif epoch % args.save_every == 0:
            torch.save(state,
                       os.path.join(args.ckpt_dir, f"epoch_{epoch:04d}.pth"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()