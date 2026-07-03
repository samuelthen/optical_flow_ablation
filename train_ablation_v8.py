#!/usr/bin/env python3
"""
train_ablation_v2.py  —  QuantaMonoNet Ablation  (6-condition, MCA proposal)
=============================================================================

SIX CONDITIONS:

  A) No alignment          --align_mode no_align
       Raw PUS concat → 1×1 projection. Temporal-pooling floor.
       Same value path as D and F → alignment is the only variable.

  B) Oracle RAFT warp      --align_mode raft_warp          [oracle]
       RAFT flow from GT colour RGB warps raw PUS frames.
       Strongest pixel-space alignment ceiling — requires GT at test time.

  C) Oracle RAFT-guided DCN  --align_mode raft_dcn         [oracle]
       RAFT flow prior + learned DCN residuals (BSRT/Burstormer paradigm).
       Strongest feature-space alignment ceiling — requires GT at test time.

  D) Unconstrained pairwise DCN  --align_mode dcn_raw
       FPM pairwise → offset + mask; raw PUS value path. No flow.

  E) DCN + Offset-Fidelity Loss  --align_mode dcn_offset_loss
       Architecture = D at inference; training uses Chan et al. AAAI 2021
       soft loss to nudge offsets toward RAFT flow (oracle training signal).

  F) MCA  --align_mode mca                                  [PROPOSED]
       Marginalized Correspondence Aggregation. Replaces point-estimate
       offsets (DCN) with the full posterior over a local window, aggregating
       raw PUS values by the posterior expectation. Bootstrapped temporal-mean
       reference raises effective matching SNR by √T.
       Gracefully degrades to temporal averaging when SNR < 1 (no harm
       from correspondence uncertainty), unlike DCN which collapses to zero.

FIXES vs train_ablation.py
===========================
  FIX 1 (CRITICAL — center_payload):
    All conditions now pass feat_list[center] (FPM features, c1 channels)
    as the REG gate's centre anchor, replacing the previous raw_expand output
    (4-channel PixelUnshuffle + 1×1 conv, no spatial context).
    FPM features carry structural edges, channel attention statistics, and
    layer-norm statistics that the gate needs to make reliable per-pixel
    blending decisions. The fix is FAIR: feat_list[center] is computed
    identically for every condition (shared stem+FPM), so the only variable
    between conditions remains the fusion block output.
    This recovers the ~2 dB gap between train_ablation and train_burst on the
    official I2-2000fps test set.

  FIX 2 (NEW CONDITION F — MCA):
    Implements Marginalized Correspondence Aggregation:
      corr(p,q,t) = cosine_similarity(f_t(q), R(p)),  q ∈ window
      w(p,q,t)   = softmax_q( corr / τ )              τ learnable
      v̂(p)       = v_ctr(p) + Σ_t Σ_q w(p,q,t) · v_t(q)
    where R = temporal mean of FPM features (bootstrapped reference) and
    v_t = raw_expand(PUS_t) (raw Binomial statistics, decoupled path).
    Uses F.unfold for GPU-efficient windowed correlation (no Python loops).

ALL CONDITIONS share:
  stem_conv + FPM, raw_expand value path, REG gate (with FPM centre anchor),
  NAFNet U-Net backbone, head, loss, optimiser, scheduler, augmentation.

CONSTANT SETTINGS:
  --epochs 100 --steps_per_epoch 2000 --batch 4 --lr 2e-4
  --base_c 32 --n_blocks 2 --n_fpm 2 --crop 256 --img_size 768
  --workers 4 --eval_frac 0.1 --seed 42
"""

import argparse
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import deform_conv2d as tv_deform_conv2d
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
    "dcn_offset_loss" : "E_dcn_offset_loss",
    "mca"             : "F_mca",
    "tmr_dcn"         : "G_tmr_dcn",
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


def _worker_init_fn(worker_id: int):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def _scenes_with_min_pngs(root_dir: str, min_n: int) -> List[str]:
    found = []
    for d, _, files in os.walk(root_dir):
        if sum(1 for f in files if f.lower().endswith(".png")) >= min_n:
            found.append(d)
    return sorted(found)


def _sorted_pngs(d: str) -> List[str]:
    return sorted(
        os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".png"))


def build_train_eval_samples(root_dir: str, eval_frac: float = 0.1,
                              seed: int = 42, min_frames: int = SEQ_LEN):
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
    eval_samples  = [
        Sample(os.path.relpath(d, root_dir),
               _sorted_pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
        for d in eval_dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)]
    print(f"[split] train={len(train_dirs)} scenes / {len(train_samples)} samples  "
          f"eval={len(eval_dirs)} scenes / {len(eval_samples)} samples")
    return train_samples, eval_samples


def build_test_samples(test_root: str) -> List[Sample]:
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
    Returns spad_mono_seq, clean_rgb_seq (for RAFT oracle conditions),
    target_scaled, target_01, gain_center, pct99.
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

    def __len__(self) -> int:
        return (len(self.samples) * self.samples_per_scene
                if self.random_pick else len(self.samples))

    def _select_paths(self, frame_paths):
        if self.random_pick and len(frame_paths) >= SEQ_LEN:
            pick = sorted(self.rng.sample(range(len(frame_paths)), SEQ_LEN))
            return [frame_paths[i] for i in pick], HALF_WIN
        return frame_paths[:SEQ_LEN], HALF_WIN

    def _load_seq(self, frame_paths, size):
        frames, n_fb = [], 0
        h, w = size[1], size[0]
        for p in frame_paths:
            try:
                fr = _read_rgb(p, size)
            except Exception:
                n_fb += 1
                fr = frames[-1].copy() if frames else np.zeros((h, w, 3), np.float32)
            frames.append(fr)
        return np.stack(frames, 0), n_fb

    def __getitem__(self, idx: int) -> dict:
        seq = None
        for _ in range(20):
            s = (self.samples[idx % len(self.samples)]
                 if self.random_pick else self.samples[idx])
            frame_paths, _ = self._select_paths(s.frame_paths)
            seq_try, n_fb  = self._load_seq(frame_paths, (self.image_size,) * 2)
            if not self.random_pick or n_fb <= 2:
                seq = seq_try; break
            idx = self.rng.randint(0, len(self.samples)-1)
        if seq is None:
            raise RuntimeError("Failed to build sample after 20 retries")
        if self.augment:
            seq = _augment(seq, self.crop_size, self.rng, True, True, True)
        sim       = simulate_mono(seq, self.ppp, self.bins, HALF_WIN)
        clean_rgb = seq.transpose(0, 3, 1, 2).astype(np.float32)
        return {
            "spad_mono_seq": torch.from_numpy(sim["spad_mono_seq"]),
            "clean_rgb_seq": torch.from_numpy(clean_rgb),
            "target_scaled": torch.from_numpy(sim["target_scaled"]),
            "target_01"    : torch.from_numpy(sim["target_01"]),
            "gain_center"  : torch.tensor(sim["gain_center"], dtype=torch.float32),
            "pct99"        : torch.tensor(sim["pct99"],       dtype=torch.float32),
            "scene"        : s.scene_key,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  NAFNet BLOCKS
# ─────────────────────────────────────────────────────────────────────────────
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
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
    def __init__(self, c_in: int, c_out: int, n_blocks: int):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(c_in) for _ in range(n_blocks)])
        self.down   = nn.Sequential(nn.PixelUnshuffle(2),
                                    nn.Conv2d(c_in*4, c_out, 3, padding=1))

    def forward(self, x):
        x = self.blocks(x)
        return self.down(x), x  # skip = post-blocks, pre-down


class UpBlockAdd(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, n_blocks: int):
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
    """
    Per-pixel soft blend: w·fused + (1-w)·centre.
    centre anchor = feat_list[center] (FPM features) for all conditions — FIX 1.
    Zero-init → equal blend at training start.
    """
    def __init__(self, c: int):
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
# 5.  RAFT HELPERS  (shared by B, C, E)
# ─────────────────────────────────────────────────────────────────────────────
def _load_raft():
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    weights = Raft_Large_Weights.DEFAULT
    model   = raft_large(weights=weights)
    for p in model.parameters():
        p.requires_grad_(False)
    model._raft_transforms = weights.transforms()
    return model


def _raft_flows(raft_model, clean_rgb: torch.Tensor, center: int) -> torch.Tensor:
    """
    Returns (B, T-1, 2, H, W) flows in (dy, dx) order.
    Direction: center → neighbour (backward warp convention for grid_sample).
    """
    B, T, _, H, W = clean_rgb.shape
    transforms = raft_model._raft_transforms
    ctr_01  = clean_rgb[:, center]
    ctr_in, _ = transforms(ctr_01, ctr_01)
    ctr_in  = ctr_in.to(clean_rgb.device)
    flows = []
    with torch.no_grad():
        for t in range(T):
            if t == center: continue
            nbr_01 = clean_rgb[:, t]
            _, nbr_in = transforms(ctr_01, nbr_01)
            nbr_in    = nbr_in.to(clean_rgb.device)
            flow      = raft_model(ctr_in, nbr_in)[-1]   # (B, 2, H, W): (dx, dy)
            flows.append(torch.stack([flow[:, 1], flow[:, 0]], dim=1))  # → (dy, dx)
    return torch.stack(flows, dim=1)   # (B, T-1, 2, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  DCN PRIMITIVE
# ─────────────────────────────────────────────────────────────────────────────
class DCNv2Pack(nn.Module):
    """Modulated deformable conv via torchvision. offset (B,2*dg*K,H,W), mask (B,dg*K,H,W)."""
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3,
                 padding: int = 1, deformable_groups: int = 8):
        super().__init__()
        self.padding           = padding
        self.deformable_groups = deformable_groups
        self.weight = nn.Parameter(torch.zeros(out_c, in_c, kernel_size, kernel_size))
        self.bias   = nn.Parameter(torch.zeros(out_c))
        nn.init.kaiming_uniform_(self.weight, a=0.1)

    def forward(self, x, offset, mask):
        return tv_deform_conv2d(
            x, offset, self.weight, self.bias,
            padding=(self.padding, self.padding),
            mask=torch.sigmoid(mask),
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7.  FUSION MODULES
# ─────────────────────────────────────────────────────────────────────────────

class NaiveConcatFusion(nn.Module):
    """
    Condition A — No alignment. Temporal-pooling floor.

    Concatenates raw_expand(PUS_t) for all T frames and projects.
    Same value path as D and F → alignment is the only variable between A, D, F.
    """
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.proj       = nn.Conv2d(T * c1, c1, 1)

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        fused      = self.proj(torch.cat(value_list, dim=1))
        return fused, value_list


class RAFTWarpFusion(nn.Module):
    """
    Condition B — Oracle pixel-space RAFT warp. Requires GT colour RGB at inference.

    RAFT (frozen) estimates flow from GT RGB. Flow downsampled ×0.5 to H/2.
    Raw PUS frames are warped (not FPM features) — same value path as A, D, F.
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32):
        super().__init__()
        self.T          = T
        self.center     = T // 2
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self._raft      = _load_raft()

    def train(self, mode=True):
        super().train(mode); self._raft.eval(); return self

    def forward(self, feat_list, raw_pus_list, clean_rgb=None):
        B, _, Hh, Wh = raw_pus_list[0].shape
        H, W = Hh * 2, Wh * 2

        flows_full = _raft_flows(self._raft, clean_rgb, self.center)
        flows = F.interpolate(
            flows_full.view(B*(self.T-1), 2, H, W),
            size=(Hh, Wh), mode="bilinear", align_corners=False,
        ).view(B, self.T-1, 2, Hh, Wh) * 0.5  # scale to H/2 pixel units

        gy, gx = torch.meshgrid(
            torch.arange(Hh, device=raw_pus_list[0].device, dtype=raw_pus_list[0].dtype),
            torch.arange(Wh, device=raw_pus_list[0].device, dtype=raw_pus_list[0].dtype),
            indexing="ij")

        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned.append(self.raw_expand(raw_pus_list[t]))
            else:
                flow = flows[:, nbr_idx]
                ny   = (gy + flow[:, 0]) / (Hh - 1) * 2 - 1
                nx   = (gx + flow[:, 1]) / (Wh - 1) * 2 - 1
                warped = F.grid_sample(raw_pus_list[t],
                                       torch.stack([nx, ny], dim=-1),
                                       mode="bilinear", padding_mode="zeros",
                                       align_corners=True)
                aligned.append(self.raw_expand(warped))
                nbr_idx += 1

        fused = self.pbff(torch.cat(aligned, dim=1))
        return fused, aligned  # aligned[center] is raw_expand output


class RAFTDCNFusion(nn.Module):
    """
    Condition C — Oracle RAFT-guided DCN (BSRT/Burstormer paradigm).
    Requires GT colour RGB at inference.

    RAFT flow used as offset prior; learned residual corrections on top.
    Raw PUS value path (same as A, D, F).
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, deformable_groups: int = 8):
        super().__init__()
        self.T = T; self.c1 = c1; self.center = T // 2
        self._raft = _load_raft()
        K = 9; dg = deformable_groups
        self.offset_conv1 = nn.Conv2d(c1*2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg*K*3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu      = nn.LeakyReLU(0.1, inplace=True)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, 3, 1, deformable_groups)
        self.pbff       = nn.Conv2d(T*c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T*c1, 1, 1), 0.1))

    def train(self, mode=True):
        super().train(mode); self._raft.eval(); return self

    def _offset_mask(self, nbr_feat, ctr_feat, flow_prior):
        K, dg = 9, self.dcn.deformable_groups
        B, _, H, W = nbr_feat.shape
        x   = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ctr_feat], 1)))
        out = self.offset_conv2(x)
        res = out[:, :2*dg*K]
        msk = out[:, 2*dg*K:]
        dy  = flow_prior[:, 0:1].expand(B, dg*K, H, W)
        dx  = flow_prior[:, 1:2].expand(B, dg*K, H, W)
        prior = torch.stack([dy, dx], 2).reshape(B, 2*dg*K, H, W)
        return prior + res, msk

    def forward(self, feat_list, raw_pus_list, clean_rgb=None):
        B, _, Hh, Wh = feat_list[0].shape
        H, W = Hh*2, Wh*2
        flows_full = _raft_flows(self._raft, clean_rgb, self.center)
        flows = F.interpolate(
            flows_full.view(B*(self.T-1), 2, H, W),
            size=(Hh, Wh), mode="bilinear", align_corners=False,
        ).view(B, self.T-1, 2, Hh, Wh) * 0.5

        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]

        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value); continue
            off, msk = self._offset_mask(feat_list[t], ctr_feat, flows[:, nbr_idx])
            aligned.append(self.dcn(value_list[t], off, msk))
            nbr_idx += 1

        fused = ctr_value + self.pbff(torch.cat(aligned, 1) * self.beta)
        return fused, value_list


class FJDDCNFusion(nn.Module):
    """
    Condition D — Unconstrained pairwise FPM-Guided DCN.

    Offset path: pairwise cat(f_t, f_ctr) → offset + modulation mask.
    Value path:  raw_expand(PUS_t) — preserves linear Binomial statistics.
    No flow supervision or prior — completely unconstrained offset learning.
    Uses torchvision.ops.deform_conv2d (dg=8, 144 offsets/frame).
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, deformable_groups: int = 8):
        super().__init__()
        self.T = T; self.c1 = c1; self.center = T // 2
        K = 9; dg = deformable_groups
        self.offset_conv1 = nn.Conv2d(c1*2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg*K*3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu      = nn.LeakyReLU(0.1, inplace=True)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, 3, 1, deformable_groups)
        self.pbff       = nn.Conv2d(T*c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T*c1, 1, 1), 0.1))

    def _offset_mask(self, nbr_feat, ctr_feat):
        K, dg = 9, self.dcn.deformable_groups
        x   = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ctr_feat], 1)))
        out = self.offset_conv2(x)
        return out[:, :2*dg*K], out[:, 2*dg*K:]

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]
        aligned    = []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value); continue
            off, msk = self._offset_mask(feat_list[t], ctr_feat)
            aligned.append(self.dcn(value_list[t], off, msk))
        fused = ctr_value + self.pbff(torch.cat(aligned, 1) * self.beta)
        return fused, value_list


class TMRDCNFusion(nn.Module):
    """
    Condition G — Temporal Mean Reference DCN  (TMR-DCN).

    MOTIVATION (directly from the flow-SNR theorem, Eq. 9):
      SNR_offset ∝ (reference quality)² × |∇λ|²
      Condition D uses feat_list[center]  as the offset anchor:
        reference SNR ≈ 3.25 PPP  (single noisy SPAD frame)
      Oracle conditions B/C use GT RGB:
        reference SNR ≫ 1000 PPP  (clean camera frame)
      TMR-DCN uses the temporal mean of all T FPM features:
        reference SNR ≈ T × 3.25 ≈ 35.75 PPP  (√T noise reduction)

      This is the cleanest SPAD-internal reference available without GT.
      The theorem directly predicts: D < G < B/C in proportion to their
      reference SNRs. If G lands close to B, this closes the oracle gap
      without any external information — strong publishable result.

    ARCHITECTURE (identical to D except the offset anchor):
      Offset path:  cat(feat_t,  mean_feat_excl_t) → offset + mask
        where mean_feat_excl_t = mean(feat_s for s ≠ t)  [leave-one-out]
        Leave-one-out avoids self-correlation bias (feat_t in its own
        reference → inflated zero-offset score, same issue as MCA).
        Cost: precompute sum_feat once, per-frame subtraction is O(1).
      Value path:   raw_expand(PUS_t) — unchanged, same as D.

    PAPER FIGURE:
      Plot PSNR vs log(reference PPP): A, D, G, B, C fall on a monotone
      curve. This is the flow-SNR theorem as an experimental result.
    """

    def __init__(self, T: int = SEQ_LEN, c1: int = 32,
                 deformable_groups: int = 8, leave_one_out: bool = True):
        super().__init__()
        self.T            = T
        self.c1           = c1
        self.center       = T // 2
        self.leave_one_out = leave_one_out
        K = 9; dg = deformable_groups
        # Identical architecture to FJDDCNFusion (condition D)
        self.offset_conv1 = nn.Conv2d(c1*2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg*K*3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu      = nn.LeakyReLU(0.1, inplace=True)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, 3, 1, deformable_groups)
        self.pbff       = nn.Conv2d(T*c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T*c1, 1, 1), 0.1))

    def _offset_mask(self, nbr_feat, ref_feat):
        K, dg = 9, self.dcn.deformable_groups
        x   = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ref_feat], 1)))
        out = self.offset_conv2(x)
        return out[:, :2*dg*K], out[:, 2*dg*K:]

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_value  = value_list[self.center]

        # Precompute feature sum for O(1) leave-one-out references
        sum_feat = torch.stack(feat_list, 0).sum(0)   # (B, c1, H, W)

        aligned = []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value); continue

            # ── THE KEY CHANGE vs condition D ────────────────────────────
            # D:   ref = feat_list[center]          →  3.25 PPP single frame
            # G:   ref = mean(feat_s for s ≠ t)     →  ~35.75 PPP effective
            if self.leave_one_out:
                ref_feat = (sum_feat - feat_list[t]) / (self.T - 1)
            else:
                ref_feat = sum_feat / self.T

            off, msk = self._offset_mask(feat_list[t], ref_feat)
            aligned.append(self.dcn(value_list[t], off, msk))

        fused = ctr_value + self.pbff(torch.cat(aligned, 1) * self.beta)
        return fused, value_list


class FJDDCNOffsetLossFusion(nn.Module):
    """
    Condition E — Pairwise DCN with Offset-Fidelity Loss (Chan et al. AAAI 2021).

    Architecture = D at inference. During training, RAFT flow from GT RGB
    provides auxiliary soft supervision: offsets deviating > t pixels from
    RAFT flow are penalised. Tests whether any flow-based training signal
    helps at 3.25 PPP.

    If E < D: any flow constraint is harmful in this photon regime.
    If E < A: oracle training signal worse than no alignment at all.
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, deformable_groups: int = 8,
                 offset_loss_t: float = 10.0, offset_loss_lambda: float = 1.0):
        super().__init__()
        self.T = T; self.c1 = c1; self.center = T // 2
        self.offset_loss_t      = offset_loss_t
        self.offset_loss_lambda = offset_loss_lambda
        K = 9; dg = deformable_groups
        self.offset_conv1 = nn.Conv2d(c1*2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg*K*3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu      = nn.LeakyReLU(0.1, inplace=True)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, 3, 1, deformable_groups)
        self.pbff       = nn.Conv2d(T*c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T*c1, 1, 1), 0.1))
        self._raft      = _load_raft()

    def train(self, mode=True):
        super().train(mode); self._raft.eval(); return self

    def _offset_mask(self, nbr_feat, ctr_feat):
        K, dg = 9, self.dcn.deformable_groups
        x   = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ctr_feat], 1)))
        out = self.offset_conv2(x)
        return out[:, :2*dg*K], out[:, 2*dg*K:]

    def _offset_fidelity_loss(self, offsets_list, flows):
        dg    = self.dcn.deformable_groups
        total = flows.new_zeros(1)
        for nbr_idx, offset in enumerate(offsets_list):
            B, two_dg_K, Hh, Wh = offset.shape
            dg_K = two_dg_K // 2
            flow = flows[:, nbr_idx]
            dy   = flow[:, 0:1].expand(B, dg_K, Hh, Wh)
            dx   = flow[:, 1:2].expand(B, dg_K, Hh, Wh)
            flow_tiled = torch.stack([dy, dx], 2).reshape(B, two_dg_K, Hh, Wh)
            diff     = torch.abs(offset - flow_tiled)
            heaviside = (diff > self.offset_loss_t).detach().float()
            total    = total + (heaviside * diff).mean()
        return self.offset_loss_lambda * total / max(len(offsets_list), 1)

    def forward(self, feat_list, raw_pus_list,
                clean_rgb=None) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]

        flows = None
        if self.training and clean_rgb is not None:
            B, _, Hh, Wh = feat_list[0].shape
            H, W = Hh*2, Wh*2
            flows_full = _raft_flows(self._raft, clean_rgb, self.center)
            flows = F.interpolate(
                flows_full.view(B*(self.T-1), 2, H, W),
                size=(Hh, Wh), mode="bilinear", align_corners=False,
            ).view(B, self.T-1, 2, Hh, Wh) * 0.5

        offsets_list, aligned = [], []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value); continue
            off, msk = self._offset_mask(feat_list[t], ctr_feat)
            offsets_list.append(off)
            aligned.append(self.dcn(value_list[t], off, msk))

        fused    = ctr_value + self.pbff(torch.cat(aligned, 1) * self.beta)
        aux_loss = (self._offset_fidelity_loss(offsets_list, flows)
                    if self.training and flows is not None and offsets_list
                    else None)
        return fused, value_list, aux_loss


class MCAFusion(nn.Module):
    """
    Condition F — Marginalized Correspondence Aggregation (PROPOSED).

    Replaces point-estimate offsets (DCN regression) with the full
    soft correspondence posterior over a local window, aggregating raw
    photon values by the posterior expectation.

    Motivation (from flow SNR theorem):
      At 3.25 PPP, per-pixel flow SNR ≈ 1.28(c·d)² < 1 for most image
      content. DCN regresses a single offset (MAP estimate) from this noisy
      signal → collapses to zero. MCA instead marginalizes the correspondence
      posterior, which:
        • degrades to temporal averaging when SNR < 1 (safe floor, never
          worse than condition A)
        • concentrates on the correct match when SNR > 1 (alignment gain
          at high-contrast edges)

    Architecture:
      1. Reference R = temporal mean of FPM features  (bootstrapped, √T SNR)
      2. For each neighbor t: windowed cosine similarity against R
              s(p, q, t) = cos(f_t(q), R(p)),   q ∈ window W(p)
      3. Soft correspondence posterior:
              w(p, q, t) = softmax_q( s / τ )    τ learnable
      4. Marginalized photon aggregation (raw PUS, decoupled value path):
              v̂(p) = v_ctr(p) + Σ_t Σ_q w(p,q,t) · v_t(q)
      5. Optionally iterate K times, updating R with aligned FPM features.

    Implementation:
      Uses F.unfold for GPU-efficient patch extraction (no Python loops over
      window positions). Window radius r, win = 2r+1, K positions total.

    Memory at r=2, c1=32, H/2=128, B=4 in fp16:
      F.unfold output: (4, 32*25, 16384) ≈ 104 MB per unfold call.
      Two calls per neighbour frame (corr + agg) × 10 neighbours:
      sequential → PyTorch frees each after use → peak ~208 MB. Manageable.
    """

    def __init__(self, T: int = SEQ_LEN, c1: int = 32,
                 window_r: int = 2, n_iters: int = 1,
                 force_uniform: bool = False):
        super().__init__()
        self.T             = T
        self.center        = T // 2
        self.c1            = c1
        self.r             = window_r
        self.n_iters       = n_iters
        self.force_uniform = force_uniform  # True → τ→∞ sanity check (≈ avg pool)

        # Learnable temperature τ = exp(log_τ) + ε  (always positive)
        # Init: log_τ = 0 → τ ≈ 1.  Large τ → uniform; small τ → sharp/peaked.
        self.log_tau = nn.Parameter(torch.zeros(1))

        # Value path: raw PUS (same raw_expand as conditions A, D, E → FAIR)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)

        # Temporal projection (same design as DCN conditions)
        self.pbff = nn.Conv2d(T * c1, c1, 1)
        self.beta = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    # ── Internal helpers ────────────────────────────────────────────────────

    def _windowed_corr(self, feat_t: torch.Tensor,
                       R: torch.Tensor) -> torch.Tensor:
        """
        Windowed cosine similarity: for each center pixel p and window
        position q, s(p,q) = cos(f_t(q), R(p)).

        Uses F.unfold to extract all win×win local patches from feat_t at once
        (single GPU kernel), then dot-products with R at each position.

        feat_t : (B, c1, H, W)
        R      : (B, c1, H, W)
        Returns: (B, win², H, W)  — raw (unnormalized) similarity scores
        """
        B, c, H, W = feat_t.shape
        win = 2 * self.r + 1

        # L2-normalize on channel dim for cosine similarity
        fn = F.normalize(feat_t, dim=1)   # (B, c, H, W)
        rn = F.normalize(R,      dim=1)   # (B, c, H, W)

        # Extract local win×win patches from fn
        # F.unfold output: (B, c·win², H·W)
        patches = F.unfold(fn, kernel_size=win, padding=self.r)
        patches = patches.view(B, c, win*win, H*W)   # (B, c, win², HW)

        # Query: reference at each pixel
        query = rn.view(B, c, 1, H*W)                # (B, c, 1, HW)

        # Dot product over channel dim → (B, win², HW) → (B, win², H, W)
        scores = (patches * query).sum(dim=1)
        return scores.view(B, win*win, H, W)

    def _weighted_agg(self, val_t: torch.Tensor,
                      weights: torch.Tensor) -> torch.Tensor:
        """
        Marginalized aggregation: v̂(p) = Σ_q w(p,q) · v_t(q).

        Uses F.unfold for the same GPU-efficient patch extraction.

        val_t  : (B, c1, H, W)  — raw photon values (raw_expand output)
        weights: (B, win², H, W) — normalized correspondence posterior
        Returns: (B, c1, H, W)  — marginalized aggregation
        """
        B, c, H, W = val_t.shape
        win = 2 * self.r + 1

        # Extract win×win patches: (B, c·win², H·W)
        patches = F.unfold(val_t, kernel_size=win, padding=self.r)
        patches = patches.view(B, c, win*win, H*W)   # (B, c, win², HW)

        # weights: (B, win², HW) with channel broadcast
        w = weights.view(B, 1, win*win, H*W)

        # Weighted sum over win² dim: (B, c, HW) → (B, c, H, W)
        return (patches * w).sum(dim=2).view(B, c, H, W)

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(self, feat_list: List[torch.Tensor],
                raw_pus_list: List[torch.Tensor],
                **kwargs) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Returns (fused, value_list) — same API as all other fusion modules.
        value_list is returned so QuantaMonoNet can read it; the center_payload
        for the REG gate is set externally to feat_list[center] (FIX 1).
        """
        tau = self.log_tau.exp() + 1e-4   # positive temperature

        # Value path: raw photon statistics (decoupled design preserved)
        value_list = [self.raw_expand(rp) for rp in raw_pus_list]
        ctr_value  = value_list[self.center]

        # ── Reference: temporal mean of FPM features ─────────────────────
        # √T noise reduction vs any single frame, matching SNR of oracle aggregate.
        R = torch.stack(feat_list, dim=0).mean(dim=0)   # (B, c1, H, W)

        # ── Iterative refinement ─────────────────────────────────────────
        for k in range(self.n_iters):
            aligned_vals  = []
            # Collect aligned FPM features for reference update (all but last iter)
            need_ref_update = (k < self.n_iters - 1)
            aligned_feats   = [feat_list[self.center]] if need_ref_update else []

            for t in range(self.T):
                if t == self.center:
                    aligned_vals.append(ctr_value)
                    continue

                # ── Correspondence posterior ──────────────────────────────
                corr = self._windowed_corr(feat_list[t], R)   # (B, win², H, W)

                if self.force_uniform:
                    # Sanity-check mode: force uniform weights → spatio-temporal avg
                    win_sq  = (2 * self.r + 1) ** 2
                    weights = torch.full_like(corr, 1.0 / win_sq)
                else:
                    weights = F.softmax(corr / tau, dim=1)    # posterior

                # ── Marginalize raw photon values ─────────────────────────
                agg_val = self._weighted_agg(value_list[t], weights)
                aligned_vals.append(agg_val)

                # Align FPM features for reference update
                if need_ref_update:
                    agg_feat = self._weighted_agg(feat_list[t], weights)
                    aligned_feats.append(agg_feat)

            # Update reference with aligned FPM mean
            if need_ref_update:
                R = torch.stack(aligned_feats, dim=0).mean(dim=0)

        # ── Temporal fusion with residual structure ──────────────────────
        fused = ctr_value + self.pbff(torch.cat(aligned_vals, dim=1) * self.beta)
        return fused, value_list


# ─────────────────────────────────────────────────────────────────────────────
# 8.  FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):
    """
    QuantaMonoNet v2.

    FIX 1: center_payload for REG gate is now feat_list[center] (FPM features)
    for ALL conditions. Previously all conditions used value_list[center]
    (raw_expand output — 4→c1 channel projection, no spatial context), which
    gave the gate inadequate structural information for blending decisions.

    FPM features carry per-pixel LayerNorm statistics, channel attention context,
    and edge-aware spatial information. Using them as the REG anchor is fair
    because feat_list is computed identically for every alignment condition
    (shared stem+FPM weights). The alignment variable is in `fused`, not in
    `center_payload`.
    """

    VALID_MODES = ("no_align", "raft_warp", "raft_dcn",
                   "dcn_raw", "dcn_offset_loss", "mca", "tmr_dcn")

    def __init__(self, T: int = SEQ_LEN, base_c: int = 32,
                 n_blocks: int = 2, n_fpm: int = 2,
                 align_mode: str = "dcn_raw",
                 offset_loss_t: float = 10.0,
                 offset_loss_lambda: float = 1.0,
                 mca_window_r: int = 2,
                 mca_n_iters: int = 1,
                 mca_force_uniform: bool = False,
                 tmr_loo: bool = True):
        super().__init__()
        assert align_mode in self.VALID_MODES

        self.T          = T
        self.center     = T // 2
        self.align_mode = align_mode

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8

        # Shared-weight per-frame encoder (FPM)
        self.pus       = nn.PixelUnshuffle(2)
        self.stem_conv = nn.Conv2d(4, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        # Fusion module (alignment strategy)
        if align_mode == "no_align":
            self.fusion_block = NaiveConcatFusion(T, c1)
        elif align_mode == "raft_warp":
            self.fusion_block = RAFTWarpFusion(T, c1)
        elif align_mode == "raft_dcn":
            self.fusion_block = RAFTDCNFusion(T, c1)
        elif align_mode == "dcn_raw":
            self.fusion_block = FJDDCNFusion(T, c1)
        elif align_mode == "dcn_offset_loss":
            self.fusion_block = FJDDCNOffsetLossFusion(
                T, c1,
                offset_loss_t=offset_loss_t,
                offset_loss_lambda=offset_loss_lambda)
        elif align_mode == "mca":
            self.fusion_block = MCAFusion(
                T, c1,
                window_r=mca_window_r,
                n_iters=mca_n_iters,
                force_uniform=mca_force_uniform)
        elif align_mode == "tmr_dcn":
            self.fusion_block = TMRDCNFusion(T, c1, leave_one_out=tmr_loo)

        # REG gate — takes (fused, centre_anchor) where centre_anchor = feat_list[center]
        self.reg = ReferenceEnrichmentGate(c1)

        # NAFNet U-Net
        self.down1 = DownBlock(c1, c2, n_blocks)
        self.down2 = DownBlock(c2, c3, n_blocks)
        self.down3 = DownBlock(c3, c4, n_blocks)
        self.mid   = nn.Sequential(*[NAFBlock(c4) for _ in range(n_blocks*2)])
        self.up3   = UpBlockAdd(c4, c3, c3, n_blocks)
        self.up2   = UpBlockAdd(c3, c2, c2, n_blocks)
        self.up1   = UpBlockAdd(c2, c1, c1, n_blocks)

        # Head: stronger version from train_ablation (32 channels at full res)
        # conv(c1→4c1) → PixelShuffle(2) → c1 channels → conv(c1→1)
        self.head = nn.Sequential(
            nn.Conv2d(c1, c1*4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(c1, 1, 3, padding=1),
        )

    def forward(self, spad: torch.Tensor,
                clean_rgb: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        spad      : (B, T, H, W)     — 3-bit SPAD frames in [0, 1]
        clean_rgb : (B, T, 3, H, W)  — GT colour RGB, required for B/C/E

        Returns (pred, aux_loss) where aux_loss is the offset-fidelity loss
        scalar for condition E during training, else None.
        """
        # Per-frame: PixelUnshuffle → stem → FPM  (shared weights)
        raw_pus_list, feat_list = [], []
        for t in range(self.T):
            raw_t  = self.pus(spad[:, t].unsqueeze(1))   # (B, 4, H/2, W/2)
            feat_t = self.fpm(self.stem_conv(raw_t))      # (B, c1, H/2, W/2)
            raw_pus_list.append(raw_t)
            feat_list.append(feat_t)

        # Dispatch to fusion block
        aux_loss = None
        if self.align_mode in ("raft_warp", "raft_dcn"):
            fused, _ = self.fusion_block(feat_list, raw_pus_list, clean_rgb=clean_rgb)
        elif self.align_mode == "dcn_offset_loss":
            fused, _, aux_loss = self.fusion_block(
                feat_list, raw_pus_list, clean_rgb=clean_rgb)
        else:
            fused, _ = self.fusion_block(feat_list, raw_pus_list)

        # ── FIX 1: REG gate centre anchor = FPM features for ALL conditions ──
        # feat_list[center] is computed identically regardless of align_mode,
        # so using it as the anchor is fair and gives the gate structural context.
        centre_payload = feat_list[self.center]
        fused = self.reg(fused, centre_payload)

        # U-Net
        x, s1 = self.down1(fused)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x      = self.mid(x)
        x      = self.up3(x, s3)
        x      = self.up2(x, s2)
        x      = self.up1(x, s1)

        return torch.clamp(self.head(x), min=0.0), aux_loss


# ─────────────────────────────────────────────────────────────────────────────
# 9.  LOSSES
# ─────────────────────────────────────────────────────────────────────────────
class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, gt):
        return torch.mean(torch.sqrt((pred - gt)**2 + self.eps**2))


def grad_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    def _d(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]
    pdx, pdy = _d(pred); gdx, gdy = _d(gt)
    return F.l1_loss(pdx, gdx) + F.l1_loss(pdy, gdy)


# ─────────────────────────────────────────────────────────────────────────────
# 10.  METRICS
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
# 11.  TRAIN / EVAL
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scaler, criterion,
                    device, epoch, max_steps=0,
                    use_wandb=False, current_step=0):
    model.train()
    total, n  = 0.0, 0
    needs_rgb = model.align_mode in ("raft_warp", "raft_dcn", "dcn_offset_loss")

    pbar = tqdm(loader,
                desc=f"Ep {epoch:03d} [{RUN_LABELS[model.align_mode]}]",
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
            pred_c    = torch.clamp(pred, max=pct99.view(-1,1,1,1) * 1.1)
            main_loss = (criterion(pred_c, gt_s)
                         + 0.1 * grad_loss(pred_c, gt_s)
                         + 0.5 * criterion(_to_01(pred, pct99), gt_01))
            loss = main_loss + (aux_loss if aux_loss is not None else 0.0)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item(); n += 1; current_step += 1
        log_dict = {"train/loss": loss.item(), "train/main_loss": main_loss.item()}
        if aux_loss is not None:
            log_dict["train/offset_fidelity_loss"] = aux_loss.item()
        # Log MCA temperature
        if model.align_mode == "mca":
            tau = model.fusion_block.log_tau.exp().item() + 1e-4
            log_dict["train/mca_tau"] = tau
            pbar.set_postfix(loss=f"{loss.item():.4f}", tau=f"{tau:.3f}")
        else:
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        if use_wandb and WANDB_AVAILABLE:
            wandb.log(log_dict, step=current_step)
        if max_steps > 0 and n >= max_steps:
            break

    return total / max(n, 1), current_step


@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval()
    psnr_vals, ssim_vals = [], []
    needs_rgb = model.align_mode in ("raft_warp", "raft_dcn", "dcn_offset_loss")

    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False,
                                    disable=_TQDM_DISABLE)):
        spad  = batch["spad_mono_seq"].to(device)
        gt_01 = batch["target_01"].unsqueeze(1).to(device)
        pct99 = batch["pct99"].to(device)
        rgb   = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        with autocast("cuda"):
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
    print(f"|  PSNR : {res['psnr']:>8.4f} dB                        |")
    print(f"|  SSIM : {res['ssim']:>8.4f}                            |")
    print(f"+----------------------------------------------+")


# ─────────────────────────────────────────────────────────────────────────────
# 12.  ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Paths
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--test_root", type=str, default="")
    p.add_argument("--ckpt_dir",  type=str, default="./runs/ablation_v2")
    p.add_argument("--ckpt",      type=str, default="")
    p.add_argument("--eval_frac", type=float, default=0.1)

    # Training schedule
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--steps_per_epoch", type=int,   default=2000)
    p.add_argument("--save_every",      type=int,   default=5)
    p.add_argument("--eval_batches",    type=int,   default=16)
    p.add_argument("--batch",           type=int,   default=4)
    p.add_argument("--lr",              type=float, default=2e-4)
    p.add_argument("--workers",         type=int,   default=4)

    # Data
    p.add_argument("--crop",     type=int,   default=256)
    p.add_argument("--img_size", type=int,   default=768)
    p.add_argument("--ppp",      type=float, default=PPP)
    p.add_argument("--bins",     type=int,   default=BINS)
    p.add_argument("--samples_per_scene", type=int, default=1)

    # Model
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)

    # ── Ablation condition ──────────────────────────────────────────────────
    p.add_argument("--align_mode", type=str, default="dcn_raw",
                   choices=QuantaMonoNet.VALID_MODES,
                   help="A=no_align  B=raft_warp  C=raft_dcn  "
                        "D=dcn_raw  E=dcn_offset_loss  F=mca")

    # ── Condition E hyperparameters ─────────────────────────────────────────
    p.add_argument("--offset_loss_t", type=float, default=10.0,
                   help="(E) offset-fidelity tolerance t in pixels "
                        "[Chan et al. default: 10.0]")
    p.add_argument("--offset_loss_lambda", type=float, default=1.0,
                   help="(E) offset-fidelity loss weight λ "
                        "[Chan et al. default: 1.0]")

    # ── Condition F (MCA) hyperparameters ──────────────────────────────────
    p.add_argument("--mca_window_r", type=int, default=2,
                   help="(F) MCA correspondence window radius r "
                        "(window = (2r+1)², default r=2 → 5×5=25 positions). "
                        "Patch SNR = (2r+1)² × per-pixel SNR. "
                        "r=2: 25× boost (SNR≈1.28 at c=0.2, d=1). "
                        "r=3: 49× boost. r=4: 81× boost (higher memory).")
    p.add_argument("--mca_n_iters", type=int, default=1,
                   help="(F) MCA reference refinement iterations K. "
                        "K=1: single-pass with temporal mean reference. "
                        "K=2–3: bootstrapped refinement (cleaner reference). "
                        "Each iteration aligns FPM features and re-averages.")
    p.add_argument("--mca_force_uniform", action="store_true",
                   help="(F) Force uniform correspondence weights (τ→∞). "
                        "Sanity check: should produce spatial average pooling "
                        "within window × temporal average. Performance should "
                        "be similar to or slightly above condition A.")

    # ── Condition G (TMR-DCN) hyperparameters ───────────────────────────
    p.add_argument("--tmr_loo", action="store_true", default=True,
                   help="(G) Leave-one-out reference: when computing offsets "
                        "for frame t, exclude feat_t from the temporal mean. "
                        "Removes self-correlation zero-offset bias. "
                        "Default: True. Disable with --no_tmr_loo.")
    p.add_argument("--no_tmr_loo", dest="tmr_loo", action="store_false")

    # Misc
    p.add_argument("--eval_only",     action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-ablation-v2")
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
# 13.  MAIN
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
        offset_loss_t=args.offset_loss_t,
        offset_loss_lambda=args.offset_loss_lambda,
        mca_window_r=args.mca_window_r,
        mca_n_iters=args.mca_n_iters,
        mca_force_uniform=args.mca_force_uniform,
        tmr_loo=args.tmr_loo,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[model] {run_label}  trainable={n_params:.2f}M")
    if args.align_mode == "mca":
        print(f"[mca]   window_r={args.mca_window_r}  "
              f"win={(2*args.mca_window_r+1)**2}pos  "
              f"n_iters={args.mca_n_iters}  "
              f"force_uniform={args.mca_force_uniform}")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[loaded] {args.ckpt}")

    # ── Eval-only path ─────────────────────────────────────────────────────
    if args.eval_only:
        resolved_test = args.test_root
        if not resolved_test and args.data_root:
            cand = os.path.join(args.data_root, "test")
            resolved_test = cand if os.path.isdir(cand) else ""
        if resolved_test:
            src = build_test_samples(resolved_test)
        else:
            _, src = build_train_eval_samples(
                args.data_root, eval_frac=args.eval_frac, seed=args.seed)
        ds  = QuantaMonoDataset(src, image_size=args.img_size,
                                ppp=args.ppp, bins=args.bins)
        res = evaluate(model, _make_loader(ds, 1, False, args.workers),
                       device, args.eval_batches)
        _print_results(res, f"TEST | {run_label}")
        if use_wandb:
            wandb.log({"eval/psnr": res["psnr"], "eval/ssim": res["ssim"]})
            wandb.finish()
        return

    # ── Training path ──────────────────────────────────────────────────────
    data_train_root = args.data_root
    if os.path.isdir(os.path.join(args.data_root, "train")):
        data_train_root = os.path.join(args.data_root, "train")

    resolved_test_root = args.test_root or (
        os.path.join(args.data_root, "test")
        if args.data_root and os.path.isdir(os.path.join(args.data_root, "test"))
        else "")

    train_samples, eval_samples = build_train_eval_samples(
        data_train_root, eval_frac=args.eval_frac, seed=args.seed)

    effective_sps = args.samples_per_scene
    if args.steps_per_epoch > 0 and len(train_samples) > 0:
        min_sps = math.ceil((args.steps_per_epoch * args.batch) / len(train_samples))
        if effective_sps < min_sps:
            print(f"[auto] samples_per_scene: {effective_sps} → {min_sps}")
            effective_sps = min_sps

    def _ds(samples, aug, random_pick=False):
        return QuantaMonoDataset(
            samples, image_size=args.img_size, ppp=args.ppp, bins=args.bins,
            augment=aug, crop_size=args.crop, seed=args.seed,
            random_pick=random_pick, samples_per_scene=effective_sps)

    train_loader = _make_loader(_ds(train_samples, True, random_pick=True),
                                args.batch, True, args.workers, drop_last=True)
    steps_ep = (args.steps_per_epoch if args.steps_per_epoch > 0
                else len(train_loader))

    test_loader = None
    if eval_samples:
        test_loader = _make_loader(_ds(eval_samples, False), 1, False, args.workers)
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
        extra  = ""
        if model.align_mode == "mca":
            tau = model.fusion_block.log_tau.exp().item() + 1e-4
            extra = f"  τ={tau:.3f}"
        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  "
              f"PSNR={test_psnr:.3f}  SSIM={test_ssim:.4f}  "
              f"lr={lr_now:.1e}  {time.time()-t0:.0f}s{extra}")

        if use_wandb:
            log_d = {"epoch": epoch, "train/loss_epoch": train_loss,
                     "test/psnr": test_psnr, "test/ssim": test_ssim,
                     "train/lr": lr_now}
            if model.align_mode == "mca":
                log_d["train/mca_tau"] = model.fusion_block.log_tau.exp().item() + 1e-4
            wandb.log(log_d, step=global_step)

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{test_psnr:.4f},"
                    f"{test_ssim:.4f},{lr_now:.2e}\n")

        is_best = test_psnr > best_psnr
        if is_best: best_psnr = test_psnr

        state = {"epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(),
                 "best_psnr": best_psnr, "args": vars(args)}
        torch.save(state, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best:
            torch.save(state, os.path.join(args.ckpt_dir, "best_model.pth"))
        elif epoch % args.save_every == 0:
            torch.save(state, os.path.join(args.ckpt_dir, f"epoch_{epoch:04d}.pth"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()