#!/usr/bin/env python3
"""
train_ablation.py  —  Ablation Study for QuantaMonoNet
=======================================================

ABLATION CONDITIONS
===================
  A) No alignment  --align_mode no_align
       T FPM features concatenated and projected. No commitment to any
       displacement field. Surprisingly strong baseline — establishes that
       naive temporal pooling is the floor for all alignment methods.

  B) GT flow warp  --align_mode gt_flow_warp
       Farneback flow from clean GT linear luminance warps raw SPAD pixel
       values at full resolution. Oracle ceiling for ALL warp-based methods
       (QBP, QUIVER style). If B < A, warping is harmful at this photon
       regime regardless of flow quality — the problem is spatial attribution
       of high-variance samples, not the flow estimator.

  C) DCN, feature value path  --align_mode dcn_feat
       FPM-guided DCN where offset AND value paths both use FPM features.
       Isolates whether preserving raw photon statistics in the value path
       specifically matters, vs DCN spatial flexibility in general.

  D) DCN, raw value path  --align_mode dcn_raw  [full method]
       FPM-guided DCN where offset path uses FPM features and value path
       uses raw 1-ch full-resolution SPAD frames, preserving linear Binomial
       statistics.

HYPOTHESIS
==========
  At 3.25 PPP with B=7 bins, SNR_flow < 1 for typical displacements in
  low-contrast regions (from Eq. 9). Even with oracle flow, warping moves
  high-variance Binomial samples (Var = p(1-p)/B ≈ 0.033) to new spatial
  locations without reducing their variance — achieving the same 1/T variance
  reduction as naive pooling while introducing bilinear interpolation artifacts
  at non-integer displacements.

  DCN succeeds not because it aligns frames, but because it routes photon
  evidence in feature space while preserving the raw value path (Condition D
  > C confirms this). The offset path learns a relaxed photon-routing operator
  unconstrained by brightness constancy.

  Expected ranking: D > C > A > B

  Key falsifiable results:
    B < A  →  warping is harmful regardless of flow quality at this PPP
    D > C  →  raw value path preservation specifically matters
    D > A  →  learned photon routing adds value beyond naive pooling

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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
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
PPP      = 3.25   # photons-per-pixel per frame
BINS     = 7      # SPAD quantisation bins (3-bit)

# Run labels for logging — maps align_mode to readable condition name
RUN_LABELS = {
    "no_align"    : "A_no_align",
    "gt_flow_warp": "B_gt_flow_warp",
    "dcn_feat"    : "C_dcn_feat",
    "dcn_raw"     : "D_dcn_raw",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SPAD FORWARD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def simulate_mono(seq_rgb: np.ndarray,
                  ppp: float,
                  bins: int,
                  center_idx: int) -> dict:
    """
    Simulate 3-bit SPAD acquisition from a clean RGB sequence.

    Each pixel y ~ (1/B) * Binomial(B, 1 - exp(-alpha*S/B))
    where S = R_lin + G_lin + B_lin is the linear-light photon sum.

    seq_rgb    : (T, H, W, 3) float32 in [0, 1]
    ppp        : mean photons-per-pixel for the centre frame
    bins       : number of binary sub-exposures combined per output (B=7)
    center_idx : temporal index of reconstruction target
    """
    T, H, W, _ = seq_rgb.shape
    x_lin    = np.power(np.clip(seq_rgb, 0.0, 1.0), 2.2)   # gamma expand
    lum      = x_lin.sum(axis=-1)                           # (T, H, W) linear luma
    mean_lum = np.maximum(lum.mean(), 1e-8)
    alpha    = ppp / mean_lum
    scaled   = x_lin * alpha                                # photon-rate-scaled RGB

    spad_mono = []
    for t in range(T):
        lam = scaled[t].sum(axis=-1)                        # photon rate per pixel
        p   = np.clip(1.0 - np.exp(-lam / float(bins)), 0.0, 1.0)
        spad_mono.append(
            np.random.binomial(n=bins, p=p).astype(np.float32) / bins
        )

    target_scaled = scaled[center_idx].sum(axis=-1).astype(np.float32)
    pct99         = float(np.percentile(target_scaled, 99)) + 1e-8
    target_01     = np.clip(target_scaled / pct99, 0.0, 1.0).astype(np.float32)

    return {
        "spad_mono_seq": np.stack(spad_mono, axis=0),   # (T, H, W)
        "target_scaled": target_scaled,                  # (H, W)
        "target_01"    : target_01,                      # (H, W)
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
    def _imread_silent(p: str):
        devnull_fd    = os.open(os.devnull, os.O_WRONLY)
        old_stderr_fd = os.dup(2)
        try:
            os.dup2(devnull_fd, 2)
            return cv2.imread(p, cv2.IMREAD_COLOR)
        finally:
            os.dup2(old_stderr_fd, 2)
            os.close(old_stderr_fd)
            os.close(devnull_fd)

    bgr = None
    for _ in range(3):
        bgr = _imread_silent(path)
        if bgr is not None:
            break
        time.sleep(0.05)
    if bgr is None:
        raise FileNotFoundError(path)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if h != w:
        sq = min(h, w)
        y0 = (h - sq) // 2
        x0 = (w - sq) // 2
        rgb = rgb[y0:y0 + sq, x0:x0 + sq]
    if rgb.shape[0] != size[1] or rgb.shape[1] != size[0]:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def _augment(seq: np.ndarray, crop: int, rng: random.Random,
             rotate: bool, flip: bool, tflip: bool) -> np.ndarray:
    T, H, W, _ = seq.shape
    if 0 < crop < min(H, W):
        y0  = rng.randint(0, H - crop)
        x0  = rng.randint(0, W - crop)
        seq = seq[:, y0:y0 + crop, x0:x0 + crop, :]
    if rotate and rng.random() < 0.5:
        seq = np.rot90(seq, k=rng.randint(1, 3), axes=(1, 2)).copy()
    if flip:
        if rng.random() < 0.5: seq = seq[:, :, ::-1, :].copy()
        if rng.random() < 0.5: seq = seq[:, ::-1, :, :].copy()
    if tflip and rng.random() < 0.5:
        seq = seq[::-1].copy()
    return seq


def _worker_init_fn(worker_id: int):
    seed = torch.initial_seed() % (2 ** 32)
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
        os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".png")
    )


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
        n_eval     = max(1, min(int(round(len(dirs) * eval_frac)), len(dirs) - 1))
        eval_dirs  = dirs[:n_eval]
        train_dirs = dirs[n_eval:]

    train_samples = [
        Sample(os.path.relpath(d, root_dir), _sorted_pngs(d), HALF_WIN)
        for d in train_dirs
    ]
    eval_samples = [
        Sample(
            os.path.relpath(d, root_dir),
            _sorted_pngs(d)[w * SEQ_LEN:(w + 1) * SEQ_LEN],
            HALF_WIN,
        )
        for d in eval_dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)
    ]
    print(
        f"[split] train_scenes={len(train_dirs)}  eval_scenes={len(eval_dirs)}  "
        f"train_samples={len(train_samples)}  eval_samples={len(eval_samples)}"
    )
    return train_samples, eval_samples


def build_test_samples(test_root: str) -> List[Sample]:
    dirs = _scenes_with_min_pngs(test_root, SEQ_LEN)
    if not dirs:
        raise RuntimeError(f"No scenes under {test_root}")
    samples = [
        Sample(
            os.path.relpath(d, test_root),
            _sorted_pngs(d)[w * SEQ_LEN:(w + 1) * SEQ_LEN],
            HALF_WIN,
        )
        for d in dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)
    ]
    print(f"[test] {len(dirs)} scenes → {len(samples)} samples")
    return samples


class QuantaMonoDataset(Dataset):
    """
    Returns SPAD 3-bit frames and GT clean luminance (for oracle flow).
    The spad_avg_seq field from the original code is dropped — it was only
    needed for the Farneback-on-SPAD modes which are not part of this ablation.
    """

    def __init__(self, samples: List[Sample], image_size: int = 768,
                 ppp: float = PPP, bins: int = BINS, augment: bool = False,
                 crop_size: int = 256, seed: int = 42, random_pick: bool = False,
                 samples_per_scene: int = 1):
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
        return len(self.samples) * self.samples_per_scene if self.random_pick \
               else len(self.samples)

    def _select_paths(self, frame_paths: List[str]) -> Tuple[List[str], int]:
        if self.random_pick and len(frame_paths) >= SEQ_LEN:
            pick = sorted(self.rng.sample(range(len(frame_paths)), SEQ_LEN))
            return [frame_paths[i] for i in pick], HALF_WIN
        return frame_paths[:SEQ_LEN], HALF_WIN

    def _load_seq_with_fallback(self, frame_paths: List[str],
                                size: tuple) -> Tuple[np.ndarray, int]:
        frames, fallback_count = [], 0
        h, w = size[1], size[0]
        for p in frame_paths:
            try:
                fr = _read_rgb(p, size)
            except Exception:
                fallback_count += 1
                fr = frames[-1].copy() if frames else np.zeros((h, w, 3), dtype=np.float32)
            frames.append(fr)
        return np.stack(frames, axis=0), fallback_count

    def __getitem__(self, idx: int) -> dict:
        seq, s = None, None
        for _ in range(20):
            s = self.samples[idx % len(self.samples)] if self.random_pick \
                else self.samples[idx]
            frame_paths, _ = self._select_paths(s.frame_paths)
            sz             = (self.image_size, self.image_size)
            seq_try, n_fb  = self._load_seq_with_fallback(frame_paths, sz)
            if not self.random_pick or n_fb <= 2:
                seq = seq_try
                break
            idx = self.rng.randint(0, len(self.samples) - 1)

        if seq is None:
            raise RuntimeError("Failed to build sample after max retries")

        if self.augment:
            seq = _augment(seq, self.crop_size, self.rng, True, True, True)

        sim = simulate_mono(seq, self.ppp, self.bins, HALF_WIN)

        # GT linear luminance — used for oracle Farneback flow in Condition B
        clean_luma = np.power(np.clip(seq, 0.0, 1.0), 2.2).sum(axis=-1).astype(np.float32)

        return {
            "spad_mono_seq" : torch.from_numpy(sim["spad_mono_seq"]),
            "clean_luma_seq": torch.from_numpy(clean_luma),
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
    """Element-wise product of two channel halves — replaces GELU, no params."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """NAFNet block. β, γ zero-initialised → identity at start of training."""
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_c, ffn_c = c * dw_expand, c * ffn_expand
        self.norm1   = nn.LayerNorm(c)
        self.conv1   = nn.Conv2d(c, dw_c, 1)
        self.dw_conv = nn.Conv2d(dw_c, dw_c, 3, padding=1, groups=dw_c)
        self.sg      = SimpleGate()
        self.sca     = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(dw_c // 2, dw_c // 2, 1))
        self.conv2   = nn.Conv2d(dw_c // 2, c, 1)
        self.beta    = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.norm2   = nn.LayerNorm(c)
        self.conv3   = nn.Conv2d(c, ffn_c, 1)
        self.sg2     = SimpleGate()
        self.conv4   = nn.Conv2d(ffn_c // 2, c, 1)
        self.gamma   = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x   = self.norm1(inp.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x   = self.sg(self.dw_conv(self.conv1(x)))
        x   = x * self.sca(x)
        inp = inp + self.conv2(x) * self.beta
        x   = self.norm2(inp.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        inp = inp + self.conv4(self.sg2(self.conv3(x))) * self.gamma
        return inp


class DownBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, n_blocks: int):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(c_in) for _ in range(n_blocks)])
        self.down   = nn.Sequential(nn.PixelUnshuffle(2),
                                    nn.Conv2d(c_in * 4, c_out, 3, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(x)
        return self.down(x), x   # (downsampled, skip)


class UpBlockAdd(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, n_blocks: int):
        assert c_in == 2 * c_out and c_skip == c_out
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(c_in, c_in * 2, 1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(c_out) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.up(x) + skip)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  REFERENCE ENRICHMENT GATE
# ─────────────────────────────────────────────────────────────────────────────
class ReferenceEnrichmentGate(nn.Module):
    """
    Soft per-pixel blend between temporally fused features and center frame
    anchor. Zero-initialized → equal blend (w=0.5) at start of training,
    stabilising early training across all ablation conditions.
    """
    def __init__(self, c: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c),
            nn.Conv2d(2 * c, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, fused: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.gate(torch.cat([fused, centre], dim=1)))
        return w * fused + (1.0 - w) * centre


# ─────────────────────────────────────────────────────────────────────────────
# 5.  FUSION MODULES
# ─────────────────────────────────────────────────────────────────────────────

class NaiveConcatFusion(nn.Module):
    """
    Condition A — No alignment.
    Concatenate all T FPM features along the channel dimension, project to c1
    with a 1×1 convolution. No displacement field is estimated or applied.
    Center payload for REG: feat_list[center] (FPM features of center frame).
    """
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.proj = nn.Conv2d(T * c1, c1, 1)

    def forward(self, feat_list: List[torch.Tensor],
                raw_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fused = self.proj(torch.cat(feat_list, dim=1))
        return fused, feat_list   # feat_list passed through for REG center anchor


def _farneback_batch(nbr_h: torch.Tensor, ctr_h: torch.Tensor) -> torch.Tensor:
    """
    CPU Farneback optical flow: neighbour → centre at H/2 resolution.
    nbr_h, ctr_h : (B, 1, H/2, W/2) in [0, 1]
    Returns      : (B, 2, H/2, W/2) — (dy, dx) in pixel units
    """
    B      = nbr_h.shape[0]
    dev    = nbr_h.device
    nbr_np = (nbr_h[:, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    ctr_np = (ctr_h[:, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    flows  = []
    for b in range(B):
        f = cv2.calcOpticalFlowFarneback(
            nbr_np[b], ctr_np[b], None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        flows.append(np.stack([
            np.clip(f[:, :, 1], -50, 50),   # dy
            np.clip(f[:, :, 0], -50, 50),   # dx
        ], axis=0))
    return torch.from_numpy(np.stack(flows, 0)).float().to(dev)


class GTFlowWarpFusion(nn.Module):
    """
    Condition B — Oracle ceiling for all warp-based methods.

    GT Farneback flow computed from clean linear luminance warps raw
    SPAD pixel values using bilinear interpolation. This is strictly
    stronger than any learnable flow estimator (QUIVER/QBP style), since the
    flow comes from noise-free ground truth.

    IMPORTANT — warp order:
      grid_sample is applied to raw_list[t] (1-ch full-resolution SPAD frame,
      values in {0, 1/7, ..., 1}) BEFORE raw_expand. This means bilinear
      interpolation acts directly on the quantised photon counts in pixel space,
      which is the physically meaningful operation and the closest analog to
      what QBP and QUIVER do. raw_expand is applied after warping so every
      frame enters pbff in the same c1-dimensional space.

    If this condition underperforms Condition A (no alignment), it proves that
    warping is fundamentally counterproductive at this photon regime — not due
    to flow estimation error, but because bilinear interpolation of quantised
    photon counts introduces spatial artifacts that outweigh correct attribution
    of high-variance Binomial samples.

    Flows are injected via set_flows() before each forward() call.
    Center payload for REG: raw_exp[center] (matches DCN conditions).
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32):
        super().__init__()
        self.T          = T
        self.center     = T // 2
        self.raw_expand = nn.Conv2d(1, c1, 1, bias=False)   # 1-ch full-res SPAD → c1
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self._flows: Optional[torch.Tensor] = None

    def set_flows(self, flows: torch.Tensor):
        """flows: (B, T-1, 2, H/2, W/2)"""
        self._flows = flows

    def forward(self, feat_list: List[torch.Tensor],
                raw_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, _, H, W = raw_list[0].shape

        gy, gx = torch.meshgrid(
            torch.arange(H, device=raw_list[0].device, dtype=raw_list[0].dtype),
            torch.arange(W, device=raw_list[0].device, dtype=raw_list[0].dtype),
            indexing="ij",
        )

        # Step 1: warp raw 1-ch SPAD pixel values first, then project to c1.
        # Bilinear interpolation acts on quantised photon counts {0,1/7,...,1}
        # in pixel space before any learned transformation — this is the
        # physically honest analog of pixel-space warping in QBP/QUIVER.
        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center or self._flows is None:
                # Center frame: no warp, project directly
                aligned.append(self.raw_expand(raw_list[t]))
            else:
                flow = self._flows[:, nbr_idx]              # (B, 2, H, W)
                ny   = (gy + flow[:, 0]) / (H - 1) * 2 - 1
                nx   = (gx + flow[:, 1]) / (W - 1) * 2 - 1
                # Warp raw photon counts first, then project
                warped = F.grid_sample(
                    raw_list[t], torch.stack([nx, ny], dim=-1),
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                )
                aligned.append(self.raw_expand(warped))
                nbr_idx += 1

        self._flows = None

        # aligned[center] is already raw_expand(raw_list[center]) with no warp.
        # Return aligned directly as value_list so the REG center payload
        # (value_list[center]) is consistent with the DCN conditions and avoids
        # a redundant second pass through raw_expand.
        fused = self.pbff(torch.cat(aligned, dim=1))
        return fused, aligned


class FJDDCNFusion(nn.Module):
    """
    Conditions C & D — FPM-Guided Joint Decoupled DCN Fusion.

    JOINT: all T FPM features jointly predict every frame's offsets via a
    shared offset_proj, so the DCN learns from the full temporal context.

    DECOUPLED: offset path and value path are independent.
      - Offset path: always FPM-processed features (both C and D).
      - Value path : FPM features (Condition C) or raw SPAD pixel values (D).

    Condition C (use_raw_value=False):
      Value path uses learned FPM features. Tests whether DCN spatial
      flexibility alone explains the gain over naive pooling.

    Condition D (use_raw_value=True) — full method:
      Value path uses raw 1-ch full-resolution SPAD frames, preserving the
      linear Binomial statistics of the physical SPAD forward model. The DCN
      samples raw photon counts from learned routing locations rather than
      warping them with a fixed displacement field.

    C vs D isolates: does preserving raw photon statistics in the value path
    specifically matter, beyond DCN's spatial flexibility?
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, K: int = 9,
                 use_raw_value: bool = True):
        super().__init__()
        assert c1 % 16 == 0
        self.T             = T
        self.K             = K
        self.c1            = c1
        self.center        = T // 2
        self.use_raw_value = use_raw_value
        self.G_pf          = c1 // 16    # groups per frame
        self.G_total       = T * self.G_pf
        self.Cp            = 16          # channels per group
        self.in_c          = T * c1

        # Offset path — always operates on FPM features
        self.norm_fpm    = nn.LayerNorm(c1)
        self.offset_proj = nn.Sequential(
            nn.Conv2d(self.in_c, self.in_c, 3, padding=1, groups=self.in_c),
            nn.Conv2d(self.in_c, self.G_total * K * 3, 1),   # offsets + modulation
        )
        nn.init.zeros_(self.offset_proj[-1].weight)
        nn.init.zeros_(self.offset_proj[-1].bias)   # zero-init → identity at start

        # Value path — raw expansion only needed for Condition D
        if use_raw_value:
            self.raw_expand = nn.Conv2d(1, c1, 1, bias=False)   # 1-ch full-res SPAD → c1

        self.value_proj = nn.Conv2d(self.in_c, self.in_c, 1, groups=self.G_total)
        self.pbff       = nn.Conv2d(self.in_c, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, self.in_c, 1, 1), 0.1))

        # 3×3 sampling kernel base offsets
        ks = [-1, 0, 1]
        self.register_buffer(
            "_base_grid",
            torch.tensor([[py, px] for py in ks for px in ks], dtype=torch.float32),
        )

    def forward(self, feat_list: List[torch.Tensor],
                raw_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, _, H, W = feat_list[0].shape

        # ── Offset path: joint FPM features ──────────────────────────────────
        normed    = [self.norm_fpm(f.permute(0,2,3,1)).permute(0,3,1,2)
                     for f in feat_list]
        joint_fpm = torch.cat(normed, dim=1)                     # (B, T*c1, H, W)
        pred      = self.offset_proj(joint_fpm)
        offsets   = pred[:, :self.G_total * self.K * 2]          # (B, G*K*2, H, W)
        mod       = torch.sigmoid(pred[:, self.G_total * self.K * 2:])  # (B, G*K, H, W)

        # ── Value path: raw (D) or FPM features (C) ──────────────────────────
        if self.use_raw_value:
            value_list = [self.raw_expand(r) for r in raw_list]
        else:
            value_list = feat_list

        v = self.value_proj(torch.cat(value_list, dim=1))        # (B, T*c1, H, W)

        # ── Deformable sampling ───────────────────────────────────────────────
        gy, gx = torch.meshgrid(
            torch.arange(H, device=v.device, dtype=v.dtype),
            torch.arange(W, device=v.device, dtype=v.dtype),
            indexing="ij",
        )
        base_y = gy.unsqueeze(0) + self._base_grid[:, 0].view(self.K, 1, 1)
        base_x = gx.unsqueeze(0) + self._base_grid[:, 1].view(self.K, 1, 1)

        group_outs = []
        for g in range(self.G_total):
            o_g = offsets[:, g*self.K*2 : (g+1)*self.K*2].view(B, self.K, 2, H, W)
            m_g = mod    [:, g*self.K   : (g+1)*self.K  ]        # (B, K, H, W)
            v_g = v      [:, g*self.Cp  : (g+1)*self.Cp ]        # (B, Cp, H, W)

            ny    = (base_y.unsqueeze(0) + o_g[:, :, 0]) / (H - 1) * 2 - 1
            nx    = (base_x.unsqueeze(0) + o_g[:, :, 1]) / (W - 1) * 2 - 1
            v_rep = v_g.unsqueeze(1).expand(-1, self.K, -1, -1, -1) \
                       .reshape(B * self.K, self.Cp, H, W)
            grid  = torch.stack([nx, ny], dim=-1).reshape(B * self.K, H, W, 2)

            samp = F.grid_sample(
                v_rep, grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).view(B, self.K, self.Cp, H, W)

            group_outs.append((m_g.unsqueeze(2) * samp).sum(dim=1))

        aligned        = torch.cat(group_outs, dim=1)             # (B, T*c1, H, W)
        center_v       = value_list[self.center]
        fused          = center_v + self.pbff(aligned * self.beta)
        return fused, value_list


# ─────────────────────────────────────────────────────────────────────────────
# 6.  GT FLOW COMPUTATION  (Condition B only)
# ─────────────────────────────────────────────────────────────────────────────
def _compute_gt_flows(clean_luma: torch.Tensor,
                      center    : int) -> torch.Tensor:
    """
    Compute Farneback optical flow at full H×W resolution from GT clean
    linear luminance. No PixelUnshuffle — flow and warp both operate in
    original pixel space, consistent with QBP/QUIVER operating scale.

    clean_luma : (B, T, H, W) — noise-free linear luma from the simulator
    Returns    : (B, T-1, 2, H, W) stacked flows for non-centre frames

    Normalised per-frame to [0, 1] before Farneback so brightness scale
    differences across frames don't corrupt flow estimation.
    """
    B, T, H, W = clean_luma.shape

    # Per-frame normalisation to [0, 1] for Farneback
    flat = clean_luma.reshape(B, T, -1)
    p99  = flat.quantile(0.99, dim=2).clamp(min=1e-8)          # (B, T)
    norm = (clean_luma / p99[:, :, None, None]).clamp(0, 1)    # (B, T, H, W)

    ctr = norm[:, center].unsqueeze(1)                         # (B, 1, H, W)

    flows = []
    for t in range(T):
        if t == center:
            continue
        nbr = norm[:, t].unsqueeze(1)                          # (B, 1, H, W)
        flows.append(_farneback_batch(nbr, ctr))               # (B, 2, H, W)

    return torch.stack(flows, dim=1)                           # (B, T-1, 2, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):
    """
    QuantaMonoNet with four ablation-ready alignment modes.

    All modes share the same NAFNet encoder-decoder backbone and
    ReferenceEnrichmentGate. Only the fusion block differs, enabling
    a controlled comparison of alignment strategies under identical
    reconstruction capacity.

    Modes:
      no_align     — Condition A
      gt_flow_warp — Condition B
      dcn_feat     — Condition C
      dcn_raw      — Condition D (full method)
    """
    VALID_MODES = ("no_align", "gt_flow_warp", "dcn_feat", "dcn_raw")

    def __init__(self, T: int = SEQ_LEN, base_c: int = 32,
                 n_blocks: int = 2, n_fpm: int = 2,
                 align_mode: str = "dcn_raw"):
        super().__init__()
        assert base_c % 16 == 0, "base_c must be divisible by 16 (DCN group constraint)"
        assert align_mode in self.VALID_MODES, f"Unknown align_mode: {align_mode}"

        self.T          = T
        self.center     = T // 2
        self.align_mode = align_mode

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8

        # Shared stem + FPM across all conditions.
        # Input is 1-channel raw SPAD frame at full H×W resolution.
        self.stem_conv = nn.Conv2d(1, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        # Condition-specific fusion block
        if align_mode == "no_align":
            self.fusion_block = NaiveConcatFusion(T, c1)
        elif align_mode == "gt_flow_warp":
            self.fusion_block = GTFlowWarpFusion(T, c1)
        elif align_mode == "dcn_feat":
            self.fusion_block = FJDDCNFusion(T, c1, use_raw_value=False)
        elif align_mode == "dcn_raw":
            self.fusion_block = FJDDCNFusion(T, c1, use_raw_value=True)

        # Shared REG blends fused temporal features with center frame anchor
        self.reg = ReferenceEnrichmentGate(c1)

        # Shared NAFNet encoder-decoder
        self.down1 = DownBlock(c1, c2, n_blocks)
        self.down2 = DownBlock(c2, c3, n_blocks)
        self.down3 = DownBlock(c3, c4, n_blocks)
        self.mid   = nn.Sequential(*[NAFBlock(c4) for _ in range(n_blocks * 2)])
        self.up3   = UpBlockAdd(c4, c3, c3, n_blocks)
        self.up2   = UpBlockAdd(c3, c2, c2, n_blocks)
        self.up1   = UpBlockAdd(c2, c1, c1, n_blocks)

        # No PixelShuffle here — UNet runs at native H×W resolution.
        # (PixelUnshuffle was removed from the stem; PixelShuffle in the head
        # would double spatial dims to 2H×2W, mismatching the H×W GT target.)
        self.head = nn.Conv2d(c1, 1, 3, padding=1)

    def forward(self, spad: torch.Tensor,
                gt_flows: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        spad     : (B, T, H, W) — 3-bit SPAD frames in [0, 1]
        gt_flows : (B, T-1, 2, H, W) — required for gt_flow_warp only,
                   computed at full pixel resolution from GT clean luminance
        Returns  : (B, 1, H, W) — reconstructed linear-light luma >= 0
        """
        raw_list, feat_list = [], []
        for t in range(self.T):
            raw_t  = spad[:, t].unsqueeze(1)              # (B, 1, H, W) — full res
            feat_t = self.fpm(self.stem_conv(raw_t))      # (B, c1, H, W)
            raw_list.append(raw_t)
            feat_list.append(feat_t)

        if self.align_mode == "no_align":
            fused, value_list  = self.fusion_block(feat_list, raw_list)
            center_payload     = value_list[self.center]     # FPM features

        elif self.align_mode == "gt_flow_warp":
            if gt_flows is not None:
                self.fusion_block.set_flows(gt_flows)
            fused, value_list  = self.fusion_block(feat_list, raw_list)
            center_payload     = value_list[self.center]     # raw_exp[center]

        else:  # dcn_feat or dcn_raw
            fused, value_list  = self.fusion_block(feat_list, raw_list)
            center_payload     = value_list[self.center]     # feat or raw_exp

        fused = self.reg(fused, center_payload)

        x, s1 = self.down1(fused)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x      = self.mid(x)
        x      = self.up3(x, s3)
        x      = self.up2(x, s2)
        x      = self.up1(x, s1)
        return torch.clamp(self.head(x), min=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 8.  LOSSES
# ─────────────────────────────────────────────────────────────────────────────
class CharbonnierLoss(nn.Module):
    """sqrt((pred-gt)² + ε²) — smooth L1, robust near zero photon counts."""
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - gt) ** 2 + self.eps ** 2))


def grad_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """L1 on finite differences — encourages sharp edges."""
    def _d(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]
    pdx, pdy = _d(pred); gdx, gdy = _d(gt)
    return F.l1_loss(pdx, gdx) + F.l1_loss(pdy, gdy)


# ─────────────────────────────────────────────────────────────────────────────
# 9.  METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_psnr(pred: torch.Tensor, gt: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, gt).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(max_val ** 2 / mse)


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(pred, gt, data_range=1.0))


def _safe_mean(lst: list) -> float:
    return float(np.mean(lst)) if lst else float("nan")


def _to_01(raw: torch.Tensor, pct99: torch.Tensor) -> torch.Tensor:
    return torch.clamp(raw / (pct99.view(-1,1,1,1).to(raw.device) + 1e-8), 0., 1.)


# ─────────────────────────────────────────────────────────────────────────────
# 10.  TRAIN / EVAL
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model       : QuantaMonoNet,
    loader      : DataLoader,
    optimizer   : torch.optim.Optimizer,
    scaler      : GradScaler,
    criterion   : CharbonnierLoss,
    device      : torch.device,
    epoch       : int,
    max_steps   : int  = 0,
    use_wandb   : bool = False,
    current_step: int  = 0,
) -> Tuple[float, int]:
    model.train()
    needs_gt_flow = (model.align_mode == "gt_flow_warp")
    total, n = 0.0, 0

    pbar = tqdm(
        loader, desc=f"Ep {epoch:03d} [{RUN_LABELS[model.align_mode]}]",
        leave=False, disable=_TQDM_DISABLE,
        total=max_steps if max_steps > 0 else len(loader),
    )

    for batch in pbar:
        spad       = batch["spad_mono_seq"].to(device)
        clean_luma = batch["clean_luma_seq"].to(device)
        gt_s       = batch["target_scaled"].unsqueeze(1).to(device)
        gt_01      = batch["target_01"].unsqueeze(1).to(device)
        pct99      = batch["pct99"].to(device)

        gt_flows = None
        if needs_gt_flow:
            # Computed on CPU (Farneback); outside autocast; full H×W resolution
            gt_flows = _compute_gt_flows(clean_luma, model.center)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda"):
            pred     = model(spad, gt_flows=gt_flows)
            pred_c   = torch.clamp(pred, max=pct99.view(-1,1,1,1) * 1.1)
            loss     = (criterion(pred_c, gt_s)
                        + 0.1 * grad_loss(pred_c, gt_s)
                        + 0.5 * criterion(_to_01(pred, pct99), gt_01))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item(); n += 1; current_step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if use_wandb and WANDB_AVAILABLE:
            wandb.log({"train/loss": loss.item()}, step=current_step)

        if max_steps > 0 and n >= max_steps:
            break

    return total / max(n, 1), current_step


@torch.no_grad()
def evaluate(model: QuantaMonoNet, loader: DataLoader,
             device: torch.device, max_batches: int = 0) -> dict:
    model.eval()
    psnr_vals, ssim_vals = [], []

    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False,
                                    disable=_TQDM_DISABLE)):
        spad       = batch["spad_mono_seq"].to(device)
        clean_luma = batch["clean_luma_seq"].to(device)
        gt_01      = batch["target_01"].unsqueeze(1).to(device)
        pct99      = batch["pct99"].to(device)

        gt_flows = None
        if model.align_mode == "gt_flow_warp":
            gt_flows = _compute_gt_flows(clean_luma, model.center)

        with autocast("cuda"):
            pred = model(spad, gt_flows=gt_flows)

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


def _print_results(res: dict, split: str = "EVAL"):
    print(f"\n+----------------------------------------------+")
    print(f"|  {split:<44s}|")
    print(f"|  PSNR  :  {res['psnr']:>7.4f} dB                       |")
    print(f"|  SSIM  :  {res['ssim']:>7.4f}                          |")
    print(f"+----------------------------------------------+")


@torch.no_grad()
def log_viz_wandb(model: QuantaMonoNet, loader: DataLoader,
                  device: torch.device, epoch: int,
                  global_step: int, n_images: int = 4):
    """Log [SPAD centre | Prediction | GT] grid to wandb."""
    model.eval()
    panels: List[np.ndarray] = []

    for batch in loader:
        if len(panels) >= n_images:
            break
        spad       = batch["spad_mono_seq"].to(device)
        clean_luma = batch["clean_luma_seq"].to(device)
        gt_01      = batch["target_01"].unsqueeze(1).to(device)
        pct99      = batch["pct99"].to(device)

        gt_flows = None
        if model.align_mode == "gt_flow_warp":
            gt_flows = _compute_gt_flows(clean_luma, model.center)

        with autocast("cuda"):
            pred = model(spad, gt_flows=gt_flows)

        p01 = _to_01(pred, pct99)
        for b in range(spad.shape[0]):
            if len(panels) >= n_images:
                break
            spad_c = spad[b, model.center].float().cpu().numpy()
            pred_c = p01 [b, 0          ].float().cpu().numpy()
            gt_c   = gt_01[b, 0         ].float().cpu().numpy()
            sep    = np.full((spad_c.shape[0], 2), 0.5, dtype=np.float32)
            panels.append(np.concatenate([spad_c, sep, pred_c, sep, gt_c], axis=1))

    if not panels:
        return

    hsep = np.full((4, panels[0].shape[1]), 0.5, dtype=np.float32)
    rows = []
    for i, p in enumerate(panels):
        rows.append(p)
        if i < len(panels) - 1:
            rows.append(hsep)
    grid    = np.concatenate(rows, axis=0)
    grid_u8 = (np.clip(grid, 0, 1) * 255).astype(np.uint8)
    wandb.log(
        {"viz/samples": wandb.Image(grid_u8,
                                    caption=f"SPAD | Pred | GT  (ep {epoch})")},
        step=global_step,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 11.  ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Ablation Study — QuantaMonoNet Alignment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Paths
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--test_root", type=str, default="")
    p.add_argument("--ckpt_dir",  type=str, default="./runs/ablation")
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
    p.add_argument("--crop",             type=int,   default=256)
    p.add_argument("--img_size",         type=int,   default=768)
    p.add_argument("--ppp",              type=float, default=PPP)
    p.add_argument("--bins",             type=int,   default=BINS)
    p.add_argument("--samples_per_scene",type=int,   default=1)

    # Architecture
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)

    # Ablation condition
    p.add_argument(
        "--align_mode", type=str, default="dcn_raw",
        choices=QuantaMonoNet.VALID_MODES,
        help=(
            "no_align     = A: naive concat, no displacement commitment\n"
            "gt_flow_warp = B: oracle GT Farneback warp (warp ceiling)\n"
            "dcn_feat     = C: DCN with FPM feature value path\n"
            "dcn_raw      = D: DCN with raw full-res SPAD pixel value path [full method]"
        ),
    )

    # Logging
    p.add_argument("--eval_only",     action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-ablation")
    p.add_argument("--wandb_run",     type=str, default="")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--viz_every",     type=int, default=10,
                   help="Log sample images to wandb every N epochs (0=disable)")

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
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[model] {run_label}  base_c={args.base_c}  n_blocks={args.n_blocks}  "
          f"n_fpm={args.n_fpm}  trainable={n_params:.2f}M")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[loaded] {args.ckpt}")

    # Resolve data roots
    data_train_root = args.data_root
    if os.path.isdir(os.path.join(args.data_root, "train")):
        data_train_root = os.path.join(args.data_root, "train")

    resolved_test_root = args.test_root or (
        os.path.join(args.data_root, "test")
        if args.data_root and os.path.isdir(os.path.join(args.data_root, "test"))
        else ""
    )

    train_samples, eval_samples = build_train_eval_samples(
        data_train_root, eval_frac=args.eval_frac, seed=args.seed)

    # Auto-scale samples_per_scene to satisfy steps_per_epoch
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
            random_pick=random_pick, samples_per_scene=effective_sps,
        )

    if args.eval_only:
        src = build_test_samples(resolved_test_root) if resolved_test_root \
              else eval_samples
        res = evaluate(
            model,
            _make_loader(_ds(src, False), 1, False, args.workers),
            device, args.eval_batches,
        )
        _print_results(res, f"TEST | {run_label}")
        if use_wandb:
            wandb.log({"eval/psnr": res["psnr"], "eval/ssim": res["ssim"]})
            wandb.finish()
        return

    train_loader = _make_loader(
        _ds(train_samples, True, random_pick=True),
        args.batch, True, args.workers, drop_last=True,
    )
    steps_ep = args.steps_per_epoch if args.steps_per_epoch > 0 else len(train_loader)

    test_loader = None
    if eval_samples:
        test_loader = _make_loader(_ds(eval_samples, False), 1, False, args.workers)
    elif resolved_test_root:
        test_loader = _make_loader(
            _ds(build_test_samples(resolved_test_root), False), 1, False, args.workers)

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
            use_wandb=use_wandb, current_step=global_step,
        )
        scheduler.step()

        test_psnr = test_ssim = float("nan")
        if test_loader is not None:
            res = evaluate(model, test_loader, device, args.eval_batches)
            test_psnr, test_ssim = res["psnr"], res["ssim"]

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  PSNR={test_psnr:.3f}  "
              f"SSIM={test_ssim:.4f}  lr={lr_now:.1e}  {time.time()-t0:.0f}s")

        if use_wandb:
            wandb.log({
                "epoch"            : epoch,
                "train/loss_epoch" : train_loss,
                "test/psnr"        : test_psnr,
                "test/ssim"        : test_ssim,
                "train/lr"         : lr_now,
            }, step=global_step)
            if args.viz_every > 0 and epoch % args.viz_every == 0 and test_loader:
                log_viz_wandb(model, test_loader, device, epoch, global_step)

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{test_psnr:.4f},"
                    f"{test_ssim:.4f},{lr_now:.2e}\n")

        is_best = test_psnr > best_psnr
        if is_best:
            best_psnr = test_psnr

        state = {
            "epoch"    : epoch,
            "model"    : model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_psnr": best_psnr,
            "args"     : vars(args),
        }
        torch.save(state, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best:
            torch.save(state, os.path.join(args.ckpt_dir, "best_model.pth"))
        elif epoch % args.save_every == 0:
            torch.save(state, os.path.join(args.ckpt_dir, f"epoch_{epoch:04d}.pth"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()