#!/usr/bin/env python3
"""
train_ablation.py  —  Optical Flow Ablation for QuantaMonoNet
==============================================================

NEW ABLATION TABLE
==================
  C2) Decoupled warping with GT optical flow (upper ceiling):
       --align_mode gt_flow_warp
       Farneback flow from clean GT luminance → warp raw PixelUnshuffle values.

  C3) Decoupled warping with pre-denoised optical flow:
       --align_mode denoised_flow_warp --sf_ckpt <path/to/A_single/best.pth>
       Frozen single-frame NAFNet denoises all 11 SPAD frames → Farneback
       flow → warp raw PixelUnshuffle values.

  D)  Unbounded DCN (already run in previous ablation — included for reference):
       --align_mode dcn --lambda_offset 0.0

  E)  DCN + offset fidelity loss supervised by GT optical flow:
       --align_mode dcn --lambda_offset 1.0
       Flow supervision from Farneback on clean GT luminance (NOT noisy SPAD).

CONSTANT RUN SETTINGS (match previous ablations)
=================================================
  --epochs 100 --steps_per_epoch 2000 --batch 4 --lr 2e-4
  --base_c 32 --n_blocks 2 --n_fpm 2 --crop 256 --img_size 768
  --workers 4 --eval_frac 0.1 --seed 42

DESIGN PRINCIPLE: DECOUPLED WARPING
=====================================
  "Decoupled" means the flow/offset source and the value source are
  independent paths:
    Flow/offset source : GT Farneback (C2) | denoiser Farneback (C3) | learned DCN (D,E)
    Value source       : raw PixelUnshuffle → raw_expand (same across C2/C3/D/E)

  This contrasts with FlowFusion (old AblC) which warps FPM *features*,
  conflating alignment quality with feature representation quality.

INHERITED FIXES (from train_burst.py)
======================================
  All 10 fixes from the reference implementation are preserved. The only new
  code is:
    1. DecoupledFlowWarpFusion  (new fusion class for C2/C3)
    2. gt_flow_warp / denoised_flow_warp modes in QuantaMonoNet
    3. Updated train/eval loops to inject GT flows for C2 and E modes
"""

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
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

# Disable tqdm progress bars when stdout/stderr is not a TTY (e.g. nohup log
# files).  Epoch summaries via print() are unaffected and remain readable.
_TQDM_DISABLE = not sys.stderr.isatty()

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SEQ_LEN  = 11
HALF_WIN = SEQ_LEN // 2
PPP      = 3.25   # photons-per-pixel per frame
BINS     = 7      # SPAD quantisation bins (3-bit)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SPAD FORWARD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def simulate_mono(seq_rgb: np.ndarray,
                  ppp: float,
                  bins: int,
                  center_idx: int) -> dict:
    """
    Simulate monochrome SPAD acquisition from an RGB sequence.

    seq_rgb    : (T, H, W, 3) float32 in [0, 1]
    ppp        : mean photons-per-pixel for the centre frame
    bins       : number of binary SPAD frames combined per output bin
    center_idx : temporal index of reconstruction target

    Returns dict with spad_mono_seq, target_scaled, target_01,
    gain_center, pct99.
    """
    T, H, W, _ = seq_rgb.shape
    x_lin    = np.power(np.clip(seq_rgb, 0.0, 1.0), 2.2)          # gamma expand
    lum      = x_lin.sum(axis=-1)
    mean_lum = np.maximum(lum.mean(), 1e-8)
    alpha    = ppp / mean_lum
    scaled   = x_lin * alpha
    gain_center = float(alpha)

    spad_mono = []
    for t in range(T):
        lam = scaled[t].sum(axis=-1)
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
        "gain_center"  : gain_center,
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
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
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
    # Center-crop to square BEFORE resizing to avoid aspect-ratio distortion.
    # Widescreen frames (e.g. 512×1024) must not be squished to a square —
    # that distorts optical flow statistics and scene geometry.
    h, w = rgb.shape[:2]
    if h != w:
        sq = min(h, w)
        y0 = (h - sq) // 2
        x0 = (w - sq) // 2
        rgb = rgb[y0:y0 + sq, x0:x0 + sq]
    if rgb.shape[0] != size[1] or rgb.shape[1] != size[0]:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def _augment(seq   : np.ndarray,
             crop  : int,
             rng   : random.Random,
             rotate: bool,
             flip  : bool,
             tflip : bool) -> np.ndarray:
    """Spatial and temporal augmentation on (T, H, W, C)."""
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
    """Re-seed each DataLoader worker independently (FIX 3)."""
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


def build_train_eval_samples(root_dir  : str,
                              eval_frac : float = 0.1,
                              seed      : int   = 42,
                              min_frames: int   = SEQ_LEN):
    """Scene-level train/eval split. Returns (train_samples, eval_samples)."""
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
    eval_samples  = [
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
    SPAD dataset returning full SEQ_LEN frames plus GT luminance for flow
    supervision.  num_input_frames only slices what the model sees; GT luma
    always contains SEQ_LEN frames.
    """

    def __init__(
        self,
        samples          : List[Sample],
        image_size       : int   = 768,
        ppp              : float = PPP,
        bins             : int   = BINS,
        augment          : bool  = False,
        crop_size        : int   = 256,
        seed             : int   = 42,
        random_pick      : bool  = False,
        samples_per_scene: int   = 1,
        num_input_frames : int   = SEQ_LEN,
    ):
        self.samples           = samples
        self.image_size        = image_size
        self.ppp               = ppp
        self.bins              = bins
        self.augment           = augment
        self.crop_size         = crop_size
        self.random_pick       = random_pick
        self.samples_per_scene = max(1, int(samples_per_scene))
        self.num_input_frames  = num_input_frames
        self.rng               = random.Random(seed)

    def __len__(self) -> int:
        if self.random_pick:
            return len(self.samples) * self.samples_per_scene
        return len(self.samples)

    def _select_paths(self, frame_paths: List[str]) -> Tuple[List[str], int]:
        if self.random_pick and len(frame_paths) >= SEQ_LEN:
            pick = sorted(self.rng.sample(range(len(frame_paths)), SEQ_LEN))
            return [frame_paths[i] for i in pick], HALF_WIN
        return frame_paths[:SEQ_LEN], HALF_WIN

    def _load_seq_with_fallback(self, frame_paths: List[str], size: tuple) -> Tuple[np.ndarray, int]:
        frames = []
        fallback_count = 0
        h, w = size[1], size[0]
        for p in frame_paths:
            try:
                fr = _read_rgb(p, size)
            except Exception:
                fallback_count += 1
                if frames:
                    fr = frames[-1].copy()
                else:
                    fr = np.zeros((h, w, 3), dtype=np.float32)
            frames.append(fr)
        return np.stack(frames, axis=0), fallback_count

    def __getitem__(self, idx: int) -> dict:
        max_tries = 20
        last_err  = None
        seq       = None
        center_idx = HALF_WIN
        s = None
        for _ in range(max_tries):
            s = self.samples[idx % len(self.samples)] if self.random_pick else self.samples[idx]
            frame_paths, center_idx = self._select_paths(s.frame_paths)
            sz  = (self.image_size, self.image_size)
            seq_try, n_fallback = self._load_seq_with_fallback(frame_paths, sz)

            if not self.random_pick:
                seq = seq_try
                break
            if n_fallback <= 2:
                seq = seq_try
                break
            last_err = RuntimeError(f"fallback_frames={n_fallback}")
            idx = self.rng.randint(0, len(self.samples) - 1)

        if seq is None:
            raise RuntimeError(f"Failed to build sample after {max_tries} retries: {last_err}")

        if self.augment:
            seq = _augment(seq, self.crop_size, self.rng, True, True, True)

        sim  = simulate_mono(seq, self.ppp, self.bins, center_idx)
        spad = sim["spad_mono_seq"]   # (T, H, W)
        T    = spad.shape[0]

        avg = np.zeros_like(spad)
        for t in range(T):
            lo = max(0, t - 2); hi = min(T, t + 3)
            avg[t] = spad[lo:hi].mean(axis=0)

        # GT linear luminance — full SEQ_LEN, always, for flow supervision
        clean_luma = np.power(np.clip(seq, 0.0, 1.0), 2.2).sum(axis=-1)  # (T,H,W)

        if self.num_input_frames == 1:
            spad_out = spad[center_idx:center_idx + 1]
            avg_out  = avg [center_idx:center_idx + 1]
        else:
            spad_out = spad
            avg_out  = avg

        return {
            "spad_mono_seq"  : torch.from_numpy(spad_out.astype(np.float32)),
            "spad_avg_seq"   : torch.from_numpy(avg_out.astype(np.float32)),
            "clean_luma_seq" : torch.from_numpy(clean_luma.astype(np.float32)),
            "target_scaled"  : torch.from_numpy(sim["target_scaled"]),
            "target_01"      : torch.from_numpy(sim["target_01"]),
            "gain_center"    : torch.tensor(sim["gain_center"], dtype=torch.float32),
            "pct99"          : torch.tensor(sim["pct99"],       dtype=torch.float32),
            "scene"          : s.scene_key,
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
    """
    NAFNet block (Chen et al., ECCV 2022).
    β, γ zero-initialised → identity at start of training.
    """
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_c  = c * dw_expand
        ffn_c = c * ffn_expand

        self.norm1   = nn.LayerNorm(c)
        self.conv1   = nn.Conv2d(c, dw_c, 1)
        self.dw_conv = nn.Conv2d(dw_c, dw_c, 3, padding=1, groups=dw_c)
        self.sg      = SimpleGate()
        self.sca     = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_c // 2, dw_c // 2, 1),
        )
        self.conv2   = nn.Conv2d(dw_c // 2, c, 1)
        self.beta    = nn.Parameter(torch.zeros(1, c, 1, 1))

        self.norm2   = nn.LayerNorm(c)
        self.conv3   = nn.Conv2d(c, ffn_c, 1)
        self.sg2     = SimpleGate()
        self.conv4   = nn.Conv2d(ffn_c // 2, c, 1)
        self.gamma   = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x   = self.norm1(inp.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x   = self.dw_conv(self.conv1(x))
        x   = self.sg(x)
        x   = x * self.sca(x)
        inp = inp + self.conv2(x) * self.beta

        x   = self.norm2(inp.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        inp = inp + self.conv4(self.sg2(self.conv3(x))) * self.gamma
        return inp


class DownBlock(nn.Module):
    """N NAFBlocks then lossless PixelUnshuffle(2) downsampling."""
    def __init__(self, c_in: int, c_out: int, n_blocks: int):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(c_in) for _ in range(n_blocks)])
        self.down   = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(c_in * 4, c_out, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x    = self.blocks(x)
        skip = x
        return self.down(x), skip


class UpBlockAdd(nn.Module):
    """PixelShuffle(2) upsample → add skip → N NAFBlocks."""
    def __init__(self, c_in: int, c_skip: int, c_out: int, n_blocks: int):
        assert c_in == 2 * c_out and c_skip == c_out
        super().__init__()
        self.up     = nn.Sequential(
            nn.Conv2d(c_in, c_in * 2, 1),
            nn.PixelShuffle(2),
        )
        self.blocks = nn.Sequential(*[NAFBlock(c_out) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.up(x) + skip)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  REFERENCE ENRICHMENT GATE
# ─────────────────────────────────────────────────────────────────────────────
class ReferenceEnrichmentGate(nn.Module):
    """
    Per-pixel soft blend between fused and centre-frame features:
        w   = σ( DW(cat[fused, centre]) )
        out = w·fused + (1-w)·centre
    Zero-init → w=0.5 at start.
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

class SingleFrameIdentity(nn.Module):
    """AblA — single-frame, no temporal context. Returns post-FPM centre feat."""
    def forward(self, feat_list: List[torch.Tensor],
                      raw_list : List[torch.Tensor]) -> torch.Tensor:
        return feat_list[0]


class NaiveConcatFusion(nn.Module):
    """AblB — concatenate all T FPM features, 1×1 project to c1."""
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.pbff = nn.Conv2d(T * c1, c1, 1)

    def forward(self, feat_list: List[torch.Tensor],
                      raw_list : List[torch.Tensor] = None) -> torch.Tensor:
        return self.pbff(torch.cat(feat_list, dim=1))


def _farneback_batch(nbr_h: torch.Tensor,
                     ctr_h: torch.Tensor) -> torch.Tensor:
    """
    CPU Farneback optical flow: neighbour → centre at H/2 resolution.
    Inputs at H/2 via PixelUnshuffle (FIX 2).

    nbr_h, ctr_h : (B, 1, H/2, W/2) in [0, 1]
    Returns      : (B, 2, H/2, W/2) — (dy, dx) in pixel units
    """
    B, _, H, W = nbr_h.shape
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


class FlowFusion(nn.Module):
    """
    AblC — warp FPM *features* with Farneback flow at H/2 scale.
    Flows injected via set_flows() before each forward() call.
    """
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.T      = T
        self.center = T // 2
        self.pbff   = nn.Conv2d(T * c1, c1, 1)
        self._flows : Optional[torch.Tensor] = None

    def set_flows(self, flows: torch.Tensor):
        """flows: (B, T-1, 2, H/2, W/2)"""
        self._flows = flows

    def forward(self, feat_list: List[torch.Tensor],
                      raw_list : List[torch.Tensor] = None) -> torch.Tensor:
        B, C, H, W = feat_list[0].shape
        gy     = torch.arange(H, device=feat_list[0].device, dtype=feat_list[0].dtype)
        gx     = torch.arange(W, device=feat_list[0].device, dtype=feat_list[0].dtype)
        gy, gx = torch.meshgrid(gy, gx, indexing="ij")

        aligned = []
        nbr_idx = 0
        for t, feat in enumerate(feat_list):
            if t == self.center or self._flows is None:
                aligned.append(feat)
            else:
                flow = self._flows[:, nbr_idx]
                ny   = (gy + flow[:, 0]) / (H - 1) * 2 - 1
                nx   = (gx + flow[:, 1]) / (W - 1) * 2 - 1
                aligned.append(F.grid_sample(
                    feat, torch.stack([nx, ny], dim=-1),
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                ))
                nbr_idx += 1

        self._flows = None
        return self.pbff(torch.cat(aligned, dim=1))


class DecoupledFlowWarpFusion(nn.Module):
    """
    NEW — Decoupled Flow-Warp Fusion (ablation C2 / C3).

    DECOUPLED: optical flow is provided externally (GT clean-luma Farneback
    for C2, or pre-denoised-SPAD Farneback for C3). Raw PixelUnshuffle
    values are warped — NOT FPM features.  This matches the value path of
    FJDDCNFusion so comparisons are fair: only the offset source changes.

    Interface mirrors FJDDCNFusion:
      - set_flows(flows) injects (B, T-1, 2, H/2, W/2) before forward()
      - forward() returns (fused, raw_exp)  [same tuple as DCN]
      - center_payload = raw_exp[center]   [same as DCN]
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32):
        super().__init__()
        self.T      = T
        self.center = T // 2
        # Same raw_expand as FJDDCNFusion for a fair comparison
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self._flows: Optional[torch.Tensor] = None

    def set_flows(self, flows: torch.Tensor):
        """flows: (B, T-1, 2, H/2, W/2)"""
        self._flows = flows

    def forward(
        self,
        feat_list: List[torch.Tensor],   # unused for warping; kept for API compat
        raw_list : List[torch.Tensor],   # (B, 4, H/2, W/2) per frame
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, _, H, W = raw_list[0].shape

        # Expand 4-ch raw to c1 (same projection as FJDDCNFusion.raw_expand)
        raw_exp = [self.raw_expand(r) for r in raw_list]

        # Base coordinate grid
        gy     = torch.arange(H, device=raw_exp[0].device, dtype=raw_exp[0].dtype)
        gx     = torch.arange(W, device=raw_exp[0].device, dtype=raw_exp[0].dtype)
        gy, gx = torch.meshgrid(gy, gx, indexing="ij")

        aligned = []
        nbr_idx = 0
        for t in range(self.T):
            if t == self.center or self._flows is None:
                aligned.append(raw_exp[t])
            else:
                flow = self._flows[:, nbr_idx]   # (B, 2, H, W)
                ny   = (gy + flow[:, 0]) / (H - 1) * 2 - 1
                nx   = (gx + flow[:, 1]) / (W - 1) * 2 - 1
                aligned.append(F.grid_sample(
                    raw_exp[t], torch.stack([nx, ny], dim=-1),
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                ))
                nbr_idx += 1

        self._flows = None
        fused = self.pbff(torch.cat(aligned, dim=1))
        return fused, raw_exp


class FJDDCNFusion(nn.Module):
    """
    Ablations D & E — FPM-Guided Joint Decoupled DCN Fusion.

    JOINT: all T FPM features together predict every frame's offsets.
    DECOUPLED: FPM → offsets;  raw PixelUnshuffle → sampled values.
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, K: int = 9):
        super().__init__()
        assert c1 % 16 == 0
        self.T      = T
        self.K      = K
        self.c1     = c1
        self.center = T // 2
        self.G_pf   = c1 // 16
        self.G_total= T * self.G_pf
        self.Cp     = 16
        self.in_c   = T * c1

        self.norm_fpm    = nn.LayerNorm(c1)
        self.offset_proj = nn.Sequential(
            nn.Conv2d(self.in_c, self.in_c, 3, padding=1, groups=self.in_c),
            nn.Conv2d(self.in_c, self.G_total * K * 3, 1),
        )
        nn.init.zeros_(self.offset_proj[-1].weight)
        nn.init.zeros_(self.offset_proj[-1].bias)

        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.value_proj = nn.Conv2d(self.in_c, self.in_c, 1, groups=self.G_total)

        self.pbff = nn.Conv2d(self.in_c, c1, 1)
        self.beta = nn.Parameter(torch.full((1, self.in_c, 1, 1), 0.1))

        ks = [-1, 0, 1]
        self.register_buffer(
            "_base_grid",
            torch.tensor([[py, px] for py in ks for px in ks], dtype=torch.float32),
        )

        self.current_frame_offsets: List[torch.Tensor] = []

    def forward(
        self,
        feat_list: List[torch.Tensor],
        raw_list : List[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, _, H, W = feat_list[0].shape

        normed    = [self.norm_fpm(f.permute(0,2,3,1)).permute(0,3,1,2)
                     for f in feat_list]
        joint_fpm = torch.cat(normed, dim=1)

        pred    = self.offset_proj(joint_fpm)
        offsets = pred[:, :self.G_total * self.K * 2]
        mod     = torch.sigmoid(pred[:, self.G_total * self.K * 2:])

        self.current_frame_offsets = []
        for t in range(self.T):
            s = t * self.G_pf * self.K * 2
            e = s + self.G_pf * self.K * 2
            self.current_frame_offsets.append(offsets[:, s:e])

        raw_exp   = [self.raw_expand(r) for r in raw_list]
        joint_raw = torch.cat(raw_exp, dim=1)
        v         = self.value_proj(joint_raw)

        gy     = torch.arange(H, device=v.device, dtype=v.dtype)
        gx     = torch.arange(W, device=v.device, dtype=v.dtype)
        p0_y, p0_x = torch.meshgrid(gy, gx, indexing="ij")

        base_y = p0_y.unsqueeze(0) + self._base_grid[:, 0].view(self.K, 1, 1)
        base_x = p0_x.unsqueeze(0) + self._base_grid[:, 1].view(self.K, 1, 1)

        group_outs = []
        for g in range(self.G_total):
            o_g = offsets[:, g*self.K*2 : (g+1)*self.K*2].view(B, self.K, 2, H, W)
            m_g = mod    [:, g*self.K   : (g+1)*self.K  ]
            v_g = v      [:, g*self.Cp  : (g+1)*self.Cp ]

            ny  = (base_y.unsqueeze(0) + o_g[:, :, 0]) / (H - 1) * 2 - 1
            nx  = (base_x.unsqueeze(0) + o_g[:, :, 1]) / (W - 1) * 2 - 1

            v_rep  = v_g.unsqueeze(1).expand(-1, self.K, -1, -1, -1)
            v_rep  = v_rep.reshape(B * self.K, self.Cp, H, W)
            grid   = torch.stack([nx, ny], dim=-1).reshape(B * self.K, H, W, 2)

            samp   = F.grid_sample(
                v_rep, grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).view(B, self.K, self.Cp, H, W)

            acc = (m_g.unsqueeze(2) * samp).sum(dim=1)
            group_outs.append(acc)

        aligned = torch.cat(group_outs, dim=1)
        fused   = raw_exp[self.center] + self.pbff(aligned * self.beta)
        return fused, raw_exp


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):
    """
    QuantaMonoNet with extended alignment modes.

    NEW MODES (vs train_burst.py):
      gt_flow_warp      — DecoupledFlowWarpFusion, GT Farneback flows injected
                          via gt_flows= argument to forward().
      denoised_flow_warp— DecoupledFlowWarpFusion, flows computed internally
                          from a frozen single-frame NAFNet denoiser.
    """

    VALID_MODES = ("single", "none", "farneback", "dcn",
                   "gt_flow_warp", "denoised_flow_warp")

    def __init__(self, T: int = SEQ_LEN, base_c: int = 32,
                 n_blocks: int = 2, n_fpm: int = 2, align_mode: str = "dcn",
                 sf_denoiser: Optional[nn.Module] = None):
        super().__init__()
        assert base_c % 16 == 0
        assert align_mode in self.VALID_MODES, f"Unknown align_mode: {align_mode}"
        if align_mode == "denoised_flow_warp":
            assert sf_denoiser is not None, \
                "--sf_ckpt required for denoised_flow_warp mode"

        self.T          = T
        self.center     = T // 2
        self.align_mode = align_mode
        self.pus        = nn.PixelUnshuffle(2)

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8

        self.stem_conv = nn.Conv2d(4, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        if align_mode == "single":
            self.fusion_block = SingleFrameIdentity()
            self._use_reg     = False
        elif align_mode == "none":
            self.fusion_block = NaiveConcatFusion(T, c1)
            self._use_reg     = True
        elif align_mode == "farneback":
            self.fusion_block = FlowFusion(T, c1)
            self._use_reg     = True
        elif align_mode == "dcn":
            self.fusion_block = FJDDCNFusion(T, c1)
            self._use_reg     = True
        elif align_mode in ("gt_flow_warp", "denoised_flow_warp"):
            self.fusion_block = DecoupledFlowWarpFusion(T, c1)
            self._use_reg     = True

        if self._use_reg:
            self.reg = ReferenceEnrichmentGate(c1)

        # Frozen single-frame denoiser for denoised_flow_warp mode
        if align_mode == "denoised_flow_warp":
            self.sf_denoiser = sf_denoiser
            for p in self.sf_denoiser.parameters():
                p.requires_grad_(False)
            self.sf_denoiser.eval()

        self.down1 = DownBlock(c1, c2, n_blocks)
        self.down2 = DownBlock(c2, c3, n_blocks)
        self.down3 = DownBlock(c3, c4, n_blocks)
        self.mid   = nn.Sequential(*[NAFBlock(c4) for _ in range(n_blocks * 2)])
        self.up3   = UpBlockAdd(c4, c3, c3, n_blocks)
        self.up2   = UpBlockAdd(c3, c2, c2, n_blocks)
        self.up1   = UpBlockAdd(c2, c1, c1, n_blocks)

        self.head = nn.Sequential(
            nn.PixelShuffle(2),
            nn.Conv2d(c1 // 4, 1, 3, padding=1),
        )

    def _get_half_res(self, frame: torch.Tensor) -> torch.Tensor:
        """PixelUnshuffle a single (B,1,H,W) frame → mean of 4 sub-pixels."""
        return self.pus(frame).mean(dim=1, keepdim=True)   # (B,1,H/2,W/2)

    def _compute_denoised_flows(self, spad: torch.Tensor) -> torch.Tensor:
        """
        Run frozen single-frame denoiser on all T SPAD frames (batched),
        normalise per-frame, then compute Farneback flows at H/2.

        spad : (B, T, H, W) SPAD input
        Returns : (B, T-1, 2, H/2, W/2) flows for non-center frames
        """
        B, T, H, W = spad.shape
        with torch.no_grad():
            # Batch all T frames: (B*T, 1, H, W)
            frames_bt = spad.reshape(B * T, 1, H, W)
            denoised_bt = self.sf_denoiser(frames_bt)                 # (B*T, 1, H, W)
            # Cast to float32: quantile() and Farneback require it;
            # denoised_bt may be fp16 when called inside autocast.
            denoised = denoised_bt.float().reshape(B, T, H, W)

            # Per-frame normalisation to [0, 1] for Farneback
            flat     = denoised.reshape(B, T, -1)
            p99      = flat.quantile(0.99, dim=2).clamp(min=1e-8)    # (B, T)
            denoised = (denoised / p99.unsqueeze(-1).unsqueeze(-1)).clamp(0, 1)

        ctr_h = self._get_half_res(denoised[:, self.center].unsqueeze(1))
        flows = []
        for t in range(T):
            if t == self.center:
                continue
            nbr_h = self._get_half_res(denoised[:, t].unsqueeze(1))
            flows.append(_farneback_batch(nbr_h, ctr_h))
        return torch.stack(flows, dim=1)   # (B, T-1, 2, H/2, W/2)

    def forward(self, spad    : torch.Tensor,
                      spad_avg: Optional[torch.Tensor] = None,
                      gt_flows: Optional[List[torch.Tensor]] = None,
                ) -> torch.Tensor:
        """
        spad      : (B, T, H, W)
        spad_avg  : (B, T, H, W)  — required only for farneback mode
        gt_flows  : list of (B, 2, H/2, W/2) tensors, T-1 elements
                    — required only for gt_flow_warp mode
        Returns   : (B, 1, H, W)  reconstructed luminance ≥ 0
        """
        B, T, H, W = spad.shape

        raw_list  = []
        feat_list = []
        for t in range(T):
            raw_t  = self.pus(spad[:, t].unsqueeze(1))
            feat_t = self.fpm(self.stem_conv(raw_t))
            raw_list.append(raw_t)
            feat_list.append(feat_t)

        if self.align_mode == "single":
            fused          = self.fusion_block(feat_list, raw_list)
            center_payload = fused

        elif self.align_mode == "none":
            fused          = self.fusion_block(feat_list, raw_list)
            center_payload = feat_list[self.center]

        elif self.align_mode == "farneback":
            if spad_avg is not None:
                ctr_h     = self._get_half_res(spad_avg[:, self.center].unsqueeze(1))
                nbr_flows = []
                for t in range(T):
                    if t == self.center: continue
                    nbr_h = self._get_half_res(spad_avg[:, t].unsqueeze(1))
                    nbr_flows.append(_farneback_batch(nbr_h, ctr_h))
                self.fusion_block.set_flows(torch.stack(nbr_flows, dim=1))
            fused          = self.fusion_block(feat_list, raw_list)
            center_payload = feat_list[self.center]

        elif self.align_mode == "dcn":
            fused, raw_exp = self.fusion_block(feat_list, raw_list)
            center_payload = raw_exp[self.center]

        elif self.align_mode == "gt_flow_warp":
            # gt_flows injected by the training/eval loop (computed from clean_luma)
            if gt_flows is not None:
                self.fusion_block.set_flows(torch.stack(gt_flows, dim=1))
            fused, raw_exp = self.fusion_block(feat_list, raw_list)
            center_payload = raw_exp[self.center]

        elif self.align_mode == "denoised_flow_warp":
            dn_flows = self._compute_denoised_flows(spad)
            self.fusion_block.set_flows(dn_flows)
            fused, raw_exp = self.fusion_block(feat_list, raw_list)
            center_payload = raw_exp[self.center]

        if self._use_reg:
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
# 7.  LOSSES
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


class OffsetFidelityLoss(nn.Module):
    """
    Penalises DCN offsets that deviate more than t pixels from GT optical flow.
    Offsets within t pixels are unpunished, preserving diversity.
    Supervision flow is always computed from GT clean luminance (not SPAD).
    """
    def __init__(self, t: float = 10.0):
        super().__init__()
        self.t = t

    def forward(self, offsets: torch.Tensor,
                      gt_flow: torch.Tensor) -> torch.Tensor:
        """
        offsets : (B, G_pf*K*2, H/2, W/2)
        gt_flow : (B, 2, H/2, W/2)
        """
        B, GK2, H, W = offsets.shape
        off  = offsets.view(B, GK2 // 2, 2, H, W)
        flow = gt_flow.unsqueeze(1)
        diff = torch.abs(off - flow)
        mask = (diff > self.t).detach().float()
        return torch.mean(mask * diff)


# ─────────────────────────────────────────────────────────────────────────────
# 8.  METRICS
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
# 9.  GT FLOW COMPUTATION (for C2 and E modes)
# ─────────────────────────────────────────────────────────────────────────────
def _compute_gt_flows(clean_luma: torch.Tensor,
                      center    : int,
                      pus       : nn.PixelUnshuffle) -> List[torch.Tensor]:
    """
    Farneback flow from GT clean luminance at H/2 (PixelUnshuffle).

    clean_luma : (B, SEQ_LEN, H, W) linear luminance from the dataset
    Returns    : List of (B, 2, H/2, W/2), one per non-centre frame
    """
    B, T, H, W = clean_luma.shape
    ctr_raw = pus(clean_luma[:, center].unsqueeze(1))
    ctr_h   = ctr_raw.mean(dim=1, keepdim=True)

    flows = []
    for t in range(T):
        if t == center:
            continue
        nbr_raw = pus(clean_luma[:, t].unsqueeze(1))
        nbr_h   = nbr_raw.mean(dim=1, keepdim=True)
        flows.append(_farneback_batch(nbr_h, ctr_h))
    return flows


# ─────────────────────────────────────────────────────────────────────────────
# 10.  TRAIN / EVAL
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model           : QuantaMonoNet,
    loader          : DataLoader,
    optimizer       : torch.optim.Optimizer,
    scaler          : GradScaler,
    criterion       : CharbonnierLoss,
    offset_criterion: OffsetFidelityLoss,
    device          : torch.device,
    epoch           : int,
    max_steps       : int   = 0,
    use_wandb       : bool  = False,
    current_step    : int   = 0,
    lambda_offset   : float = 1.0,
) -> Tuple[float, int]:
    model.train()
    # For denoised_flow_warp, keep the frozen SF denoiser in eval mode
    if model.align_mode == "denoised_flow_warp":
        model.sf_denoiser.eval()

    use_dcn_off = (lambda_offset > 0.0 and model.align_mode == "dcn")
    use_gt_flow = (model.align_mode == "gt_flow_warp")
    total, n = 0.0, 0

    pbar = tqdm(loader, desc=f"Ep {epoch:03d} [{model.align_mode}]",
                leave=False, disable=_TQDM_DISABLE,
                total=max_steps if max_steps > 0 else len(loader))

    for batch in pbar:
        spad       = batch["spad_mono_seq"].to(device)
        spad_avg   = batch["spad_avg_seq"].to(device)
        clean_luma = batch["clean_luma_seq"].to(device)
        gt_s       = batch["target_scaled"].unsqueeze(1).to(device)
        gt_01      = batch["target_01"].unsqueeze(1).to(device)
        pct99      = batch["pct99"].to(device)

        # Compute GT flows for modes that need them (outside autocast: CPU op)
        gt_flows = None
        if use_gt_flow or use_dcn_off:
            gt_flows = _compute_gt_flows(clean_luma, model.center, model.pus)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda"):
            pred = model(spad, spad_avg=spad_avg, gt_flows=gt_flows)

            pred_c    = torch.clamp(pred, max=pct99.view(-1,1,1,1) * 1.1)
            loss_main = criterion(pred_c, gt_s)
            loss_grad = grad_loss(pred_c, gt_s)
            loss_01   = criterion(_to_01(pred, pct99), gt_01)
            loss_rec  = loss_main + 0.1 * loss_grad + 0.5 * loss_01

            loss_off  = pred.new_zeros(1).squeeze()

            if use_dcn_off:
                fb      = model.fusion_block
                nbr_idx = 0
                for t in range(SEQ_LEN):
                    off_t = fb.current_frame_offsets[t]
                    if t == model.center:
                        loss_off = loss_off + F.l1_loss(off_t, torch.zeros_like(off_t))
                    else:
                        loss_off = loss_off + offset_criterion(off_t, gt_flows[nbr_idx])
                        nbr_idx += 1
                loss_off = loss_off / SEQ_LEN

            loss = loss_rec + lambda_offset * loss_off

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item(); n += 1; current_step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}", off=f"{loss_off.item():.4f}")

        if use_wandb and WANDB_AVAILABLE:
            wandb.log({"train/loss"    : loss.item(),
                       "train/loss_rec": loss_rec.item(),
                       "train/loss_off": loss_off.item()}, step=current_step)

        if max_steps > 0 and n >= max_steps:
            break

    return total / max(n, 1), current_step


@torch.no_grad()
def evaluate(model: QuantaMonoNet, loader: DataLoader,
             device: torch.device, max_batches: int = 0) -> dict:
    model.eval()
    psnr_vals, ssim_vals = [], []

    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False, disable=_TQDM_DISABLE)):
        spad       = batch["spad_mono_seq"].to(device)
        spad_avg   = batch["spad_avg_seq"].to(device)
        clean_luma = batch["clean_luma_seq"].to(device)
        gt_01      = batch["target_01"].unsqueeze(1).to(device)
        pct99      = batch["pct99"].to(device)

        # Inject GT flows for ceiling ablation
        gt_flows = None
        if model.align_mode == "gt_flow_warp":
            gt_flows = _compute_gt_flows(clean_luma, model.center, model.pus)

        with autocast("cuda"):
            pred = model(spad, spad_avg=spad_avg, gt_flows=gt_flows)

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
def log_viz_wandb(
    model      : QuantaMonoNet,
    loader     : DataLoader,
    device     : torch.device,
    epoch      : int,
    global_step: int,
    n_images   : int = 4,
):
    """
    Log a grid of  [SPAD centre | Prediction | GT]  images to wandb.
    Each row is one sample; rows are stacked vertically into a single panel.
    Images are normalised to [0,1] before upload.
    """
    model.eval()
    panels: List[np.ndarray] = []

    for batch in loader:
        if len(panels) >= n_images:
            break
        spad       = batch["spad_mono_seq"].to(device)
        spad_avg   = batch["spad_avg_seq"].to(device)
        clean_luma = batch["clean_luma_seq"].to(device)
        gt_01      = batch["target_01"].unsqueeze(1).to(device)
        pct99      = batch["pct99"].to(device)

        gt_flows = None
        if model.align_mode == "gt_flow_warp":
            gt_flows = _compute_gt_flows(clean_luma, model.center, model.pus)

        with autocast("cuda"):
            pred = model(spad, spad_avg=spad_avg, gt_flows=gt_flows)

        p01 = _to_01(pred, pct99)

        for b in range(spad.shape[0]):
            if len(panels) >= n_images:
                break
            # SPAD centre frame — already in [0,1]
            spad_c = spad[b, model.center].float().cpu().numpy()
            pred_c = p01 [b, 0          ].float().cpu().numpy()
            gt_c   = gt_01[b, 0         ].float().cpu().numpy()

            # Annotate with thin vertical separators (2 px, value=0.5)
            sep = np.full((spad_c.shape[0], 2), 0.5, dtype=np.float32)
            row = np.concatenate([spad_c, sep, pred_c, sep, gt_c], axis=1)
            panels.append(row)

    if not panels:
        return

    # Stack rows with a 4-px horizontal separator
    hsep     = np.full((4, panels[0].shape[1]), 0.5, dtype=np.float32)
    interleaved = []
    for i, p in enumerate(panels):
        interleaved.append(p)
        if i < len(panels) - 1:
            interleaved.append(hsep)
    grid = np.concatenate(interleaved, axis=0)

    # Convert to uint8 for wandb
    grid_u8 = (np.clip(grid, 0, 1) * 255).astype(np.uint8)
    caption  = f"SPAD centre | Pred | GT   (ep {epoch})"
    wandb.log({"viz/samples": wandb.Image(grid_u8, caption=caption)},
              step=global_step)


# ─────────────────────────────────────────────────────────────────────────────
# 11.  ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Optical Flow Ablation — QuantaMonoNet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_root",  type=str, default="")
    p.add_argument("--test_root",  type=str, default="")
    p.add_argument("--ckpt_dir",   type=str, default="./runs/default")
    p.add_argument("--ckpt",       type=str, default="")
    p.add_argument("--eval_frac",  type=float, default=0.1)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--steps_per_epoch", type=int,   default=2000)
    p.add_argument("--save_every",      type=int,   default=5)
    p.add_argument("--eval_batches",    type=int,   default=16)
    p.add_argument("--batch",   type=int,   default=4)
    p.add_argument("--lr",      type=float, default=2e-4)
    p.add_argument("--workers", type=int,   default=4)
    p.add_argument("--crop",     type=int,   default=256)
    p.add_argument("--img_size", type=int,   default=768)
    p.add_argument("--ppp",      type=float, default=PPP)
    p.add_argument("--bins",     type=int,   default=BINS)
    p.add_argument("--samples_per_scene", type=int, default=1)
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)

    # Ablation knobs
    p.add_argument(
        "--align_mode", type=str, default="dcn",
        choices=["single", "none", "farneback", "dcn",
                 "gt_flow_warp", "denoised_flow_warp"],
        help=(
            "single          = single-frame NAFNet baseline\n"
            "none            = naive multi-frame concat\n"
            "farneback       = flow-warp FPM features (old AblC)\n"
            "dcn             = unbounded DCN (AblD) or DCN+GT-offset (AblE)\n"
            "gt_flow_warp    = NEW: decoupled warp with GT Farneback flow\n"
            "denoised_flow_warp = NEW: decoupled warp with denoised-SPAD flow"
        ),
    )
    p.add_argument("--num_input_frames", type=int, default=SEQ_LEN,
                   choices=[1, SEQ_LEN])
    p.add_argument("--lambda_offset", type=float, default=1.0,
                   help="0.0=AblD (no offset loss), 1.0=AblE (GT-supervised)")
    p.add_argument("--offset_t", type=float, default=10.0,
                   help="Threshold pixels for OffsetFidelityLoss")

    # Single-frame checkpoint (required for denoised_flow_warp)
    p.add_argument("--sf_ckpt", type=str, default="",
                   help="Path to pretrained single-frame NAFNet checkpoint "
                        "(required for --align_mode denoised_flow_warp)")

    p.add_argument("--eval_only",     action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-of-ablation")
    p.add_argument("--wandb_run",     type=str, default="")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--viz_every",     type=int, default=10,
                   help="Log sample images to wandb every N epochs (0=disable)")

    args = p.parse_args()

    if args.align_mode == "single" and args.num_input_frames != 1:
        p.error("--align_mode single requires --num_input_frames 1")
    if args.align_mode != "single" and args.num_input_frames == 1:
        p.error("--num_input_frames 1 only valid with --align_mode single")
    if args.align_mode == "denoised_flow_warp" and not args.sf_ckpt:
        p.error("--sf_ckpt is required for --align_mode denoised_flow_warp")
    if not args.eval_only and not args.data_root:
        p.error("--data_root required for training")

    return args


# ─────────────────────────────────────────────────────────────────────────────
# 12.  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def _load_sf_denoiser(sf_ckpt: str, device: torch.device,
                      base_c: int, n_blocks: int, n_fpm: int) -> QuantaMonoNet:
    """Load and freeze the single-frame NAFNet for denoised_flow_warp mode."""
    sf = QuantaMonoNet(T=1, base_c=base_c, n_blocks=n_blocks, n_fpm=n_fpm,
                       align_mode="single").to(device)
    ck = torch.load(sf_ckpt, map_location=device, weights_only=True)
    sf.load_state_dict(ck["model"])
    sf.eval()
    for p in sf.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in sf.parameters()) / 1e6
    print(f"[sf_denoiser] loaded {sf_ckpt}  params={n_params:.2f}M  (frozen)")
    return sf


def _build_model(args, device) -> QuantaMonoNet:
    T = 1 if args.align_mode == "single" else SEQ_LEN

    sf_denoiser = None
    if args.align_mode == "denoised_flow_warp":
        sf_denoiser = _load_sf_denoiser(
            args.sf_ckpt, device, args.base_c, args.n_blocks, args.n_fpm)

    model = QuantaMonoNet(
        T=T, base_c=args.base_c, n_blocks=args.n_blocks, n_fpm=args.n_fpm,
        align_mode=args.align_mode, sf_denoiser=sf_denoiser,
    ).to(device)

    # Count only trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total     = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {args.align_mode}  T={T}  base_c={args.base_c}  "
          f"n_blocks={args.n_blocks}  n_fpm={args.n_fpm}  "
          f"λ={args.lambda_offset}  trainable={trainable:.2f}M  total={total:.2f}M")
    return model


def _run_name(args) -> str:
    names = {
        "single"            : "C2_A_single",
        "none"              : "C2_B_none",
        "farneback"         : "C2_C_farneback",
        "gt_flow_warp"      : "C2_gt_flow_warp",
        "denoised_flow_warp": "C3_denoised_flow_warp",
    }
    if args.align_mode == "dcn":
        return "C2_E_dcn_gt_offset" if args.lambda_offset > 0 else "C2_D_dcn_nooff"
    return names.get(args.align_mode, args.align_mode)


def _make_loader(ds, batch_size, shuffle, num_workers, drop_last=False):
    """FIX 3 + FIX 7: worker_init_fn and persistent_workers."""
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True, drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.backends.cudnn.benchmark = not args.eval_only

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(project=args.wandb_project,
                   name=args.wandb_run or _run_name(args), config=vars(args))

    model = _build_model(args, device)
    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[loaded] {args.ckpt}")

    data_train_root = args.data_root
    if os.path.isdir(os.path.join(args.data_root, "train")):
        data_train_root = os.path.join(args.data_root, "train")

    resolved_test_root = args.test_root
    if not resolved_test_root and os.path.isdir(os.path.join(args.data_root, "test")):
        resolved_test_root = os.path.join(args.data_root, "test")
    if args.eval_only and not resolved_test_root:
        raise ValueError("--eval_only needs --test_root or data_root/test/")

    train_samples, eval_samples = build_train_eval_samples(
        data_train_root, eval_frac=args.eval_frac, seed=args.seed)

    effective_sps = args.samples_per_scene
    if args.steps_per_epoch > 0 and len(train_samples) > 0:
        min_sps = math.ceil((args.steps_per_epoch * args.batch) / len(train_samples))
        if effective_sps < min_sps:
            print(f"[auto] samples_per_scene: {effective_sps} -> {min_sps} "
                  f"to satisfy steps_per_epoch={args.steps_per_epoch}")
            effective_sps = min_sps

    def _ds(samples, aug, random_pick=False):
        return QuantaMonoDataset(
            samples, image_size=args.img_size, ppp=args.ppp, bins=args.bins,
            augment=aug, crop_size=args.crop, seed=args.seed,
            random_pick=random_pick, samples_per_scene=effective_sps,
            num_input_frames=args.num_input_frames,
        )

    if args.eval_only:
        src = build_test_samples(resolved_test_root) if resolved_test_root else eval_samples
        res = evaluate(model, _make_loader(_ds(src, False), 1, False, args.workers),
                       device, args.eval_batches)
        _print_results(res, f"TEST | {_run_name(args)}")
        if use_wandb:
            wandb.log({"eval/psnr": res["psnr"], "eval/ssim": res["ssim"]})
            wandb.finish()
        return

    train_loader = _make_loader(_ds(train_samples, True, random_pick=True),
                                args.batch, True, args.workers, drop_last=True)
    steps_ep = args.steps_per_epoch if args.steps_per_epoch > 0 else len(train_loader)

    test_loader = None
    if eval_samples:
        test_loader = _make_loader(_ds(eval_samples, False), 1, False, args.workers)
    elif resolved_test_root:
        test_loader = _make_loader(
            _ds(build_test_samples(resolved_test_root), False), 1, False, args.workers)

    start_epoch      = 1
    criterion        = CharbonnierLoss()
    offset_criterion = OffsetFidelityLoss(t=args.offset_t)
    optimizer        = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.9))
    scheduler        = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler           = GradScaler("cuda")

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
            model, train_loader, optimizer, scaler, criterion, offset_criterion,
            device, epoch, max_steps=steps_ep, use_wandb=use_wandb,
            current_step=global_step, lambda_offset=args.lambda_offset)
        scheduler.step()

        test_psnr = test_ssim = float("nan")
        if test_loader is not None:
            res = evaluate(model, test_loader, device, args.eval_batches)
            test_psnr, test_ssim = res["psnr"], res["ssim"]

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  PSNR={test_psnr:.3f}  "
              f"SSIM={test_ssim:.4f}  lr={lr_now:.1e}  {time.time()-t0:.0f}s")

        if use_wandb:
            wandb.log({"epoch": epoch, "train/loss_epoch": train_loss,
                       "test/psnr": test_psnr, "test/ssim": test_ssim,
                       "train/lr": lr_now}, step=global_step)

            # Visualisation grid
            if (args.viz_every > 0 and epoch % args.viz_every == 0
                    and test_loader is not None):
                log_viz_wandb(model, test_loader, device, epoch, global_step)

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{test_psnr:.4f},{test_ssim:.4f},{lr_now:.2e}\n")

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
            torch.save(state, os.path.join(args.ckpt_dir, f"epoch_{epoch:04d}.pth"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
