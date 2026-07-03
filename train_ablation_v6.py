#!/usr/bin/env python3
"""
train_ablation_v6_mca.py -- QuantaMonoNet ablations with MCA
===========================================================

This script is a fresh ablation driver for the MCA proposal:
Marginalized Correspondence Aggregation for SPAD burst reconstruction.

It intentionally keeps the implementation improvements from train_xvfi_quanta_v5.py
that made it stronger than the older train_ablation.py:
  - fair per-frame PixelUnshuffle + shared FPM stem in every mode;
  - H/2-scale alignment/supervision after PixelUnshuffle, not accidental H/4;
  - raw PixelUnshuffle value path for all temporal-alignment methods;
  - batched/efficient joint DCN implementation instead of pairwise DCNv2Pack loops;
  - no repeated raw_expand call for centre payload;
  - worker RNG reseeding and persistent DataLoader workers;
  - pred upper clamp for raw-scale loss stability;
  - AMP-safe zero losses and gradient clipping.

Primary modes
-------------
  A  --align_mode no_align
       Same-pixel multi-frame raw-PUS temporal fusion. This is the floor that MCA
       must reduce to when correspondence evidence is uninformative.

  B  --align_mode raft_warp
       Oracle clean-RGB RAFT flow warps raw-PUS values. This is not available at
       test time for real SPAD data; it is a hard-warp upper/reference baseline.

  C  --align_mode raft_dcn
       Same joint raw-value DCN as dcn_raw, but with oracle clean-RGB RAFT flow
       added as an offset prior. This tests whether a SOTA flow prior helps.

  D  --align_mode dcn_raw
       v5-style joint FPM-guided decoupled DCN: offsets from FPM features,
       sampled values from raw PixelUnshuffle photons.

  E  --align_mode mca
       Marginalized Correspondence Aggregation. Correlation is computed from FPM
       features against a bootstrapped reference; raw-PUS values are aggregated
       by posterior expectation over a local window. No argmax, no flow.

MCA ablation knobs
------------------
  --mca_ref_mode bootstrap|center
  --mca_iters 1|2|3
  --mca_radius 2|4|8
  --mca_tau <float> --mca_tau_learnable
  --mca_value_path raw|feat
  --mca_force_identity

Recommended MCA suite
---------------------
  1) no_align floor:
     --align_mode no_align
  2) MCA uniform/identity floor check, exactly same operator as no_align but
     through the MCA class:
     --align_mode mca --mca_force_identity
  3) reference ablation:
     --align_mode mca --mca_ref_mode center --mca_iters 1
     --align_mode mca --mca_ref_mode bootstrap --mca_iters 1
  4) refinement ablation:
     --align_mode mca --mca_iters 1
     --align_mode mca --mca_iters 2
     --align_mode mca --mca_iters 3
  5) radius ablation:
     --align_mode mca --mca_radius 2
     --align_mode mca --mca_radius 4
     --align_mode mca --mca_radius 8
  6) value-path ablation:
     --align_mode mca --mca_value_path raw
     --align_mode mca --mca_value_path feat

Notes on the uniform floor
--------------------------
A literal softmax with tau -> infinity over a nonzero spatial window gives a
local box average, not the same-pixel no-alignment floor. For the falsifiable
"MCA should never be worse than A when correspondence is uninformative" test,
--mca_force_identity explicitly activates the identity posterior floor. This is
what should be compared with --align_mode no_align. The normal MCA mode still
uses the full soft posterior and never collapses it to argmax.
"""

import argparse
import math
import os
import random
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
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

SEQ_LEN  = 11
HALF_WIN = SEQ_LEN // 2
PPP      = 3.25
BINS     = 7

RUN_LABELS = {
    "single"    : "A0_single",
    "no_align"  : "A_no_align_raw",
    "raft_warp" : "B_raft_warp_oracle_rgb",
    "raft_dcn"  : "C_raft_dcn_oracle_rgb",
    "dcn_raw"   : "D_dcn_raw_v5_joint",
    "mca"       : "E_mca",
}


# -----------------------------------------------------------------------------
# 1. SPAD forward model
# -----------------------------------------------------------------------------
def simulate_mono(seq_rgb: np.ndarray, ppp: float, bins: int, center_idx: int) -> dict:
    """Simulate monochrome binned-SPAD observations from gamma RGB frames."""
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
        spad_mono.append(np.random.binomial(n=bins, p=p).astype(np.float32) / bins)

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


# -----------------------------------------------------------------------------
# 2. Dataset
# -----------------------------------------------------------------------------
@dataclass
class Sample:
    scene_key: str
    frame_paths: List[str]
    center_idx: int


def _read_rgb(path: str, size: tuple) -> np.ndarray:
    """Robust PNG reader. Returns RGB float32 in [0,1]."""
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
    if rgb.shape[0] != size[1] or rgb.shape[1] != size[0]:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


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
        if rng.random() < 0.5:
            seq = seq[:, :, ::-1, :].copy()
        if rng.random() < 0.5:
            seq = seq[:, ::-1, :, :].copy()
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
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".png"))


def build_train_eval_samples(root_dir: str, eval_frac: float = 0.1,
                             seed: int = 42, min_frames: int = SEQ_LEN):
    dirs = _scenes_with_min_pngs(root_dir, min_frames)
    if not dirs:
        raise RuntimeError(f"No scenes with >= {min_frames} PNGs under {root_dir}")
    rng = random.Random(seed)
    dirs = dirs[:]
    rng.shuffle(dirs)

    if len(dirs) == 1:
        train_dirs, eval_dirs = dirs, []
    else:
        n_eval     = max(1, min(int(round(len(dirs) * eval_frac)), len(dirs) - 1))
        eval_dirs  = dirs[:n_eval]
        train_dirs = dirs[n_eval:]

    train_samples = [Sample(os.path.relpath(d, root_dir), _sorted_pngs(d), HALF_WIN)
                     for d in train_dirs]
    eval_samples = [
        Sample(os.path.relpath(d, root_dir), _sorted_pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
        for d in eval_dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)
    ]
    print(f"[split] train_scenes={len(train_dirs)} eval_scenes={len(eval_dirs)} "
          f"train_samples={len(train_samples)} eval_samples={len(eval_samples)}")
    return train_samples, eval_samples


def build_test_samples(test_root: str) -> List[Sample]:
    dirs = _scenes_with_min_pngs(test_root, SEQ_LEN)
    if not dirs:
        raise RuntimeError(f"No scenes under {test_root}")
    samples = [
        Sample(os.path.relpath(d, test_root), _sorted_pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
        for d in dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)
    ]
    print(f"[test] {len(dirs)} scenes -> {len(samples)} samples")
    return samples


class QuantaMonoDataset(Dataset):
    """
    Returns full sequence tensors. num_input_frames=1 exposes only the centre
    SPAD frame to the model, but clean_rgb_seq/clean_luma_seq remain full T for
    oracle baselines and diagnostics.
    """
    def __init__(self, samples: List[Sample], image_size: int = 768,
                 ppp: float = PPP, bins: int = BINS, augment: bool = False,
                 crop_size: int = 256, seed: int = 42, random_pick: bool = False,
                 samples_per_scene: int = 1, num_input_frames: int = SEQ_LEN):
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
        return len(self.samples) * self.samples_per_scene if self.random_pick else len(self.samples)

    def _select_paths(self, frame_paths: List[str]) -> Tuple[List[str], int]:
        if self.random_pick and len(frame_paths) >= SEQ_LEN:
            pick = sorted(self.rng.sample(range(len(frame_paths)), SEQ_LEN))
            return [frame_paths[i] for i in pick], HALF_WIN
        return frame_paths[:SEQ_LEN], HALF_WIN

    def _load_seq_with_fallback(self, frame_paths: List[str], size: tuple) -> Tuple[np.ndarray, int]:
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
            s = self.samples[idx % len(self.samples)] if self.random_pick else self.samples[idx]
            frame_paths, center_idx = self._select_paths(s.frame_paths)
            sz = (self.image_size, self.image_size)
            seq_try, n_fallback = self._load_seq_with_fallback(frame_paths, sz)
            if (not self.random_pick) or n_fallback <= 2:
                seq = seq_try
                break
            idx = self.rng.randint(0, len(self.samples) - 1)
        if seq is None:
            raise RuntimeError("Failed to build sample after max retries")

        if self.augment:
            seq = _augment(seq, self.crop_size, self.rng, True, True, True)

        sim  = simulate_mono(seq, self.ppp, self.bins, HALF_WIN)
        spad = sim["spad_mono_seq"].astype(np.float32)
        T    = spad.shape[0]

        # Smoothed SPAD for Farneback/diagnostics.
        avg = np.zeros_like(spad)
        for t in range(T):
            lo = max(0, t - 2)
            hi = min(T, t + 3)
            avg[t] = spad[lo:hi].mean(axis=0)

        clean_rgb  = seq.transpose(0, 3, 1, 2).astype(np.float32)           # gamma RGB
        clean_luma = np.power(np.clip(seq, 0.0, 1.0), 2.2).sum(axis=-1)    # linear luma

        if self.num_input_frames == 1:
            spad_out = spad[HALF_WIN:HALF_WIN+1]
            avg_out  = avg [HALF_WIN:HALF_WIN+1]
        else:
            spad_out = spad
            avg_out  = avg

        return {
            "spad_mono_seq" : torch.from_numpy(spad_out.astype(np.float32)),
            "spad_avg_seq"  : torch.from_numpy(avg_out.astype(np.float32)),
            "clean_rgb_seq" : torch.from_numpy(clean_rgb),
            "clean_luma_seq": torch.from_numpy(clean_luma.astype(np.float32)),
            "target_scaled" : torch.from_numpy(sim["target_scaled"]),
            "target_01"     : torch.from_numpy(sim["target_01"]),
            "gain_center"   : torch.tensor(sim["gain_center"], dtype=torch.float32),
            "pct99"         : torch.tensor(sim["pct99"], dtype=torch.float32),
            "scene"         : s.scene_key,
        }


# -----------------------------------------------------------------------------
# 3. NAFNet blocks
# -----------------------------------------------------------------------------
class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        self.sca     = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_c//2, dw_c//2, 1))
        self.conv2   = nn.Conv2d(dw_c//2, c, 1)
        self.beta    = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.norm2   = nn.LayerNorm(c)
        self.conv3   = nn.Conv2d(c, ffn_c, 1)
        self.sg2     = SimpleGate()
        self.conv4   = nn.Conv2d(ffn_c//2, c, 1)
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
        self.down   = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(c_in*4, c_out, 3, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(x)
        return self.down(x), x


class UpBlockAdd(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, n_blocks: int):
        assert c_in == 2 * c_out and c_skip == c_out
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(c_in, c_in*2, 1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(c_out) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.up(x) + skip)


class ReferenceEnrichmentGate(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, padding=1, groups=2*c),
            nn.Conv2d(2*c, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, fused: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.gate(torch.cat([fused, centre], dim=1)))
        return w * fused + (1.0 - w) * centre


# -----------------------------------------------------------------------------
# 4. Flow helpers for oracle baselines
# -----------------------------------------------------------------------------
def _load_raft():
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights)
    for p in model.parameters():
        p.requires_grad_(False)
    model._raft_transforms = weights.transforms()
    return model


def _raft_flows(raft_model: nn.Module, clean_rgb: torch.Tensor, center: int) -> torch.Tensor:
    """
    RAFT from centre RGB to neighbour RGB at full resolution.
    Returns (B,T-1,2,H,W) in (dy,dx), correct for backward grid_sample.
    """
    B, T, _, H, W = clean_rgb.shape
    transforms = raft_model._raft_transforms
    ctr_01 = clean_rgb[:, center]
    ctr_in, _ = transforms(ctr_01, ctr_01)
    ctr_in = ctr_in.to(clean_rgb.device)
    flows = []
    with torch.no_grad():
        for t in range(T):
            if t == center:
                continue
            nbr_01 = clean_rgb[:, t]
            _, nbr_in = transforms(ctr_01, nbr_01)
            nbr_in = nbr_in.to(clean_rgb.device)
            pred = raft_model(ctr_in, nbr_in)[-1]       # (B,2,H,W), (dx,dy)
            flows.append(torch.stack([pred[:, 1], pred[:, 0]], dim=1))
    return torch.stack(flows, dim=1)


def _downsample_flow_to_half(flows_full: torch.Tensor, Hh: int, Wh: int) -> torch.Tensor:
    B, Tm1, _, H, W = flows_full.shape
    flows = F.interpolate(
        flows_full.view(B * Tm1, 2, H, W), size=(Hh, Wh),
        mode="bilinear", align_corners=False,
    ).view(B, Tm1, 2, Hh, Wh)
    return flows * 0.5


# -----------------------------------------------------------------------------
# 5. Fusion modules
# -----------------------------------------------------------------------------
class SingleFrameIdentity(nn.Module):
    def forward(self, feat_list: List[torch.Tensor], raw_list: List[torch.Tensor]):
        return feat_list[0], feat_list


class RawTemporalFusion(nn.Module):
    """No alignment floor: raw_expand(PUS_t) for all t, then 1x1 temporal projection."""
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.T = T
        self.center = T // 2
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.temporal_proj = nn.Conv2d(T * c1, c1, 1)

    def forward(self, feat_list: List[torch.Tensor], raw_list: List[torch.Tensor]):
        value_list = [self.raw_expand(r) for r in raw_list]
        fused = self.temporal_proj(torch.cat(value_list, dim=1))
        return fused, value_list


class RAFTWarpFusion(nn.Module):
    """Oracle RAFT hard warp, but with the same raw value path as no_align and MCA."""
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.T = T
        self.center = T // 2
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.temporal_proj = nn.Conv2d(T * c1, c1, 1)
        self._raft = _load_raft()

    def train(self, mode: bool = True):
        super().train(mode)
        self._raft.eval()
        return self

    def forward(self, feat_list: List[torch.Tensor], raw_list: List[torch.Tensor],
                clean_rgb: Optional[torch.Tensor] = None):
        if clean_rgb is None:
            raise ValueError("clean_rgb is required for align_mode=raft_warp")
        B, _, Hh, Wh = raw_list[0].shape
        flows = _downsample_flow_to_half(_raft_flows(self._raft, clean_rgb, self.center), Hh, Wh)

        gy = torch.arange(Hh, device=raw_list[0].device, dtype=raw_list[0].dtype)
        gx = torch.arange(Wh, device=raw_list[0].device, dtype=raw_list[0].dtype)
        gy, gx = torch.meshgrid(gy, gx, indexing="ij")

        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned.append(self.raw_expand(raw_list[t]))
            else:
                flow = flows[:, nbr_idx]
                ny = (gy + flow[:, 0]) / max(Hh - 1, 1) * 2 - 1
                nx = (gx + flow[:, 1]) / max(Wh - 1, 1) * 2 - 1
                warped = F.grid_sample(
                    raw_list[t], torch.stack([nx, ny], dim=-1),
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                )
                aligned.append(self.raw_expand(warped))
                nbr_idx += 1
        fused = self.temporal_proj(torch.cat(aligned, dim=1))
        return fused, aligned


class JointDCNFusion(nn.Module):
    """
    v5-style joint decoupled DCN.
    If flow_prior is passed, it is added to offsets for non-centre frames. This
    implements RAFT-guided DCN using the same efficient sampler as dcn_raw.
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

        self.norm_fpm = nn.LayerNorm(c1)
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
        self.register_buffer("_base_grid", torch.tensor([[py, px] for py in ks for px in ks], dtype=torch.float32))
        self.current_frame_offsets: List[torch.Tensor] = []

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_fpm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def _tile_flow_prior(self, flow_prior: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """flow_prior: (B,T-1,2,H,W) in (dy,dx); returns full offsets layout."""
        B = flow_prior.shape[0]
        priors = []
        nbr_idx = 0
        for t in range(self.T):
            if t == self.center:
                base = flow_prior.new_zeros(B, self.G_pf * self.K * 2, H, W)
            else:
                flow = flow_prior[:, nbr_idx]
                dy = flow[:, 0:1].expand(B, self.G_pf * self.K, H, W)
                dx = flow[:, 1:2].expand(B, self.G_pf * self.K, H, W)
                base = torch.stack([dy, dx], dim=2).reshape(B, self.G_pf * self.K * 2, H, W)
                nbr_idx += 1
            priors.append(base)
        return torch.cat(priors, dim=1)

    def forward(self, feat_list: List[torch.Tensor], raw_list: List[torch.Tensor],
                flow_prior: Optional[torch.Tensor] = None):
        B, _, H, W = feat_list[0].shape
        joint_fpm = torch.cat([self._norm(f) for f in feat_list], dim=1)

        pred    = self.offset_proj(joint_fpm)
        offsets = pred[:, :self.G_total * self.K * 2]
        mod     = torch.sigmoid(pred[:, self.G_total * self.K * 2:])
        if flow_prior is not None:
            offsets = offsets + self._tile_flow_prior(flow_prior, H, W).to(offsets.dtype)

        self.current_frame_offsets = []
        for t in range(self.T):
            s = t * self.G_pf * self.K * 2
            e = s + self.G_pf * self.K * 2
            self.current_frame_offsets.append(offsets[:, s:e])

        raw_exp   = [self.raw_expand(r) for r in raw_list]
        v         = self.value_proj(torch.cat(raw_exp, dim=1))

        gy = torch.arange(H, device=v.device, dtype=v.dtype)
        gx = torch.arange(W, device=v.device, dtype=v.dtype)
        p0_y, p0_x = torch.meshgrid(gy, gx, indexing="ij")
        base_y = p0_y.unsqueeze(0) + self._base_grid[:, 0].to(v.dtype).view(self.K, 1, 1)
        base_x = p0_x.unsqueeze(0) + self._base_grid[:, 1].to(v.dtype).view(self.K, 1, 1)

        group_outs = []
        for g in range(self.G_total):
            o_g = offsets[:, g*self.K*2:(g+1)*self.K*2].view(B, self.K, 2, H, W)
            m_g = mod[:, g*self.K:(g+1)*self.K]
            v_g = v[:, g*self.Cp:(g+1)*self.Cp]

            ny = (base_y.unsqueeze(0) + o_g[:, :, 0]) / max(H - 1, 1) * 2 - 1
            nx = (base_x.unsqueeze(0) + o_g[:, :, 1]) / max(W - 1, 1) * 2 - 1
            v_rep = v_g.unsqueeze(1).expand(-1, self.K, -1, -1, -1).reshape(B*self.K, self.Cp, H, W)
            grid = torch.stack([nx, ny], dim=-1).reshape(B*self.K, H, W, 2)
            samp = F.grid_sample(v_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            samp = samp.view(B, self.K, self.Cp, H, W)
            group_outs.append((m_g.unsqueeze(2) * samp).sum(dim=1))

        aligned = torch.cat(group_outs, dim=1)
        fused = raw_exp[self.center] + self.pbff(aligned * self.beta)
        return fused, raw_exp


class MCAFusion(nn.Module):
    """Marginalized Correspondence Aggregation with raw-value decoupling."""
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, radius: int = 4,
                 iters: int = 2, ref_mode: str = "bootstrap", tau_init: float = 0.2,
                 tau_learnable: bool = True, value_path: str = "raw",
                 force_identity: bool = False):
        super().__init__()
        assert ref_mode in ("bootstrap", "center")
        assert value_path in ("raw", "feat")
        assert radius >= 0
        self.T = T
        self.c1 = c1
        self.center = T // 2
        self.radius = int(radius)
        self.iters = max(1, int(iters))
        self.ref_mode = ref_mode
        self.value_path = value_path
        self.force_identity = force_identity
        self.win = (2 * self.radius + 1) ** 2

        self.norm_fpm = nn.LayerNorm(c1)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.temporal_proj = nn.Conv2d(T * c1, c1, 1)
        self.beta = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

        tau_floor = 1e-4
        init = max(float(tau_init) - tau_floor, 1e-4)
        inv_softplus = math.log(math.exp(init) - 1.0)
        p = torch.tensor(inv_softplus, dtype=torch.float32)
        if tau_learnable:
            self.log_tau = nn.Parameter(p)
        else:
            self.register_buffer("log_tau", p)
        self.tau_floor = tau_floor

        offsets = [(dy, dx) for dy in range(-self.radius, self.radius + 1)
                  for dx in range(-self.radius, self.radius + 1)]
        self.offsets = offsets
        self.last_entropy: Optional[torch.Tensor] = None
        self.last_tau: Optional[torch.Tensor] = None

    def tau(self) -> torch.Tensor:
        return F.softplus(self.log_tau) + self.tau_floor

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_fpm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def _unfold_neighbors(self, x: torch.Tensor) -> torch.Tensor:
        """Extract (2r+1)^2 neighbor patches via F.unfold.

        Returns: (B, C, win, H, W)  -- single contiguous op, no loop.
        """
        r = self.radius
        B, C, H, W = x.shape
        k = 2 * r + 1
        xp = F.pad(x, (r, r, r, r), mode="constant", value=0.0)
        # unfold -> (B, C*k*k, H*W), then reshape
        out = F.unfold(xp, kernel_size=k, stride=1)          # (B, C*win, H*W)
        return out.view(B, C, self.win, H, W)

    def _posterior(self, f: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Return w: (B, win, H, W). Uses a single pad to avoid 81x memory overhead."""
        if self.radius == 0:
            B, _, H, W = f.shape
            return f.new_ones(B, 1, H, W)

        r = self.radius
        B, C, H, W = f.shape
        f_n = self._norm(f)   # (B, C, H, W)
        R_n = self._norm(R)   # (B, C, H, W)
        scale = math.sqrt(float(C))

        # Pad f_n ONCE; each window position is a free view (no copies)
        xp = F.pad(f_n, (r, r, r, r), mode="constant", value=0.0)
        scores = []
        for dy, dx in self.offsets:
            fq = xp[:, :, r+dy:r+dy+H, r+dx:r+dx+W]  # view into xp
            scores.append((fq * R_n).sum(dim=1) / scale)  # (B, H, W)
        s = torch.stack(scores, dim=1)  # (B, win, H, W)

        tau = self.tau().to(dtype=s.dtype, device=s.device)
        self.last_tau = tau.detach()
        return torch.softmax(s / tau.clamp_min(1e-4), dim=1)

    def _aggregate_with_w(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Weighted aggregation. Uses a single pad to avoid 81x memory overhead."""
        if self.radius == 0:
            return x
        r = self.radius
        B, C, H, W = x.shape
        xp = F.pad(x, (r, r, r, r), mode="constant", value=0.0)
        acc = torch.zeros_like(x)
        for k, (dy, dx) in enumerate(self.offsets):
            xq = xp[:, :, r+dy:r+dy+H, r+dx:r+dx+W]  # view
            acc = acc + w[:, k:k+1] * xq
        return acc

    def _initial_ref(self, feat_list: List[torch.Tensor]) -> torch.Tensor:
        if self.ref_mode == "center":
            return feat_list[self.center]
        return torch.stack(feat_list, dim=0).mean(dim=0)

    def forward(self, feat_list: List[torch.Tensor], raw_list: List[torch.Tensor]):
        value_list = [self.raw_expand(r) for r in raw_list] if self.value_path == "raw" else feat_list

        # Exact identity/no-align operator through the MCA class. This is the
        # sanity check for the no-alignment floor.
        if self.force_identity:
            fused = self.temporal_proj(torch.cat(value_list, dim=1))
            self.last_entropy = value_list[0].new_ones(value_list[0].shape[0], 1, value_list[0].shape[2], value_list[0].shape[3])
            self.last_tau = self.tau().detach().to(value_list[0].device)
            return fused, value_list

        R = self._initial_ref(feat_list)
        last_weights: List[Optional[torch.Tensor]] = [None for _ in range(self.T)]

        for it in range(self.iters):
            aligned_feats = []
            entropies = []
            for t in range(self.T):
                if t == self.center:
                    aligned_feats.append(feat_list[t])
                    continue
                w = self._posterior(feat_list[t], R)
                last_weights[t] = w
                aligned_feats.append(self._aggregate_with_w(feat_list[t], w))
                ent = -(w.clamp_min(1e-8) * w.clamp_min(1e-8).log()).sum(dim=1, keepdim=True)
                entropies.append(ent / math.log(max(self.win, 2)))
            if entropies:
                self.last_entropy = torch.stack(entropies, dim=0).mean(dim=0).detach()
            if it < self.iters - 1:
                R = torch.stack(aligned_feats, dim=0).mean(dim=0)

        aligned_values = []
        for t in range(self.T):
            if t == self.center:
                aligned_values.append(value_list[t])
            else:
                w = last_weights[t]
                if w is None:
                    w = self._posterior(feat_list[t], R)
                aligned_values.append(self._aggregate_with_w(value_list[t], w))

        fused = value_list[self.center] + self.temporal_proj(torch.cat(aligned_values, dim=1) * self.beta)
        return fused, value_list


# -----------------------------------------------------------------------------
# 6. Full model
# -----------------------------------------------------------------------------
class QuantaMonoNet(nn.Module):
    VALID_MODES = ("single", "no_align", "raft_warp", "raft_dcn", "dcn_raw", "mca")

    def __init__(self, T: int = SEQ_LEN, base_c: int = 32, n_blocks: int = 2,
                 n_fpm: int = 2, align_mode: str = "mca", mca_radius: int = 4,
                 mca_iters: int = 2, mca_ref_mode: str = "bootstrap",
                 mca_tau: float = 0.2, mca_tau_learnable: bool = True,
                 mca_value_path: str = "raw", mca_force_identity: bool = False):
        super().__init__()
        assert align_mode in self.VALID_MODES
        assert base_c % 16 == 0
        self.T = T
        self.center = T // 2
        self.align_mode = align_mode
        self.pus = nn.PixelUnshuffle(2)

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8
        self.stem_conv = nn.Conv2d(4, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        if align_mode == "single":
            self.fusion_block = SingleFrameIdentity()
            self._use_reg = False
        elif align_mode == "no_align":
            self.fusion_block = RawTemporalFusion(T, c1)
            self._use_reg = True
        elif align_mode == "raft_warp":
            self.fusion_block = RAFTWarpFusion(T, c1)
            self._use_reg = True
        elif align_mode == "raft_dcn":
            self.fusion_block = JointDCNFusion(T, c1)
            self._raft = _load_raft()
            self._use_reg = True
        elif align_mode == "dcn_raw":
            self.fusion_block = JointDCNFusion(T, c1)
            self._use_reg = True
        elif align_mode == "mca":
            self.fusion_block = MCAFusion(
                T=T, c1=c1, radius=mca_radius, iters=mca_iters,
                ref_mode=mca_ref_mode, tau_init=mca_tau,
                tau_learnable=mca_tau_learnable, value_path=mca_value_path,
                force_identity=mca_force_identity,
            )
            self._use_reg = True

        if self._use_reg:
            self.reg = ReferenceEnrichmentGate(c1)

        self.down1 = DownBlock(c1, c2, n_blocks)
        self.down2 = DownBlock(c2, c3, n_blocks)
        self.down3 = DownBlock(c3, c4, n_blocks)
        self.mid   = nn.Sequential(*[NAFBlock(c4) for _ in range(n_blocks * 2)])
        self.up3   = UpBlockAdd(c4, c3, c3, n_blocks)
        self.up2   = UpBlockAdd(c3, c2, c2, n_blocks)
        self.up1   = UpBlockAdd(c2, c1, c1, n_blocks)
        self.head  = nn.Sequential(nn.PixelShuffle(2), nn.Conv2d(c1 // 4, 1, 3, padding=1))

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, "_raft"):
            self._raft.eval()
        return self

    def forward(self, spad: torch.Tensor, spad_avg: Optional[torch.Tensor] = None,
                clean_rgb: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, W = spad.shape
        raw_list, feat_list = [], []
        for t in range(T):
            raw_t = self.pus(spad[:, t].unsqueeze(1))
            feat_t = self.fpm(self.stem_conv(raw_t))
            raw_list.append(raw_t)
            feat_list.append(feat_t)

        if self.align_mode == "single":
            fused, payload_list = self.fusion_block(feat_list, raw_list)
            center_payload = fused
        elif self.align_mode == "raft_warp":
            fused, payload_list = self.fusion_block(feat_list, raw_list, clean_rgb=clean_rgb)
            center_payload = payload_list[self.center]
        elif self.align_mode == "raft_dcn":
            if clean_rgb is None:
                raise ValueError("clean_rgb is required for align_mode=raft_dcn")
            Hh, Wh = raw_list[0].shape[-2:]
            flows = _downsample_flow_to_half(_raft_flows(self._raft, clean_rgb, self.center), Hh, Wh)
            fused, payload_list = self.fusion_block(feat_list, raw_list, flow_prior=flows)
            center_payload = payload_list[self.center]
        else:
            fused, payload_list = self.fusion_block(feat_list, raw_list)
            center_payload = payload_list[self.center]

        if self._use_reg:
            fused = self.reg(fused, center_payload)

        x, s1 = self.down1(fused)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x = self.mid(x)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        return torch.clamp(self.head(x), min=0.0)


# -----------------------------------------------------------------------------
# 7. Losses and metrics
# -----------------------------------------------------------------------------
class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - gt) ** 2 + self.eps ** 2))


def grad_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    def _d(t):
        return t[..., :, 1:] - t[..., :, :-1], t[..., 1:, :] - t[..., :-1, :]
    pdx, pdy = _d(pred)
    gdx, gdy = _d(gt)
    return F.l1_loss(pdx, gdx) + F.l1_loss(pdy, gdy)


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, gt).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(max_val ** 2 / mse)


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(pred, gt, data_range=1.0))


def _safe_mean(xs: list) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def _to_01(raw: torch.Tensor, pct99: torch.Tensor) -> torch.Tensor:
    return torch.clamp(raw / (pct99.view(-1, 1, 1, 1).to(raw.device) + 1e-8), 0.0, 1.0)


# -----------------------------------------------------------------------------
# 8. Train / evaluate
# -----------------------------------------------------------------------------
def train_one_epoch(model: QuantaMonoNet, loader: DataLoader,
                    optimizer: torch.optim.Optimizer, scaler: GradScaler,
                    criterion: CharbonnierLoss, device: torch.device,
                    epoch: int, max_steps: int = 0, use_wandb: bool = False,
                    current_step: int = 0) -> Tuple[float, int]:
    model.train()
    total, n = 0.0, 0
    amp_enabled = device.type == "cuda"
    pbar = tqdm(loader, desc=f"Ep {epoch:03d} [{model.align_mode}]",
                leave=False, total=max_steps if max_steps > 0 else len(loader))

    for batch in pbar:
        spad      = batch["spad_mono_seq"].to(device, non_blocking=True)
        spad_avg  = batch["spad_avg_seq"].to(device, non_blocking=True)
        clean_rgb = batch["clean_rgb_seq"].to(device, non_blocking=True)
        gt_s      = batch["target_scaled"].unsqueeze(1).to(device, non_blocking=True)
        gt_01     = batch["target_01"].unsqueeze(1).to(device, non_blocking=True)
        pct99     = batch["pct99"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            pred = model(spad, spad_avg=spad_avg, clean_rgb=clean_rgb)
            pred_c    = torch.clamp(pred, max=pct99.view(-1, 1, 1, 1) * 1.1)
            loss_main = criterion(pred_c, gt_s)
            loss_grad = grad_loss(pred_c, gt_s)
            loss_01   = criterion(_to_01(pred, pct99), gt_01)
            loss = loss_main + 0.1 * loss_grad + 0.5 * loss_01

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item()
        n += 1
        current_step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if use_wandb and WANDB_AVAILABLE:
            log = {"train/loss": loss.item()}
            fb = getattr(model, "fusion_block", None)
            if isinstance(fb, MCAFusion):
                if fb.last_entropy is not None:
                    log["train/mca_entropy"] = float(fb.last_entropy.mean().item())
                if fb.last_tau is not None:
                    log["train/mca_tau"] = float(fb.last_tau.item())
            wandb.log(log, step=current_step)

        if max_steps > 0 and n >= max_steps:
            break
    return total / max(n, 1), current_step


@torch.no_grad()
def evaluate(model: QuantaMonoNet, loader: DataLoader, device: torch.device,
             max_batches: int = 0) -> dict:
    model.eval()
    amp_enabled = device.type == "cuda"
    psnr_vals, ssim_vals, ent_vals = [], [], []
    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False)):
        spad      = batch["spad_mono_seq"].to(device, non_blocking=True)
        spad_avg  = batch["spad_avg_seq"].to(device, non_blocking=True)
        clean_rgb = batch["clean_rgb_seq"].to(device, non_blocking=True)
        gt_01     = batch["target_01"].unsqueeze(1).to(device, non_blocking=True)
        pct99     = batch["pct99"].to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            pred = model(spad, spad_avg=spad_avg, clean_rgb=clean_rgb)
        p01 = _to_01(pred, pct99)
        for b in range(p01.shape[0]):
            p = p01[b, 0].float().cpu()
            g = gt_01[b, 0].float().cpu()
            psnr_vals.append(compute_psnr(p.unsqueeze(0).unsqueeze(0), g.unsqueeze(0).unsqueeze(0)))
            ssim_vals.append(compute_ssim(p.numpy(), g.numpy()))
        fb = getattr(model, "fusion_block", None)
        if isinstance(fb, MCAFusion) and fb.last_entropy is not None:
            ent_vals.append(float(fb.last_entropy.mean().item()))
        if max_batches > 0 and (bi + 1) >= max_batches:
            break
    return {"psnr": _safe_mean(psnr_vals), "ssim": _safe_mean(ssim_vals),
            "mca_entropy": _safe_mean(ent_vals)}


def _print_results(res: dict, split: str = "EVAL"):
    print("\n+------------------------------------------------+")
    print(f"|  {split:<46s}|")
    print(f"|  PSNR        : {res['psnr']:>8.4f} dB                  |")
    print(f"|  SSIM        : {res['ssim']:>8.4f}                     |")
    if not math.isnan(res.get("mca_entropy", float("nan"))):
        print(f"|  MCA entropy : {res['mca_entropy']:>8.4f}                     |")
    print("+------------------------------------------------+")


# -----------------------------------------------------------------------------
# 9. CLI
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="QuantaMonoNet train_ablation_v2 with MCA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_root",  type=str, default="")
    p.add_argument("--test_root",  type=str, default="")
    p.add_argument("--ckpt_dir",   type=str, default="./ckpts_ablation_v2_mca")
    p.add_argument("--ckpt",       type=str, default="")
    p.add_argument("--eval_frac",  type=float, default=0.1)
    p.add_argument("--epochs",          type=int, default=100)
    p.add_argument("--steps_per_epoch", type=int, default=2000)
    p.add_argument("--save_every",      type=int, default=5)
    p.add_argument("--eval_batches",    type=int, default=16)
    p.add_argument("--batch",   type=int, default=4)
    p.add_argument("--lr",      type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--crop",     type=int, default=256)
    p.add_argument("--img_size", type=int, default=768)
    p.add_argument("--ppp",      type=float, default=PPP)
    p.add_argument("--bins",     type=int, default=BINS)
    p.add_argument("--samples_per_scene", type=int, default=1)
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)

    p.add_argument("--align_mode", type=str, default="mca",
                   choices=list(QuantaMonoNet.VALID_MODES))
    p.add_argument("--num_input_frames", type=int, default=SEQ_LEN,
                   choices=[1, SEQ_LEN])

    p.add_argument("--mca_radius", type=int, default=4)
    p.add_argument("--mca_iters", type=int, default=2)
    p.add_argument("--mca_ref_mode", type=str, default="bootstrap", choices=["bootstrap", "center"])
    p.add_argument("--mca_tau", type=float, default=0.2)
    p.add_argument("--mca_tau_learnable", action="store_true", default=True)
    p.add_argument("--mca_tau_fixed", dest="mca_tau_learnable", action="store_false")
    p.add_argument("--mca_value_path", type=str, default="raw", choices=["raw", "feat"])
    p.add_argument("--mca_force_identity", action="store_true",
                   help="MCA identity/uniform floor: exact no-align operator inside MCA class.")

    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-ablation-v2-mca")
    p.add_argument("--wandb_run", type=str, default="")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.align_mode == "single" and args.num_input_frames != 1:
        p.error("--align_mode single requires --num_input_frames 1")
    if args.align_mode != "single" and args.num_input_frames == 1:
        p.error("--num_input_frames 1 only valid with --align_mode single")
    if args.align_mode != "mca" and (
        args.mca_force_identity or args.mca_value_path != "raw" or args.mca_ref_mode != "bootstrap" or
        args.mca_radius != 4 or args.mca_iters != 2
    ):
        print("[warn] MCA-specific args are ignored because align_mode is not mca")
    if not args.eval_only and not args.data_root:
        p.error("--data_root required for training")
    if args.eval_only and not args.test_root and not args.data_root:
        p.error("--eval_only needs --test_root or --data_root")
    return args


def _run_name(args) -> str:
    if args.align_mode != "mca":
        return RUN_LABELS[args.align_mode]
    tag = f"E_mca_r{args.mca_radius}_K{args.mca_iters}_{args.mca_ref_mode}_{args.mca_value_path}"
    if args.mca_force_identity:
        tag += "_identity_floor"
    if not args.mca_tau_learnable:
        tag += f"_tau{args.mca_tau:g}fixed"
    return tag


def _build_model(args, device: torch.device) -> QuantaMonoNet:
    T = 1 if args.align_mode == "single" else SEQ_LEN
    model = QuantaMonoNet(
        T=T, base_c=args.base_c, n_blocks=args.n_blocks, n_fpm=args.n_fpm,
        align_mode=args.align_mode, mca_radius=args.mca_radius,
        mca_iters=args.mca_iters, mca_ref_mode=args.mca_ref_mode,
        mca_tau=args.mca_tau, mca_tau_learnable=args.mca_tau_learnable,
        mca_value_path=args.mca_value_path, mca_force_identity=args.mca_force_identity,
    ).to(device)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[model] {_run_name(args)} T={T} base_c={args.base_c} n_blocks={args.n_blocks} "
          f"n_fpm={args.n_fpm} trainable={total:.2f}M")
    return model


def _make_loader(ds, batch_size, shuffle, num_workers, drop_last=False):
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=True, drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = not args.eval_only

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device} [run] {_run_name(args)}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(project=args.wandb_project, name=args.wandb_run or _run_name(args), config=vars(args))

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

    train_samples, eval_samples = build_train_eval_samples(data_train_root, eval_frac=args.eval_frac, seed=args.seed)

    effective_samples_per_scene = args.samples_per_scene
    if args.steps_per_epoch > 0 and len(train_samples) > 0:
        min_sps = math.ceil((args.steps_per_epoch * args.batch) / len(train_samples))
        if effective_samples_per_scene < min_sps:
            print(f"[auto] samples_per_scene: {effective_samples_per_scene} -> {min_sps} "
                  f"to satisfy steps_per_epoch={args.steps_per_epoch}")
            effective_samples_per_scene = min_sps

    def _ds(samples, aug, random_pick=False):
        return QuantaMonoDataset(
            samples, image_size=args.img_size, ppp=args.ppp, bins=args.bins,
            augment=aug, crop_size=args.crop, seed=args.seed,
            random_pick=random_pick, samples_per_scene=effective_samples_per_scene,
            num_input_frames=args.num_input_frames,
        )

    if args.eval_only:
        if resolved_test_root:
            eval_src = build_test_samples(resolved_test_root)
        else:
            eval_src = eval_samples
        res = evaluate(model, _make_loader(_ds(eval_src, False), 1, False, args.workers), device, args.eval_batches)
        _print_results(res, f"TEST | {_run_name(args)}")
        if use_wandb:
            wandb.log({"eval/psnr": res["psnr"], "eval/ssim": res["ssim"], "eval/mca_entropy": res["mca_entropy"]})
            wandb.finish()
        return

    train_loader = _make_loader(_ds(train_samples, True, random_pick=True), args.batch, True, args.workers, drop_last=True)
    steps_ep = args.steps_per_epoch if args.steps_per_epoch > 0 else len(train_loader)

    test_loader = None
    if eval_samples:
        test_loader = _make_loader(_ds(eval_samples, False), 1, False, args.workers)
    elif resolved_test_root:
        test_loader = _make_loader(_ds(build_test_samples(resolved_test_root), False), 1, False, args.workers)

    criterion = CharbonnierLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.9))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 1
    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        start_epoch = ck.get("epoch", 0) + 1
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        if "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])

    log_path = os.path.join(args.ckpt_dir, "train_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("epoch,train_loss,psnr,ssim,mca_entropy,lr\n")

    best_psnr = 0.0
    global_step = args.start_step or (start_epoch - 1) * steps_ep

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scaler, criterion, device, epoch,
            max_steps=steps_ep, use_wandb=use_wandb, current_step=global_step,
        )
        scheduler.step()

        test_psnr = test_ssim = mca_entropy = float("nan")
        if test_loader is not None:
            res = evaluate(model, test_loader, device, args.eval_batches)
            test_psnr, test_ssim, mca_entropy = res["psnr"], res["ssim"], res["mca_entropy"]

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Ep {epoch:03d} loss={train_loss:.4f} PSNR={test_psnr:.3f} "
              f"SSIM={test_ssim:.4f} H={mca_entropy:.4f} lr={lr_now:.1e} {time.time()-t0:.0f}s")

        if use_wandb:
            wandb.log({"epoch": epoch, "train/loss_epoch": train_loss,
                       "test/psnr": test_psnr, "test/ssim": test_ssim,
                       "test/mca_entropy": mca_entropy, "train/lr": lr_now}, step=global_step)

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{test_psnr:.4f},{test_ssim:.4f},{mca_entropy:.4f},{lr_now:.2e}\n")

        is_best = test_psnr > best_psnr
        if is_best:
            best_psnr = test_psnr
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "best_psnr": best_psnr, "args": vars(args)}
        torch.save(state, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best:
            torch.save(state, os.path.join(args.ckpt_dir, "best_model.pth"))
        elif epoch % args.save_every == 0:
            torch.save(state, os.path.join(args.ckpt_dir, f"epoch_{epoch:04d}.pth"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()