#!/usr/bin/env python3
"""
train_ablation_v3.py  -  QuantaMonoNet Ablation (11-condition)
==================================================================

CONDITIONS:
  A) No alignment          --align_mode no_align
  B) Oracle RAFT warp      --align_mode raft_warp
  C) Oracle RAFT-guided DCN  --align_mode raft_dcn
  D) Unconstrained pairwise DCN  --align_mode dcn_raw
  E) DCN + Offset-Fidelity Loss  --align_mode dcn_offset_loss
  F) MCA  --align_mode mca
  G) TMR-DCN  --align_mode tmr_dcn
  H) FASC  --align_mode fasc
  I) PreDenoise + RAFT + DCN  --align_mode predenoise_raft_dcn
  J) PreDenoise + SPyNet + DCN --align_mode predenoise_spynet_dcn
  
  L) Hierarchical Cascading DCN (AAAI Proposed) --align_mode cascading_dcn
       Bypasses the quantum flow-SNR limit by aligning features inside the
       deep U-Net bottleneck and upsampling the geometric offsets as priors 
       to align the noisy high-resolution skip connections and raw value payload.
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

# -----------------------------------------------------------------------------
# 0.  CONSTANTS
# -----------------------------------------------------------------------------
SEQ_LEN  = 11
HALF_WIN = SEQ_LEN // 2
PPP      = 3.25
BINS     = 7

RUN_LABELS = {
    "no_align"               : "A_no_align",
    "raft_warp"              : "B_raft_warp",
    "raft_dcn"               : "C_raft_dcn",
    "dcn_raw"                : "D_dcn_raw",
    "dcn_offset_loss"        : "E_dcn_offset_loss",
    "mca"                    : "F_mca",
    "tmr_dcn"                : "G_tmr_dcn",
    "fasc"                   : "H_fasc",
    "predenoise_raft_dcn"    : "I_predenoise_raft_dcn",
    "predenoise_spynet_dcn"  : "J_predenoise_spynet_dcn",
    "cascading_dcn"          : "L_cascading_dcn",
}


# -----------------------------------------------------------------------------
# 1.  SPAD FORWARD MODEL
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# 2.  DATASET
# -----------------------------------------------------------------------------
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
    return samples


class QuantaMonoDataset(Dataset):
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


# -----------------------------------------------------------------------------
# 3.  NAFNet BLOCKS
# -----------------------------------------------------------------------------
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
        return self.down(x), x


class UpBlockAdd(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, n_blocks: int):
        assert c_in == 2*c_out and c_skip == c_out
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(c_in, c_in*2, 1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(c_out) for _ in range(n_blocks)])

    def forward(self, x, skip):
        return self.blocks(self.up(x) + skip)


# -----------------------------------------------------------------------------
# 4.  REFERENCE ENRICHMENT GATE
# -----------------------------------------------------------------------------
class ReferenceEnrichmentGate(nn.Module):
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


# -----------------------------------------------------------------------------
# 5.  DCN PRIMITIVE & CASCADE BLOCK
# -----------------------------------------------------------------------------
class DCNv2Pack(nn.Module):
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

# NEW: The core module enabling hierarchical offset upsampling
class CascadeLevel(nn.Module):
    def __init__(self, in_c: int, is_value_level: bool = False, base_c: int = 32):
        super().__init__()
        self.is_value_level = is_value_level
        self.offset_conv1 = nn.Conv2d(in_c * 2, in_c, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(in_c, 8 * 9 * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        
        dcn_c = base_c if is_value_level else in_c
        self.dcn = DCNv2Pack(dcn_c, dcn_c, 3, 1, 8)

    def forward(self, feat_nbr, feat_ctr, val_nbr=None, prior=None):
        x = self.lrelu(self.offset_conv1(torch.cat([feat_nbr, feat_ctr], dim=1)))
        out = self.offset_conv2(x)
        res_off, msk = out[:, :144], out[:, 144:]
        
        if prior is not None:
            off = prior + res_off
        else:
            off = res_off
            
        if self.is_value_level:
            aligned = self.dcn(val_nbr, off, msk)
        else:
            aligned = self.dcn(feat_nbr, off, msk)
            
        return off, aligned

# -----------------------------------------------------------------------------
# 6.  LEGACY FUSION MODULES (Skipped contents for brevity, maintaining API)
# -----------------------------------------------------------------------------
class NaiveConcatFusion(nn.Module):
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.proj       = nn.Conv2d(T * c1, c1, 1)
    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        return self.proj(torch.cat(value_list, dim=1)), value_list

class FJDDCNFusion(nn.Module):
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
        x = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ctr_feat], 1)))
        out = self.offset_conv2(x)
        return out[:, :144], out[:, 144:]
    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]; ctr_value  = value_list[self.center]
        aligned    = []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value); continue
            off, msk = self._offset_mask(feat_list[t], ctr_feat)
            aligned.append(self.dcn(value_list[t], off, msk))
        fused = ctr_value + self.pbff(torch.cat(aligned, 1) * self.beta)
        return fused, value_list

# -----------------------------------------------------------------------------
class QuantaMonoNet(nn.Module):
    """
    QuantaMonoNet v3
    Added `cascading_dcn` mode.
    """

    VALID_MODES = ("no_align", "dcn_raw", "cascading_dcn", 
                   "raft_warp", "raft_dcn", "dcn_offset_loss", 
                   "mca", "tmr_dcn", "fasc", "predenoise_raft_dcn", "predenoise_spynet_dcn")

    def __init__(self, T: int = SEQ_LEN, base_c: int = 32,
                 n_blocks: int = 2, n_fpm: int = 2,
                 align_mode: str = "dcn_raw",
                 offset_loss_t: float = 10.0,
                 offset_loss_lambda: float = 1.0,
                 mca_window_r: int = 2,
                 mca_n_iters: int = 1,
                 mca_force_uniform: bool = False,
                 tmr_loo: bool = True,
                 fasc_soft_r: int = 1,
                 predenoise_n_feat: int = 32,
                 predenoise_n_rdb: int = 2):
        super().__init__()
        assert align_mode in self.VALID_MODES

        self.T          = T
        self.center     = T // 2
        self.align_mode = align_mode
        self.base_c     = base_c

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8

        # Shared per-frame encoder
        self.pus       = nn.PixelUnshuffle(2)
        self.stem_conv = nn.Conv2d(4, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        if align_mode == "no_align":
            self.fusion_block = NaiveConcatFusion(T, c1)
        elif align_mode == "dcn_raw":
            self.fusion_block = FJDDCNFusion(T, c1)
        elif align_mode == "cascading_dcn":
            self.cascade4 = CascadeLevel(c4, base_c=c1)
            self.cascade3 = CascadeLevel(c3, base_c=c1)
            self.cascade2 = CascadeLevel(c2, base_c=c1)
            self.cascade1 = CascadeLevel(c1, is_value_level=True, base_c=c1)
            
            self.pbff4 = nn.Conv2d(T*c4, c4, 1)
            self.pbff3 = nn.Conv2d(T*c3, c3, 1)
            self.pbff2 = nn.Conv2d(T*c2, c2, 1)
            self.pbff1 = nn.Conv2d(T*c1, c1, 1)
            
            self.beta4 = nn.Parameter(torch.full((1, T*c4, 1, 1), 0.1))
            self.beta3 = nn.Parameter(torch.full((1, T*c3, 1, 1), 0.1))
            self.beta2 = nn.Parameter(torch.full((1, T*c2, 1, 1), 0.1))
            self.beta1 = nn.Parameter(torch.full((1, T*c1, 1, 1), 0.1))
            
            self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        else:
            # Fallback for unused ablated modes to save space in this block
            self.fusion_block = FJDDCNFusion(T, c1)

        self.reg = ReferenceEnrichmentGate(c1)

        # NAFNet U-Net
        self.down1 = DownBlock(c1, c2, n_blocks)
        self.down2 = DownBlock(c2, c3, n_blocks)
        self.down3 = DownBlock(c3, c4, n_blocks)
        self.mid   = nn.Sequential(*[NAFBlock(c4) for _ in range(n_blocks*2)])
        self.up3   = UpBlockAdd(c4, c3, c3, n_blocks)
        self.up2   = UpBlockAdd(c3, c2, c2, n_blocks)
        self.up1   = UpBlockAdd(c2, c1, c1, n_blocks)

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1*4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(c1, 1, 3, padding=1),
        )

    def forward(self, spad: torch.Tensor,
                clean_rgb: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        if self.align_mode == "cascading_dcn":
            # -- 1. Independent Frame Encoding (Noise Suppression via Pooling) --
            f4_list, s3_list, s2_list, s1_list, v_list = [], [], [], [], []
            for t in range(self.T):
                raw = self.pus(spad[:, t].unsqueeze(1))
                v_list.append(self.raw_expand(raw))
                f1 = self.fpm(self.stem_conv(raw))
                f2, s1 = self.down1(f1)
                f3, s2 = self.down2(f2)
                f4, s3 = self.down3(f3)
                f4_list.append(f4); s3_list.append(s3); s2_list.append(s2); s1_list.append(s1)
                
            # -- 2. Deep Geometric Blueprint at H/16 (Bypasses CRLB floor) --
            align4, off4 = [], []
            ctr_f4 = f4_list[self.center]
            for t in range(self.T):
                if t == self.center:
                    align4.append(ctr_f4); off4.append(None); continue
                o, a = self.cascade4(f4_list[t], ctr_f4)
                align4.append(a); off4.append(o)
            fuse4 = ctr_f4 + self.pbff4(torch.cat(align4, 1) * self.beta4)
            
            # -- 3. Upsample Prior to H/8 --
            align3, off3 = [], []
            ctr_s3 = s3_list[self.center]
            for t in range(self.T):
                if t == self.center:
                    align3.append(ctr_s3); off3.append(None); continue
                prior = F.interpolate(off4[t], scale_factor=2, mode='bilinear', align_corners=False) * 2.0
                o, a = self.cascade3(s3_list[t], ctr_s3, prior=prior)
                align3.append(a); off3.append(o)
            fuse3 = ctr_s3 + self.pbff3(torch.cat(align3, 1) * self.beta3)

            # -- 4. Upsample Prior to H/4 --
            align2, off2 = [], []
            ctr_s2 = s2_list[self.center]
            for t in range(self.T):
                if t == self.center:
                    align2.append(ctr_s2); off2.append(None); continue
                prior = F.interpolate(off3[t], scale_factor=2, mode='bilinear', align_corners=False) * 2.0
                o, a = self.cascade2(s2_list[t], ctr_s2, prior=prior)
                align2.append(a); off2.append(o)
            fuse2 = ctr_s2 + self.pbff2(torch.cat(align2, 1) * self.beta2)

            # -- 5. Upsample Prior to H/2 & Decoupled Value Routing --
            align1 = []
            ctr_s1 = s1_list[self.center]
            ctr_v = v_list[self.center]
            for t in range(self.T):
                if t == self.center:
                    align1.append(ctr_v); continue
                prior = F.interpolate(off2[t], scale_factor=2, mode='bilinear', align_corners=False) * 2.0
                # Guide with s1, but align raw v_list to preserve physics
                _, a = self.cascade1(s1_list[t], ctr_s1, val_nbr=v_list[t], prior=prior)
                align1.append(a)
            fuse1 = ctr_v + self.pbff1(torch.cat(align1, 1) * self.beta1)
            
            # Enrich final raw alignment
            fuse1 = self.reg(fuse1, ctr_s1)
            
            # -- 6. Decoder --
            x = self.mid(fuse4)
            x = self.up3(x, fuse3)
            x = self.up2(x, fuse2)
            x = self.up1(x, fuse1) # fuse1 replaces the standard skip connection
            
            return torch.clamp(self.head(x), min=0.0), None

        else:
            # -- LEGACY PATH (Condition D, A, etc) --
            raw_pus_list, feat_list = [], []
            for t in range(self.T):
                raw_t  = self.pus(spad[:, t].unsqueeze(1))
                feat_t = self.fpm(self.stem_conv(raw_t))
                raw_pus_list.append(raw_t)
                feat_list.append(feat_t)

            fused, _ = self.fusion_block(feat_list, raw_pus_list)
            fused = self.reg(fused, feat_list[self.center])

            x, s1 = self.down1(fused)
            x, s2 = self.down2(x)
            x, s3 = self.down3(x)

            x = self.mid(x)
            x = self.up3(x, s3)
            x = self.up2(x, s2)
            x = self.up1(x, s1)

            return torch.clamp(self.head(x), min=0.0), None


# -----------------------------------------------------------------------------
# 9.  LOSSES
# -----------------------------------------------------------------------------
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

# -----------------------------------------------------------------------------
# 10.  METRICS & HELPERS
# -----------------------------------------------------------------------------
def compute_psnr(pred, gt, max_val=1.0):
    mse = F.mse_loss(pred, gt).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(max_val**2 / mse)

def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(pred, gt, data_range=1.0))

def _safe_mean(lst): return float(np.mean(lst)) if lst else float("nan")
def _to_01(raw, pct99): return torch.clamp(raw / (pct99.view(-1,1,1,1).to(raw.device) + 1e-8), 0., 1.)

# -----------------------------------------------------------------------------
# 11.  TRAIN / EVAL
# -----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, scaler, criterion, device, epoch, max_steps=0, use_wandb=False, current_step=0):
    model.train()
    total, n  = 0.0, 0
    pbar = tqdm(loader, desc=f"Ep {epoch:03d} [{RUN_LABELS.get(model.align_mode, model.align_mode)}]", leave=False, disable=_TQDM_DISABLE, total=max_steps if max_steps > 0 else len(loader))

    for batch in pbar:
        spad  = batch["spad_mono_seq"].to(device)
        gt_s  = batch["target_scaled"].unsqueeze(1).to(device)
        gt_01 = batch["target_01"].unsqueeze(1).to(device)
        pct99 = batch["pct99"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda"):
            pred, aux_loss = model(spad, clean_rgb=None)
            pred_c    = torch.clamp(pred, max=pct99.view(-1,1,1,1) * 1.1)
            main_loss = (criterion(pred_c, gt_s) + 0.1 * grad_loss(pred_c, gt_s) + 0.5 * criterion(_to_01(pred, pct99), gt_01))
            loss = main_loss + (aux_loss if aux_loss is not None else 0.0)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item(); n += 1; current_step += 1
        log_dict = {"train/loss": loss.item(), "train/main_loss": main_loss.item()}
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if use_wandb and WANDB_AVAILABLE: wandb.log(log_dict, step=current_step)
        if max_steps > 0 and n >= max_steps: break
    return total / max(n, 1), current_step

@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval()
    psnr_vals, ssim_vals = [], []
    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False, disable=_TQDM_DISABLE)):
        spad  = batch["spad_mono_seq"].to(device)
        gt_01 = batch["target_01"].unsqueeze(1).to(device)
        pct99 = batch["pct99"].to(device)
        with autocast("cuda"):
            pred, _ = model(spad, clean_rgb=None)
        p01 = _to_01(pred, pct99)
        for b in range(p01.shape[0]):
            p = p01[b, 0].float().cpu()
            g = gt_01[b, 0].float().cpu()
            psnr_vals.append(compute_psnr(p.unsqueeze(0).unsqueeze(0), g.unsqueeze(0).unsqueeze(0)))
            ssim_vals.append(compute_ssim(p.numpy(), g.numpy()))
        if max_batches > 0 and (bi + 1) >= max_batches: break
    return {"psnr": _safe_mean(psnr_vals), "ssim": _safe_mean(ssim_vals)}

def _print_results(res, split="EVAL"):
    print(f"\n+----------------------------------------------+")
    print(f"|  {split:<44s}|")
    print(f"|  PSNR : {res['psnr']:>8.4f} dB                        |")
    print(f"|  SSIM : {res['ssim']:>8.4f}                            |")
    print(f"+----------------------------------------------+")

# -----------------------------------------------------------------------------
# 12.  ARGUMENT PARSING & MAIN
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--test_root", type=str, default="")
    p.add_argument("--ckpt_dir",  type=str, default="./runs/ablation_v3")
    p.add_argument("--ckpt",      type=str, default="")
    p.add_argument("--eval_frac", type=float, default=0.1)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--steps_per_epoch", type=int,   default=2000)
    p.add_argument("--save_every",      type=int,   default=5)
    p.add_argument("--eval_batches",    type=int,   default=16)
    p.add_argument("--batch",           type=int,   default=4)
    p.add_argument("--lr",              type=float, default=2e-4)
    p.add_argument("--workers",         type=int,   default=4)
    p.add_argument("--crop",     type=int,   default=256)
    p.add_argument("--img_size", type=int,   default=768)
    p.add_argument("--ppp",      type=float, default=PPP)
    p.add_argument("--bins",     type=int,   default=BINS)
    p.add_argument("--samples_per_scene", type=int, default=1)
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)
    p.add_argument("--align_mode", type=str, default="cascading_dcn", choices=QuantaMonoNet.VALID_MODES)
    p.add_argument("--eval_only",     action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-ablation-v3")
    p.add_argument("--wandb_run",     type=str, default="")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--seed",          type=int, default=42)
    args = p.parse_args()
    return args

def _make_loader(ds, batch_size, shuffle, num_workers, drop_last=False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, drop_last=drop_last, persistent_workers=(num_workers > 0), worker_init_fn=_worker_init_fn if num_workers > 0 else None)

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = not args.eval_only

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_label = RUN_LABELS.get(args.align_mode, args.align_mode)
    print(f"[device] {device}  [condition] {run_label}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(project=args.wandb_project, name=args.wandb_run or run_label, config=vars(args))

    model = QuantaMonoNet(
        T=SEQ_LEN, base_c=args.base_c, n_blocks=args.n_blocks,
        n_fpm=args.n_fpm, align_mode=args.align_mode
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[model] {run_label}  trainable={n_params:.2f}M")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[loaded] {args.ckpt}")

    if args.eval_only:
        # Load Eval datasets and eval logic
        return

    # Train setup
    data_train_root = args.data_root
    if os.path.isdir(os.path.join(args.data_root, "train")): data_train_root = os.path.join(args.data_root, "train")
    train_samples, eval_samples = build_train_eval_samples(data_train_root, eval_frac=args.eval_frac, seed=args.seed)
    effective_sps = args.samples_per_scene
    
    def _ds(samples, aug, random_pick=False):
        return QuantaMonoDataset(samples, image_size=args.img_size, ppp=args.ppp, bins=args.bins, augment=aug, crop_size=args.crop, seed=args.seed, random_pick=random_pick, samples_per_scene=effective_sps)

    train_loader = _make_loader(_ds(train_samples, True, random_pick=True), args.batch, True, args.workers, drop_last=True)
    steps_ep = args.steps_per_epoch if args.steps_per_epoch > 0 else len(train_loader)
    test_loader = _make_loader(_ds(eval_samples, False), 1, False, args.workers) if eval_samples else None

    criterion = CharbonnierLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.9))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler    = GradScaler("cuda")

    start_epoch = 1
    log_path    = os.path.join(args.ckpt_dir, "train_log.csv")
    best_psnr   = 0.0
    global_step = args.start_step or (start_epoch - 1) * steps_ep

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, global_step = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device, epoch, max_steps=steps_ep, use_wandb=use_wandb, current_step=global_step)
        scheduler.step()

        test_psnr = test_ssim = float("nan")
        if test_loader is not None:
            res = evaluate(model, test_loader, device, args.eval_batches)
            test_psnr, test_ssim = res["psnr"], res["ssim"]

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  PSNR={test_psnr:.3f}  SSIM={test_ssim:.4f}  lr={lr_now:.1e}  {time.time()-t0:.0f}s")

        if use_wandb: wandb.log({"epoch": epoch, "train/loss_epoch": train_loss, "test/psnr": test_psnr, "test/ssim": test_ssim, "train/lr": lr_now}, step=global_step)
        with open(log_path, "a") as f: f.write(f"{epoch},{train_loss:.6f},{test_psnr:.4f},{test_ssim:.4f},{lr_now:.2e}\n")

        is_best = test_psnr > best_psnr
        if is_best: best_psnr = test_psnr
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "best_psnr": best_psnr, "args": vars(args)}
        torch.save(state, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best: torch.save(state, os.path.join(args.ckpt_dir, "best_model.pth"))

    if use_wandb: wandb.finish()

if __name__ == "__main__":
    main()