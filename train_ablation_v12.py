#!/usr/bin/env python3
"""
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
  
  K) Deep Feature DCN (Diagnostic)  --align_mode deep_dcn
       Used with --align_depth (0=H/2, 1=H/4, 2=H/8, 3=H/16)
       Frames are processed independently down to `align_depth`, fused, 
       then propagated through the rest of the U-Net. Used to generate
       the empirical Flow-SNR curve for the AAAI paper.

  L) Single Frame          --align_mode single_frame
       Absolute temporal floor. Extracts FPM features for all frames 
       but only passes the center frame forward. 

  M) Joint T-Frame DCN     --align_mode joint_dcn
       All T FPM features concatenated -> ALL T offset sets predicted simultaneously.
"""the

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
    "deep_dcn"               : "K_deep_dcn",
    "single_frame"           : "L_single_frame",
    "joint_dcn"              : "M_joint_dcn",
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
    print(f"[test] {len(dirs)} scenes - {len(samples)} samples")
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
    """Per-pixel soft blend: w fused + (1-w) centre. Zero-init - equal blend."""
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
# 5.  RAFT & SPyNet HELPERS
# -----------------------------------------------------------------------------
def _load_raft():
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    weights = Raft_Large_Weights.DEFAULT
    model   = raft_large(weights=weights)
    for p in model.parameters():
        p.requires_grad_(False)
    model._raft_transforms = weights.transforms()
    return model


def _raft_flows(raft_model, clean_rgb: torch.Tensor, center: int) -> torch.Tensor:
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
            flow      = raft_model(ctr_in, nbr_in)[-1]
            flows.append(torch.stack([flow[:, 1], flow[:, 0]], dim=1))
    return torch.stack(flows, dim=1)


class SpyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        # Input channels: 1 (ref) + 1 (warped_nbr) + 2 (flow) = 4 channels
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, 3, 1, 1)
        )

    def forward(self, x):
        return self.net(x)


class SpyNet(nn.Module):
    """
    Lightweight, multi-scale optical flow estimator used in QUIVER.
    Modified for 1-channel grayscale SPAD inputs. Outputs flow as (dy, dx).
    """
    def __init__(self):
        super().__init__()
        self.basic_modules = nn.ModuleList([SpyNetBasicModule() for _ in range(6)])
        
        # Initialize with standard Kaiming to train from scratch on noisy data
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, ref, supp):
        # ref, supp: (B, 1, H, W)
        ref_pyramid = [ref]
        supp_pyramid = [supp]
        
        # Build 6-level pyramid
        for _ in range(5):
            ref_pyramid.append(F.avg_pool2d(ref_pyramid[-1], 2, stride=2))
            supp_pyramid.append(F.avg_pool2d(supp_pyramid[-1], 2, stride=2))

        # Initial zero flow at lowest resolution
        B, _, H_low, W_low = ref_pyramid[-1].shape
        flow = torch.zeros(B, 2, H_low, W_low, device=ref.device, dtype=ref.dtype)

        # Process from lowest to highest resolution
        for i in range(6):
            ref_lvl = ref_pyramid[5 - i]
            supp_lvl = supp_pyramid[5 - i]
            B, _, H, W = ref_lvl.shape

            if i > 0:
                # Upsample flow to current level
                flow = F.interpolate(flow, size=(H, W), mode='bilinear', align_corners=False) * 2.0

            # Warp supp_lvl using current flow
            grid_y, grid_x = torch.meshgrid(
                torch.arange(0, H, device=ref.device, dtype=ref.dtype),
                torch.arange(0, W, device=ref.device, dtype=ref.dtype), 
                indexing='ij'
            )
            
            # Flow expects (dy, dx), but grid_sample expects (x, y) in the last dimension
            vgrid_y = grid_y.unsqueeze(0) + flow[:, 0]
            vgrid_x = grid_x.unsqueeze(0) + flow[:, 1]
            
            # Normalize to [-1, 1] for grid_sample
            vgrid_x = 2.0 * vgrid_x / max(W - 1, 1) - 1.0
            vgrid_y = 2.0 * vgrid_y / max(H - 1, 1) - 1.0
            vgrid_scaled = torch.stack((vgrid_x, vgrid_y), dim=3)
            
            supp_warped = F.grid_sample(
                supp_lvl, vgrid_scaled, mode='bilinear', padding_mode='zeros', align_corners=True
            )

            # Concatenate ref, warped_supp, and flow -> predict residual flow
            flow_res = self.basic_modules[i](torch.cat([ref_lvl, supp_warped, flow], dim=1))
            flow = flow + flow_res

        return flow # Returns (B, 2, H, W) where channel 0 is dy, channel 1 is dx


# -----------------------------------------------------------------------------
# 6.  DCN PRIMITIVE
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


# -----------------------------------------------------------------------------
# 7.  FUSION MODULES
# -----------------------------------------------------------------------------

class NaiveConcatFusion(nn.Module):
    """Condition A - No alignment. Temporal-pooling floor."""
    def __init__(self, T: int, c1: int):
        super().__init__()
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.proj       = nn.Conv2d(T * c1, c1, 1)

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        fused      = self.proj(torch.cat(value_list, dim=1))
        return fused, value_list


class SingleFrameFusion(nn.Module):
    """
    Condition L - single centre frame only. Absolute temporal floor.
    All 11 frames are still encoded through the shared FPM (weight sharing
    is preserved) but only the centre-frame feature is passed forward.
    Cleanly isolates temporal context from all other design choices.
    """
    def __init__(self, c1: int):
        super().__init__()
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)

    def forward(self, feat_list, raw_pus_list, **kwargs):
        center     = len(feat_list) // 2
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        return feat_list[center], value_list


class JointTFrameDCNFusion(nn.Module):
    """
    Condition M - Joint T-frame DCN (v5 FJDDCNFusion architecture).
    Differs from pairwise condition D in three ways:
      1. JOINT: all T FPM features concatenated -> ALL T offset sets predicted
         simultaneously. Frame t sees every other frame before deciding offsets.
      2. G_total = T*(c1//16) = 22 deformable groups (vs 8 in D).
      3. value_proj: learned group-wise mixing on raw-expanded values.
      4. Custom batched grid_sample DCN (not torchvision deform_conv2d).
      5. LayerNorm on FPM features before concatenation.
    """
    def __init__(self, T: int = 11, c1: int = 32, K: int = 9):
        super().__init__()
        assert c1 % 16 == 0
        self.T      = T
        self.K      = K
        self.c1     = c1
        self.center = T // 2
        self.G_pf   = c1 // 16         # 2 groups per frame
        self.G_total = T * self.G_pf   # 22 total groups
        self.Cp     = 16               # channels per group
        self.in_c   = T * c1           # 352 joint channels

        self.norm_fpm    = nn.LayerNorm(c1)
        self.offset_proj = nn.Sequential(
            nn.Conv2d(self.in_c, self.in_c, 3, padding=1, groups=self.in_c),
            nn.Conv2d(self.in_c, self.G_total * K * 3, 1),
        )
        nn.init.zeros_(self.offset_proj[-1].weight)
        nn.init.zeros_(self.offset_proj[-1].bias)

        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.value_proj = nn.Conv2d(self.in_c, self.in_c, 1, groups=self.G_total)
        self.pbff       = nn.Conv2d(self.in_c, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, self.in_c, 1, 1), 0.1))

        ks = [-1, 0, 1]
        self.register_buffer(
            "_base_grid",
            torch.tensor([[py, px] for py in ks for px in ks], dtype=torch.float32),
        )  # (K=9, 2)

    def forward(self, feat_list, raw_pus_list, **kwargs):
        B, _, H, W = feat_list[0].shape

        normed    = [self.norm_fpm(f.permute(0,2,3,1)).permute(0,3,1,2)
                     for f in feat_list]
        joint_fpm = torch.cat(normed, dim=1)

        pred    = self.offset_proj(joint_fpm)
        offsets = pred[:, :self.G_total * self.K * 2]
        mod     = torch.sigmoid(pred[:, self.G_total * self.K * 2:])

        raw_exp   = [self.raw_expand(r) for r in raw_pus_list]
        v         = self.value_proj(torch.cat(raw_exp, dim=1))

        gy = torch.arange(H, device=v.device, dtype=v.dtype)
        gx = torch.arange(W, device=v.device, dtype=v.dtype)
        p0_y, p0_x = torch.meshgrid(gy, gx, indexing="ij")
        base_y = p0_y.unsqueeze(0) + self._base_grid[:, 0].view(self.K, 1, 1)
        base_x = p0_x.unsqueeze(0) + self._base_grid[:, 1].view(self.K, 1, 1)

        group_outs = []
        for g in range(self.G_total):
            o_g = offsets[:, g*self.K*2:(g+1)*self.K*2].view(B, self.K, 2, H, W)
            m_g = mod    [:, g*self.K  :(g+1)*self.K  ]
            v_g = v      [:, g*self.Cp :(g+1)*self.Cp ]

            ny = (base_y.unsqueeze(0) + o_g[:, :, 0]) / (H - 1) * 2 - 1
            nx = (base_x.unsqueeze(0) + o_g[:, :, 1]) / (W - 1) * 2 - 1

            v_rep = v_g.unsqueeze(1).expand(-1, self.K, -1, -1, -1)
            v_rep = v_rep.reshape(B * self.K, self.Cp, H, W)

            grid  = torch.stack([nx, ny], dim=-1).reshape(B * self.K, H, W, 2)
            samp = F.grid_sample(v_rep, grid, mode="bilinear",
                                 padding_mode="zeros", align_corners=True
                                 ).view(B, self.K, self.Cp, H, W)

            group_outs.append((m_g.unsqueeze(2) * samp).sum(dim=1))

        aligned = torch.cat(group_outs, dim=1)
        fused   = raw_exp[self.center] + self.pbff(aligned * self.beta)
        return fused, raw_exp  # raw_exp[center] used as REG anchor in forward()


class RAFTWarpFusion(nn.Module):
    """Condition B - Oracle pixel-space RAFT warp."""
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
        ).view(B, self.T-1, 2, Hh, Wh) * 0.5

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
        return fused, aligned


class RAFTDCNFusion(nn.Module):
    """Condition C - Oracle RAFT-guided DCN."""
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
    """Condition D - Unconstrained pairwise FPM-Guided DCN."""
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
    Condition G - Temporal Mean Reference DCN.
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32,
                 deformable_groups: int = 8, leave_one_out: bool = True):
        super().__init__()
        self.T             = T
        self.c1            = c1
        self.center        = T // 2
        self.leave_one_out = leave_one_out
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

    def _offset_mask(self, nbr_feat, ref_feat):
        K, dg = 9, self.dcn.deformable_groups
        x   = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ref_feat], 1)))
        out = self.offset_conv2(x)
        return out[:, :2*dg*K], out[:, 2*dg*K:]

    def forward(self, feat_list, raw_pus_list, **kwargs):
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_value  = value_list[self.center]
        sum_feat   = torch.stack(feat_list, 0).sum(0)

        aligned = []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value); continue
            if self.leave_one_out:
                ref_feat = (sum_feat - feat_list[t]) / (self.T - 1)
            else:
                ref_feat = sum_feat / self.T
            off, msk = self._offset_mask(feat_list[t], ref_feat)
            aligned.append(self.dcn(value_list[t], off, msk))

        fused = ctr_value + self.pbff(torch.cat(aligned, 1) * self.beta)
        return fused, value_list


class FJDDCNOffsetLossFusion(nn.Module):
    """Condition E - Pairwise DCN with Offset-Fidelity Loss (Chan et al. AAAI 2021)."""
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
            diff      = torch.abs(offset - flow_tiled)
            heaviside = (diff > self.offset_loss_t).detach().float()
            total     = total + (heaviside * diff).mean()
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
    """Condition F - Marginalized Correspondence Aggregation."""
    def __init__(self, T: int = SEQ_LEN, c1: int = 32,
                 window_r: int = 2, n_iters: int = 1,
                 force_uniform: bool = False):
        super().__init__()
        self.T             = T
        self.center        = T // 2
        self.c1            = c1
        self.r             = window_r
        self.n_iters       = n_iters
        self.force_uniform = force_uniform
        self.log_tau       = nn.Parameter(torch.zeros(1))
        self.raw_expand    = nn.Conv2d(4, c1, 1, bias=False)
        self.pbff          = nn.Conv2d(T * c1, c1, 1)
        self.beta          = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    def _windowed_corr(self, feat_t, R):
        B, c, H, W = feat_t.shape
        win = 2 * self.r + 1
        fn  = F.normalize(feat_t, dim=1)
        rn  = F.normalize(R,      dim=1)
        patches = F.unfold(fn, kernel_size=win, padding=self.r)
        patches = patches.view(B, c, win*win, H*W)
        query   = rn.view(B, c, 1, H*W)
        scores  = (patches * query).sum(dim=1)
        return scores.view(B, win*win, H, W)

    def _weighted_agg(self, val_t, weights):
        B, c, H, W = val_t.shape
        win     = 2 * self.r + 1
        patches = F.unfold(val_t, kernel_size=win, padding=self.r)
        patches = patches.view(B, c, win*win, H*W)
        w       = weights.view(B, 1, win*win, H*W)
        return (patches * w).sum(dim=2).view(B, c, H, W)

    def forward(self, feat_list, raw_pus_list, **kwargs):
        tau        = self.log_tau.exp() + 1e-4
        value_list = [self.raw_expand(rp) for rp in raw_pus_list]
        ctr_value  = value_list[self.center]
        R          = torch.stack(feat_list, dim=0).mean(dim=0)

        for k in range(self.n_iters):
            aligned_vals        = []
            need_ref_update     = (k < self.n_iters - 1)
            aligned_feats       = [feat_list[self.center]] if need_ref_update else []

            for t in range(self.T):
                if t == self.center:
                    aligned_vals.append(ctr_value); continue
                corr = self._windowed_corr(feat_list[t], R)
                if self.force_uniform:
                    win_sq  = (2 * self.r + 1) ** 2
                    weights = torch.full_like(corr, 1.0 / win_sq)
                else:
                    weights = F.softmax(corr / tau, dim=1)
                agg_val = self._weighted_agg(value_list[t], weights)
                aligned_vals.append(agg_val)
                if need_ref_update:
                    aligned_feats.append(self._weighted_agg(feat_list[t], weights))

            if need_ref_update:
                R = torch.stack(aligned_feats, dim=0).mean(dim=0)

        fused = ctr_value + self.pbff(torch.cat(aligned_vals, dim=1) * self.beta)
        return fused, value_list


class FASCFusion(nn.Module):
    """Condition H - Flow-Anchored Soft Correspondence (FASC)."""
    def __init__(self, T: int = SEQ_LEN, c1: int = 32, soft_r: int = 1):
        super().__init__()
        self.T      = T
        self.center = T // 2
        self.c1     = c1
        self.r      = soft_r

        self.offset_conv1 = nn.Conv2d(c1 * 2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, 2, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.pbff = nn.Conv2d(T * c1, c1, 1)
        self.beta = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    def _predict_offset(self, feat_t: torch.Tensor,
                        feat_ctr: torch.Tensor) -> torch.Tensor:
        x = self.lrelu(self.offset_conv1(torch.cat([feat_t, feat_ctr], dim=1)))
        return self.offset_conv2(x)

    def _build_grid(self, offset: torch.Tensor,
                    di: int, dj: int, H: int, W: int) -> torch.Tensor:
        B      = offset.shape[0]
        device = offset.device
        dtype  = offset.dtype

        ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")            
        base_y = gy.unsqueeze(0).expand(B, -1, -1)                
        base_x = gx.unsqueeze(0).expand(B, -1, -1)

        sy_scale = 2.0 / max(H - 1, 1)
        sx_scale = 2.0 / max(W - 1, 1)

        sample_y = base_y + offset[:, 0] * sy_scale + di * sy_scale  
        sample_x = base_x + offset[:, 1] * sx_scale + dj * sx_scale
        return torch.stack([sample_x, sample_y], dim=-1)              

    def _soft_aggregate(self, feat_t: torch.Tensor,
                        val_t: torch.Tensor, feat_ctr: torch.Tensor,
                        offset: torch.Tensor) -> torch.Tensor:
        B, c, H, W = feat_t.shape
        tau    = self.log_tau.exp() + 1e-4
        fn_ctr = F.normalize(feat_ctr, dim=1)  

        grids  = []
        scores = []
        for di in range(-self.r, self.r + 1):
            for dj in range(-self.r, self.r + 1):
                grid = self._build_grid(offset, di, dj, H, W)
                grids.append(grid)

                f_s = F.grid_sample(feat_t, grid,
                                    mode="bilinear", padding_mode="zeros",
                                    align_corners=True)              
                sim = (F.normalize(f_s, dim=1) * fn_ctr
                       ).sum(dim=1, keepdim=True) / tau              
                scores.append(sim)

        weights = F.softmax(torch.cat(scores, dim=1), dim=1)                          

        agg = val_t.new_zeros(B, c, H, W)
        for k, grid in enumerate(grids):
            v_s = F.grid_sample(val_t, grid,
                                mode="bilinear", padding_mode="zeros",
                                align_corners=True)                  
            agg = agg + weights[:, k : k + 1] * v_s
        return agg   

    def forward(self, feat_list: List[torch.Tensor],
                raw_pus_list: List[torch.Tensor],
                **kwargs) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        ctr_feat   = feat_list[self.center]
        ctr_value  = value_list[self.center]

        aligned = []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value)
                continue
            offset = self._predict_offset(feat_list[t], ctr_feat)  
            agg    = self._soft_aggregate(
                feat_list[t], value_list[t], ctr_feat, offset)
            aligned.append(agg)

        fused = ctr_value + self.pbff(torch.cat(aligned, dim=1) * self.beta)
        return fused, value_list


# -----------------------------------------------------------------------------
# PRE-DENOISERS (Shared by conditions I and J)
# -----------------------------------------------------------------------------
class ResidualDenseBlock(nn.Module):
    def __init__(self, n_feat: int = 32, growth_c: int = 32,
                 n_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(nn.Sequential(
                nn.Conv2d(n_feat + i * growth_c, growth_c, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ))
        self.lff   = nn.Conv2d(n_feat + n_layers * growth_c, n_feat, 1)
        self.scale = 0.2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for layer in self.layers:
            feats.append(layer(torch.cat(feats, dim=1)))
        return x + self.scale * self.lff(torch.cat(feats, dim=1))


class SPADSingleFrameDenoiser(nn.Module):
    def __init__(self, n_feat: int = 32, n_rdb: int = 2,
                 growth_c: int = 32, n_layers: int = 4):
        super().__init__()
        self.head = nn.Conv2d(1, n_feat, 3, padding=1)
        self.body = nn.Sequential(
            *[ResidualDenseBlock(n_feat, growth_c, n_layers) for _ in range(n_rdb)])
        self.tail = nn.Conv2d(n_feat, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x + self.tail(self.body(self.head(x))), 0.0, 1.0)


class PreDenoiseRaftDCNFusion(nn.Module):
    """Condition I - Pre-Denoise + RAFT + DCN (Frozen RAFT)."""
    def __init__(self, T: int = SEQ_LEN, c1: int = 32,
                 predenoise_n_feat: int = 32, predenoise_n_rdb: int = 2,
                 deformable_groups: int = 8):
        super().__init__()
        self.T      = T
        self.center = T // 2
        self.c1     = c1
        dg          = deformable_groups
        K           = 9

        self.denoiser = SPADSingleFrameDenoiser(
            n_feat=predenoise_n_feat, n_rdb=predenoise_n_rdb)
        self.pus_op = nn.PixelUnshuffle(2)
        self.dn_proj = nn.Conv2d(4, c1, 1, bias=False)
        self._raft = _load_raft()

        self.offset_conv1 = nn.Conv2d(c1 * 2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg * K * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu      = nn.LeakyReLU(0.1, inplace=True)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, 3, 1, deformable_groups)
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    def train(self, mode: bool = True):
        super().train(mode)
        self._raft.eval()
        return self

    def _compute_flows(self, denoised_list: List[torch.Tensor]) -> torch.Tensor:
        B, _, H, W = denoised_list[0].shape
        transforms  = self._raft._raft_transforms

        ctr_gray    = denoised_list[self.center].detach().repeat(1, 3, 1, 1)
        ctr_in, _   = transforms(ctr_gray, ctr_gray)
        ctr_in      = ctr_in.to(denoised_list[0].device)

        flows = []
        with torch.no_grad():
            for t in range(self.T):
                if t == self.center:
                    continue
                nbr_gray   = denoised_list[t].detach().repeat(1, 3, 1, 1)
                _, nbr_in  = transforms(ctr_gray, nbr_gray)
                nbr_in     = nbr_in.to(ctr_in.device)
                flow       = self._raft(ctr_in, nbr_in)[-1] 
                flows.append(torch.stack([flow[:, 1], flow[:, 0]], dim=1))

        return torch.stack(flows, dim=1) 

    def _offset_mask(self, enh_nbr, enh_ctr, flow_prior):
        dg  = self.dcn.deformable_groups
        K   = 9
        B, _, H, W = enh_nbr.shape

        x   = self.lrelu(self.offset_conv1(torch.cat([enh_nbr, enh_ctr], dim=1)))
        out = self.offset_conv2(x)
        res = out[:, :2 * dg * K]
        msk = out[:, 2 * dg * K:]

        dy    = flow_prior[:, 0:1].expand(B, dg * K, H, W)
        dx    = flow_prior[:, 1:2].expand(B, dg * K, H, W)
        prior = torch.stack([dy, dx], dim=2).reshape(B, 2 * dg * K, H, W)

        return prior + res, msk

    def forward(self, feat_list, raw_pus_list, spad_seq=None, **kwargs):
        assert spad_seq is not None, "PreDenoiseRaftDCNFusion requires spad_seq kwarg"
        B, T_in, H_full, W_full = spad_seq.shape
        Hh, Wh = H_full // 2, W_full // 2

        denoised_list = [
            self.denoiser(spad_seq[:, t].unsqueeze(1))
            for t in range(self.T)
        ]

        flows_full = self._compute_flows(denoised_list) 
        flows = F.interpolate(
            flows_full.view(B * (self.T - 1), 2, H_full, W_full),
            size=(Hh, Wh), mode="bilinear", align_corners=False,
        ).view(B, self.T - 1, 2, Hh, Wh) * 0.5 

        enh_feat_list = []
        for t in range(self.T):
            denoised_pus_t = self.pus_op(denoised_list[t]) 
            dn_feat_t      = self.dn_proj(denoised_pus_t)  
            enh_feat_list.append(feat_list[t] + dn_feat_t) 

        value_list = [self.raw_expand(r) for r in raw_pus_list]
        enh_ctr    = enh_feat_list[self.center]
        ctr_value  = value_list[self.center]

        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value)
                continue
            off, msk = self._offset_mask(enh_feat_list[t], enh_ctr, flows[:, nbr_idx])
            aligned.append(self.dcn(value_list[t], off, msk))
            nbr_idx += 1

        fused = ctr_value + self.pbff(torch.cat(aligned, dim=1) * self.beta)
        return fused, value_list


# -----------------------------------------------------------------------------
# CONDITION J - PRE-DENOISE + SPYNET + DCN
# -----------------------------------------------------------------------------
class PreDenoiseSpyNetDCNFusion(nn.Module):
    """
    Condition J - True QUIVER Architecture: PreDenoise + Trainable SPyNet + DCN.
    The denoiser receives gradients through BOTH the SPyNet flow path 
    and the feature projection path.
    """
    def __init__(self, T: int = SEQ_LEN, c1: int = 32,
                 predenoise_n_feat: int = 32, predenoise_n_rdb: int = 2,
                 deformable_groups: int = 8):
        super().__init__()
        self.T      = T
        self.center = T // 2
        self.c1     = c1
        dg          = deformable_groups
        K           = 9

        # QUIVER-style single-frame denoiser (shared across frames)
        self.denoiser = SPADSingleFrameDenoiser(
            n_feat=predenoise_n_feat, n_rdb=predenoise_n_rdb)

        self.pus_op = nn.PixelUnshuffle(2)
        self.dn_proj = nn.Conv2d(4, c1, 1, bias=False)

        # SPyNet replaces RAFT - Fully Trainable
        self.spynet = SpyNet()

        # DCN with residual flow prior
        self.offset_conv1 = nn.Conv2d(c1 * 2, c1, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c1, dg * K * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu      = nn.LeakyReLU(0.1, inplace=True)
        self.raw_expand = nn.Conv2d(4, c1, 1, bias=False)
        self.dcn        = DCNv2Pack(c1, c1, 3, 1, deformable_groups)
        self.pbff       = nn.Conv2d(T * c1, c1, 1)
        self.beta       = nn.Parameter(torch.full((1, T * c1, 1, 1), 0.1))

    def _compute_flows(self, denoised_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Runs trainable SPyNet on denoised frames. 
        NO DETACHING -> gradients flow back into the denoiser through flow prediction!
        """
        ctr_in = denoised_list[self.center]
        flows = []
        
        for t in range(self.T):
            if t == self.center:
                continue
            nbr_in = denoised_list[t]
            # SPyNet predicts flow (B, 2, H, W) in (dy, dx) pixel units
            flow = self.spynet(ctr_in, nbr_in) 
            flows.append(flow)

        return torch.stack(flows, dim=1)   # (B, T-1, 2, H, W)

    def _offset_mask(self, enh_nbr, enh_ctr, flow_prior):
        dg = self.dcn.deformable_groups
        K  = 9
        B, _, H, W = enh_nbr.shape

        x   = self.lrelu(self.offset_conv1(torch.cat([enh_nbr, enh_ctr], dim=1)))
        out = self.offset_conv2(x)
        res = out[:, :2 * dg * K]
        msk = out[:, 2 * dg * K:]

        dy    = flow_prior[:, 0:1].expand(B, dg * K, H, W)
        dx    = flow_prior[:, 1:2].expand(B, dg * K, H, W)
        prior = torch.stack([dy, dx], dim=2).reshape(B, 2 * dg * K, H, W)

        return prior + res, msk

    def forward(self, feat_list, raw_pus_list, spad_seq=None, **kwargs):
        assert spad_seq is not None, "Requires spad_seq kwarg"
        B, T_in, H_full, W_full = spad_seq.shape
        Hh, Wh = H_full // 2, W_full // 2

        # Step 1: Pre-denoising (Retains gradients)
        denoised_list = [
            self.denoiser(spad_seq[:, t].unsqueeze(1))
            for t in range(self.T)
        ]

        # Step 2: Trainable SPyNet Flow
        flows_full = self._compute_flows(denoised_list) 
        flows = F.interpolate(
            flows_full.view(B * (self.T - 1), 2, H_full, W_full),
            size=(Hh, Wh), mode="bilinear", align_corners=False,
        ).view(B, self.T - 1, 2, Hh, Wh) * 0.5 

        # Step 3: Enhance Features
        enh_feat_list = []
        for t in range(self.T):
            denoised_pus_t = self.pus_op(denoised_list[t]) 
            dn_feat_t      = self.dn_proj(denoised_pus_t)  
            enh_feat_list.append(feat_list[t] + dn_feat_t)

        # Step 4: DCN Alignment
        value_list = [self.raw_expand(r) for r in raw_pus_list]
        enh_ctr    = enh_feat_list[self.center]
        ctr_value  = value_list[self.center]

        aligned, nbr_idx = [], 0
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_value)
                continue
            off, msk = self._offset_mask(enh_feat_list[t], enh_ctr, flows[:, nbr_idx])
            aligned.append(self.dcn(value_list[t], off, msk))
            nbr_idx += 1

        fused = ctr_value + self.pbff(torch.cat(aligned, dim=1) * self.beta)
        return fused, value_list

# -----------------------------------------------------------------------------
# CONDITION K - DEEP FEATURE DCN (Diagnostic Curve Generator)
# -----------------------------------------------------------------------------
class DeepFeatureDCNFusion(nn.Module):
    """
    Generalized DCN fusion for deep latent representations. 
    Unlike FJDDCN, it warps the deep features directly rather than maintaining 
    a decoupled raw value path, allowing it to aggregate signals at varying network depths.
    Used for diagnostic proofs of the flow-SNR theorem.
    """
    def __init__(self, T: int, c: int, deformable_groups: int = 8):
        super().__init__()
        self.T = T
        self.center = T // 2
        K = 9; dg = deformable_groups
        self.offset_conv1 = nn.Conv2d(c * 2, c, 3, padding=1)
        self.offset_conv2 = nn.Conv2d(c, dg * K * 3, 3, padding=1)
        nn.init.zeros_(self.offset_conv2.weight)
        nn.init.zeros_(self.offset_conv2.bias)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        
        self.dcn = DCNv2Pack(c, c, 3, 1, deformable_groups)
        self.pbff = nn.Conv2d(T * c, c, 1)
        self.beta = nn.Parameter(torch.full((1, T * c, 1, 1), 0.1))
        
    def _offset_mask(self, nbr_feat, ctr_feat):
        K, dg = 9, self.dcn.deformable_groups
        x = self.lrelu(self.offset_conv1(torch.cat([nbr_feat, ctr_feat], 1)))
        out = self.offset_conv2(x)
        return out[:, :2*dg*K], out[:, 2*dg*K:]
        
    def forward(self, feat_list):
        ctr_feat = feat_list[self.center]
        aligned = []
        for t in range(self.T):
            if t == self.center:
                aligned.append(ctr_feat)
                continue
            off, msk = self._offset_mask(feat_list[t], ctr_feat)
            aligned.append(self.dcn(feat_list[t], off, msk))
        fused = ctr_feat + self.pbff(torch.cat(aligned, 1) * self.beta)
        return fused, None


# -----------------------------------------------------------------------------
class QuantaMonoNet(nn.Module):
    """
    QuantaMonoNet v3.
    """

    VALID_MODES = ("no_align", "raft_warp", "raft_dcn",
                   "dcn_raw", "dcn_offset_loss", "mca", "tmr_dcn",
                   "fasc", "predenoise_raft_dcn", "predenoise_spynet_dcn",
                   "deep_dcn", "single_frame", "joint_dcn")

    def __init__(self, T: int = SEQ_LEN, base_c: int = 32,
                 n_blocks: int = 2, n_fpm: int = 2,
                 align_mode: str = "dcn_raw", align_depth: int = 0,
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
        self.align_depth = align_depth

        c1, c2, c3, c4 = base_c, base_c*2, base_c*4, base_c*8
        c_fuse_list    = [c1, c2, c3, c4]
        self.c_fuse    = c_fuse_list[self.align_depth]

        # Shared per-frame encoder
        self.pus       = nn.PixelUnshuffle(2)
        self.stem_conv = nn.Conv2d(4, c1, 3, padding=1)
        self.fpm       = nn.Sequential(*[NAFBlock(c1) for _ in range(n_fpm)])

        # Fusion module
        if align_mode == "no_align":
            self.fusion_block = NaiveConcatFusion(T, c1)
        elif align_mode == "single_frame":
            self.fusion_block = SingleFrameFusion(c1)
        elif align_mode == "joint_dcn":
            self.fusion_block = JointTFrameDCNFusion(T, c1)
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
        elif align_mode == "fasc":
            self.fusion_block = FASCFusion(T, c1, soft_r=fasc_soft_r)
        elif align_mode == "predenoise_raft_dcn":
            self.fusion_block = PreDenoiseRaftDCNFusion(
                T, c1,
                predenoise_n_feat=predenoise_n_feat,
                predenoise_n_rdb=predenoise_n_rdb)
        elif align_mode == "predenoise_spynet_dcn":
            self.fusion_block = PreDenoiseSpyNetDCNFusion(
                T, c1,
                predenoise_n_feat=predenoise_n_feat,
                predenoise_n_rdb=predenoise_n_rdb)
        elif align_mode == "deep_dcn":
            self.fusion_block = DeepFeatureDCNFusion(T, self.c_fuse)

        # REG gate
        reg_c = self.c_fuse if align_mode == "deep_dcn" else c1
        self.reg = ReferenceEnrichmentGate(reg_c)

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
        
        aux_loss = None

        if self.align_mode == "deep_dcn":
            # -- DIAGNOSTIC DEEP ALIGNMENT PATH (Condition K) --
            raw_pus_list, feat_h2_list = [], []
            feat_h4_list, s1_list = [], []
            feat_h8_list, s2_list = [], []
            feat_h16_list, s3_list = [], []
            
            for t in range(self.T):
                raw  = self.pus(spad[:, t].unsqueeze(1))
                f_h2 = self.fpm(self.stem_conv(raw))
                raw_pus_list.append(raw)
                feat_h2_list.append(f_h2)
                
                if self.align_depth >= 1:
                    f_h4, s1 = self.down1(f_h2)
                    feat_h4_list.append(f_h4)
                    s1_list.append(s1)
                if self.align_depth >= 2:
                    f_h8, s2 = self.down2(f_h4)
                    feat_h8_list.append(f_h8)
                    s2_list.append(s2)
                if self.align_depth >= 3:
                    f_h16, s3 = self.down3(f_h8)
                    feat_h16_list.append(f_h16)
                    s3_list.append(s3)
                    
            # Fetch the features for the chosen depth
            if self.align_depth == 0:
                to_fuse = feat_h2_list
            elif self.align_depth == 1:
                to_fuse = feat_h4_list
            elif self.align_depth == 2:
                to_fuse = feat_h8_list
            elif self.align_depth == 3:
                to_fuse = feat_h16_list
                
            fused, _ = self.fusion_block(to_fuse)
            fused = self.reg(fused, to_fuse[self.center])
            
            # Propagate downwards from fusion point
            x = fused
            if self.align_depth < 1:
                x, s1 = self.down1(x)
            else:
                s1 = s1_list[self.center]
                
            if self.align_depth < 2:
                x, s2 = self.down2(x)
            else:
                s2 = s2_list[self.center]
                
            if self.align_depth < 3:
                x, s3 = self.down3(x)
            else:
                s3 = s3_list[self.center]
                
        else:
            # -- LEGACY PATH (Conditions A-J, L, M) --
            raw_pus_list, feat_list = [], []
            for t in range(self.T):
                raw_t  = self.pus(spad[:, t].unsqueeze(1))
                feat_t = self.fpm(self.stem_conv(raw_t))
                raw_pus_list.append(raw_t)
                feat_list.append(feat_t)

            # Dispatch
            if self.align_mode in ("raft_warp", "raft_dcn"):
                fused, _ = self.fusion_block(feat_list, raw_pus_list, clean_rgb=clean_rgb)
            elif self.align_mode == "dcn_offset_loss":
                fused, _, aux_loss = self.fusion_block(
                    feat_list, raw_pus_list, clean_rgb=clean_rgb)
            elif self.align_mode in ("predenoise_raft_dcn", "predenoise_spynet_dcn"):
                fused, _ = self.fusion_block(
                    feat_list, raw_pus_list, spad_seq=spad)
            elif self.align_mode == "joint_dcn":
                fused, raw_exp = self.fusion_block(feat_list, raw_pus_list)
            else:
                fused, _ = self.fusion_block(feat_list, raw_pus_list)

            # REG gate
            if self.align_mode == "joint_dcn":
                # Special case: condition M strictly anchors to the raw_exp[center] value path
                fused = self.reg(fused, raw_exp[self.center])
            else:
                fused = self.reg(fused, feat_list[self.center])

            # U-Net Down
            x, s1 = self.down1(fused)
            x, s2 = self.down2(x)
            x, s3 = self.down3(x)

        # -- COMMON MID/UP PATH --
        x      = self.mid(x)
        x      = self.up3(x, s3)
        x      = self.up2(x, s2)
        x      = self.up1(x, s1)

        return torch.clamp(self.head(x), min=0.0), aux_loss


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
# 10.  METRICS
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# 11.  TRAIN / EVAL
# -----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, scaler, criterion,
                    device, epoch, max_steps=0,
                    use_wandb=False, current_step=0):
    model.train()
    total, n  = 0.0, 0
    needs_rgb = model.align_mode in ("raft_warp", "raft_dcn", "dcn_offset_loss")

    pbar = tqdm(loader,
                desc=f"Ep {epoch:03d} [{RUN_LABELS.get(model.align_mode, model.align_mode)}]",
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

        if model.align_mode == "mca":
            tau = model.fusion_block.log_tau.exp().item() + 1e-4
            log_dict["train/mca_tau"] = tau
            pbar.set_postfix(loss=f"{loss.item():.4f}", tau=f"{tau:.3f}")
        elif model.align_mode == "fasc":
            tau = model.fusion_block.log_tau.exp().item() + 1e-4
            log_dict["train/fasc_tau"] = tau
            pbar.set_postfix(loss=f"{loss.item():.4f}", tau=f"{tau:.3f}")
        elif model.align_mode in ("predenoise_raft_dcn", "predenoise_spynet_dcn"):
            pbar.set_postfix(loss=f"{loss.item():.4f}", mode="dn+flow")
        elif model.align_mode == "deep_dcn":
            pbar.set_postfix(loss=f"{loss.item():.4f}", depth=model.align_depth)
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


# -----------------------------------------------------------------------------
# 12.  ARGUMENT PARSING
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Paths
    p.add_argument("--data_root", type=str, default="")
    p.add_argument("--test_root", type=str, default="")
    p.add_argument("--ckpt_dir",  type=str, default="./runs/ablation_v3")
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

    # -- Ablation condition --------------------------------------------------
    p.add_argument("--align_mode", type=str, default="dcn_raw",
                   choices=QuantaMonoNet.VALID_MODES,
                   help="A=no_align  B=raft_warp  C=raft_dcn  D=dcn_raw  "
                        "E=dcn_offset_loss  F=mca  G=tmr_dcn  H=fasc  "
                        "I=predenoise_raft_dcn  J=predenoise_spynet_dcn  "
                        "K=deep_dcn  L=single_frame  M=joint_dcn")

    p.add_argument("--align_depth", type=int, default=0, choices=[0, 1, 2, 3],
                   help="Depth of temporal alignment for 'deep_dcn' mode. "
                        "0=H/2, 1=H/4, 2=H/8, 3=H/16.")

    # -- Condition E ---------------------------------------------------------
    p.add_argument("--offset_loss_t", type=float, default=10.0)
    p.add_argument("--offset_loss_lambda", type=float, default=1.0)

    # -- Condition F (MCA) ---------------------------------------------------
    p.add_argument("--mca_window_r",     type=int,  default=2)
    p.add_argument("--mca_n_iters",      type=int,  default=1)
    p.add_argument("--mca_force_uniform", action="store_true")

    # -- Condition G (TMR-DCN) -----------------------------------------------
    p.add_argument("--tmr_loo",    action="store_true", default=True)
    p.add_argument("--no_tmr_loo", dest="tmr_loo", action="store_false")

    # -- Condition H (FASC) --------------------------------------------------
    p.add_argument("--fasc_soft_r", type=int, default=1)

    # -- Conditions I & J (PreDenoise + Flow + DCN) -------------------------
    p.add_argument("--predenoise_n_feat", type=int, default=32)
    p.add_argument("--predenoise_n_rdb", type=int, default=2)

    # Misc
    p.add_argument("--eval_only",     action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", type=str, default="quanta-ablation-v3")
    p.add_argument("--wandb_run",     type=str, default="")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--seed",          type=int, default=42)

    args = p.parse_args()

    if not args.eval_only and not args.data_root:
        p.error("--data_root required for training")
    if args.eval_only and not args.test_root and not args.data_root:
        p.error("--eval_only needs --test_root or --data_root")
    return args


# -----------------------------------------------------------------------------
# 13.  MAIN
# -----------------------------------------------------------------------------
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
    run_label = RUN_LABELS.get(args.align_mode, args.align_mode)
    
    if args.align_mode == "deep_dcn":
        run_label += f"_d{args.align_depth}"
        
    print(f"[device] {device}  [condition] {run_label}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(project=args.wandb_project,
                   name=args.wandb_run or run_label, config=vars(args))

    model = QuantaMonoNet(
        T=SEQ_LEN, base_c=args.base_c, n_blocks=args.n_blocks,
        n_fpm=args.n_fpm, align_mode=args.align_mode, align_depth=args.align_depth,
        offset_loss_t=args.offset_loss_t,
        offset_loss_lambda=args.offset_loss_lambda,
        mca_window_r=args.mca_window_r,
        mca_n_iters=args.mca_n_iters,
        mca_force_uniform=args.mca_force_uniform,
        tmr_loo=args.tmr_loo,
        fasc_soft_r=args.fasc_soft_r,
        predenoise_n_feat=args.predenoise_n_feat,
        predenoise_n_rdb=args.predenoise_n_rdb,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[model] {run_label}  trainable={n_params:.2f}M")

    if args.align_mode == "mca":
        print(f"[mca]   window_r={args.mca_window_r}  "
              f"win={(2*args.mca_window_r+1)**2}pos  "
              f"n_iters={args.mca_n_iters}  "
              f"force_uniform={args.mca_force_uniform}")
    elif args.align_mode == "fasc":
        win = (2 * args.fasc_soft_r + 1) ** 2
        print(f"[fasc]  soft_r={args.fasc_soft_r}  "
              f"win={win}pos  "
              f"grid_sample_per_frame={2*win}  "
              f"(coarse offset + {win}-position soft search)")
    elif args.align_mode in ("predenoise_raft_dcn", "predenoise_spynet_dcn"):
        print(f"[predn] n_feat={args.predenoise_n_feat}  "
              f"n_rdb={args.predenoise_n_rdb}  "
              f"(RDB denoiser -> Flow -> DCN; gradient via dn_proj)")
    elif args.align_mode == "deep_dcn":
        print(f"[deep]  align_depth={args.align_depth}  "
              f"channels={model.c_fuse}  "
              f"(Frames encoded independently up to this depth)")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"[loaded] {args.ckpt}")

    # -- Eval-only ----------------------------------------------------------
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

    # -- Training -----------------------------------------------------------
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
            print(f"[auto] samples_per_scene: {effective_sps} - {min_sps}")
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
            extra = f"   ={tau:.3f}"
        elif model.align_mode == "fasc":
            tau = model.fusion_block.log_tau.exp().item() + 1e-4
            extra = f"   ={tau:.3f}"
        elif model.align_mode in ("predenoise_raft_dcn", "predenoise_spynet_dcn"):
            extra = "  [dn+flow+dcn]"
        elif model.align_mode == "deep_dcn":
            extra = f"  [depth={model.align_depth}]"

        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  "
              f"PSNR={test_psnr:.3f}  SSIM={test_ssim:.4f}  "
              f"lr={lr_now:.1e}  {time.time()-t0:.0f}s{extra}")

        if use_wandb:
            log_d = {"epoch": epoch, "train/loss_epoch": train_loss,
                     "test/psnr": test_psnr, "test/ssim": test_ssim,
                     "train/lr": lr_now}
            if model.align_mode == "mca":
                log_d["train/mca_tau"] = model.fusion_block.log_tau.exp().item() + 1e-4
            elif model.align_mode == "fasc":
                log_d["train/fasc_tau"] = model.fusion_block.log_tau.exp().item() + 1e-4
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