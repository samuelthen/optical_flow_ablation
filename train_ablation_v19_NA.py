#!/usr/bin/env python3
"""
train_rggb_ablation_v1.py  ─  Mono/RGGB SPAD Burst Ablation
======================================================================

TARGET / LOSS (v6 change from v5):
  Model predicts the RAW SCALED LINEAR INTENSITY  α·S_ctr  (photon counts).

  WHY:
    · α·S is the only cross-scene invariant quantity:
        mean(α·S) = PPP = 3.25  for every scene and every crop, always.
    · The SPAD is a noisy measurement of α·S.
      The model is therefore a denoiser operating on a fixed-scale signal.
    · Removes the pct99 normalisation from the training target entirely —
      no scene-dependent white-point, no 1% hard-clip, fully consistent
      between training crops and full-image evaluation.

  Loss:
    L = ρ_ε(pred/PPP,  αS/PPP)  [+ 0.1·L_grad]
    Dividing both sides by PPP (=3.25) makes gradients dimensionless
    (mean target ≡ 1.0) and the Charbonnier ε meaningful.

  Model output:
    F.softplus(head(x))  — smooth, non-negative, unbounded.
    (previously torch.clamp(…, 0, 1))

  Evaluation:
    pct99 is still computed scene-level (fast, on full frame) and stored
    in the batch.  At eval time we normalise:
        p_norm = clip(pred / pct99, 0, 1)
        g_norm = clip(αS  / pct99, 0, 1)
    and report PSNR/SSIM on gamma-corrected p_norm / g_norm — identical
    protocol to v5 so numbers are directly comparable with prior methods.

UNCHANGED FROM v14 (document 7):
  FIX-1  Fast sim (scene stats on full frame, binomial only on crop)
  FIX-2a SpyNet/SpyNetRGB float32 flow accumulation
  FIX-2b Cascade offset upsampling in float32
  FIX-2c Oracle RAFT inside autocast(enabled=False)
  FIX-2d Non-finite loss detection → batch skip

CONDITIONS:
  L_ng  single_frame_no_grad  ─ Single frame, Charbonnier only
  L     single_frame          ─ Single frame + grad loss
  A     no_align              ─ 11-frame FPM concat, no alignment
  K_d0  dcn_d0               ─ Pairwise feature DCN at H/2  (~4.4 M)
  J     spynet_dcn            ─ PreDenoise + SpyNet + DCN    (~5.1 M)
  N     cascading_dcn         ─ Hierarchical cascade H/8→H/2 (~8.5 M) [d16 removed]
  K_d1  dcn_d1               ─ Feature DCN at H/4 [PROPOSED] (~4.6 M)
  K_d2  dcn_d2               ─ Feature DCN at H/8  (~5.2 M)
  K_d3  dcn_d3               ─ Feature DCN at H/16 (~7.3 M)
  C     oracle_flow           ─ Frozen RAFT on clean GT RGB   (~4.4 M)
  S     shift_net             ─ Grouped Spatial-Temporal Shift (ShiftNet)
  U     luma_guided_dcn       ─ DCN offsets driven purely by 1-ch structural pseudo-luma
"""

import argparse, math, os, random, sys, time, warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2; cv2.setNumThreads(0)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import deform_conv2d as tv_dcn
from tqdm import tqdm

try:    import wandb; WANDB_OK = True
except: WANDB_OK = False

_TTY = sys.stderr.isatty()

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SEQ_LEN  = 11
HALF_WIN = SEQ_LEN // 2
PPP      = 3.25          # photons-per-pixel; mean(α·S) = PPP always
BINS     = 7
GAMMA    = 2.2

RUN_LABELS = {
    "single_frame_no_grad": "L_ng_no_grad_loss",
    "single_frame"        : "L_single_frame",
    "no_align"            : "A_no_align",
    "dcn_d0"              : "K_d0_dcn_h2",
    "spynet_dcn"          : "J_spynet_dcn",
    "cascading_dcn"       : "N_cascading_dcn",
    "dcn_d1"              : "K_d1_dcn_h4",
    "dcn_d2"              : "K_d2_dcn_h8",
    "dcn_d3"              : "K_d3_dcn_h16",
    "oracle_flow"         : "C_oracle_raft",
    "shift_net"           : "S_shift_net",
    "luma_guided_dcn"     : "U_luma_guided_dcn",
}

# ─────────────────────────────────────────────────────────────────────────────
# 1. FORWARD MODEL  (FIX-1: scene stats on full frame, sim on crop only)
# ─────────────────────────────────────────────────────────────────────────────
def _scene_stats(seq_rgb: np.ndarray, ppp: float, ctr: int):
    """
    Compute scene-level alpha and pct99 from the FULL native frame.
    Fast: only array arithmetic, no binomial sampling.
    Returns (x_lin_full, alpha, pct99_val).

    alpha is defined from the *unfiltered* RGB photon sum S=R+G+B.
    This keeps the mono-SPAD and Bayer-color-SPAD simulations exposure-fair:
    the RGGB sensor does NOT get re-normalized after CFA filtering.
    """
    x_lin = np.power(np.clip(seq_rgb, 0., 1.), GAMMA).astype(np.float32)
    alpha = ppp / max(float(x_lin.sum(-1).mean()), 1e-8)
    tgt_s = (x_lin[ctr] * alpha).sum(-1)                      # (H, W)
    pct99_val = float(np.percentile(tgt_s, 99)) + 1e-8
    return x_lin, alpha, pct99_val


def _rggb_masks(h: int, w: int, y0: int = 0, x0: int = 0):
    """Return boolean masks for an RGGB CFA with global origin (0,0)=R.

    If a crop starts at odd y0/x0, the CFA phase changes.  Passing the
    crop origin preserves the sensor pattern.  In training we also force
    even crop origins so PixelUnshuffle(2) packs channels as R,G1,G2,B.
    """
    yy, xx = np.indices((h, w))
    yy = yy + int(y0); xx = xx + int(x0)
    r  = (yy % 2 == 0) & (xx % 2 == 0)
    g1 = (yy % 2 == 0) & (xx % 2 == 1)
    g2 = (yy % 2 == 1) & (xx % 2 == 0)
    b  = (yy % 2 == 1) & (xx % 2 == 1)
    g  = g1 | g2
    return r, g1, g2, g, b


def _augment_seq_pre(x_lin: np.ndarray, rgb: np.ndarray, rng: random.Random):
    """Apply augmentation before SPAD sampling.

    This is important for Bayer/RGGB data.  If we rotate/flip an already
    mosaicked CFA image, PixelUnshuffle channel semantics no longer match
    RGGB.  Instead we augment the clean sequence and then re-simulate the
    sensor with top-left RGGB phase.
    """
    if rng.random() < 0.5:
        k = rng.randint(1, 3)
        x_lin = np.rot90(x_lin, k=k, axes=(1, 2)).copy()
        rgb   = np.rot90(rgb,   k=k, axes=(1, 2)).copy()
    if rng.random() < 0.5:
        x_lin = x_lin[:, :, ::-1, :].copy()
        rgb   = rgb  [:, :, ::-1, :].copy()
    if rng.random() < 0.5:
        x_lin = x_lin[:, ::-1, :, :].copy()
        rgb   = rgb  [:, ::-1, :, :].copy()
    if rng.random() < 0.5:
        x_lin = x_lin[::-1].copy()
        rgb   = rgb  [::-1].copy()
    return x_lin, rgb


def _sim_on_patch(x_lin_patch: np.ndarray, alpha: float,
                  bins: int, ctr: int, pct99_val: float,
                  sensor_mode: str = "mono",
                  cfa_y0: int = 0, cfa_x0: int = 0) -> dict:
    """
    Binomial SPAD simulation on x_lin_patch using scene-level alpha.
    x_lin_patch: (T, h, w, 3) — may be a crop of the full frame.

    sensor_mode:
      - "mono": monochrome SPAD measures S=R+G+B at every pixel.
      - "rggb": Bayer color SPAD measures only one filtered channel per
        pixel according to an RGGB pattern.  Unobserved channels are not
        present; this is exactly the CFA photon split baseline.

    Targets:
      - target_s:     raw scaled luma photons α·(R+G+B), shape (h,w).
      - target_rgb_s: raw scaled RGB photons α·(R,G,B), shape (3,h,w).

    pct99_val is stored as metadata for evaluation normalisation only.
    """
    T, h, w, _ = x_lin_patch.shape
    scaled = x_lin_patch * alpha                               # (T, h, w, 3)
    frames = []

    if sensor_mode == "mono":
        for t in range(T):
            lam = scaled[t].sum(-1)                            # (h, w)
            p   = np.clip(1. - np.exp(-lam / bins), 0., 1.)
            frames.append(np.random.binomial(bins, p).astype(np.float32) / bins)
    elif sensor_mode == "rggb":
        r_mask, _, _, g_mask, b_mask = _rggb_masks(h, w, cfa_y0, cfa_x0)
        for t in range(T):
            lam = np.zeros((h, w), dtype=np.float32)
            lam[r_mask] = scaled[t, :, :, 0][r_mask]
            lam[g_mask] = scaled[t, :, :, 1][g_mask]
            lam[b_mask] = scaled[t, :, :, 2][b_mask]
            p = np.clip(1. - np.exp(-lam / bins), 0., 1.)
            frames.append(np.random.binomial(bins, p).astype(np.float32) / bins)
    else:
        raise ValueError(f"Unknown sensor_mode={sensor_mode!r}; use mono or rggb")

    target_rgb_s = scaled[ctr].transpose(2, 0, 1).astype(np.float32)  # 3,H,W
    target_s = scaled[ctr].sum(-1).astype(np.float32)                # H,W

    return dict(
        spad_seq     = np.stack(frames, 0),  # (T, h, w), mono or RGGB mosaic ∈ [0,1]
        target_s     = target_s,             # (h, w), raw α·S photons
        target_rgb_s = target_rgb_s,         # (3,h,w), raw α·RGB photons
        pct99        = pct99_val,            # scene-level luma p99 for display eval
        gain_center  = alpha,
    )


def _augment_post(spad: np.ndarray, tgt: np.ndarray, rgb: np.ndarray,
                  rng: random.Random) -> Tuple:
    """
    Post-crop augmentation applied consistently to spad (T,H,W),
    tgt (H,W) [raw photon counts], and rgb (T,H,W,3).
    """
    if rng.random() < 0.5:
        k = rng.randint(1, 3)
        spad = np.rot90(spad, k=k, axes=(1, 2)).copy()
        tgt  = np.rot90(tgt,  k=k              ).copy()
        rgb  = np.rot90(rgb,  k=k, axes=(1, 2)).copy()
    if rng.random() < 0.5:
        spad = spad[:, :, ::-1].copy()
        tgt  = tgt [   :, ::-1].copy()
        rgb  = rgb [:, :, ::-1, :].copy()
    if rng.random() < 0.5:
        spad = spad[:, ::-1, :].copy()
        tgt  = tgt [   ::-1, :].copy()
        rgb  = rgb [:, ::-1, :, :].copy()
    if rng.random() < 0.5:      # temporal flip — safe for odd T
        spad = spad[::-1].copy()
        rgb  = rgb [::-1].copy()
    return spad, tgt, rgb

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATASET
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    scene_key  : str
    frame_paths: List[str]

def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.

def _worker_init(wid):
    s = torch.initial_seed() % 2**32
    random.seed(s + wid); np.random.seed(s + wid)

def _scenes(root, min_n):
    out = []
    for d, _, fs in os.walk(root):
        if sum(1 for f in fs if f.lower().endswith('.png')) >= min_n:
            out.append(d)
    return sorted(out)

def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith('.png'))

def build_splits(root, frac=.1, seed=42):
    dirs = _scenes(root, SEQ_LEN)
    if not dirs: raise RuntimeError(f"No scenes under {root}")
    rng = random.Random(seed); dirs = dirs[:]; rng.shuffle(dirs)
    n_ev = max(1, min(int(round(len(dirs) * frac)), len(dirs) - 1))
    ev, tr = dirs[:n_ev], dirs[n_ev:]
    tr_s = [Sample(os.path.relpath(d, root), _pngs(d)) for d in tr]
    ev_s = [Sample(os.path.relpath(d, root), _pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN])
            for d in ev for w in range(len(_pngs(d)) // SEQ_LEN)]
    print(f"[split] train={len(tr)} scenes / {len(tr_s)} samples  "
          f"eval={len(ev)} scenes / {len(ev_s)} samples")
    return tr_s, ev_s

def build_test(root):
    dirs = _scenes(root, SEQ_LEN)
    if not dirs: raise RuntimeError(f"No scenes under {root}")
    return [Sample(os.path.relpath(d, root), _pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN])
            for d in dirs for w in range(len(_pngs(d)) // SEQ_LEN)]

class QuantaMonoDataset(Dataset):
    def __init__(self, samples, ppp=PPP, bins=BINS,
                 augment=False, crop=256, eval_crop=256,
                 seed=42, random_pick=False, sps=1,
                 sensor_mode="mono", target_mode="luma"):
        self.samples     = samples
        self.ppp         = ppp;    self.bins  = bins
        self.augment     = augment; self.crop = crop
        self.eval_crop   = eval_crop
        self.random_pick = random_pick; self.sps = max(1, int(sps))
        self.sensor_mode = sensor_mode
        self.target_mode = target_mode
        self.rng         = random.Random(seed)

    def __len__(self):
        return len(self.samples) * self.sps if self.random_pick else len(self.samples)

    def _pick(self, paths):
        if self.random_pick and len(paths) >= SEQ_LEN:
            return [paths[i] for i in sorted(
                self.rng.sample(range(len(paths)), SEQ_LEN))]
        return paths[:SEQ_LEN]

    def _load(self, paths):
        frames, nfb = [], 0
        for p in paths:
            try:    fr = _read_rgb(p)
            except: nfb += 1; fr = frames[-1].copy() if frames else None
            frames.append(fr)
        valid = next((f for f in frames if f is not None), None)
        if valid is None: raise RuntimeError(f"All frames failed: {paths[0]}")
        fallback = np.zeros_like(valid)
        frames = [fallback if f is None else f for f in frames]
        return np.stack(frames, 0), nfb     # (T, H_native, W_native, 3)

    def __getitem__(self, idx):
        seq = None
        for _ in range(20):
            s = (self.samples[idx % len(self.samples)]
                 if self.random_pick else self.samples[idx])
            seq_try, nfb = self._load(self._pick(s.frame_paths))
            if not self.random_pick or nfb <= 2:
                seq = seq_try; break
            idx = self.rng.randint(0, len(self.samples) - 1)
        if seq is None: raise RuntimeError("Failed after 20 retries")

        T, H, W, _ = seq.shape

        # ── FIX-1: scene stats (alpha, pct99) on FULL frame ─────────────────
        x_lin_full, alpha, pct99_val = _scene_stats(seq, self.ppp, HALF_WIN)

        # ── Crop box ─────────────────────────────────────────────────────────
        if self.augment:
            # For RGGB, keep the crop origin even so PixelUnshuffle(2) produces
            # consistent channel order: R, G1, G2, B.
            max_y = H - self.crop
            max_x = W - self.crop
            y0 = self.rng.randint(0, max_y)
            x0 = self.rng.randint(0, max_x)
            if self.sensor_mode == "rggb":
                y0 -= y0 % 2
                x0 -= x0 % 2
            ch = cw = self.crop
        elif self.eval_crop > 0:
            y0 = (H - self.eval_crop) // 2
            x0 = (W - self.eval_crop) // 2
            if self.sensor_mode == "rggb":
                y0 -= y0 % 2
                x0 -= x0 % 2
            ch = cw = self.eval_crop
        else:
            y0 = x0 = 0; ch = H; cw = W

        # ── FIX-1: simulate only on the patch (fast) ────────────────────────
        x_lin_patch = x_lin_full[:, y0:y0+ch, x0:x0+cw, :]
        rgb_patch   = seq        [:, y0:y0+ch, x0:x0+cw, :]

        # For Bayer data, augmentation must happen before mosaicking.
        # This is also statistically equivalent for mono data.
        if self.augment:
            x_lin_patch, rgb_patch = _augment_seq_pre(x_lin_patch, rgb_patch, self.rng)
            cfa_y0 = cfa_x0 = 0
        else:
            cfa_y0, cfa_x0 = y0, x0

        sim  = _sim_on_patch(x_lin_patch, alpha, self.bins, HALF_WIN, pct99_val,
                             sensor_mode=self.sensor_mode,
                             cfa_y0=cfa_y0, cfa_x0=cfa_x0)

        spad = sim["spad_seq"]         # (T, ch, cw), mono or RGGB mosaic
        tgt  = sim["target_s"]         # (ch, cw), raw α·S photon counts
        tgt_rgb = sim["target_rgb_s"]  # (3, ch, cw), raw α·RGB photon counts

        return dict(
            # Keep old key for backward compatibility. In RGGB mode this is a
            # single-channel Bayer mosaic sequence, not a monochrome image.
            spad_mono_seq = torch.from_numpy(spad.copy()),
            spad_seq      = torch.from_numpy(spad.copy()),
            clean_rgb_seq = torch.from_numpy(
                rgb_patch.transpose(0, 3, 1, 2).astype(np.float32).copy()),
            target_s      = torch.from_numpy(tgt.copy()),       # α·S, mean≈PPP
            target_rgb_s  = torch.from_numpy(tgt_rgb.copy()),   # α·RGB, 3 channels
            pct99         = torch.tensor(pct99_val, dtype=torch.float32),
            scene         = s.scene_key,
        )

# ─────────────────────────────────────────────────────────────────────────────
# 3. NAFNet BLOCKS
# ─────────────────────────────────────────────────────────────────────────────
class SimpleGate(nn.Module):
    def forward(self, x): a, b = x.chunk(2, 1); return a * b

class NAFBlock(nn.Module):
    def __init__(self, c, dw=2, ff=2):
        super().__init__()
        dc, fc = c * dw, c * ff
        self.n1  = nn.LayerNorm(c)
        self.c1  = nn.Conv2d(c, dc, 1);  self.dw = nn.Conv2d(dc, dc, 3, 1, 1, groups=dc)
        self.sg  = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dc//2, dc//2, 1))
        self.c2  = nn.Conv2d(dc//2, c, 1);  self.beta  = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.n2  = nn.LayerNorm(c);  self.c3 = nn.Conv2d(c, fc, 1)
        self.sg2 = SimpleGate();     self.c4 = nn.Conv2d(fc//2, c, 1)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        r = x; x = self.n1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.sg(self.dw(self.c1(x))); x = x * self.sca(x)
        r = r + self.c2(x) * self.beta; x = r
        x = self.n2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return r + self.c4(self.sg2(self.c3(x))) * self.gamma

class DownBlock(nn.Module):
    def __init__(self, ci, co, nb):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(ci) for _ in range(nb)])
        self.down   = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(ci*4, co, 3, 1, 1))
    def forward(self, x): x = self.blocks(x); return self.down(x), x

class UpBlock(nn.Module):
    def __init__(self, ci, cs, co, nb):
        assert ci == 2*co and cs == co
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(ci, ci*2, 1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(co) for _ in range(nb)])
    def forward(self, x, skip): return self.blocks(self.up(x) + skip)

# ─────────────────────────────────────────────────────────────────────────────
# 4. DCN PRIMITIVE  (always float32 — FIX-2)
# ─────────────────────────────────────────────────────────────────────────────
class DCNv2Pack(nn.Module):
    def __init__(self, ic, oc, k=3, pad=1, dg=8):
        super().__init__()
        self.pad = pad; self.dg = dg
        self.w = nn.Parameter(torch.zeros(oc, ic, k, k))
        self.b = nn.Parameter(torch.zeros(oc))
        nn.init.kaiming_uniform_(self.w, a=.1)

    def forward(self, x, off, msk):
        xf = x.float(); of = off.float(); mf = torch.sigmoid(msk).float()
        out = tv_dcn(xf, of, self.w.float(), self.b.float(),
                     padding=(self.pad, self.pad), mask=mf)
        return out.to(x.dtype)

# ─────────────────────────────────────────────────────────────────────────────
# 5. ALIGNMENT MODULES
# ─────────────────────────────────────────────────────────────────────────────
class REG(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, 1, 1, groups=2*c), nn.Conv2d(2*c, 1, 1))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
    def forward(self, f, c):
        w = torch.sigmoid(self.gate(torch.cat([f, c], 1))); return w*f + (1-w)*c

class PairwiseDCN(nn.Module):
    def __init__(self, T, c, dg=8):
        super().__init__()
        K = 9; self.T = T; self.ctr = T//2
        self.oc1 = nn.Conv2d(c*2, c, 3, 1, 1)
        self.oc2 = nn.Conv2d(c, dg*K*3, 3, 1, 1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr   = nn.LeakyReLU(.1, True)
        self.dcn  = DCNv2Pack(c, c, 3, 1, dg)
        self.pbff = nn.Conv2d(T*c, c, 1)
        self.beta = nn.Parameter(torch.full((1, T*c, 1, 1), .1))
        self.reg  = REG(c)

    def forward(self, fl):
        ctr = fl[self.ctr]; al = []
        for t, ft in enumerate(fl):
            if t == self.ctr: al.append(ctr); continue
            o = self.oc2(self.lr(self.oc1(torch.cat([ft, ctr], 1))))
            al.append(self.dcn(ft, o[:, :144], o[:, 144:]))
        return self.reg(ctr + self.pbff(torch.cat(al, 1) * self.beta), ctr)

class PreDenoiser(nn.Module):
    def __init__(self, c=32, nb=4):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, c, 3, 1, 1),
                                  *[NAFBlock(c) for _ in range(nb)],
                                  nn.Conv2d(c, 4, 3, 1, 1))
    def forward(self, x): return torch.clamp(x + self.net(x), 0., 1.)

class _SpyBasic(nn.Module):
    def __init__(self, ic):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, 32, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(64, 32, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(16,  2, 3, 1, 1))
    def forward(self, x): return self.net(x)

def _spy_warp(x, flow):
    B, C, H, W = x.shape
    gy, gx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=x.device),
        torch.arange(W, dtype=torch.float32, device=x.device), indexing='ij')
    f  = flow.float()
    nx = (gx + f[:, 0]) / max(W-1, 1) * 2 - 1
    ny = (gy + f[:, 1]) / max(H-1, 1) * 2 - 1
    return F.grid_sample(x.float(), torch.stack([nx, ny], -1),
                         mode='bilinear', align_corners=True,
                         padding_mode='zeros').to(x.dtype)

class SpyNet3(nn.Module):
    """6-level 1-ch SpyNet. FIX-2a: float32 accumulation."""
    def __init__(self):
        super().__init__()
        self.levels = nn.ModuleList([_SpyBasic(4) for _ in range(6)])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
        # ZERO INITIALIZE FINAL LAYER to prevent flow divergence / loss crash
        for level in self.levels:
            nn.init.zeros_(level.net[-1].weight)
            if level.net[-1].bias is not None:
                nn.init.zeros_(level.net[-1].bias)

    def forward(self, ref, supp):
        ref_f = ref.float(); supp_f = supp.float()
        rp = [ref_f]; sp = [supp_f]
        for _ in range(5):
            rp.append(F.avg_pool2d(rp[-1], 2, 2))
            sp.append(F.avg_pool2d(sp[-1], 2, 2))
        B, _, Hl, Wl = rp[-1].shape
        flow = torch.zeros(B, 2, Hl, Wl, device=ref.device, dtype=torch.float32)
        for i in range(6):
            rl = rp[5-i]; sl = sp[5-i]; _, _, H, W = rl.shape
            if i > 0:
                flow = F.interpolate(flow, size=(H, W),
                                     mode='bilinear', align_corners=False) * 2.
            sw    = _spy_warp(sl, flow)
            delta = self.levels[i](torch.cat([rl, sw, flow], 1)).float()
            flow  = flow + delta
        return flow

class SpyNetRGB(nn.Module):
    """6-level 3-ch SpyNet (oracle fallback). FIX-2a: float32 accumulation."""
    def __init__(self):
        super().__init__()
        self.levels = nn.ModuleList([_SpyBasic(8) for _ in range(6)])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
        # ZERO INITIALIZE FINAL LAYER
        for level in self.levels:
            nn.init.zeros_(level.net[-1].weight)
            if level.net[-1].bias is not None:
                nn.init.zeros_(level.net[-1].bias)

    def forward(self, ref, supp):
        ref_f = ref.float(); supp_f = supp.float()
        rp = [ref_f]; sp = [supp_f]
        for _ in range(5):
            rp.append(F.avg_pool2d(rp[-1], 2, 2))
            sp.append(F.avg_pool2d(sp[-1], 2, 2))
        B, _, Hl, Wl = rp[-1].shape
        flow = torch.zeros(B, 2, Hl, Wl, device=ref.device, dtype=torch.float32)
        for i in range(6):
            rl = rp[5-i]; sl = sp[5-i]; _, _, H, W = rl.shape
            if i > 0:
                flow = F.interpolate(flow, size=(H, W),
                                     mode='bilinear', align_corners=False) * 2.
            sw    = _spy_warp(sl, flow)
            delta = self.levels[i](torch.cat([rl, sw, flow], 1)).float()
            flow  = flow + delta
        return flow

class FlowDCN(nn.Module):
    def __init__(self, T, c, dg=8):
        super().__init__()
        K = 9; self.T = T; self.ctr = T//2; self.GK = dg*K
        self.oc1  = nn.Conv2d(c*2, c, 3, 1, 1)
        self.oc2  = nn.Conv2d(c, dg*K*3, 3, 1, 1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr   = nn.LeakyReLU(.1, True)
        self.dcn  = DCNv2Pack(c, c, 3, 1, dg)
        self.pbff = nn.Conv2d(T*c, c, 1)
        self.beta = nn.Parameter(torch.full((1, T*c, 1, 1), .1))
        self.reg  = REG(c)

    def _prior(self, flow):
        B, _, H, W = flow.shape; GK = self.GK
        p = torch.empty(B, 2*GK, H, W, device=flow.device, dtype=flow.dtype)
        p[:, 0::2] = flow[:, 1:2].expand(-1, GK, -1, -1)   # dy → row offsets
        p[:, 1::2] = flow[:, 0:1].expand(-1, GK, -1, -1)   # dx → col offsets
        return p

    def forward(self, fl, flow_list=None):
        ctr = fl[self.ctr]; al = []
        for t, ft in enumerate(fl):
            if t == self.ctr: al.append(ctr); continue
            o = self.oc2(self.lr(self.oc1(torch.cat([ft, ctr], 1))))
            res, msk = o[:, :self.GK*2], o[:, self.GK*2:]
            off = (self._prior(flow_list[t]) + res) \
                  if (flow_list and flow_list[t] is not None) else res
            al.append(self.dcn(ft, off, msk))
        return self.reg(ctr + self.pbff(torch.cat(al, 1) * self.beta), ctr)

class CasLvl(nn.Module):
    def __init__(self, in_c, val_level=False, bc=32):
        super().__init__()
        self.val = val_level
        self.oc1 = nn.Conv2d(in_c*2, in_c, 3, 1, 1)
        self.oc2 = nn.Conv2d(in_c, 8*9*3, 3, 1, 1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr  = nn.LeakyReLU(.1, True)
        self.dcn = DCNv2Pack(bc if val_level else in_c,
                             bc if val_level else in_c, 3, 1, 8)

    def forward(self, fn, fc, vn=None, prior=None):
        o = self.oc2(self.lr(self.oc1(torch.cat([fn, fc], 1))))
        res, msk = o[:, :144], o[:, 144:]
        off = (prior + res) if prior is not None else res
        return off, self.dcn(vn if (self.val and vn is not None) else fn, off, msk)

class GroupedSpatialShift(nn.Module):
    """
    Faithful implementation of Grouped Spatial Shift from the Shift-Net paper.
    Splits features into groups, shifts them in different directions, and applies
    a depth-wise 3x3 smoothing convolution.
    """
    def __init__(self, c, base_shift=5):
        super().__init__()
        # 8 directions perfectly divides your c=32 or c2=64 channels.
        self.shifts = [
            (-base_shift, -base_shift), (-base_shift, 0), (-base_shift, base_shift),
            (0, -base_shift),                             (0, base_shift),
            (base_shift, -base_shift),  (base_shift, 0),  (base_shift, base_shift)
        ]
        self.M = len(self.shifts)
        self.slice_c = c // self.M
        assert c % self.M == 0, f"Channels {c} must be divisible by {self.M} for ShiftNet."

        # Depth-wise 3x3 conv for smoothing the shifted slices (as specified in paper)
        self.dw_conv = nn.Conv2d(c, c, 3, 1, 1, groups=c)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.zeros_like(x)
        
        for i, (dx, dy) in enumerate(self.shifts):
            c_start = i * self.slice_c
            c_end = c_start + self.slice_c
            slice_ = x[:, c_start:c_end]

            # Shift by padding the opposite side and cropping
            pad_l = max(dx, 0); pad_r = max(-dx, 0)
            pad_t = max(dy, 0); pad_b = max(-dy, 0)
            padded = F.pad(slice_, (pad_l, pad_r, pad_t, pad_b))

            y0 = max(-dy, 0); y1 = y0 + H
            x0 = max(-dx, 0); x1 = x0 + W
            
            out[:, c_start:c_end] = padded[:, :, y0:y1, x0:x1]

        return self.dw_conv(out)

class ShiftNetAlign(nn.Module):
    """
    Adapts ShiftNet to your 11-frame star-pattern alignment.
    Direct, fair replacement for PairwiseDCN.
    """
    def __init__(self, T, c, base_shift=5):
        super().__init__()
        self.T = T
        self.ctr = T // 2

        # 1. Grouped Spatial Shift for neighboring frames
        self.gss = GroupedSpatialShift(c, base_shift)

        # 2. Fusion block for (ctr, shifted_neighbor)
        # Paper specifies fusion kernel size = base_shift (e.g., 5)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(c * 2, c, 5, 1, 2),  # 5x5 fusion
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(c, c, 3, 1, 1)
        )

        # 3. Final 11-frame aggregation (Identical to your FlowDCN/PairwiseDCN setup)
        self.pbff = nn.Conv2d(T * c, c, 1)
        self.beta = nn.Parameter(torch.full((1, T * c, 1, 1), 0.1))
        self.reg = REG(c)

    def forward(self, fl):
        ctr_feat = fl[self.ctr]
        al = []
        
        for t, ft in enumerate(fl):
            if t == self.ctr:
                al.append(ctr_feat)
                continue

            # 1. Apply Grouped Spatial Shift to the misaligned neighbor
            shifted_ft = self.gss(ft)

            # 2. Fuse the shifted neighbor with the center frame
            fused_pair = self.fuse_conv(torch.cat([shifted_ft, ctr_feat], dim=1))
            al.append(fused_pair)

        # 3. Aggregate all 11 aligned features using your standard backbone logic
        out = ctr_feat + self.pbff(torch.cat(al, 1) * self.beta)
        return self.reg(out, ctr_feat)

class LumaGuidedDCN(nn.Module):
    """
    Uses a 1-channel pseudo-luma (extracted directly from raw RGGB) to compute
    DCN offsets, bypassing CFA phase-shift artifacts in deep features.
    """
    def __init__(self, T, c, dg=8):
        super().__init__()
        K = 9; self.T = T; self.ctr = T//2
        
        # Offset network looks ONLY at the 2-channel input (neighbor luma + center luma)
        self.oc1 = nn.Conv2d(2, 32, 3, 1, 1)
        self.oc2 = nn.Conv2d(32, dg*K*3, 3, 1, 1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr  = nn.LeakyReLU(.1, True)
        
        # DCN warps the actual high-dimensional features
        self.dcn = DCNv2Pack(c, c, 3, 1, dg)
        self.pbff = nn.Conv2d(T*c, c, 1)
        self.beta = nn.Parameter(torch.full((1, T*c, 1, 1), .1))
        self.reg  = REG(c)

    def forward(self, luma_list, feat_list):
        ctr_luma = luma_list[self.ctr]
        ctr_feat = feat_list[self.ctr]
        al = []
        for t in range(self.T):
            if t == self.ctr: 
                al.append(ctr_feat)
                continue
            
            # Predict offsets using ONLY the luma guides
            o = self.oc2(self.lr(self.oc1(torch.cat([luma_list[t], ctr_luma], 1))))
            
            # Apply the predicted offsets to the full feature tensors
            al.append(self.dcn(feat_list[t], o[:, :144], o[:, 144:]))
            
        return self.reg(ctr_feat + self.pbff(torch.cat(al, 1) * self.beta), ctr_feat)


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):
    MODES = ("single_frame_no_grad", "single_frame", "no_align",
             "dcn_d0", "spynet_dcn", "cascading_dcn",
             "dcn_d1", "dcn_d2", "dcn_d3", "oracle_flow", "shift_net",
             "luma_guided_dcn")

    def __init__(self, T=SEQ_LEN, bc=32, nb=2, nfpm=2, mode="dcn_d1", raft_ckpt="",
                 out_ch=1, target_mode="luma"):
        super().__init__()
        assert mode in self.MODES
        self.T = T; self.C = T//2; self.mode = mode; self.bc = bc
        self.out_ch = int(out_ch); self.target_mode = target_mode
        c1, c2, c3, c4 = bc, bc*2, bc*4, bc*8
        self.c1 = c1; self.c2 = c2; self.c3 = c3; self.c4 = c4

        self.pus  = nn.PixelUnshuffle(2)
        self.stem = nn.Conv2d(4, c1, 3, 1, 1)
        self.fpm  = nn.Sequential(*[NAFBlock(c1) for _ in range(nfpm)])

        self.dn1 = DownBlock(c1, c2, nb);  self.dn2 = DownBlock(c2, c3, nb)
        self.dn3 = DownBlock(c3, c4, nb)
        self.mid = nn.Sequential(*[NAFBlock(c4) for _ in range(nb*2)])
        self.up3 = UpBlock(c4, c3, c3, nb)
        self.up2 = UpBlock(c3, c2, c2, nb)
        self.up1 = UpBlock(c2, c1, c1, nb)
        # Head outputs raw feature — activation applied separately via _out()
        self.head = nn.Sequential(
            nn.Conv2d(c1, c1*4, 3, 1, 1), nn.PixelShuffle(2),
            nn.Conv2d(c1, self.out_ch, 3, 1, 1))

        if mode in ("single_frame_no_grad", "single_frame"):
            pass
        elif mode == "no_align":
            self.pbff_a = nn.Conv2d(T*c1, c1, 1)
        elif mode == "dcn_d0":  self.align = PairwiseDCN(T, c1)
        elif mode == "dcn_d1":  self.align = PairwiseDCN(T, c2)
        elif mode == "dcn_d2":  self.align = PairwiseDCN(T, c3)
        elif mode == "dcn_d3":  self.align = PairwiseDCN(T, c4)
        elif mode == "spynet_dcn":
            self.denoiser = PreDenoiser(c1, nb=4)
            self.spynet   = SpyNet3()
            self.align    = FlowDCN(T, c1)
        elif mode == "cascading_dcn":
            self.cas3 = CasLvl(c3, bc=c1)
            self.cas2 = CasLvl(c2, bc=c1); self.cas1 = CasLvl(c1, val_level=True, bc=c1)
            self.pf3  = nn.Conv2d(T*c3, c3, 1)
            self.pf2  = nn.Conv2d(T*c2, c2, 1); self.pf1 = nn.Conv2d(T*c1, c1, 1)
            self.b3 = nn.Parameter(torch.full((1, T*c3, 1, 1), .1))
            self.b2 = nn.Parameter(torch.full((1, T*c2, 1, 1), .1))
            self.b1 = nn.Parameter(torch.full((1, T*c1, 1, 1), .1))
            self.rexp = nn.Conv2d(4, c1, 1, bias=False); self.reg = REG(c1)
        elif mode == "shift_net":
            self.align = ShiftNetAlign(T, c2)
        elif mode == "luma_guided_dcn":
            self.align = LumaGuidedDCN(T, c2)
        elif mode == "oracle_flow":
            self._init_oracle(raft_ckpt); self.align = FlowDCN(T, c1)

    def _init_oracle(self, raft_ckpt=""):
        self._raft_ok = False; self.raft = None
        if raft_ckpt and os.path.isfile(raft_ckpt):
            try:
                from torchvision.models.optical_flow import raft_large
                m = raft_large(weights=None)
                m.load_state_dict(torch.load(raft_ckpt, map_location='cpu',
                                             weights_only=True))
                for p in m.parameters(): p.requires_grad_(False)
                m._raft_transforms = None   # set below if needed
                self.raft = m; self._raft_ok = True
                print(f"[Oracle] Frozen RAFT-Large from {raft_ckpt}")
                return
            except Exception as e:
                warnings.warn(f"[Oracle] local ckpt failed ({e}), trying download")
        try:
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            weights = Raft_Large_Weights.DEFAULT
            m = raft_large(weights=weights)
            for p in m.parameters(): p.requires_grad_(False)
            m._raft_transforms = weights.transforms()
            self.raft = m; self._raft_ok = True
            print("[Oracle] Frozen RAFT-Large (pretrained)")
        except Exception as e:
            warnings.warn(f"[Oracle] RAFT unavailable ({e}). Using SpyNetRGB fallback.")
            self.raft_fb = SpyNetRGB()

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "oracle_flow" and self._raft_ok and self.raft is not None:
            self.raft.eval()
        return self

    # ── output activation: F.softplus → non-negative, unbounded ─────────────
    def _out(self, x):
        """
        v6: predict raw photon counts α·S using softplus activation.
            softplus(x) = log(1+exp(x)) ≥ 0, smooth, unbounded.
            Cast to float32 before softplus: under fp16, exp(x) overflows to
            inf for x > ~88, producing NaN/inf in the loss.
        """
        return F.softplus(self.head(x).float())

    # ── helpers ──────────────────────────────────────────────────────────────
    def _enc(self, fr_BHW):
        raw = self.pus(fr_BHW.unsqueeze(1))
        return raw, self.fpm(self.stem(raw))

    def _enc_batch(self, spad):
        B, T, H, W = spad.shape
        raw = self.pus(spad.reshape(B*T, H, W).unsqueeze(1))
        return raw, self.fpm(self.stem(raw)), B, T, H, W

    def _decode(self, x, s3, s2, s1):
        x = self.mid(x); x = self.up3(x, s3); x = self.up2(x, s2); x = self.up1(x, s1)
        return self._out(x)    # photon counts, not clamped to [0,1]

    # ── forward dispatch ──────────────────────────────────────────────────────
    def forward(self, spad, clean_rgb=None):
        m = self.mode
        if   m in ("single_frame_no_grad", "single_frame"): return self._single(spad)
        elif m == "no_align":        return self._no_align(spad)
        elif m == "dcn_d0":          return self._dcn_d0(spad)
        elif m == "dcn_d1":          return self._dcn_d1(spad)
        elif m == "dcn_d2":          return self._dcn_d2(spad)
        elif m == "dcn_d3":          return self._dcn_d3(spad)
        elif m == "shift_net":       return self._shift_net(spad)
        elif m == "luma_guided_dcn": return self._luma_guided_dcn(spad)
        elif m == "spynet_dcn":      return self._spynet(spad)
        elif m == "cascading_dcn":   return self._cascade(spad)
        elif m == "oracle_flow":
            assert clean_rgb is not None; return self._oracle(spad, clean_rgb)

    def _single(self, spad):
        _, f = self._enc(spad[:, self.C])
        x, s1 = self.dn1(f); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x, s3, s2, s1), None

    def _no_align(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        fused = self.pbff_a(f0.reshape(B, T*self.c1, H//2, W//2))
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x, s3, s2, s1), None

    def _dcn_d0(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        fl = list(f0.reshape(B, T, self.c1, H//2, W//2).unbind(1))
        fused = self.align(fl)
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x, s3, s2, s1), None

    def _dcn_d1(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        h1, s1 = self.dn1(f0)
        hl  = list(h1.reshape(B, T, self.c2, H//4, W//4).unbind(1))
        s1c = s1.reshape(B, T, self.c1, H//2, W//2)[:, self.C]
        fused = self.align(hl); x, s2 = self.dn2(fused); x, s3 = self.dn3(x)
        x = self.mid(x); x = self.up3(x, s3); x = self.up2(x, s2); x = self.up1(x, s1c)
        return self._out(x), None

    def _dcn_d2(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        h1, s1 = self.dn1(f0); h2, s2 = self.dn2(h1)
        hl  = list(h2.reshape(B, T, self.c3, H//8, W//8).unbind(1))
        s1c = s1.reshape(B, T, self.c1, H//2, W//2)[:, self.C]
        s2c = s2.reshape(B, T, self.c2, H//4, W//4)[:, self.C]
        fused = self.align(hl); x, s3 = self.dn3(fused)
        x = self.mid(x); x = self.up3(x, s3); x = self.up2(x, s2c); x = self.up1(x, s1c)
        return self._out(x), None

    def _dcn_d3(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        h1, s1 = self.dn1(f0); h2, s2 = self.dn2(h1); h3, s3 = self.dn3(h2)
        hl  = list(h3.reshape(B, T, self.c4, H//16, W//16).unbind(1))
        s1c = s1.reshape(B, T, self.c1, H//2,  W//2 )[:, self.C]
        s2c = s2.reshape(B, T, self.c2, H//4,  W//4 )[:, self.C]
        s3c = s3.reshape(B, T, self.c3, H//8,  W//8 )[:, self.C]
        fused = self.align(hl)
        x = self.mid(fused); x = self.up3(x, s3c); x = self.up2(x, s2c); x = self.up1(x, s1c)
        return self._out(x), None

    def _shift_net(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        h1, s1 = self.dn1(f0)
        hl  = list(h1.reshape(B, T, self.c2, H//4, W//4).unbind(1))
        s1c = s1.reshape(B, T, self.c1, H//2, W//2)[:, self.C]
        fused = self.align(hl); x, s2 = self.dn2(fused); x, s3 = self.dn3(x)
        x = self.mid(x); x = self.up3(x, s3); x = self.up2(x, s2); x = self.up1(x, s1c)
        return self._out(x), None
        
    def _luma_guided_dcn(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        
        # 1. Create the structural 1-ch pseudo-luma guide from the un-shuffled raw CFA.
        # raw is (B*T, 4, H/2, W/2) representing R, G1, G2, B.
        # Mean across the channel dimension creates a fast structural grayscale map.
        luma = raw.mean(dim=1, keepdim=True).reshape(B, T, 1, H//2, W//2)
        luma_list = list(luma.unbind(1))

        # 2. Extract standard deep features and downsample to H/4 (matching dcn_d1)
        h1, s1 = self.dn1(f0)
        hl  = list(h1.reshape(B, T, self.c2, H//4, W//4).unbind(1))
        
        # 3. Downsample luma guides to match the H/4 feature scale
        luma_list_down = [F.avg_pool2d(l, 2, 2) for l in luma_list]

        # 4. Align features using luma-derived DCN offsets
        s1c = s1.reshape(B, T, self.c1, H//2, W//2)[:, self.C]
        fused = self.align(luma_list_down, hl)
        
        # 5. Standard hierarchical decode
        x, s2 = self.dn2(fused); x, s3 = self.dn3(x)
        x = self.mid(x); x = self.up3(x, s3); x = self.up2(x, s2); x = self.up1(x, s1c)
        
        return self._out(x), None

    def _spynet(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        raw4 = raw.reshape(B, T, 4, H//2, W//2)
        fl   = list(f0.reshape(B, T, self.c1, H//2, W//2).unbind(1))
        dn   = [self.denoiser(raw4[:, t]).mean(1, keepdim=True).float() for t in range(T)]
        cg   = dn[self.C]
        fll  = [None] * T
        for t in range(T):
            if t != self.C:
                # Clamp flow to ±64px: prevents extreme DCN offsets from random
                # SpyNet init producing NaN via deform_conv2d integer overflow.
                fll[t] = self.spynet(dn[t], cg).clamp(-64., 64.)
        fused = self.align(fl, fll)
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x, s3, s2, s1), None

    def _cascade(self, spad):
        """FIX-2b: cascade offset upsampling in float32. Removed d16 cascade for performance."""
        B, T, H, W = spad.shape
        s3s, s2s, s1s, vs = [], [], [], []
        for t in range(T):
            raw, f1 = self._enc(spad[:, t]); vs.append(self.rexp(raw))
            f2, s1 = self.dn1(f1); f3, s2 = self.dn2(f2)
            s3s.append(f3); s2s.append(s2); s1s.append(s1)

        def fuse(cas, pbff, beta, fl, cl, pl=None):
            cf = cl[self.C]; al = []; offs = []
            for t in range(T):
                if t == self.C: al.append(cf); offs.append(None); continue
                o, a = cas(fl[t], cf, prior=pl[t] if pl else None)
                al.append(a); offs.append(o)
            return cf + pbff(torch.cat(al, 1) * beta), offs

        def _up(offs):  # FIX-2b: float32 before interp
            return [None if o is None else
                    F.interpolate(o.float(), scale_factor=2,
                                  mode='bilinear', align_corners=False) * 2.
                    for o in offs]

        # Stop cascade fusion at d8 (H/8). Drop fu4/o4 alignment.
        fu3, o3 = fuse(self.cas3, self.pf3, self.b3, s3s, s3s, None)
        fu2, o2 = fuse(self.cas2, self.pf2, self.b2, s2s, s2s, _up(o3))
        cf1 = s1s[self.C]; cv = vs[self.C]; al1 = []
        for t in range(T):
            if t == self.C: al1.append(cv); continue
            _, a = self.cas1(s1s[t], cf1, vn=vs[t], prior=_up(o2)[t])
            al1.append(a)
        fu1 = self.reg(cv + self.pf1(torch.cat(al1, 1) * self.b1), cf1)

        # Proceed with depth feature extraction (d16) just for the aligned center frame
        f4_ctr, s3_ctr = self.dn3(fu3)
        x = self.mid(f4_ctr); x = self.up3(x, s3_ctr); x = self.up2(x, fu2); x = self.up1(x, fu1)
        return self._out(x), None

    def _oracle(self, spad, clean_rgb):
        """FIX-2c: RAFT inside autocast(enabled=False)."""
        raw, f0, B, T, H, W = self._enc_batch(spad)
        fl      = list(f0.reshape(B, T, self.c1, H//2, W//2).unbind(1))
        ctr_rgb = clean_rgb[:, self.C]
        fll     = [None] * T
        for t in range(T):
            if t == self.C: continue
            nbr = clean_rgb[:, t]
            if self._raft_ok and self.raft is not None:
                with torch.no_grad(), autocast("cuda", enabled=False):
                    tr = self.raft._raft_transforms
                    c_in, n_in = tr(ctr_rgb.float(), nbr.float())
                    c_in = c_in.to(spad.device); n_in = n_in.to(spad.device)
                    flow = self.raft(c_in, n_in)[-1]
            else:
                flow = self.raft_fb(ctr_rgb, nbr)
            fll[t] = F.avg_pool2d(flow.float(), 2, 2) * 0.5
        fused = self.align(fl, fll)
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x, s3, s2, s1), None

# ─────────────────────────────────────────────────────────────────────────────
# 7. LOSSES  — Charbonnier against raw photon counts α·S
# ─────────────────────────────────────────────────────────────────────────────
class Charbonnier(nn.Module):
    def __init__(self, eps=1e-3): super().__init__(); self.e = eps
    def forward(self, p, g): return torch.mean(torch.sqrt((p-g)**2 + self.e**2))

def grad_loss(p, g):
    pdx, pdy = p[..., :, 1:] - p[..., :, :-1], p[..., 1:, :] - p[..., :-1, :]
    gdx, gdy = g[..., :, 1:] - g[..., :, :-1], g[..., 1:, :] - g[..., :-1, :]
    return F.l1_loss(pdx, gdx) + F.l1_loss(pdy, gdy)

def compute_loss(model, pred, gt_s, crit):
    """
    pred : (B, 1, H, W)  raw photon counts  α·S  (softplus output)
    gt_s : (B, 1, H, W)  raw photon counts  α·S  (target_s from dataset)

    Divide both by PPP so the Charbonnier operates in dimensionless units:
        mean(gt_s / PPP) ≡ 1.0  for any scene.
    The ε = 1e-3 is then relative to "average photon count" units.
    """
    p = pred / PPP
    g = gt_s / PPP
    loss = crit(p, g)
    if model.mode != "single_frame_no_grad":
        loss = loss + 0.1 * grad_loss(p, g)
    return loss

# ─────────────────────────────────────────────────────────────────────────────
# 8. METRICS  (display-space = pct99-normalised then gamma-corrected)
# ─────────────────────────────────────────────────────────────────────────────
def _psnr(p, g):
    mse = F.mse_loss(p, g).item()
    return 100. if mse == 0 else 10. * math.log10(1. / mse)

def _ssim(p_np, g_np):
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(p_np, g_np, data_range=1.))


def _ssim_any(p_np, g_np):
    """SSIM for either grayscale HxW or RGB CxHxW tensors converted to numpy."""
    from skimage.metrics import structural_similarity as ssim
    if p_np.ndim == 2:
        return float(ssim(p_np, g_np, data_range=1.))
    if p_np.ndim == 3 and p_np.shape[0] in (1, 3):
        p_np = np.moveaxis(p_np, 0, -1)
        g_np = np.moveaxis(g_np, 0, -1)
    if p_np.ndim == 3 and p_np.shape[-1] == 1:
        return float(ssim(p_np[..., 0], g_np[..., 0], data_range=1.))
    return float(ssim(p_np, g_np, data_range=1., channel_axis=-1))

def _safe(lst): return float(np.mean(lst)) if lst else float('nan')

def _to_display(photons: torch.Tensor, pct99: float) -> torch.Tensor:
    """
    Convert raw photon counts → display-space [0,1] image.
    Step 1: normalise by scene-level pct99  →  pct99-normalised linear [0,1]
    Step 2: gamma-compress                  →  display-space [0,1]
    """
    return (photons.clamp(0) / pct99).clamp(0, 1) ** (1 / GAMMA)

# ─────────────────────────────────────────────────────────────────────────────
# 9. TRAIN / EVAL LOOPS
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, scaler, crit, device, epoch,
                max_steps=0, wandb_on=False, step=0):
    model.train(); total, n = 0., 0
    needs_rgb = (model.mode == "oracle_flow")
    pbar = tqdm(loader, desc=f"Ep{epoch:03d}[{RUN_LABELS[model.mode]}]",
                leave=False, disable=not _TTY,
                total=max_steps if max_steps > 0 else len(loader))

    for batch in pbar:
        spad = batch.get("spad_seq", batch["spad_mono_seq"]).to(device)
        if getattr(model, "target_mode", "luma") == "rgb":
            gt_s = batch["target_rgb_s"].to(device)          # (B,3,H,W) α·RGB
        else:
            gt_s = batch["target_s"].unsqueeze(1).to(device) # (B,1,H,W) α·S
        rgb  = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        opt.zero_grad(set_to_none=True)
        with autocast("cuda"):
            pred, _ = model(spad, clean_rgb=rgb)
            loss     = compute_loss(model, pred, gt_s, crit)

        # FIX-2d: skip bad batch
        if not torch.isfinite(loss):
            print(f"\n  [SKIP ep{epoch}/step{step}] "
                  f"non-finite loss={loss.item()}, batch skipped", flush=True)
            opt.zero_grad(set_to_none=True)
            n += 1; step += 1; pbar.set_postfix(loss="NaN-skip")
            if wandb_on and WANDB_OK:
                import wandb as wb; wb.log({"train/loss": float('nan')}, step=step)
            if max_steps > 0 and n >= max_steps: break
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(opt)

        # Guard: if backward produced NaN/inf gradients, skip weight update.
        # This is defense-in-depth — GradScaler should catch this, but
        # explicit check prevents weight corruption from edge cases.
        has_bad_grad = any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters() if p.requires_grad)
        if has_bad_grad:
            print(f"\n  [SKIP-GRAD ep{epoch}/step{step}] NaN/inf gradient, skipping",
                  flush=True)
            opt.zero_grad(set_to_none=True)
            scaler.update()
            n += 1; step += 1; pbar.set_postfix(loss="NaN-grad")
            if wandb_on and WANDB_OK:
                import wandb as wb; wb.log({"train/loss": float('nan')}, step=step)
            if max_steps > 0 and n >= max_steps: break
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()

        total += loss.item(); n += 1; step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if wandb_on and WANDB_OK:
            import wandb as wb; wb.log({"train/loss": loss.item()}, step=step)
        if max_steps > 0 and n >= max_steps: break

    return total / max(n, 1), step


@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    """
    Evaluation protocol (v6):
      pred  — raw photon counts from model (softplus output)
      gt_s  — raw photon counts (target_s from dataset)
      Both normalised by scene-level pct99 before computing metrics.
      Metrics reported in display space (gamma-corrected).
    """
    model.eval(); plin, pgam, sgam = [], [], []
    needs_rgb = (model.mode == "oracle_flow")

    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False, disable=not _TTY)):
        spad  = batch.get("spad_seq", batch["spad_mono_seq"]).to(device)
        if getattr(model, "target_mode", "luma") == "rgb":
            gt_s = batch["target_rgb_s"].to(device)          # (B,3,H,W) α·RGB
        else:
            gt_s = batch["target_s"].unsqueeze(1).to(device) # (B,1,H,W) α·S
        pct99 = batch["pct99"].to(device)                    # (B,)
        rgb   = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        with autocast("cuda"):
            pred, _ = model(spad, clean_rgb=rgb)

        for b in range(pred.shape[0]):
            p99   = pct99[b].item()
            p_raw = pred[b].float().cpu()
            g_raw = gt_s [b].float().cpu()
            if p_raw.shape[0] == 1:
                p_raw = p_raw[0]
                g_raw = g_raw[0]

            # Linear-space PSNR (pct99-normalised, no gamma).
            # For RGB target this uses the same luma p99 scalar as the final
            # physical recomposition pipeline, so it is comparable to Stage 2.
            p_lin = (p_raw / p99).clamp(0, 1)
            g_lin = (g_raw / p99).clamp(0, 1)
            plin.append(_psnr(p_lin, g_lin))

            # Display-space PSNR + SSIM (pct99-normalised + gamma)
            p_disp = _to_display(p_raw, p99)
            g_disp = _to_display(g_raw, p99)
            pgam.append(_psnr(p_disp, g_disp))
            sgam.append(_ssim_any(p_disp.numpy(), g_disp.numpy()))

        if max_batches > 0 and (bi + 1) >= max_batches: break

    return dict(psnr_lin=_safe(plin), psnr_gam=_safe(pgam), ssim_gam=_safe(sgam))


def print_results(res, tag="EVAL"):
    print(f"\n╔══════════════════════════════════════════╗")
    print(f"║  {tag:<40s}║")
    print(f"║  PSNR (lin) : {res['psnr_lin']:>7.4f} dB                ║")
    print(f"║  PSNR (γ)   : {res['psnr_gam']:>7.4f} dB  ← paper metric ║")
    print(f"║  SSIM (γ)   : {res['ssim_gam']:>7.4f}                   ║")
    print(f"╚══════════════════════════════════════════╝")

# ─────────────────────────────────────────────────────────────────────────────
# 10. ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", default="")
    p.add_argument("--test_root", default="")
    p.add_argument("--ckpt_dir",  default="./runs/ablation_v6")
    p.add_argument("--ckpt",      default="")
    p.add_argument("--resume",    default="",
                   help="Full resume: restores model+optimizer+scheduler+epoch from checkpoint")
    p.add_argument("--eval_frac", type=float, default=0.1)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--steps_per_epoch", type=int,   default=2000)
    p.add_argument("--eval_batches",    type=int,   default=0)
    p.add_argument("--save_every",      type=int,   default=5)
    p.add_argument("--batch",   type=int,   default=4)
    p.add_argument("--lr",      type=float, default=2e-4)
    p.add_argument("--workers", type=int,   default=4)
    p.add_argument("--crop",      type=int, default=256)
    p.add_argument("--eval_crop", type=int, default=256,
                   help="0 = full native resolution (use for final paper numbers)")
    p.add_argument("--ppp",  type=float, default=PPP)
    p.add_argument("--bins", type=int,   default=BINS)
    p.add_argument("--sps",  type=int,   default=1, dest="samples_per_scene")
    p.add_argument("--base_c",   type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)
    p.add_argument("--raft_ckpt", default="")
    p.add_argument("--mode", default="dcn_d1", choices=QuantaMonoNet.MODES)
    p.add_argument("--sensor_mode", default="mono", choices=("mono", "rggb"),
                   help="mono = monochrome SPAD; rggb = Bayer color SPAD mosaic")
    p.add_argument("--target_mode", default="luma", choices=("luma", "rgb"),
                   help="luma predicts α·(R+G+B); rgb predicts α·RGB")
    p.add_argument("--eval_only",    action="store_true")
    p.add_argument("--start_step",   type=int, default=0)
    p.add_argument("--wandb_project", default="quanta-ablation-v6-native")
    p.add_argument("--wandb_run",     default="")
    p.add_argument("--no_wandb",     action="store_true")
    p.add_argument("--seed",         type=int, default=42)
    return p.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# 11. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def _loader(ds, bs, shuffle, nw, drop=False):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw,
                      pin_memory=True, drop_last=drop, persistent_workers=(nw > 0),
                      worker_init_fn=_worker_init if nw > 0 else None)

def main():
    args = parse()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.backends.cudnn.benchmark = not args.eval_only
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label  = RUN_LABELS[args.mode]
    print(f"\n{'='*62}")
    print(f"  QuantaMonoNet ablation-v6  [{label}]")
    print(f"  device={device}   mode={args.mode}")
    print(f"  sensor: {args.sensor_mode}   target_mode={args.target_mode}")
    print(f"  target: raw α·S luma photons or raw α·RGB photons (scene gain from S)")
    print(f"  loss  : Charbonnier(pred/PPP, target/PPP) + 0.1·grad")
    print(f"  output: F.softplus (non-negative, unbounded)")
    print(f"  pipeline: native → scene stats → crop → sim patch")
    print(f"{'='*62}\n")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    out_ch = 3 if args.target_mode == "rgb" else 1
    model = QuantaMonoNet(T=SEQ_LEN, bc=args.base_c, nb=args.n_blocks,
                          nfpm=args.n_fpm, mode=args.mode,
                          raft_ckpt=getattr(args, 'raft_ckpt', ''),
                          out_ch=out_ch, target_mode=args.target_mode).to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    n_tt = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  trainable={n_tr:.3f} M   total={n_tt:.3f} M\n")

    if not args.resume and args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"  [loaded] {args.ckpt}")

    use_wb = (not args.no_wandb) and WANDB_OK
    if use_wb:
        import wandb as wb
        wb.init(project=args.wandb_project, name=args.wandb_run or label,
                config=vars(args))

    tr_root = args.data_root
    if os.path.isdir(os.path.join(tr_root, "train")):
        tr_root = os.path.join(tr_root, "train")
    ts_root = args.test_root or (os.path.join(args.data_root, "test")
              if os.path.isdir(os.path.join(args.data_root, "test")) else "")

    def _ds(samples, aug, rp=False, ec=None):
        return QuantaMonoDataset(samples, ppp=args.ppp, bins=args.bins,
                                 augment=aug, crop=args.crop,
                                 eval_crop=(args.eval_crop if ec is None else ec),
                                 seed=args.seed, random_pick=rp, sps=sps,
                                 sensor_mode=args.sensor_mode,
                                 target_mode=args.target_mode)

    if args.eval_only:
        src = build_test(ts_root) if ts_root else \
              build_splits(tr_root, args.eval_frac, args.seed)[1]
        sps = 1
        res = evaluate(model, _loader(_ds(src, False, ec=args.eval_crop),
                                      1, False, args.workers),
                       device, args.eval_batches)
        print_results(res, f"TEST | {label}")
        if use_wb: import wandb as wb; wb.log(res); wb.finish()
        return

    tr_s, ev_s = build_splits(tr_root, args.eval_frac, args.seed)
    sps = args.samples_per_scene
    if args.steps_per_epoch > 0 and tr_s:
        need = math.ceil(args.steps_per_epoch * args.batch / len(tr_s))
        if sps < need: print(f"  [auto] sps {sps}→{need}"); sps = need

    tr_ld = _loader(_ds(tr_s, True, rp=True), args.batch, True, args.workers, drop=True)
    ev_ld = _loader(_ds(ev_s, False), 1, False, args.workers) if ev_s else None
    steps = args.steps_per_epoch if args.steps_per_epoch > 0 else len(tr_ld)

    crit  = Charbonnier()
    opt   = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.9))
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, 1e-6)
    scaler = GradScaler("cuda")
    best   = 0.; gstep = args.start_step
    start_epoch = 0

    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"]
        best   = ck.get("best_psnr_gam", 0.)
        gstep  = ck.get("gstep", start_epoch * steps)
        print(f"  [resumed] {args.resume}  (epoch {start_epoch}, best_psnr={best:.3f})")

    logf   = os.path.join(args.ckpt_dir, "log.csv")

    for ep in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()
        tloss, gstep = train_epoch(model, tr_ld, opt, scaler, crit, device,
                                   ep, steps, use_wb, gstep)
        sched.step()
        pg = sg = float('nan')
        if ev_ld:
            res = evaluate(model, ev_ld, device, args.eval_batches)
            pg, sg = res["psnr_gam"], res["ssim_gam"]
        lr = opt.param_groups[0]["lr"]
        print(f"Ep{ep:03d}  loss={tloss:.4f}  PSNRγ={pg:.3f}  "
              f"SSIMγ={sg:.4f}  lr={lr:.1e}  {time.time()-t0:.0f}s")
        if use_wb:
            import wandb as wb
            wb.log(dict(epoch=ep, loss=tloss, psnr_gam=pg, ssim_gam=sg, lr=lr),
                   step=gstep)
        with open(logf, "a") as f:
            f.write(f"{ep},{tloss:.6f},{pg:.4f},{sg:.4f},{lr:.2e}\n")
        is_best = pg > best
        if is_best: best = pg
        state = dict(epoch=ep, gstep=gstep, model=model.state_dict(),
                     optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                     best_psnr_gam=best, args=vars(args))
        torch.save(state, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best:     torch.save(state, os.path.join(args.ckpt_dir, "best.pth"))
        elif ep % args.save_every == 0:
            torch.save(state, os.path.join(args.ckpt_dir, f"ep{ep:04d}.pth"))
    if use_wb: import wandb as wb; wb.finish()

if __name__ == "__main__":
    main()