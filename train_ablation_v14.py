#!/usr/bin/env python3
"""
train_ablation_v5.py  ─  QuantaMonoNet Full Ablation (10 conditions)
======================================================================

PIPELINE (v5 — native resolution, simulate-then-crop):
  1. Load frames at NATIVE resolution (no resize at all).
     For I2-2000fps this is typically 1024×512 (W×H).
  2. simulate_mono() on the FULL native frame.
     alpha and pct99 are therefore scene-level, not patch-level.
     This is physically correct: the photon budget is calibrated
     to the whole scene, and the patch is a window into that scene.
  3. Crop to training size (256×256 random crop for train,
     configurable center-crop or full native for eval).
  4. Augmentation (flip/rotate/tflip) applied AFTER crop on the
     already-simulated SPAD and target tensors, so transform is
     always consistent between SPAD, target, and clean RGB.

WHY SIMULATE-THEN-CROP:
  - alpha = ppp / mean_lum(full_scene): stable, physical.
  - pct99 from full scene: representative dynamic range.
  - Patch target_01 inherits scene normalisation → model learns
    absolute (not relative-to-patch) luminance structure.
  - Matches real sensor behaviour: sensor sees whole scene,
    we reconstruct a region.

CONDITIONS:
  L_ng  single_frame_no_grad  ─ Single frame, Charbonnier only
  L     single_frame          ─ Single frame + grad loss
  A     no_align              ─ 11-frame FPM concat, no alignment
  K_d0  dcn_d0               ─ Pairwise feature DCN at H/2  (~4.4 M)
  J     spynet_dcn            ─ PreDenoise + SpyNet + DCN    (~5.1 M)
  N     cascading_dcn         ─ Hierarchical cascade H/16→H/2 (~8.5 M)
  K_d1  dcn_d1               ─ Feature DCN at H/4 [PROPOSED] (~4.6 M)
  K_d2  dcn_d2               ─ Feature DCN at H/8  (~5.2 M)
  K_d3  dcn_d3               ─ Feature DCN at H/16 (~7.3 M)
  C     oracle_flow           ─ Frozen RAFT on clean GT RGB   (~4.4 M)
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
PPP      = 3.25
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
}

# ─────────────────────────────────────────────────────────────────────────────
# 1. SPAD FORWARD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def simulate_mono(seq_rgb: np.ndarray, ppp: float, bins: int, ctr: int) -> dict:
    """
    Run on the FULL native-resolution frame so that alpha and pct99
    are scene-level quantities (not patch-level).
    seq_rgb: (T, H, W, 3) float32 in [0, 1] at native resolution.
    """
    T, H, W, _ = seq_rgb.shape
    x_lin  = np.power(np.clip(seq_rgb, 0., 1.), GAMMA)   # linear
    lum    = x_lin.sum(-1)                                 # (T, H, W)
    alpha  = ppp / max(lum.mean(), 1e-8)                  # scene-level PPP cal
    scaled = x_lin * alpha

    frames = []
    for t in range(T):
        lam = scaled[t].sum(-1)
        p   = np.clip(1. - np.exp(-lam / bins), 0., 1.)
        frames.append(np.random.binomial(bins, p).astype(np.float32) / bins)

    tgt_s = scaled[ctr].sum(-1).astype(np.float32)       # centre frame
    pct99 = float(np.percentile(tgt_s, 99)) + 1e-8       # scene-level
    tgt01 = np.clip(tgt_s / pct99, 0., 1.).astype(np.float32)

    return dict(
        spad_mono_seq = np.stack(frames, 0),   # (T, H, W)
        target_01     = tgt01,                  # (H, W)
        pct99         = pct99,
        gain_center   = float(alpha),
    )

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATASET
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    scene_key  : str
    frame_paths: List[str]

def _read_rgb(path: str) -> np.ndarray:
    """Return native-resolution frame — NO resize."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.

def _augment_sim(spad: np.ndarray, tgt: np.ndarray, rgb: np.ndarray,
                 crop: int, rng: random.Random) -> Tuple:
    """
    Augment AFTER simulation so transforms are consistent across
    spad (T,H,W), tgt (H,W), and rgb (T,H,W,3).

    Order:
      1. Random 256×256 crop (same origin for all three)
      2. Random horizontal flip
      3. Random vertical flip
      4. Random temporal flip  (safe for odd T: centre stays at T//2)
      (Rotation skipped for non-square native frames; flips suffice.)
    """
    T, H, W = spad.shape
    y0 = rng.randint(0, H - crop)
    x0 = rng.randint(0, W - crop)
    spad = spad[:, y0:y0+crop, x0:x0+crop].copy()
    tgt  = tgt [   y0:y0+crop, x0:x0+crop].copy()
    rgb  = rgb [:, y0:y0+crop, x0:x0+crop, :].copy()

    # Rotation on square crop (safe after crop)
    if rng.random() < 0.5:
        k = rng.randint(1, 3)
        spad = np.rot90(spad, k=k, axes=(1, 2)).copy()
        tgt  = np.rot90(tgt,  k=k             ).copy()
        rgb  = np.rot90(rgb,  k=k, axes=(1, 2)).copy()

    if rng.random() < 0.5:                       # horizontal flip
        spad = spad[:, :, ::-1].copy()
        tgt  = tgt [   :, ::-1].copy()
        rgb  = rgb [:, :, ::-1, :].copy()

    if rng.random() < 0.5:                       # vertical flip
        spad = spad[:, ::-1, :].copy()
        tgt  = tgt [   ::-1, :].copy()
        rgb  = rgb [:, ::-1, :, :].copy()

    if rng.random() < 0.5:                       # temporal flip
        spad = spad[::-1].copy()
        rgb  = rgb [::-1].copy()
        # target (centre frame) is invariant for odd T, T//2 stays central

    return spad, tgt, rgb

def _center_crop_sim(spad, tgt, rgb, crop):
    """Deterministic centre crop for eval reproducibility."""
    T, H, W = spad.shape
    y0 = (H - crop) // 2
    x0 = (W - crop) // 2
    return (spad[:, y0:y0+crop, x0:x0+crop],
            tgt [   y0:y0+crop, x0:x0+crop],
            rgb [:, y0:y0+crop, x0:x0+crop, :])

def _worker_init(wid):
    s = torch.initial_seed() % 2**32
    random.seed(s+wid); np.random.seed(s+wid)

def _scenes(root, min_n):
    out = []
    for d, _, fs in os.walk(root):
        if sum(1 for f in fs if f.lower().endswith('.png')) >= min_n:
            out.append(d)
    return sorted(out)

def _pngs(d):
    return sorted(os.path.join(d,f) for f in os.listdir(d) if f.lower().endswith('.png'))

def build_splits(root, frac=.1, seed=42):
    dirs = _scenes(root, SEQ_LEN)
    if not dirs: raise RuntimeError(f"No scenes under {root}")
    rng = random.Random(seed); dirs = dirs[:]; rng.shuffle(dirs)
    n_ev = max(1, min(int(round(len(dirs)*frac)), len(dirs)-1))
    ev, tr = dirs[:n_ev], dirs[n_ev:]
    tr_s = [Sample(os.path.relpath(d,root), _pngs(d)) for d in tr]
    ev_s = [Sample(os.path.relpath(d,root), _pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN])
            for d in ev for w in range(len(_pngs(d))//SEQ_LEN)]
    print(f"[split] train={len(tr)} scenes / {len(tr_s)} samples  "
          f"eval={len(ev)} scenes / {len(ev_s)} samples")
    return tr_s, ev_s

def build_test(root):
    dirs = _scenes(root, SEQ_LEN)
    if not dirs: raise RuntimeError(f"No scenes under {root}")
    return [Sample(os.path.relpath(d,root), _pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN])
            for d in dirs for w in range(len(_pngs(d))//SEQ_LEN)]

class QuantaMonoDataset(Dataset):
    def __init__(self, samples, ppp=PPP, bins=BINS,
                 augment=False, crop=256, eval_crop=256,
                 seed=42, random_pick=False, sps=1):
        self.samples     = samples
        self.ppp         = ppp;    self.bins      = bins
        self.augment     = augment; self.crop      = crop
        self.eval_crop   = eval_crop   # 0 = full native for eval
        self.random_pick = random_pick; self.sps   = max(1, int(sps))
        self.rng         = random.Random(seed)

    def __len__(self):
        return len(self.samples)*self.sps if self.random_pick else len(self.samples)

    def _pick(self, paths):
        if self.random_pick and len(paths) >= SEQ_LEN:
            return [paths[i] for i in sorted(self.rng.sample(range(len(paths)), SEQ_LEN))]
        return paths[:SEQ_LEN]

    def _load(self, paths):
        """Load frames at native resolution; shape-aware fallback."""
        frames, nfb = [], 0
        for p in paths:
            try:
                fr = _read_rgb(p)
            except Exception:
                nfb += 1
                # Use previous frame if available, else defer (handled below)
                fr = frames[-1].copy() if frames else None
            frames.append(fr)
        # Fill leading Nones with the first valid frame
        valid = next((f for f in frames if f is not None), None)
        if valid is None:
            raise RuntimeError(f"All frames failed: {paths[0]}")
        fallback = np.zeros_like(valid)
        frames = [fallback if f is None else f for f in frames]
        return np.stack(frames, 0), nfb   # (T, H_native, W_native, 3)

    def __getitem__(self, idx):
        seq = None
        for _ in range(20):
            s = (self.samples[idx % len(self.samples)]
                 if self.random_pick else self.samples[idx])
            paths = self._pick(s.frame_paths)
            seq_try, nfb = self._load(paths)
            if not self.random_pick or nfb <= 2:
                seq = seq_try; break
            idx = self.rng.randint(0, len(self.samples)-1)
        if seq is None:
            raise RuntimeError("Failed after 20 retries")

        # ── STEP 1: simulate on FULL native frame ────────────────────────────
        sim  = simulate_mono(seq, self.ppp, self.bins, HALF_WIN)
        spad = sim["spad_mono_seq"]   # (T, H_native, W_native)
        tgt  = sim["target_01"]       # (H_native, W_native)  scene-normalised
        rgb  = seq                    # (T, H_native, W_native, 3)

        # ── STEP 2: crop (and augment for train) ─────────────────────────────
        if self.augment:
            spad, tgt, rgb = _augment_sim(spad, tgt, rgb, self.crop, self.rng)
        elif self.eval_crop > 0:
            spad, tgt, rgb = _center_crop_sim(spad, tgt, rgb, self.eval_crop)
        # else: eval_crop == 0 → keep full native resolution

        return dict(
            spad_mono_seq = torch.from_numpy(spad.copy()),
            clean_rgb_seq = torch.from_numpy(
                rgb.transpose(0,3,1,2).copy()),  # (T, 3, H, W)
            target_01     = torch.from_numpy(tgt.copy()),
            pct99         = torch.tensor(sim["pct99"], dtype=torch.float32),
            scene         = s.scene_key,
        )

# ─────────────────────────────────────────────────────────────────────────────
# 3. NAFNet BLOCKS
# ─────────────────────────────────────────────────────────────────────────────
class SimpleGate(nn.Module):
    def forward(self, x): a,b=x.chunk(2,1); return a*b

class NAFBlock(nn.Module):
    def __init__(self, c, dw=2, ff=2):
        super().__init__()
        dc,fc = c*dw, c*ff
        self.n1 = nn.LayerNorm(c)
        self.c1 = nn.Conv2d(c,dc,1); self.dw = nn.Conv2d(dc,dc,3,1,1,groups=dc)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dc//2,dc//2,1))
        self.c2 = nn.Conv2d(dc//2,c,1); self.beta = nn.Parameter(torch.zeros(1,c,1,1))
        self.n2 = nn.LayerNorm(c); self.c3 = nn.Conv2d(c,fc,1)
        self.sg2 = SimpleGate(); self.c4 = nn.Conv2d(fc//2,c,1)
        self.gamma = nn.Parameter(torch.zeros(1,c,1,1))
    def forward(self, x):
        r=x; x=self.n1(x.permute(0,2,3,1)).permute(0,3,1,2)
        x=self.sg(self.dw(self.c1(x))); x=x*self.sca(x)
        r=r+self.c2(x)*self.beta; x=r
        x=self.n2(x.permute(0,2,3,1)).permute(0,3,1,2)
        return r+self.c4(self.sg2(self.c3(x)))*self.gamma

class DownBlock(nn.Module):
    def __init__(self, ci, co, nb):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(ci) for _ in range(nb)])
        self.down   = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(ci*4,co,3,1,1))
    def forward(self, x): x=self.blocks(x); return self.down(x), x

class UpBlock(nn.Module):
    def __init__(self, ci, cs, co, nb):
        assert ci==2*co and cs==co
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(ci,ci*2,1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(co) for _ in range(nb)])
    def forward(self, x, skip): return self.blocks(self.up(x)+skip)

# ─────────────────────────────────────────────────────────────────────────────
# 4. DCN PRIMITIVE
# ─────────────────────────────────────────────────────────────────────────────
class DCNv2Pack(nn.Module):
    def __init__(self, ic, oc, k=3, pad=1, dg=8):
        super().__init__()
        self.pad=pad; self.dg=dg
        self.w=nn.Parameter(torch.zeros(oc,ic,k,k)); self.b=nn.Parameter(torch.zeros(oc))
        nn.init.kaiming_uniform_(self.w, a=.1)
    def forward(self, x, off, msk):
        # torchvision deform_conv2d is unstable under fp16 AMP → force float32
        xf=x.float(); of=off.float(); mf=torch.sigmoid(msk).float()
        out=tv_dcn(xf,of,self.w.float(),self.b.float(),
                   padding=(self.pad,self.pad),mask=mf)
        return out.to(x.dtype)

# ─────────────────────────────────────────────────────────────────────────────
# 5. ALIGNMENT MODULES
# ─────────────────────────────────────────────────────────────────────────────
class REG(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate=nn.Sequential(nn.Conv2d(2*c,2*c,3,1,1,groups=2*c),nn.Conv2d(2*c,1,1))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
    def forward(self, f, c):
        w=torch.sigmoid(self.gate(torch.cat([f,c],1))); return w*f+(1-w)*c

class PairwiseDCN(nn.Module):
    """Coupled feature-space pairwise DCN (K_d0 / K_d1 / K_d2 / K_d3)."""
    def __init__(self, T, c, dg=8):
        super().__init__()
        K=9; self.T=T; self.ctr=T//2
        self.oc1=nn.Conv2d(c*2,c,3,1,1); self.oc2=nn.Conv2d(c,dg*K*3,3,1,1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr=nn.LeakyReLU(.1,True); self.dcn=DCNv2Pack(c,c,3,1,dg)
        self.pbff=nn.Conv2d(T*c,c,1); self.beta=nn.Parameter(torch.full((1,T*c,1,1),.1))
        self.reg=REG(c)
    def forward(self, fl):
        ctr=fl[self.ctr]; al=[]
        for t,ft in enumerate(fl):
            if t==self.ctr: al.append(ctr); continue
            o=self.oc2(self.lr(self.oc1(torch.cat([ft,ctr],1))))
            al.append(self.dcn(ft,o[:,:144],o[:,144:]))
        return self.reg(ctr+self.pbff(torch.cat(al,1)*self.beta), ctr)

class PreDenoiser(nn.Module):
    def __init__(self, c=32, nb=4):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(4,c,3,1,1),
                               *[NAFBlock(c) for _ in range(nb)],
                               nn.Conv2d(c,4,3,1,1))
    def forward(self, x): return torch.clamp(x+self.net(x), 0., 1.)

class _SpyBasic(nn.Module):
    """Single-level SpyNet module with 3×3 convs (AMP-stable)."""
    def __init__(self, ic):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(ic,32,3,1,1),nn.ReLU(True),
            nn.Conv2d(32,64,3,1,1),nn.ReLU(True),
            nn.Conv2d(64,32,3,1,1),nn.ReLU(True),
            nn.Conv2d(32,16,3,1,1),nn.ReLU(True),
            nn.Conv2d(16,2, 3,1,1))
    def forward(self,x): return self.net(x)

def _spy_warp(x, flow):
    """Warp x by flow; always in float32 to avoid grid_sample NaN in fp16."""
    B,C,H,W=x.shape
    gy,gx=torch.meshgrid(torch.arange(H,dtype=torch.float32,device=x.device),
                          torch.arange(W,dtype=torch.float32,device=x.device),indexing='ij')
    f=flow.float()
    nx=(gx+f[:,0])/max(W-1,1)*2-1; ny=(gy+f[:,1])/max(H-1,1)*2-1
    return F.grid_sample(x.float(),torch.stack([nx,ny],-1),
                         mode='bilinear',align_corners=True,padding_mode='zeros').to(x.dtype)

class SpyNet3(nn.Module):
    """6-level pyramid SpyNet, 1-ch gray input, 3×3 convs (AMP-stable)."""
    def __init__(self):
        super().__init__()
        self.levels=nn.ModuleList([_SpyBasic(4) for _ in range(6)])  # ref+warp+flow = 1+1+2
        for m in self.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, ref, supp):
        """ref,supp: (B,1,H,W). Returns (B,2,H,W) flow."""
        rp=[ref]; sp=[supp]
        for _ in range(5): rp.append(F.avg_pool2d(rp[-1],2,2)); sp.append(F.avg_pool2d(sp[-1],2,2))
        B,_,Hl,Wl=rp[-1].shape
        flow=torch.zeros(B,2,Hl,Wl,device=ref.device,dtype=ref.dtype)
        for i in range(6):
            rl=rp[5-i]; sl=sp[5-i]; _,_,H,W=rl.shape
            if i>0:
                flow=F.interpolate(flow,size=(H,W),mode='bilinear',align_corners=False)*2.
            sw=_spy_warp(sl,flow)
            flow=flow+self.levels[i](torch.cat([rl,sw,flow],1))
        return flow

class SpyNetRGB(nn.Module):
    """6-level pyramid SpyNet, 3-ch RGB input, 3×3 convs (AMP-stable). Oracle fallback."""
    def __init__(self):
        super().__init__()
        self.levels=nn.ModuleList([_SpyBasic(8) for _ in range(6)])  # ref+warp+flow = 3+3+2
        for m in self.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, ref, supp):
        """ref,supp: (B,3,H,W). Returns (B,2,H,W) flow."""
        rp=[ref]; sp=[supp]
        for _ in range(5): rp.append(F.avg_pool2d(rp[-1],2,2)); sp.append(F.avg_pool2d(sp[-1],2,2))
        B,_,Hl,Wl=rp[-1].shape
        flow=torch.zeros(B,2,Hl,Wl,device=ref.device,dtype=ref.dtype)
        for i in range(6):
            rl=rp[5-i]; sl=sp[5-i]; _,_,H,W=rl.shape
            if i>0:
                flow=F.interpolate(flow,size=(H,W),mode='bilinear',align_corners=False)*2.
            sw=_spy_warp(sl,flow)
            flow=flow+self.levels[i](torch.cat([rl,sw,flow],1))
        return flow

class FlowDCN(nn.Module):
    """DCN with optional flow prior (J and C)."""
    def __init__(self, T, c, dg=8):
        super().__init__()
        K=9; self.T=T; self.ctr=T//2; self.GK=dg*K
        self.oc1=nn.Conv2d(c*2,c,3,1,1); self.oc2=nn.Conv2d(c,dg*K*3,3,1,1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr=nn.LeakyReLU(.1,True); self.dcn=DCNv2Pack(c,c,3,1,dg)
        self.pbff=nn.Conv2d(T*c,c,1); self.beta=nn.Parameter(torch.full((1,T*c,1,1),.1))
        self.reg=REG(c)
    def _prior(self, flow):
        B,_,H,W=flow.shape; GK=self.GK
        p=torch.empty(B,2*GK,H,W,device=flow.device,dtype=flow.dtype)
        # flow[:,0]=dx (horizontal), flow[:,1]=dy (vertical)
        # DCN expects even channels=dy (row offsets), odd channels=dx (col offsets)
        p[:,0::2]=flow[:,1:2].expand(-1,GK,-1,-1)  # dy -> row offsets
        p[:,1::2]=flow[:,0:1].expand(-1,GK,-1,-1)  # dx -> col offsets
        return p
    def forward(self, fl, flow_list=None):
        ctr=fl[self.ctr]; al=[]
        for t,ft in enumerate(fl):
            if t==self.ctr: al.append(ctr); continue
            o=self.oc2(self.lr(self.oc1(torch.cat([ft,ctr],1))))
            res,msk=o[:,:self.GK*2],o[:,self.GK*2:]
            off=(self._prior(flow_list[t])+res) if (flow_list and flow_list[t] is not None) else res
            al.append(self.dcn(ft,off,msk))
        return self.reg(ctr+self.pbff(torch.cat(al,1)*self.beta), ctr)

class CasLvl(nn.Module):
    def __init__(self, in_c, val_level=False, bc=32):
        super().__init__()
        self.val=val_level
        self.oc1=nn.Conv2d(in_c*2,in_c,3,1,1); self.oc2=nn.Conv2d(in_c,8*9*3,3,1,1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr=nn.LeakyReLU(.1,True)
        self.dcn=DCNv2Pack(bc if val_level else in_c, bc if val_level else in_c, 3,1,8)
    def forward(self, fn, fc, vn=None, prior=None):
        o=self.oc2(self.lr(self.oc1(torch.cat([fn,fc],1))))
        res,msk=o[:,:144],o[:,144:]
        off=(prior+res) if prior is not None else res
        return off, self.dcn(vn if (self.val and vn is not None) else fn, off, msk)

# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):
    MODES = ("single_frame_no_grad","single_frame","no_align",
             "dcn_d0","spynet_dcn","cascading_dcn",
             "dcn_d1","dcn_d2","dcn_d3","oracle_flow")

    def __init__(self, T=SEQ_LEN, bc=32, nb=2, nfpm=2, mode="dcn_d1", raft_ckpt=""):
        super().__init__()
        assert mode in self.MODES
        self.T=T; self.C=T//2; self.mode=mode; self.bc=bc
        c1,c2,c3,c4=bc,bc*2,bc*4,bc*8
        self.c1=c1; self.c2=c2; self.c3=c3; self.c4=c4

        self.pus  = nn.PixelUnshuffle(2)
        self.stem = nn.Conv2d(4,c1,3,1,1)
        self.fpm  = nn.Sequential(*[NAFBlock(c1) for _ in range(nfpm)])

        self.dn1=DownBlock(c1,c2,nb); self.dn2=DownBlock(c2,c3,nb)
        self.dn3=DownBlock(c3,c4,nb); self.mid=nn.Sequential(*[NAFBlock(c4) for _ in range(nb*2)])
        self.up3=UpBlock(c4,c3,c3,nb); self.up2=UpBlock(c3,c2,c2,nb); self.up1=UpBlock(c2,c1,c1,nb)
        self.head=nn.Sequential(nn.Conv2d(c1,c1*4,3,1,1),nn.PixelShuffle(2),nn.Conv2d(c1,1,3,1,1))

        if mode in ("single_frame_no_grad","single_frame"):
            pass
        elif mode=="no_align":
            self.pbff_a=nn.Conv2d(T*c1,c1,1)
        elif mode=="dcn_d0":
            self.align=PairwiseDCN(T,c1)
        elif mode=="dcn_d1":
            self.align=PairwiseDCN(T,c2)
        elif mode=="dcn_d2":
            self.align=PairwiseDCN(T,c3)
        elif mode=="dcn_d3":
            self.align=PairwiseDCN(T,c4)
        elif mode=="spynet_dcn":
            self.denoiser=PreDenoiser(c1,nb=4); self.spynet=SpyNet3()
            self.align=FlowDCN(T,c1)
        elif mode=="cascading_dcn":
            self.cas4=CasLvl(c4,bc=c1); self.cas3=CasLvl(c3,bc=c1)
            self.cas2=CasLvl(c2,bc=c1); self.cas1=CasLvl(c1,val_level=True,bc=c1)
            self.pf4=nn.Conv2d(T*c4,c4,1); self.pf3=nn.Conv2d(T*c3,c3,1)
            self.pf2=nn.Conv2d(T*c2,c2,1); self.pf1=nn.Conv2d(T*c1,c1,1)
            self.b4=nn.Parameter(torch.full((1,T*c4,1,1),.1))
            self.b3=nn.Parameter(torch.full((1,T*c3,1,1),.1))
            self.b2=nn.Parameter(torch.full((1,T*c2,1,1),.1))
            self.b1=nn.Parameter(torch.full((1,T*c1,1,1),.1))
            self.rexp=nn.Conv2d(4,c1,1,bias=False); self.reg=REG(c1)
        elif mode=="oracle_flow":
            self._init_oracle(raft_ckpt); self.align=FlowDCN(T,c1)

    def _init_oracle(self, raft_ckpt=""):
        self._raft_ok=False; self.raft=None
        try:
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            weights=Raft_Large_Weights.DEFAULT
            m=raft_large(weights=weights)
            for p in m.parameters(): p.requires_grad_(False)
            m._raft_transforms=weights.transforms()
            self.raft=m; self._raft_ok=True
            print("[Oracle] Frozen RAFT-Large (pretrained)")
        except Exception as e:
            warnings.warn(f"[Oracle] RAFT-Large unavailable ({e}). Using SpyNetRGB fallback.")
            self.raft_fb=SpyNetRGB()

    def train(self, mode=True):
        super().train(mode)
        if self.mode=="oracle_flow" and self._raft_ok and self.raft is not None:
            self.raft.eval()
        return self

    # ── helpers ──────────────────────────────────────────────────────────────
    def _enc(self, fr_BHW):
        raw=self.pus(fr_BHW.unsqueeze(1)); return raw, self.fpm(self.stem(raw))

    def _enc_batch(self, spad):
        B,T,H,W=spad.shape
        raw=self.pus(spad.reshape(B*T,H,W).unsqueeze(1))
        return raw, self.fpm(self.stem(raw)), B, T, H, W

    def _decode(self, x, s3, s2, s1):
        x=self.mid(x); x=self.up3(x,s3); x=self.up2(x,s2); x=self.up1(x,s1)
        return torch.clamp(self.head(x), 0., 1.)

    # ── forward dispatch ──────────────────────────────────────────────────────
    def forward(self, spad, clean_rgb=None):
        m=self.mode
        if   m in ("single_frame_no_grad","single_frame"): return self._single(spad)
        elif m=="no_align":      return self._no_align(spad)
        elif m=="dcn_d0":        return self._dcn_d0(spad)
        elif m=="dcn_d1":        return self._dcn_d1(spad)
        elif m=="dcn_d2":        return self._dcn_d2(spad)
        elif m=="dcn_d3":        return self._dcn_d3(spad)
        elif m=="spynet_dcn":    return self._spynet(spad)
        elif m=="cascading_dcn": return self._cascade(spad)
        elif m=="oracle_flow":
            assert clean_rgb is not None; return self._oracle(spad, clean_rgb)

    def _single(self, spad):
        _,f=self._enc(spad[:,self.C]); x,s1=self.dn1(f); x,s2=self.dn2(x); x,s3=self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    def _no_align(self, spad):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        fused=self.pbff_a(f0.reshape(B,T*self.c1,H//2,W//2))
        x,s1=self.dn1(fused); x,s2=self.dn2(x); x,s3=self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    def _dcn_d0(self, spad):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        fl=list(f0.reshape(B,T,self.c1,H//2,W//2).unbind(1))
        fused=self.align(fl); x,s1=self.dn1(fused); x,s2=self.dn2(x); x,s3=self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    def _dcn_d1(self, spad):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        h1,s1=self.dn1(f0)
        hl=list(h1.reshape(B,T,self.c2,H//4,W//4).unbind(1))
        s1c=s1.reshape(B,T,self.c1,H//2,W//2)[:,self.C]
        fused=self.align(hl); x,s2=self.dn2(fused); x,s3=self.dn3(x)
        x=self.mid(x); x=self.up3(x,s3); x=self.up2(x,s2); x=self.up1(x,s1c)
        return torch.clamp(self.head(x),0.,1.), None

    def _dcn_d2(self, spad):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        h1,s1=self.dn1(f0); h2,s2=self.dn2(h1)
        hl=list(h2.reshape(B,T,self.c3,H//8,W//8).unbind(1))
        s1c=s1.reshape(B,T,self.c1,H//2,W//2)[:,self.C]
        s2c=s2.reshape(B,T,self.c2,H//4,W//4)[:,self.C]
        fused=self.align(hl); x,s3=self.dn3(fused)
        x=self.mid(x); x=self.up3(x,s3); x=self.up2(x,s2c); x=self.up1(x,s1c)
        return torch.clamp(self.head(x),0.,1.), None

    def _dcn_d3(self, spad):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        h1,s1=self.dn1(f0); h2,s2=self.dn2(h1); h3,s3=self.dn3(h2)
        hl=list(h3.reshape(B,T,self.c4,H//16,W//16).unbind(1))
        s1c=s1.reshape(B,T,self.c1,H//2, W//2 )[:,self.C]
        s2c=s2.reshape(B,T,self.c2,H//4, W//4 )[:,self.C]
        s3c=s3.reshape(B,T,self.c3,H//8, W//8 )[:,self.C]
        fused=self.align(hl)
        x=self.mid(fused); x=self.up3(x,s3c); x=self.up2(x,s2c); x=self.up1(x,s1c)
        return torch.clamp(self.head(x),0.,1.), None

    def _spynet(self, spad):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        raw4=raw.reshape(B,T,4,H//2,W//2)
        fl=list(f0.reshape(B,T,self.c1,H//2,W//2).unbind(1))
        dn=[self.denoiser(raw4[:,t]).mean(1,keepdim=True).float() for t in range(T)]
        cg=dn[self.C]
        fll=[None]*T
        for t in range(T):
            if t!=self.C: fll[t]=self.spynet(dn[t],cg)
        fused=self.align(fl,fll); x,s1=self.dn1(fused); x,s2=self.dn2(x); x,s3=self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    def _cascade(self, spad):
        B,T,H,W=spad.shape
        f4s,s3s,s2s,s1s,vs=[],[],[],[],[]
        for t in range(T):
            raw,f1=self._enc(spad[:,t]); vs.append(self.rexp(raw))
            f2,s1=self.dn1(f1); f3,s2=self.dn2(f2); f4,s3=self.dn3(f3)
            f4s.append(f4); s3s.append(s3); s2s.append(s2); s1s.append(s1)
        def fuse(cas,pbff,beta,fl,cl,pl=None):
            cf=cl[self.C]; al=[]; offs=[]
            for t in range(T):
                if t==self.C: al.append(cf); offs.append(None); continue
                o,a=cas(fl[t],cf,prior=pl[t] if pl else None); al.append(a); offs.append(o)
            return cf+pbff(torch.cat(al,1)*beta), offs
        fu4,o4=fuse(self.cas4,self.pf4,self.b4,f4s,f4s)
        p3=[None if o is None else F.interpolate(o,scale_factor=2,mode='bilinear',align_corners=False)*2 for o in o4]
        fu3,o3=fuse(self.cas3,self.pf3,self.b3,s3s,s3s,p3)
        p2=[None if o is None else F.interpolate(o,scale_factor=2,mode='bilinear',align_corners=False)*2 for o in o3]
        fu2,o2=fuse(self.cas2,self.pf2,self.b2,s2s,s2s,p2)
        p1=[None if o is None else F.interpolate(o,scale_factor=2,mode='bilinear',align_corners=False)*2 for o in o2]
        cf1=s1s[self.C]; cv=vs[self.C]; al1=[]
        for t in range(T):
            if t==self.C: al1.append(cv); continue
            _,a=self.cas1(s1s[t],cf1,vn=vs[t],prior=p1[t]); al1.append(a)
        fu1=self.reg(cv+self.pf1(torch.cat(al1,1)*self.b1),cf1)
        x=self.mid(fu4); x=self.up3(x,fu3); x=self.up2(x,fu2); x=self.up1(x,fu1)
        return torch.clamp(self.head(x),0.,1.), None

    def _oracle(self, spad, clean_rgb):
        raw,f0,B,T,H,W=self._enc_batch(spad)
        fl=list(f0.reshape(B,T,self.c1,H//2,W//2).unbind(1))
        ctr_rgb=clean_rgb[:,self.C]
        fll=[None]*T
        for t in range(T):
            if t==self.C: continue
            nbr=clean_rgb[:,t]
            if self._raft_ok and self.raft is not None:
                with torch.no_grad():
                    tr=self.raft._raft_transforms
                    c_in,n_in=tr(ctr_rgb,nbr)
                    c_in=c_in.to(spad.device); n_in=n_in.to(spad.device)
                    flow=self.raft(c_in,n_in)[-1]
            else:
                flow=self.raft_fb(ctr_rgb,nbr)
            fll[t]=F.avg_pool2d(flow,2,2)*0.5
        fused=self.align(fl,fll); x,s1=self.dn1(fused); x,s2=self.dn2(x); x,s3=self.dn3(x)
        return self._decode(x,s3,s2,s1), None

# ─────────────────────────────────────────────────────────────────────────────
# 7. LOSSES
# ─────────────────────────────────────────────────────────────────────────────
class Charbonnier(nn.Module):
    def __init__(self, eps=1e-3): super().__init__(); self.e=eps
    def forward(self,p,g): return torch.mean(torch.sqrt((p-g)**2+self.e**2))

def grad_loss(p, g):
    pdx,pdy=p[...,:,1:]-p[...,:,:-1],p[...,1:,:]-p[...,:-1,:]
    gdx,gdy=g[...,:,1:]-g[...,:,:-1],g[...,1:,:]-g[...,:-1,:]
    return F.l1_loss(pdx,gdx)+F.l1_loss(pdy,gdy)

def compute_loss(model, pred, gt01, crit):
    loss=crit(pred,gt01)
    if model.mode!="single_frame_no_grad":
        loss=loss+0.1*grad_loss(pred,gt01)
    return loss

# ─────────────────────────────────────────────────────────────────────────────
# 8. METRICS  (display-space = gamma-corrected)
# ─────────────────────────────────────────────────────────────────────────────
def _psnr(p, g):
    mse=F.mse_loss(p,g).item()
    return 100. if mse==0 else 10.*math.log10(1./mse)

def _ssim(p_np, g_np):
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(p_np, g_np, data_range=1.))

def _safe(lst): return float(np.mean(lst)) if lst else float('nan')

# ─────────────────────────────────────────────────────────────────────────────
# 9. TRAIN / EVAL LOOPS
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, scaler, crit, device, epoch,
                max_steps=0, wandb_on=False, step=0):
    model.train(); total,n=0.,0
    needs_rgb=(model.mode=="oracle_flow")
    pbar=tqdm(loader,desc=f"Ep{epoch:03d}[{RUN_LABELS[model.mode]}]",
              leave=False,disable=not _TTY,
              total=max_steps if max_steps>0 else len(loader))
    for batch in pbar:
        spad=batch["spad_mono_seq"].to(device)
        gt01=batch["target_01"].unsqueeze(1).to(device)
        rgb =batch["clean_rgb_seq"].to(device) if needs_rgb else None
        opt.zero_grad(set_to_none=True)
        with autocast("cuda"):
            pred,_=model(spad,clean_rgb=rgb)
            loss=compute_loss(model,pred,gt01,crit)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt); scaler.update()
        total+=loss.item(); n+=1; step+=1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if wandb_on and WANDB_OK:
            import wandb as wb; wb.log({"train/loss":loss.item()},step=step)
        if max_steps>0 and n>=max_steps: break
    return total/max(n,1), step

@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval(); plin,pgam,sgam=[],[],[]
    needs_rgb=(model.mode=="oracle_flow")
    for bi,batch in enumerate(tqdm(loader,desc="eval",leave=False,disable=not _TTY)):
        spad=batch["spad_mono_seq"].to(device)
        gt01=batch["target_01"].unsqueeze(1).to(device)
        rgb =batch["clean_rgb_seq"].to(device) if needs_rgb else None
        with autocast("cuda"):
            pred,_=model(spad,clean_rgb=rgb)
        for b in range(pred.shape[0]):
            p=pred[b,0].float().cpu().clamp(0,1)
            g=gt01[b,0].float().cpu().clamp(0,1)
            plin.append(_psnr(p,g))
            pg=p**(1/GAMMA); gg=g**(1/GAMMA)
            pgam.append(_psnr(pg,gg)); sgam.append(_ssim(pg.numpy(),gg.numpy()))
        if max_batches>0 and (bi+1)>=max_batches: break
    return dict(psnr_lin=_safe(plin), psnr_gam=_safe(pgam), ssim_gam=_safe(sgam))

def print_results(res, tag="EVAL"):
    print(f"\n╔══════════════════════════════════════════╗")
    print(f"║  {tag:<40s}║")
    print(f"║  PSNR (lin) : {res['psnr_lin']:>7.4f} dB                ║")
    print(f"║  PSNR (γ)   : {res['psnr_gam']:>7.4f} dB  ← paper metric ║")
    print(f"║  SSIM (γ)   : {res['ssim_gam']:>7.4f}                    ║")
    print(f"╚══════════════════════════════════════════╝")

# ─────────────────────────────────────────────────────────────────────────────
# 10. ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root",default="")
    p.add_argument("--test_root",default="")
    p.add_argument("--ckpt_dir", default="./runs/ablation_v14")
    p.add_argument("--ckpt",     default="")
    p.add_argument("--eval_frac",type=float,default=0.1)
    p.add_argument("--epochs",         type=int,  default=100)
    p.add_argument("--steps_per_epoch",type=int,  default=2000)
    p.add_argument("--eval_batches",   type=int,  default=0)
    p.add_argument("--save_every",     type=int,  default=5)
    p.add_argument("--batch",  type=int,  default=4)
    p.add_argument("--lr",     type=float,default=2e-4)
    p.add_argument("--workers",type=int,  default=4)
    # Crop settings
    p.add_argument("--crop",      type=int, default=256,
                   help="Training random crop size")
    p.add_argument("--eval_crop", type=int, default=256,
                   help="Eval centre-crop size. 0 = full native resolution "
                        "(use for final paper numbers; slower per batch).")
    # Physics
    p.add_argument("--ppp",  type=float,default=PPP)
    p.add_argument("--bins", type=int,  default=BINS)
    p.add_argument("--sps",  type=int,  default=1, dest="samples_per_scene")
    # Model
    p.add_argument("--base_c", type=int,default=32)
    p.add_argument("--n_blocks",type=int,default=2)
    p.add_argument("--n_fpm",   type=int,default=2)
    p.add_argument("--raft_ckpt",default="",
                   help="Path to RAFT-small state dict for oracle_flow. "
                        "Generate: python -c \"from torchvision.models.optical_flow "
                        "import raft_small,Raft_Small_Weights; import torch; "
                        "torch.save(raft_small(weights=Raft_Small_Weights.DEFAULT)"
                        ".state_dict(),'raft_small.pth')\"")
    p.add_argument("--mode",default="dcn_d1",choices=QuantaMonoNet.MODES)
    p.add_argument("--eval_only",  action="store_true")
    p.add_argument("--start_step", type=int,default=0)
    p.add_argument("--wandb_project",default="quanta-ablation-v8-native")
    p.add_argument("--wandb_run",  default="")
    p.add_argument("--no_wandb",   action="store_true")
    p.add_argument("--seed",       type=int,default=42)
    return p.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# 11. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def _loader(ds, bs, shuffle, nw, drop=False):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw,
                      pin_memory=True, drop_last=drop,
                      persistent_workers=(nw>0),
                      worker_init_fn=_worker_init if nw>0 else None)

def main():
    args=parse()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.backends.cudnn.benchmark=not args.eval_only
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label=RUN_LABELS[args.mode]
    print(f"\n{'='*62}")
    print(f"  QuantaMonoNet ablation-v5  [{label}]")
    print(f"  device={device}   mode={args.mode}")
    print(f"  pipeline: native-res load → simulate → crop")
    print(f"  train crop={args.crop}  eval_crop={'full native' if args.eval_crop==0 else args.eval_crop}")
    print(f"{'='*62}")
    os.makedirs(args.ckpt_dir,exist_ok=True)

    model=QuantaMonoNet(T=SEQ_LEN,bc=args.base_c,nb=args.n_blocks,
                        nfpm=args.n_fpm,mode=args.mode,
                        raft_ckpt=getattr(args,'raft_ckpt','')).to(device)
    n_tr=sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6
    n_tt=sum(p.numel() for p in model.parameters())/1e6
    print(f"  trainable={n_tr:.3f} M   total={n_tt:.3f} M\n")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck=torch.load(args.ckpt,map_location=device,weights_only=True)
        model.load_state_dict(ck["model"],strict=False)
        print(f"  [loaded] {args.ckpt}")

    use_wb=(not args.no_wandb) and WANDB_OK
    if use_wb:
        import wandb as wb
        wb.init(project=args.wandb_project,name=args.wandb_run or label,config=vars(args))

    tr_root=args.data_root
    if os.path.isdir(os.path.join(tr_root,"train")): tr_root=os.path.join(tr_root,"train")
    ts_root=args.test_root or (os.path.join(args.data_root,"test")
             if os.path.isdir(os.path.join(args.data_root,"test")) else "")

    def _ds(samples, aug, rp=False, ec=None):
        return QuantaMonoDataset(samples, ppp=args.ppp, bins=args.bins,
                                 augment=aug, crop=args.crop,
                                 eval_crop=(args.eval_crop if ec is None else ec),
                                 seed=args.seed, random_pick=rp, sps=sps)

    if args.eval_only:
        src=build_test(ts_root) if ts_root else build_splits(tr_root,args.eval_frac,args.seed)[1]
        sps=1
        ds=_ds(src,False,ec=args.eval_crop)
        res=evaluate(model,_loader(ds,1,False,args.workers),device,args.eval_batches)
        print_results(res,f"TEST | {label}")
        if use_wb: import wandb as wb; wb.log(res); wb.finish()
        return

    tr_s,ev_s=build_splits(tr_root,args.eval_frac,args.seed)
    sps=args.samples_per_scene
    if args.steps_per_epoch>0 and tr_s:
        need=math.ceil(args.steps_per_epoch*args.batch/len(tr_s))
        if sps<need: print(f"  [auto] sps {sps}→{need}"); sps=need

    tr_ld=_loader(_ds(tr_s,True,rp=True),args.batch,True,args.workers,drop=True)
    # Inline eval uses eval_crop (fast); final paper eval uses --eval_crop 0
    ev_ld=_loader(_ds(ev_s,False),1,False,args.workers) if ev_s else None
    steps=args.steps_per_epoch if args.steps_per_epoch>0 else len(tr_ld)

    crit=Charbonnier()
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                          lr=args.lr,weight_decay=1e-4,betas=(0.9,0.9))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,1e-6)
    scaler=GradScaler("cuda")
    best=0.; gstep=args.start_step; logf=os.path.join(args.ckpt_dir,"log.csv")

    for ep in range(1,args.epochs+1):
        t0=time.time()
        tloss,gstep=train_epoch(model,tr_ld,opt,scaler,crit,device,ep,steps,use_wb,gstep)
        sched.step()
        pg=sg=float('nan')
        if ev_ld:
            res=evaluate(model,ev_ld,device,args.eval_batches)
            pg,sg=res["psnr_gam"],res["ssim_gam"]
        lr=opt.param_groups[0]["lr"]
        print(f"Ep{ep:03d}  loss={tloss:.4f}  PSNRγ={pg:.3f}  SSIMγ={sg:.4f}  lr={lr:.1e}  {time.time()-t0:.0f}s")
        if use_wb:
            import wandb as wb
            wb.log(dict(epoch=ep,loss=tloss,psnr_gam=pg,ssim_gam=sg,lr=lr),step=gstep)
        with open(logf,"a") as f:
            f.write(f"{ep},{tloss:.6f},{pg:.4f},{sg:.4f},{lr:.2e}\n")
        is_best=pg>best
        if is_best: best=pg
        state=dict(epoch=ep,model=model.state_dict(),optimizer=opt.state_dict(),
                   scheduler=sched.state_dict(),best_psnr_gam=best,args=vars(args))
        torch.save(state,os.path.join(args.ckpt_dir,"latest.pth"))
        if is_best: torch.save(state,os.path.join(args.ckpt_dir,"best.pth"))
        elif ep%args.save_every==0:
            torch.save(state,os.path.join(args.ckpt_dir,f"ep{ep:04d}.pth"))
    if use_wb: import wandb as wb; wb.finish()

if __name__=="__main__":
    main()