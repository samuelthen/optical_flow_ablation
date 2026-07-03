#!/usr/bin/env python3
"""
train_ablation_v4.py  ─  QuantaMonoNet Full Ablation (9 conditions)
======================================================================

OUTPUT CONVENTION (v4 change from v3):
  Model outputs a NORMALISED LUMINANCE MAP in [0, 1] via torch.clamp.
  Target is always target_01 = clip(alpha*S / pct99, 0, 1).
  Evaluation uses GAMMA-CORRECTED (display-space) PSNR and SSIM.

LOSS:
  L = rho_eps(pred, target_01) + 0.1 * L_grad(pred, target_01)
  Condition L_ng deliberately omits the gradient term to ablate its effect.

CONDITIONS:
  L_ng  single_frame_no_grad  ─ Single frame, Charbonnier only (grad-loss ablation)
  L     single_frame          ─ Single frame + grad loss (temporal floor)
  A     no_align              ─ 11 frames, FPM concat, no motion compensation
  K_d0  dcn_d0               ─ Pairwise feature DCN at H/2  (~4.4 M)
  J     spynet_dcn            ─ PreDenoise + SpyNet3 + flow-guided DCN (~5.1 M)
  N     cascading_dcn         ─ Hierarchical cascade H/16→H/8→H/4→H/2  (~8.5 M)
  K_d1  dcn_d1               ─ Pairwise feature DCN at H/4  [PROPOSED] (~4.6 M)
  K_d2  dcn_d2               ─ Pairwise feature DCN at H/8  (~5.2 M)
  C     oracle_flow           ─ Frozen RAFT on clean GT RGB + DCN  (~4.4 M trainable)

DATA PIPELINE:
  cv2.resize(INTER_AREA) — full image resize, NO center-crop.
  Matches run_burst (v5) pipeline for fair comparison.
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

try:    import wandb;  WANDB_OK = True
except: WANDB_OK = False

_TTY = sys.stderr.isatty()

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONSTANTS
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
# 1.  SPAD FORWARD MODEL  (Binomial(B, p) / B)
# ─────────────────────────────────────────────────────────────────────────────
def simulate_mono(seq_rgb: np.ndarray, ppp: float, bins: int, ctr: int) -> dict:
    T, H, W, _ = seq_rgb.shape
    x_lin    = np.power(np.clip(seq_rgb, 0., 1.), GAMMA)
    lum      = x_lin.sum(-1)
    alpha    = ppp / max(lum.mean(), 1e-8)
    scaled   = x_lin * alpha

    frames = []
    for t in range(T):
        lam = scaled[t].sum(-1)
        p   = np.clip(1. - np.exp(-lam / bins), 0., 1.)
        frames.append(np.random.binomial(bins, p).astype(np.float32) / bins)

    tgt_s = scaled[ctr].sum(-1).astype(np.float32)
    pct99 = float(np.percentile(tgt_s, 99)) + 1e-8
    tgt01 = np.clip(tgt_s / pct99, 0., 1.).astype(np.float32)

    return dict(spad_mono_seq=np.stack(frames, 0),
                target_scaled=tgt_s, target_01=tgt01,
                gain_center=float(alpha), pct99=pct99)

# ─────────────────────────────────────────────────────────────────────────────
# 2.  DATASET  (cv2 INTER_AREA — matches v5 / run_burst)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    scene_key  : str
    frame_paths: List[str]
    center_idx : int

def _read_rgb(path: str, size: tuple) -> np.ndarray:
    """Full-image INTER_AREA resize; NO center-crop (v5-compatible)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tw, th = size
    if img.shape[1] != tw or img.shape[0] != th:
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.

def _augment(seq, crop, rng, rotate, flip, tflip):
    T, H, W, _ = seq.shape
    if 0 < crop < min(H, W):
        y0 = rng.randint(0, H-crop); x0 = rng.randint(0, W-crop)
        seq = seq[:, y0:y0+crop, x0:x0+crop, :]
    if rotate and rng.random() < .5:
        seq = np.rot90(seq, k=rng.randint(1,3), axes=(1,2)).copy()
    if flip:
        if rng.random() < .5: seq = seq[:, :, ::-1, :].copy()
        if rng.random() < .5: seq = seq[:, ::-1, :, :].copy()
    if tflip and rng.random() < .5: seq = seq[::-1].copy()
    return seq

def _worker_init(wid):
    s = torch.initial_seed() % 2**32
    random.seed(s+wid); np.random.seed(s+wid)

def _scenes(root, min_n):
    out = []
    for d, _, fs in os.walk(root):
        if sum(1 for f in fs if f.lower().endswith('.png')) >= min_n:
            out.append(d)
    return sorted(out)

def _pngs(d): return sorted(os.path.join(d,f) for f in os.listdir(d) if f.lower().endswith('.png'))

def build_splits(root, frac=.1, seed=42):
    dirs = _scenes(root, SEQ_LEN)
    if not dirs: raise RuntimeError(f"No scenes under {root}")
    rng = random.Random(seed); dirs = dirs[:]; rng.shuffle(dirs)
    n_ev = max(1, min(int(round(len(dirs)*frac)), len(dirs)-1))
    ev, tr = dirs[:n_ev], dirs[n_ev:]
    tr_s = [Sample(os.path.relpath(d,root), _pngs(d), HALF_WIN) for d in tr]
    ev_s = [Sample(os.path.relpath(d,root), _pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
            for d in ev for w in range(len(_pngs(d))//SEQ_LEN)]
    print(f"[split] train={len(tr)} scenes / {len(tr_s)} samples  "
          f"eval={len(ev)} scenes / {len(ev_s)} samples")
    return tr_s, ev_s

def build_test(root):
    dirs = _scenes(root, SEQ_LEN)
    if not dirs: raise RuntimeError(f"No scenes under {root}")
    return [Sample(os.path.relpath(d,root), _pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
            for d in dirs for w in range(len(_pngs(d))//SEQ_LEN)]

class QuantaMonoDataset(Dataset):
    def __init__(self, samples, img_size=768, ppp=PPP, bins=BINS,
                 augment=False, crop=256, seed=42, random_pick=False, sps=1):
        self.samples = samples; self.img_size = img_size; self.ppp = ppp
        self.bins = bins; self.augment = augment; self.crop = crop
        self.random_pick = random_pick; self.sps = max(1,int(sps))
        self.rng = random.Random(seed)

    def __len__(self): return len(self.samples)*self.sps if self.random_pick else len(self.samples)

    def _pick(self, paths):
        if self.random_pick and len(paths) >= SEQ_LEN:
            return [paths[i] for i in sorted(self.rng.sample(range(len(paths)),SEQ_LEN))]
        return paths[:SEQ_LEN]

    def _load(self, paths):
        frames, nfb = [], 0; sz = (self.img_size,)*2
        for p in paths:
            try: fr = _read_rgb(p, sz)
            except:
                nfb += 1
                fr = frames[-1].copy() if frames else np.zeros((self.img_size,)*2+(3,), np.float32)
            frames.append(fr)
        return np.stack(frames, 0), nfb

    def __getitem__(self, idx):
        seq = None
        for _ in range(20):
            s = self.samples[idx % len(self.samples)] if self.random_pick else self.samples[idx]
            seq_try, nfb = self._load(self._pick(s.frame_paths))
            if not self.random_pick or nfb <= 2: seq = seq_try; break
            idx = self.rng.randint(0, len(self.samples)-1)
        if seq is None: raise RuntimeError("Failed after 20 retries")
        if self.augment: seq = _augment(seq, self.crop, self.rng, True, True, True)
        sim = simulate_mono(seq, self.ppp, self.bins, HALF_WIN)
        rgb = seq.transpose(0,3,1,2).astype(np.float32)   # (T, 3, H, W)
        return dict(
            spad_mono_seq = torch.from_numpy(sim["spad_mono_seq"]),
            clean_rgb_seq = torch.from_numpy(rgb),
            target_01     = torch.from_numpy(sim["target_01"]),
            pct99         = torch.tensor(sim["pct99"], dtype=torch.float32),
            scene         = s.scene_key,
        )

# ─────────────────────────────────────────────────────────────────────────────
# 3.  NAFNet BLOCKS
# ─────────────────────────────────────────────────────────────────────────────
class SimpleGate(nn.Module):
    def forward(self, x): a,b = x.chunk(2,1); return a*b

class NAFBlock(nn.Module):
    def __init__(self, c, dw=2, ff=2):
        super().__init__()
        dw_c = c*dw; ff_c = c*ff
        self.n1 = nn.LayerNorm(c)
        self.c1 = nn.Conv2d(c,dw_c,1); self.dw = nn.Conv2d(dw_c,dw_c,3,1,1,groups=dw_c)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_c//2,dw_c//2,1))
        self.c2 = nn.Conv2d(dw_c//2,c,1); self.beta = nn.Parameter(torch.zeros(1,c,1,1))
        self.n2 = nn.LayerNorm(c); self.c3 = nn.Conv2d(c,ff_c,1)
        self.sg2 = SimpleGate(); self.c4 = nn.Conv2d(ff_c//2,c,1)
        self.gamma = nn.Parameter(torch.zeros(1,c,1,1))

    def forward(self, x):
        r = x; x = self.n1(x.permute(0,2,3,1)).permute(0,3,1,2)
        x = self.sg(self.dw(self.c1(x))); x = x*self.sca(x)
        r = r + self.c2(x)*self.beta; x = r
        x = self.n2(x.permute(0,2,3,1)).permute(0,3,1,2)
        return r + self.c4(self.sg2(self.c3(x)))*self.gamma

class DownBlock(nn.Module):
    def __init__(self, ci, co, nb):
        super().__init__()
        self.blocks = nn.Sequential(*[NAFBlock(ci) for _ in range(nb)])
        self.down   = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(ci*4,co,3,1,1))
    def forward(self, x): x = self.blocks(x); return self.down(x), x

class UpBlock(nn.Module):
    def __init__(self, ci, cs, co, nb):
        assert ci == 2*co and cs == co
        super().__init__()
        self.up     = nn.Sequential(nn.Conv2d(ci,ci*2,1), nn.PixelShuffle(2))
        self.blocks = nn.Sequential(*[NAFBlock(co) for _ in range(nb)])
    def forward(self, x, skip): return self.blocks(self.up(x)+skip)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  DCN PRIMITIVE
# ─────────────────────────────────────────────────────────────────────────────
class DCNv2Pack(nn.Module):
    def __init__(self, ic, oc, k=3, pad=1, dg=8):
        super().__init__()
        self.pad = pad; self.dg = dg
        self.w = nn.Parameter(torch.zeros(oc,ic,k,k))
        self.b = nn.Parameter(torch.zeros(oc))
        nn.init.kaiming_uniform_(self.w, a=.1)
    def forward(self, x, off, msk):
        return tv_dcn(x, off, self.w, self.b,
                      padding=(self.pad,self.pad), mask=torch.sigmoid(msk))

# ─────────────────────────────────────────────────────────────────────────────
# 5.  ALIGNMENT MODULES
# ─────────────────────────────────────────────────────────────────────────────
class REG(nn.Module):
    """Reference Enrichment Gate: w·fused + (1-w)·centre, zero-init."""
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(2*c,2*c,3,1,1,groups=2*c), nn.Conv2d(2*c,1,1))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
    def forward(self, fused, ctr):
        w = torch.sigmoid(self.gate(torch.cat([fused,ctr],1)))
        return w*fused + (1-w)*ctr

# K_d0, K_d1, K_d2 ─ shared pairwise DCN class, parameterised by channel count c
class PairwiseDCN(nn.Module):
    """Coupled feature-space pairwise DCN.  Used for K_d0, K_d1, K_d2."""
    def __init__(self, T, c, dg=8):
        super().__init__()
        K = 9
        self.T = T; self.ctr = T//2
        self.oc1 = nn.Conv2d(c*2, c, 3, 1, 1)
        self.oc2 = nn.Conv2d(c, dg*K*3, 3, 1, 1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lrelu = nn.LeakyReLU(.1, True)
        self.dcn   = DCNv2Pack(c, c, 3, 1, dg)
        self.pbff  = nn.Conv2d(T*c, c, 1)
        self.beta  = nn.Parameter(torch.full((1,T*c,1,1), .1))
        self.reg   = REG(c)

    def forward(self, feat_list: List[torch.Tensor]) -> torch.Tensor:
        ctr = feat_list[self.ctr]; aligned = []
        for t, ft in enumerate(feat_list):
            if t == self.ctr: aligned.append(ctr); continue
            o = self.oc2(self.lrelu(self.oc1(torch.cat([ft, ctr],1))))
            off, msk = o[:,:144], o[:,144:]
            aligned.append(self.dcn(ft, off, msk))
        fused = ctr + self.pbff(torch.cat(aligned,1)*self.beta)
        return self.reg(fused, ctr)

# J ─ lightweight pre-denoiser (residual NAFNet, 4-ch PUS in/out)
class PreDenoiser(nn.Module):
    def __init__(self, c=32, nb=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, c, 3, 1, 1),
            *[NAFBlock(c) for _ in range(nb)],
            nn.Conv2d(c, 4, 3, 1, 1),
        )
    def forward(self, x): return torch.clamp(x + self.net(x), 0., 1.)

# J ─ 3-level SpyNet on 1-ch grayscale denoised frames at L0 = H/2
class SpyNet3(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        # level2: coarsest (H/8), in=2ch;  level1,0: H/4,H/2, in=4ch
        def blk(ic):
            return nn.Sequential(
                nn.Conv2d(ic, ch,   7,1,3), nn.ReLU(True),
                nn.Conv2d(ch, ch*2, 7,1,3), nn.ReLU(True),
                nn.Conv2d(ch*2, ch, 7,1,3), nn.ReLU(True),
                nn.Conv2d(ch, ch//2,7,1,3), nn.ReLU(True),
                nn.Conv2d(ch//2, 2, 7,1,3),
            )
        self.l2 = blk(2); self.l1 = blk(4); self.l0 = blk(4)

    @staticmethod
    def _warp(x, flow):
        B,C,H,W = x.shape
        gy, gx = torch.meshgrid(torch.arange(H,dtype=x.dtype,device=x.device),
                                 torch.arange(W,dtype=x.dtype,device=x.device), indexing='ij')
        nx = (gx+flow[:,0])/(W-1)*2-1; ny = (gy+flow[:,1])/(H-1)*2-1
        return F.grid_sample(x, torch.stack([nx,ny],-1), align_corners=True, padding_mode='border')

    def forward(self, im1, im2):
        """im1, im2: (B,1,H/2,W/2) denoised grey at L0."""
        i1_4 = F.avg_pool2d(im1,2,2); i2_4 = F.avg_pool2d(im2,2,2)
        i1_8 = F.avg_pool2d(i1_4,2,2); i2_8 = F.avg_pool2d(i2_4,2,2)
        flow = self.l2(torch.cat([i1_8,i2_8],1))
        fu   = F.interpolate(flow, scale_factor=2, mode='bilinear', align_corners=False)*2
        flow = fu + self.l1(torch.cat([i1_4, self._warp(i2_4,fu), fu],1))
        fu   = F.interpolate(flow, scale_factor=2, mode='bilinear', align_corners=False)*2
        flow = fu + self.l0(torch.cat([im1,  self._warp(im2, fu), fu],1))
        return flow   # (B,2,H/2,W/2)

# C ─ oracle flow fallback (SpyNet on clean 3-ch RGB when RAFT unavailable)
class SpyNetRGB(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        def blk(ic):
            return nn.Sequential(
                nn.Conv2d(ic, ch,   7,1,3), nn.ReLU(True),
                nn.Conv2d(ch, ch*2, 7,1,3), nn.ReLU(True),
                nn.Conv2d(ch*2, ch, 7,1,3), nn.ReLU(True),
                nn.Conv2d(ch, ch//2,7,1,3), nn.ReLU(True),
                nn.Conv2d(ch//2, 2, 7,1,3),
            )
        self.l2 = blk(6); self.l1 = blk(8); self.l0 = blk(8)

    @staticmethod
    def _warp(x, flow):
        B,C,H,W = x.shape
        gy,gx = torch.meshgrid(torch.arange(H,dtype=x.dtype,device=x.device),
                                torch.arange(W,dtype=x.dtype,device=x.device), indexing='ij')
        nx=(gx+flow[:,0])/(W-1)*2-1; ny=(gy+flow[:,1])/(H-1)*2-1
        return F.grid_sample(x, torch.stack([nx,ny],-1), align_corners=True, padding_mode='border')

    def forward(self, i1, i2):
        """i1,i2: (B,3,H,W) clean RGB full-res → returns (B,2,H,W) flow."""
        a2=F.avg_pool2d(i1,2,2); b2=F.avg_pool2d(i2,2,2)
        a4=F.avg_pool2d(a2,2,2); b4=F.avg_pool2d(b2,2,2)
        fl = self.l2(torch.cat([a4,b4],1))
        fu = F.interpolate(fl,scale_factor=2,mode='bilinear',align_corners=False)*2
        fl = fu+self.l1(torch.cat([a2,self._warp(b2,fu),fu],1))
        fu = F.interpolate(fl,scale_factor=2,mode='bilinear',align_corners=False)*2
        return fu+self.l0(torch.cat([i1,self._warp(i2,fu),fu],1))

# J, C ─ DCN with optional flow displacement prior
class FlowDCN(nn.Module):
    def __init__(self, T, c, dg=8):
        super().__init__()
        K=9; self.T=T; self.ctr=T//2; self.GK=dg*K
        self.oc1  = nn.Conv2d(c*2,c,3,1,1); self.oc2 = nn.Conv2d(c,dg*K*3,3,1,1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lrelu = nn.LeakyReLU(.1,True)
        self.dcn   = DCNv2Pack(c,c,3,1,dg)
        self.pbff  = nn.Conv2d(T*c,c,1); self.beta = nn.Parameter(torch.full((1,T*c,1,1),.1))
        self.reg   = REG(c)

    def _prior(self, flow):
        """Expand (B,2,H,W) → (B,2*GK,H,W) broadcast offset prior."""
        B,_,H,W = flow.shape; GK = self.GK
        p = torch.empty(B,2*GK,H,W,device=flow.device,dtype=flow.dtype)
        p[:,0::2] = flow[:,0:1].expand(-1,GK,-1,-1)  # x offsets
        p[:,1::2] = flow[:,1:2].expand(-1,GK,-1,-1)  # y offsets
        return p

    def forward(self, feat_list, flow_list=None):
        ctr=feat_list[self.ctr]; aligned=[]
        for t,ft in enumerate(feat_list):
            if t==self.ctr: aligned.append(ctr); continue
            o = self.oc2(self.lrelu(self.oc1(torch.cat([ft,ctr],1))))
            res,msk = o[:,:self.GK*2], o[:,self.GK*2:]
            off = (self._prior(flow_list[t])+res) if (flow_list and flow_list[t] is not None) else res
            aligned.append(self.dcn(ft, off, msk))
        return self.reg(ctr + self.pbff(torch.cat(aligned,1)*self.beta), ctr)

# N ─ one level of hierarchical cascade
class CasLvl(nn.Module):
    def __init__(self, in_c, val_level=False, bc=32):
        super().__init__()
        self.val = val_level
        self.oc1 = nn.Conv2d(in_c*2,in_c,3,1,1); self.oc2 = nn.Conv2d(in_c,8*9*3,3,1,1)
        nn.init.zeros_(self.oc2.weight); nn.init.zeros_(self.oc2.bias)
        self.lr  = nn.LeakyReLU(.1,True)
        dc = bc if val_level else in_c
        self.dcn = DCNv2Pack(dc,dc,3,1,8)

    def forward(self, fn, fc, vn=None, prior=None):
        o = self.oc2(self.lr(self.oc1(torch.cat([fn,fc],1))))
        res,msk = o[:,:144], o[:,144:]
        off = (prior+res) if prior is not None else res
        src = vn if (self.val and vn is not None) else fn
        return off, self.dcn(src, off, msk)

# ─────────────────────────────────────────────────────────────────────────────
# 6.  MAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────
class QuantaMonoNet(nn.Module):
    MODES = ("single_frame_no_grad","single_frame","no_align",
             "dcn_d0","spynet_dcn","cascading_dcn",
             "dcn_d1","dcn_d2","dcn_d3","oracle_flow")

    def __init__(self, T=SEQ_LEN, bc=32, nb=2, nfpm=2, mode="dcn_d1", raft_ckpt=""):
        super().__init__()
        assert mode in self.MODES
        self.T = T; self.C = T//2; self.mode = mode; self.bc = bc
        self._raft_ckpt = raft_ckpt

        c1,c2,c3,c4 = bc,bc*2,bc*4,bc*8
        self.c1=c1; self.c2=c2; self.c3=c3; self.c4=c4

        # ── Shared per-frame backbone ─────────────────────────────────────────
        self.pus  = nn.PixelUnshuffle(2)
        self.stem = nn.Conv2d(4,c1,3,1,1)
        self.fpm  = nn.Sequential(*[NAFBlock(c1) for _ in range(nfpm)])

        # ── U-Net encoder (shared; reused for per-frame encoding in dcn_d1/d2/N)
        self.dn1 = DownBlock(c1,c2,nb)
        self.dn2 = DownBlock(c2,c3,nb)
        self.dn3 = DownBlock(c3,c4,nb)
        self.mid = nn.Sequential(*[NAFBlock(c4) for _ in range(nb*2)])
        self.up3 = UpBlock(c4,c3,c3,nb)
        self.up2 = UpBlock(c3,c2,c2,nb)
        self.up1 = UpBlock(c2,c1,c1,nb)
        self.head = nn.Sequential(
            nn.Conv2d(c1,c1*4,3,1,1), nn.PixelShuffle(2), nn.Conv2d(c1,1,3,1,1))

        # ── Condition-specific alignment ──────────────────────────────────────
        if mode in ("single_frame_no_grad","single_frame"):
            pass  # backbone only

        elif mode == "no_align":
            # Concat FPM features of all T frames → project
            self.pbff_a = nn.Conv2d(T*c1,c1,1)

        elif mode == "dcn_d0":
            self.align = PairwiseDCN(T,c1)   # at H/2

        elif mode == "dcn_d1":                # ← PROPOSED
            self.align = PairwiseDCN(T,c2)   # at H/4, uses shared dn1

        elif mode == "dcn_d2":
            self.align = PairwiseDCN(T,c3)   # at H/8, uses shared dn1+dn2

        elif mode == "dcn_d3":
            # K_d3: pairwise DCN at H/16 (bottleneck features).
            # All of dn1+dn2+dn3 are used for per-frame encoding; the decoder
            # starts directly from mid(fused_h16) with centre-frame skips.
            # Expected params: ~7.3 M (large pbff at T×c4 channels).
            # NOTE: at H/16 the effective receptive field is (16px)² per feature;
            # DCN offsets correspond to ~16px displacement at original resolution.
            # This coarse scale captures global translation but loses fine motion,
            # empirically yielding lower PSNR than K_d1 despite higher SNR features.
            self.align = PairwiseDCN(T,c4)   # at H/16, uses shared dn1+dn2+dn3

        elif mode == "spynet_dcn":
            self.denoiser = PreDenoiser(c1,nb=4)
            self.spynet   = SpyNet3(ch=32)
            self.align    = FlowDCN(T,c1)    # flow-guided DCN at H/2

        elif mode == "cascading_dcn":
            self.cas4 = CasLvl(c4,bc=c1); self.cas3 = CasLvl(c3,bc=c1)
            self.cas2 = CasLvl(c2,bc=c1); self.cas1 = CasLvl(c1,val_level=True,bc=c1)
            self.pf4  = nn.Conv2d(T*c4,c4,1); self.pf3 = nn.Conv2d(T*c3,c3,1)
            self.pf2  = nn.Conv2d(T*c2,c2,1); self.pf1 = nn.Conv2d(T*c1,c1,1)
            self.b4   = nn.Parameter(torch.full((1,T*c4,1,1),.1))
            self.b3   = nn.Parameter(torch.full((1,T*c3,1,1),.1))
            self.b2   = nn.Parameter(torch.full((1,T*c2,1,1),.1))
            self.b1   = nn.Parameter(torch.full((1,T*c1,1,1),.1))
            self.rexp = nn.Conv2d(4,c1,1,bias=False)
            self.reg  = REG(c1)

        elif mode == "oracle_flow":
            self._init_oracle(raft_ckpt=raft_ckpt); self.align = FlowDCN(T,c1)

    # ── Oracle RAFT setup ─────────────────────────────────────────────────────
    def _init_oracle(self, raft_ckpt: str = ""):
        """
        Load frozen RAFT-small for oracle flow.
        Priority: (1) local raft_ckpt path, (2) torchvision auto-download,
        (3) trainable SpyNetRGB fallback (param count ~5.1M, not ~4.4M).

        To pre-download RAFT-small weights:
            from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
            torch.save(raft_small(weights=Raft_Small_Weights.DEFAULT).state_dict(),
                       "raft_small.pth")
        Then pass --raft_ckpt raft_small.pth when running oracle_flow.
        """
        self._raft_ok = False
        self.raft = None

        # Try local checkpoint first
        if raft_ckpt and os.path.isfile(raft_ckpt):
            try:
                from torchvision.models.optical_flow import raft_small
                m = raft_small(weights=None)
                m.load_state_dict(torch.load(raft_ckpt, map_location='cpu',
                                             weights_only=True))
                for p in m.parameters(): p.requires_grad_(False)
                self.raft = m; self._raft_ok = True
                print(f"[OracleFlow] Frozen RAFT-small loaded from {raft_ckpt}. "
                      "RAFT params excluded from trainable count (~4.4M trainable).")
                return
            except Exception as e:
                warnings.warn(f"[OracleFlow] Local ckpt load failed ({e}). Trying torchvision.")

        # Try torchvision auto-download
        try:
            from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
            m = raft_small(weights=Raft_Small_Weights.DEFAULT)
            for p in m.parameters(): p.requires_grad_(False)
            self.raft = m; self._raft_ok = True
            print("[OracleFlow] Frozen RAFT-small loaded via torchvision. "
                  "RAFT params excluded from trainable count (~4.4M trainable).")
            return
        except Exception as e:
            pass   # fall through to SpyNetRGB

        warnings.warn(
            "[OracleFlow] RAFT-small unavailable. "
            "Using trainable SpyNetRGB fallback on clean RGB. "
            "Trainable params ~5.1M (not ~4.4M). "
            "Pre-download RAFT and pass --raft_ckpt <path> for paper-reported ~4.4M.")
        self.raft_fb = SpyNetRGB(ch=32)

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "oracle_flow" and self._raft_ok:
            self.raft.eval()   # keep RAFT frozen
        return self

    # ── Per-frame encode helper ───────────────────────────────────────────────
    def _enc(self, spad_BHW):
        """(B,H,W) → raw (B,4,H/2,W/2), f0 (B,c1,H/2,W/2)"""
        raw = self.pus(spad_BHW.unsqueeze(1))
        return raw, self.fpm(self.stem(raw))

    def _decode(self, x, s3, s2, s1):
        x = self.mid(x)
        x = self.up3(x,s3); x = self.up2(x,s2); x = self.up1(x,s1)
        return torch.clamp(self.head(x), 0., 1.)

    # ── Batched per-frame encode (efficient: processes B*T frames in one pass)
    def _enc_batch(self, spad):
        B,T,H,W = spad.shape
        flat = spad.reshape(B*T,H,W)
        raw  = self.pus(flat.unsqueeze(1))                        # (B*T, 4, H/2, W/2)
        f0   = self.fpm(self.stem(raw))                           # (B*T, c1, H/2, W/2)
        return raw, f0, B, T, H, W

    # ─────────────────────────────────────────────────────────────────────────
    def forward(self, spad: torch.Tensor,
                clean_rgb: Optional[torch.Tensor] = None) -> Tuple:
        m = self.mode
        if   m in ("single_frame_no_grad","single_frame"): return self._single(spad)
        elif m == "no_align":      return self._no_align(spad)
        elif m == "dcn_d0":        return self._dcn_d0(spad)
        elif m == "dcn_d1":        return self._dcn_d1(spad)
        elif m == "dcn_d2":        return self._dcn_d2(spad)
        elif m == "dcn_d3":        return self._dcn_d3(spad)
        elif m == "spynet_dcn":    return self._spynet(spad)
        elif m == "cascading_dcn": return self._cascade(spad)
        elif m == "oracle_flow":
            assert clean_rgb is not None, "oracle_flow requires clean_rgb"
            return self._oracle(spad, clean_rgb)

    # ── L / L_ng  (single centre frame) ──────────────────────────────────────
    def _single(self, spad):
        _, f = self._enc(spad[:,self.C])
        x, s1 = self.dn1(f); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    # ── A  (naive FPM concat, no alignment) ──────────────────────────────────
    def _no_align(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        # f0: (B*T, c1, H/2, W/2)  →  (B, T*c1, H/2, W/2)
        f_cat = f0.reshape(B, T*self.c1, H//2, W//2)
        fused = self.pbff_a(f_cat)
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    # ── K_d0  (feature DCN at H/2) ───────────────────────────────────────────
    def _dcn_d0(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        f_list = list(f0.reshape(B,T,self.c1,H//2,W//2).unbind(1))
        fused  = self.align(f_list)
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    # ── K_d1  (feature DCN at H/4) — PROPOSED ────────────────────────────────
    def _dcn_d1(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        # Encode all T frames through shared dn1
        h1, s1 = self.dn1(f0)                                    # (B*T,c2,H/4), (B*T,c1,H/2)
        h_list  = list(h1.reshape(B,T,self.c2,H//4,W//4).unbind(1))
        s1_ctr  = s1.reshape(B,T,self.c1,H//2,W//2)[:,self.C]   # centre-frame H/2 skip
        fused   = self.align(h_list)                              # (B,c2,H/4,W/4)
        # Decode from H/4; up1 uses centre-frame H/2 skip
        x, s2 = self.dn2(fused); x, s3 = self.dn3(x)
        x = self.mid(x)
        x = self.up3(x,s3); x = self.up2(x,s2); x = self.up1(x,s1_ctr)
        return torch.clamp(self.head(x),0.,1.), None

    # ── K_d2  (feature DCN at H/8) ───────────────────────────────────────────
    def _dcn_d2(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        h1, s1 = self.dn1(f0)                                    # (B*T,c2,H/4), (B*T,c1,H/2)
        h2, s2 = self.dn2(h1)                                    # (B*T,c3,H/8), (B*T,c2,H/4)
        h_list  = list(h2.reshape(B,T,self.c3,H//8,W//8).unbind(1))
        s1_ctr  = s1.reshape(B,T,self.c1,H//2,W//2)[:,self.C]
        s2_ctr  = s2.reshape(B,T,self.c2,H//4,W//4)[:,self.C]
        fused   = self.align(h_list)                              # (B,c3,H/8,W/8)
        x, s3 = self.dn3(fused)
        x = self.mid(x)
        x = self.up3(x,s3); x = self.up2(x,s2_ctr); x = self.up1(x,s1_ctr)
        return torch.clamp(self.head(x),0.,1.), None

    # ── K_d3  (feature DCN at H/16 — bottleneck) ─────────────────────────────
    def _dcn_d3(self, spad):
        """
        Encodes all T frames through the full encoder (dn1→dn2→dn3) to reach
        the H/16 bottleneck, applies pairwise DCN, then decodes using mid +
        centre-frame skip connections at every level.

        Skip provenance:
          s3_ctr  H/8,  c3=128  — centre frame output of dn3.blocks (before down)
          s2_ctr  H/4,  c2=64   — centre frame output of dn2.blocks
          s1_ctr  H/2,  c1=32   — centre frame output of dn1.blocks

        The dn1/dn2/dn3 downsampling stages are NOT used in the decoder path;
        the decoder starts directly from mid(fused_h16).
        """
        raw, f0, B, T, H, W = self._enc_batch(spad)
        h1, s1 = self.dn1(f0)                                     # (B*T,c2,H/4),  (B*T,c1,H/2)
        h2, s2 = self.dn2(h1)                                     # (B*T,c3,H/8),  (B*T,c2,H/4)
        h3, s3 = self.dn3(h2)                                     # (B*T,c4,H/16), (B*T,c3,H/8)

        h_list  = list(h3.reshape(B,T,self.c4,H//16,W//16).unbind(1))
        s1_ctr  = s1.reshape(B,T,self.c1,H//2, W//2 )[:,self.C]  # (B,c1,H/2,W/2)
        s2_ctr  = s2.reshape(B,T,self.c2,H//4, W//4 )[:,self.C]  # (B,c2,H/4,W/4)
        s3_ctr  = s3.reshape(B,T,self.c3,H//8, W//8 )[:,self.C]  # (B,c3,H/8,W/8)

        fused = self.align(h_list)                                 # (B,c4,H/16,W/16)
        # Decoder: fused → mid → up3 → up2 → up1 (no further downsampling)
        x = self.mid(fused)
        x = self.up3(x, s3_ctr)
        x = self.up2(x, s2_ctr)
        x = self.up1(x, s1_ctr)
        return torch.clamp(self.head(x), 0., 1.), None

    # ── J  (PreDenoise + SpyNet3 + flow-guided DCN at H/2) ───────────────────
    def _spynet(self, spad):
        raw, f0, B, T, H, W = self._enc_batch(spad)
        raw4 = raw.reshape(B,T,4,H//2,W//2)
        f_list = list(f0.reshape(B,T,self.c1,H//2,W//2).unbind(1))

        # Pre-denoise each frame → 1-ch grey for SpyNet
        dn_grey = []
        for t in range(T):
            dn = self.denoiser(raw4[:,t])                         # (B,4,H/2,W/2)
            dn_grey.append(dn.mean(1, keepdim=True))              # (B,1,H/2,W/2)
        ctr_g = dn_grey[self.C]

        flow_list = [None]*T
        for t in range(T):
            if t != self.C:
                flow_list[t] = self.spynet(dn_grey[t], ctr_g)   # (B,2,H/2,W/2)

        fused = self.align(f_list, flow_list)
        x, s1 = self.dn1(fused); x, s2 = self.dn2(x); x, s3 = self.dn3(x)
        return self._decode(x,s3,s2,s1), None

    # ── N  (Hierarchical cascade H/16→H/8→H/4→H/2) ───────────────────────────
    def _cascade(self, spad):
        B,T,H,W = spad.shape
        f4s,s3s,s2s,s1s,vs = [],[],[],[],[]
        for t in range(T):
            raw,f1 = self._enc(spad[:,t])
            vs.append(self.rexp(raw))
            f2,s1 = self.dn1(f1); f3,s2 = self.dn2(f2); f4,s3 = self.dn3(f3)
            f4s.append(f4); s3s.append(s3); s2s.append(s2); s1s.append(s1)

        def fuse(cas, pbff, beta, flist, clist, prior_list=None):
            cf = clist[self.C]; al=[]; offs=[]
            for t in range(T):
                if t==self.C: al.append(cf); offs.append(None); continue
                pr = prior_list[t] if prior_list else None
                o,a = cas(flist[t],cf,prior=pr); al.append(a); offs.append(o)
            return cf+pbff(torch.cat(al,1)*beta), offs

        fu4,off4 = fuse(self.cas4,self.pf4,self.b4, f4s,f4s)
        pr3 = [None if o is None else F.interpolate(o,scale_factor=2,mode='bilinear',align_corners=False)*2 for o in off4]
        fu3,off3 = fuse(self.cas3,self.pf3,self.b3, s3s,s3s,pr3)
        pr2 = [None if o is None else F.interpolate(o,scale_factor=2,mode='bilinear',align_corners=False)*2 for o in off3]
        fu2,off2 = fuse(self.cas2,self.pf2,self.b2, s2s,s2s,pr2)
        pr1 = [None if o is None else F.interpolate(o,scale_factor=2,mode='bilinear',align_corners=False)*2 for o in off2]

        # Level H/2: value routing (cas1 is val_level, aligns vs not s1s)
        cf1=s1s[self.C]; cv=vs[self.C]; al1=[]
        for t in range(T):
            if t==self.C: al1.append(cv); continue
            pr = pr1[t]
            _,a = self.cas1(s1s[t],cf1,vn=vs[t],prior=pr); al1.append(a)
        fu1 = self.reg(cv+self.pf1(torch.cat(al1,1)*self.b1), cf1)

        x=self.mid(fu4); x=self.up3(x,fu3); x=self.up2(x,fu2); x=self.up1(x,fu1)
        return torch.clamp(self.head(x),0.,1.), None

    # ── C  (Oracle RAFT on clean GT RGB) ─────────────────────────────────────
    def _oracle(self, spad, clean_rgb):
        """clean_rgb: (B,T,3,H,W) float [0,1]"""
        raw, f0, B, T, H, W = self._enc_batch(spad)
        f_list  = list(f0.reshape(B,T,self.c1,H//2,W//2).unbind(1))
        ctr_rgb = clean_rgb[:,self.C]                             # (B,3,H,W)

        flow_list = [None]*T
        for t in range(T):
            if t == self.C: continue
            nbr_rgb = clean_rgb[:,t]
            if self._raft_ok:
                with torch.no_grad():
                    fl = self.raft((ctr_rgb*255.).clamp(0,255),
                                   (nbr_rgb*255.).clamp(0,255))[-1]  # (B,2,H,W)
            else:
                fl = self.raft_fb(ctr_rgb, nbr_rgb)               # (B,2,H,W)
            # Downsample from H×W → H/2×W/2 and halve magnitudes
            flow_list[t] = F.avg_pool2d(fl,2,2)*0.5

        fused = self.align(f_list, flow_list)
        x,s1 = self.dn1(fused); x,s2 = self.dn2(x); x,s3 = self.dn3(x)
        return self._decode(x,s3,s2,s1), None

# ─────────────────────────────────────────────────────────────────────────────
# 7.  LOSSES  (all in [0,1] normalized space)
# ─────────────────────────────────────────────────────────────────────────────
class Charbonnier(nn.Module):
    def __init__(self, eps=1e-3): super().__init__(); self.e = eps
    def forward(self, p, g): return torch.mean(torch.sqrt((p-g)**2+self.e**2))

def grad_loss(p, g):
    pdx,pdy = p[...,:,1:]-p[...,:,:-1], p[...,1:,:]-p[...,:-1,:]
    gdx,gdy = g[...,:,1:]-g[...,:,:-1], g[...,1:,:]-g[...,:-1,:]
    return F.l1_loss(pdx,gdx)+F.l1_loss(pdy,gdy)

def compute_loss(model, pred, gt_01, criterion):
    """
    L = rho_eps(pred, gt_01) [+ 0.1*L_grad]
    L_ng condition omits the gradient term.
    """
    loss = criterion(pred, gt_01)
    if model.mode != "single_frame_no_grad":
        loss = loss + 0.1*grad_loss(pred, gt_01)
    return loss

# ─────────────────────────────────────────────────────────────────────────────
# 8.  METRICS  (display-space = gamma-corrected)
# ─────────────────────────────────────────────────────────────────────────────
def _psnr(p, g):
    mse = F.mse_loss(p,g).item()
    return 100. if mse==0 else 10.*math.log10(1./mse)

def _ssim(p_np, g_np):
    from skimage.metrics import structural_similarity as ssim
    return float(ssim(p_np, g_np, data_range=1.))

def _safe(lst): return float(np.mean(lst)) if lst else float('nan')

# ─────────────────────────────────────────────────────────────────────────────
# 9.  TRAIN / EVAL LOOPS
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, scaler, crit, device, epoch, max_steps=0,
                wandb_on=False, step=0):
    model.train()
    total, n = 0., 0
    needs_rgb = (model.mode == "oracle_flow")
    pbar = tqdm(loader, desc=f"Ep{epoch:03d}[{RUN_LABELS[model.mode]}]",
                leave=False, disable=not _TTY,
                total=max_steps if max_steps>0 else len(loader))
    for batch in pbar:
        spad  = batch["spad_mono_seq"].to(device)
        gt01  = batch["target_01"].unsqueeze(1).to(device)
        rgb   = batch["clean_rgb_seq"].to(device) if needs_rgb else None

        opt.zero_grad(set_to_none=True)
        with autocast("cuda"):
            pred, _ = model(spad, clean_rgb=rgb)
            loss = compute_loss(model, pred, gt01, crit)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()

        total += loss.item(); n += 1; step += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if wandb_on and WANDB_OK:
            import wandb as wb; wb.log({"train/loss": loss.item()}, step=step)
        if max_steps>0 and n>=max_steps: break
    return total/max(n,1), step

@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval()
    plin, pgam, sgam = [], [], []
    needs_rgb = (model.mode == "oracle_flow")
    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False, disable=not _TTY)):
        spad = batch["spad_mono_seq"].to(device)
        gt01 = batch["target_01"].unsqueeze(1).to(device)
        rgb  = batch["clean_rgb_seq"].to(device) if needs_rgb else None
        with autocast("cuda"):
            pred, _ = model(spad, clean_rgb=rgb)
        for b in range(pred.shape[0]):
            p = pred[b,0].float().cpu().clamp(0,1)
            g = gt01[b,0].float().cpu().clamp(0,1)
            plin.append(_psnr(p,g))
            pg = p**(1/GAMMA); gg = g**(1/GAMMA)
            pgam.append(_psnr(pg,gg))
            sgam.append(_ssim(pg.numpy(), gg.numpy()))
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
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", default="")
    p.add_argument("--test_root", default="")
    p.add_argument("--ckpt_dir",  default="./runs/ablation_v4")
    p.add_argument("--ckpt",      default="")
    p.add_argument("--eval_frac", type=float, default=0.1)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--steps_per_epoch", type=int,   default=2000)
    p.add_argument("--eval_batches",    type=int,   default=0)     # 0=all
    p.add_argument("--save_every",      type=int,   default=5)
    p.add_argument("--batch",   type=int,   default=4)
    p.add_argument("--lr",      type=float, default=2e-4)
    p.add_argument("--workers", type=int,   default=4)
    p.add_argument("--crop",     type=int,   default=256)
    p.add_argument("--img_size", type=int,   default=768)
    p.add_argument("--ppp",      type=float, default=PPP)
    p.add_argument("--bins",     type=int,   default=BINS)
    p.add_argument("--sps",      type=int,   default=1, dest="samples_per_scene")
    p.add_argument("--base_c",  type=int, default=32)
    p.add_argument("--n_blocks", type=int, default=2)
    p.add_argument("--n_fpm",    type=int, default=2)
    p.add_argument("--raft_ckpt",    default="",
                   help="Path to pre-downloaded RAFT-small state dict "
                        "(oracle_flow only). Enables frozen RAFT → ~4.4M trainable. "
                        "Generate with: python -c \"from torchvision.models.optical_flow "
                        "import raft_small,Raft_Small_Weights; import torch; "
                        "torch.save(raft_small(weights=Raft_Small_Weights.DEFAULT)"
                        ".state_dict(),'raft_small.pth')\"")
    p.add_argument("--mode", default="dcn_d1", choices=QuantaMonoNet.MODES,
                   help="Ablation condition (see file header for full list)")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--start_step",    type=int, default=0)
    p.add_argument("--wandb_project", default="quanta-ablation-v4")
    p.add_argument("--wandb_run",     default="")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--seed",          type=int, default=42)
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
    args = parse()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.backends.cudnn.benchmark = not args.eval_only
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label = RUN_LABELS[args.mode]
    print(f"\n{'='*60}")
    print(f"  QuantaMonoNet ablation-v4  [{label}]")
    print(f"  device={device}   mode={args.mode}")
    print(f"{'='*60}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    model = QuantaMonoNet(T=SEQ_LEN, bc=args.base_c, nb=args.n_blocks,
                          nfpm=args.n_fpm, mode=args.mode,
                          raft_ckpt=getattr(args,'raft_ckpt','')).to(device)

    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6
    n_tt = sum(p.numel() for p in model.parameters())/1e6
    print(f"  trainable={n_tr:.3f} M   total={n_tt:.3f} M")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        print(f"  [loaded] {args.ckpt}")

    use_wb = (not args.no_wandb) and WANDB_OK
    if use_wb:
        import wandb as wb
        wb.init(project=args.wandb_project, name=args.wandb_run or label,
                config=vars(args))

    # ── Data ────────────────────────────────────────────────────────────────
    tr_root = args.data_root
    if os.path.isdir(os.path.join(tr_root,"train")): tr_root = os.path.join(tr_root,"train")
    ts_root = args.test_root or (
        os.path.join(args.data_root,"test") if os.path.isdir(
            os.path.join(args.data_root,"test")) else "")

    if args.eval_only:
        src = build_test(ts_root) if ts_root else build_splits(tr_root,args.eval_frac,args.seed)[1]
        ds  = QuantaMonoDataset(src, args.img_size, args.ppp, args.bins)
        res = evaluate(model, _loader(ds,1,False,args.workers), device, args.eval_batches)
        print_results(res, f"TEST | {label}")
        if use_wb:
            import wandb as wb; wb.log(res); wb.finish()
        return

    tr_s, ev_s = build_splits(tr_root, args.eval_frac, args.seed)

    # Auto-scale samples_per_scene to fill steps_per_epoch
    sps = args.samples_per_scene
    if args.steps_per_epoch > 0 and tr_s:
        need = math.ceil(args.steps_per_epoch*args.batch/len(tr_s))
        if sps < need: print(f"  [auto] sps {sps}→{need}"); sps = need

    def _ds(smp, aug, rp=False):
        return QuantaMonoDataset(smp, args.img_size, args.ppp, args.bins,
                                 aug, args.crop, args.seed, rp, sps)

    tr_ld = _loader(_ds(tr_s,True,True), args.batch, True, args.workers, drop=True)
    ev_ld = _loader(_ds(ev_s,False), 1, False, args.workers) if ev_s else None
    steps = args.steps_per_epoch if args.steps_per_epoch>0 else len(tr_ld)

    crit    = Charbonnier()
    opt     = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=1e-4, betas=(0.9,0.9))
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, 1e-6)
    scaler  = GradScaler("cuda")
    best    = 0.; gstep = args.start_step; logf = os.path.join(args.ckpt_dir,"log.csv")

    for ep in range(1, args.epochs+1):
        t0 = time.time()
        tloss, gstep = train_epoch(model,tr_ld,opt,scaler,crit,device,ep,steps,use_wb,gstep)
        sched.step()

        psnr_g = ssim_g = float('nan')
        if ev_ld:
            res = evaluate(model,ev_ld,device,args.eval_batches)
            psnr_g, ssim_g = res["psnr_gam"], res["ssim_gam"]

        lr = opt.param_groups[0]["lr"]
        print(f"Ep{ep:03d}  loss={tloss:.4f}  PSNRγ={psnr_g:.3f}  "
              f"SSIMγ={ssim_g:.4f}  lr={lr:.1e}  {time.time()-t0:.0f}s")

        if use_wb:
            import wandb as wb
            wb.log(dict(epoch=ep, loss=tloss, psnr_gam=psnr_g, ssim_gam=ssim_g,lr=lr),step=gstep)

        with open(logf,"a") as f:
            f.write(f"{ep},{tloss:.6f},{psnr_g:.4f},{ssim_g:.4f},{lr:.2e}\n")

        is_best = psnr_g > best
        if is_best: best = psnr_g
        state = dict(epoch=ep, model=model.state_dict(), optimizer=opt.state_dict(),
                     scheduler=sched.state_dict(), best_psnr_gam=best, args=vars(args))
        torch.save(state, os.path.join(args.ckpt_dir,"latest.pth"))
        if is_best: torch.save(state, os.path.join(args.ckpt_dir,"best.pth"))
        elif ep % args.save_every == 0:
            torch.save(state, os.path.join(args.ckpt_dir,f"ep{ep:04d}.pth"))

    if use_wb: import wandb as wb; wb.finish()

if __name__ == "__main__":
    main()