#!/usr/bin/env python3
"""
QUIVER reference model evaluation on the ablation test set.
──────────────────────────────────────────────────────────
Checkpoint: quiver_3p25ppp_real.pth  (3.25 PPP grayscale SPAD)
Dataset:    i2-2kfps_v1_png/test  (31 scenes, non-overlapping 11-frame windows)

Simulation:
  Same simulate_mono() as ablation models (RGB → photon counts, PPP=3.25, BINS=7).
  The SPAD sequence (T, H, W) ∈ [0,1] is fed directly to QUIVER as (1, T, 1, H, W).

Metrics (matching eval_ablation_v2.py):
  - Linear:  pred_01 vs target_01   (photon-count domain, normalised by pct99)
  - Gamma:   pred^(1/2.2) vs gt^(1/2.2)   (perceptual, fairer for gamma-output model)
  Note: QUIVER outputs gamma-compressed values (~gray/255); our GT is linear-photon.
        Gamma metrics are the most meaningful cross-model comparison.

Results saved to runs/test_results_QUIVER/
  summary.csv, per_window.csv, visualisation PNGs
"""

import os, sys, math, csv, argparse, importlib.util
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from tqdm import tqdm

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--device',  default='cuda:0')
p.add_argument('--out_dir', default='')
args = p.parse_args()

DEVICE   = torch.device(args.device)
ROOT     = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
QUIVER_ROOT = '/home/samuel/reference/Quanta_Video_Restoration-QUIVER-'
CKPT     = os.path.join(QUIVER_ROOT, 'checkpoints', 'quiver_3p25ppp_real.pth')
OUT_DIR  = args.out_dir or os.path.join(ROOT, 'runs', 'test_results_QUIVER')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Import simulation helpers from ablation ────────────────────────────────────
def _load_mod(name, rel_path):
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing ablation module for simulate_mono…")
v7 = _load_mod('v7', 'train_ablation_v7.py')
print("  done.")

SEQ_LEN = v7.SEQ_LEN   # 11
CENTER  = v7.HALF_WIN  # 5
PPP     = v7.PPP       # 3.25
BINS    = v7.BINS      # 7

# ── QUIVER model ───────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(QUIVER_ROOT, 'code', 'quiver'))
sys.path.insert(0, os.path.join(QUIVER_ROOT, 'code', 'common'))
import quiver_qis_model

quiver_args = type('Args', (), dict(
    n_features=64, n_blocks=12,
    future_frames=5, past_frames=5,
    inp_ch=1, activation='gelu',
    spynet_path='', load_spynet_weights=False,
))()

print("Loading QUIVER model…")
model = quiver_qis_model.QUIVER(quiver_args).to(DEVICE)
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
missing, unexpected = model.load_state_dict(sd, strict=False)
if missing:   print(f"  WARNING  missing keys:    {missing[:5]}")
if unexpected: print(f"  WARNING  unexpected keys: {unexpected[:5]}")
model.eval()
n_params = sum(x.numel() for x in model.parameters() if x.requires_grad)
print(f"  QUIVER loaded  ({n_params/1e6:.2f}M params)")

# ── LPIPS ──────────────────────────────────────────────────────────────────────
import lpips as lpips_lib
lpips_fn = lpips_lib.LPIPS(net='alex').to(DEVICE)
lpips_fn.eval()

# ── Metrics ────────────────────────────────────────────────────────────────────
def metric_psnr(pred_t: torch.Tensor, gt_t: torch.Tensor) -> float:
    mse = F.mse_loss(pred_t, gt_t).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(1.0 / mse)

def metric_ssim(pred_np: np.ndarray, gt_np: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as _ssim
    return float(_ssim(pred_np, gt_np, data_range=1.0))

def metric_lpips(pred_t: torch.Tensor, gt_t: torch.Tensor) -> float:
    p = pred_t.expand(-1, 3, -1, -1) * 2 - 1
    g = gt_t.expand(-1, 3, -1, -1)   * 2 - 1
    with torch.no_grad():
        return float(lpips_fn(p.float(), g.float()).item())

# ── Image loading at native 512×512 ────────────────────────────────────────────
def load_img_512(path: str) -> np.ndarray:
    img = Image.open(path).convert('RGB')
    w, h = img.size
    sq   = min(h, w)
    img  = img.crop(((w - sq) // 2, (h - sq) // 2,
                     (w + sq) // 2, (h + sq) // 2))
    if img.size != (512, 512):
        img = img.resize((512, 512), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0

# ── Panel helpers ──────────────────────────────────────────────────────────────
def u8(arr: np.ndarray) -> np.ndarray:
    return np.repeat(np.uint8(np.clip(arr, 0, 1) * 255)[..., None], 3, axis=2)

def add_label(img: np.ndarray, txt: str, psnr_val: float = None) -> np.ndarray:
    out = img.copy()
    text = f"{txt} {psnr_val:.2f}dB" if psnr_val is not None else txt
    cv2.putText(out, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def hstack(panels: list) -> np.ndarray:
    SEP = np.full((panels[0].shape[0], 3, 3), 25, np.uint8)
    out = [panels[0]]
    for panel in panels[1:]:
        out += [SEP, panel]
    return np.concatenate(out, axis=1)

# ── Main evaluation loop ────────────────────────────────────────────────────────
results = {'psnr': [], 'ssim': [], 'lpips': [],
           'psnr_g': [], 'ssim_g': [], 'lpips_g': []}
per_rows = []

scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes  →  results in {OUT_DIR}\n")

for scene in tqdm(scenes, desc='Scenes'):
    sdir = os.path.join(TEST_ROOT, scene)
    pngs = sorted(f for f in os.listdir(sdir) if f.lower().endswith('.png'))
    wins = [pngs[i:i + SEQ_LEN]
            for i in range(0, len(pngs) - SEQ_LEN + 1, SEQ_LEN)]

    scene_dir = os.path.join(OUT_DIR, scene)
    os.makedirs(scene_dir, exist_ok=True)

    for w_idx, window in enumerate(wins):
        if len(window) < SEQ_LEN:
            continue

        seq = np.stack([load_img_512(os.path.join(sdir, f)) for f in window])
        # seq: (T, H, W, 3) float32 [0,1]

        sim     = v7.simulate_mono(seq, PPP, BINS, CENTER)
        spad_np = sim['spad_mono_seq']   # (T, H, W) float32 [0,1]
        pct99   = sim['pct99']           # scalar

        # Target in linear photon domain (same as ablation eval)
        gt_t  = torch.from_numpy(sim['target_scaled']
                                 ).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1,1,H,W)
        gt_01 = torch.clamp(gt_t / (pct99 + 1e-8), 0, 1).float()

        # SPAD as (1, T, 1, H, W) for QUIVER
        spad_t = (torch.from_numpy(spad_np)
                  .unsqueeze(0)          # (1,T,H,W)
                  .unsqueeze(2)          # (1,T,1,H,W)
                  .to(DEVICE).float())

        # ── QUIVER inference ───────────────────────────────────────────────────
        with torch.no_grad():
            _, out1, _, _ = model(spad_t)
        # out1: (1, 1, 1, H, W)  — gamma-compressed grayscale
        pred_quiver = torch.clamp(out1[:, 0, :, :, :], 0, 1).float()  # (1,1,H,W)

        pred_np = pred_quiver[0, 0].cpu().numpy()
        gt_np   = gt_01[0, 0].cpu().numpy()

        # Linear metrics (QUIVER gamma output vs our linear GT — shows domain gap)
        ps = metric_psnr(pred_quiver, gt_01)
        ss = metric_ssim(pred_np, gt_np)
        ls = metric_lpips(pred_quiver, gt_01)
        results['psnr'].append(ps)
        results['ssim'].append(ss)
        results['lpips'].append(ls)

        # Gamma-corrected metrics (both lifted to gamma — fairer comparison)
        pg    = pred_quiver ** (1 / 2.2)   # QUIVER is already ~gamma, small effect
        gg    = gt_01       ** (1 / 2.2)
        pg_np = pg[0, 0].cpu().numpy()
        gg_np = gg[0, 0].cpu().numpy()
        psg = metric_psnr(pg, gg)
        ssg = metric_ssim(pg_np, gg_np)
        lsg = metric_lpips(pg, gg)
        results['psnr_g'].append(psg)
        results['ssim_g'].append(ssg)
        results['lpips_g'].append(lsg)

        per_rows.append({
            'scene': scene, 'window': w_idx,
            'psnr':   f'{ps:.4f}', 'ssim':   f'{ss:.4f}', 'lpips':   f'{ls:.4f}',
            'psnr_g': f'{psg:.4f}','ssim_g': f'{ssg:.4f}','lpips_g': f'{lsg:.4f}',
        })

        # ── Visualisation ──────────────────────────────────────────────────────
        spad_center = spad_np[CENTER]
        panels = [
            add_label(u8(spad_center),  'SPAD input'),
            add_label(u8(pred_np),      'QUIVER', ps),
            add_label(u8(gt_np),        'GT (linear)'),
            add_label(u8(pg_np),        'QUIVER^(1/2.2)', psg),
            add_label(u8(gg_np),        'GT^(1/2.2)'),
        ]
        strip = hstack(panels)
        cv2.imwrite(
            os.path.join(scene_dir, f'win{w_idx:02d}.png'),
            cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)
        )

# ── Aggregate ─────────────────────────────────────────────────────────────────
mp, ms, ml  = (np.mean(results[k]) for k in ('psnr', 'ssim', 'lpips'))
gp, gs, gl  = (np.mean(results[k]) for k in ('psnr_g', 'ssim_g', 'lpips_g'))

print("\n" + "="*70)
print(f"{'':22}  {'--- Linear ---':>26}    {'--- Gamma ---':>26}")
print(f"{'':22}  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}    {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print(f"{'QUIVER (3.25ppp)':22}  {mp:8.3f} {ms:8.4f} {ml:8.4f}    {gp:8.3f} {gs:8.4f} {gl:8.4f}")
print("="*70)

# ── Write CSVs ────────────────────────────────────────────────────────────────
sum_path = os.path.join(OUT_DIR, 'summary.csv')
with open(sum_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['condition',
                                       'psnr', 'ssim', 'lpips',
                                       'psnr_gamma', 'ssim_gamma', 'lpips_gamma'])
    w.writeheader()
    w.writerow({'condition': 'QUIVER_3p25ppp',
                'psnr': f'{mp:.4f}', 'ssim': f'{ms:.4f}', 'lpips': f'{ml:.4f}',
                'psnr_gamma': f'{gp:.4f}', 'ssim_gamma': f'{gs:.4f}',
                'lpips_gamma': f'{gl:.4f}'})

win_path = os.path.join(OUT_DIR, 'per_window.csv')
with open(win_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
    w.writeheader()
    w.writerows(per_rows)

print(f"\nSaved:\n  {sum_path}\n  {win_path}\n  {OUT_DIR}/<scene>/win*.png")
