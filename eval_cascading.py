#!/usr/bin/env python3
"""
Test-set evaluation for v11 Cascading DCN (condition N_cascading_dcn).
Mirrors eval_ablation_v2.py / eval_LM.py exactly:
  - 31 test scenes, non-overlapping 11-frame windows
  - Native 512x512 eval (centre-crop from 1024x512 raw)
  - Metrics: PSNR / SSIM / LPIPS  (linear + gamma)
  - Visualisation PNGs per scene
  - summary.csv + per_window.csv  -> runs/test_results_cascading/
"""

import os, sys, math, csv, argparse, importlib.util
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from tqdm import tqdm

# ── CLI ───────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument('--device',  default='cuda:0')
ap.add_argument('--out_dir', default='')
args = ap.parse_args()

DEVICE    = torch.device(args.device)
ROOT      = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
OUT_DIR   = args.out_dir or os.path.join(ROOT, 'runs', 'test_results_cascading')
CKPT      = os.path.join(ROOT, 'runs', 'v11_L_cascading_dcn', 'best_model.pth')

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load v11 module ────────────────────────────────────────────────────────────
def _load_mod(name, rel_path):
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing v11 module…")
v11 = _load_mod('v11', 'train_ablation_v11.py')
print("  done.")

SEQ_LEN = v11.SEQ_LEN   # 11
CENTER  = v11.HALF_WIN  # 5
PPP     = v11.PPP       # 3.25
BINS    = v11.BINS      # 7

# ── Build model ────────────────────────────────────────────────────────────────
print("Building cascading_dcn model…")
model = v11.QuantaMonoNet(
    T=SEQ_LEN, base_c=32, n_blocks=2, n_fpm=2,
    align_mode='cascading_dcn',
).to(DEVICE)

ck = torch.load(CKPT, map_location='cpu', weights_only=False)
sd = ck.get('model', ck)
missing, unexpected = model.load_state_dict(sd, strict=False)
if missing:    print(f"  WARNING missing:    {missing[:5]}")
if unexpected: print(f"  WARNING unexpected: {unexpected[:5]}")
model.eval()
n = sum(x.numel() for x in model.parameters() if x.requires_grad)
print(f"  Cascading DCN loaded  ({n/1e6:.2f}M params)  ckpt: {CKPT}")

# ── LPIPS ──────────────────────────────────────────────────────────────────────
import lpips as lpips_lib
lpips_fn = lpips_lib.LPIPS(net='alex').to(DEVICE)
lpips_fn.eval()

# ── Metrics ────────────────────────────────────────────────────────────────────
def metric_psnr(pred_t, gt_t):
    mse = F.mse_loss(pred_t, gt_t).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(1.0 / mse)

def metric_ssim(pred_np, gt_np):
    from skimage.metrics import structural_similarity as _ssim
    return float(_ssim(pred_np, gt_np, data_range=1.0))

def metric_lpips(pred_t, gt_t):
    p = pred_t.expand(-1, 3, -1, -1) * 2 - 1
    g = gt_t.expand(-1, 3, -1, -1)   * 2 - 1
    with torch.no_grad():
        return float(lpips_fn(p.float(), g.float()).item())

# ── Image loading ──────────────────────────────────────────────────────────────
def load_img_512(path):
    img = Image.open(path).convert('RGB')
    w, h = img.size
    sq   = min(h, w)
    img  = img.crop(((w - sq) // 2, (h - sq) // 2,
                     (w + sq) // 2, (h + sq) // 2))
    if img.size != (512, 512):
        img = img.resize((512, 512), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0

# ── Visualisation helpers ──────────────────────────────────────────────────────
def u8(arr):
    return np.repeat(np.uint8(np.clip(arr, 0, 1) * 255)[..., None], 3, axis=2)

def add_label(img, txt, psnr_val=None):
    out  = img.copy()
    text = f"{txt} {psnr_val:.2f}dB" if psnr_val is not None else txt
    cv2.putText(out, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def hstack(panels):
    SEP = np.full((panels[0].shape[0], 3, 3), 25, np.uint8)
    out = [panels[0]]
    for panel in panels[1:]:
        out += [SEP, panel]
    return np.concatenate(out, axis=1)

# ── Main evaluation loop ───────────────────────────────────────────────────────
res = {'psnr': [], 'ssim': [], 'lpips': [],
       'psnr_g': [], 'ssim_g': [], 'lpips_g': []}
per_rows = []

scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes  ->  {OUT_DIR}\n")

for scene in tqdm(scenes, desc='Scenes'):
    sdir = os.path.join(TEST_ROOT, scene)
    pngs = sorted(f for f in os.listdir(sdir) if f.lower().endswith('.png'))
    wins = [pngs[i:i + SEQ_LEN]
            for i in range(0, len(pngs) - SEQ_LEN + 1, SEQ_LEN)]

    os.makedirs(os.path.join(OUT_DIR, scene), exist_ok=True)

    for w_idx, window in enumerate(wins):
        if len(window) < SEQ_LEN:
            continue

        seq     = np.stack([load_img_512(os.path.join(sdir, f)) for f in window])
        sim     = v11.simulate_mono(seq, PPP, BINS, CENTER)
        spad_np = sim['spad_mono_seq']   # (T, H, W)
        pct99   = sim['pct99']

        spad_t = torch.from_numpy(spad_np).unsqueeze(0).to(DEVICE).float()  # (1,T,H,W)
        gt_t   = torch.from_numpy(sim['target_scaled']
                                  ).unsqueeze(0).unsqueeze(0).to(DEVICE)    # (1,1,H,W)
        gt_01  = torch.clamp(gt_t / (pct99 + 1e-8), 0, 1).float()

        with torch.no_grad(), torch.amp.autocast('cuda'):
            pred, _ = model(spad_t)

        pred_01 = torch.clamp(pred / (pct99 + 1e-8), 0, 1).float()
        pred_np = pred_01[0, 0].cpu().numpy()
        gt_np   = gt_01[0, 0].cpu().numpy()

        # Linear metrics
        ps = metric_psnr(pred_01, gt_01)
        ss = metric_ssim(pred_np, gt_np)
        ls = metric_lpips(pred_01, gt_01)
        res['psnr'].append(ps); res['ssim'].append(ss); res['lpips'].append(ls)

        # Gamma-corrected metrics
        pg    = pred_01 ** (1 / 2.2)
        gg    = gt_01   ** (1 / 2.2)
        pg_np = pg[0, 0].cpu().numpy()
        gg_np = gg[0, 0].cpu().numpy()
        psg = metric_psnr(pg, gg)
        ssg = metric_ssim(pg_np, gg_np)
        lsg = metric_lpips(pg, gg)
        res['psnr_g'].append(psg); res['ssim_g'].append(ssg); res['lpips_g'].append(lsg)

        per_rows.append({
            'scene': scene, 'window': w_idx,
            'psnr':   f'{ps:.4f}',  'ssim':   f'{ss:.4f}',  'lpips':   f'{ls:.4f}',
            'psnr_g': f'{psg:.4f}', 'ssim_g': f'{ssg:.4f}', 'lpips_g': f'{lsg:.4f}',
        })

        # Visualisation
        panels = [
            add_label(u8(spad_np[CENTER]), 'SPAD input'),
            add_label(u8(pred_np),         'Cascading DCN', ps),
            add_label(u8(gt_np),           'GT (linear)'),
            add_label(u8(pg_np),           'Pred^(1/2.2)', psg),
            add_label(u8(gg_np),           'GT^(1/2.2)'),
        ]
        strip = hstack(panels)
        cv2.imwrite(
            os.path.join(OUT_DIR, scene, f'win{w_idx:02d}.png'),
            cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)
        )

# ── Aggregate & print ──────────────────────────────────────────────────────────
mp, ms, ml = (np.mean(res[k]) for k in ('psnr', 'ssim', 'lpips'))
gp, gs, gl = (np.mean(res[k]) for k in ('psnr_g', 'ssim_g', 'lpips_g'))

print("\n" + "="*72)
print(f"{'':24}  {'--- Linear ---':>26}    {'--- Gamma ---':>26}")
print(f"{'':24}  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}    {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print(f"{'Cascading DCN (v11)':24}  {mp:8.3f} {ms:8.4f} {ml:8.4f}    {gp:8.3f} {gs:8.4f} {gl:8.4f}")
print("="*72)

# ── Write CSVs ─────────────────────────────────────────────────────────────────
sum_path = os.path.join(OUT_DIR, 'summary.csv')
with open(sum_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['condition', 'psnr', 'ssim', 'lpips',
                                       'psnr_gamma', 'ssim_gamma', 'lpips_gamma'])
    w.writeheader()
    w.writerow({'condition': 'N_cascading_dcn',
                'psnr': f'{mp:.4f}', 'ssim': f'{ms:.4f}', 'lpips': f'{ml:.4f}',
                'psnr_gamma': f'{gp:.4f}', 'ssim_gamma': f'{gs:.4f}',
                'lpips_gamma': f'{gl:.4f}'})

win_path = os.path.join(OUT_DIR, 'per_window.csv')
with open(win_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
    w.writeheader(); w.writerows(per_rows)

print(f"\nSaved:\n  {sum_path}\n  {win_path}\n  {OUT_DIR}/<scene>/win*.png")
