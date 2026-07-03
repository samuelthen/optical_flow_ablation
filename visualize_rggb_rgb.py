#!/usr/bin/env python3
"""
Visualize RGGB→RGB model (K_d1_rggb_rgb) predictions vs GT and mono baseline.

Saves per-sample panels and a summary grid.
"""
import argparse, importlib.util, math, os, sys
import cv2; cv2.setNumThreads(0)
import numpy as np
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

ROOT     = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
OUT_DIR  = os.path.join(ROOT, 'runs/visuals_rggb_rgb')

p = argparse.ArgumentParser()
p.add_argument('--device',   default='cuda:0')
p.add_argument('--n_scenes', type=int, default=6,  help='number of test scenes to visualise')
p.add_argument('--seed',     type=int, default=42)
p.add_argument('--crop',     type=int, default=256, help='centre crop size for display')
args = p.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device(args.device)
np.random.seed(args.seed)

SEQ = 11; CTR = SEQ // 2; PPP = 3.25; BINS = 7; GAMMA = 2.2

# ── load modules ─────────────────────────────────────────────────────────────
def _load_mod(name, rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

v17 = _load_mod('v17', 'train_ablation_v17.py')
v18 = _load_mod('v18', 'train_ablation_v18_ rggbtorgb.py')

# ── load models ───────────────────────────────────────────────────────────────
print("Loading K_d1_rggb_rgb …")
ck_rgb = torch.load(os.path.join(ROOT, 'runs/ablation_v18/K_d1_rggb_rgb/best.pth'),
                    map_location='cpu', weights_only=True)
model_rgb = v18.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode='dcn_d1',
                               out_ch=3, target_mode='rgb').to(device)
model_rgb.load_state_dict(ck_rgb['model']); model_rgb.eval()
print(f"  ep={ck_rgb['epoch']}  best_psnr={ck_rgb['best_psnr_gam']:.4f}")

print("Loading K_d1_rggb (mono baseline for RGGB input) …")
ck_mono = torch.load(os.path.join(ROOT, 'runs/ablation_v18/K_d1_rggb/best.pth'),
                     map_location='cpu', weights_only=True)
model_mono_rggb = v18.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode='dcn_d1',
                                     out_ch=1, target_mode='luma').to(device)
model_mono_rggb.load_state_dict(ck_mono['model']); model_mono_rggb.eval()

print("Loading K_d1_dcn_h4 (best mono baseline) …")
ck_v17 = torch.load(os.path.join(ROOT, 'runs/ablation_v17/K_d1_dcn_h4/best.pth'),
                    map_location='cpu', weights_only=True)
model_v17 = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode='dcn_d1').to(device)
model_v17.load_state_dict(ck_v17['model']); model_v17.eval()

# ── helpers ───────────────────────────────────────────────────────────────────
def _psnr(a, b):
    mse = float(F.mse_loss(torch.from_numpy(a), torch.from_numpy(b)).item())
    return 100.0 if mse == 0 else 10*math.log10(1/mse)

def _gam(x): return np.clip(x, 0, 1) ** (1/GAMMA)

def sim_rggb(rgb_BTHW3, alpha_val):
    x_lin = rgb_BTHW3[0].astype(np.float64) ** GAMMA
    T, H, W, _ = x_lin.shape
    r_m, _, _, g_m, b_m = v18._rggb_masks(H, W)
    frames = []
    for t in range(T):
        lam = np.zeros((H, W), np.float64)
        lam[r_m] = x_lin[t,:,:,0][r_m] * alpha_val
        lam[g_m] = x_lin[t,:,:,1][g_m] * alpha_val
        lam[b_m] = x_lin[t,:,:,2][b_m] * alpha_val
        p = np.clip(1 - np.exp(-lam/BINS), 0, 1)
        frames.append(np.random.binomial(BINS, p).astype(np.float32)/BINS)
    return np.stack(frames, 0)

def centre_crop(arr2d, size):
    H, W = arr2d.shape[:2]
    y0 = (H - size) // 2; x0 = (W - size) // 2
    return arr2d[y0:y0+size, x0:x0+size]

# ── dataset ───────────────────────────────────────────────────────────────────
def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.png'))

scenes = sorted(d for d in
    [os.path.join(TEST_ROOT, s) for s in os.listdir(TEST_ROOT)]
    if os.path.isdir(d) and len(_pngs(d)) >= SEQ)
scenes = scenes[:args.n_scenes]
print(f"\nRunning on {len(scenes)} scenes …")

# ── per-scene inference ───────────────────────────────────────────────────────
records = []

for si, scene_dir in enumerate(scenes):
    scene_name = os.path.basename(scene_dir)
    paths = _pngs(scene_dir)[:SEQ]

    # load RGB frames
    frames_rgb = []
    for path in paths:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        frames_rgb.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.)
    seq = np.stack(frames_rgb, 0)   # (T,H,W,3) sRGB [0,1]

    # scene stats
    x_lin, alpha, pct99 = v17._scene_stats(seq, PPP, CTR)
    sim   = v17._sim_on_patch(x_lin, alpha, BINS, CTR, pct99)
    spad_mono = sim['spad_mono_seq']   # (T,H,W)
    gt_s      = sim['target_s']        # (H,W) alpha*(R+G+B) at centre
    gt_01     = np.clip(gt_s / pct99, 0, 1)
    gt_gam    = _gam(gt_01)

    # simulate RGGB SPAD
    rgb_BTHW3 = seq.transpose(0,2,3,1)[np.newaxis] if False else \
                seq[np.newaxis]           # (1,T,H,W,3)
    rggb = sim_rggb(rgb_BTHW3, alpha)    # (T,H,W)

    # centre frame RGGB raw (for display)
    rggb_ctr = rggb[CTR]   # (H,W)

    H, W = gt_gam.shape

    # ── run inference ─────────────────────────────────────────────────────────
    with torch.no_grad():
        spad_t = torch.from_numpy(spad_mono[np.newaxis]).to(device)   # (1,T,H,W)
        rggb_t = torch.from_numpy(rggb[np.newaxis]).to(device)         # (1,T,H,W)

        # RGGB→RGB model  → (1,3,H,W) raw photon counts
        pred_rgb_raw, _ = model_rgb(rggb_t.float())   # (1,3,H,W)
        pred_rgb_sum    = pred_rgb_raw.sum(1, keepdim=True)   # (1,1,H,W) α*(R+G+B)
        pred_rgb_01     = (pred_rgb_sum / (pct99+1e-8)).clamp(0,1)
        pred_rgb_gam    = pred_rgb_01 ** (1/GAMMA)

        # individual RGB channels normalised for display
        # per-channel: normalise each to [0,1] by shared p99
        pred_rgb_3ch    = (pred_rgb_raw / (pct99+1e-8)).clamp(0,1)   # (1,3,H,W)
        pred_rgb_color  = pred_rgb_3ch[0].permute(1,2,0).cpu().numpy()  # (H,W,3)
        pred_rgb_color  = _gam(pred_rgb_color)   # gamma for display

        # RGGB→Mono model
        pred_rggb_raw, _ = model_mono_rggb(rggb_t.float())
        pred_rggb_01      = (pred_rggb_raw / (pct99+1e-8)).clamp(0,1)
        pred_rggb_gam     = pred_rggb_01[0,0].cpu().numpy() ** (1/GAMMA)

        # mono SPAD model (best reference)
        pred_v17_raw, _  = model_v17(spad_t.float())
        pred_v17_01      = (pred_v17_raw / (pct99+1e-8)).clamp(0,1)
        pred_v17_gam     = pred_v17_01[0,0].cpu().numpy() ** (1/GAMMA)

    pred_rgb_gam_np   = pred_rgb_gam[0,0].cpu().numpy()   # (H,W) combined
    pred_rgb_raw_01   = pred_rgb_01[0,0].cpu().numpy()     # linear

    # PSNR
    psnr_rgb  = _psnr(pred_rgb_gam_np,   gt_gam)
    psnr_rggb = _psnr(pred_rggb_gam,     gt_gam)
    psnr_v17  = _psnr(pred_v17_gam,      gt_gam)
    psnr_gt   = 100.0

    print(f"  {scene_name}  PSNRγ — RGGB→RGB:{psnr_rgb:.2f}  RGGB→Mono:{psnr_rggb:.2f}  MonoDCN:{psnr_v17:.2f}")

    records.append(dict(
        scene        = scene_name,
        seq          = seq,
        rggb_ctr     = rggb_ctr,
        spad_ctr     = spad_mono[CTR],
        gt_gam       = gt_gam,
        pred_rgb_color = pred_rgb_color,   # (H,W,3) gamma display
        pred_rgb_gray  = pred_rgb_gam_np,  # (H,W) combined sum
        pred_rggb_gray = pred_rggb_gam,    # (H,W)
        pred_v17_gray  = pred_v17_gam,     # (H,W)
        psnr_rgb     = psnr_rgb,
        psnr_rggb    = psnr_rggb,
        psnr_v17     = psnr_v17,
        alpha        = alpha,
        pct99        = pct99,
    ))

# ── per-scene panel ───────────────────────────────────────────────────────────
CS = args.crop   # crop size for display

def add_label(ax, txt, fontsize=8, color='white'):
    ax.text(0.02, 0.97, txt, transform=ax.transAxes,
            fontsize=fontsize, va='top', ha='left',
            color=color, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.5))

def add_psnr(ax, psnr, fontsize=8):
    ax.text(0.98, 0.03, f'PSNRγ={psnr:.2f} dB', transform=ax.transAxes,
            fontsize=fontsize, va='bottom', ha='right',
            color='yellow', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.5))

for rec in records:
    scene = rec['scene']
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    fig.suptitle(f'RGGB→RGB model — {scene}  (α={rec["alpha"]:.3f}  p99={rec["pct99"]:.3f})',
                 fontsize=11, y=0.99)

    # Row 0: inputs
    # 0,0 — Centre RGB frame (ground truth colour)
    gt_color = centre_crop(rec['seq'][CTR], CS)  # (CS,CS,3)
    axes[0,0].imshow(gt_color)
    add_label(axes[0,0], 'GT colour (sRGB)')

    # 0,1 — RGGB SPAD mosaic (zoomed to show mosaic pattern)
    rggb_show = centre_crop(rec['rggb_ctr'], CS)
    axes[0,1].imshow(rggb_show, cmap='gray', vmin=0, vmax=1)
    add_label(axes[0,1], f'RGGB SPAD (centre frame)\nα={rec["alpha"]:.3f}')

    # 0,2 — Mono SPAD
    spad_show = centre_crop(rec['spad_ctr'], CS)
    axes[0,2].imshow(spad_show, cmap='gray', vmin=0, vmax=1)
    add_label(axes[0,2], 'Mono SPAD (centre frame)')

    # 0,3 — GT (gamma)
    gt_show = centre_crop(rec['gt_gam'], CS)
    axes[0,3].imshow(gt_show, cmap='gray', vmin=0, vmax=1)
    add_label(axes[0,3], 'GT (gamma-corrected)')
    add_psnr(axes[0,3], 100.0)

    # Row 1: predictions
    # 1,0 — RGGB→RGB colour output
    rgb_color_show = centre_crop(rec['pred_rgb_color'], CS)
    axes[1,0].imshow(np.clip(rgb_color_show, 0, 1))
    add_label(axes[1,0], 'RGGB→RGB (colour out, γ)')
    add_psnr(axes[1,0], rec['psnr_rgb'])

    # 1,1 — RGGB→RGB as grayscale (sum of channels, for fair comparison)
    rgb_gray_show = centre_crop(rec['pred_rgb_gray'], CS)
    axes[1,1].imshow(rgb_gray_show, cmap='gray', vmin=0, vmax=1)
    add_label(axes[1,1], 'RGGB→RGB (sum→gray, γ)')
    add_psnr(axes[1,1], rec['psnr_rgb'])

    # 1,2 — RGGB→Mono
    rggb_show2 = centre_crop(rec['pred_rggb_gray'], CS)
    axes[1,2].imshow(rggb_show2, cmap='gray', vmin=0, vmax=1)
    add_label(axes[1,2], 'RGGB→Mono (DCN d=1)')
    add_psnr(axes[1,2], rec['psnr_rggb'])

    # 1,3 — Mono SPAD baseline
    v17_show = centre_crop(rec['pred_v17_gray'], CS)
    axes[1,3].imshow(v17_show, cmap='gray', vmin=0, vmax=1)
    add_label(axes[1,3], 'Mono SPAD (DCN d=1)')
    add_psnr(axes[1,3], rec['psnr_v17'])

    for ax in axes.flat:
        ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f'{scene}_panel.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved: {out_path}")

# ── summary grid: best / median / worst RGGB→RGB scenes ─────────────────────
records.sort(key=lambda r: r['psnr_rgb'])
picks = [records[0], records[len(records)//2], records[-1]]
labels_pick = ['Worst', 'Median', 'Best']

fig, axes = plt.subplots(3, 5, figsize=(20, 13))
fig.suptitle('RGGB→RGB model — Worst / Median / Best scenes\n'
             'Columns: GT colour | RGGB SPAD | RGGB→RGB (colour) | RGGB→RGB (gray) | Mono SPAD baseline',
             fontsize=10, y=1.00)

col_titles = ['GT colour (sRGB)', 'RGGB SPAD input', 'RGGB→RGB colour', 'RGGB→RGB gray', 'Mono SPAD (DCN d=1)']
for ci, ct in enumerate(col_titles):
    axes[0, ci].set_title(ct, fontsize=9, fontweight='bold')

for ri, (rec, pick_lbl) in enumerate(zip(picks, labels_pick)):
    scene = rec['scene']
    psnr_r = rec['psnr_rgb']
    psnr_v = rec['psnr_v17']

    gt_color    = centre_crop(rec['seq'][CTR],       CS)
    rggb_c      = centre_crop(rec['rggb_ctr'],       CS)
    rgb_color_c = centre_crop(rec['pred_rgb_color'], CS)
    rgb_gray_c  = centre_crop(rec['pred_rgb_gray'],  CS)
    v17_c       = centre_crop(rec['pred_v17_gray'],  CS)

    axes[ri,0].imshow(gt_color)
    axes[ri,1].imshow(rggb_c,                cmap='gray', vmin=0, vmax=1)
    axes[ri,2].imshow(np.clip(rgb_color_c,0,1))
    axes[ri,3].imshow(rgb_gray_c,            cmap='gray', vmin=0, vmax=1)
    axes[ri,4].imshow(v17_c,                 cmap='gray', vmin=0, vmax=1)

    axes[ri,0].set_ylabel(f'{pick_lbl}\n{scene}', fontsize=8, fontweight='bold')

    for ci in range(5):
        axes[ri,ci].axis('off')
        if ci == 2:
            add_psnr(axes[ri,ci], psnr_r)
            add_label(axes[ri,ci], f'PSNRγ={psnr_r:.2f}', color='yellow')
        if ci == 3:
            add_psnr(axes[ri,ci], psnr_r)
        if ci == 4:
            add_psnr(axes[ri,ci], psnr_v)

plt.tight_layout()
summary_path = os.path.join(OUT_DIR, 'summary_worst_median_best.png')
plt.savefig(summary_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\nSummary grid saved: {summary_path}")

# ── difference maps ───────────────────────────────────────────────────────────
# Show error maps for each scene: |pred - gt| in gamma space
for rec in records:
    scene = rec['scene']
    err_rgb  = np.abs(centre_crop(rec['pred_rgb_gray'], CS) - centre_crop(rec['gt_gam'], CS))
    err_rggb = np.abs(centre_crop(rec['pred_rggb_gray'], CS) - centre_crop(rec['gt_gam'], CS))
    err_v17  = np.abs(centre_crop(rec['pred_v17_gray'], CS) - centre_crop(rec['gt_gam'], CS))

    vmax = max(err_rgb.max(), err_rggb.max(), err_v17.max(), 0.2)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle(f'Error maps (|pred−GT|) — {scene}\n'
                 f'RGGB→RGB PSNRγ={rec["psnr_rgb"]:.2f}  '
                 f'RGGB→Mono PSNRγ={rec["psnr_rggb"]:.2f}  '
                 f'MonoDCN PSNRγ={rec["psnr_v17"]:.2f}',
                 fontsize=10)

    titles = ['GT (gamma)', 'RGGB→RGB colour', 'Err: RGGB→RGB', 'Err: RGGB→Mono', 'Err: Mono SPAD']
    imgs   = [
        (centre_crop(rec['gt_gam'], CS),          'gray',    0, 1),
        (np.clip(centre_crop(rec['pred_rgb_color'],CS),0,1),None, 0, 1),
        (err_rgb,  'hot',  0, vmax),
        (err_rggb, 'hot',  0, vmax),
        (err_v17,  'hot',  0, vmax),
    ]
    for ax, (im, cm, vmin, vm), title in zip(axes, imgs, titles):
        kw = dict(cmap=cm) if cm else {}
        im_obj = ax.imshow(im, vmin=vmin, vmax=vm, **kw)
        ax.set_title(title, fontsize=8)
        ax.axis('off')
        if 'Err' in title:
            plt.colorbar(im_obj, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    err_path = os.path.join(OUT_DIR, f'{scene}_errmap.png')
    plt.savefig(err_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

print("\nAll visuals saved to:", OUT_DIR)
print("Files:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")
