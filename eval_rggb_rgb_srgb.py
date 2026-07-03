#!/usr/bin/env python3
"""
Proper sRGB evaluation for K_d1_rggb_rgb (RGGB→RGB colour model).

Unlike the existing eval_new_runs.py which sums α*(R+G+B) and normalises by
per-scene luma pct99, this script evaluates the model the publishable way:

  Pred sRGB = (model_output / alpha).clamp(0,1) ^ (1/2.2)
  GT  sRGB  = original gamma-encoded centre frame  (seq[HALF_WIN])

PSNR  : MSE over all 3 sRGB channels, standard 10·log10(1/MSE)
SSIM  : skimage multichannel (channel_axis=2), data_range=1.0
LPIPS : alexnet, 3-channel input

Usage:
    python eval_rggb_rgb_srgb.py [--device cuda:0] [--eval_crop 256]
                                   [--sliding_window] [--out_csv results.csv]
"""

import argparse, csv, math, os, sys, types

import cv2
cv2.setNumThreads(0)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import lpips as lpips_lib
    LPIPS_OK = True
except ImportError:
    LPIPS_OK = False

# ── load v18 module ──────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))

def _load_mod(name, fname):
    import importlib.util
    path = os.path.join(ROOT, fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

v18 = _load_mod('v18', 'train_ablation_v18_ rggbtorgb.py')

# ── constants ────────────────────────────────────────────────────────────────
CKPT_PATH = os.path.join(ROOT, 'runs/ablation_v18/K_d1_rggb_rgb/best.pth')
TEST_ROOT  = '/home/samuel/dataset/i2-2kfps_v1_png/test'
GAMMA      = 2.2
HALF_WIN   = v18.SEQ_LEN // 2
BINS       = v18.BINS


# ── metric helpers ────────────────────────────────────────────────────────────

def psnr_srgb(pred_hwc, gt_hwc):
    """PSNR on 3-channel sRGB [0,1] float32 HWC arrays."""
    mse = float(np.mean((pred_hwc.astype(np.float64) - gt_hwc.astype(np.float64)) ** 2))
    return 100.0 if mse == 0 else 10.0 * math.log10(1.0 / mse)


def ssim_srgb(pred_hwc, gt_hwc):
    """Multichannel SSIM on sRGB HWC [0,1]."""
    from skimage.metrics import structural_similarity
    return float(structural_similarity(pred_hwc, gt_hwc,
                                       data_range=1.0, channel_axis=2))


# ── RGGB SPAD simulation (identical to eval_new_runs.py sim_rggb) ────────────

def _sim_rggb(rgb_BTHW3, alpha_val):
    """rgb_BTHW3: numpy (B,T,H,W,3) sRGB [0,1]. Returns (T,H,W) float32."""
    x_lin = rgb_BTHW3[0].astype(np.float64) ** GAMMA   # (T,H,W,3)
    T, H, W, _ = x_lin.shape
    r_m, _, _, g_m, b_m = v18._rggb_masks(H, W)
    frames = []
    for t in range(T):
        lam = np.zeros((H, W), np.float64)
        lam[r_m] = x_lin[t, :, :, 0][r_m] * alpha_val
        lam[g_m] = x_lin[t, :, :, 1][g_m] * alpha_val
        lam[b_m] = x_lin[t, :, :, 2][b_m] * alpha_val
        p = np.clip(1. - np.exp(-lam / BINS), 0., 1.)
        frames.append(np.random.binomial(BINS, p).astype(np.float32) / BINS)
    return np.stack(frames, 0)   # (T,H,W)


# ── model loading ────────────────────────────────────────────────────────────

def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    saved = ck.get('args', {})
    mode        = saved.get('mode', 'dcn_d1')
    target_mode = saved.get('target_mode', 'rgb')
    out_ch      = 1 if target_mode == 'luma' else 3
    model = v18.QuantaMonoNet(T=v18.SEQ_LEN, bc=32, nb=2, nfpm=2,
                              mode=mode, out_ch=out_ch, target_mode=target_mode)
    model.load_state_dict(ck['model'])
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    ep   = ck.get('epoch', '?')
    best = ck.get('best_psnr_gam', float('nan'))
    print(f"  Loaded {ckpt_path}  [mode={mode}  target={target_mode}  out_ch={out_ch}]")
    print(f"  epoch={ep}  best_psnr_gam(old)={best:.4f}  params={n_params:.3f}M")
    return model, out_ch


# ── visualization ─────────────────────────────────────────────────────────────

def _demosaic_rggb(spad_hw):
    """
    Quick bilinear demosaic of RGGB Bayer SPAD frame → (H, W, 3) sRGB-like.
    Values stay in [0, 1]; colours are approximate (no white-balance).
    """
    H, W = spad_hw.shape
    r  = np.zeros((H, W), np.float32)
    g  = np.zeros((H, W), np.float32)
    b  = np.zeros((H, W), np.float32)
    # RGGB pattern: R@(even,even), G@(even,odd)+(odd,even), B@(odd,odd)
    r [0::2, 0::2] = spad_hw[0::2, 0::2]
    g [0::2, 1::2] = spad_hw[0::2, 1::2]
    g [1::2, 0::2] = spad_hw[1::2, 0::2]
    b [1::2, 1::2] = spad_hw[1::2, 1::2]
    # bilinear interpolation via cv2
    r = cv2.resize(r, (W, H), interpolation=cv2.INTER_LINEAR)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(b, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.stack([r, g, b], axis=2).clip(0, 1)


def save_vis(vis_dir, scene, rggb_centre, pred_hwc, gt_hwc, metrics):
    """
    Save a 4-panel figure per scene:
      RGGB SPAD (demosaiced) | Predicted sRGB | GT sRGB | Error ×5
    """
    os.makedirs(vis_dir, exist_ok=True)

    spad_rgb = _demosaic_rggb(rggb_centre)                      # (H,W,3)
    err      = np.abs(pred_hwc - gt_hwc).clip(0, 1) * 5        # amplify ×5
    err_rgb  = np.stack([err[..., 0], err[..., 1], err[..., 2]], axis=2)

    p  = metrics['psnr_srgb']
    s  = metrics['ssim_srgb']
    lp = metrics['lpips_srgb']

    fig = plt.figure(figsize=(20, 5.5))
    fig.suptitle(
        f"{scene}  |  PSNR {p:.2f} dB    SSIM {s:.4f}    LPIPS {lp:.4f}",
        fontsize=11, y=0.98)

    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.03)
    panels = [
        (spad_rgb, 'RGGB SPAD (demosaiced)'),
        (pred_hwc, 'Predicted sRGB'),
        (gt_hwc,   'GT sRGB'),
        (err_rgb,  'Error ×5'),
    ]
    for ax, (img, title) in zip([fig.add_subplot(g) for g in gs], panels):
        ax.imshow(img.clip(0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis('off')

    safe = scene.replace('/', '_').replace('\\', '_')
    out  = os.path.join(vis_dir, f"{safe}.png")
    fig.savefig(out, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ── eval loop ─────────────────────────────────────────────────────────────────

def _build_sliding_step1(test_root, seq_len):
    """Step-1 overlapping windows — matches eval_new_runs.py build_sliding_window."""
    dirs = v18._scenes(test_root, seq_len)
    out = []
    for d in dirs:
        pngs = v18._pngs(d)
        key = os.path.relpath(d, test_root)
        for i in range(len(pngs) - seq_len + 1):
            out.append(v18.Sample(key, pngs[i:i + seq_len]))
    return out


@torch.no_grad()
def evaluate(model, test_root, device, eval_crop, sliding, lpips_fn, out_ch=3,
             vis_dir=None):
    if sliding:
        samples = _build_sliding_step1(test_root, v18.SEQ_LEN)
    else:
        # one sample per scene — first SEQ_LEN frames
        dirs = v18._scenes(test_root, v18.SEQ_LEN)
        samples = [v18.Sample(os.path.relpath(d, test_root), v18._pngs(d)[:v18.SEQ_LEN])
                   for d in dirs]

    # Standard mono dataset — we extract clean_rgb and alpha from it
    # and re-simulate RGGB separately so we control the simulation exactly.
    ds = v18.QuantaMonoDataset(
        samples, ppp=v18.PPP, bins=BINS,
        augment=False, crop=256, eval_crop=eval_crop,
        seed=42, random_pick=False, sps=1,
        sensor_mode='mono',      # load clean_rgb_seq; RGGB sim done below
        target_mode='rgb')
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        num_workers=4, pin_memory=True,
                        worker_init_fn=v18._worker_init)

    rows = []
    acc_psnr, acc_ssim, acc_lpips = [], [], []

    for batch in tqdm(loader, desc='eval rggb_rgb sRGB'):
        # Clean RGB sequence: (1, T, 3, H, W) sRGB [0,1]
        rgb_np      = batch['clean_rgb_seq'][0].cpu().numpy()   # (T, 3, H, W)
        scene       = batch.get('scene', [''])[0]

        # Recover alpha: target_rgb_s = alpha * x_lin_ctr (element-wise)
        # => alpha = sum(target_rgb_s) / sum(x_lin_ctr), exact
        gt_chw_lin  = rgb_np[HALF_WIN] ** GAMMA                 # (3,H,W) linear [0,1]
        target_rgb  = batch['target_rgb_s'][0].cpu().numpy()    # (3,H,W) α*(R,G,B)
        alpha       = float(target_rgb.sum() / max(gt_chw_lin.sum(), 1e-8))

        # Simulate RGGB SPAD from the (possibly cropped) clean RGB
        rgb_BTHW3 = rgb_np.transpose(0, 2, 3, 1)[np.newaxis]  # (1,T,H,W,3)
        rggb      = _sim_rggb(rgb_BTHW3, alpha)               # (T,H,W)
        inp       = torch.from_numpy(rggb[np.newaxis]).to(device)  # (1,T,H,W)

        # Forward
        pred_raw, _ = model(inp.float())                     # (1,C,H,W)

        if out_ch == 1:
            # Luma model: pred = α*(R+G+B); normalise to mean-channel [0,1]
            pred_luma_lin = (pred_raw[0, 0].float().cpu() / alpha / 3.0).clamp(0, 1)
            gt_luma_lin   = gt_chw_lin.sum(0) / 3.0                     # (H,W)
            pred_srgb_hw  = pred_luma_lin.numpy() ** (1.0 / GAMMA)
            gt_srgb_hw    = gt_luma_lin.astype(np.float32) ** (1.0 / GAMMA)
            pred_hwc = np.stack([pred_srgb_hw] * 3, axis=-1)            # (H,W,3)
            gt_hwc   = np.stack([gt_srgb_hw]   * 3, axis=-1)
        else:
            # RGB model: pred = α*(R,G,B)
            pred_lin      = (pred_raw[0].float().cpu() / alpha).clamp(0, 1)
            pred_srgb_chw = pred_lin ** (1.0 / GAMMA)                   # (3,H,W) sRGB
            pred_hwc      = pred_srgb_chw.permute(1, 2, 0).numpy()      # (H,W,3) sRGB
            gt_hwc        = rgb_np[HALF_WIN].transpose(1, 2, 0)         # (H,W,3) sRGB orig

        p = psnr_srgb(pred_hwc, gt_hwc)
        s = ssim_srgb(pred_hwc, gt_hwc)

        lpips_val = float('nan')
        if lpips_fn is not None and out_ch == 3:
            # LPIPS on RGB only; expects (B,3,H,W) in [-1,1]
            p_lp = pred_srgb_chw.unsqueeze(0) * 2 - 1
            g_lp = torch.from_numpy(rgb_np[HALF_WIN]).unsqueeze(0) * 2 - 1
            with torch.no_grad():
                lpips_val = lpips_fn(p_lp.to(device),
                                     g_lp.to(device)).item()

        m = {'psnr_srgb': p, 'ssim_srgb': s, 'lpips_srgb': lpips_val}
        acc_psnr.append(p); acc_ssim.append(s); acc_lpips.append(lpips_val)
        rows.append({'scene': scene, **m})

        if vis_dir is not None:
            rggb_centre = rggb[HALF_WIN]          # (H,W) centre SPAD frame
            save_vis(vis_dir, scene, rggb_centre, pred_hwc, gt_hwc, m)

    lpips_vals = [v for v in acc_lpips if not math.isnan(v)]
    means = {
        'psnr_srgb':  float(np.mean(acc_psnr)),
        'ssim_srgb':  float(np.mean(acc_ssim)),
        'lpips_srgb': float(np.mean(lpips_vals)) if lpips_vals else float('nan'),
    }
    return rows, means


# ── reporting ─────────────────────────────────────────────────────────────────

def print_table(rows, means):
    print(f"\n{'='*72}")
    print(f"  K_d1_rggb_rgb  —  sRGB evaluation  |  n={len(rows)}")
    print(f"  {'Scene':<44}  {'PSNR':>8}  {'SSIM':>8}  {'LPIPS':>8}")
    print(f"  {'-'*68}")
    for r in rows:
        print(f"  {r['scene']:<44}  {r['psnr_srgb']:>8.3f}"
              f"  {r['ssim_srgb']:>8.4f}  {r['lpips_srgb']:>8.4f}")
    print(f"  {'─'*68}")
    print(f"  {'MEAN':<44}  {means['psnr_srgb']:>8.3f}"
          f"  {means['ssim_srgb']:>8.4f}  {means['lpips_srgb']:>8.4f}")
    print(f"{'='*72}\n")


def save_csv(rows, means, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['scene', 'psnr_srgb', 'ssim_srgb', 'lpips_srgb'])
        w.writeheader()
        for r in rows:
            w.writerow({'scene': r['scene'],
                        'psnr_srgb':  f"{r['psnr_srgb']:.4f}",
                        'ssim_srgb':  f"{r['ssim_srgb']:.4f}",
                        'lpips_srgb': f"{r['lpips_srgb']:.4f}"})
        w.writerow({'scene': 'MEAN',
                    'psnr_srgb':  f"{means['psnr_srgb']:.4f}",
                    'ssim_srgb':  f"{means['ssim_srgb']:.4f}",
                    'lpips_srgb': f"{means['lpips_srgb']:.4f}"})
    print(f"  Saved → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

# ── X4K tiled evaluation ──────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_x4k(model, x4k_root, device, tile_sz, sliding, lpips_fn, out_ch=3):
    """Tiled sRGB evaluation for X4K 2160×4096 scenes.

    Protocol mirrors the existing X4K eval in eval_new_runs.py:
      - tile at tile_sz×tile_sz with even-snapped origins
      - midpoint-boundary stitching
      - per-window alpha (computed on window's T frames)
      - sRGB PSNR/SSIM over the full stitched frame
      - LPIPS on a 1024×1024 centre crop (full 4K → OOM for AlexNet)

    When sliding=True, uses step-1 overlapping windows (matching mono protocol).
    Frames per scene are loaded once and reused across all windows.
    """
    import math as _math

    scene_dirs = sorted(
        os.path.join(x4k_root, s)
        for s in os.listdir(x4k_root)
        if os.path.isdir(os.path.join(x4k_root, s))
    )

    SEQ_LEN = v18.SEQ_LEN

    # Pre-count windows for tqdm total
    scene_pngs = {}
    for d in scene_dirs:
        scene_pngs[d] = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.endswith('.png'))
    total = sum(
        (len(ps) - SEQ_LEN + 1) if sliding else 1
        for ps in scene_pngs.values()
    )

    rows = []
    acc_psnr, acc_ssim, acc_lpips = [], [], []

    with tqdm(total=total, desc='eval x4k rggb_rgb sRGB') as pbar:
        for d in scene_dirs:
            pngs = scene_pngs[d]
            key  = os.path.basename(d)

            # Load all frames for this scene once — reused across all windows
            all_frames = []
            for p in pngs:
                img = cv2.imread(p, cv2.IMREAD_COLOR)
                all_frames.append(
                    cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.)
            all_frames_np = np.stack(all_frames, 0)   # (N, H, W, 3)
            del all_frames

            starts = range(len(pngs) - SEQ_LEN + 1) if sliding else [0]

            for win_i in starts:
                seq = all_frames_np[win_i:win_i + SEQ_LEN]   # view: (T, H, W, 3)
                T, H, W, _ = seq.shape

                # Per-window alpha (consistent with i2-2kfps protocol)
                x_lin_win = seq.astype(np.float64) ** GAMMA
                alpha = float(v18.PPP / max(float(x_lin_win.sum(-1).mean()), 1e-8))
                del x_lin_win

                # Tile grid — origins snapped to even so CFA phase is R at top-left
                n_rows = _math.ceil(H / tile_sz)
                n_cols = _math.ceil(W / tile_sz)
                ys = (np.round(np.linspace(0, H - tile_sz, n_rows)).astype(int) & ~1).tolist()
                xs = (np.round(np.linspace(0, W - tile_sz, n_cols)).astype(int) & ~1).tolist()
                y_bounds = ([0]
                            + [(ys[k] + tile_sz + ys[k+1]) // 2 for k in range(len(ys) - 1)]
                            + [H])
                x_bounds = ([0]
                            + [(xs[k] + tile_sz + xs[k+1]) // 2 for k in range(len(xs) - 1)]
                            + [W])

                pred_canvas = np.zeros((3, H, W), np.float32)
                scale = 3.0 if out_ch == 1 else 1.0

                for ri, y0 in enumerate(ys):
                    for ci, x0 in enumerate(xs):
                        rgb_tile = seq[:, y0:y0+tile_sz, x0:x0+tile_sz, :]
                        rggb = _sim_rggb(rgb_tile[np.newaxis], alpha)

                        inp = torch.from_numpy(rggb[np.newaxis]).to(device)
                        pred_raw, _ = model(inp.float())

                        pred_lin  = (pred_raw[0].float().cpu() / alpha / scale).clamp(0, 1).numpy()
                        pred_srgb = pred_lin ** (1.0 / GAMMA)   # (1,t,t) or (3,t,t)
                        if out_ch == 1:
                            pred_srgb = np.concatenate([pred_srgb] * 3, axis=0)

                        cy0, cy1 = y_bounds[ri], y_bounds[ri + 1]
                        cx0, cx1 = x_bounds[ci], x_bounds[ci + 1]
                        ty0, ty1 = cy0 - y0, cy1 - y0
                        tx0, tx1 = cx0 - x0, cx1 - x0
                        pred_canvas[:, cy0:cy1, cx0:cx1] = pred_srgb[:, ty0:ty1, tx0:tx1]

                if out_ch == 1:
                    gt_lin_sum  = (seq[HALF_WIN].astype(np.float64) ** GAMMA).sum(-1) / 3.0
                    gt_luma_srgb = gt_lin_sum.astype(np.float32) ** (1.0 / GAMMA)  # (H,W)
                    gt_canvas = np.stack([gt_luma_srgb] * 3, 0)   # (3,H,W)
                else:
                    gt_canvas = seq[HALF_WIN].transpose(2, 0, 1)   # (3,H,W) sRGB

                pred_hwc  = pred_canvas.transpose(1, 2, 0)
                gt_hwc    = gt_canvas.transpose(1, 2, 0)

                p = psnr_srgb(pred_hwc, gt_hwc)
                s = ssim_srgb(pred_hwc, gt_hwc)

                lpips_val = float('nan')
                if lpips_fn is not None:
                    cy = (H - 1024) // 2; cx_lp = (W - 1024) // 2
                    p_lp = torch.from_numpy(
                        pred_canvas[:, cy:cy+1024, cx_lp:cx_lp+1024]).unsqueeze(0) * 2 - 1
                    g_lp = torch.from_numpy(
                        gt_canvas  [:, cy:cy+1024, cx_lp:cx_lp+1024]).unsqueeze(0) * 2 - 1
                    with torch.no_grad():
                        lpips_val = lpips_fn(p_lp.to(device), g_lp.to(device)).item()

                m = {'psnr_srgb': p, 'ssim_srgb': s, 'lpips_srgb': lpips_val}
                acc_psnr.append(p); acc_ssim.append(s); acc_lpips.append(lpips_val)
                rows.append({'scene': key, **m})
                pbar.update(1)

            del all_frames_np

    lpips_vals = [v for v in acc_lpips if not math.isnan(v)]
    means = {
        'psnr_srgb':  float(np.mean(acc_psnr)),
        'ssim_srgb':  float(np.mean(acc_ssim)),
        'lpips_srgb': float(np.mean(lpips_vals)) if lpips_vals else float('nan'),
    }
    return rows, means


# ── argument parsing / main ───────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--ckpt',       default=CKPT_PATH)
    p.add_argument('--test_root',  default=TEST_ROOT)
    p.add_argument('--x4k_root',   default='/data/X4K1000FPS/test',
                   help='X4K test root (omit to skip X4K eval)')
    p.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--eval_crop',  type=int, default=256,
                   help='Centre-crop for i2-2kfps eval (0 = full resolution)')
    p.add_argument('--tile_size',  type=int, default=1024,
                   help='Tile size for X4K tiled evaluation')
    p.add_argument('--sliding_window', action='store_true',
                   help='Step-1 overlapping windows (matches eval_new_runs.py protocol)')
    p.add_argument('--no_i2',      action='store_true',
                   help='Skip i2-2kfps evaluation')
    p.add_argument('--no_x4k',     action='store_true',
                   help='Skip X4K evaluation')
    p.add_argument('--out_csv',    default='',
                   help='Output CSV for i2-2kfps (default: <ckpt_dir>/eval_srgb.csv)')
    p.add_argument('--x4k_csv',    default='',
                   help='Output CSV for X4K (default: <ckpt_dir>/eval_srgb_x4k.csv)')
    p.add_argument('--no_lpips',   action='store_true')
    p.add_argument('--vis_dir',    default='',
                   help='Save per-scene visualizations (i2-2kfps only)')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)
    model, out_ch = load_model(args.ckpt, device)

    lpips_fn = None
    if LPIPS_OK and not args.no_lpips:
        lpips_fn = lpips_lib.LPIPS(net='alex').to(device).eval()

    ckpt_dir = os.path.dirname(args.ckpt)

    if not args.no_i2:
        rows, means = evaluate(model, args.test_root, device,
                               args.eval_crop, args.sliding_window, lpips_fn,
                               out_ch=out_ch, vis_dir=args.vis_dir or None)
        print_table(rows, means)
        out_csv = args.out_csv or os.path.join(ckpt_dir, 'eval_srgb.csv')
        save_csv(rows, means, out_csv)

    if not args.no_x4k and os.path.isdir(args.x4k_root):
        rows_x, means_x = evaluate_x4k(model, args.x4k_root, device,
                                        args.tile_size, args.sliding_window,
                                        lpips_fn, out_ch=out_ch)
        print_table(rows_x, means_x)
        x4k_csv = args.x4k_csv or os.path.join(ckpt_dir, 'eval_srgb_x4k.csv')
        save_csv(rows_x, means_x, x4k_csv)
    elif not args.no_x4k:
        print(f"  [skip X4K] {args.x4k_root} not found")


if __name__ == '__main__':
    main()
