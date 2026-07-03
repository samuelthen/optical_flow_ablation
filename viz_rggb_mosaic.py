#!/usr/bin/env python3
"""
Visualize RGGB Bayer mosaic vs demosaiced RGB.

Produces a 4-panel figure:
  [Clean RGB] [RGGB mosaic — grayscale] [RGGB mosaic — false color] [Demosaiced RGB]

Usage:
  python3 viz_rggb_mosaic.py
  python3 viz_rggb_mosaic.py --scene train_00042 --frame 5
"""

import argparse, os, sys
import cv2; cv2.setNumThreads(0)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

GAMMA = 2.2
PPP   = 3.25
BINS  = 7

# ── simulation helpers (mirror of train script) ──────────────────────────────

def _rggb_masks(h, w):
    yy, xx = np.indices((h, w))
    r  = (yy % 2 == 0) & (xx % 2 == 0)
    g1 = (yy % 2 == 0) & (xx % 2 == 1)
    g2 = (yy % 2 == 1) & (xx % 2 == 0)
    b  = (yy % 2 == 1) & (xx % 2 == 1)
    return r, g1, g2, g1 | g2, b


def sim_rggb(frame_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """
    frame_rgb: (H, W, 3) float32 linear [0,1]
    Returns mosaic: (H, W) float32, photon counts / BINS ∈ [0,1]
    """
    H, W, _ = frame_rgb.shape
    scaled = frame_rgb * alpha                           # α·(R, G, B) per pixel
    r_mask, _, _, g_mask, b_mask = _rggb_masks(H, W)

    lam = np.zeros((H, W), dtype=np.float32)
    lam[r_mask] = scaled[:, :, 0][r_mask]               # α·R at R positions
    lam[g_mask] = scaled[:, :, 1][g_mask]               # α·G at G positions
    lam[b_mask] = scaled[:, :, 2][b_mask]               # α·B at B positions

    p = np.clip(1. - np.exp(-lam / BINS), 0., 1.)
    counts = np.random.binomial(BINS, p).astype(np.float32) / BINS
    return counts


def demosaic(mosaic_float: np.ndarray) -> np.ndarray:
    """
    Simple bilinear demosaic via OpenCV.
    mosaic_float: (H, W) float32 ∈ [0,1]
    Returns: (H, W, 3) uint8 RGB
    """
    m8 = (mosaic_float * 255).clip(0, 255).astype(np.uint8)
    # cv2.COLOR_BayerRG2RGB = RGGB pattern (top-left pixel = R)
    rgb = cv2.cvtColor(m8, cv2.COLOR_BayerRG2RGB)
    return rgb


def false_color(mosaic_float: np.ndarray) -> np.ndarray:
    """
    Colorize mosaic: R pixels → red channel, G pixels → green, B → blue.
    Returns (H, W, 3) float32 for display.
    """
    H, W = mosaic_float.shape
    r_mask, _, _, g_mask, b_mask = _rggb_masks(H, W)
    out = np.zeros((H, W, 3), dtype=np.float32)
    v = mosaic_float
    out[:, :, 0][r_mask] = v[r_mask]   # red channel
    out[:, :, 1][g_mask] = v[g_mask]   # green channel
    out[:, :, 2][b_mask] = v[b_mask]   # blue channel
    return out

# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/home/samuel/dataset/i2-2kfps_v1_png/train")
    ap.add_argument("--scene",  default="",   help="scene subdir; default=first")
    ap.add_argument("--frame",  type=int, default=5, help="0-indexed frame number")
    ap.add_argument("--crop",   type=int, default=256, help="0 = full frame")
    ap.add_argument("--out",    default="viz_rggb.png")
    ap.add_argument("--zoom",   type=int, default=32,
                    help="pixel side of zoomed Bayer inset")
    args = ap.parse_args()

    # pick scene
    scenes = sorted(d for d in os.listdir(args.data_root)
                    if os.path.isdir(os.path.join(args.data_root, d)))
    if not scenes:
        sys.exit(f"No scenes found in {args.data_root}")
    scene_dir = os.path.join(args.data_root, args.scene if args.scene else scenes[0])
    pngs = sorted(f for f in os.listdir(scene_dir) if f.lower().endswith(".png"))
    if not pngs:
        sys.exit(f"No PNGs in {scene_dir}")
    idx = min(args.frame, len(pngs) - 1)
    path = os.path.join(scene_dir, pngs[idx])
    print(f"Scene: {os.path.basename(scene_dir)}  frame: {pngs[idx]}")

    # load + linearise
    bgr  = cv2.imread(path, cv2.IMREAD_COLOR)
    frame_srgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    x_lin = np.power(np.clip(frame_srgb, 0., 1.), GAMMA)

    # crop (even origin for correct CFA phase)
    H, W, _ = x_lin.shape
    if args.crop > 0 and H > args.crop and W > args.crop:
        y0 = ((H - args.crop) // 2) & ~1    # round down to even
        x0 = ((W - args.crop) // 2) & ~1
        x_lin      = x_lin     [y0:y0+args.crop, x0:x0+args.crop]
        frame_srgb = frame_srgb[y0:y0+args.crop, x0:x0+args.crop]

    # alpha: mean(α·(R+G+B)) = PPP
    alpha = PPP / max(float(x_lin.sum(-1).mean()), 1e-8)
    print(f"alpha={alpha:.4f}  mean_mono_photons={x_lin.sum(-1).mean()*alpha:.3f}")

    # mean RGGB photons per pixel (for achromatic scenes ≈ PPP/3)
    r_m, _, _, g_m, b_m = _rggb_masks(*x_lin.shape[:2])
    mean_rggb = (  (x_lin[:,:,0][r_m] * alpha).mean() * 0.25
                 + (x_lin[:,:,1][g_m] * alpha).mean() * 0.50
                 + (x_lin[:,:,2][b_m] * alpha).mean() * 0.25)
    print(f"mean RGGB detected photons/pixel={mean_rggb:.3f}  "
          f"(mono would be {x_lin.sum(-1).mean()*alpha:.3f})")

    # simulate
    mosaic    = sim_rggb(x_lin, alpha)
    fc        = false_color(mosaic)
    demosaiced = demosaic(mosaic)

    # display-space clean RGB (gamma-corrected sRGB is already display-space)
    clean_disp = (frame_srgb ** (1/GAMMA)).clip(0, 1)  # approx; already ~sRGB
    clean_disp = frame_srgb                             # sRGB ≈ display

    # ── figure ───────────────────────────────────────────────────────────────
    z = args.zoom           # inset: top-left z×z pixels
    fig, axes = plt.subplots(2, 4, figsize=(18, 10),
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(
        f"RGGB Bayer Mosaic  |  scene={os.path.basename(scene_dir)}  "
        f"frame={pngs[idx]}  crop={x_lin.shape[0]}×{x_lin.shape[1]}\n"
        f"α={alpha:.3f}   mono PPP={x_lin.sum(-1).mean()*alpha:.2f}   "
        f"RGGB detected ≈{mean_rggb:.2f} ph/px",
        fontsize=11)

    panels = [
        (clean_disp,                    "Clean RGB (ground truth)"),
        (mosaic,                        "Mosaic — grayscale"),
        (fc,                            "Mosaic — false color\n(R=red G=green B=blue)"),
        (demosaiced.astype(np.float32)/255., "Demosaiced RGB\n(cv2 bilinear)"),
    ]

    for col, (img, title) in enumerate(panels):
        ax  = axes[0][col]
        axz = axes[1][col]
        cmap = "gray" if img.ndim == 2 else None
        ax.imshow(img, cmap=cmap, interpolation="nearest", vmin=0, vmax=1
                  if img.max() <= 1.01 else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

        # zoomed inset: top-left z×z pixels
        zi = img[:z, :z]
        axz.imshow(zi, cmap=cmap, interpolation="nearest",
                   vmin=0, vmax=1 if img.max() <= 1.01 else None)
        axz.set_title(f"{z}×{z} inset", fontsize=8)
        axz.axis("off")

    # add Bayer grid overlay on false-color inset
    axz_fc = axes[1][2]
    for i in range(z):
        for j in range(z):
            if i % 2 == 0 and j % 2 == 0:     c = 'R'; clr = 'red'
            elif i % 2 == 0 and j % 2 == 1:   c = 'G'; clr = 'lime'
            elif i % 2 == 1 and j % 2 == 0:   c = 'G'; clr = 'lime'
            else:                               c = 'B'; clr = 'blue'
            axz_fc.text(j, i, c, ha='center', va='center',
                        fontsize=max(4, 80//z), color=clr, fontweight='bold')

    legend_patches = [
        mpatches.Patch(color='red',   label='R  (25% of pixels)'),
        mpatches.Patch(color='lime',  label='G1+G2  (50% of pixels)'),
        mpatches.Patch(color='blue',  label='B  (25% of pixels)'),
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=3,
               fontsize=9, framealpha=0.8)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
