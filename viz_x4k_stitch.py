#!/usr/bin/env python3
"""
viz_x4k_stitch.py  —  Visualise K_d1_dcn_h4 stitched predictions on X4K test scenes.

For each of the 15 X4K test scenes (first window):
  - Runs inference on all tiles using K_d1_dcn_h4
  - Stitches predictions into the full 2160×3840 canvas
  - Produces a PNG with:
      Top row  (1/4 scale): SPAD centre frame | Pred (stitched) | GT
      Bottom row: tile grid (n_rows × n_cols), each tile at 1/4 scale,
                  with per-tile PSNR annotated
      Red lines on the full-frame views show stitch boundaries

Outputs saved to runs/viz_x4k_stitch/<scene_key>.png
"""
import argparse, importlib.util, math, os, sys
import cv2; cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm

ROOT     = os.path.dirname(os.path.abspath(__file__))
X4K_ROOT = '/data/X4K1000FPS/test'
OUT_DIR  = os.path.join(ROOT, 'runs/viz_x4k_stitch')
CKPT     = os.path.join(ROOT, 'runs/ablation_v17/K_d1_dcn_h4/best.pth')

p = argparse.ArgumentParser()
p.add_argument('--device',   default='cuda:0')
p.add_argument('--x4k_root', default=X4K_ROOT)
p.add_argument('--x4k_tile', type=int, default=1024)
p.add_argument('--ckpt',     default=CKPT)
p.add_argument('--out_dir',  default=OUT_DIR)
p.add_argument('--scale',    type=float, default=0.25,
               help='Down-scale factor for full-frame panels (default 0.25 = 1/4)')
args = p.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
device = torch.device(args.device)

SEQ = 11; CTR = SEQ // 2; PPP = 3.25; BINS = 7; GAMMA = 2.2

# ── Load training module ──────────────────────────────────────────────────────
def _load_mod(name, rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing train_ablation_v17…")
v17 = _load_mod('v17', 'train_ablation_v17.py')

# ── Load model ────────────────────────────────────────────────────────────────
print(f"Loading K_d1_dcn_h4 from {args.ckpt}…")
ck    = torch.load(args.ckpt, map_location='cpu', weights_only=True)
model = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode='dcn_d1').to(device)
model.load_state_dict(ck['model']); model.eval()
ep = ck.get('epoch', '?'); best = ck.get('best_psnr_gam', float('nan'))
print(f"  ep={ep}  best_psnr_gam={best:.4f}")

# ── Helper: metrics ───────────────────────────────────────────────────────────
def _psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64))**2))
    return 100.0 if mse == 0. else 10. * math.log10(1. / mse)

def _to_01(arr, p99):
    return np.clip(arr / (p99 + 1e-8), 0., 1.)

def _gam(x):
    return np.clip(x, 0., 1.) ** (1. / GAMMA)

# ── Build dataset (mirrors eval_new_runs.py logic exactly) ────────────────────
def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith('.png'))

def build_first_window(root):
    scenes = sorted(d for d, _, fs in os.walk(root)
                    if sum(1 for f in fs if f.lower().endswith('.png')) >= SEQ)
    return [v17.Sample(os.path.relpath(d, root), _pngs(d)[:SEQ]) for d in scenes]

samples = build_first_window(args.x4k_root)
if not samples:
    print(f"ERROR: no scenes found under {args.x4k_root}"); sys.exit(1)
print(f"Found {len(samples)} X4K test scenes.")

# Tile grid geometry (same as X4KTileDataset)
img0   = cv2.imread(samples[0].frame_paths[0], cv2.IMREAD_UNCHANGED)
H, W   = img0.shape[:2]
TS     = args.x4k_tile

def make_grid(H, W, ts):
    n_rows = math.ceil(H / ts); n_cols = math.ceil(W / ts)
    ys = np.round(np.linspace(0, H-ts, n_rows)).astype(int) & ~1
    xs = np.round(np.linspace(0, W-ts, n_cols)).astype(int) & ~1
    return [(f'r{ri}c{ci}', int(y), int(x))
            for ri, y in enumerate(ys) for ci, x in enumerate(xs)], \
           sorted(set(int(y) for y in ys)), sorted(set(int(x) for x in xs))

grid, ys_list, xs_list = make_grid(H, W, TS)
n_rows_t = len(ys_list); n_cols_t = len(xs_list)
n_tiles  = len(grid)

# Stitch boundary maps (same midpoint formula as fixed eval_new_runs.py)
y_bounds = [0] + [(ys_list[i]+TS + ys_list[i+1])//2
                  for i in range(len(ys_list)-1)] + [H]
x_bounds = [0] + [(xs_list[i]+TS + xs_list[i+1])//2
                  for i in range(len(xs_list)-1)] + [W]

smap = []
for ri, y0 in enumerate(ys_list):
    for ci, x0 in enumerate(xs_list):
        cy0, cy1 = y_bounds[ri], y_bounds[ri+1]
        cx0, cx1 = x_bounds[ci], x_bounds[ci+1]
        smap.append((cy0, cy1, cx0, cx1, cy0-y0, cy1-y0, cx0-x0, cx1-x0))

print(f"Grid: {n_rows_t}×{n_cols_t} tiles  ({H}×{W} @ {TS}px tiles)")
print(f"y_bounds: {y_bounds}")
print(f"x_bounds: {x_bounds}")

# ── Inference helper ──────────────────────────────────────────────────────────
def infer_tile(spad_np):
    """spad_np: (T,H,W) float32. Returns (pred_01, pred_gam) numpy (H,W)."""
    x = torch.from_numpy(spad_np[np.newaxis]).float().to(device)  # (1,T,H,W)
    with torch.no_grad(), autocast('cuda', enabled=False):
        pred_raw, _ = model(x)   # (1,1,H,W) — photon output
    return pred_raw[0, 0].cpu().numpy()   # raw α·S map

# ── Draw boundary lines on an RGB image (in-place) ───────────────────────────
def draw_boundaries(img_rgb, y_bounds, x_bounds, color=(220, 30, 30), thickness=2):
    """img_rgb: (H,W,3) uint8. Draws horizontal/vertical boundary lines."""
    H_img, W_img = img_rgb.shape[:2]
    for y in y_bounds[1:-1]:
        y_s = int(round(y * H_img / H))
        cv2.line(img_rgb, (0, y_s), (W_img-1, y_s), color, thickness)
    for x in x_bounds[1:-1]:
        x_s = int(round(x * W_img / W))
        cv2.line(img_rgb, (x_s, 0), (x_s, H_img-1), color, thickness)

# ── Per-tile PSNR helper ──────────────────────────────────────────────────────
def tile_psnr_gam(pg_c, gt_gam_c, ri, ci):
    cy0, cy1 = y_bounds[ri], y_bounds[ri+1]
    cx0, cx1 = x_bounds[ci], x_bounds[ci+1]
    return _psnr(pg_c[cy0:cy1, cx0:cx1], gt_gam_c[cy0:cy1, cx0:cx1])

# ── Float [0,1] → uint8 ───────────────────────────────────────────────────────
def to_u8(arr):
    return (np.clip(arr, 0., 1.) * 255).astype(np.uint8)

# ── Resize helper (nearest for SPAD, linear for images) ──────────────────────
def resize(img, scale, interp=cv2.INTER_LINEAR):
    h = max(1, int(round(img.shape[0] * scale)))
    w = max(1, int(round(img.shape[1] * scale)))
    return cv2.resize(img, (w, h), interpolation=interp)

# ── Put text on image ─────────────────────────────────────────────────────────
def put_label(img, text, pos=(8, 24), scale=0.7, color=(255,255,80), thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color,   thick)

# ── Main loop ─────────────────────────────────────────────────────────────────
for samp in tqdm(samples, desc='Scenes'):
    scene_key = samp.scene_key

    # --- Load frames & compute scene stats (once per scene) ---
    frames = []
    for path in samp.frame_paths[:SEQ]:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.)
    seq = np.stack(frames, 0)   # (T,H,W,3)
    x_lin, alpha, pct99 = v17._scene_stats(seq, PPP, CTR)

    # --- Preallocate full-frame canvases ---
    pg_gam_c  = np.zeros((H, W), np.float32)   # stitched prediction (gamma)
    pg_lin_c  = np.zeros((H, W), np.float32)   # stitched prediction (linear)
    gt_gam_c  = np.zeros((H, W), np.float32)
    gt_lin_c  = np.zeros((H, W), np.float32)
    spad_c    = np.zeros((H, W), np.float32)   # centre SPAD frame

    # Per-tile raw pred (full tile size), for the tile-grid panel
    tile_preds_gam = {}   # tile_name -> (TS,TS) float32

    for ti, (tile_name, y0, x0) in enumerate(grid):
        cy0, cy1, cx0, cx1, ty0, ty1, tx0, tx1 = smap[ti]
        xl_p  = x_lin[:, y0:y0+TS, x0:x0+TS, :]
        rgb_p = seq  [:, y0:y0+TS, x0:x0+TS, :]

        sim  = v17._sim_on_patch(xl_p, alpha, BINS, CTR, pct99)
        spad = sim['spad_mono_seq']   # (T,ts,ts)
        tgt  = sim['target_s']        # (ts,ts)

        # Inference
        pred_raw = infer_tile(spad)   # (ts,ts) — raw α·S
        pred_01  = _to_01(pred_raw, pct99)
        pred_gam = _gam(pred_01)

        gt_01  = _to_01(tgt, pct99)
        gt_gam = _gam(gt_01)

        # Stitch into canvas (use only the non-overlap region)
        pl_c_val = pred_01[ty0:ty1, tx0:tx1]
        pg_val   = pred_gam[ty0:ty1, tx0:tx1]
        g01_val  = gt_01[ty0:ty1, tx0:tx1]
        gg_val   = gt_gam[ty0:ty1, tx0:tx1]
        sp_val   = spad[CTR, ty0:ty1, tx0:tx1]

        pg_lin_c[cy0:cy1, cx0:cx1] = pl_c_val
        pg_gam_c[cy0:cy1, cx0:cx1] = pg_val
        gt_lin_c[cy0:cy1, cx0:cx1] = g01_val
        gt_gam_c[cy0:cy1, cx0:cx1] = gg_val
        spad_c  [cy0:cy1, cx0:cx1] = sp_val

        tile_preds_gam[tile_name] = pred_gam   # full tile including overlap

    # --- Full-frame metrics ---
    mse_lin = float(np.mean((pg_lin_c - gt_lin_c)**2))
    mse_gam = float(np.mean((pg_gam_c - gt_gam_c)**2))
    psnr_l  = 10 * np.log10(1. / (mse_lin + 1e-10))
    psnr_g  = 10 * np.log10(1. / (mse_gam + 1e-10))
    try:
        from skimage.metrics import structural_similarity
        ssim_g = float(structural_similarity(pg_gam_c, gt_gam_c, data_range=1.0))
    except Exception:
        ssim_g = float('nan')

    # --- Scale factor for display ---
    sc = args.scale

    # ── Top row: SPAD | Pred | GT ────────────────────────────────────────────
    def make_full_panel(arr_01, label, draw_bounds=True):
        """arr_01: (H,W) float [0,1] — returns resized RGB uint8 with overlays."""
        rgb = np.stack([to_u8(arr_01)]*3, axis=-1)   # grey→RGB
        if draw_bounds:
            draw_boundaries(rgb, y_bounds, x_bounds)
        rgb_s = resize(rgb, sc)
        put_label(rgb_s, label)
        return rgb_s

    panel_spad = make_full_panel(spad_c,   'SPAD (centre)', draw_bounds=False)
    panel_pred = make_full_panel(pg_gam_c,
                                 f'Pred  PSNRgam={psnr_g:.2f}  PSNRlin={psnr_l:.2f}  SSIMgam={ssim_g:.3f}',
                                 draw_bounds=True)
    panel_gt   = make_full_panel(gt_gam_c, 'GT', draw_bounds=True)

    # Pad panels to equal height (they should already match; just in case)
    max_h = max(p.shape[0] for p in [panel_spad, panel_pred, panel_gt])
    def pad_h(p, h):
        if p.shape[0] < h:
            pad = np.zeros((h - p.shape[0], p.shape[1], 3), dtype=np.uint8)
            return np.concatenate([p, pad], axis=0)
        return p

    top_row = np.concatenate([pad_h(x, max_h)
                               for x in [panel_spad, panel_pred, panel_gt]], axis=1)

    # ── Bottom row: tile grid ────────────────────────────────────────────────
    # Each tile shown at sc scale with per-tile PSNRgam overlay
    tile_panel_w = int(round(TS * sc))
    tile_panel_h = int(round(TS * sc))

    tile_cells = []
    for ri, y0 in enumerate(ys_list):
        row_cells = []
        for ci, x0 in enumerate(xs_list):
            tile_name = f'r{ri}c{ci}'
            tpg  = tile_preds_gam[tile_name]   # (TS,TS)
            tgt_tile = gt_gam_c[y0:y0+TS, x0:x0+TS]

            tp_psnr = _psnr(tpg, tgt_tile)

            cell = to_u8(tpg)
            cell_rgb = np.stack([cell]*3, axis=-1)
            cell_s   = resize(cell_rgb, sc)
            put_label(cell_s, f'{tile_name}  {tp_psnr:.2f}dB',
                      pos=(4, 18), scale=0.5, color=(255,255,80), thick=1)
            row_cells.append(cell_s)
        tile_cells.append(row_cells)

    # Assemble tile grid
    row_strips = []
    for row_cells in tile_cells:
        # Pad cells to same height
        max_ch = max(c.shape[0] for c in row_cells)
        row_cells_p = [pad_h(c, max_ch) for c in row_cells]
        row_strips.append(np.concatenate(row_cells_p, axis=1))

    # Pad row strips to same width
    max_rw = max(r.shape[1] for r in row_strips)
    def pad_w(r, w):
        if r.shape[1] < w:
            pad = np.zeros((r.shape[0], w - r.shape[1], 3), dtype=np.uint8)
            return np.concatenate([r, pad], axis=1)
        return r
    bot_row = np.concatenate([pad_w(r, max_rw) for r in row_strips], axis=0)

    # ── Combine top and bottom rows ──────────────────────────────────────────
    # Make both the same width
    full_w = max(top_row.shape[1], bot_row.shape[1])

    def pad_w_right(img, w):
        if img.shape[1] < w:
            pad = np.zeros((img.shape[0], w - img.shape[1], 3), dtype=np.uint8)
            return np.concatenate([img, pad], axis=1)
        return img

    top_row = pad_w_right(top_row, full_w)
    bot_row = pad_w_right(bot_row, full_w)

    # Add a separator line
    sep = np.zeros((4, full_w, 3), dtype=np.uint8)
    sep[:, :, :] = 60

    canvas = np.concatenate([top_row, sep, bot_row], axis=0)

    # Add scene title bar at top
    title_h = 36
    title_bar = np.zeros((title_h, full_w, 3), dtype=np.uint8)
    scene_label = (f"Scene: {scene_key}   |   "
                   f"PSNRgam={psnr_g:.3f} dB   PSNRlin={psnr_l:.3f} dB   SSIMgam={ssim_g:.4f}   "
                   f"alpha={alpha:.4f}   pct99={pct99:.4f}")
    cv2.putText(title_bar, scene_label, (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    canvas = np.concatenate([title_bar, canvas], axis=0)

    # Save
    out_path = os.path.join(args.out_dir,
                            scene_key.replace('/', '_').replace(os.sep, '_') + '.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print(f"  [{scene_key}]  PSNRgam={psnr_g:.3f}  PSNRlin={psnr_l:.3f}  "
          f"SSIM={ssim_g:.4f}  -> {out_path}")

print(f"\nDone. Visualisations saved to {args.out_dir}/")
