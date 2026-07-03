#!/usr/bin/env python3
"""
eval_v17.py  —  Test-set evaluation for completed v17 ablation runs

Metrics : PSNR_lin, PSNR_γ, SSIM_γ, LPIPS_γ
Viz     : per-sample panel with predictions (row 1) and
          HSV offset/flow maps for C_oracle + K_d0-K_d3 (row 2)
          (viz skipped for X4K — images too large for panels)
Modes   : --sliding_window  stride-1 (default: first window per scene)
Datasets: i2-2kfps (512×1024) + X4K1000FPS (2160×4096), reported separately
"""

import argparse, csv, importlib.util, math, os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm

ROOT      = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
X4K_ROOT  = '/data/X4K1000FPS/test'
V17_DIR   = os.path.join(ROOT, 'runs/ablation_v17')

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--device',         default='cuda:0')
p.add_argument('--eval_batches',   type=int, default=0)
p.add_argument('--workers',        type=int, default=4)
p.add_argument('--sliding_window', action='store_true',
               help='Stride-1 sliding window (default: first window per scene)')
p.add_argument('--no_viz',         action='store_true',
               help='Skip per-sample visualization panels for i2 dataset')
p.add_argument('--test_root',      default=TEST_ROOT)
p.add_argument('--x4k_root',       default=X4K_ROOT)
p.add_argument('--x4k_device',     default='cuda:2',
               help='GPU for X4K eval (4K frames OOM on a busy GPU)')
p.add_argument('--x4k_tile_size',  type=int, default=1024,
               help='Spatial tile size for X4K (4 corner tiles per scene)')
p.add_argument('--no_x4k',         action='store_true',
               help='Skip X4K evaluation')
p.add_argument('--no_i22kfps',     action='store_true',
               help='Skip i2-2kfps evaluation')
p.add_argument('--sim',            default='v17',
               choices=['v17', 'quiver_full'],
               help='Simulation pipeline: v17 (default) or quiver_full (QE+dark+read)')
args = p.parse_args()

device  = torch.device(args.device)
tag     = 'sliding' if args.sliding_window else 'first_window'
sim_tag = '' if args.sim == 'v17' else f'_{args.sim}'
OUT_DIR = os.path.join(ROOT, 'runs', f'test_results_v17_{tag}{sim_tag}')
VIZ_DIR = os.path.join(OUT_DIR, 'viz')
os.makedirs(OUT_DIR, exist_ok=True)
if not args.no_viz:
    os.makedirs(VIZ_DIR, exist_ok=True)

# ── Load v17 ─────────────────────────────────────────────────────────────────
def _load_mod(name, rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing train_ablation_v17…")
v17 = _load_mod('v17', 'train_ablation_v17.py')
SEQ = v17.SEQ_LEN; CTR = SEQ // 2; PPP = v17.PPP
PREFER_T = CTR - 1   # immediate left neighbour used for all offset viz
print("  done.")

# Monkey-patch v17._sim_on_patch after args are parsed and _simulate is defined
# (done below, after _simulate is defined)

# ── Completed runs (ablation order) ──────────────────────────────────────────
RUNS = [
    ('L_ng_no_grad_loss', 'single_frame_no_grad', ''),
    ('L_single_frame',    'single_frame',          ''),
    ('A_no_align',        'no_align',              ''),
    ('K_d0_dcn_h2',       'dcn_d0',                ''),
    ('K_d1_dcn_h4',       'dcn_d1',                ''),
    ('K_d2_dcn_h8',       'dcn_d2',                ''),
    ('K_d3_dcn_h16',      'dcn_d3',                ''),
    ('C_oracle_raft',     'oracle_flow',
     os.path.join(ROOT, 'raft_small.pth')),
]

# ── Build test samples ────────────────────────────────────────────────────────
def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith('.png'))

def build_first_window(root):
    scenes = sorted(d for d, _, fs in os.walk(root)
                    if sum(1 for f in fs if f.lower().endswith('.png')) >= SEQ)
    return [v17.Sample(os.path.relpath(d, root), _pngs(d)[:SEQ]) for d in scenes]

def build_sliding_window(root):
    scenes = sorted(d for d, _, fs in os.walk(root)
                    if sum(1 for f in fs if f.lower().endswith('.png')) >= SEQ)
    out = []
    for d in scenes:
        pngs = _pngs(d)
        for i in range(len(pngs) - SEQ + 1):
            out.append(v17.Sample(os.path.relpath(d, root), pngs[i:i+SEQ]))
    return out

def build_samples(root):
    return build_sliding_window(root) if args.sliding_window \
           else build_first_window(root)

def make_loader(root):
    samples = build_samples(root)
    ds = v17.QuantaMonoDataset(samples, ppp=PPP, bins=v17.BINS,
                                augment=False, crop=256, eval_crop=0,
                                seed=42, random_pick=False, sps=1)
    return v17._loader(ds, bs=1, shuffle=False, nw=args.workers), len(samples)

# ── X4K tiled dataset (full-coverage grid, ceil(H/ts) × ceil(W/ts) tiles) ─────
# For 2160×4096 with ts=1024: 3×4 = 12 tiles/scene using linspace origins so
# the union of all tiles covers the entire frame (some overlap in the row dim).
class X4KTileDataset(torch.utils.data.Dataset):

    @staticmethod
    def make_grid(H, W, ts):
        """Return list of (name, y0, x0) covering H×W with ts×ts tiles."""
        n_rows = math.ceil(H / ts)
        n_cols = math.ceil(W / ts)
        ys = np.round(np.linspace(0, H - ts, n_rows)).astype(int) & ~1
        xs = np.round(np.linspace(0, W - ts, n_cols)).astype(int) & ~1
        return [(f'r{ri}c{ci}', int(y), int(x))
                for ri, y in enumerate(ys)
                for ci, x in enumerate(xs)]

    def __init__(self, samples, tile_size=1024):
        self.tile_size = tile_size
        # probe frame dims from first scene to build the grid once
        first_img = cv2.imread(samples[0].frame_paths[0], cv2.IMREAD_UNCHANGED)
        self.H, self.W = first_img.shape[:2]
        self.grid = self.make_grid(self.H, self.W, tile_size)
        self.n_tiles = len(self.grid)
        # Voronoi stitch boundaries: each tile owns non-overlapping pixels
        ys = sorted(set(y for _, y, _ in self.grid))
        xs = sorted(set(x for _, _, x in self.grid))
        y_bounds = [0] + [(ys[i]+tile_size + ys[i+1])//2
                          for i in range(len(ys)-1)] + [self.H]
        x_bounds = list(xs) + [self.W]   # columns never overlap
        # stitch_map[tile_idx] = (canvas_y0,y1, canvas_x0,x1, local_y0,y1, local_x0,x1)
        self.stitch_map = []
        for ri, y0 in enumerate(ys):
            for ci, x0 in enumerate(xs):
                cy0, cy1 = y_bounds[ri], y_bounds[ri+1]
                cx0, cx1 = x_bounds[ci], x_bounds[ci+1]
                self.stitch_map.append((cy0, cy1, cx0, cx1,
                                        cy0-y0, cy1-y0,
                                        cx0-x0, cx1-x0))
        self.items = [(s, name, y0, x0)
                      for s in samples
                      for name, y0, x0 in self.grid]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        sample, tile_name, y0, x0 = self.items[idx]
        frames = []
        for path in sample.frame_paths[:SEQ]:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.)
        seq = np.stack(frames, 0)          # (T, H, W, 3)
        ts = self.tile_size

        x_lin, alpha, pct99 = v17._scene_stats(seq, PPP, SEQ // 2)
        x_lin_p = x_lin[:, y0:y0+ts, x0:x0+ts, :]
        rgb_p   = seq  [:, y0:y0+ts, x0:x0+ts, :]

        sim  = _simulate(x_lin_p, alpha, v17.BINS, SEQ // 2, pct99)
        spad = sim['spad_mono_seq']
        tgt  = sim['target_s']

        return dict(
            spad_mono_seq = torch.from_numpy(spad.copy()),
            spad_seq      = torch.from_numpy(spad.copy()),
            clean_rgb_seq = torch.from_numpy(
                rgb_p.transpose(0, 3, 1, 2).astype(np.float32).copy()),
            target_s      = torch.from_numpy(tgt.copy()),
            pct99         = torch.tensor(pct99, dtype=torch.float32),
            scene         = f"{sample.scene_key}_{tile_name}",
            scene_key     = sample.scene_key,
            tile_y0       = torch.tensor(y0, dtype=torch.int32),
            tile_x0       = torch.tensor(x0, dtype=torch.int32),
        )

def make_x4k_loader(root):
    samples = build_samples(root)
    ds = X4KTileDataset(samples, tile_size=args.x4k_tile_size)
    return torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        worker_init_fn=v17._worker_init if args.workers > 0 else None
    ), len(ds)

# ── Alternative simulation pipelines ─────────────────────────────────────────
# QUIVER physical model parameters (from paper):
#   QE=0.80, dark=1.6 e-/pix/SEC → at 2000fps: 1.6/2000=0.0008 e-/pix/frame
#   read noise σ=0.2 e-/pix (per frame)
# Normalisation: sequence-level alpha (mean over all 11 frames) identical to v17.
# Output normalised by /bins so range matches v17 training distribution.
_QE         = 0.80
_THETA_DARK = 1.6 / 2000   # e-/pix/frame at 2000 fps ≈ 0.0008 (negligible)
_SIGMA_READ = 0.2           # e-/pix

def _sim_quiver_full(x_lin_patch, alpha, bins, ctr, pct99_val):
    """QUIVER physical model: Poisson(QE*theta + dark) + Gauss(read), clipped to bins.
    Sequence-level alpha (11 frames, same as v17) → mean input ≈ QE*PPP/bins ≈ 0.37."""
    T, h, w, _ = x_lin_patch.shape
    frames = []
    for t in range(T):
        theta = x_lin_patch[t].sum(-1) * alpha   # (h,w) mean≈PPP scene-level
        lam   = _QE * theta + _THETA_DARK         # expected e-/pix
        tmp   = np.random.poisson(lam=np.maximum(lam, 0)).astype(np.float32)
        tmp  += np.random.normal(0, _SIGMA_READ, tmp.shape).astype(np.float32)
        tmp   = np.clip(tmp, 0, bins).astype(np.float32)
        frames.append(tmp / bins)                 # → [0,1], same scale as v17
    target_s = (x_lin_patch[ctr].sum(-1) * alpha).astype(np.float32)
    return dict(spad_mono_seq=np.stack(frames, 0), target_s=target_s, pct99=pct99_val)

def _simulate(x_lin_patch, alpha, bins, ctr, pct99_val):
    """Dispatch to the selected simulation pipeline."""
    if args.sim == 'quiver_full':
        return _sim_quiver_full(x_lin_patch, alpha, bins, ctr, pct99_val)
    return v17._sim_on_patch(x_lin_patch, alpha, bins, ctr, pct99_val)

# Patch v17._sim_on_patch so QuantaMonoDataset (i2-2kfps loader) uses the right sim.
if args.sim != 'v17':
    v17._sim_on_patch = _simulate

# ── LPIPS ─────────────────────────────────────────────────────────────────────
import lpips as lpips_lib
lpips_fn = lpips_lib.LPIPS(net='alex').to(device)
lpips_fn.eval()

def _lpips(pred_01, gt_01):
    p = pred_01.expand(-1, 3, -1, -1) * 2 - 1
    g = gt_01.expand(-1, 3, -1, -1)   * 2 - 1
    with torch.no_grad():
        return float(lpips_fn(p.float(), g.float()).item())

# ── Metric helpers ────────────────────────────────────────────────────────────
def _psnr(a, b):
    mse = float(F.mse_loss(a, b).item())
    return 100.0 if mse == 0. else 10. * math.log10(1. / mse)

def _ssim(a_np, b_np):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a_np, b_np, data_range=1.0))

def _to_01(pred_raw, p99):
    return (pred_raw / (p99 + 1e-8)).clamp(0, 1).float()

def _gam(x): return x ** (1. / 2.2)

# ── Offset / flow extraction ─────────────────────────────────────────────────
@torch.no_grad()
def extract_dcn_offset(model, spad):
    B, T, H, W = spad.shape
    raw, f0, B, T, H, W = model._enc_batch(spad)
    mode = model.mode

    if mode == 'dcn_d0':
        fl = list(f0.reshape(B, T, model.c1, H//2,  W//2 ).unbind(1))
    elif mode == 'dcn_d1':
        h1, _ = model.dn1(f0)
        fl = list(h1.reshape(B, T, model.c2, H//4,  W//4 ).unbind(1))
    elif mode == 'dcn_d2':
        h1, _ = model.dn1(f0); h2, _ = model.dn2(h1)
        fl = list(h2.reshape(B, T, model.c3, H//8,  W//8 ).unbind(1))
    elif mode == 'dcn_d3':
        h1, _ = model.dn1(f0); h2, _ = model.dn2(h1); h3, _ = model.dn3(h2)
        fl = list(h3.reshape(B, T, model.c4, H//16, W//16).unbind(1))
    else:
        return None, None

    ctr = fl[CTR]; nbr = fl[PREFER_T]
    o   = model.align.oc2(model.align.lr(model.align.oc1(torch.cat([nbr, ctr], 1))))
    off = o[:, :144]
    dy  = off[:, 0::2].mean(1)[0].float().cpu().numpy()
    dx  = off[:, 1::2].mean(1)[0].float().cpu().numpy()
    return dy, dx

@torch.no_grad()
def extract_oracle_flow(model, spad, clean_rgb):
    B, T, H, W = spad.shape
    ctr_rgb = clean_rgb[:, CTR]
    nbr_rgb = clean_rgb[:, PREFER_T]

    with autocast('cuda', enabled=False):
        if model._raft_ok and model.raft is not None:
            tr = model.raft._raft_transforms
            c_in, n_in = tr(ctr_rgb.float(), nbr_rgb.float())
            c_in = c_in.to(spad.device); n_in = n_in.to(spad.device)
            flow_full = model.raft(c_in, n_in)[-1]
        else:
            flow_full = model.raft_fb(ctr_rgb, nbr_rgb)
    flow_h2 = F.avg_pool2d(flow_full.float(), 2, 2) * 0.5

    _, f0, B, T, H, W = model._enc_batch(spad)
    fl = list(f0.reshape(B, T, model.c1, H//2, W//2).unbind(1))
    ctr_feat = fl[CTR]; nbr_feat = fl[PREFER_T]

    align = model.align
    o   = align.oc2(align.lr(align.oc1(torch.cat([nbr_feat, ctr_feat], 1))))
    res = o[:, :align.GK * 2]
    off = align._prior(flow_h2) + res

    dy = off[:, 0::2].mean(1)[0].float().cpu().numpy()
    dx = off[:, 1::2].mean(1)[0].float().cpu().numpy()
    return dy, dx

# ── Visualization helpers ─────────────────────────────────────────────────────
def hsv_flow(dy, dx, p99, out_hw):
    dy_r = cv2.resize(dy.astype(np.float32), (out_hw[1], out_hw[0]),
                      interpolation=cv2.INTER_LINEAR)
    dx_r = cv2.resize(dx.astype(np.float32), (out_hw[1], out_hw[0]),
                      interpolation=cv2.INTER_LINEAR)
    mag, ang = cv2.cartToPolar(dx_r, dy_r)
    mag_n = np.clip(mag / (p99 + 1e-6), 0, 1)
    hsv = np.zeros((*dy_r.shape, 3), np.uint8)
    hsv[..., 0] = np.uint8(ang * 90. / np.pi)
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(mag_n * 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def u8(arr):
    return np.repeat(np.uint8(np.clip(arr, 0, 1) * 255)[..., None], 3, -1)

def label_img(img, txt, val=None):
    out = img.copy()
    text = f"{txt} {val:.2f}dB" if val is not None else txt
    cv2.putText(out, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def hstack(panels):
    sep = np.full((panels[0].shape[0], 3, 3), 25, np.uint8)
    out = [panels[0]]
    for p in panels[1:]: out += [sep, p]
    return np.concatenate(out, 1)

# ── Load all models ───────────────────────────────────────────────────────────
print("\nLoading checkpoints…")
nets = {}
for label, mode, raft_ckpt in RUNS:
    ckpt = os.path.join(V17_DIR, label, 'best.pth')
    if not os.path.isfile(ckpt):
        print(f"  [skip] {label}"); continue
    ck    = torch.load(ckpt, map_location='cpu', weights_only=True)
    raft  = raft_ckpt or ck.get('args', {}).get('raft_ckpt', '')
    m = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2,
                          mode=mode, raft_ckpt=raft).to(device)
    m.load_state_dict(ck['model']); m.eval()
    nets[label] = m
    ep   = ck.get('epoch', '?')
    best = ck.get('best_psnr_gam', float('nan'))
    print(f"  ✓ {label:<25} ep={ep}  train_best={best:.4f}")

# ── Core eval loop ────────────────────────────────────────────────────────────
def run_eval(loader, n_samples, dataset_name, do_viz, viz_dir_local,
             nets_param=None, lpips_param=None, dev_param=None):
    _nets   = nets_param  if nets_param  is not None else nets
    _lpips  = lpips_param if lpips_param is not None else lpips_fn
    _dev    = dev_param   if dev_param   is not None else device

    win_desc = 'sliding' if args.sliding_window else 'first-window'
    print(f"\n{'─'*70}")
    print(f"  Dataset : {dataset_name}  |  {n_samples} samples  |  {win_desc}")
    print(f"  Device  : {_dev}")
    print(f"{'─'*70}")

    acc  = {lbl: {'psnr_lin':[], 'psnr_gam':[], 'ssim_gam':[], 'lpips_gam':[]}
            for lbl in _nets}
    rows = []

    for bi, batch in enumerate(tqdm(loader, desc=f'Eval [{dataset_name}]')):
        if args.eval_batches > 0 and bi >= args.eval_batches:
            break

        spad    = batch['spad_mono_seq'].to(_dev)
        gt_s    = batch['target_s'].unsqueeze(1).to(_dev)
        pct99   = batch['pct99'].to(_dev)
        rgb     = batch['clean_rgb_seq'].to(_dev)
        scene   = batch.get('scene', [f'sample_{bi:04d}'])[0]

        p99     = pct99[0].item()
        gt_01   = _to_01(gt_s,  p99)
        gt_gam  = _gam(gt_01)
        gt_np   = gt_gam[0, 0].cpu().numpy()

        preds_np = {}
        off_data = {}
        row      = {'scene': scene, 'sample': bi}

        for label, mode, _ in RUNS:
            if label not in _nets:
                continue
            model = _nets[label]
            needs_rgb = (mode == 'oracle_flow')

            with torch.no_grad(), autocast('cuda'):
                pred, _ = model(spad, clean_rgb=(rgb if needs_rgb else None))

            pred_01  = _to_01(pred, p99)
            pred_gam = _gam(pred_01)
            pred_np  = pred_gam[0, 0].cpu().numpy()
            preds_np[label] = pred_np

            psnr_l  = _psnr(pred_01,  gt_01)
            psnr_g  = _psnr(pred_gam, gt_gam)
            ssim_g  = _ssim(pred_np,  gt_np)
            # LPIPS
            p2 = pred_gam.expand(-1, 3, -1, -1) * 2 - 1
            g2 = gt_gam.expand(-1, 3, -1, -1)   * 2 - 1
            with torch.no_grad():
                lpips_g = float(_lpips(p2.float(), g2.float()).item())

            acc[label]['psnr_lin'].append(psnr_l)
            acc[label]['psnr_gam'].append(psnr_g)
            acc[label]['ssim_gam'].append(ssim_g)
            acc[label]['lpips_gam'].append(lpips_g)

            row[f'{label}_psnr_lin']  = f'{psnr_l:.4f}'
            row[f'{label}_psnr_gam']  = f'{psnr_g:.4f}'
            row[f'{label}_ssim_gam']  = f'{ssim_g:.4f}'
            row[f'{label}_lpips_gam'] = f'{lpips_g:.4f}'

            if mode in ('dcn_d0', 'dcn_d1', 'dcn_d2', 'dcn_d3'):
                with torch.no_grad():
                    dy, dx = extract_dcn_offset(model, spad)
                off_data[label] = (dy, dx)
            elif mode == 'oracle_flow':
                with torch.no_grad():
                    dy, dx = extract_oracle_flow(model, spad, rgb)
                off_data[label] = (dy, dx)

        rows.append(row)

        # Visualization (i2 only — X4K 4K panels would be enormous)
        if do_viz and viz_dir_local and preds_np:
            H, W = gt_np.shape
            hw   = (H, W)
            spad_c = spad[0, CTR].float().cpu().numpy()

            mags = [np.sqrt(off_data[lbl][0]**2 + off_data[lbl][1]**2)
                    for lbl in off_data]
            p99_off = float(np.percentile(
                np.concatenate([m.ravel() for m in mags]), 99)) if mags else 1.

            blank = np.zeros((H, W, 3), np.uint8)

            def pred_panel(lbl):
                img = u8(preds_np.get(lbl, np.zeros((H, W))))
                return label_img(img, lbl.split('_')[0],
                                 acc[lbl]['psnr_gam'][-1] if lbl in acc else None)

            def off_panel(lbl, tag_str):
                if lbl not in off_data:
                    return blank
                dy, dx = off_data[lbl]
                return label_img(hsv_flow(dy, dx, p99_off, hw), tag_str)

            row1 = hstack([
                label_img(u8(spad_c), 'SPAD'),
                pred_panel('L_ng_no_grad_loss'),
                pred_panel('L_single_frame'),
                pred_panel('A_no_align'),
                pred_panel('K_d0_dcn_h2'),
                pred_panel('K_d1_dcn_h4'),
                pred_panel('K_d2_dcn_h8'),
                pred_panel('K_d3_dcn_h16'),
                pred_panel('C_oracle_raft'),
                label_img(u8(gt_np), 'GT'),
            ])
            row2 = hstack([
                blank, blank, blank, blank,
                off_panel('K_d0_dcn_h2',  f'K_d0 H/2  p99={p99_off:.1f}px'),
                off_panel('K_d1_dcn_h4',  'K_d1 H/4'),
                off_panel('K_d2_dcn_h8',  'K_d2 H/8'),
                off_panel('K_d3_dcn_h16', 'K_d3 H/16'),
                off_panel('C_oracle_raft', 'Oracle RAFT'),
                blank,
            ])
            sep   = np.full((4, row1.shape[1], 3), 25, np.uint8)
            panel = np.concatenate([row1, sep, row2], 0)
            fname = f"{scene.replace(os.sep, '_')}_s{bi:04d}.png"
            cv2.imwrite(os.path.join(viz_dir_local, fname),
                        cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    return acc, rows


def run_eval_x4k(loader, dataset, dataset_name, do_viz, viz_dir_local,
                 nets_param=None, lpips_param=None, dev_param=None):
    """
    X4K eval: stitch all tiles per scene into a full native-resolution frame,
    then compute PSNR/SSIM on the stitched image — one value per scene (15 pts).
    LPIPS is tile-averaged (full 4K frame exceeds GPU memory for perceptual net).
    """
    _nets  = nets_param  if nets_param  is not None else nets
    _lpips = lpips_param if lpips_param is not None else lpips_fn
    _dev   = dev_param   if dev_param   is not None else device

    H, W    = dataset.H, dataset.W
    n_tiles = dataset.n_tiles
    smap    = dataset.stitch_map   # (cy0,cy1,cx0,cx1, ty0,ty1,tx0,tx1) per tile
    n_scenes = len(dataset) // n_tiles

    win_desc = 'sliding' if args.sliding_window else 'first-window'
    print(f"\n{'─'*70}")
    print(f"  Dataset : {dataset_name}  |  {n_scenes} scenes × {n_tiles} tiles  |  {win_desc}")
    print(f"  PSNR/SSIM on full {H}×{W} stitched frame  |  LPIPS tile-averaged")
    print(f"  Device  : {_dev}")
    print(f"{'─'*70}")

    acc  = {lbl: {'psnr_lin':[], 'psnr_gam':[], 'ssim_gam':[], 'lpips_gam':[]}
            for lbl in _nets}
    rows = []
    data_iter = iter(loader)

    for si in tqdm(range(n_scenes), desc=f'Eval [{dataset_name}]'):
        tile_batches = [next(data_iter) for _ in range(n_tiles)]

        p99       = tile_batches[0]['pct99'][0].item()   # same for all tiles
        scene_key = tile_batches[0]['scene_key'][0]

        # ── Build GT canvas (gamma-compressed, [0,1]) ──────────────────────────
        gt_gam_canvas = np.zeros((H, W), dtype=np.float32)
        gt_lin_canvas = np.zeros((H, W), dtype=np.float32)
        for ti, batch in enumerate(tile_batches):
            cy0,cy1,cx0,cx1,ty0,ty1,tx0,tx1 = smap[ti]
            gt_t  = batch['target_s'].unsqueeze(1).to(_dev)
            g01   = _to_01(gt_t, p99)
            ggam  = _gam(g01)
            gt_lin_canvas[cy0:cy1, cx0:cx1] = g01  [0,0,ty0:ty1,tx0:tx1].cpu().float().numpy()
            gt_gam_canvas[cy0:cy1, cx0:cx1] = ggam [0,0,ty0:ty1,tx0:tx1].cpu().numpy()

        row = {'scene': scene_key}

        # Store per-model pred canvases for viz
        pred_gam_canvases = {}

        for label, mode, _ in RUNS:
            if label not in _nets:
                continue
            model     = _nets[label]
            needs_rgb = (mode == 'oracle_flow')

            pred_gam_canvas = np.zeros((H, W), dtype=np.float32)
            pred_lin_canvas = np.zeros((H, W), dtype=np.float32)
            lpips_tiles     = []

            for ti, batch in enumerate(tile_batches):
                cy0,cy1,cx0,cx1,ty0,ty1,tx0,tx1 = smap[ti]
                spad = batch['spad_mono_seq'].to(_dev)
                rgb  = batch['clean_rgb_seq'].to(_dev)

                with torch.no_grad(), autocast('cuda'):
                    pred, _ = model(spad, clean_rgb=(rgb if needs_rgb else None))

                p01  = _to_01(pred, p99)
                pgam = _gam(p01)

                # LPIPS on each tile (full 4K won't fit GPU)
                gt_t = batch['target_s'].unsqueeze(1).to(_dev)
                p2 = pgam.expand(-1,3,-1,-1) * 2 - 1
                g2 = _gam(_to_01(gt_t, p99)).expand(-1,3,-1,-1) * 2 - 1
                with torch.no_grad():
                    lpips_tiles.append(float(_lpips(p2.float(), g2.float()).item()))

                pred_lin_canvas[cy0:cy1, cx0:cx1] = p01 [0,0,ty0:ty1,tx0:tx1].cpu().float().numpy()
                pred_gam_canvas[cy0:cy1, cx0:cx1] = pgam[0,0,ty0:ty1,tx0:tx1].cpu().numpy()

            # ── Per-scene metrics on the stitched full frame ───────────────────
            mse_lin = float(np.mean((pred_lin_canvas - gt_lin_canvas) ** 2))
            mse_gam = float(np.mean((pred_gam_canvas - gt_gam_canvas) ** 2))
            psnr_l  = float(10 * np.log10(1.0 / (mse_lin + 1e-10)))
            psnr_g  = float(10 * np.log10(1.0 / (mse_gam + 1e-10)))
            ssim_g  = _ssim(pred_gam_canvas, gt_gam_canvas)
            lpips_g = float(np.mean(lpips_tiles))

            acc[label]['psnr_lin'].append(psnr_l)
            acc[label]['psnr_gam'].append(psnr_g)
            acc[label]['ssim_gam'].append(ssim_g)
            acc[label]['lpips_gam'].append(lpips_g)

            row[f'{label}_psnr_lin']  = f'{psnr_l:.4f}'
            row[f'{label}_psnr_gam']  = f'{psnr_g:.4f}'
            row[f'{label}_ssim_gam']  = f'{ssim_g:.4f}'
            row[f'{label}_lpips_gam'] = f'{lpips_g:.4f}'

            pred_gam_canvases[label] = pred_gam_canvas

        rows.append(row)

        # ── Viz: center 512×512 crop panel + full stitched frame at 50% ──────────
        if do_viz and viz_dir_local and pred_gam_canvases:
            cy, cx = H // 2, W // 2
            cs = 512
            s_ = np.s_[cy-cs//2:cy+cs//2, cx-cs//2:cx+cs//2]
            # SPAD: pick the tile whose stitch region covers the center crop
            spad_ctr = None
            for ti, batch in enumerate(tile_batches):
                cy0,cy1,cx0,cx1 = smap[ti][:4]
                if cy0 <= cy-cs//2 and cy1 >= cy+cs//2 and cx0 <= cx-cs//2 and cx1 >= cx+cs//2:
                    spad_ctr = batch['spad_mono_seq'][0, CTR].float().numpy()
                    # local coords
                    ly0,lx0 = cy-cs//2 - smap[ti][0], cx-cs//2 - smap[ti][2]
                    spad_ctr = spad_ctr[ly0:ly0+cs, lx0:lx0+cs]
                    break

            crop = lambda arr: arr[s_]
            panels_r1 = []
            if spad_ctr is not None:
                panels_r1.append(label_img(u8(spad_ctr), 'SPAD'))
            for label, _, _ in RUNS:
                if label not in pred_gam_canvases:
                    continue
                psnr_v = acc[label]['psnr_gam'][-1]
                panels_r1.append(label_img(u8(crop(pred_gam_canvases[label])),
                                           label.split('_')[0], psnr_v))
            panels_r1.append(label_img(u8(crop(gt_gam_canvas)), 'GT'))

            panel = hstack(panels_r1)
            fname = f"{scene_key}_s{si:04d}.png"
            cv2.imwrite(os.path.join(viz_dir_local, fname),
                        cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

            # Full stitched frames at 50% scale — one PNG per model + GT
            full_dir = os.path.join(viz_dir_local, 'full')
            os.makedirs(full_dir, exist_ok=True)
            scale = 0.5
            gt_half = cv2.resize(u8(gt_gam_canvas),
                                 (int(W*scale), int(H*scale)),
                                 interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(full_dir, f"{scene_key}_GT.png"), gt_half)
            for label, _, _ in RUNS:
                if label not in pred_gam_canvases:
                    continue
                pred_half = cv2.resize(u8(pred_gam_canvases[label]),
                                       (int(W*scale), int(H*scale)),
                                       interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(full_dir,
                                        f"{scene_key}_{label.split('_')[0]}.png"),
                            pred_half)

    return acc, rows


# ── Print + save helpers ──────────────────────────────────────────────────────
def print_summary(acc, rows, dataset_name):
    n = len(rows)
    print(f"\n{'='*90}")
    print(f"  {dataset_name}  ({n} samples)")
    print(f"{'─'*90}")
    print(f"{'Condition':<25} {'PSNR_lin':>9} {'PSNR_γ':>9} {'SSIM_γ':>9} {'LPIPS_γ':>9}")
    print('='*90)
    csv_rows = []
    for label, mode, _ in RUNS:
        if label not in acc or not acc[label]['psnr_gam']:
            continue
        r  = acc[label]
        pl = np.mean(r['psnr_lin']); pg = np.mean(r['psnr_gam'])
        sg = np.mean(r['ssim_gam']); lg = np.mean(r['lpips_gam'])
        print(f"{label:<25} {pl:>9.4f} {pg:>9.4f} {sg:>9.4f} {lg:>9.4f}")
        csv_rows.append(dict(condition=label, mode=mode,
                             psnr_lin=f'{pl:.4f}', psnr_gam=f'{pg:.4f}',
                             ssim_gam=f'{sg:.4f}', lpips_gam=f'{lg:.4f}'))
    print('='*90)
    return csv_rows

def save_csv(acc, rows, dataset_name, out_dir):
    slug = dataset_name.replace(' ', '_').replace('/', '_').lower()
    csv_rows = []
    for label, mode, _ in RUNS:
        if label not in acc or not acc[label]['psnr_gam']:
            continue
        r  = acc[label]
        pl = np.mean(r['psnr_lin']); pg = np.mean(r['psnr_gam'])
        sg = np.mean(r['ssim_gam']); lg = np.mean(r['lpips_gam'])
        csv_rows.append(dict(condition=label, mode=mode,
                             psnr_lin=f'{pl:.4f}', psnr_gam=f'{pg:.4f}',
                             ssim_gam=f'{sg:.4f}', lpips_gam=f'{lg:.4f}'))

    summary_path = os.path.join(out_dir, f'summary_{slug}.csv')
    with open(summary_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['condition','mode','psnr_lin',
                                          'psnr_gam','ssim_gam','lpips_gam'])
        w.writeheader(); w.writerows(csv_rows)

    # 'sample' column only present in i2-2kfps rows (not X4K per-scene rows)
    has_sample = rows and 'sample' in rows[0]
    base_fields = ['scene', 'sample'] if has_sample else ['scene']
    per_fields = base_fields + [
        f'{lbl}_{m}' for lbl, _, _ in RUNS if lbl in acc
        for m in ['psnr_lin', 'psnr_gam', 'ssim_gam', 'lpips_gam']
    ]
    per_path = os.path.join(out_dir, f'per_sample_{slug}.csv')
    with open(per_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=per_fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)

    print(f"  summary    → {summary_path}")
    print(f"  per-sample → {per_path}")

# ── Run ───────────────────────────────────────────────────────────────────────
# i2-2kfps  (native 512×1024, GPU device)
if not args.no_i22kfps:
    loader_i2, n_i2 = make_loader(args.test_root)
    acc_i2, rows_i2 = run_eval(loader_i2, n_i2, 'i2-2kfps',
                                not args.no_viz, VIZ_DIR)
    print_summary(acc_i2, rows_i2, 'i2-2kfps')
    save_csv(acc_i2, rows_i2, 'i2-2kfps', OUT_DIR)
    if not args.no_viz:
        print(f"  viz panels → {VIZ_DIR}/")
else:
    print("[skip] i2-2kfps (--no_i22kfps)")

# X4K1000FPS  (4 × 1024² tiles per scene, possibly a different GPU)
if not args.no_x4k and os.path.isdir(args.x4k_root):
    x4k_dev = torch.device(args.x4k_device)

    # Load models + LPIPS on x4k_device (may differ from --device)
    if x4k_dev == device:
        nets_x4k  = nets
        lpips_x4k = lpips_fn
    else:
        print(f"\nLoading checkpoints on {x4k_dev} for X4K eval…")
        nets_x4k = {}
        for label, mode, raft_ckpt in RUNS:
            ckpt = os.path.join(V17_DIR, label, 'best.pth')
            if not os.path.isfile(ckpt):
                continue
            ck   = torch.load(ckpt, map_location='cpu', weights_only=True)
            raft = raft_ckpt or ck.get('args', {}).get('raft_ckpt', '')
            m = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2,
                                  mode=mode, raft_ckpt=raft).to(x4k_dev)
            m.load_state_dict(ck['model']); m.eval()
            nets_x4k[label] = m
            print(f"  ✓ {label}")
        lpips_x4k = lpips_lib.LPIPS(net='alex').to(x4k_dev)
        lpips_x4k.eval()

    x4k_viz_dir = os.path.join(OUT_DIR, 'viz_x4k')
    if not args.no_viz:
        os.makedirs(x4k_viz_dir, exist_ok=True)

    loader_x4k, n_x4k = make_x4k_loader(args.x4k_root)
    ds_x4k = loader_x4k.dataset
    acc_x4k, rows_x4k = run_eval_x4k(
        loader_x4k, ds_x4k,
        f'X4K1000FPS ({ds_x4k.H}×{ds_x4k.W} native)',
        not args.no_viz, x4k_viz_dir,
        nets_param=nets_x4k, lpips_param=lpips_x4k, dev_param=x4k_dev)
    print_summary(acc_x4k, rows_x4k, 'X4K1000FPS')
    save_csv(acc_x4k, rows_x4k, 'X4K1000FPS', OUT_DIR)
    if not args.no_viz:
        print(f"  viz panels → {x4k_viz_dir}/")
elif not args.no_x4k:
    print(f"\n[skip X4K] directory not found: {args.x4k_root}")

print(f"\nDone.  Results in {OUT_DIR}/")
