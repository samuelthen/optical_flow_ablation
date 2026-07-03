#!/usr/bin/env python3
"""
eval_new_runs.py  —  First-window evaluation for new ablation variants.

New runs evaluated here (not in eval_v17.py):
  • J_spynet_dcn, N_cascading_dcn     (ablation_v17)
  • S_shift_net                        (ablation_v20  ep96)
  • K_d1_rggb, K_d1_rggb_rgb          (ablation_v18  RGGB sensor)
  • QUIVER_v17sim                      (quiver_v17sim  display-space output)

Reads the existing eval_v17 first-window CSVs for the baseline runs and prints
a combined table: Params (M), GFLOPs, PSNR_lin, PSNRγ, SSIMγ, LPIPSγ on
i2-2kfps and X4K.
"""
import argparse, csv, importlib.util, math, os, sys
import cv2; cv2.setNumThreads(0)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm
import lpips as lpips_lib

ROOT      = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
X4K_ROOT  = '/data/X4K1000FPS/test'

p = argparse.ArgumentParser()
p.add_argument('--device',         default='cuda:0')
p.add_argument('--x4k_device',     default='cuda:0')
p.add_argument('--workers',        type=int, default=4)
p.add_argument('--eval_batches',   type=int, default=0)
p.add_argument('--no_i22kfps',     action='store_true')
p.add_argument('--no_x4k',         action='store_true')
p.add_argument('--test_root',      default=TEST_ROOT)
p.add_argument('--x4k_root',       default=X4K_ROOT)
p.add_argument('--x4k_tile',       type=int, default=1024)
p.add_argument('--sliding_window', action='store_true',
               help='Stride-1 sliding window (default: first window per scene)')
p.add_argument('--only_labels',    default='',
               help='Comma-separated list of labels to evaluate; empty = all')
args = p.parse_args()

ONLY_LABELS = set(args.only_labels.split(',')) - {''} if args.only_labels else set()

device  = torch.device(args.device)
x4k_dev = torch.device(args.x4k_device)

_tag = 'sliding' if args.sliding_window else 'first_window'
OUT_DIR     = os.path.join(ROOT, f'runs/test_results_new_runs_{_tag}')
OLD_I2_CSV  = os.path.join(ROOT, f'runs/test_results_v17_{_tag}/summary_i2-2kfps.csv')
OLD_X4K_CSV = os.path.join(ROOT, f'runs/test_results_v17_{_tag}/summary_x4k1000fps.csv')
os.makedirs(OUT_DIR, exist_ok=True)

SEQ = 11; CTR = SEQ // 2; PPP = 3.25; BINS = 7; GAMMA = 2.2
LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# ── Load training modules ─────────────────────────────────────────────────────
def _load_mod(name, rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing train_ablation_v17…")
v17 = _load_mod('v17', 'train_ablation_v17.py')
print("Importing train_ablation_v18 (rggb)…")
v18 = _load_mod('v18', 'train_ablation_v18_ rggbtorgb.py')
print("Importing train_ablation_v20 (shiftnet)…")
v20 = _load_mod('v20', 'train_ablation_v20_shiftnet.py')

# QUIVER deps
_QV_CODE = os.path.join(ROOT, 'Quanta_Video_Restoration-QUIVER-/code')
sys.path.insert(0, os.path.join(_QV_CODE, 'quiver'))
sys.path.insert(0, os.path.join(_QV_CODE, 'common'))
import argparse as _ap
import selections as _sel

# ── LPIPS ─────────────────────────────────────────────────────────────────────
print("Loading LPIPS network…")
lpips_fn = lpips_lib.LPIPS(net='alex').to(device).eval()

# ── Metrics ───────────────────────────────────────────────────────────────────
def _psnr(a, b):
    mse = float(F.mse_loss(a.float(), b.float()).item())
    return 100.0 if mse == 0. else 10. * math.log10(1. / mse)

def _ssim(a_np, b_np):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a_np, b_np, data_range=1.0))

def _to_01(t, p99):  return (t.float() / (p99 + 1e-8)).clamp(0, 1)
def _gam(x):         return x.float() ** (1. / GAMMA)

def _lpips(pred_gam, gt_gam, fn):
    p2 = pred_gam.expand(-1,3,-1,-1).float() * 2 - 1
    g2 = gt_gam.expand(-1,3,-1,-1).float()   * 2 - 1
    with torch.no_grad():
        return float(fn(p2, g2).item())

# ── RGGB simulation ───────────────────────────────────────────────────────────
def sim_rggb(rgb_BTHW3, alpha_val):
    """rgb_BTHW3: numpy (B,T,H,W,3) sRGB.  Returns (T,H,W) RGGB SPAD."""
    x_lin = rgb_BTHW3[0].astype(np.float64) ** GAMMA   # (T,H,W,3)
    T, H, W, _ = x_lin.shape
    r_m, _, _, g_m, b_m = v18._rggb_masks(H, W)
    frames = []
    for t in range(T):
        lam = np.zeros((H, W), dtype=np.float64)
        lam[r_m] = x_lin[t, :, :, 0][r_m] * alpha_val
        lam[g_m] = x_lin[t, :, :, 1][g_m] * alpha_val
        lam[b_m] = x_lin[t, :, :, 2][b_m] * alpha_val
        p = np.clip(1. - np.exp(-lam / BINS), 0., 1.)
        frames.append(np.random.binomial(BINS, p).astype(np.float32) / BINS)
    return np.stack(frames, 0)  # (T,H,W)

# ── Test dataset ──────────────────────────────────────────────────────────────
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
    return build_sliding_window(root) if args.sliding_window else build_first_window(root)

def make_mono_loader(root):
    samples = build_samples(root)
    ds = v17.QuantaMonoDataset(samples, ppp=PPP, bins=BINS, augment=False,
                               crop=256, eval_crop=0, seed=42,
                               random_pick=False, sps=1)
    return v17._loader(ds, bs=1, shuffle=False, nw=args.workers), len(samples)

# ── Params + GFLOPs ───────────────────────────────────────────────────────────
def model_info(model, dummy):
    """Returns (params_M, gflops). Model stays on CPU after this call."""
    pm = sum(x.numel() for x in model.parameters()) / 1e6
    model.cpu()
    try:
        from fvcore.nn import FlopCountAnalysis
        fa = FlopCountAnalysis(model, dummy)
        fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
        gf = fa.total() / 1e9
    except Exception:
        gf = float('nan')
    return pm, gf

# ── Model registry ────────────────────────────────────────────────────────────
# Each entry: (label, loader_fn, output_type, input_type, params_M, gflops)
#   loader_fn():   loads the model to CPU and returns it
#   output_type:   'photon' | 'display' | 'rgb_photon'
#   input_type:    'mono' | 'rggb'
ALL_RUNS   = []
PARAM_INFO = {}

def _register(label, loader_fn, out_type, inp_type, pm, gf):
    ALL_RUNS.append((label, loader_fn, out_type, inp_type, pm, gf))
    PARAM_INFO[label] = (pm, gf)

def _stats_and_reg(label, m_cpu, out_type, inp_type, ep, best):
    pm, gf = model_info(m_cpu, torch.zeros(1, SEQ, 256, 256))
    gf_s   = f'{gf:.1f}' if not math.isnan(gf) else 'N/A'
    print(f"  ✓ {label:<28} ep={ep}  train_best={best:.4f}  {pm:.2f}M  {gf_s}GF")
    del m_cpu; torch.cuda.empty_cache()
    return pm, gf

def reg_v17(label, mode, ckpt_path):
    if not os.path.isfile(ckpt_path):
        print(f"  [skip] {label}: {ckpt_path} not found"); return
    ck   = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    ep   = ck.get('epoch', '?'); best = ck.get('best_psnr_gam', float('nan'))
    m_c  = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mode).cpu()
    m_c.load_state_dict(ck['model']); m_c.eval()
    pm, gf = _stats_and_reg(label, m_c, 'photon', 'mono', ep, best)
    def _load(p=ckpt_path, mo=mode):
        c = torch.load(p, map_location='cpu', weights_only=True)
        mm = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mo).cpu()
        mm.load_state_dict(c['model']); mm.eval(); return mm
    _register(label, _load, 'photon', 'mono', pm, gf)

def reg_v20(label, mode, ckpt_path):
    if not os.path.isfile(ckpt_path):
        print(f"  [skip] {label}: {ckpt_path} not found"); return
    ck   = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    ep   = ck.get('epoch', '?'); best = ck.get('best_psnr_gam', float('nan'))
    m_c  = v20.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mode).cpu()
    m_c.load_state_dict(ck['model']); m_c.eval()
    pm, gf = _stats_and_reg(label, m_c, 'photon', 'mono', ep, best)
    def _load(p=ckpt_path, mo=mode):
        c = torch.load(p, map_location='cpu', weights_only=True)
        mm = v20.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mo).cpu()
        mm.load_state_dict(c['model']); mm.eval(); return mm
    _register(label, _load, 'photon', 'mono', pm, gf)

def reg_v18_rggb(label, mode, out_ch, tgt_mode, ckpt_path):
    if not os.path.isfile(ckpt_path):
        print(f"  [skip] {label}: {ckpt_path} not found"); return
    ck   = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    ep   = ck.get('epoch', '?'); best = ck.get('best_psnr_gam', float('nan'))
    out_t = 'rgb_photon' if out_ch == 3 else 'photon'
    m_c  = v18.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mode,
                             out_ch=out_ch, target_mode=tgt_mode).cpu()
    m_c.load_state_dict(ck['model']); m_c.eval()
    pm, gf = _stats_and_reg(label, m_c, out_t, 'rggb', ep, best)
    def _load(p=ckpt_path, mo=mode, oc=out_ch, tm=tgt_mode):
        c  = torch.load(p, map_location='cpu', weights_only=True)
        mm = v18.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mo,
                               out_ch=oc, target_mode=tm).cpu()
        mm.load_state_dict(c['model']); mm.eval(); return mm
    _register(label, _load, out_t, 'rggb', pm, gf)

print("\nChecking ablation_v17 models (J_spynet, N_cascading)…")
reg_v17('J_spynet_dcn',    'spynet_dcn',
        os.path.join(ROOT, 'runs/ablation_v17/J_spynet_dcn/best.pth'))
reg_v17('N_cascading_dcn', 'cascading_dcn',
        os.path.join(ROOT, 'runs/ablation_v17/N_cascading_dcn/best.pth'))

print("\nChecking ablation_v20 ShiftNet…")
reg_v20('S_shift_net',     'shift_net',
        os.path.join(ROOT, 'runs/ablation_v20/best.pth'))

print("\nChecking ablation_v18 RGGB models…")
reg_v18_rggb('K_d1_rggb',     'dcn_d1', 1, 'luma',
             os.path.join(ROOT, 'runs/ablation_v18/K_d1_rggb/best.pth'))
reg_v18_rggb('K_d1_rggb_rgb', 'dcn_d1', 3, 'rgb',
             os.path.join(ROOT, 'runs/ablation_v18/K_d1_rggb_rgb/best.pth'))

print("\nChecking QUIVER v17sim…")
qv_path = os.path.join(ROOT, 'runs/quiver_v17sim/best.pth')
if os.path.isfile(qv_path):
    ck   = torch.load(qv_path, map_location='cpu', weights_only=False)
    ep   = ck.get('epoch', '?'); best = ck.get('best_psnr', float('nan'))
    para = _ap.Namespace(inp_ch=1, n_features=64, past_frames=CTR, future_frames=CTR,
                         activation='gelu', n_blocks=12,
                         spynet_path='', load_spynet_weights=False)
    qm_c = _sel.model_select(para, 'quiver').cpu()
    qm_c.load_state_dict(ck['model']); qm_c.eval()
    pm   = sum(x.numel() for x in qm_c.parameters()) / 1e6
    dummy_q = torch.zeros(1, SEQ, 1, 256, 256)
    try:
        from fvcore.nn import FlopCountAnalysis
        fa = FlopCountAnalysis(qm_c, dummy_q)
        fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
        gf = fa.total() / 1e9
    except Exception:
        gf = float('nan')
    gf_s = f'{gf:.1f}' if not math.isnan(gf) else 'N/A'
    print(f"  ✓ {'QUIVER_v17sim':<28} ep={ep}  train_best={best:.4f}  {pm:.3f}M  {gf_s}GF")
    del qm_c
    def _load_quiver(p=qv_path):
        c    = torch.load(p, map_location='cpu', weights_only=False)
        pa   = _ap.Namespace(inp_ch=1, n_features=64, past_frames=CTR, future_frames=CTR,
                             activation='gelu', n_blocks=12,
                             spynet_path='', load_spynet_weights=False)
        mm = _sel.model_select(pa, 'quiver').cpu()
        mm.load_state_dict(c['model']); mm.eval(); return mm
    _register('QUIVER_v17sim', _load_quiver, 'display', 'mono', pm, gf)

# MONO_RUNS and RGGB_RUNS are split for informational purposes
MONO_LABELS = {lbl for lbl, _, _, it, _, _ in ALL_RUNS if it == 'mono'}
RGGB_LABELS = {lbl for lbl, _, _, it, _, _ in ALL_RUNS if it == 'rggb'}

# ── Inference dispatch ────────────────────────────────────────────────────────
_QUIVER_TILE_SZ = 512   # max spatial patch for QUIVER to avoid OOM at full res


def _infer_quiver_tiled(model, spad_BTHW, dev, tile_sz=_QUIVER_TILE_SZ):
    """
    Tile-based QUIVER inference to avoid OOM on high-res frames.
    Splits spad_BTHW (B,T,H,W) into tile_sz×tile_sz patches, runs QUIVER
    on each, then stitches with midpoint-boundary seams.
    Returns pred_gam (B,1,H,W) in display-space [0,1].
    """
    B, T, H, W = spad_BTHW.shape
    n_rows = math.ceil(H / tile_sz)
    n_cols = math.ceil(W / tile_sz)
    ys = (np.round(np.linspace(0, H - tile_sz, n_rows)).astype(int) & ~1).tolist()
    xs = (np.round(np.linspace(0, W - tile_sz, n_cols)).astype(int) & ~1).tolist()

    y_bounds = ([0]
                + [(ys[i] + tile_sz + ys[i + 1]) // 2 for i in range(len(ys) - 1)]
                + [H])
    x_bounds = ([0]
                + [(xs[i] + tile_sz + xs[i + 1]) // 2 for i in range(len(xs) - 1)]
                + [W])

    canvas = torch.zeros(B, 1, H, W, dtype=torch.float32)
    with torch.no_grad(), autocast('cuda', enabled=False):
        for ri, y0 in enumerate(ys):
            for ci, x0 in enumerate(xs):
                tile_in = spad_BTHW[:, :, y0:y0+tile_sz, x0:x0+tile_sz].float()
                _, out1, _, _ = model(tile_in.unsqueeze(2))  # (B,1,1,ts,ts)
                tile_gam = out1[:, 0].clamp(0, 1).cpu()     # (B,1,ts,ts)
                cy0, cy1 = y_bounds[ri], y_bounds[ri + 1]
                cx0, cx1 = x_bounds[ci], x_bounds[ci + 1]
                ty0, ty1 = cy0 - y0, cy1 - y0
                tx0, tx1 = cx0 - x0, cx1 - x0
                canvas[:, :, cy0:cy1, cx0:cx1] = tile_gam[:, :, ty0:ty1, tx0:tx1]
    return canvas.to(dev)


def infer(model, spad_BTHW, out_type, p99, dev):
    """
    Returns (pred_01_B1HW, pred_gam_B1HW) — both clipped [0,1].
    spad_BTHW: (B,T,H,W) float on dev.
    """
    with torch.no_grad(), autocast('cuda', enabled=False):
        if out_type == 'display':
            # QUIVER: always tile to avoid OOM on high-res frames (e.g. 512×1024)
            pred_gam = _infer_quiver_tiled(model, spad_BTHW, dev)
            pred_01  = pred_gam ** GAMMA
        elif out_type == 'rgb_photon':
            pred_raw, _ = model(spad_BTHW.float())       # (B,3,H,W) α·(R,G,B)
            # GT = α·(R+G+B) normalised by p99  (v17 _scene_stats uses sum not luma)
            pred_sum = pred_raw.sum(1, keepdim=True)      # (B,1,H,W) α·(R+G+B)
            pred_01  = _to_01(pred_sum, p99)
            pred_gam = _gam(pred_01)
        else:  # 'photon'
            pred_raw, _ = model(spad_BTHW.float())
            pred_01  = _to_01(pred_raw, p99)
            pred_gam = _gam(pred_01)
    return pred_01, pred_gam

# ── Eval i2-2kfps ─────────────────────────────────────────────────────────────
def run_eval_i2(loader, n, runs, desc, dev, lp_fn):
    acc  = {lbl: {'psnr_lin':[], 'psnr_gam':[], 'ssim_gam':[], 'lpips_gam':[]}
            for lbl, *_ in runs}
    rows = []
    print(f"\n{'─'*72}")
    print(f"  Dataset : i2-2kfps  |  {n} samples  |  first-window  ({desc})")
    print(f"  Device  : {dev}")
    print(f"{'─'*72}")

    for bi, batch in enumerate(tqdm(loader, desc=f'Eval i2-2kfps [{desc}]')):
        if args.eval_batches > 0 and bi >= args.eval_batches:
            break
        spad  = batch['spad_mono_seq'].to(dev)          # (1,T,H,W)
        gt_s  = batch['target_s'].unsqueeze(1).to(dev)  # (1,1,H,W)
        pct99 = batch['pct99'].to(dev)
        rgb_np = batch['clean_rgb_seq'][0].cpu().numpy()  # (T,3,H,W)
        alpha_val = batch['alpha'][0].item()
        p99   = pct99[0].item()

        gt_01  = _to_01(gt_s, p99)
        gt_gam = _gam(gt_01)
        gt_np  = gt_gam[0, 0].cpu().numpy()
        row    = {'scene': batch.get('scene', [f's{bi:04d}'])[0], 'sample': bi}

        for label, model, out_type in runs:
            if out_type in ('photon', 'display'):
                inp = spad
            else:  # rggb
                rgb_T3HW = rgb_np.transpose(1, 2, 0, 3) if False else None
                # rgb_np is (T,3,H,W), need (T,H,W,3) for sim_rggb
                rgb_BTHW3 = rgb_np.transpose(0, 2, 3, 1)[np.newaxis]  # (1,T,H,W,3)
                rggb = sim_rggb(rgb_BTHW3, alpha_val)                   # (T,H,W)
                inp  = torch.from_numpy(rggb[np.newaxis]).to(dev)        # (1,T,H,W)

            pred_01, pred_gam = infer(model, inp, out_type, p99, dev)
            pred_np = pred_gam[0, 0].cpu().numpy()

            psnr_l  = _psnr(pred_01,  gt_01)
            psnr_g  = _psnr(pred_gam, gt_gam)
            ssim_g  = _ssim(pred_np,  gt_np)
            lpips_g = _lpips(pred_gam, gt_gam, lp_fn)

            acc[label]['psnr_lin'].append(psnr_l)
            acc[label]['psnr_gam'].append(psnr_g)
            acc[label]['ssim_gam'].append(ssim_g)
            acc[label]['lpips_gam'].append(lpips_g)

            row[f'{label}_psnr_lin']  = f'{psnr_l:.4f}'
            row[f'{label}_psnr_gam']  = f'{psnr_g:.4f}'
            row[f'{label}_ssim_gam']  = f'{ssim_g:.4f}'
            row[f'{label}_lpips_gam'] = f'{lpips_g:.4f}'

        rows.append(row)

    return acc, rows

# ── X4K tile dataset ──────────────────────────────────────────────────────────
class X4KTileDataset(torch.utils.data.Dataset):
    @staticmethod
    def make_grid(H, W, ts):
        n_rows = math.ceil(H / ts); n_cols = math.ceil(W / ts)
        ys = np.round(np.linspace(0, H-ts, n_rows)).astype(int) & ~1
        xs = np.round(np.linspace(0, W-ts, n_cols)).astype(int) & ~1
        return [(f'r{ri}c{ci}', int(y), int(x))
                for ri, y in enumerate(ys) for ci, x in enumerate(xs)]

    def __init__(self, samples, tile_size=1024):
        self.ts = tile_size
        img0 = cv2.imread(samples[0].frame_paths[0], cv2.IMREAD_UNCHANGED)
        self.H, self.W = img0.shape[:2]
        self.grid    = self.make_grid(self.H, self.W, tile_size)
        self.n_tiles = len(self.grid)
        ys = sorted(set(y for _, y, _ in self.grid))
        xs = sorted(set(x for _, _, x in self.grid))
        y_bounds = [0] + [(ys[i]+tile_size + ys[i+1])//2
                          for i in range(len(ys)-1)] + [self.H]
        x_bounds = [0] + [(xs[i]+tile_size + xs[i+1])//2
                          for i in range(len(xs)-1)] + [self.W]
        self.stitch_map = []
        for ri, y0 in enumerate(ys):
            for ci, x0 in enumerate(xs):
                cy0, cy1 = y_bounds[ri], y_bounds[ri+1]
                cx0, cx1 = x_bounds[ci], x_bounds[ci+1]
                self.stitch_map.append((cy0, cy1, cx0, cx1,
                                        cy0-y0, cy1-y0, cx0-x0, cx1-x0))
        self.items = [(s, nm, y0, x0) for s in samples
                      for nm, y0, x0 in self.grid]

        # Precompute scene-level stats (alpha, pct99) for each unique sample.
        # _scene_stats uses the FULL frame to compute global statistics, so it
        # must run on the full sequence — but only once per scene, not once per tile.
        self._alpha_pct99 = {}
        unique_samples = list({s.scene_key: s for s, *_ in self.items}.values())
        print(f"  Precomputing X4K scene stats for {len(unique_samples)} unique scenes…")
        for samp in unique_samples:
            frames = []
            for path in samp.frame_paths[:SEQ]:
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.)
            seq_full = np.stack(frames, 0)
            _, alpha_s, pct99_s = v17._scene_stats(seq_full, PPP, CTR)
            self._alpha_pct99[samp.scene_key] = (float(alpha_s), float(pct99_s))

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        sample, tile_name, y0, x0 = self.items[idx]
        # Use cached scene-level stats so _scene_stats is not called 12× per scene.
        alpha, pct99 = self._alpha_pct99[sample.scene_key]
        frames = []
        for path in sample.frame_paths[:SEQ]:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.)
        seq = np.stack(frames, 0)  # (T,H,W,3)
        ts  = self.ts
        # Linearize only the tile crop (same transform _scene_stats applies to the full frame).
        x_lin_tile = np.power(np.clip(seq[:, y0:y0+ts, x0:x0+ts, :], 0., 1.),
                              GAMMA).astype(np.float32)
        xl_p  = x_lin_tile
        rgb_p = seq[:, y0:y0+ts, x0:x0+ts, :]
        sim  = v17._sim_on_patch(xl_p, alpha, BINS, CTR, pct99)
        spad = sim['spad_mono_seq']
        tgt  = sim['target_s']
        return dict(
            spad_mono_seq = torch.from_numpy(spad.copy()),
            clean_rgb_seq = torch.from_numpy(
                rgb_p.transpose(0,3,1,2).astype(np.float32).copy()),
            target_s  = torch.from_numpy(tgt.copy()),
            pct99     = torch.tensor(pct99, dtype=torch.float32),
            alpha     = torch.tensor(float(alpha), dtype=torch.float32),
            scene_key = sample.scene_key,
        )

def make_x4k_loader(root, ts):
    samples = build_samples(root)
    ds  = X4KTileDataset(samples, tile_size=ts)
    ldr = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                      num_workers=args.workers, pin_memory=True)
    return ldr, ds

# ── Eval X4K ──────────────────────────────────────────────────────────────────
def run_eval_x4k(loader, dataset, runs, desc, dev, lp_fn):
    H, W     = dataset.H, dataset.W
    n_tiles  = dataset.n_tiles
    smap     = dataset.stitch_map
    n_scenes = len(dataset) // n_tiles
    print(f"\n{'─'*72}")
    print(f"  Dataset : X4K  |  {n_scenes} scenes × {n_tiles} tiles  |  first-window  ({desc})")
    print(f"  Device  : {dev}")
    print(f"{'─'*72}")

    acc  = {lbl: {'psnr_lin':[], 'psnr_gam':[], 'ssim_gam':[], 'lpips_gam':[]}
            for lbl, *_ in runs}
    rows = []
    data_iter = iter(loader)

    for si in tqdm(range(n_scenes), desc=f'Eval X4K [{desc}]'):
        tile_batches = [next(data_iter) for _ in range(n_tiles)]
        p99       = tile_batches[0]['pct99'][0].item()
        alpha_val = tile_batches[0]['alpha'][0].item()
        scene_key = tile_batches[0]['scene_key'][0]

        gt_gam_c = np.zeros((H, W), np.float32)
        gt_lin_c = np.zeros((H, W), np.float32)
        for ti, batch in enumerate(tile_batches):
            cy0, cy1, cx0, cx1, ty0, ty1, tx0, tx1 = smap[ti]
            gt_t = batch['target_s'].unsqueeze(1).to(dev)
            g01  = _to_01(gt_t, p99); gg = _gam(g01)
            gt_lin_c[cy0:cy1, cx0:cx1] = g01[0,0,ty0:ty1,tx0:tx1].cpu().numpy()
            gt_gam_c[cy0:cy1, cx0:cx1] = gg [0,0,ty0:ty1,tx0:tx1].cpu().numpy()

        row = {'scene': scene_key}

        for label, model, out_type in runs:
            pg_c = np.zeros((H, W), np.float32)
            pl_c = np.zeros((H, W), np.float32)

            for ti, batch in enumerate(tile_batches):
                cy0, cy1, cx0, cx1, ty0, ty1, tx0, tx1 = smap[ti]
                spad = batch['spad_mono_seq'].to(dev)

                if out_type in ('photon', 'display'):
                    inp = spad
                else:
                    rgb_np = batch['clean_rgb_seq'][0].cpu().numpy()  # (T,3,H,W)
                    rgb_BTHW3 = rgb_np.transpose(0,2,3,1)[np.newaxis]
                    rggb = sim_rggb(rgb_BTHW3, alpha_val)
                    inp  = torch.from_numpy(rggb[np.newaxis]).to(dev)

                p01, pgam = infer(model, inp, out_type, p99, dev)
                pl_c[cy0:cy1, cx0:cx1] = p01 [0,0,ty0:ty1,tx0:tx1].cpu().numpy()
                pg_c[cy0:cy1, cx0:cx1] = pgam[0,0,ty0:ty1,tx0:tx1].cpu().numpy()

            mse_l = float(np.mean((pl_c - gt_lin_c)**2))
            mse_g = float(np.mean((pg_c - gt_gam_c)**2))
            psnr_l = 10 * np.log10(1. / (mse_l + 1e-10))
            psnr_g = 10 * np.log10(1. / (mse_g + 1e-10))
            ssim_g = _ssim(pg_c, gt_gam_c)
            # Compute LPIPS on the full stitched canvas (not per-tile average)
            pg_lpips = torch.from_numpy(pg_c[None, None]).float().expand(-1,3,-1,-1).to(dev) * 2 - 1
            gt_lpips = torch.from_numpy(gt_gam_c[None, None]).float().expand(-1,3,-1,-1).to(dev) * 2 - 1
            with torch.no_grad():
                lpips_g = float(lp_fn(pg_lpips, gt_lpips).item())

            acc[label]['psnr_lin'].append(float(psnr_l))
            acc[label]['psnr_gam'].append(float(psnr_g))
            acc[label]['ssim_gam'].append(ssim_g)
            acc[label]['lpips_gam'].append(lpips_g)
            row[f'{label}_psnr_lin'] = f'{psnr_l:.4f}'
            row[f'{label}_psnr_gam'] = f'{psnr_g:.4f}'
            row[f'{label}_ssim_gam'] = f'{ssim_g:.4f}'
            row[f'{label}_lpips_gam'] = f'{lpips_g:.4f}'

        rows.append(row)

    return acc, rows

# ── Run evaluations (one model at a time to avoid OOM) ───────────────────────
# Pre-load any existing incremental CSV results so partial runs are preserved
def _load_existing_csv(path):
    """Load existing CSV as {label: {metric: float}}."""
    if not os.path.isfile(path): return {}
    acc = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            lbl = row['condition']
            acc[lbl] = {k: [float(row[k])] for k in ('psnr_lin','psnr_gam','ssim_gam','lpips_gam')}
    return acc

acc_new_i2  = _load_existing_csv(os.path.join(OUT_DIR, 'summary_i2-2kfps.csv'))
acc_new_x4k = _load_existing_csv(os.path.join(OUT_DIR, 'summary_x4k1000fps.csv'))
if acc_new_i2:  print(f"  [resume] loaded {len(acc_new_i2)} existing i2-2kfps results")
if acc_new_x4k: print(f"  [resume] loaded {len(acc_new_x4k)} existing X4K results")

# ── i2-2kfps evaluation ───────────────────────────────────────────────────────
if not args.no_i22kfps and os.path.isdir(args.test_root):
    loader_i2, n_i2 = make_mono_loader(args.test_root)
    win_desc = 'sliding' if args.sliding_window else 'first-window'
    print(f"\n{'─'*72}")
    print(f"  Dataset : i2-2kfps  |  {n_i2} samples  |  {win_desc}")
    print(f"  Device  : {device}")
    print(f"{'─'*72}")

    for label, loader_fn, out_type, inp_type, _pm, _gf in ALL_RUNS:
        if ONLY_LABELS and label not in ONLY_LABELS:
            print(f"  [skip] {label}"); continue
        print(f"\n  [{label}]  loading…")
        model = loader_fn().to(device); model.eval()
        acc = {'psnr_lin':[], 'psnr_gam':[], 'ssim_gam':[], 'lpips_gam':[]}

        for bi, batch in enumerate(tqdm(loader_i2, desc=f'  {label} i2-2kfps')):
            if args.eval_batches > 0 and bi >= args.eval_batches:
                break
            spad      = batch['spad_mono_seq'].to(device)
            gt_s      = batch['target_s'].unsqueeze(1).to(device)
            pct99_t   = batch['pct99'].to(device)
            rgb_np    = batch['clean_rgb_seq'][0].cpu().numpy()   # (T,3,H,W)
            alpha_val = batch['alpha'][0].item()
            p99       = pct99_t[0].item()

            gt_01  = _to_01(gt_s, p99)
            gt_gam = _gam(gt_01)
            gt_np  = gt_gam[0, 0].cpu().numpy()

            if inp_type == 'rggb':
                rgb_BTHW3 = rgb_np.transpose(0, 2, 3, 1)[np.newaxis]  # (1,T,H,W,3)
                rggb = sim_rggb(rgb_BTHW3, alpha_val)                   # (T,H,W)
                inp  = torch.from_numpy(rggb[np.newaxis]).to(device)    # (1,T,H,W)
            else:
                inp = spad

            pred_01, pred_gam = infer(model, inp, out_type, p99, device)
            pred_np = pred_gam[0, 0].cpu().numpy()

            acc['psnr_lin'].append(_psnr(pred_01, gt_01))
            acc['psnr_gam'].append(_psnr(pred_gam, gt_gam))
            acc['ssim_gam'].append(_ssim(pred_np, gt_np))
            acc['lpips_gam'].append(_lpips(pred_gam, gt_gam, lpips_fn))

        means = {k: float(np.mean(v)) for k, v in acc.items() if v}
        print(f"    PSNRl={means.get('psnr_lin', float('nan')):.4f}  "
              f"PSNRγ={means.get('psnr_gam', float('nan')):.4f}  "
              f"SSIMγ={means.get('ssim_gam', float('nan')):.4f}  "
              f"LPIPSγ={means.get('lpips_gam', float('nan')):.4f}")
        acc_new_i2[label] = acc
        del model; torch.cuda.empty_cache()
        # Incremental save after each model
        with open(os.path.join(OUT_DIR, 'summary_i2-2kfps.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['condition','psnr_lin','psnr_gam','ssim_gam','lpips_gam'])
            w.writeheader()
            for lbl, *_ in ALL_RUNS:
                if lbl not in acc_new_i2 or not acc_new_i2[lbl]['psnr_gam']: continue
                a = acc_new_i2[lbl]
                w.writerow({'condition': lbl,
                            'psnr_lin':  f"{np.mean(a['psnr_lin']):.4f}",
                            'psnr_gam':  f"{np.mean(a['psnr_gam']):.4f}",
                            'ssim_gam':  f"{np.mean(a['ssim_gam']):.4f}",
                            'lpips_gam': f"{np.mean(a['lpips_gam']):.4f}"})

# ── X4K evaluation ────────────────────────────────────────────────────────────
if not args.no_x4k and os.path.isdir(args.x4k_root):
    ldr_x4k, ds_x4k = make_x4k_loader(args.x4k_root, args.x4k_tile)
    H, W     = ds_x4k.H, ds_x4k.W
    n_tiles  = ds_x4k.n_tiles
    smap     = ds_x4k.stitch_map
    n_scenes = len(ds_x4k) // n_tiles
    lp_x4k  = lpips_lib.LPIPS(net='alex').to(x4k_dev).eval()

    win_desc = 'sliding' if args.sliding_window else 'first-window'
    print(f"\n{'─'*72}")
    print(f"  Dataset : X4K  |  {n_scenes} scenes × {n_tiles} tiles  |  {win_desc}")
    print(f"  Device  : {x4k_dev}")
    print(f"{'─'*72}")

    for label, loader_fn, out_type, inp_type, _pm, _gf in ALL_RUNS:
        if ONLY_LABELS and label not in ONLY_LABELS:
            print(f"  [skip] {label}"); continue
        print(f"\n  [{label}]  loading…")
        model     = loader_fn().to(x4k_dev); model.eval()
        acc       = {'psnr_lin':[], 'psnr_gam':[], 'ssim_gam':[], 'lpips_gam':[]}
        data_iter = iter(ldr_x4k)

        for si in tqdm(range(n_scenes), desc=f'  {label} X4K'):
            tile_batches = [next(data_iter) for _ in range(n_tiles)]
            p99       = tile_batches[0]['pct99'][0].item()
            alpha_val = tile_batches[0]['alpha'][0].item()

            gt_gam_c = np.zeros((H, W), np.float32)
            gt_lin_c = np.zeros((H, W), np.float32)
            for ti, batch in enumerate(tile_batches):
                cy0, cy1, cx0, cx1, ty0, ty1, tx0, tx1 = smap[ti]
                gt_t = batch['target_s'].unsqueeze(1).to(x4k_dev)
                g01  = _to_01(gt_t, p99); gg = _gam(g01)
                gt_lin_c[cy0:cy1, cx0:cx1] = g01[0,0,ty0:ty1,tx0:tx1].cpu().numpy()
                gt_gam_c[cy0:cy1, cx0:cx1] = gg [0,0,ty0:ty1,tx0:tx1].cpu().numpy()

            pg_c = np.zeros((H, W), np.float32)
            pl_c = np.zeros((H, W), np.float32)
            for ti, batch in enumerate(tile_batches):
                cy0, cy1, cx0, cx1, ty0, ty1, tx0, tx1 = smap[ti]
                spad = batch['spad_mono_seq'].to(x4k_dev)
                if inp_type == 'rggb':
                    rgb_np    = batch['clean_rgb_seq'][0].cpu().numpy()   # (T,3,H,W)
                    rgb_BTHW3 = rgb_np.transpose(0,2,3,1)[np.newaxis]     # (1,T,H,W,3)
                    rggb      = sim_rggb(rgb_BTHW3, alpha_val)             # (T,H,W)
                    inp       = torch.from_numpy(rggb[np.newaxis]).to(x4k_dev)
                else:
                    inp = spad

                p01, pgam = infer(model, inp, out_type, p99, x4k_dev)
                pl_c[cy0:cy1, cx0:cx1] = p01 [0,0,ty0:ty1,tx0:tx1].cpu().numpy()
                pg_c[cy0:cy1, cx0:cx1] = pgam[0,0,ty0:ty1,tx0:tx1].cpu().numpy()

            mse_l  = float(np.mean((pl_c - gt_lin_c)**2))
            mse_g  = float(np.mean((pg_c - gt_gam_c)**2))
            psnr_l = 10 * np.log10(1. / (mse_l + 1e-10))
            psnr_g = 10 * np.log10(1. / (mse_g + 1e-10))
            ssim_g = _ssim(pg_c, gt_gam_c)
            # Compute LPIPS on the full stitched canvas (not per-tile average)
            pg_lpips = torch.from_numpy(pg_c[None, None]).float().expand(-1,3,-1,-1).to(x4k_dev) * 2 - 1
            gt_lpips = torch.from_numpy(gt_gam_c[None, None]).float().expand(-1,3,-1,-1).to(x4k_dev) * 2 - 1
            with torch.no_grad():
                lpips_g = float(lp_x4k(pg_lpips, gt_lpips).item())

            acc['psnr_lin'].append(float(psnr_l))
            acc['psnr_gam'].append(float(psnr_g))
            acc['ssim_gam'].append(ssim_g)
            acc['lpips_gam'].append(lpips_g)

        means = {k: float(np.mean(v)) for k, v in acc.items() if v}
        print(f"    PSNRl={means.get('psnr_lin', float('nan')):.4f}  "
              f"PSNRγ={means.get('psnr_gam', float('nan')):.4f}  "
              f"SSIMγ={means.get('ssim_gam', float('nan')):.4f}  "
              f"LPIPSγ={means.get('lpips_gam', float('nan')):.4f}")
        acc_new_x4k[label] = acc
        del model; torch.cuda.empty_cache()
        # Incremental save after each model
        with open(os.path.join(OUT_DIR, 'summary_x4k1000fps.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['condition','psnr_lin','psnr_gam','ssim_gam','lpips_gam'])
            w.writeheader()
            for lbl, *_ in ALL_RUNS:
                if lbl not in acc_new_x4k or not acc_new_x4k[lbl]['psnr_gam']: continue
                a = acc_new_x4k[lbl]
                w.writerow({'condition': lbl,
                            'psnr_lin':  f"{np.mean(a['psnr_lin']):.4f}",
                            'psnr_gam':  f"{np.mean(a['psnr_gam']):.4f}",
                            'ssim_gam':  f"{np.mean(a['ssim_gam']):.4f}",
                            'lpips_gam': f"{np.mean(a['lpips_gam']):.4f}"})

# ── Params for old ablation_v17 runs ─────────────────────────────────────────
OLD_ORDER = [
    ('L_single_frame',    'single_frame'),
    ('A_no_align',        'no_align'),
    ('J_spynet_dcn',      'spynet_dcn'),
    ('N_cascading_dcn',   'cascading_dcn'),
    ('K_d0_dcn_h2',       'dcn_d0'),
    ('K_d1_dcn_h4',       'dcn_d1'),
    ('K_d2_dcn_h8',       'dcn_d2'),
    ('K_d3_dcn_h16',      'dcn_d3'),
    ('S_shift_net',       'shift_net'),
    ('C_oracle_raft',     'oracle_flow'),
    ('K_d1_rggb',         'dcn_d1 rggb'),
    ('K_d1_rggb_rgb',     'dcn_d1 rggb→rgb'),
    ('QUIVER_v17sim',     'QUIVER'),
]

print("\nComputing params/GFLOPs for baseline ablation_v17 runs…")
v17_old_ckpts = {
    'L_single_frame':  ('single_frame',          os.path.join(ROOT,'runs/ablation_v17/L_single_frame/best.pth')),
    'A_no_align':      ('no_align',               os.path.join(ROOT,'runs/ablation_v17/A_no_align/best.pth')),
    'K_d0_dcn_h2':     ('dcn_d0',                os.path.join(ROOT,'runs/ablation_v17/K_d0_dcn_h2/best.pth')),
    'K_d1_dcn_h4':     ('dcn_d1',                os.path.join(ROOT,'runs/ablation_v17/K_d1_dcn_h4/best.pth')),
    'K_d2_dcn_h8':     ('dcn_d2',                os.path.join(ROOT,'runs/ablation_v17/K_d2_dcn_h8/best.pth')),
    'K_d3_dcn_h16':    ('dcn_d3',                os.path.join(ROOT,'runs/ablation_v17/K_d3_dcn_h16/best.pth')),
    'C_oracle_raft':   ('oracle_flow',            os.path.join(ROOT,'runs/ablation_v17/C_oracle_raft/best.pth')),
}
for lbl, (mode, ckpt_path) in v17_old_ckpts.items():
    if lbl in PARAM_INFO: continue
    if not os.path.isfile(ckpt_path): PARAM_INFO[lbl] = (float('nan'), float('nan')); continue
    try:
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        m  = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2, mode=mode).cpu(); m.eval()
        m.load_state_dict(ck['model'])
        pm, gf = model_info(m, torch.zeros(1, SEQ, 256, 256))
        PARAM_INFO[lbl] = (pm, gf)
        print(f"  {lbl:<28} {pm:.2f}M  " + (f"{gf:.1f}GF" if not math.isnan(gf) else "GF=N/A"))
    except Exception as e:
        print(f"  [error] {lbl}: {e}"); PARAM_INFO[lbl] = (float('nan'), float('nan'))

# ── Load existing results & print combined table ──────────────────────────────
def load_csv(path):
    if not os.path.isfile(path): return {}
    with open(path) as f:
        return {r['condition']: r for r in csv.DictReader(f)}

old_i2  = load_csv(OLD_I2_CSV)
old_x4k = load_csv(OLD_X4K_CSV)

def avg(acc, lbl, key):
    if lbl not in acc or not acc[lbl][key]: return float('nan')
    return float(np.mean(acc[lbl][key]))

def row_from_new(acc, lbl):
    return {k: avg(acc, lbl, k)
            for k in ('psnr_lin','psnr_gam','ssim_gam','lpips_gam')}

def row_from_old(d, lbl):
    if lbl not in d: return None
    return {k: float(d[lbl][k]) for k in ('psnr_lin','psnr_gam','ssim_gam','lpips_gam')}

W0=22; W1=7; W2=7
hdr = (f"{'Condition':<{W0}} {'Params':>{W1}} {'GFLOPs':>{W2}} "
       f"{'i2 PSNRl':>9} {'i2 PSNRγ':>9} {'i2 SSIMγ':>8} {'i2 LPIPSγ':>9} "
       f"{'X4 PSNRl':>9} {'X4 PSNRγ':>9} {'X4 SSIMγ':>8} {'X4 LPIPSγ':>9}")
SEP = '─' * len(hdr)

_tbl_tag = 'Sliding-Window' if args.sliding_window else 'First-Window'
print(f"\n{'='*len(hdr)}")
print(f"  COMBINED EVALUATION TABLE  ({_tbl_tag}, i2-2kfps | X4K 15 scenes)")
print(f"{'─'*len(hdr)}")
print(hdr); print('='*len(hdr))

new_labels = {lbl for lbl, *_ in ALL_RUNS}

for lbl, mode_desc in OLD_ORDER:
    pm, gf = PARAM_INFO.get(lbl, (float('nan'), float('nan')))
    pm_s = f'{pm:.2f}M' if not math.isnan(pm) else '   N/A'
    gf_s = f'{gf:.1f}'  if not math.isnan(gf) else '  N/A'

    if lbl in new_labels:
        ri2 = row_from_new(acc_new_i2,  lbl)
        rx4 = row_from_new(acc_new_x4k, lbl)
    else:
        ri2 = row_from_old(old_i2,  lbl)
        rx4 = row_from_old(old_x4k, lbl)

    def v(d, k): return float(d[k]) if d and k in d else float('nan')
    def f4(x):   return f'{x:9.4f}' if not math.isnan(x) else '       N/A'

    print(f"{lbl:<{W0}} {pm_s:>{W1}} {gf_s:>{W2}} "
          f"{f4(v(ri2,'psnr_lin'))} {f4(v(ri2,'psnr_gam'))} "
          f"{f4(v(ri2,'ssim_gam'))} {f4(v(ri2,'lpips_gam'))} "
          f"{f4(v(rx4,'psnr_lin'))} {f4(v(rx4,'psnr_gam'))} "
          f"{f4(v(rx4,'ssim_gam'))} {f4(v(rx4,'lpips_gam'))}")

print('='*len(hdr))
print(f"\nResults saved to {OUT_DIR}/")

# ── Write combined CSV merging v17 + new results ──────────────────────────────
COMBINED_DIR = os.path.join(ROOT, f'runs/test_results_combined_{_tag}')
os.makedirs(COMBINED_DIR, exist_ok=True)

def _write_combined_csv(path, old_d, new_acc):
    rows = []
    for lbl, _ in OLD_ORDER:
        if lbl in new_labels:
            a = new_acc.get(lbl, {})
            if not a or not a.get('psnr_gam'): continue
            rows.append({'condition': lbl,
                         'psnr_lin':  f"{np.mean(a['psnr_lin']):.4f}",
                         'psnr_gam':  f"{np.mean(a['psnr_gam']):.4f}",
                         'ssim_gam':  f"{np.mean(a['ssim_gam']):.4f}",
                         'lpips_gam': f"{np.mean(a['lpips_gam']):.4f}"})
        else:
            if lbl not in old_d: continue
            rows.append({'condition': lbl, **{k: old_d[lbl][k]
                         for k in ('psnr_lin','psnr_gam','ssim_gam','lpips_gam')}})
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['condition','psnr_lin','psnr_gam','ssim_gam','lpips_gam'])
        w.writeheader(); w.writerows(rows)
    print(f"  wrote {path}")

old_i2_d  = load_csv(OLD_I2_CSV)
old_x4k_d = load_csv(OLD_X4K_CSV)
_write_combined_csv(os.path.join(COMBINED_DIR, 'summary_i2-2kfps.csv'),  old_i2_d,  acc_new_i2)
_write_combined_csv(os.path.join(COMBINED_DIR, 'summary_x4k1000fps.csv'), old_x4k_d, acc_new_x4k)
print(f"Combined CSVs → {COMBINED_DIR}/")
print("Done.")
