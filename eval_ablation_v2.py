#!/usr/bin/env python3
"""
Ablation test-set evaluation  (v2: A / C / D / J / K_d0–K_d3)
────────────────────────────────────────────────────────────────
Models evaluated:
  A  no_align              (v7 checkpoint)
  C  raft_dcn  (oracle)    (v7 checkpoint,  needs clean RGB)
  D  dcn_raw               (v7 checkpoint)
  J  predenoise_spynet_dcn (v9 checkpoint)
  K0-K3 deep_dcn d0-d3     (v10 checkpoints)

Settings:
  - Native 512×512 evaluation (square-cropped from 1024×512 raw)
  - Metrics: PSNR, SSIM, LPIPS (linear + gamma-corrected)
  - Offset/flow HSV diagrams saved per-scene
  - summary.csv + per_window.csv written to OUT_DIR

Usage:
  python eval_ablation_v2.py [--device cuda:0]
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
p.add_argument('--device', default='cuda:0')
p.add_argument('--out_dir', default='')
args = p.parse_args()

DEVICE    = torch.device(args.device)
ROOT      = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
OUT_DIR   = args.out_dir or os.path.join(ROOT, 'runs', 'test_results_v2')

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load training modules (separate namespaces) ────────────────────────────────
def _load_mod(name, rel_path):
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing training modules…")
v7  = _load_mod('v7',  'train_ablation_v7.py')
v9  = _load_mod('v9',  'train_ablation_v9.py')
v10 = _load_mod('v10', 'train_ablation_v10.py')
print("  done.")

SEQ_LEN    = v7.SEQ_LEN       # 11
CENTER     = v7.HALF_WIN       # 5
PPP        = v7.PPP            # 3.25
BINS       = v7.BINS           # 7
PREFER_T   = CENTER - 1        # 4  – immediate left neighbour
NBR_ORDER  = [t for t in range(SEQ_LEN) if t != CENTER]
PREFER_IDX = NBR_ORDER.index(PREFER_T)   # index in flows tensor

# ── Model registry ─────────────────────────────────────────────────────────────
#  (label, module, align_mode, align_depth, checkpoint, needs_clean_rgb)
MODELS = [
    ('A_no_align',    v7,  'no_align',              0, f'{ROOT}/runs/v7_A_no_align/best_model.pth',               False),
    ('C_raft_dcn',    v7,  'raft_dcn',              0, f'{ROOT}/runs/v7_C_raft_dcn/best_model.pth',               True ),
    ('D_dcn_raw',     v7,  'dcn_raw',               0, f'{ROOT}/runs/v7_D_dcn_raw/best_model.pth',                False),
    ('J_spynet',      v9,  'predenoise_spynet_dcn', 0, f'{ROOT}/runs/v9_J_predenoise_spynet_dcn/best_model.pth', False),
    ('K_d0',          v10, 'deep_dcn',              0, f'{ROOT}/runs/v10_K_deep_dcn_d0/best_model.pth',           False),
    ('K_d1',          v10, 'deep_dcn',              1, f'{ROOT}/runs/v10_K_deep_dcn_d1/best_model.pth',           False),
    ('K_d2',          v10, 'deep_dcn',              2, f'{ROOT}/runs/v10_K_deep_dcn_d2/best_model.pth',           False),
    ('K_d3',          v10, 'deep_dcn',              3, f'{ROOT}/runs/v10_K_deep_dcn_d3/best_model.pth',           False),
]

# ── Load models ─────────────────────────────────────────────────────────────────
def _build_model(entry):
    label, mod, mode, depth, ckpt, _ = entry
    if mod is v7:
        m = mod.QuantaMonoNet(align_mode=mode, base_c=32, n_blocks=2, n_fpm=2)
    elif mod is v9:
        m = mod.QuantaMonoNet(align_mode=mode, base_c=32, n_blocks=2, n_fpm=2)
    else:  # v10
        m = mod.QuantaMonoNet(align_mode=mode, base_c=32, n_blocks=2, n_fpm=2, align_depth=depth)
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    m.load_state_dict(state['model'])
    m.eval().to(DEVICE)
    return m

print("Loading checkpoints…")
nets = {}
for entry in MODELS:
    nets[entry[0]] = _build_model(entry)
    e = torch.load(entry[4], map_location='cpu', weights_only=True)
    print(f"  ✓ {entry[0]:18s}  epoch={e.get('epoch','?')}  "
          f"best_psnr={e.get('best_psnr', float('nan')):.3f}")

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

# ── Offset / flow extraction ────────────────────────────────────────────────────
@torch.no_grad()
def _encode_feats(model, spad_t: torch.Tensor):
    """Run shared per-frame encoder → (raw_pus_list, feat_list) at H/2."""
    raws, feats = [], []
    for t in range(SEQ_LEN):
        raw  = model.pus(spad_t[:, t].unsqueeze(1))
        feat = model.fpm(model.stem_conv(raw))
        raws.append(raw); feats.append(feat)
    return raws, feats

@torch.no_grad()
def offset_C_raft(model_C, rgb_t: torch.Tensor) -> tuple:
    """Oracle RAFT flow for PREFER_T neighbour → (dy, dx) at full H×W."""
    flows = v7._raft_flows(model_C.fusion_block._raft, rgb_t, CENTER)
    # flows: (B, T-1, 2, H, W);  channel 0 = dy, 1 = dx
    f = flows[0, PREFER_IDX].float().cpu().numpy()
    return f[0], f[1]

@torch.no_grad()
def offset_D_dcn(model_D, feats: list) -> tuple:
    """Raw DCN offset for PREFER_T neighbour → mean (dy, dx) at H/2."""
    ctr = feats[CENTER]; nbr = feats[PREFER_T]
    off, _ = model_D.fusion_block._offset_mask(nbr, ctr)
    o    = off[0].float().cpu().numpy()            # (2*dg*K, H/2, W/2)
    half = o.shape[0] // 2
    return o[:half].mean(0), o[half:].mean(0)

@torch.no_grad()
def offset_J_spynet(model_J, spad_t: torch.Tensor) -> tuple:
    """SPyNet flow for PREFER_T neighbour → (dy, dx) at full H×W."""
    fb = model_J.fusion_block
    denoised = [fb.denoiser(spad_t[:, t].unsqueeze(1)) for t in range(SEQ_LEN)]
    flows    = fb._compute_flows(denoised)          # (B, T-1, 2, H, W)
    f        = flows[0, PREFER_IDX].float().cpu().numpy()
    return f[0], f[1]

@torch.no_grad()
def offset_K_deep(model_K, spad_t: torch.Tensor) -> tuple:
    """Deep DCN offset at model's align_depth → mean (dy, dx)."""
    depth = model_K.align_depth
    feats = []
    for t in range(SEQ_LEN):
        raw = model_K.pus(spad_t[:, t].unsqueeze(1))
        f   = model_K.fpm(model_K.stem_conv(raw))
        if depth >= 1: f, _ = model_K.down1(f)
        if depth >= 2: f, _ = model_K.down2(f)
        if depth >= 3: f, _ = model_K.down3(f)
        feats.append(f)
    ctr = feats[CENTER]; nbr = feats[PREFER_T]
    off, _ = model_K.fusion_block._offset_mask(nbr, ctr)
    o    = off[0].float().cpu().numpy()
    half = o.shape[0] // 2
    return o[:half].mean(0), o[half:].mean(0)

# ── HSV flow/offset visualizer ─────────────────────────────────────────────────
def hsv_flow(dy: np.ndarray, dx: np.ndarray, p99: float, out_hw: tuple) -> np.ndarray:
    dy_r = cv2.resize(dy.astype(np.float32), (out_hw[1], out_hw[0]),
                      interpolation=cv2.INTER_LINEAR)
    dx_r = cv2.resize(dx.astype(np.float32), (out_hw[1], out_hw[0]),
                      interpolation=cv2.INTER_LINEAR)
    mag, ang = cv2.cartToPolar(dx_r, dy_r)
    mag_n = np.clip(mag / (p99 + 1e-6), 0, 1)
    hsv        = np.zeros((*dy_r.shape, 3), np.uint8)
    hsv[..., 0] = np.uint8(ang * 90.0 / np.pi)   # hue = direction
    hsv[..., 1] = 255                              # full saturation
    hsv[..., 2] = np.uint8(mag_n * 255)            # value = magnitude
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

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
labels   = [e[0] for e in MODELS]
all_res  = {lbl: {'psnr':[], 'ssim':[], 'lpips':[],
                  'psnr_g':[], 'ssim_g':[], 'lpips_g':[]}
            for lbl in labels}
per_rows = []

scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes  →  results in {OUT_DIR}\n")

for scene in tqdm(scenes, desc='Scenes'):
    sdir  = os.path.join(TEST_ROOT, scene)
    pngs  = sorted(f for f in os.listdir(sdir) if f.lower().endswith('.png'))
    wins  = [pngs[i:i+SEQ_LEN]
             for i in range(0, len(pngs) - SEQ_LEN + 1, SEQ_LEN)]

    for w_idx, window in enumerate(wins):
        if len(window) < SEQ_LEN:
            continue

        seq     = np.stack([load_img_512(os.path.join(sdir, f)) for f in window])
        T, H, W, _ = seq.shape

        sim     = v7.simulate_mono(seq, PPP, BINS, CENTER)
        spad_np = sim['spad_mono_seq']   # (T, H, W)
        pct99   = sim['pct99']

        spad_t  = torch.from_numpy(spad_np).unsqueeze(0).to(DEVICE)      # (1,T,H,W)
        rgb_t   = torch.from_numpy(seq.transpose(0,3,1,2)
                                   .astype(np.float32)).unsqueeze(0).to(DEVICE)
        gt_t    = torch.from_numpy(sim['target_scaled']
                                   ).unsqueeze(0).unsqueeze(0).to(DEVICE) # (1,1,H,W)
        gt_01   = torch.clamp(gt_t / (pct99 + 1e-8), 0, 1).float()

        # ── Model inference ───────────────────────────────────────────────────
        preds_np = {}
        win_row  = {'scene': scene, 'window': w_idx}

        for label, mod, mode, depth, ckpt, needs_rgb in MODELS:
            model = nets[label]
            with torch.no_grad(), torch.amp.autocast('cuda'):
                kw = dict(clean_rgb=rgb_t) if needs_rgb else {}
                pred, _ = model(spad_t, **kw)

            pred_01  = torch.clamp(pred / (pct99 + 1e-8), 0, 1).float()
            pred_np  = pred_01[0, 0].cpu().numpy()
            gt_np    = gt_01[0, 0].cpu().numpy()
            preds_np[label] = pred_np

            # Linear metrics
            ps = metric_psnr(pred_01, gt_01)
            ss = metric_ssim(pred_np, gt_np)
            ls = metric_lpips(pred_01, gt_01)
            all_res[label]['psnr'].append(ps)
            all_res[label]['ssim'].append(ss)
            all_res[label]['lpips'].append(ls)

            # Gamma-corrected metrics (^1/2.2)
            pg = pred_01 ** (1 / 2.2)
            gg = gt_01   ** (1 / 2.2)
            pg_np = pg[0, 0].cpu().numpy()
            gg_np = gg[0, 0].cpu().numpy()
            psg = metric_psnr(pg, gg)
            ssg = metric_ssim(pg_np, gg_np)
            lsg = metric_lpips(pg, gg)
            all_res[label]['psnr_g'].append(psg)
            all_res[label]['ssim_g'].append(ssg)
            all_res[label]['lpips_g'].append(lsg)

            win_row[f'{label}_psnr']    = f'{ps:.4f}'
            win_row[f'{label}_ssim']    = f'{ss:.4f}'
            win_row[f'{label}_lpips']   = f'{ls:.4f}'
            win_row[f'{label}_psnr_g']  = f'{psg:.4f}'
            win_row[f'{label}_ssim_g']  = f'{ssg:.4f}'
            win_row[f'{label}_lpips_g'] = f'{lsg:.4f}'

        per_rows.append(win_row)

        # ── Offset / flow extraction ──────────────────────────────────────────
        _, feats_D          = _encode_feats(nets['D_dcn_raw'],  spad_t)
        dy_C, dx_C          = offset_C_raft(nets['C_raft_dcn'], rgb_t)
        dy_D, dx_D          = offset_D_dcn(nets['D_dcn_raw'],   feats_D)
        dy_J, dx_J          = offset_J_spynet(nets['J_spynet'], spad_t)
        dy_K0, dx_K0        = offset_K_deep(nets['K_d0'],       spad_t)
        dy_K1, dx_K1        = offset_K_deep(nets['K_d1'],       spad_t)
        dy_K2, dx_K2        = offset_K_deep(nets['K_d2'],       spad_t)
        dy_K3, dx_K3        = offset_K_deep(nets['K_d3'],       spad_t)

        # Shared p99 scale (fair comparison across all offset types)
        all_mags = [
            np.sqrt(dy_C**2 + dx_C**2),
            np.sqrt(dy_D**2 + dx_D**2),
            np.sqrt(dy_J**2 + dx_J**2),
            np.sqrt(dy_K0**2 + dx_K0**2),
            np.sqrt(dy_K1**2 + dx_K1**2),
            np.sqrt(dy_K2**2 + dx_K2**2),
            np.sqrt(dy_K3**2 + dx_K3**2),
        ]
        p99_off = float(np.percentile(
            np.concatenate([m.ravel() for m in all_mags]), 99))
        hw = (H, W)

        def off_viz(dy, dx, label_str):
            return add_label(hsv_flow(dy, dx, p99_off, hw), label_str)

        # ── Visualization panel (2 rows) ──────────────────────────────────────
        r    = all_res  # alias for PSNR labels
        spad_c = np.clip(spad_np[CENTER], 0, 1)
        gt_c   = gt_01[0, 0].cpu().numpy()
        blank  = np.zeros((H, W, 3), np.uint8)

        def pred_panel(lbl):
            return add_label(u8(preds_np[lbl]), lbl,
                             r[lbl]['psnr'][-1])

        row1 = hstack([
            add_label(u8(spad_c), 'SPAD'),
            pred_panel('A_no_align'),
            pred_panel('C_raft_dcn'),
            pred_panel('D_dcn_raw'),
            pred_panel('J_spynet'),
            pred_panel('K_d0'),
            pred_panel('K_d1'),
            pred_panel('K_d2'),
            pred_panel('K_d3'),
            add_label(u8(gt_c), 'GT'),
        ])
        row2 = hstack([
            blank,
            blank,
            off_viz(dy_C,  dx_C,  f'C RAFT  p99={p99_off:.1f}px'),
            off_viz(dy_D,  dx_D,  'D DCN raw'),
            off_viz(dy_J,  dx_J,  'J SPyNet'),
            off_viz(dy_K0, dx_K0, 'K_d0 h/2'),
            off_viz(dy_K1, dx_K1, 'K_d1 h/4'),
            off_viz(dy_K2, dx_K2, 'K_d2 h/8'),
            off_viz(dy_K3, dx_K3, 'K_d3 h/16'),
            blank,
        ])
        sep_h = np.full((4, row1.shape[1], 3), 25, np.uint8)
        panel = np.concatenate([row1, sep_h, row2], axis=0)

        fname = f"{scene}_w{w_idx:02d}.png"
        cv2.imwrite(os.path.join(OUT_DIR, fname),
                    cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

# ── Summary table ───────────────────────────────────────────────────────────────
n_wins = len(per_rows)
print(f"\n{'='*116}")
print(f"{'Condition':<20}  {'--- Linear ---':^32}   |   {'--- Gamma 1/2.2 ---':^32}   ({n_wins} windows)")
print(f"{'':20}  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}       |   {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print('='*116)
csv_rows = []
for lbl in labels:
    r  = all_res[lbl]
    mp, ms, ml = np.mean(r['psnr']), np.mean(r['ssim']), np.mean(r['lpips'])
    gp, gs, gl = np.mean(r['psnr_g']), np.mean(r['ssim_g']), np.mean(r['lpips_g'])
    print(f"{lbl:<20}  {mp:>8.4f} {ms:>8.4f} {ml:>8.4f}       |   {gp:>8.4f} {gs:>8.4f} {gl:>8.4f}")
    csv_rows.append({'condition': lbl,
                     'psnr': mp, 'ssim': ms, 'lpips': ml,
                     'psnr_gamma': gp, 'ssim_gamma': gs, 'lpips_gamma': gl})
print('='*116)

# ── Write CSVs ──────────────────────────────────────────────────────────────────
with open(os.path.join(OUT_DIR, 'summary.csv'), 'w', newline='') as f:
    fields = ['condition', 'psnr', 'ssim', 'lpips',
              'psnr_gamma', 'ssim_gamma', 'lpips_gamma']
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader(); w.writerows(csv_rows)

per_fields = ['scene', 'window'] + [
    f'{lbl}_{m}' for lbl in labels
    for m in ['psnr', 'ssim', 'lpips', 'psnr_g', 'ssim_g', 'lpips_g']
]
with open(os.path.join(OUT_DIR, 'per_window.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=per_fields)
    w.writeheader(); w.writerows(per_rows)

print(f"\nDone!  visualizations → {OUT_DIR}/*.png")
print(f"       summary         → {OUT_DIR}/summary.csv")
print(f"       per-window      → {OUT_DIR}/per_window.csv")
