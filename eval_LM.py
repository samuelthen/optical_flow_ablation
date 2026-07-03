#!/usr/bin/env python3
"""
eval_LM.py  —  Test-set evaluation for conditions L and M (v12)

Conditions:
  L) single_frame   —  no offset diagram (centre frame only)
  M) joint_dcn      —  joint T-frame DCN; offset extracted via mean of
                        per-group (dy, dx) from the G_total*K*2 offset tensor

Produces:
  runs/test_results_LM/summary.csv
  runs/test_results_LM/per_window.csv
  runs/test_results_LM/<scene>_w<N>.png   (pred panel + offset row for M)
"""

import os, sys, math, csv, argparse, importlib.util
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from tqdm import tqdm

p = argparse.ArgumentParser()
p.add_argument('--device', default='cuda:0')
p.add_argument('--out_dir', default='')
args = p.parse_args()

DEVICE   = torch.device(args.device)
ROOT     = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
OUT_DIR  = args.out_dir or os.path.join(ROOT, 'runs', 'test_results_LM')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Import v12 ─────────────────────────────────────────────────────────────────
def _load_mod(name, rel_path):
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

print("Importing v12…")
v12 = _load_mod('v12', 'train_ablation_v12.py')
print("  done.")

SEQ_LEN  = v12.SEQ_LEN   # 11
CENTER   = v12.HALF_WIN   # 5
PPP      = v12.PPP
BINS     = v12.BINS
NBR_ORDER  = [t for t in range(SEQ_LEN) if t != CENTER]
PREFER_IDX = NBR_ORDER.index(CENTER - 1)   # immediate left neighbour

# ── Model entries ──────────────────────────────────────────────────────────────
MODELS = [
    ('L_single_frame', 'single_frame', f'{ROOT}/runs/v12_L_single_frame/best_model.pth'),
    ('M_joint_dcn',    'joint_dcn',    f'{ROOT}/runs/v12_M_joint_dcn/best_model.pth'),
]

def _build(mode, ckpt):
    m = v12.QuantaMonoNet(align_mode=mode, base_c=32, n_blocks=2, n_fpm=2)
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    m.load_state_dict(state['model'])
    m.eval().to(DEVICE)
    return m

print("Loading checkpoints…")
nets = {}
for label, mode, ckpt in MODELS:
    nets[label] = _build(mode, ckpt)
    e = torch.load(ckpt, map_location='cpu', weights_only=True)
    print(f"  ✓ {label:20s} epoch={e.get('epoch','?')}  "
          f"best_psnr={e.get('best_psnr', float('nan')):.3f}")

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
    p2 = pred_t.expand(-1, 3, -1, -1) * 2 - 1
    g2 = gt_t.expand(-1, 3, -1, -1)   * 2 - 1
    with torch.no_grad():
        return float(lpips_fn(p2.float(), g2.float()).item())

# ── Image loading (native 512×512) ─────────────────────────────────────────────
def load_img_512(path):
    img = Image.open(path).convert('RGB')
    w, h = img.size
    sq   = min(h, w)
    img  = img.crop(((w-sq)//2, (h-sq)//2, (w+sq)//2, (h+sq)//2))
    if img.size != (512, 512):
        img = img.resize((512, 512), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0

# ── Offset extraction for M (JointTFrameDCN) ──────────────────────────────────
@torch.no_grad()
def offset_M_joint(model_M, spad_t):
    """Extract mean (dy, dx) for PREFER_T neighbour from joint offset tensor."""
    fb = model_M.fusion_block
    raw_pus_list, feat_list = [], []
    for t in range(SEQ_LEN):
        raw  = model_M.pus(spad_t[:, t].unsqueeze(1))
        feat = model_M.fpm(model_M.stem_conv(raw))
        raw_pus_list.append(raw)
        feat_list.append(feat)

    # joint_fpm: (B, T*c1, H, W) → offset_proj → (B, G_total*K*3, H, W)
    normed    = [fb.norm_fpm(f.permute(0,2,3,1)).permute(0,3,1,2) for f in feat_list]
    joint_fpm = torch.cat(normed, dim=1)
    pred      = fb.offset_proj(joint_fpm)
    G_total, K = fb.G_total, fb.K
    offsets   = pred[:, :G_total * K * 2]   # (B, G*K*2, H, W)

    # Offsets for PREFER_T frame: groups G_pf*PREFER_T … G_pf*(PREFER_T+1)-1
    G_pf    = fb.G_pf
    g_start = G_pf * PREFER_IDX
    g_end   = G_pf * (PREFER_IDX + 1)
    # Each group: K dy + K dx channels
    dy_list, dx_list = [], []
    for g in range(g_start, g_end):
        o_g = offsets[:, g*K*2:(g+1)*K*2]          # (B, K*2, H, W)
        dy_list.append(o_g[:, :K].mean(1))          # (B, H, W)
        dx_list.append(o_g[:, K:].mean(1))
    dy = torch.stack(dy_list, 0).mean(0)[0].float().cpu().numpy()
    dx = torch.stack(dx_list, 0).mean(0)[0].float().cpu().numpy()
    return dy, dx

# ── HSV visualizer ─────────────────────────────────────────────────────────────
def hsv_flow(dy, dx, p99, out_hw):
    dy_r = cv2.resize(dy.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    dx_r = cv2.resize(dx.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    mag, ang = cv2.cartToPolar(dx_r, dy_r)
    hsv = np.zeros((*dy_r.shape, 3), np.uint8)
    hsv[..., 0] = np.uint8(ang * 90.0 / np.pi)
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(np.clip(mag / (p99 + 1e-6), 0, 1) * 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def u8(arr):
    return np.repeat(np.uint8(np.clip(arr, 0, 1) * 255)[..., None], 3, axis=2)

def label(img, txt, psnr=None):
    out = img.copy()
    t   = f"{txt} {psnr:.2f}dB" if psnr is not None else txt
    cv2.putText(out, t, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255,255,255), 1, cv2.LINE_AA)
    return out

def hstack(panels):
    SEP = np.full((panels[0].shape[0], 3, 3), 25, np.uint8)
    out = [panels[0]]
    for panel in panels[1:]:
        out += [SEP, panel]
    return np.concatenate(out, axis=1)

# ── Main loop ──────────────────────────────────────────────────────────────────
lbl_list = [e[0] for e in MODELS]
all_res  = {lb: {'psnr':[], 'ssim':[], 'lpips':[],
                 'psnr_g':[], 'ssim_g':[], 'lpips_g':[]} for lb in lbl_list}
per_rows = []

scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes → {OUT_DIR}\n")

for scene in tqdm(scenes, desc='Scenes'):
    sdir  = os.path.join(TEST_ROOT, scene)
    pngs  = sorted(f for f in os.listdir(sdir) if f.lower().endswith('.png'))
    wins  = [pngs[i:i+SEQ_LEN] for i in range(0, len(pngs)-SEQ_LEN+1, SEQ_LEN)]

    for w_idx, window in enumerate(wins):
        if len(window) < SEQ_LEN:
            continue

        seq     = np.stack([load_img_512(os.path.join(sdir, f)) for f in window])
        T, H, W, _ = seq.shape
        sim     = v12.simulate_mono(seq, PPP, BINS, CENTER)
        spad_np = sim['spad_mono_seq']
        pct99   = sim['pct99']

        spad_t  = torch.from_numpy(spad_np).unsqueeze(0).to(DEVICE)
        gt_t    = torch.from_numpy(sim['target_scaled']).unsqueeze(0).unsqueeze(0).to(DEVICE)
        gt_01   = torch.clamp(gt_t / (pct99 + 1e-8), 0, 1).float()

        preds_np = {}
        win_row  = {'scene': scene, 'window': w_idx}

        for lb, mode, ckpt in MODELS:
            model = nets[lb]
            with torch.no_grad(), torch.amp.autocast('cuda'):
                pred, _ = model(spad_t)

            pred_01 = torch.clamp(pred / (pct99 + 1e-8), 0, 1).float()
            pred_np = pred_01[0, 0].cpu().numpy()
            gt_np   = gt_01[0, 0].cpu().numpy()
            preds_np[lb] = pred_np

            ps = metric_psnr(pred_01, gt_01)
            ss = metric_ssim(pred_np, gt_np)
            ls = metric_lpips(pred_01, gt_01)
            all_res[lb]['psnr'].append(ps); all_res[lb]['ssim'].append(ss); all_res[lb]['lpips'].append(ls)

            pg, gg = pred_01 ** (1/2.2), gt_01 ** (1/2.2)
            psg = metric_psnr(pg, gg)
            ssg = metric_ssim(pg[0,0].cpu().numpy(), gg[0,0].cpu().numpy())
            lsg = metric_lpips(pg, gg)
            all_res[lb]['psnr_g'].append(psg); all_res[lb]['ssim_g'].append(ssg); all_res[lb]['lpips_g'].append(lsg)

            win_row.update({f'{lb}_psnr': f'{ps:.4f}', f'{lb}_ssim': f'{ss:.4f}',
                            f'{lb}_lpips': f'{ls:.4f}', f'{lb}_psnr_g': f'{psg:.4f}',
                            f'{lb}_ssim_g': f'{ssg:.4f}', f'{lb}_lpips_g': f'{lsg:.4f}'})

        per_rows.append(win_row)

        # ── Offset for M ─────────────────────────────────────────────────────
        dy_M, dx_M = offset_M_joint(nets['M_joint_dcn'], spad_t)
        p99_off    = float(np.percentile(np.sqrt(dy_M**2 + dx_M**2), 99))

        # ── Visualization ─────────────────────────────────────────────────────
        spad_c = np.clip(spad_np[CENTER], 0, 1)
        gt_c   = gt_01[0, 0].cpu().numpy()
        blank  = np.zeros((H, W, 3), np.uint8)

        row1 = hstack([
            label(u8(spad_c), 'SPAD'),
            label(u8(preds_np['L_single_frame']), 'L single_frame', all_res['L_single_frame']['psnr'][-1]),
            label(u8(preds_np['M_joint_dcn']),    'M joint_dcn',    all_res['M_joint_dcn']['psnr'][-1]),
            label(u8(gt_c), 'GT'),
        ])
        row2 = hstack([
            blank,
            blank,
            label(hsv_flow(dy_M, dx_M, p99_off, (H,W)), f'M offset p99={p99_off:.1f}px'),
            blank,
        ])
        sep_h = np.full((4, row1.shape[1], 3), 25, np.uint8)
        panel = np.concatenate([row1, sep_h, row2], axis=0)

        cv2.imwrite(os.path.join(OUT_DIR, f"{scene}_w{w_idx:02d}.png"),
                    cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

# ── Summary ────────────────────────────────────────────────────────────────────
n = len(per_rows)
print(f"\n{'='*100}")
print(f"{'Condition':<22}  {'--- Linear ---':^32}   |   {'--- Gamma 1/2.2 ---':^32}   ({n} windows)")
print(f"{'':22}  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}       |   {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print('='*100)
csv_rows = []
for lb in lbl_list:
    r = all_res[lb]
    mp, ms, ml = np.mean(r['psnr']), np.mean(r['ssim']), np.mean(r['lpips'])
    gp, gs, gl = np.mean(r['psnr_g']), np.mean(r['ssim_g']), np.mean(r['lpips_g'])
    print(f"{lb:<22}  {mp:>8.4f} {ms:>8.4f} {ml:>8.4f}       |   {gp:>8.4f} {gs:>8.4f} {gl:>8.4f}")
    csv_rows.append({'condition': lb, 'psnr': mp, 'ssim': ms, 'lpips': ml,
                     'psnr_gamma': gp, 'ssim_gamma': gs, 'lpips_gamma': gl})
print('='*100)

with open(os.path.join(OUT_DIR, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['condition','psnr','ssim','lpips',
                                      'psnr_gamma','ssim_gamma','lpips_gamma'])
    w.writeheader(); w.writerows(csv_rows)

per_fields = ['scene','window'] + [f'{lb}_{m}' for lb in lbl_list
              for m in ['psnr','ssim','lpips','psnr_g','ssim_g','lpips_g']]
with open(os.path.join(OUT_DIR, 'per_window.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=per_fields)
    w.writeheader(); w.writerows(per_rows)

print(f"\nDone!  {OUT_DIR}/")
