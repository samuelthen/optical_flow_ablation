#!/usr/bin/env python3
"""
Full test-set evaluation for all 5 ablation conditions.
- First 11 frames per scene, native resolution
- Metrics: PSNR, SSIM, LPIPS (AlexNet)
- Visualization layout (2 rows per scene):
    Row 1: SPAD | A pred | B pred | C pred | D pred | E pred | GT
    Row 2: (blank) | (blank) | B:RAFT flow | C:DCN+RAFT off | D:DCN off | E:DCN+OLoss off | (blank)
  All offset panels share the same p99 scale. Hue=direction, brightness=magnitude.
"""
import os, sys, math, csv
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, '/home/samuel/optical_flow_ablation')
import tran_ablation_v5 as t5

import lpips
from skimage.metrics import structural_similarity as skssim

# ── Config ────────────────────────────────────────────────────────────────────
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
OUT_DIR   = '/home/samuel/optical_flow_ablation/runs/test_results'
DEVICE    = torch.device('cuda:0')
SEQ_LEN   = t5.SEQ_LEN
CENTER    = t5.HALF_WIN
NBR_ORDER = [i for i in range(SEQ_LEN) if i != CENTER]
PREFER_IDX = NBR_ORDER.index(CENTER - 1)   # neighbour t=CENTER-1

MODELS = [
    ('A_no_align',        'no_align',        'runs/v5_A_no_align/best_model.pth'),
    ('B_raft_warp',       'raft_warp',       'runs/v5_B_raft_warp/best_model.pth'),
    ('C_raft_dcn',        'raft_dcn',        'runs/v5_C_raft_dcn/best_model.pth'),
    ('D_dcn_raw',         'dcn_raw',         'runs/v5_D_dcn_raw/best_model.pth'),
    ('E_dcn_offset_loss', 'dcn_offset_loss', 'runs/v5_E_dcn_offset_loss/best_model.pth'),
]

os.makedirs(OUT_DIR, exist_ok=True)

# ── LPIPS ─────────────────────────────────────────────────────────────────────
loss_fn_lpips = lpips.LPIPS(net='alex').to(DEVICE)
loss_fn_lpips.eval()

# ── Helpers ───────────────────────────────────────────────────────────────────
def psnr(pred, gt):
    mse = float(F.mse_loss(pred, gt).item())
    return 100.0 if mse == 0 else 10.0 * math.log10(1.0 / mse)

def ssim(pred_np, gt_np):
    return float(skssim(pred_np, gt_np, data_range=1.0))

def compute_lpips(pred_t, gt_t):
    p = pred_t.expand(-1,3,-1,-1) * 2 - 1
    g = gt_t.expand(-1,3,-1,-1)   * 2 - 1
    with torch.no_grad():
        return float(loss_fn_lpips(p, g).item())

def read_rgb_native(path):
    img = Image.open(path).convert('RGB')
    return np.array(img, dtype=np.float32) / 255.0

def load_model(mode, ckpt_path):
    m = t5.QuantaMonoNet(align_mode=mode, base_c=32, n_blocks=2, n_fpm=2).to(DEVICE)
    m.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True)['model'])
    m.eval()
    return m

def get_feats(model, spad):
    raw_pus_list, feat_list = [], []
    for tt in range(SEQ_LEN):
        pus  = model.pus(spad[:, tt].unsqueeze(1))
        feat = model.fpm(model.stem_conv(pus))
        raw_pus_list.append(pus); feat_list.append(feat)
    return raw_pus_list, feat_list

def flows_at_half(rgb, fusion):
    flows_full = t5._raft_flows(fusion._raft, rgb, CENTER)
    B, Tm1, _, H, W = flows_full.shape
    Hh, Wh = H//2, W//2
    return F.interpolate(flows_full.view(B*Tm1,2,H,W), size=(Hh,Wh),
                         mode='bilinear', align_corners=False).view(B,Tm1,2,Hh,Wh) * 0.5

def extract_offset_B(spad, rgb, model):
    f = flows_at_half(rgb, model.fusion_block)
    o = f[0, PREFER_IDX].cpu().numpy()          # (2, Hh, Wh)
    return o[0], o[1]                            # dy, dx

def extract_offset_C(spad, rgb, model):
    fusion = model.fusion_block
    f = flows_at_half(rgb, fusion)
    _, feat_list = get_feats(model, spad)
    off, _ = fusion._offset_mask_with_prior(feat_list[CENTER-1], feat_list[CENTER], f[:, PREFER_IDX])
    o = off[0].cpu().numpy()
    return o[0::2].mean(0), o[1::2].mean(0)

def extract_offset_D(spad, model):
    fusion = model.fusion_block
    _, feat_list = get_feats(model, spad)
    off, _ = fusion._offset_mask(feat_list[CENTER-1], feat_list[CENTER])
    o = off[0].cpu().numpy()
    return o[0::2].mean(0), o[1::2].mean(0)

def extract_offset_E(spad, model):
    fusion = model.fusion_block
    _, feat_list = get_feats(model, spad)
    off, _ = fusion._offset_mask(feat_list[CENTER-1], feat_list[CENTER])
    o = off[0].cpu().numpy()
    return o[0::2].mean(0), o[1::2].mean(0)

def hsv_offset(dy, dx, p99, out_hw):
    dy_u = cv2.resize(dy.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    dx_u = cv2.resize(dx.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    mag, ang = cv2.cartToPolar(dx_u, dy_u)
    mag_n = np.clip(mag / (p99 + 1e-6), 0, 1)
    hsv = np.zeros((*dy_u.shape, 3), np.uint8)
    hsv[..., 0] = np.uint8(ang * 90.0 / np.pi)
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(mag_n * 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def lbl(img, txt, scale=0.7):
    out = img.copy()
    cv2.putText(out, txt, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out

# ── Load all models ────────────────────────────────────────────────────────────
print("Loading models...")
models = {}
for label, mode, ckpt in MODELS:
    models[label] = load_model(mode, ckpt)
    print(f"  ✓ {label}")

# ── Test scenes ────────────────────────────────────────────────────────────────
scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes found")

all_results = {label: {'psnr': [], 'ssim': [], 'lpips': [],
                        'psnr_gamma': [], 'ssim_gamma': [], 'lpips_gamma': []}
               for label, _, _ in MODELS}

for scene in tqdm(scenes, desc='Scenes'):
    scene_dir = os.path.join(TEST_ROOT, scene)
    pngs = sorted(f for f in os.listdir(scene_dir) if f.lower().endswith('.png'))[:SEQ_LEN]
    if len(pngs) < SEQ_LEN:
        continue

    seq  = np.stack([read_rgb_native(os.path.join(scene_dir, f)) for f in pngs])
    T, H, W, _ = seq.shape

    sim     = t5.simulate_mono(seq, t5.PPP, t5.BINS, CENTER)
    spad_np = sim['spad_mono_seq']
    pct99   = sim['pct99']

    spad_t  = torch.from_numpy(spad_np).unsqueeze(0).to(DEVICE)
    rgb_t   = torch.from_numpy(seq.transpose(0,3,1,2).astype(np.float32)).unsqueeze(0).to(DEVICE)
    gt_s_t  = torch.from_numpy(sim['target_scaled']).unsqueeze(0).unsqueeze(0).to(DEVICE)
    gt_01_t = torch.clamp(gt_s_t / (pct99 + 1e-8), 0, 1)

    preds = {}
    for label, mode, _ in MODELS:
        model    = models[label]
        needs_rgb = mode in ('raft_warp', 'raft_dcn', 'dcn_offset_loss')
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                pred, _ = model(spad_t, clean_rgb=rgb_t if needs_rgb else None)
        pred_01 = torch.clamp(pred / (pct99 + 1e-8), 0, 1)
        preds[label] = pred_01[0, 0].float().cpu().numpy()

        # Linear-domain metrics
        p = psnr(pred_01, gt_01_t)
        s = ssim(preds[label], gt_01_t[0, 0].float().cpu().numpy())
        l = compute_lpips(pred_01.float(), gt_01_t.float())
        all_results[label]['psnr'].append(p)
        all_results[label]['ssim'].append(s)
        all_results[label]['lpips'].append(l)

        # Gamma-corrected metrics (x^(1/2.2)) — comparable with image restoration literature
        pred_gamma = pred_01 ** (1.0 / 2.2)
        gt_gamma   = gt_01_t ** (1.0 / 2.2)
        pred_gamma_np = pred_gamma[0, 0].float().cpu().numpy()
        gt_gamma_np   = gt_gamma[0, 0].float().cpu().numpy()
        all_results[label]['psnr_gamma'].append(psnr(pred_gamma, gt_gamma))
        all_results[label]['ssim_gamma'].append(ssim(pred_gamma_np, gt_gamma_np))
        all_results[label]['lpips_gamma'].append(compute_lpips(pred_gamma.float(), gt_gamma.float()))

    # ── Extract offsets (B/C/D only — E excluded, its offsets distort the scale)
    with torch.no_grad():
        dy_B, dx_B = extract_offset_B(spad_t, rgb_t, models['B_raft_warp'])
        dy_C, dx_C = extract_offset_C(spad_t, rgb_t, models['C_raft_dcn'])
        dy_D, dx_D = extract_offset_D(spad_t, models['D_dcn_raw'])

    # Shared p99 across B/C/D for fair comparison
    mags = [np.sqrt(dy_B**2+dx_B**2), np.sqrt(dy_C**2+dx_C**2), np.sqrt(dy_D**2+dx_D**2)]
    p99_off = float(np.percentile(np.concatenate([m.ravel() for m in mags]), 99))

    hw = (H, W)
    off_B = hsv_offset(dy_B, dx_B, p99_off, hw)
    off_C = hsv_offset(dy_C, dx_C, p99_off, hw)
    off_D = hsv_offset(dy_D, dx_D, p99_off, hw)
    blank = np.zeros((H, W, 3), np.uint8)

    # ── Build panel ───────────────────────────────────────────────────────────
    def u8(a): return np.repeat(np.uint8(a*255)[..., None], 3, axis=2)
    SEP_V = np.full((H, 4, 3), 30, np.uint8)
    SEP_H = np.full((6, W*7 + 4*6, 3), 30, np.uint8)

    spad_c = np.clip(spad_np[CENTER], 0, 1)
    gt_c   = np.clip(gt_01_t[0,0].float().cpu().numpy(), 0, 1)

    row1_panels = [
        lbl(u8(spad_c),          'SPAD input'),
        lbl(u8(preds['A_no_align']),        f"A {all_results['A_no_align']['psnr'][-1]:.2f}dB"),
        lbl(u8(preds['B_raft_warp']),       f"B {all_results['B_raft_warp']['psnr'][-1]:.2f}dB"),
        lbl(u8(preds['C_raft_dcn']),        f"C {all_results['C_raft_dcn']['psnr'][-1]:.2f}dB"),
        lbl(u8(preds['D_dcn_raw']),         f"D {all_results['D_dcn_raw']['psnr'][-1]:.2f}dB"),
        lbl(u8(preds['E_dcn_offset_loss']), f"E {all_results['E_dcn_offset_loss']['psnr'][-1]:.2f}dB"),
        lbl(u8(gt_c),            'GT'),
    ]
    row2_panels = [
        blank,
        blank,
        lbl(off_B, f'B RAFT p99={p99_off:.2f}px'),
        lbl(off_C, f'C DCN+RAFT p99={p99_off:.2f}px'),
        lbl(off_D, f'D DCN free p99={p99_off:.2f}px'),
        blank,
        blank,
    ]

    def join(panels):
        out = [panels[0]]
        for p in panels[1:]:
            out += [SEP_V, p]
        return np.concatenate(out, axis=1)

    row1 = join(row1_panels)
    row2 = join(row2_panels)
    # pad SEP_H to match actual width
    sep_h = np.full((6, row1.shape[1], 3), 30, np.uint8)
    panel = np.concatenate([row1, sep_h, row2], axis=0)

    cv2.imwrite(os.path.join(OUT_DIR, f"{scene}.png"),
                cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

# ── Summary table ──────────────────────────────────────────────────────────────
n = len(scenes)
print(f"\n{'='*96}")
print(f"{'Condition':<24} {'--- Linear ---':^30}  |  {'--- Gamma (^1/2.2) ---':^30}  ({n} scenes)")
print(f"{'':24} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}  |  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print('='*96)
csv_rows = []
for label, _, _ in MODELS:
    r  = all_results[label]
    mp = np.mean(r['psnr']); ms = np.mean(r['ssim']); ml = np.mean(r['lpips'])
    mg = np.mean(r['psnr_gamma']); mgs = np.mean(r['ssim_gamma']); mgl = np.mean(r['lpips_gamma'])
    print(f"{label:<24} {mp:>8.4f} {ms:>8.4f} {ml:>8.4f}  |  {mg:>8.4f} {mgs:>8.4f} {mgl:>8.4f}")
    csv_rows.append({'condition': label,
                     'psnr': mp, 'ssim': ms, 'lpips': ml,
                     'psnr_gamma': mg, 'ssim_gamma': mgs, 'lpips_gamma': mgl})
print('='*96)

with open(os.path.join(OUT_DIR, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['condition','psnr','ssim','lpips','psnr_gamma','ssim_gamma','lpips_gamma'])
    w.writeheader(); w.writerows(csv_rows)

per_path = os.path.join(OUT_DIR, 'per_scene.csv')
with open(per_path, 'w', newline='') as f:
    fields = ['scene'] + [f'{lb}_{m}' for lb,_,_ in MODELS
                          for m in ['psnr','ssim','lpips','psnr_gamma','ssim_gamma','lpips_gamma']]
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for i, scene in enumerate(scenes):
        row = {'scene': scene}
        for label,_,_ in MODELS:
            r = all_results[label]
            if i < len(r['psnr']):
                row[f'{label}_psnr']       = f"{r['psnr'][i]:.4f}"
                row[f'{label}_ssim']       = f"{r['ssim'][i]:.4f}"
                row[f'{label}_lpips']      = f"{r['lpips'][i]:.4f}"
                row[f'{label}_psnr_gamma'] = f"{r['psnr_gamma'][i]:.4f}"
                row[f'{label}_ssim_gamma'] = f"{r['ssim_gamma'][i]:.4f}"
                row[f'{label}_lpips_gamma']= f"{r['lpips_gamma'][i]:.4f}"
        w.writerow(row)

print(f"\nVisualizations → {OUT_DIR}/*.png")
