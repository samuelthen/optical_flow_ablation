#!/usr/bin/env python3
"""
Test-set evaluation on X4K1000FPS dataset.
- First 11 frames per scene, native 4096×2160 resolution
- Metrics: PSNR, SSIM, LPIPS in both linear and gamma-corrected space
- Visualization: SPAD | A | B | C | D | E | GT  (row1)
                 blank| blank | B offset | C offset | D offset | blank | blank (row2, shared p99 B/C/D)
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

TEST_ROOT   = '/data/X4K1000FPS/test'
OUT_DIR     = '/home/samuel/optical_flow_ablation/runs/test_results_x4k'
DEVICE      = torch.device('cuda:0')
SEQ_LEN     = t5.SEQ_LEN
CENTER      = t5.HALF_WIN
NBR_ORDER   = [i for i in range(SEQ_LEN) if i != CENTER]
PREFER_IDX  = NBR_ORDER.index(CENTER - 1)
# RAFT correlation volume is O((H/8*W/8)^2) — OOM at 4K.
# Cap RAFT input to this max height; flows are scaled back to native resolution.
RAFT_MAX_H  = 540   # RAFT correlation volume is O((H/8·W/8)²) — OOM at 4K
MODEL_MAX_H = 1024  # NAFNet + DCN at H/2 = 512 — feasible on 24GB; 4× training crop

MODELS = [
    ('A_no_align',        'no_align',        'runs/v5_A_no_align/best_model.pth'),
    ('B_raft_warp',       'raft_warp',       'runs/v5_B_raft_warp/best_model.pth'),
    ('C_raft_dcn',        'raft_dcn',        'runs/v5_C_raft_dcn/best_model.pth'),
    ('D_dcn_raw',         'dcn_raw',         'runs/v5_D_dcn_raw/best_model.pth'),
    ('E_dcn_offset_loss', 'dcn_offset_loss', 'runs/v5_E_dcn_offset_loss/best_model.pth'),
]

os.makedirs(OUT_DIR, exist_ok=True)

loss_fn_lpips = lpips.LPIPS(net='alex').to(DEVICE)
loss_fn_lpips.eval()

def psnr(pred, gt):
    mse = float(F.mse_loss(pred, gt).item())
    return 100.0 if mse == 0 else 10.0 * math.log10(1.0 / mse)

def ssim(p, g):
    return float(skssim(p, g, data_range=1.0))

def compute_lpips(p, g):
    with torch.no_grad():
        return float(loss_fn_lpips(p.expand(-1,3,-1,-1)*2-1, g.expand(-1,3,-1,-1)*2-1).item())

def read_rgb_native(path):
    img = Image.open(path).convert('RGB')
    return np.array(img, dtype=np.float32) / 255.0

def load_model(mode, ckpt_path):
    m = t5.QuantaMonoNet(align_mode=mode, base_c=32, n_blocks=2, n_fpm=2).to(DEVICE)
    m.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True)['model'])
    m.eval()
    return m

def get_feats(model, spad):
    raws, feats = [], []
    for tt in range(SEQ_LEN):
        p = model.pus(spad[:, tt].unsqueeze(1))
        f = model.fpm(model.stem_conv(p))
        raws.append(p); feats.append(f)
    return raws, feats

# Keep original reference, then patch module so model.forward() uses capped RAFT
_orig_raft_flows = t5._raft_flows

def _raft_flows_capped(raft_model, clean_rgb, center, max_h=RAFT_MAX_H):
    """Run RAFT at capped resolution to avoid OOM, then scale flows to native size."""
    B, T, _, H, W = clean_rgb.shape
    if H > max_h:
        scale = max_h / H
        rh = int(round(H * scale / 8)) * 8
        rw = int(round(W * scale / 8)) * 8
        rgb_small = F.interpolate(
            clean_rgb.view(B*T, 3, H, W), size=(rh, rw),
            mode='bilinear', align_corners=False
        ).view(B, T, 3, rh, rw)
    else:
        rgb_small, rh, rw = clean_rgb, H, W

    flows_small = _orig_raft_flows(raft_model, rgb_small, center)  # use original, not patched
    Tm1 = flows_small.shape[1]

    if H != rh:
        flows = F.interpolate(
            flows_small.view(B*Tm1, 2, rh, rw), size=(H, W),
            mode='bilinear', align_corners=False
        ).view(B, Tm1, 2, H, W)
        flows[:, :, 0] *= H / rh
        flows[:, :, 1] *= W / rw
    else:
        flows = flows_small
    return flows

t5._raft_flows = _raft_flows_capped  # patch module so all model.forward() calls use capped RAFT


def flows_at_half_capped(rgb, fusion):
    """RAFT flows at H/2 (native), using capped RAFT resolution."""
    B, T, _, H, W = rgb.shape
    Hh, Wh = H//2, W//2
    flows_full = _raft_flows_capped(fusion._raft, rgb, CENTER)   # (B,T-1,2,H,W)
    Tm1 = flows_full.shape[1]
    return F.interpolate(
        flows_full.view(B*Tm1, 2, H, W), size=(Hh, Wh),
        mode='bilinear', align_corners=False
    ).view(B, Tm1, 2, Hh, Wh) * 0.5

def extract_offset_B(spad, rgb, model):
    f = flows_at_half_capped(rgb, model.fusion_block)
    o = f[0, PREFER_IDX].cpu().numpy()
    return o[0], o[1]

def extract_offset_C(spad, rgb, model):
    fusion = model.fusion_block
    f = flows_at_half_capped(rgb, fusion)
    _, feats = get_feats(model, spad)
    off, _ = fusion._offset_mask_with_prior(feats[CENTER-1], feats[CENTER], f[:, PREFER_IDX])
    o = off[0].cpu().numpy()
    return o[0::2].mean(0), o[1::2].mean(0)

def extract_offset_D(spad, model):
    fusion = model.fusion_block
    _, feats = get_feats(model, spad)
    off, _ = fusion._offset_mask(feats[CENTER-1], feats[CENTER])
    o = off[0].cpu().numpy()
    return o[0::2].mean(0), o[1::2].mean(0)

def hsv_offset(dy, dx, p99, out_hw):
    dy_u = cv2.resize(dy.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    dx_u = cv2.resize(dx.astype(np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    mag, ang = cv2.cartToPolar(dx_u, dy_u)
    hsv = np.zeros((*dy_u.shape, 3), np.uint8)
    hsv[...,0] = np.uint8(ang * 90.0 / np.pi)
    hsv[...,1] = 255
    hsv[...,2] = np.uint8(np.clip(mag/(p99+1e-6),0,1)*255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def lbl(img, txt):
    out = img.copy()
    cv2.putText(out, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (255,255,255), 3, cv2.LINE_AA)
    return out

print("Models will be loaded/freed per scene to manage 24GB GPU memory.")
print(f"RAFT capped to max_h={RAFT_MAX_H}px (flows scaled back to native resolution)\n")

scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes")

all_results = {label: {'psnr':[], 'ssim':[], 'lpips':[],
                        'psnr_gamma':[], 'ssim_gamma':[], 'lpips_gamma':[]}
               for label,_,_ in MODELS}

for scene in tqdm(scenes, desc='Scenes'):
    scene_dir = os.path.join(TEST_ROOT, scene)
    pngs = sorted(f for f in os.listdir(scene_dir) if f.lower().endswith('.png'))[:SEQ_LEN]
    if len(pngs) < SEQ_LEN:
        print(f"  skip {scene}: only {len(pngs)} frames"); continue

    seq = np.stack([read_rgb_native(os.path.join(scene_dir, f)) for f in pngs])
    T, H, W, _ = seq.shape
    print(f"  {scene}: {H}×{W}", flush=True)

    # Resize to MODEL_MAX_H for feasible inference (align to 32px for PixelUnshuffle)
    if H > MODEL_MAX_H:
        scale = MODEL_MAX_H / H
        nH = int(round(H * scale / 32)) * 32
        nW = int(round(W * scale / 32)) * 32
        seq = np.stack([
            np.array(Image.fromarray((f*255).astype(np.uint8)).resize((nW, nH), Image.LANCZOS), dtype=np.float32)/255.
            for f in seq
        ])
        print(f"    → resized to {nH}×{nW} for model (4× training crop)", flush=True)
        H, W = nH, nW

    sim     = t5.simulate_mono(seq, t5.PPP, t5.BINS, CENTER)
    spad_np = sim['spad_mono_seq']
    pct99   = sim['pct99']

    spad_t  = torch.from_numpy(spad_np).unsqueeze(0).to(DEVICE)
    rgb_t   = torch.from_numpy(seq.transpose(0,3,1,2).astype(np.float32)).unsqueeze(0).to(DEVICE)
    gt_01_t = torch.clamp(
        torch.from_numpy(sim['target_scaled']).unsqueeze(0).unsqueeze(0).to(DEVICE) / (pct99+1e-8), 0, 1)

    preds = {}
    # Run one model at a time, clear cache between to stay within 24GB
    for label, mode, ckpt in MODELS:
        model = load_model(mode, ckpt)
        needs_rgb = mode in ('raft_warp', 'raft_dcn', 'dcn_offset_loss')
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                pred, _ = model(spad_t, clean_rgb=rgb_t if needs_rgb else None)
        pred_01 = torch.clamp(pred / (pct99+1e-8), 0, 1)
        preds[label] = pred_01[0,0].float().cpu().numpy()

        all_results[label]['psnr'].append(psnr(pred_01, gt_01_t))
        all_results[label]['ssim'].append(ssim(preds[label], gt_01_t[0,0].float().cpu().numpy()))
        all_results[label]['lpips'].append(compute_lpips(pred_01.float(), gt_01_t.float()))

        pg = pred_01 ** (1/2.2); gg = gt_01_t ** (1/2.2)
        all_results[label]['psnr_gamma'].append(psnr(pg, gg))
        all_results[label]['ssim_gamma'].append(ssim(pg[0,0].float().cpu().numpy(), gg[0,0].float().cpu().numpy()))
        all_results[label]['lpips_gamma'].append(compute_lpips(pg.float(), gg.float()))

        # Free model from GPU immediately
        del model; torch.cuda.empty_cache()

    # Offsets B/C/D — load each model fresh, extract, free
    with torch.no_grad():
        m = load_model('raft_warp', 'runs/v5_B_raft_warp/best_model.pth')
        dy_B, dx_B = extract_offset_B(spad_t, rgb_t, m)
        del m; torch.cuda.empty_cache()

        m = load_model('raft_dcn', 'runs/v5_C_raft_dcn/best_model.pth')
        dy_C, dx_C = extract_offset_C(spad_t, rgb_t, m)
        del m; torch.cuda.empty_cache()

        m = load_model('dcn_raw', 'runs/v5_D_dcn_raw/best_model.pth')
        dy_D, dx_D = extract_offset_D(spad_t, m)
        del m; torch.cuda.empty_cache()

    mags = [np.sqrt(dy_B**2+dx_B**2), np.sqrt(dy_C**2+dx_C**2), np.sqrt(dy_D**2+dx_D**2)]
    p99_off = float(np.percentile(np.concatenate([m.ravel() for m in mags]), 99))

    hw = (H, W)
    off_B = hsv_offset(dy_B, dx_B, p99_off, hw)
    off_C = hsv_offset(dy_C, dx_C, p99_off, hw)
    off_D = hsv_offset(dy_D, dx_D, p99_off, hw)
    blank = np.zeros((H, W, 3), np.uint8)

    def u8(a): return np.repeat(np.uint8(a*255)[...,None], 3, axis=2)
    SEP_V = np.full((H, 6, 3), 30, np.uint8)
    spad_c = np.clip(spad_np[CENTER], 0, 1)
    gt_c   = gt_01_t[0,0].float().cpu().numpy()

    row1 = np.concatenate([
        lbl(u8(spad_c), 'SPAD'), SEP_V,
        lbl(u8(preds['A_no_align']),        f"A {all_results['A_no_align']['psnr_gamma'][-1]:.2f}dB"), SEP_V,
        lbl(u8(preds['B_raft_warp']),       f"B {all_results['B_raft_warp']['psnr_gamma'][-1]:.2f}dB"), SEP_V,
        lbl(u8(preds['C_raft_dcn']),        f"C {all_results['C_raft_dcn']['psnr_gamma'][-1]:.2f}dB"), SEP_V,
        lbl(u8(preds['D_dcn_raw']),         f"D {all_results['D_dcn_raw']['psnr_gamma'][-1]:.2f}dB"), SEP_V,
        lbl(u8(preds['E_dcn_offset_loss']), f"E {all_results['E_dcn_offset_loss']['psnr_gamma'][-1]:.2f}dB"), SEP_V,
        lbl(u8(np.clip(gt_c, 0, 1)), 'GT'),
    ], axis=1)
    row2 = np.concatenate([
        blank, SEP_V, blank, SEP_V,
        lbl(off_B, f'B RAFT p99={p99_off:.2f}px'), SEP_V,
        lbl(off_C, f'C DCN+RAFT'), SEP_V,
        lbl(off_D, f'D DCN free'), SEP_V,
        blank, SEP_V, blank,
    ], axis=1)
    sep_h = np.full((8, row1.shape[1], 3), 30, np.uint8)
    panel = np.concatenate([row1, sep_h, row2], axis=0)

    # Save at half resolution (4K panel would be too large to view)
    panel_half = cv2.resize(panel, (panel.shape[1]//2, panel.shape[0]//2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT_DIR, f"{scene}.jpg"),
                cv2.cvtColor(panel_half, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

n = len(scenes)
print(f"\n{'='*96}")
print(f"{'Condition':<24} {'--- Linear ---':^30}  |  {'--- Gamma (^1/2.2) ---':^30}  ({n} scenes)")
print(f"{'':24} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}  |  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print('='*96)
csv_rows = []
for label,_,_ in MODELS:
    r = all_results[label]
    mp,ms,ml = np.mean(r['psnr']),np.mean(r['ssim']),np.mean(r['lpips'])
    mg,mgs,mgl = np.mean(r['psnr_gamma']),np.mean(r['ssim_gamma']),np.mean(r['lpips_gamma'])
    print(f"{label:<24} {mp:>8.4f} {ms:>8.4f} {ml:>8.4f}  |  {mg:>8.4f} {mgs:>8.4f} {mgl:>8.4f}")
    csv_rows.append({'condition':label,'psnr':mp,'ssim':ms,'lpips':ml,
                     'psnr_gamma':mg,'ssim_gamma':mgs,'lpips_gamma':mgl})
print('='*96)

with open(os.path.join(OUT_DIR, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['condition','psnr','ssim','lpips','psnr_gamma','ssim_gamma','lpips_gamma'])
    w.writeheader(); w.writerows(csv_rows)
print(f"→ {OUT_DIR}")
