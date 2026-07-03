#!/usr/bin/env python3
"""
add_spynet_viz.py
Appends SpyNet flow + FlowDCN offset columns to existing viz panels.

Existing panels: runs/test_results_v17_first_window/viz/
  Layout row1: [SPAD | L_ng | L_single | A_no_align | K_d0 | K_d1 | K_d2 | K_d3 | Oracle | GT]
  Layout row2: [blank×4 | K_d0 off | K_d1 off | K_d2 off | K_d3 off | Oracle off | blank]

New column appended on the right:
  Row 1 slot: SpyNet raw optical flow (HSV map)
  Row 2 slot: SpyNet FlowDCN final offset = _prior(flow) + residual (HSV map)

Output: runs/test_results_v17_first_window/viz_with_spynet/
"""
import importlib.util, os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm

ROOT      = os.path.dirname(os.path.abspath(__file__))
V17_DIR   = os.path.join(ROOT, 'runs/ablation_v17')
VIZ_IN    = os.path.join(ROOT, 'runs/test_results_v17_first_window/viz')
VIZ_OUT   = os.path.join(ROOT, 'runs/test_results_v17_first_window/viz_with_spynet')
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
DEVICE    = 'cuda:0'

os.makedirs(VIZ_OUT, exist_ok=True)


def _load_mod(name, rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


print("Importing train_ablation_v17…")
v17      = _load_mod('v17', 'train_ablation_v17.py')
SEQ      = v17.SEQ_LEN
CTR      = SEQ // 2
PPP      = v17.PPP
PREFER_T = CTR - 1   # immediate-left neighbour (same as eval_v17.py)

# ── Load J_spynet_dcn ─────────────────────────────────────────────────────────
ckpt_path = os.path.join(V17_DIR, 'J_spynet_dcn', 'best.pth')
print(f"Loading J_spynet_dcn from {ckpt_path} …")
ck    = torch.load(ckpt_path, map_location='cpu', weights_only=True)
model = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2,
                          mode='spynet_dcn', raft_ckpt='').to(DEVICE)
model.load_state_dict(ck['model'])
model.eval()
print(f"  ep={ck.get('epoch','?')}  "
      f"best PSNRγ={ck.get('best_psnr_gam', float('nan')):.4f}")

# ── Build test dataset (first window, full frame) ─────────────────────────────
def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith('.png'))


def build_first_window(root):
    scenes = sorted(d for d, _, fs in os.walk(root)
                    if sum(1 for f in fs if f.lower().endswith('.png')) >= SEQ)
    return [v17.Sample(os.path.relpath(d, root), _pngs(d)[:SEQ])
            for d in scenes]


samples = build_first_window(TEST_ROOT)
ds      = v17.QuantaMonoDataset(
    samples, ppp=PPP, bins=v17.BINS,
    augment=False, crop=256, eval_crop=0,
    seed=42, random_pick=False, sps=1)
loader  = torch.utils.data.DataLoader(
    ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
print(f"Loaded {len(samples)} test scenes")

# ── SpyNet flow + FlowDCN offset extraction ───────────────────────────────────
@torch.no_grad()
def extract_spynet_offsets(model, spad):
    """
    Returns (flow_dy, flow_dx, off_dy, off_dx) at H/2 × W/2 resolution.

    flow_* : raw SpyNet optical flow (dy=row, dx=col)
    off_*  : FlowDCN final offset = _prior(flow) + residual (mean over kernel pts)
    """
    raw, f0, B, T, H, W = model._enc_batch(spad)
    raw4 = raw.reshape(B, T, 4, H // 2, W // 2)
    fl   = list(f0.reshape(B, T, model.c1, H // 2, W // 2).unbind(1))

    dn = [model.denoiser(raw4[:, t]).mean(1, keepdim=True).float()
          for t in range(T)]
    cg = dn[model.C]   # denoised center frame (H/2 × W/2 gray)

    # SpyNet convention: flow[:,0]=dx (col), flow[:,1]=dy (row)
    flow    = model.spynet(dn[PREFER_T], cg).clamp(-64., 64.)
    flow_dy = flow[0, 1].float().cpu().numpy()
    flow_dx = flow[0, 0].float().cpu().numpy()

    # FlowDCN final offset: _prior(flow) maps (dx,dy) → interleaved (dy,dx) per kernel pt
    align = model.align
    ctr_f = fl[CTR]; nbr_f = fl[PREFER_T]
    o     = align.oc2(align.lr(align.oc1(torch.cat([nbr_f, ctr_f], 1))))
    res   = o[:, :align.GK * 2]
    off   = align._prior(flow) + res   # (B, 2*GK, H/2, W/2)
    off_dy = off[:, 0::2].mean(1)[0].float().cpu().numpy()
    off_dx = off[:, 1::2].mean(1)[0].float().cpu().numpy()

    return flow_dy, flow_dx, off_dy, off_dx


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


def label_img(img, txt):
    out = img.copy()
    cv2.putText(out, txt, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ── Existing panel layout (10 cols × 1024px + 9 × 3px sep = 10267px wide) ─────
COL_W = 1024
ROW_H = 512
SEP_W = 3
SEP_H = 4

# ── Main loop ─────────────────────────────────────────────────────────────────
for bi, batch in enumerate(tqdm(loader, desc='SpyNet viz')):
    scene = batch.get('scene', [f'sample_{bi:04d}'])[0]
    fname = f"{scene.replace(os.sep, '_')}_s{bi:04d}.png"
    src_path = os.path.join(VIZ_IN, fname)

    if not os.path.isfile(src_path):
        print(f"  [skip] {fname} — source panel not found")
        continue

    spad = batch['spad_mono_seq'].to(DEVICE)

    with autocast('cuda'):
        flow_dy, flow_dx, off_dy, off_dx = extract_spynet_offsets(model, spad)

    hw = (ROW_H, COL_W)

    # Shared p99 magnitude scale for consistent color encoding
    flow_mag  = np.sqrt(flow_dy**2 + flow_dx**2)
    off_mag   = np.sqrt(off_dy**2  + off_dx**2)
    p99_scale = float(np.percentile(
        np.concatenate([flow_mag.ravel(), off_mag.ravel()]), 99))

    flow_bgr = cv2.cvtColor(
        label_img(hsv_flow(flow_dy, flow_dx, p99_scale, hw),
                  f'SpyNet flow  p99={p99_scale:.1f}px'),
        cv2.COLOR_RGB2BGR)
    off_bgr  = cv2.cvtColor(
        label_img(hsv_flow(off_dy, off_dx, p99_scale, hw),
                  'SpyNet DCN off'),
        cv2.COLOR_RGB2BGR)

    # Load and split existing panel (BGR)
    panel = cv2.imread(src_path)          # (1028, 10267, 3)
    row1  = panel[:ROW_H]                 # (512,  10267, 3)
    row2  = panel[ROW_H + SEP_H:]         # (512,  10267, 3)

    # Append separator + new SpyNet column
    sp_col    = np.full((ROW_H, SEP_W, 3), 25, np.uint8)
    row1_new  = np.concatenate([row1, sp_col, flow_bgr], axis=1)
    row2_new  = np.concatenate([row2, sp_col, off_bgr ], axis=1)
    sep_new   = np.full((SEP_H, row1_new.shape[1], 3), 25, np.uint8)
    panel_new = np.concatenate([row1_new, sep_new, row2_new], axis=0)

    cv2.imwrite(os.path.join(VIZ_OUT, fname), panel_new)

print(f"\nDone. {len(samples)} panels → {VIZ_OUT}/")
