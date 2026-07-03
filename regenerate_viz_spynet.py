#!/usr/bin/env python3
"""
regenerate_viz_spynet.py
Regenerates viz_with_spynet panels with a UNIFIED offset scale.

Strategy:
  - Keep row1 (predictions) from the existing viz panels unchanged.
  - Re-render row2 (offset maps) fresh, with a single p99_off computed from
    ALL 6 offset sources combined:  K_d0, K_d1, K_d2, K_d3, Oracle, SpyNet.
  - This gives a consistent colour scale across every column in every panel.

Output: runs/test_results_v17_first_window/viz_with_spynet/   (overwrite)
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
RAFT_CKPT = os.path.join(ROOT, 'raft_small.pth')
DEVICE    = 'cuda:3'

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

# ── Load all 6 offset models ──────────────────────────────────────────────────
def _load_v17(label, mode, raft=''):
    ckpt = os.path.join(V17_DIR, label, 'best.pth')
    ck   = torch.load(ckpt, map_location='cpu', weights_only=True)
    m    = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2,
                             mode=mode, raft_ckpt=raft).to(DEVICE)
    m.load_state_dict(ck['model']); m.eval()
    print(f"  ✓ {label:<22} ep={ck.get('epoch','?')}  "
          f"best={ck.get('best_psnr_gam', float('nan')):.4f}")
    return m

print("\nLoading models…")
nets = {
    'K_d0': _load_v17('K_d0_dcn_h2',  'dcn_d0'),
    'K_d1': _load_v17('K_d1_dcn_h4',  'dcn_d1'),
    'K_d2': _load_v17('K_d2_dcn_h8',  'dcn_d2'),
    'K_d3': _load_v17('K_d3_dcn_h16', 'dcn_d3'),
    'Oracle': _load_v17('C_oracle_raft', 'oracle_flow', RAFT_CKPT),
    'SpyNet': _load_v17('J_spynet_dcn', 'spynet_dcn'),
}

# ── Offset extraction helpers ─────────────────────────────────────────────────
@torch.no_grad()
def dcn_offset(model, spad, mode):
    """Returns (dy, dx) for PairwiseDCN modes d0–d3."""
    raw, f0, B, T, H, W = model._enc_batch(spad)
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
    ctr = fl[CTR]; nbr = fl[PREFER_T]
    o   = model.align.oc2(model.align.lr(model.align.oc1(
              torch.cat([nbr, ctr], 1))))
    off = o[:, :144]   # dg=8, K=9 → GK=72 → GK*2=144 (same as eval_v17.py)
    return (off[:, 0::2].mean(1)[0].float().cpu().numpy(),
            off[:, 1::2].mean(1)[0].float().cpu().numpy())

@torch.no_grad()
def oracle_offset(model, spad, clean_rgb):
    """Returns (dy, dx) for oracle_flow mode."""
    ctr_rgb = clean_rgb[:, CTR]
    nbr_rgb = clean_rgb[:, PREFER_T]
    with autocast('cuda', enabled=False):
        if model._raft_ok and model.raft is not None:
            tr     = model.raft._raft_transforms
            c_in, n_in = tr(ctr_rgb.float(), nbr_rgb.float())
            c_in = c_in.to(spad.device); n_in = n_in.to(spad.device)
            flow_full = model.raft(c_in, n_in)[-1]
        else:
            flow_full = model.raft_fb(ctr_rgb, nbr_rgb)
    flow_h2 = F.avg_pool2d(flow_full.float(), 2, 2) * 0.5
    _, f0, B, T, H, W = model._enc_batch(spad)
    fl   = list(f0.reshape(B, T, model.c1, H//2, W//2).unbind(1))
    ctr_feat = fl[CTR]; nbr_feat = fl[PREFER_T]
    align = model.align
    o   = align.oc2(align.lr(align.oc1(torch.cat([nbr_feat, ctr_feat], 1))))
    res = o[:, :align.GK * 2]
    off = align._prior(flow_h2) + res
    return (off[:, 0::2].mean(1)[0].float().cpu().numpy(),
            off[:, 1::2].mean(1)[0].float().cpu().numpy())

@torch.no_grad()
def spynet_offset(model, spad):
    """Returns (flow_dy, flow_dx, off_dy, off_dx) for spynet_dcn mode."""
    raw, f0, B, T, H, W = model._enc_batch(spad)
    raw4 = raw.reshape(B, T, 4, H//2, W//2)
    fl   = list(f0.reshape(B, T, model.c1, H//2, W//2).unbind(1))
    dn   = [model.denoiser(raw4[:, t]).mean(1, keepdim=True).float()
            for t in range(T)]
    flow    = model.spynet(dn[PREFER_T], dn[model.C]).clamp(-64., 64.)
    flow_dy = flow[0, 1].float().cpu().numpy()
    flow_dx = flow[0, 0].float().cpu().numpy()
    align = model.align
    ctr_f = fl[CTR]; nbr_f = fl[PREFER_T]
    o   = align.oc2(align.lr(align.oc1(torch.cat([nbr_f, ctr_f], 1))))
    res = o[:, :align.GK * 2]
    off = align._prior(flow) + res
    off_dy = off[:, 0::2].mean(1)[0].float().cpu().numpy()
    off_dx = off[:, 1::2].mean(1)[0].float().cpu().numpy()
    return flow_dy, flow_dx, off_dy, off_dx

# ── Viz helpers ───────────────────────────────────────────────────────────────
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

def hstack(panels, sep_w=3):
    sep = np.full((panels[0].shape[0], sep_w, 3), 25, np.uint8)
    out = [panels[0]]
    for p in panels[1:]:
        out += [sep, p]
    return np.concatenate(out, 1)

# ── Build test dataset (first window, full frame) ─────────────────────────────
def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith('.png'))

scenes = sorted(d for d, _, fs in os.walk(TEST_ROOT)
                if sum(1 for f in fs if f.lower().endswith('.png')) >= SEQ)
samples = [v17.Sample(os.path.relpath(d, TEST_ROOT), _pngs(d)[:SEQ])
           for d in scenes]
ds      = v17.QuantaMonoDataset(
    samples, ppp=PPP, bins=v17.BINS,
    augment=False, crop=256, eval_crop=0,
    seed=42, random_pick=False, sps=1)
loader  = torch.utils.data.DataLoader(
    ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
print(f"\nLoaded {len(samples)} test scenes")

# Existing panel dimensions
COL_W = 1024; ROW_H = 512; SEP_W = 3; SEP_H = 4
# row2 has 10 original columns + 1 SpyNet → 11 total
# row2 column assignment (0-indexed):
#   0=blank 1=blank 2=blank 3=blank
#   4=K_d0  5=K_d1  6=K_d2  7=K_d3  8=Oracle  9=blank
#   10=SpyNet DCN offset  (new)

# ── Main loop ─────────────────────────────────────────────────────────────────
for bi, batch in enumerate(tqdm(loader, desc='Regen viz')):
    scene = batch.get('scene', [f'sample_{bi:04d}'])[0]
    fname = f"{scene.replace(os.sep, '_')}_s{bi:04d}.png"
    src   = os.path.join(VIZ_IN, fname)
    if not os.path.isfile(src):
        print(f"  [skip] {fname}"); continue

    spad  = batch['spad_mono_seq'].to(DEVICE)
    rgb   = batch['clean_rgb_seq'].to(DEVICE)

    # ── Extract all offsets ───────────────────────────────────────────────────
    with autocast('cuda'):
        d0_dy, d0_dx = dcn_offset(nets['K_d0'],   spad, 'dcn_d0')
        d1_dy, d1_dx = dcn_offset(nets['K_d1'],   spad, 'dcn_d1')
        d2_dy, d2_dx = dcn_offset(nets['K_d2'],   spad, 'dcn_d2')
        d3_dy, d3_dx = dcn_offset(nets['K_d3'],   spad, 'dcn_d3')
        o_dy,  o_dx  = oracle_offset(nets['Oracle'], spad, rgb)
        sp_fdy, sp_fdx, sp_ody, sp_odx = spynet_offset(nets['SpyNet'], spad)

    # ── Unified offset p99 from ALL 6 sources (row2 scale) ───────────────────
    all_off_mags = np.concatenate([
        np.sqrt(d0_dy**2 + d0_dx**2).ravel(),
        np.sqrt(d1_dy**2 + d1_dx**2).ravel(),
        np.sqrt(d2_dy**2 + d2_dx**2).ravel(),
        np.sqrt(d3_dy**2 + d3_dx**2).ravel(),
        np.sqrt(o_dy **2 + o_dx **2).ravel(),
        np.sqrt(sp_ody**2 + sp_odx**2).ravel(),
    ])
    p99 = float(np.percentile(all_off_mags, 99))

    # Separate p99 for the raw SpyNet flow in row1 (flow magnitude != offset magnitude)
    p99_flow = float(np.percentile(
        np.sqrt(sp_fdy**2 + sp_fdx**2).ravel(), 99))

    hw = (ROW_H, COL_W)

    def off_col(dy, dx, tag):
        return cv2.cvtColor(
            label_img(hsv_flow(dy, dx, p99, hw), tag),
            cv2.COLOR_RGB2BGR)

    blank = np.zeros((ROW_H, COL_W, 3), np.uint8)
    sep_col = np.full((ROW_H, SEP_W, 3), 25, np.uint8)

    # ── Load original viz/ panel for row1 (10267 wide), extend with SpyNet flow
    panel = cv2.imread(src)        # (1028, 10267, 3)  BGR
    row1  = panel[:ROW_H]          # (512, 10267, 3) — predictions, keep unchanged
    spynet_flow_col = cv2.cvtColor(
        label_img(hsv_flow(sp_fdy, sp_fdx, p99_flow, hw),
                  f'SpyNet flow  p99={p99_flow:.1f}px'),
        cv2.COLOR_RGB2BGR)
    row1_new = np.concatenate([row1, sep_col, spynet_flow_col], axis=1)  # → 11294

    # ── Rebuild row2 with 11 columns, all using unified offset p99 ───────────
    new_row2_cols = [
        blank,
        blank,
        blank,
        blank,
        off_col(d0_dy, d0_dx, f'K_d0 H/2  p99={p99:.1f}px'),
        off_col(d1_dy, d1_dx, 'K_d1 H/4'),
        off_col(d2_dy, d2_dx, 'K_d2 H/8'),
        off_col(d3_dy, d3_dx, 'K_d3 H/16'),
        off_col(o_dy,  o_dx,  'Oracle RAFT'),
        blank,
        off_col(sp_ody, sp_odx, 'SpyNet DCN off'),
    ]
    new_row2 = hstack(new_row2_cols)  # → 11294

    sep_row   = np.full((SEP_H, row1_new.shape[1], 3), 25, np.uint8)
    panel_new = np.concatenate([row1_new, sep_row, new_row2], axis=0)

    cv2.imwrite(os.path.join(VIZ_OUT, fname), panel_new)

print(f"\nDone. {len(samples)} panels → {VIZ_OUT}/")
