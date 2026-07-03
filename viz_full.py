#!/usr/bin/env python3
"""
viz_full.py
Runs ALL models from scratch, builds 11-column panels with a single unified
offset p99 per scene so every offset column shares the same colour scale.

Row1: SPAD | L_ng | L_single | A_no_align | K_d0 | K_d1 | K_d2 | K_d3 |
      Oracle | SpyNet | GT
Row2: blank×4 | K_d0_off | K_d1_off | K_d2_off | K_d3_off |
      Oracle_off | SpyNet_off | blank

Offset p99 = single per-scene percentile pooled from all 6 offset sources.

Output: runs/test_results_v17_first_window/viz_full/
"""
import importlib.util, math, os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm

ROOT      = os.path.dirname(os.path.abspath(__file__))
V17_DIR   = os.path.join(ROOT, 'runs/ablation_v17')
VIZ_OUT   = os.path.join(ROOT, 'runs/test_results_v17_first_window/viz_full')
IND_OUT   = os.path.join(ROOT, 'runs/test_results_v17_first_window/viz_full_individual')
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
RAFT_CKPT = os.path.join(ROOT, 'raft_small.pth')
DEVICE    = 'cuda:1'

os.makedirs(VIZ_OUT, exist_ok=True)
os.makedirs(IND_OUT, exist_ok=True)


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
PREFER_T = CTR - 1

RUNS = [
    ('L_ng_no_grad_loss', 'single_frame_no_grad', ''),
    ('L_single_frame',    'single_frame',          ''),
    ('A_no_align',        'no_align',              ''),
    ('K_d0_dcn_h2',       'dcn_d0',                ''),
    ('K_d1_dcn_h4',       'dcn_d1',                ''),
    ('K_d2_dcn_h8',       'dcn_d2',                ''),
    ('K_d3_dcn_h16',      'dcn_d3',                ''),
    ('C_oracle_raft',     'oracle_flow',           RAFT_CKPT),
    ('J_spynet_dcn',      'spynet_dcn',            ''),
]

# ── Load all models ───────────────────────────────────────────────────────────
print("\nLoading models…")
nets = {}
for label, mode, raft in RUNS:
    ckpt = os.path.join(V17_DIR, label, 'best.pth')
    if not os.path.isfile(ckpt):
        print(f"  [skip] {label}"); continue
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    m  = v17.QuantaMonoNet(T=SEQ, bc=32, nb=2, nfpm=2,
                           mode=mode, raft_ckpt=raft).to(DEVICE)
    m.load_state_dict(ck['model']); m.eval()
    nets[label] = m
    print(f"  ✓ {label:<25} ep={ck.get('epoch','?')}  "
          f"best={ck.get('best_psnr_gam', float('nan')):.4f}")

# ── Dataset ───────────────────────────────────────────────────────────────────
def _pngs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith('.png'))

scenes  = sorted(d for d, _, fs in os.walk(TEST_ROOT)
                 if sum(1 for f in fs if f.lower().endswith('.png')) >= SEQ)
samples = [v17.Sample(os.path.relpath(d, TEST_ROOT), _pngs(d)[:SEQ])
           for d in scenes]
ds      = v17.QuantaMonoDataset(
    samples, ppp=PPP, bins=v17.BINS,
    augment=False, crop=256, eval_crop=0,
    seed=42, random_pick=False, sps=1)
loader  = torch.utils.data.DataLoader(
    ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
print(f"\nLoaded {len(samples)} test scenes → {VIZ_OUT}/\n")

# ── Metric / norm helpers (identical to eval_v17.py) ─────────────────────────
def _to_01(pred_raw, p99):
    return (pred_raw / (p99 + 1e-8)).clamp(0, 1).float()

def _gam(x): return x ** (1. / 2.2)

def u8(arr):
    return np.repeat(np.uint8(np.clip(arr, 0, 1) * 255)[..., None], 3, -1)

# ── Offset extraction ─────────────────────────────────────────────────────────
@torch.no_grad()
def dcn_offset(model, spad):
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
    return (off[:, 0::2].mean(1)[0].float().cpu().numpy(),
            off[:, 1::2].mean(1)[0].float().cpu().numpy())

@torch.no_grad()
def oracle_offset(model, spad, rgb):
    ctr_rgb = rgb[:, CTR]; nbr_rgb = rgb[:, PREFER_T]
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
    fl   = list(f0.reshape(B, T, model.c1, H//2, W//2).unbind(1))
    align = model.align
    o   = align.oc2(align.lr(align.oc1(torch.cat([fl[PREFER_T], fl[CTR]], 1))))
    off = align._prior(flow_h2) + o[:, :align.GK * 2]
    return (off[:, 0::2].mean(1)[0].float().cpu().numpy(),
            off[:, 1::2].mean(1)[0].float().cpu().numpy())

@torch.no_grad()
def spynet_offset(model, spad):
    raw, f0, B, T, H, W = model._enc_batch(spad)
    raw4 = raw.reshape(B, T, 4, H//2, W//2)
    fl   = list(f0.reshape(B, T, model.c1, H//2, W//2).unbind(1))
    dn   = [model.denoiser(raw4[:, t]).mean(1, keepdim=True).float()
            for t in range(T)]
    flow = model.spynet(dn[PREFER_T], dn[model.C]).clamp(-64., 64.)
    align = model.align
    o   = align.oc2(align.lr(align.oc1(torch.cat([fl[PREFER_T], fl[CTR]], 1))))
    off = align._prior(flow) + o[:, :align.GK * 2]
    return (off[:, 0::2].mean(1)[0].float().cpu().numpy(),
            off[:, 1::2].mean(1)[0].float().cpu().numpy())

# ── Viz helpers (identical to eval_v17.py) ────────────────────────────────────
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

def color_wheel_legend(h, w, p99):
    """RGB panel showing the hue→direction / brightness→magnitude mapping
    used by hsv_flow, so offset colours can be read directly off the wheel."""
    size = min(h, w) - 60
    ax = np.linspace(-1, 1, size, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)          # xx: -1(left)..1(right); yy: -1(top)..1(bottom)
    r = np.sqrt(xx**2 + yy**2)
    mag, ang = cv2.cartToPolar(xx * p99, yy * p99)
    mag_n = np.clip(mag / (p99 + 1e-6), 0, 1)
    hsv = np.zeros((size, size, 3), np.uint8)
    hsv[..., 0] = np.uint8(ang * 90. / np.pi)
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(mag_n * 255)
    wheel = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    img = np.full((h, w, 3), 18, np.uint8)
    y0, x0 = (h - size) // 2, (w - size) // 2
    mask = r <= 1.0
    region = img[y0:y0 + size, x0:x0 + size]
    region[mask] = wheel[mask]
    img[y0:y0 + size, x0:x0 + size] = region

    cx, cy, rad = x0 + size // 2, y0 + size // 2, size // 2
    cv2.circle(img, (cx, cy), rad, (255, 255, 255), 1, cv2.LINE_AA)

    def put(txt, px, py):
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, txt, (px - tw // 2, py), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    put('RIGHT +x', cx + rad + 46, cy + 5)
    put('LEFT -x',  cx - rad - 46, cy + 5)
    put('DOWN +y',  cx, cy + rad + 22)
    put('UP -y',    cx, cy - rad - 10)
    cv2.putText(img, 'Offset direction legend', (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f'hue=direction  brightness=|offset| (0..p99={p99:.1f}px)',
                (4, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return img

# ── Main loop ─────────────────────────────────────────────────────────────────
for bi, batch in enumerate(tqdm(loader, desc='Viz')):
    spad  = batch['spad_mono_seq'].to(DEVICE)
    rgb   = batch['clean_rgb_seq'].to(DEVICE)
    gt_s  = batch['target_s'].unsqueeze(1).to(DEVICE)
    pct99 = batch['pct99'].to(DEVICE)
    scene = batch.get('scene', [f'sample_{bi:04d}'])[0]

    p99    = pct99[0].item()
    gt_01  = _to_01(gt_s, p99)
    gt_gam = _gam(gt_01)
    gt_np  = gt_gam[0, 0].cpu().numpy()
    H, W   = gt_np.shape

    preds_np = {}
    off_data = {}

    # ── Run all models ────────────────────────────────────────────────────────
    for label, mode, _ in RUNS:
        if label not in nets:
            continue
        model = nets[label]
        needs_rgb = (mode == 'oracle_flow')

        with torch.no_grad(), autocast('cuda'):
            pred, _ = model(spad, clean_rgb=(rgb if needs_rgb else None))

        pred_np = _gam(_to_01(pred, p99))[0, 0].cpu().numpy()
        preds_np[label] = pred_np

        # Extract offsets
        if mode in ('dcn_d0', 'dcn_d1', 'dcn_d2', 'dcn_d3'):
            with torch.no_grad():
                off_data[label] = dcn_offset(model, spad)
        elif mode == 'oracle_flow':
            with torch.no_grad():
                off_data[label] = oracle_offset(model, spad, rgb)
        elif mode == 'spynet_dcn':
            with torch.no_grad():
                off_data[label] = spynet_offset(model, spad)

    # ── Unified p99 from ALL offset sources ───────────────────────────────────
    mags = [np.sqrt(dy**2 + dx**2)
            for dy, dx in off_data.values()
            if dy is not None]
    p99_off = float(np.percentile(
        np.concatenate([m.ravel() for m in mags]), 99)) if mags else 1.

    hw    = (H, W)
    blank = np.zeros((H, W, 3), np.uint8)

    def pred_col(lbl, short):
        img = u8(preds_np.get(lbl, np.zeros((H, W))))
        return label_img(img, short)

    def off_col(lbl, tag):
        if lbl not in off_data or off_data[lbl][0] is None:
            return blank
        dy, dx = off_data[lbl]
        return label_img(hsv_flow(dy, dx, p99_off, hw), tag)

    spad_c = spad[0, CTR].float().cpu().numpy()

    # ── Individual full-res offset diagrams (one PNG per model, no downscaling) ─
    scene_dir = os.path.join(IND_OUT, f"{scene.replace(os.sep, '_')}_s{bi:04d}")
    os.makedirs(scene_dir, exist_ok=True)
    OFFSET_MODELS = [
        ('K_d0_dcn_h2',   'K_d0_H2'),
        ('K_d1_dcn_h4',   'K_d1_H4'),
        ('K_d2_dcn_h8',   'K_d2_H8'),
        ('K_d3_dcn_h16',  'K_d3_H16'),
        ('C_oracle_raft', 'Oracle_RAFT'),
        ('J_spynet_dcn',  'SpyNet_DCN'),
    ]
    legend_img = color_wheel_legend(H, W, p99_off)
    for lbl, short in OFFSET_MODELS:
        diagram = off_col(lbl, f'{short}  p99={p99_off:.1f}px')
        cv2.imwrite(os.path.join(scene_dir, f'{short}_offset.png'),
                    cv2.cvtColor(diagram, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(scene_dir, 'direction_legend.png'),
                cv2.cvtColor(legend_img, cv2.COLOR_RGB2BGR))

    row1 = hstack([
        label_img(u8(spad_c),                     'SPAD'),
        pred_col('L_ng_no_grad_loss',              'L_ng'),
        pred_col('L_single_frame',                 'L_single'),
        pred_col('A_no_align',                     'A_no_align'),
        pred_col('K_d0_dcn_h2',                    'K_d0'),
        pred_col('K_d1_dcn_h4',                    'K_d1'),
        pred_col('K_d2_dcn_h8',                    'K_d2'),
        pred_col('K_d3_dcn_h16',                   'K_d3'),
        pred_col('C_oracle_raft',                  'Oracle'),
        pred_col('J_spynet_dcn',                   'SpyNet'),
        label_img(u8(gt_np),                       'GT'),
    ])
    row2 = hstack([
        blank, blank, blank, blank,
        off_col('K_d0_dcn_h2',  f'K_d0 H/2  p99={p99_off:.1f}px'),
        off_col('K_d1_dcn_h4',  'K_d1 H/4'),
        off_col('K_d2_dcn_h8',  'K_d2 H/8'),
        off_col('K_d3_dcn_h16', 'K_d3 H/16'),
        off_col('C_oracle_raft','Oracle RAFT'),
        off_col('J_spynet_dcn', 'SpyNet DCN off'),
        legend_img,
    ])

    sep   = np.full((4, row1.shape[1], 3), 25, np.uint8)
    panel = np.concatenate([row1, sep, row2], 0)
    fname = f"{scene.replace(os.sep, '_')}_s{bi:04d}.png"
    cv2.imwrite(os.path.join(VIZ_OUT, fname),
                cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

print(f"\nDone. {len(samples)} panels → {VIZ_OUT}/")
