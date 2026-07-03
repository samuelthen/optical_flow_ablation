#!/usr/bin/env python3
"""
QUIVER reference model — "Layer 1" reproduction.
──────────────────────────────────────────────────
Runs QUIVER's released checkpoint (quiver_best_p5f5_3.25PPP.pth, same file
as checkpoints/quiver_3p25ppp_real.pth — identical md5) under their OWN
published QIS sensor forward model (code/common/qis_utils.py::
sensor_image_simulation, called with the unmodified defaults from
code/quiver/quiver_qis_input_args.py::sensor_args — FWC=200, avg_PPP=3.25,
gain=0.5*(7/3.25), Nbits=3, QE=0.8, theta_dark=1.6, sigma_read=0.2,
clicks_per_frame=1), on the I2 test split (i2-2kfps_v1_png/test, 31 scenes,
non-overlapping 11-frame windows — same split/windowing as eval_quiver.py).

Ground truth follows QUIVER's own convention: grayscale pixel value / 255
(NOT our gamma-linearized photon-domain target_01 used elsewhere) — this
matches how their train/val dataloaders normalize gt_seq, so pred and GT
are compared in the same domain the paper reports numbers in.

QUIVER.forward(x) returns (preden, out1, out2, out3):
  preden : per-frame single-image denoiser output, full T frames, full res
  out1   : final burst-fused reconstruction, center frame only, full res
We score BOTH the final output (out1) and the intermediate per-frame
denoiser (preden, center frame) — one inference run recovers both numbers.

Metrics (metric_psnr / metric_ssim / metric_lpips) are verbatim copies of
the implementations in eval_quiver.py ("your evaluation code") — no
QUIVER-specific rescaling, no gamma correction, applied directly in the
[0,1] pixel domain both sides already share.

Repo: /home/samuel/reference/Quanta_Video_Restoration-QUIVER-
Commit: be4324d8e268b686f48394f644fe6a5aeb8fa915 (HEAD, "Update README.md")
        NOTE: qis_utils.py / quiver_qis_dataloader.py / quiver_qis_input_args.py
        have local uncommitted edits (see `git diff` in that repo) that add
        an opt-in `--forward_model spad_mono` path used elsewhere in this
        project; sensor_image_simulation() itself (the legacy/published QIS
        model used here) and the sensor_args() defaults are untouched by
        those edits.

Results saved to runs/test_results_QUIVER_legacy_sim/
  summary.csv, per_window.csv, viz PNGs
"""

import os, sys, math, csv, argparse, importlib.util
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--device',  default='cuda:0')
p.add_argument('--out_dir', default='')
args = p.parse_args()

DEVICE    = torch.device(args.device)
ROOT      = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = '/home/samuel/dataset/i2-2kfps_v1_png/test'
QUIVER_ROOT = '/home/samuel/reference/Quanta_Video_Restoration-QUIVER-'
CKPT      = os.path.join(QUIVER_ROOT, 'checkpoints', 'quiver_3p25ppp_real.pth')
OUT_DIR   = args.out_dir or os.path.join(ROOT, 'runs', 'test_results_QUIVER_legacy_sim')
os.makedirs(OUT_DIR, exist_ok=True)

SEQ_LEN, PAST, FUTURE = 11, 5, 5
CENTER = SEQ_LEN // 2   # 5

# ── Published QIS sensor defaults (code/quiver/quiver_qis_input_args.py::sensor_args) ─
FWC          = 200
AVG_PPP      = 3.25
GAIN         = 0.5 * (7 / 3.25)
NBITS        = 3
QE           = 0.8
THETA_DARK   = 1.6
SIGMA_READ   = 0.2
CLICKS_PER_FRAME = 1   # N
QIS_MAX = (2 ** NBITS) - 1   # 7

# ── QUIVER model + its own qis_utils (legacy sensor_image_simulation) ─────────
sys.path.insert(0, os.path.join(QUIVER_ROOT, 'code', 'quiver'))
sys.path.insert(0, os.path.join(QUIVER_ROOT, 'code', 'common'))
import quiver_qis_model
import qis_utils

quiver_args = type('Args', (), dict(
    n_features=64, n_blocks=12,
    future_frames=FUTURE, past_frames=PAST,
    inp_ch=1, activation='gelu',
    spynet_path='', load_spynet_weights=False,
))()

print("Loading QUIVER model…")
model = quiver_qis_model.QUIVER(quiver_args).to(DEVICE)
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
missing, unexpected = model.load_state_dict(sd, strict=False)
if missing:    print(f"  WARNING  missing keys:    {missing[:5]}")
if unexpected: print(f"  WARNING  unexpected keys: {unexpected[:5]}")
model.eval()
n_params = sum(x.numel() for x in model.parameters() if x.requires_grad)
print(f"  QUIVER loaded  ({n_params/1e6:.2f}M params)  ckpt={CKPT}")

# ── LPIPS ──────────────────────────────────────────────────────────────────────
import lpips as lpips_lib
lpips_fn = lpips_lib.LPIPS(net='alex').to(DEVICE)
lpips_fn.eval()

# ── Metrics (verbatim from eval_quiver.py — "our evaluation code") ───────────
def metric_psnr(pred_t: torch.Tensor, gt_t: torch.Tensor) -> float:
    mse = F.mse_loss(pred_t, gt_t).item()
    return 100.0 if mse == 0.0 else 10.0 * math.log10(1.0 / mse)

def metric_ssim(pred_np: np.ndarray, gt_np: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as _ssim
    return float(_ssim(pred_np, gt_np, data_range=1.0))

def metric_lpips(pred_t: torch.Tensor, gt_t: torch.Tensor) -> float:
    pp = pred_t.expand(-1, 3, -1, -1) * 2 - 1
    gg = gt_t.expand(-1, 3, -1, -1)   * 2 - 1
    with torch.no_grad():
        return float(lpips_fn(pp.float(), gg.float()).item())

# ── Grayscale loading matching QUIVER's own frames_extraction (default args:
#    downsample=None -> NO crop/resize, just pad H,W up to a multiple of 4;
#    our 512x1024 frames are already multiples of 4, so this is a no-op) ──────
def load_gray_native(path: str) -> np.ndarray:
    img = cv2.imread(path)                       # BGR uint8
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # published simulator expects grayscale
    h, w = img.shape
    out_shape = (w + (w % 4), h + (h % 4))        # cv2.resize wants (W,H)
    if (w, h) != out_shape:
        img = cv2.resize(img, out_shape, interpolation=cv2.INTER_CUBIC)
    return img.astype(np.float32)   # raw pixel domain [0,255], as their sim expects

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
results = {'final': {'psnr': [], 'ssim': [], 'lpips': []},
           'preden': {'psnr': [], 'ssim': [], 'lpips': []}}
per_rows = []

scenes = sorted(d for d in os.listdir(TEST_ROOT)
                if os.path.isdir(os.path.join(TEST_ROOT, d)))
print(f"\n{len(scenes)} test scenes  →  results in {OUT_DIR}\n")

for scene in tqdm(scenes, desc='Scenes'):
    sdir = os.path.join(TEST_ROOT, scene)
    pngs = sorted(f for f in os.listdir(sdir) if f.lower().endswith('.png'))
    wins = [pngs[i:i + SEQ_LEN]
            for i in range(0, len(pngs) - SEQ_LEN + 1, SEQ_LEN)]

    scene_dir = os.path.join(OUT_DIR, scene)
    os.makedirs(scene_dir, exist_ok=True)

    for w_idx, window in enumerate(wins):
        if len(window) < SEQ_LEN:
            continue

        gt_seq = np.stack([load_gray_native(os.path.join(sdir, f)) for f in window])  # (T,H,W) [0,255]

        # ── QUIVER's own published QIS forward model ──────────────────────────
        qis_seq = qis_utils.sensor_image_simulation(
            AVG_PPP, gt_seq, QE, THETA_DARK, SIGMA_READ,
            CLICKS_PER_FRAME, NBITS, GAIN)          # (T,H,W) in [0, QIS_MAX]

        gt_01  = gt_seq[CENTER] / 255.0
        qis_01 = qis_seq / QIS_MAX

        qis_t = (torch.from_numpy(qis_01.astype(np.float32))
                 .unsqueeze(0).unsqueeze(2)          # (1,T,1,H,W)
                 .to(DEVICE).float())
        gt_t  = torch.from_numpy(gt_01.astype(np.float32)
                                  ).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1,1,H,W)

        # Native 512x1024 resolution barely exceeds 24GB fp32 (GPUs here are
        # shared with another user's job); fp16 autocast halves activation
        # memory with negligible precision impact on inference-only PSNR.
        # Metrics below are cast back to fp32.
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            preden, out1, _, _ = model(qis_t)

        pred_final  = torch.clamp(out1[:, 0, :, :, :], 0, 1).float()          # (1,1,H,W)
        pred_preden = torch.clamp(preden[:, CENTER, :, :, :], 0, 1).float()   # (1,1,H,W)

        pred_final_np  = pred_final[0, 0].cpu().numpy()
        pred_preden_np = pred_preden[0, 0].cpu().numpy()
        gt_np          = gt_t[0, 0].cpu().numpy()

        row = {'scene': scene, 'window': w_idx}
        for tag, pred_t, pred_np in [('final', pred_final, pred_final_np),
                                      ('preden', pred_preden, pred_preden_np)]:
            ps = metric_psnr(pred_t, gt_t)
            ss = metric_ssim(pred_np, gt_np)
            ls = metric_lpips(pred_t, gt_t)
            results[tag]['psnr'].append(ps)
            results[tag]['ssim'].append(ss)
            results[tag]['lpips'].append(ls)
            row[f'psnr_{tag}']  = f'{ps:.4f}'
            row[f'ssim_{tag}']  = f'{ss:.4f}'
            row[f'lpips_{tag}'] = f'{ls:.4f}'
        per_rows.append(row)

        # ── Visualisation ──────────────────────────────────────────────────────
        panels = [
            add_label(u8(qis_01[CENTER]),   'QIS input (legacy sim)'),
            add_label(u8(pred_preden_np),   'QUIVER preden', float(row['psnr_preden'])),
            add_label(u8(pred_final_np),    'QUIVER final',  float(row['psnr_final'])),
            add_label(u8(gt_np),            'GT'),
        ]
        strip = hstack(panels)
        cv2.imwrite(os.path.join(scene_dir, f'win{w_idx:02d}.png'),
                    cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

# ── Aggregate ─────────────────────────────────────────────────────────────────
agg = {}
for tag in ('final', 'preden'):
    agg[tag] = {k: float(np.mean(v)) for k, v in results[tag].items()}

print("\n" + "=" * 70)
print(f"{'':22}  {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
print(f"{'QUIVER final (out1)':22}  {agg['final']['psnr']:8.3f} {agg['final']['ssim']:8.4f} {agg['final']['lpips']:8.4f}")
print(f"{'QUIVER preden':22}  {agg['preden']['psnr']:8.3f} {agg['preden']['ssim']:8.4f} {agg['preden']['lpips']:8.4f}")
print("=" * 70)
print(f"Target (reviewer's Layer-1 check): final ≈26.2 dB, preden ≈21.9 dB")

# ── Write CSVs ────────────────────────────────────────────────────────────────
sum_path = os.path.join(OUT_DIR, 'summary.csv')
with open(sum_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['stage', 'psnr', 'ssim', 'lpips'])
    w.writeheader()
    for tag in ('final', 'preden'):
        w.writerow({'stage': tag,
                    'psnr': f"{agg[tag]['psnr']:.4f}",
                    'ssim': f"{agg[tag]['ssim']:.4f}",
                    'lpips': f"{agg[tag]['lpips']:.4f}"})

win_path = os.path.join(OUT_DIR, 'per_window.csv')
with open(win_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
    w.writeheader()
    w.writerows(per_rows)

print(f"\nSaved:\n  {sum_path}\n  {win_path}\n  {OUT_DIR}/<scene>/win*.png")
