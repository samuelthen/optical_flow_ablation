#!/usr/bin/env python3
"""
train_quiver.py — Train QuantaMonoNet with the QUIVER physical forward model.

Forward model (from QUIVER ECCV'24 paper):
    Y ~ clip(Poisson(QE·θ + θ_dark) + Gauss(0, σ²_read), 0, bins) / bins

    QE        = 0.80          quantum efficiency
    θ_dark    = 1.6/2000      e-/pix/frame at 2000 fps  (≈ 0.0008, negligible)
    σ_read    = 0.20          e-/pix  read noise
    bins      = 7             3-bit ADC (Nbits=3, L=2³-1)

Normalisation: sequence-level alpha identical to v17 (mean over 11 frames),
so the mean input signal ≈ QE·PPP/bins ≈ 0.37 — same scale as v17 training.

Usage (identical CLI to train_ablation_v17.py):
    python3 train_quiver.py \
        --data_root /path/to/train \
        --ckpt_dir  runs/ablation_quiver/K_d2_dcn_h8 \
        --wandb_run K_d2_quiver \
        --mode dcn_d2 --epochs 100
"""
import importlib.util, os, sys
import numpy as np

# ── Load v17 module (without executing __main__) ──────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "train_ablation_v17",
    os.path.join(_ROOT, "train_ablation_v17.py"),
)
_v17 = importlib.util.module_from_spec(_spec)
sys.modules["train_ablation_v17"] = _v17
_spec.loader.exec_module(_v17)

# ── QUIVER physical forward model ─────────────────────────────────────────────
_QE         = 0.80
_DARK       = 1.6 / 2000   # e-/pix/frame at 2000 fps
_SIGMA_READ = 0.20          # e-/pix

def _sim_quiver(x_lin_patch: np.ndarray, alpha: float,
                bins: int, ctr: int, pct99_val: float) -> dict:
    """Replace v17 binomial sim with QUIVER Poisson+dark+read model.

    Identical sequence-level normalisation to v17:
        theta_t = alpha * x_lin_t.sum(RGB)   →  mean(theta_ctr) ≈ PPP
    Output normalised by /bins → [0,1], same range as v17 inputs.
    """
    T, h, w, _ = x_lin_patch.shape
    scaled = x_lin_patch * alpha          # (T, h, w, 3), mean(ctr) ≈ PPP
    frames = []
    for t in range(T):
        theta = scaled[t].sum(-1)         # (h, w)  RGB→mono photon flux
        lam   = _QE * theta + _DARK       # expected e-/pix (dark negligible)
        tmp   = np.random.poisson(lam=np.maximum(lam, 0)).astype(np.float32)
        tmp  += np.random.normal(0, _SIGMA_READ, tmp.shape).astype(np.float32)
        tmp   = np.clip(tmp, 0, bins).astype(np.float32) / bins
        frames.append(tmp)
    target_s = scaled[ctr].sum(-1).astype(np.float32)
    return dict(
        spad_mono_seq = np.stack(frames, 0),  # (T, h, w) ∈ [0,1]
        target_s      = target_s,             # (h, w) ∈ [0,∞), mean≈PPP
        pct99         = pct99_val,
        gain_center   = alpha,
    )

# Patch before any Dataset is instantiated — v17's QuantaMonoDataset.__getitem__
# looks up _sim_on_patch in the module namespace at call time, so this works.
_v17._sim_on_patch = _sim_quiver

# ── Re-export everything so this module can be imported like v17 ──────────────
from train_ablation_v17 import *   # noqa: F401,F403

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    _v17.main()
