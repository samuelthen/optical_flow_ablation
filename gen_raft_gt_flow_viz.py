#!/usr/bin/env python3
"""
Generate RAFT GT flow visualizations from dataset.

Produces 6 PNG visualizations showing:
  [center GT-gamma grayscale | RAFT flow HSV color visualization | flow magnitude heatmap]
"""

import os
import sys
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Constants (from train_ablation_v3.py)
# ─────────────────────────────────────────────────────────────────────────────
SEQ_LEN  = 11
HALF_WIN = SEQ_LEN // 2
PPP      = 3.25
BINS     = 7


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions from train_ablation_v3.py
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    scene_key  : str
    frame_paths: List[str]
    center_idx : int


def _read_rgb(path: str, size: tuple) -> np.ndarray:
    """Read an image to float32 RGB [0,1] at the requested square size."""
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        raise FileNotFoundError(path) from e

    w, h = img.size
    if h != w:
        sq = min(h, w)
        left = (w - sq) // 2
        top  = (h - sq) // 2
        img  = img.crop((left, top, left + sq, top + sq))

    tw, th = size  # (width, height)
    if img.size != (tw, th):
        img = img.resize((tw, th), Image.LANCZOS)

    return np.array(img, dtype=np.float32) / 255.0


def _scenes_with_min_pngs(root_dir, min_n):
    found = []
    for d, _, files in os.walk(root_dir):
        if sum(1 for f in files if f.lower().endswith(".png")) >= min_n:
            found.append(d)
    return sorted(found)


def _sorted_pngs(d):
    return sorted(
        os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".png"))


def build_train_eval_samples(root_dir, eval_frac=0.1, seed=42,
                              min_frames=SEQ_LEN):
    dirs = _scenes_with_min_pngs(root_dir, min_frames)
    if not dirs:
        raise RuntimeError(f"No scenes with >= {min_frames} PNGs under {root_dir}")
    rng  = random.Random(seed)
    dirs = dirs[:]
    rng.shuffle(dirs)
    if len(dirs) == 1:
        train_dirs, eval_dirs = dirs, []
    else:
        n_eval     = max(1, min(int(round(len(dirs) * eval_frac)), len(dirs)-1))
        eval_dirs  = dirs[:n_eval]
        train_dirs = dirs[n_eval:]
    train_samples = [
        Sample(os.path.relpath(d, root_dir), _sorted_pngs(d), HALF_WIN)
        for d in train_dirs]
    eval_samples = [
        Sample(os.path.relpath(d, root_dir),
               _sorted_pngs(d)[w*SEQ_LEN:(w+1)*SEQ_LEN], HALF_WIN)
        for d in eval_dirs
        for w in range(len(_sorted_pngs(d)) // SEQ_LEN)]
    print(f"[split] train_scenes={len(train_dirs)}  eval_scenes={len(eval_dirs)}  "
          f"train_samples={len(train_samples)}  eval_samples={len(eval_samples)}")
    return train_samples, eval_samples


def _load_raft():
    """Load pretrained RAFT large, frozen."""
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    model = raft_large(weights=Raft_Large_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _raft_flows_half(raft_model, clean_gamma: torch.Tensor,
                     center: int) -> torch.Tensor:
    """
    Compute RAFT flows between center and all other frames.
    clean_gamma : (B, T, H, W) gamma-corrected grayscale [0,1]
    Returns     : (B, T-1, 2, H/2, W/2) — (dy, dx) at H/2×W/2
    """
    B, T, H, W = clean_gamma.shape
    Hh, Wh = H // 2, W // 2
    gamma_half = F.avg_pool2d(
        clean_gamma.view(B * T, 1, H, W), 2
    ).view(B, T, Hh, Wh)
    ctr = gamma_half[:, center].unsqueeze(1).repeat(1, 3, 1, 1) * 255.0
    flows = []
    with torch.no_grad():
        for t in range(T):
            if t == center:
                continue
            nbr        = gamma_half[:, t].unsqueeze(1).repeat(1, 3, 1, 1) * 255.0
            # raft_model(image1, image2) gives flow FROM image1 TO image2.
            flow_preds = raft_model(ctr, nbr)
            flow_half  = flow_preds[-1]   # (B, 2, Hh, Wh): RAFT (dx, dy)
            flows.append(torch.stack(
                [flow_half[:, 1], flow_half[:, 0]], dim=1))  # → (dy, dx)
    return torch.stack(flows, dim=1)   # (B, T-1, 2, Hh, Wh)


# ─────────────────────────────────────────────────────────────────────────────
# Flow visualization
# ─────────────────────────────────────────────────────────────────────────────
def flow_to_hsv(flow: np.ndarray) -> np.ndarray:
    """
    Convert optical flow (dy, dx) to HSV visualization (H, W, 3).
    H = hue from angle, S = 1, V = magnitude.
    """
    dy, dx = flow[0], flow[1]
    rad = np.sqrt(dy**2 + dx**2)
    rad_max = np.percentile(rad, 99) + 1e-8
    rad = np.clip(rad / rad_max, 0, 1)
    
    # Angle: atan2(dy, dx) → [0, 2π]
    angle = np.arctan2(dy, dx)
    hue = ((angle + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    sat = np.ones_like(hue, dtype=np.uint8) * 255
    val = (rad * 255).astype(np.uint8)
    
    hsv = np.stack([hue, sat, val], axis=-1)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return rgb


def magnitude_to_heatmap(flow: np.ndarray) -> np.ndarray:
    """Convert flow magnitude to heatmap (H, W, 3) using cv2.COLORMAP_JET."""
    dy, dx = flow[0], flow[1]
    mag = np.sqrt(dy**2 + dx**2)
    mag_max = np.percentile(mag, 99) + 1e-8
    mag = np.clip(mag / mag_max, 0, 1)
    mag_u8 = (mag * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(mag_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)


def create_viz_panel(gray_center: np.ndarray, flow_dy_dx: np.ndarray) -> np.ndarray:
    """
    Create 3-column panel:
      [center GT-gamma grayscale | RAFT flow HSV | flow magnitude heatmap]
    All images at H/2×W/2.
    """
    # Gray center as RGB (repeated channels)
    gray_rgb = np.stack([gray_center, gray_center, gray_center], axis=-1)
    gray_rgb = (gray_rgb * 255).astype(np.uint8)
    
    # Flow visualizations
    flow_hsv = flow_to_hsv(flow_dy_dx)
    flow_mag = magnitude_to_heatmap(flow_dy_dx)
    
    # Concatenate horizontally
    panel = np.hstack([gray_rgb, flow_hsv, flow_mag])
    return panel


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    dataset_root = "/home/samuel/dataset/i2-2kfps_v1_png/train"
    img_size = 512
    viz_dir = "runs/raft_gt_flow_viz"
    
    print(f"[info] Loading dataset from {dataset_root}...")
    train_samples, eval_samples = build_train_eval_samples(
        dataset_root, eval_frac=0.1, seed=42)
    
    print(f"[info] Loading RAFT model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raft = _load_raft().to(device).eval()
    
    os.makedirs(viz_dir, exist_ok=True)
    written_files = []
    
    # Process first 6 eval samples
    n_viz = min(6, len(eval_samples))
    print(f"[info] Generating {n_viz} visualizations...")
    
    for idx in range(n_viz):
        sample = eval_samples[idx]
        print(f"  [{idx+1}/{n_viz}] {sample.scene_key}...")
        
        # Load 11-frame RGB sequence
        seq_rgb = np.stack([
            _read_rgb(path, (img_size, img_size))
            for path in sample.frame_paths
        ], axis=0)  # (T, H, W, 3)
        
        # Build clean_gamma
        clean_gamma = (0.299 * seq_rgb[..., 0] +
                       0.587 * seq_rgb[..., 1] +
                       0.114 * seq_rgb[..., 2]).astype(np.float32)  # (T, H, W)
        
        # Convert to torch, add batch dim
        clean_gamma_t = torch.from_numpy(clean_gamma).unsqueeze(0).to(device)
        # (1, T, H, W)
        
        # Compute RAFT flows
        flows = _raft_flows_half(raft, clean_gamma_t, center=HALF_WIN)
        # flows : (1, T-1, 2, Hh, Wh)
        
        # Extract flow for t=HALF_WIN-1 -> HALF_WIN (center-1 -> center)
        # In flows tensor: flows[:, center-1] corresponds to frame at t=center-1
        # Actually, let me check the indexing:
        # _raft_flows_half iterates t in range(T), skipping t==center
        # So the flows list has indices: 0, 1, ..., center-1, center+1, ..., T-1
        # stacked as flows[:, 0], flows[:, 1], ... flows[:, T-2]
        # where flows[:, 0] = flow from t=0 to center
        #       flows[:, 1] = flow from t=1 to center
        #       ...
        #       flows[:, center-1] = flow from t=center-1 to center
        #       flows[:, center] = flow from t=center+1 to center
        # So we want flows[:, center-1]
        
        flow_idx = HALF_WIN - 1
        flow_t = flows[0, flow_idx].cpu().numpy()  # (2, Hh, Wh)
        
        # Get center frame at H/2×W/2
        gamma_half = cv2.resize(clean_gamma[HALF_WIN], 
                                (img_size // 2, img_size // 2),
                                interpolation=cv2.INTER_LINEAR)
        
        # Create panel
        panel = create_viz_panel(gamma_half, flow_t)
        
        # Save PNG
        scene_name = os.path.basename(sample.scene_key)
        out_name = f"raft_gt_flow_{idx:02d}_{scene_name}.png"
        out_path = os.path.join(viz_dir, out_name)
        
        Image.fromarray(panel).save(out_path)
        written_files.append(out_name)
        print(f"      → {out_path}")
    
    # Write README
    readme_path = os.path.join(viz_dir, "README.txt")
    with open(readme_path, "w") as f:
        f.write("RAFT GT Flow Visualizations\n")
        f.write("============================\n\n")
        f.write("Each PNG is a 3-column panel at 512×256 (H/2×W/2):\n\n")
        f.write("  Column 1: Center frame (GT-gamma grayscale)\n")
        f.write("  Column 2: RAFT Flow (HSV color: hue=angle, saturation=1, value=magnitude)\n")
        f.write("  Column 3: Flow Magnitude Heatmap (CV2.COLORMAP_JET)\n\n")
        f.write("Files:\n")
        for fname in written_files:
            f.write(f"  - {fname}\n")
    
    written_files.append("README.txt")
    
    print(f"\n[done] Generated {len(written_files)} files:")
    for fname in written_files:
        print(f"  {os.path.join(viz_dir, fname)}")


if __name__ == "__main__":
    main()
