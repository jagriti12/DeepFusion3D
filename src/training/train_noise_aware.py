# Training_noise_v4_TEMPORAL.py
# -----------------------------------------------------------------------------
# Train on CHICKENBONE_V3 (NPZ shards) — v4 TEMPORAL architecture
#
# KEY CHANGES vs v3_smooth_balanced:
#   [FIX 1] Loss weights: w_state=3.0, w_trans=1.5 (state no longer drowned)
#   [FIX 1] w_trans_sparsity REMOVED — was causing thrT→0.05 collapse & sw chatter
#   [FIX 1] w_tv_state reduced to 0.05 (gentle only)
#   [FIX 1] w_consistency reduced to 0.3 (reduce conflicting gradients)
#   [FIX 2] Default lr=2e-4 (was 2e-5; 10× increase for training-from-scratch)
#   [FIX 3] Architecture: VoxBranchTemporal + KDEBranchTemporal preserve T dim
#            TemporalBackbone: bidirectional GRU over T=32 sequence
#            Task-specific 2-layer MLP heads per task (ADS/FOLD × state/trans)
#            Dead-weight inner heads removed (TemporalFusionHead → TemporalBackbone)
#   [FIX 4] Label smoothing on state targets (smooth=0.05–0.1)
#   [FIX 4] Median-filter post-processing at inference (postproc_median_size=1 = off)
#   [DIAG]  Logit std diagnostics to detect head collapse
#   [DIAG]  Per-xbin accuracy logged each epoch (reveals which switching regime fails)
#   [DIAG]  Gradient norm warnings for exploding/vanishing grads
#
# NOTE on --trans_dilate 0:
#   Setting trans_dilate=0 means transition labels are NOT dilated during training.
#   This gives sharper transition boundaries in y_trans_d / y_tfs_d.
#   Recommended when t_bins=32 (bins are wide enough that exact alignment matters less).
#   Use trans_dilate=1 if you want a 1-bin tolerance during training loss.
#
# NOTE on --postproc_median_size 1:
#   Size=1 means median filter is a no-op. Set to 3 to enable 1-bin smoothing at inference.
#
# Dataset NPZ keys expected (from v3 SAVEKEYS simulator):
#   vox, kde_xy, kde_xz, kde_yz, state_bins, trans_bins, mode, traj_id, start_win,
#   ksum_dtbin, dt_bin, xyz_coord, Deff_obs_corr_um2_s (optional)
#
# Recommended launch:
#   python Training_noise_v4_TEMPORAL.py \
#     --parts_dir  ".../SIM_CHICKENBONE_V3" \
#     --out_dir    ".../TRAIN_RUNS/v4_temporal" \
#     --shard_prefix "CHICKENBONE_V3" \
#     --bins 32 --t_bins 32 \
#     --epochs 120 --patience 20 --batch 32 \
#     --lr 2e-4 --wd 1e-4 \
#     --w_state 3.0 --w_trans 1.5 --w_dice 0.3 \
#     --w_consistency 0.3 --w_tv_state 0.05 \
#     --w_trans_sparsity 0.0 \
#     --label_smooth_state 0.05 \
#     --postproc_median_size 1 \
#     --trans_dilate 0 --eval_trans_tol 1 \
#     --xbin_count 18 --grad_clip 1.0 \
#     --save_analysis
# -----------------------------------------------------------------------------

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import math
import glob
import argparse
import zipfile
import shutil
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    from scipy.ndimage import median_filter as scipy_median_filter
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False


# =============================================================================
# Utilities
# =============================================================================

def set_seed(seed: int):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)

def count_switches(x: np.ndarray) -> int:
    x = np.asarray(x).astype(int)
    return int(np.sum(x[1:] != x[:-1])) if x.size > 1 else 0

def trans_from_state_tensor(y_state: torch.Tensor) -> torch.Tensor:
    """Derive transition labels from hard state predictions."""
    ys = (y_state > 0.5).float()
    d  = torch.abs(ys[:, 1:] - ys[:, :-1])
    z0 = torch.zeros((ys.shape[0], 1), device=ys.device, dtype=ys.dtype)
    return torch.cat([z0, (d > 0).float()], dim=1)

def dilate_1d_binary(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    x = x.unsqueeze(1)
    x = F.max_pool1d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return x.squeeze(1)

def bin_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred)) if y_true.size else 0.0

def bin_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    d  = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else 0.0

def bin_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return 0.5 * (bin_f1(y_true, y_pred) + bin_f1(1 - y_true, 1 - y_pred))

def _dilate_np(a: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return a
    out = a.copy()
    for i in range(len(a)):
        if a[i] == 1:
            out[max(0, i - r):min(len(a), i + r + 1)] = 1
    return out

def tv_loss_probs(p: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Total-variation loss on per-bin state probabilities (B, T)."""
    if p.shape[1] < 2:
        return torch.tensor(0.0, device=p.device)
    dp = torch.abs(p[:, 1:] - p[:, :-1])
    if mask is not None:
        m = mask[:, 1:] * mask[:, :-1]
        return (dp * m).sum() / (m.sum() + 1e-6)
    return dp.mean()

def smooth_predictions_1d(probs: np.ndarray, size: int = 3) -> np.ndarray:
    """[FIX 4] Median-filter post-processing to reduce chatter."""
    if not _HAVE_SCIPY or size <= 1:
        return probs
    return scipy_median_filter(probs.astype(np.float32), size=int(size))


def init_weights(module: nn.Module) -> None:
    """
    [FIX 5] Targeted weight initialization.

    Root cause of state_logit_std≈0.009:
      xavier_uniform_(gain=0.5) on EVERY Linear was attenuating signal ~2× per layer.
      With 5+ layers: 0.5^5 = 0.03 → final logit std ≈ 0.01 regardless of output init.

    Fix:
      - Conv: kaiming (standard, no gain reduction)
      - Linear (intermediate): standard xavier gain=1.0
      - GRU weight_hh only: orthogonal gain=0.5 (recurrent stability, not feed-forward)
      - GRU weight_ih: standard xavier gain=1.0
      - State head final Linear: normal std=0.5 → logit std ~0.3–0.5 at epoch 0
      - Trans head final Linear: normal std=0.1, bias=-1.0 (sparse start ~27% pos)
    """
    for name, m in module.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            nn.init.kaiming_uniform_(m.weight, a=0.0, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            # Standard xavier — no gain dampening on intermediate layers
            nn.init.xavier_uniform_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GRU):
            for pname, p in m.named_parameters():
                if "weight_hh" in pname:
                    # Orthogonal ONLY for recurrent weights (prevents exploding hidden state)
                    nn.init.orthogonal_(p, gain=0.5)
                elif "weight_ih" in pname:
                    nn.init.xavier_uniform_(p, gain=1.0)
                elif "bias" in pname:
                    nn.init.zeros_(p)
                    # Set GRU update-gate bias positive → encourages identity pass-through at start
                    n = p.shape[0] // 3
                    nn.init.ones_(p[n:2 * n])

    # Override final output layer of each head AFTER the general loop
    # State heads: std=0.5 so sigmoid(logit) spans [0.2, 0.8] from the start
    for attr in ["state_head_ads", "state_head_fold"]:
        head = getattr(module, attr, None)
        if head is not None and isinstance(head, nn.Sequential):
            last = list(head.children())[-1]
            if isinstance(last, nn.Linear):
                nn.init.normal_(last.weight, std=0.5)
                nn.init.zeros_(last.bias)

    # Trans heads: smaller std + negative bias → ~27% positive rate at init (close to true rate)
    for attr in ["trans_head_ads", "trans_head_fold"]:
        head = getattr(module, attr, None)
        if head is not None and isinstance(head, nn.Sequential):
            last = list(head.children())[-1]
            if isinstance(last, nn.Linear):
                nn.init.normal_(last.weight, std=0.1)
                nn.init.constant_(last.bias, -1.0)

    # logx_head: output is log10(ksum_dtbin) ≈ [-3, +1], mean≈-1
    # Init bias to mean of logx range, std small so it starts near the center
    logx_head = getattr(module, "logx_head", None)
    if logx_head is not None and isinstance(logx_head, nn.Sequential):
        last = list(logx_head.children())[-1]
        if isinstance(last, nn.Linear):
            nn.init.normal_(last.weight, std=0.05)
            nn.init.constant_(last.bias, -1.0)   # start predicting midpoint of [-3, +1]

def label_smooth(y: torch.Tensor, smooth: float = 0.1) -> torch.Tensor:
    """[FIX 4] Smooth hard {0,1} labels toward 0.5 to reduce over-confidence."""
    return y * (1.0 - smooth) + 0.5 * smooth


# =============================================================================
# Losses
# =============================================================================

class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets, mask=None):
        p = torch.sigmoid(logits)
        if mask is None:
            mask = torch.ones_like(targets)
        p       = p * mask
        targets = targets * mask
        num = 2.0 * torch.sum(p * targets, dim=1) + self.eps
        den = torch.sum(p, dim=1) + torch.sum(targets, dim=1) + self.eps
        return 1.0 - torch.mean(num / den)


class FocalBCEWithLogits(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.tensor(1.0))

    def forward(self, logits, targets, mask=None):
        if mask is None:
            mask = torch.ones_like(targets)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        p   = torch.sigmoid(logits)
        pt  = p * targets + (1 - p) * (1 - targets)
        focal = (self.alpha * targets + (1 - self.alpha) * (1 - targets)) * (1 - pt).pow(self.gamma)
        return (focal * bce * mask).sum() / (mask.sum() + 1e-6)


# =============================================================================
# NPZ shard loading
# =============================================================================

REQUIRED_KEYS = [
    "vox", "kde_xy", "kde_xz", "kde_yz",
    "state_bins", "trans_bins",
    "mode", "traj_id", "start_win",
    "ksum_dtbin", "dt_bin",
]
OPTIONAL_KEYS = [
    "xyz_coord", "Deff_obs_corr_um2_s", "Deff_obs_um2_s",
]


def list_npz_shards(parts_dir: str, name_prefix: str = "") -> List[str]:
    if name_prefix:
        shards = sorted(glob.glob(os.path.join(parts_dir, f"{name_prefix}_arrays_part*.npz")))
    else:
        shards = []
    if not shards:
        shards = sorted(glob.glob(os.path.join(parts_dir, "*_arrays_part*.npz")))
    if not shards:
        raise FileNotFoundError(f"No NPZ shards found in: {parts_dir}")
    print(f"[shards] Found {len(shards)} NPZ shards")
    return shards


def default_cache_dir(parts_dir: str, dataset_name: str) -> str:
    home = os.path.expanduser("~")
    return os.path.join(home, "npz_mmap_cache", os.path.basename(parts_dir), dataset_name)


def _cache_path(cache_dir: str, shard_path: str, key: str) -> str:
    base = os.path.splitext(os.path.basename(shard_path))[0]
    return os.path.join(cache_dir, base, f"{key}.npy")


def extract_npz_to_cache(shard_path: str, cache_dir: str, keys: List[str]) -> Dict[str, str]:
    out = {}
    base_dir = os.path.join(cache_dir, os.path.splitext(os.path.basename(shard_path))[0])
    ensure_dir(base_dir)
    with zipfile.ZipFile(shard_path, "r") as zf:
        names = set(zf.namelist())
        for key in keys:
            member = f"{key}.npy"
            dst = _cache_path(cache_dir, shard_path, key)
            out[key] = dst
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            if member not in names:
                out[key] = ""
                continue
            ensure_dir(os.path.dirname(dst))
            with zf.open(member, "r") as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
    return out


class ShardStore:
    """Memory-mapped accessor for one NPZ shard."""

    def __init__(self, shard_path: str, cache_dir: str, dt_bin_fallback: float):
        self.shard_path      = shard_path
        self.dt_bin_fallback = float(dt_bin_fallback)

        paths = extract_npz_to_cache(shard_path, cache_dir, REQUIRED_KEYS + OPTIONAL_KEYS)

        for k in REQUIRED_KEYS:
            if not paths.get(k):
                raise KeyError(f"Missing required key '{k}' in: {shard_path}")

        self.vox        = np.load(paths["vox"],        mmap_mode="r")
        self.kxy        = np.load(paths["kde_xy"],     mmap_mode="r")
        self.kxz        = np.load(paths["kde_xz"],     mmap_mode="r")
        self.kyz        = np.load(paths["kde_yz"],     mmap_mode="r")
        self.state_bins = np.load(paths["state_bins"], mmap_mode="r")
        self.trans_bins = np.load(paths["trans_bins"], mmap_mode="r")
        self.mode_arr   = np.load(paths["mode"],       mmap_mode="r")
        self.traj_id    = np.load(paths["traj_id"],    mmap_mode="r")
        self.start_win  = np.load(paths["start_win"],  mmap_mode="r")
        self.ksum_dtbin = np.load(paths["ksum_dtbin"], mmap_mode="r")

        self.dt_bin_arr = None
        if paths.get("dt_bin") and os.path.exists(paths["dt_bin"]):
            self.dt_bin_arr = np.load(paths["dt_bin"], mmap_mode="r")

        self.xyz_coord = None
        if paths.get("xyz_coord") and os.path.exists(paths["xyz_coord"]):
            self.xyz_coord = np.load(paths["xyz_coord"], mmap_mode="r")

        self.Deff_corr = None
        if paths.get("Deff_obs_corr_um2_s") and os.path.exists(paths["Deff_obs_corr_um2_s"]):
            self.Deff_corr = np.load(paths["Deff_obs_corr_um2_s"], mmap_mode="r")

        self.N = int(self.traj_id.shape[0])

    def get_dt_bin(self, i: int) -> float:
        if self.dt_bin_arr is None:
            return self.dt_bin_fallback
        v = self.dt_bin_arr[i]
        return float(v) if np.ndim(v) == 0 else float(v.item())

    def get_logx(self, i: int) -> float:
        v = self.ksum_dtbin[i]
        kdt = float(v) if np.ndim(v) == 0 else float(v.item())
        return float(np.log10(max(kdt, 1e-12)))

    def get_xyz(self, i: int) -> Optional[np.ndarray]:
        """Return xyz_coord[i] as (N_frames, 3) float32, or None if unavailable."""
        if self.xyz_coord is None:
            return None
        xyz = np.asarray(self.xyz_coord[i], dtype=np.float32)
        if xyz.ndim == 1:
            xyz = xyz.reshape(-1, 3)
        return xyz  # (N_frames, 3)


def compute_kinetic_features(xyz: np.ndarray, t_bins: int, dt_s: float) -> np.ndarray:
    """
    Compute per-time-bin kinetic features from raw trajectory xyz positions.

    These are the features the spatial (vox/KDE) branches cannot see:
      - log_Deff    : log10(D_eff µm²/s) — the chickenbone y-axis
      - log_MSD     : log10(mean squared displacement per step)
      - disp_std    : std of step sizes (heterogeneity within bin)
      - step_autocorr: lag-1 autocorrelation of step sizes (persistence)

    Args:
        xyz    : (N_frames, 3) raw positions in µm (or consistent units)
        t_bins : number of time bins T
        dt_s   : frame interval in seconds

    Returns:
        feats : (T, 4) float32, log-scaled and clipped to [-6, 6]
    """
    N_frames = xyz.shape[0]
    frames_per_bin = max(1, N_frames // t_bins)
    feats = np.zeros((t_bins, 4), dtype=np.float32)

    for tb in range(t_bins):
        start = tb * frames_per_bin
        end   = min(N_frames, start + frames_per_bin)
        seg   = xyz[start:end]  # (frames_per_bin, 3)

        if len(seg) < 2:
            # Not enough frames — leave as zero (will be masked implicitly)
            continue

        steps = np.diff(seg, axis=0)                        # (K, 3)
        sq_disp = np.sum(steps ** 2, axis=1)                # (K,)
        msd = float(np.mean(sq_disp))

        # Deff from 3D MSD: MSD = 6 * D * dt
        Deff = msd / (6.0 * dt_s + 1e-30)

        # Step-size std (heterogeneity: high in fast-switching bins)
        step_norms = np.sqrt(sq_disp)
        disp_std = float(np.std(step_norms)) if len(step_norms) > 1 else 0.0

        # Lag-1 autocorrelation of step norms (persistence vs anti-persistence)
        if len(step_norms) > 2:
            s   = step_norms - step_norms.mean()
            var = float(np.dot(s, s))
            if var > 1e-30:
                autocorr = float(np.dot(s[:-1], s[1:])) / var
            else:
                autocorr = 0.0
        else:
            autocorr = 0.0

        # Log-scale Deff and MSD; clip to [-6, 6] for stability
        feats[tb, 0] = float(np.clip(np.log10(max(Deff, 1e-10)), -6.0, 6.0))
        feats[tb, 1] = float(np.clip(np.log10(max(msd,  1e-10)), -6.0, 6.0))
        feats[tb, 2] = float(np.clip(disp_std,   -6.0, 6.0))
        feats[tb, 3] = float(np.clip(autocorr,   -1.0, 1.0))

    return feats  # (T, 4)


def scan_all_traj_ids(shard_paths: List[str], cache_dir: str, dt_bin_fallback: float) -> np.ndarray:
    all_ids = []
    for sp in shard_paths:
        st = ShardStore(sp, cache_dir, dt_bin_fallback)
        all_ids.append(np.unique(np.asarray(st.traj_id, dtype=np.int64)))
    return np.unique(np.concatenate(all_ids)) if all_ids else np.array([], dtype=np.int64)


def make_global_splits(all_traj_ids: np.ndarray, seed: int):
    rng  = np.random.default_rng(int(seed))
    uniq = np.array(all_traj_ids, dtype=np.int64)
    rng.shuffle(uniq)
    n       = len(uniq)
    n_train = int(round(0.80 * n))
    n_val   = int(round(0.10 * n))
    return uniq[:n_train], uniq[n_train:n_train + n_val], uniq[n_train + n_val:]


# =============================================================================
# Dataset
# =============================================================================

class ChickenboneDataset(Dataset):
    def __init__(
        self,
        shard_paths:     List[str],
        cache_dir:       str,
        split_traj_ids:  np.ndarray,
        bins:            int,
        t_bins:          int,
        dt_bin_fallback: float,
        ads_mode:        int   = 1,
        fold_mode:       int   = 2,
        x_range:         Tuple[float, float] = (-3.0, 1.2),
        xbin_count:      int   = 18,
    ):
        super().__init__()
        self.bins            = int(bins)
        self.t_bins          = int(t_bins)
        self.dt_bin_fallback = float(dt_bin_fallback)
        self.ads_mode        = int(ads_mode)
        self.fold_mode       = int(fold_mode)
        self.xmin, self.xmax = float(x_range[0]), float(x_range[1])
        self.xbin_count      = int(xbin_count)
        self.xedges          = np.linspace(self.xmin, self.xmax, self.xbin_count + 1)

        ensure_dir(cache_dir)
        self.stores: List[ShardStore] = [
            ShardStore(sp, cache_dir, dt_bin_fallback) for sp in shard_paths
        ]

        split_traj_ids = np.asarray(split_traj_ids, dtype=np.int64)

        self.items:   List[Tuple[int, int]] = []
        self.task_id: List[int]             = []
        self.xbin_id: List[int]             = []

        for sid, st in enumerate(self.stores):
            mode = np.asarray(st.mode_arr, dtype=np.int64)
            traj = np.asarray(st.traj_id,  dtype=np.int64)

            task = np.full((st.N,), -1, dtype=np.int64)
            task[mode == self.ads_mode]  = 0
            task[mode == self.fold_mode] = 1

            m   = (task >= 0) & np.isin(traj, split_traj_ids)
            idx = np.where(m)[0]
            if idx.size == 0:
                continue

            logx = np.array([st.get_logx(i) for i in idx], dtype=np.float64)
            xb   = np.clip(np.digitize(logx, self.xedges) - 1, 0, self.xbin_count - 1)

            for j, i in enumerate(idx.tolist()):
                self.items.append((sid, int(i)))
                self.task_id.append(int(task[i]))
                self.xbin_id.append(int(xb[j]))

        self.task_id = np.asarray(self.task_id, dtype=np.int64)
        self.xbin_id = np.asarray(self.xbin_id, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.items)

    def _norm_vox(self, vox: np.ndarray) -> np.ndarray:
        """Ensure vox is (T, B, B, B)."""
        v = np.asarray(vox)
        while v.ndim > 4:
            v = v.squeeze(0)
        if v.ndim == 4:
            if v.shape == (self.t_bins, self.bins, self.bins, self.bins):
                return v
            if v.shape == (self.bins, self.bins, self.bins, self.t_bins):
                return np.transpose(v, (3, 0, 1, 2))
            if v.shape[0] == 1:
                return np.repeat(v, self.t_bins, axis=0)
        if v.ndim == 3 and v.shape == (self.bins, self.bins, self.bins):
            return np.repeat(v[None], self.t_bins, axis=0)
        raise ValueError(f"Unexpected vox shape {v.shape}")

    def _norm_kde_plane(self, p: np.ndarray) -> np.ndarray:
        """Ensure KDE plane is (T, X, Y)."""
        a = np.asarray(p)
        if a.ndim == 3:
            if a.shape[0] == self.t_bins:
                return a
            if a.shape[-1] == self.t_bins:
                return np.transpose(a, (2, 0, 1))
        if a.ndim == 2:
            return np.repeat(a[None], self.t_bins, axis=0)
        raise ValueError(f"Unexpected KDE plane shape {a.shape}")

    def __getitem__(self, j: int) -> Dict[str, Any]:
        sid, i = self.items[j]
        st     = self.stores[sid]

        vox_i = self._norm_vox(st.vox[i]).astype(np.float32, copy=False)

        kxy = self._norm_kde_plane(st.kxy[i])
        kxz = self._norm_kde_plane(st.kxz[i])
        kyz = self._norm_kde_plane(st.kyz[i])
        kde_i = np.stack([kxy, kxz, kyz], axis=1).astype(np.float32, copy=False)  # (T, 3, X, Y)

        y_state = np.asarray(st.state_bins[i], dtype=np.float32)
        y_trans = np.asarray(st.trans_bins[i], dtype=np.float32)

        dt_bin = float(st.get_dt_bin(i))
        logx   = float(st.get_logx(i))
        xbin   = int(self.xbin_id[j])

        # [FIX 7] Per-bin kinetic features from raw xyz trajectory
        xyz = st.get_xyz(i)
        if xyz is not None and len(xyz) >= 2 and dt_bin > 0:
            kin_feats = compute_kinetic_features(xyz, self.t_bins, dt_bin)
        else:
            kin_feats = np.zeros((self.t_bins, 4), dtype=np.float32)

        return {
            "vox":       torch.from_numpy(vox_i).float(),        # (T, B, B, B)
            "kde":       torch.from_numpy(kde_i).float(),        # (T, 3, X, Y)
            "kin":       torch.from_numpy(kin_feats).float(),    # (T, 4) ← NEW
            "y_state":   torch.from_numpy(y_state).float(),      # (T,)
            "y_trans":   torch.from_numpy(y_trans).float(),      # (T,)
            "mask":      torch.ones(self.t_bins, dtype=torch.float32),
            "task_id":   torch.tensor(int(self.task_id[j]), dtype=torch.int64),
            "traj_id":   torch.tensor(int(st.traj_id[i]),   dtype=torch.int64),
            "start_win": torch.tensor(int(st.start_win[i]), dtype=torch.int64),
            "mode":      torch.tensor(int(st.mode_arr[i]),  dtype=torch.int64),
            "dt_bin":    torch.tensor(dt_bin, dtype=torch.float32),
            "logx":      torch.tensor(logx,   dtype=torch.float32),
            "xbin":      torch.tensor(xbin,   dtype=torch.int64),
        }


# =============================================================================
# [FIX 3] Architecture — temporal-aware network
# =============================================================================

class VoxBranchTemporal(nn.Module):
    """
    [FIX 3] Encode each time-bin voxel frame independently via shared 3-D CNN,
    preserving the T dimension for the downstream GRU.

    Input:  (B, T, Bx, By, Bz)
    Output: (B, T, 32)
    """
    def __init__(self, spatial_bins: int = 32):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.BatchNorm3d(16), nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, 3, stride=2, padding=1), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )

    def forward(self, x):
        B, T, Bx, By, Bz = x.shape
        # Fold T into batch dimension, treat each frame as 1-channel volume
        x = x.reshape(B * T, 1, Bx, By, Bz)
        f = self.spatial(x).flatten(1)   # (B*T, 32)
        return f.reshape(B, T, 32)        # (B, T, 32)


class KDEBranchTemporal(nn.Module):
    """
    [FIX 3] Encode each time-bin KDE triplet (xy, xz, yz) independently via
    shared 2-D CNN, preserving the T dimension.

    Input:  (B, T, 3, X, Y)
    Output: (B, T, 32)
    """
    def __init__(self, spatial_bins: int = 32):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        B, T, C, X, Y = x.shape
        x = x.reshape(B * T, C, X, Y)
        f = self.spatial(x).flatten(1)   # (B*T, 32)
        return f.reshape(B, T, 32)        # (B, T, 32)


class KineticBranch(nn.Module):
    """
    [FIX 7] Encode per-bin kinetic features (Deff, MSD, disp_std, autocorr).

    These are the direct physical observables that discriminate states on
    the chickenbone y-axis (diffusion coefficient). The spatial branches
    (vox, KDE) see WHERE the particle is; this branch sees HOW FAST it moves.

    Input:  (B, T, 4)   — [log_Deff, log_MSD, disp_std, step_autocorr]
    Output: (B, T, 16)

    Uses LayerNorm on input to handle the wide dynamic range of Deff values,
    and a residual connection for gradient stability.
    """
    def __init__(self, in_dim: int = 4, out_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        hidden = max(out_dim, 32)
        self.norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim), nn.ReLU(inplace=True),
        )
        # Availability flag input: extra scalar (1=features present, 0=fallback zeros)
        # Injected additively so model learns to ignore kinetic branch when xyz absent
        self.avail_proj = nn.Linear(1, out_dim)

    def forward(self, kin: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
        """
        kin   : (B, T, 4)
        avail : (B,) — 1.0 if xyz was available, 0.0 if fallback zeros
        returns (B, T, out_dim)
        """
        B, T, _ = kin.shape
        x = self.mlp(self.norm(kin))                                   # (B, T, out_dim)
        a = self.avail_proj(avail.view(B, 1, 1).expand(B, T, 1))      # (B, T, out_dim)
        return x * avail.view(B, 1, 1) + a  # gate features by availability


class TemporalBackbone(nn.Module):
    """
    [FIX 3] Shared bidirectional GRU backbone over the T-length feature sequence.
    Injects dt_bin as a per-timestep additive feature.
    Returns GRU hidden states (B, T, 2*hidden) for downstream task heads.

    Input:  feat_seq (B, T, feat_dim),  dt_bin (B,)
    Output: h (B, T, 2*hidden)
    """
    def __init__(self, feat_dim: int = 64, hidden: int = 128, n_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        # dt_bin scalar projected to feat_dim and injected additively each timestep
        self.dt_proj = nn.Linear(1, feat_dim)

        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, feat_seq: torch.Tensor, dt_bin: torch.Tensor) -> torch.Tensor:
        """
        feat_seq : (B, T, feat_dim)
        dt_bin   : (B,) or (B, 1)
        returns  : (B, T, 2*hidden)
        """
        B, T, _ = feat_seq.shape
        dt_scalar = torch.log1p(torch.clamp(dt_bin.view(B, 1) * 1000.0, min=0.0))  # (B,1), ms-scale
        dt_feat   = self.dt_proj(dt_scalar).unsqueeze(1).expand(B, T, -1)           # (B, T, feat_dim)

        x    = feat_seq + dt_feat          # additive dt injection
        h, _ = self.gru(x)                 # (B, T, 2*hidden)
        return self.drop(h)


class AdsFoldMultiTaskNetV4(nn.Module):
    """
    [FIX 3+7] Full multi-task network with temporal-aware branches + kinetic features.

    Architecture:
      vox  (B,T,Bx,By,Bz) ──▶ VoxBranchTemporal  ──▶ (B,T,32) ─┐
      kde  (B,T,3,X,Y)    ──▶ KDEBranchTemporal   ──▶ (B,T,32) ─┤
      kin  (B,T,4)        ──▶ KineticBranch        ──▶ (B,T,16) ─┘
                                                          cat (B,T,80) ──▶ fuse (B,T,64)
                                                               │
                                                      TemporalBackbone (biGRU)
                                                               │ (B,T,2H)
                               ┌───────────────────────────────┤
                     state/trans heads ×2 tasks (ADS, FOLD)
    """
    KIN_DIM = 16  # KineticBranch output dimension

    def __init__(self, t_bins: int = 32, spatial_bins: int = 32,
                 gru_hidden: int = 128, gru_layers: int = 2, dropout: float = 0.2,
                 use_kinetic: bool = True):
        super().__init__()
        self.t_bins      = int(t_bins)
        self.gru_hidden  = int(gru_hidden)
        self.use_kinetic = bool(use_kinetic)

        self.vox_enc = VoxBranchTemporal(spatial_bins)   # → (B, T, 32)
        self.kde_enc = KDEBranchTemporal(spatial_bins)   # → (B, T, 32)

        # [FIX 7] Kinetic branch (can be disabled via use_kinetic=False for ablation)
        if self.use_kinetic:
            self.kin_enc = KineticBranch(in_dim=4, out_dim=self.KIN_DIM, dropout=dropout * 0.5)
            fuse_in = 32 + 32 + self.KIN_DIM  # 80
        else:
            self.kin_enc = None
            fuse_in = 64

        # Per-timestep fusion → 64
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, 64), nn.LayerNorm(64), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Shared temporal backbone (biGRU + dt injection)
        self.backbone = TemporalBackbone(
            feat_dim=64, hidden=gru_hidden,
            n_layers=gru_layers, dropout=dropout,
        )

        # Task-specific output heads: (B,T,2H) → (B,T)
        H2 = gru_hidden * 2
        self.state_head_ads  = nn.Sequential(nn.Linear(H2, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
        self.trans_head_ads  = nn.Sequential(nn.Linear(H2, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
        self.state_head_fold = nn.Sequential(nn.Linear(H2, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
        self.trans_head_fold = nn.Sequential(nn.Linear(H2, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

        # [FIX 8] Exchange-rate regression head
        # Branches off KINETIC FEATURES (not GRU output) — mean-pooled over T
        # log_Deff per bin (kinetic feature 0) directly encodes exchange rate
        # GRU output is dominated by per-bin state signal, not trajectory-level rate
        # kin_enc output is (B, T, KIN_DIM=16); pool → (B, 16) → regress to logx scalar
        logx_kin_dim = self.KIN_DIM if self.use_kinetic else fuse_in
        self.logx_head = nn.Sequential(
            nn.Linear(logx_kin_dim, 32), nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
        )

    def _encode(self, vox, kde, dt_bin, kin=None, kin_avail=None):
        """Shared encoding → (B, T, 2H), (B, T, KIN_DIM)."""
        fv = self.vox_enc(vox)   # (B, T, 32)
        fk = self.kde_enc(kde)   # (B, T, 32)

        if self.use_kinetic and kin is not None:
            if kin_avail is None:
                kin_avail = torch.ones(vox.shape[0], device=vox.device)
            fkin = self.kin_enc(kin, kin_avail)         # (B, T, 16)
            feat = self.fuse(torch.cat([fv, fk, fkin], dim=-1))  # (B, T, 64)
        else:
            fkin = None
            feat = self.fuse(torch.cat([fv, fk], dim=-1))        # (B, T, 64)

        h = self.backbone(feat, dt_bin)   # (B, T, 2H)
        return h, fkin

    def forward(self, vox, kde, dt_bin, kin=None, kin_avail=None):
        h, fkin = self._encode(vox, kde, dt_bin, kin, kin_avail)   # (B,T,2H), (B,T,16)|None

        # logx regression: pool kinetic features over T → scalar rate estimate
        # kinetic feature[:,0] = log_Deff per bin — direct rate proxy
        # DETACH from main graph: logx gradients must not flow back into
        # kin_enc/vox/kde branches and corrupt state classification learning
        if fkin is not None:
            logx_input = fkin.detach().mean(dim=1)   # (B, 16) — detached
        else:
            logx_input = h.detach().mean(dim=1)      # (B, 2H) fallback — detached

        return {
            "logits_state_ads":  self.state_head_ads(h).squeeze(-1),
            "logits_trans_ads":  self.trans_head_ads(h).squeeze(-1),
            "logits_state_fold": self.state_head_fold(h).squeeze(-1),
            "logits_trans_fold": self.trans_head_fold(h).squeeze(-1),
            "logx_pred":         self.logx_head(logx_input).squeeze(-1),  # (B,)
        }


# =============================================================================
# Training config
# =============================================================================

@dataclass
class TrainCfg:
    parts_dir:       str
    out_dir:         str
    bins:            int
    t_bins:          int
    shard_prefix:    str             = ""
    dt_bin_fallback: float           = 0.001
    cache_dir:       Optional[str]   = None

    epochs:  int   = 80
    batch:   int   = 32
    lr:      float = 2e-4    # [FIX 2] was 2e-5
    wd:      float = 1e-4    # [FIX 2] was 5e-4
    seed:    int   = 1
    amp:     bool  = False

    ads_mode:  int = 1
    fold_mode: int = 2

    x_min:      float = -3.0
    x_max:      float =  1.2
    xbin_count: int   = 18
    task_balance: bool = True

    # [FIX 1] Rebalanced loss weights
    w_state:          float = 3.0   # was 1.0
    w_trans:          float = 1.5   # was 4.0
    w_dice:           float = 0.3   # was 0.5
    w_consistency:    float = 0.3   # was 1.0
    w_tv_state:       float = 0.05  # was 0.30
    w_trans_sparsity: float = 0.0   # [FIX 1] DISABLED (was 0.10)

    # [FIX 4] Label smoothing
    label_smooth_state: float = 0.1
    # [FIX 4] Median filter size for post-processing (1 = off)
    postproc_median_size: int = 3

    trans_dilate: int   = 1
    trans_alpha:  float = 0.25
    trans_gamma:  float = 1.0   # [FIX 5] was 2.0 — lower gamma reduces magnitude on rare positives

    # GRU architecture
    gru_hidden:  int   = 128
    gru_layers:  int   = 2
    dropout:     float = 0.2

    # [FIX 8] Exchange-rate regression loss weight
    w_logx: float = 0.2

    # [FIX 7] Kinetic features from xyz_coord
    use_kinetic: bool = True  # set False to ablate

    # [FIX 5] Separate LR scaling per parameter group
    gru_lr_scale:  float = 0.1   # backbone LR = lr * gru_lr_scale (lowered from 0.3)
    head_lr_scale: float = 2.0   # heads LR    = lr * head_lr_scale

    # [FIX 6] Per-group gradient clip: backbone gets tighter clip
    backbone_clip_scale: float = 0.1  # backbone clip = grad_clip * backbone_clip_scale (tightened from 0.3)

    # [FIX 5] Warmup in epochs (not fraction) — more predictable
    warmup_epochs: int = 5

    patience:       int   = 15
    eval_trans_tol: int   = 1
    save_analysis:  bool  = False
    grad_clip:      float = 1.0

    thr_min:   float = 0.05
    thr_max:   float = 0.95
    thr_steps: int   = 19

    resume: Optional[str] = None


# =============================================================================
# Sampler: uniform over x-bins (+ optional task balance)
# =============================================================================

def make_xstrat_sampler(ds: ChickenboneDataset, task_balance: bool) -> WeightedRandomSampler:
    xbin = ds.xbin_id
    task = ds.task_id
    w    = np.ones(len(ds), dtype=np.float64)

    for b in range(ds.xbin_count):
        m = (xbin == b)
        if m.any():
            w[m] *= 1.0 / max(float(m.mean()), 1e-6)

    if task_balance:
        for tid in [0, 1]:
            m = (task == tid)
            if m.any():
                w[m] *= 1.0 / max(float(m.mean()), 1e-6)

    w /= (w.mean() + 1e-12)
    return WeightedRandomSampler(torch.from_numpy(w).double(), num_samples=len(ds), replacement=True)


def build_loader(ds: Dataset, cfg: TrainCfg, train: bool):
    if train:
        sampler = make_xstrat_sampler(ds, cfg.task_balance)
        return DataLoader(ds, batch_size=cfg.batch, sampler=sampler,
                          num_workers=0, pin_memory=False)
    return DataLoader(ds, batch_size=cfg.batch, shuffle=False,
                      num_workers=0, pin_memory=False)


# =============================================================================
# pos_weight from training split
# =============================================================================

def compute_pos_weights(train_ds: ChickenboneDataset) -> Dict[str, float]:
    eps = 1e-6
    out = {}
    for task_id, name in [(0, "ADS"), (1, "FOLD")]:
        pos = neg = 0.0
        for (sid, i), tid in zip(train_ds.items, train_ds.task_id):
            if int(tid) != task_id:
                continue
            y = np.asarray(train_ds.stores[sid].trans_bins[i], dtype=np.int8)
            pos += float(np.sum(y == 1))
            neg += float(np.sum(y == 0))
        pw = float(np.clip(neg / (pos + eps), 1.0, 20.0)) if (pos + neg) > 0 else 1.0  # cap at 20 (was 50)
        out[name] = pw
    print(f"[pos_weight] ADS={out['ADS']:.2f}  FOLD={out['FOLD']:.2f}")
    return out


# =============================================================================
# [DIAG] Logit statistics — detect head collapse
# =============================================================================

@torch.no_grad()
def compute_logit_stats(model, loader, device) -> Dict[str, float]:
    """Check whether any output head has collapsed to constant output."""
    model.eval()
    ls_all, lt_all = [], []
    for batch in loader:
        vox = batch["vox"].to(device, dtype=torch.float32)
        kde = batch["kde"].to(device, dtype=torch.float32)
        dtb = batch["dt_bin"].to(device, dtype=torch.float32)
        kin       = batch["kin"].to(device, dtype=torch.float32)
        kin_avail = (kin.abs().sum(dim=[1, 2]) > 0).float().to(device)
        out = model(vox, kde, dtb, kin=kin, kin_avail=kin_avail)
        # Collect both task logits
        for key in ["logits_state_ads", "logits_state_fold"]:
            ls_all.append(out[key].detach().cpu().float())
        for key in ["logits_trans_ads", "logits_trans_fold"]:
            lt_all.append(out[key].detach().cpu().float())
        if len(ls_all) >= 10:  # sample ~10 batches only
            break

    ls = torch.cat(ls_all).numpy().ravel()
    lt = torch.cat(lt_all).numpy().ravel()
    return {
        "state_logit_mean": float(np.mean(ls)),
        "state_logit_std":  float(np.std(ls)),
        "trans_logit_mean": float(np.mean(lt)),
        "trans_logit_std":  float(np.std(lt)),
    }


# =============================================================================
# [DIAG] Per-xbin accuracy
# =============================================================================

@torch.no_grad()
def eval_per_xbin(model, loader, device, cfg: TrainCfg,
                  thr_ads: Dict, thr_fold: Dict) -> Dict[str, np.ndarray]:
    """Compute state accuracy separately for each x-bin (switching regime)."""
    model.eval()
    acc_by_xbin = np.zeros((cfg.xbin_count,), dtype=np.float64)
    cnt_by_xbin = np.zeros((cfg.xbin_count,), dtype=np.float64)

    for batch in loader:
        vox = batch["vox"].to(device, dtype=torch.float32)
        kde = batch["kde"].to(device, dtype=torch.float32)
        dtb = batch["dt_bin"].to(device, dtype=torch.float32)
        kin       = batch["kin"].to(device, dtype=torch.float32)
        kin_avail = (kin.abs().sum(dim=[1, 2]) > 0).float().to(device)
        out = model(vox, kde, dtb, kin=kin, kin_avail=kin_avail)

        tid  = batch["task_id"].cpu().numpy().astype(int)
        xbin = batch["xbin"].cpu().numpy().astype(int)
        ys   = batch["y_state"].cpu().numpy().astype(int)
        mask = batch["mask"].cpu().numpy().astype(bool)

        ps_ads  = (torch.sigmoid(out["logits_state_ads"]) >= thr_ads["state"]).cpu().numpy().astype(int)
        ps_fold = (torch.sigmoid(out["logits_state_fold"]) >= thr_fold["state"]).cpu().numpy().astype(int)

        for b in range(ys.shape[0]):
            m  = mask[b]
            ps = ps_ads[b] if tid[b] == 0 else ps_fold[b]
            xb = int(np.clip(xbin[b], 0, cfg.xbin_count - 1))
            acc_by_xbin[xb] += float(np.mean(ys[b][m] == ps[m]))
            cnt_by_xbin[xb] += 1.0

    safe_cnt = np.where(cnt_by_xbin > 0, cnt_by_xbin, 1.0)
    return {
        "acc":   acc_by_xbin / safe_cnt,
        "count": cnt_by_xbin,
    }


# =============================================================================
# Threshold sweep & eval
# =============================================================================

@torch.no_grad()
def sweep_thresholds(model, loader, device, cfg: TrainCfg, task_id: int):
    model.eval()
    ps_list, ys_list, pt_list, yt_list = [], [], [], []

    for batch in loader:
        tid = batch["task_id"].cpu().numpy().astype(int)
        sel = (tid == task_id)
        if not sel.any():
            continue

        vox = batch["vox"].to(device, dtype=torch.float32)
        kde = batch["kde"].to(device, dtype=torch.float32)
        dtb = batch["dt_bin"].to(device, dtype=torch.float32)
        kin       = batch["kin"].to(device, dtype=torch.float32)
        kin_avail = (kin.abs().sum(dim=[1, 2]) > 0).float().to(device)
        out = model(vox, kde, dtb, kin=kin, kin_avail=kin_avail)

        key_s = "logits_state_ads"  if task_id == 0 else "logits_state_fold"
        key_t = "logits_trans_ads"  if task_id == 0 else "logits_trans_fold"
        ps = torch.sigmoid(out[key_s]).detach().cpu().numpy()
        pt = torch.sigmoid(out[key_t]).detach().cpu().numpy()

        ys = batch["y_state"].cpu().numpy().astype(np.float32)
        yt = batch["y_trans"].cpu().numpy().astype(np.float32)
        m  = batch["mask"].cpu().numpy().astype(bool)

        for b in range(ps.shape[0]):
            if not sel[b]:
                continue
            ps_b = smooth_predictions_1d(ps[b], cfg.postproc_median_size)
            ps_list.append(ps_b[m[b]])
            ys_list.append(ys[b][m[b]])
            pt_list.append(pt[b][m[b]])
            yt_list.append(yt[b][m[b]])

    if not ps_list:
        return 0.5, 0.5

    ps = np.concatenate(ps_list)
    ys = np.concatenate(ys_list).astype(int)
    pt = np.concatenate(pt_list)
    yt = np.concatenate(yt_list).astype(int)

    grid = np.linspace(cfg.thr_min, cfg.thr_max, int(cfg.thr_steps))

    best_s, best_sm = 0.5, -1.0
    for thr in grid:
        mF1 = bin_macro_f1(ys, (ps >= thr).astype(int))
        if mF1 > best_sm:
            best_sm, best_s = float(mF1), float(thr)

    best_t, best_tf1 = 0.5, -1.0
    for thr in grid:
        f1 = bin_f1(yt, (pt >= thr).astype(int))
        if f1 > best_tf1:
            best_tf1, best_t = float(f1), float(thr)

    return best_s, best_t


@torch.no_grad()
def eval_task(model, loader, device, cfg: TrainCfg, task_id: int,
              state_thr: float, trans_thr: float) -> Dict[str, float]:
    model.eval()
    dice = DiceLoss()

    tot_loss = tot_state = tot_trans = 0.0
    n_batches = 0
    all_st, all_sp, all_tt, all_tp = [], [], [], []
    sw_gt_list, sw_pr_list = [], []

    for batch in loader:
        tid = batch["task_id"].cpu().numpy().astype(int)
        sel = (tid == task_id)
        if not sel.any():
            continue

        vox     = batch["vox"].to(device, dtype=torch.float32)
        kde     = batch["kde"].to(device, dtype=torch.float32)
        dtb     = batch["dt_bin"].to(device, dtype=torch.float32)
        y_state = batch["y_state"].to(device, dtype=torch.float32)
        y_trans = batch["y_trans"].to(device, dtype=torch.float32)
        mask    = batch["mask"].to(device, dtype=torch.float32)

        kin       = batch["kin"].to(device, dtype=torch.float32)
        kin_avail = (kin.abs().sum(dim=[1, 2]) > 0).float().to(device)
        out   = model(vox, kde, dtb, kin=kin, kin_avail=kin_avail)
        key_s = "logits_state_ads"  if task_id == 0 else "logits_state_fold"
        key_t = "logits_trans_ads"  if task_id == 0 else "logits_trans_fold"
        ls, lt = out[key_s], out[key_t]

        y_trans_d = dilate_1d_binary(y_trans, cfg.trans_dilate)

        sel_f = torch.tensor(sel.astype(np.float32), device=device).unsqueeze(1)
        m_eff = mask * sel_f

        lsb = (F.binary_cross_entropy_with_logits(ls, y_state, reduction="none") * m_eff).sum() / (m_eff.sum() + 1e-6)
        ltb = (F.binary_cross_entropy_with_logits(lt, y_trans_d, reduction="none") * m_eff).sum() / (m_eff.sum() + 1e-6)
        loss = cfg.w_state * (lsb + cfg.w_dice * dice(ls, y_state, m_eff)) + \
               cfg.w_trans * (ltb + cfg.w_dice * dice(lt, y_trans_d, m_eff))

        tot_loss  += float(loss.item())
        tot_state += float(lsb.item())
        tot_trans += float(ltb.item())
        n_batches += 1

        # [FIX 4] Apply median filter to state probs before thresholding
        ps_raw = torch.sigmoid(ls).cpu().numpy()
        pt_raw = torch.sigmoid(lt).cpu().numpy()

        y_state_np = batch["y_state"].cpu().numpy().astype(int)
        y_trans_np = batch["y_trans"].cpu().numpy().astype(int)
        mask_np    = batch["mask"].cpu().numpy().astype(bool)

        for b in range(ps_raw.shape[0]):
            if not sel[b]:
                continue
            m = mask_np[b]
            ps_b = smooth_predictions_1d(ps_raw[b], cfg.postproc_median_size)
            pr_s = (ps_b >= state_thr).astype(int)
            pr_t = (pt_raw[b] >= trans_thr).astype(int)

            all_st.append(y_state_np[b][m]); all_sp.append(pr_s[m])
            all_tt.append(y_trans_np[b][m]); all_tp.append(pr_t[m])
            sw_gt_list.append(count_switches(y_state_np[b][m]))
            sw_pr_list.append(count_switches(pr_s[m]))

    all_st = np.concatenate(all_st) if all_st else np.array([], int)
    all_sp = np.concatenate(all_sp) if all_sp else np.array([], int)
    all_tt = np.concatenate(all_tt) if all_tt else np.array([], int)
    all_tp = np.concatenate(all_tp) if all_tp else np.array([], int)
    tol    = int(cfg.eval_trans_tol)

    return {
        "loss":            tot_loss  / max(1, n_batches),
        "state_bce":       tot_state / max(1, n_batches),
        "trans_bce":       tot_trans / max(1, n_batches),
        "state_acc":       bin_acc(all_st, all_sp),
        "state_f1":        bin_f1(all_st, all_sp),
        "state_macro_f1":  bin_macro_f1(all_st, all_sp),
        "trans_f1":        bin_f1(all_tt, all_tp),
        "trans_tol_f1":    bin_f1(_dilate_np(all_tt, tol), _dilate_np(all_tp, tol)) if all_tt.size and tol > 0 else 0.0,
        "pi1_gt":          float(np.mean(all_st)) if all_st.size else 0.0,
        "pi1_pr":          float(np.mean(all_sp)) if all_sp.size else 0.0,
        "sw_gt":           float(np.mean(sw_gt_list)) if sw_gt_list else 0.0,
        "sw_pr":           float(np.mean(sw_pr_list)) if sw_pr_list else 0.0,
    }


# =============================================================================
# Analysis CSV writers (unchanged API, updated to use postproc)
# =============================================================================

@torch.no_grad()
def write_window_kinetics_csv(model, ds: ChickenboneDataset, device, cfg: TrainCfg,
                              out_csv: str,
                              thr_ads: Dict[str, float], thr_fold: Dict[str, float]):
    ensure_dir(os.path.dirname(out_csv))
    model.eval()
    loader = DataLoader(ds, batch_size=cfg.batch, shuffle=False, num_workers=0)

    fieldnames = [
        "task", "mode", "traj_id", "start_win", "dt_bin_s", "logx",
        "gt_state_bins", "pred_state_bins", "gt_trans_bins", "pred_trans_bins",
        "pi1_gt", "pi1_pred", "sw_gt", "sw_pred", "logx_pred",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for batch in loader:
            vox  = batch["vox"].to(device, dtype=torch.float32)
            kde  = batch["kde"].to(device, dtype=torch.float32)
            dtb  = batch["dt_bin"].to(device, dtype=torch.float32)
            kin       = batch["kin"].to(device, dtype=torch.float32)
            kin_avail = (kin.abs().sum(dim=[1, 2]) > 0).float().to(device)
            out  = model(vox, kde, dtb, kin=kin, kin_avail=kin_avail)

            tid      = batch["task_id"].cpu().numpy().astype(int)
            mode     = batch["mode"].cpu().numpy().astype(int)
            traj_id  = batch["traj_id"].cpu().numpy().astype(int)
            start_w  = batch["start_win"].cpu().numpy().astype(int)
            dt_bin_s = batch["dt_bin"].cpu().numpy().astype(float)
            logx     = batch["logx"].cpu().numpy().astype(float)
            gt_s     = batch["y_state"].cpu().numpy().astype(int)
            gt_t     = batch["y_trans"].cpu().numpy().astype(int)

            ps_ads  = torch.sigmoid(out["logits_state_ads"]).cpu().numpy()
            pt_ads  = torch.sigmoid(out["logits_trans_ads"]).cpu().numpy()
            ps_fold = torch.sigmoid(out["logits_state_fold"]).cpu().numpy()
            pt_fold = torch.sigmoid(out["logits_trans_fold"]).cpu().numpy()
            logx_pr = out["logx_pred"].cpu().numpy()   # (B,) continuous logx prediction

            for i in range(gt_s.shape[0]):
                if tid[i] == 0:
                    sthr, tthr = float(thr_ads["state"]), float(thr_ads["trans"])
                    ps_b, pt_b = ps_ads[i], pt_ads[i]
                    task = "ADS"
                else:
                    sthr, tthr = float(thr_fold["state"]), float(thr_fold["trans"])
                    ps_b, pt_b = ps_fold[i], pt_fold[i]
                    task = "FOLD"

                ps_b = smooth_predictions_1d(ps_b, cfg.postproc_median_size)
                pr_s = (ps_b  >= sthr).astype(int)
                pr_t = (pt_b  >= tthr).astype(int)

                w.writerow({
                    "task":            task,
                    "mode":            int(mode[i]),
                    "traj_id":         int(traj_id[i]),
                    "start_win":       int(start_w[i]),
                    "dt_bin_s":        float(dt_bin_s[i]),
                    "logx":            float(logx[i]),
                    "gt_state_bins":   json.dumps(gt_s[i].tolist()),
                    "pred_state_bins": json.dumps(pr_s.tolist()),
                    "gt_trans_bins":   json.dumps(gt_t[i].tolist()),
                    "pred_trans_bins": json.dumps(pr_t.tolist()),
                    "pi1_gt":          float(np.mean(gt_s[i])),
                    "pi1_pred":        float(np.mean(pr_s)),
                    "sw_gt":           float(count_switches(gt_s[i])),
                    "sw_pred":         float(count_switches(pr_s)),
                    "logx_pred":       float(logx_pr[i]),
                })


@torch.no_grad()
def write_pred_points_chickenbone_csv(ds: ChickenboneDataset, out_csv: str):
    ensure_dir(os.path.dirname(out_csv))
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    fieldnames = ["task", "mode", "traj_id", "start_win", "logx", "dt_bin_s"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for batch in loader:
            tid   = batch["task_id"].cpu().numpy().astype(int)
            mode  = batch["mode"].cpu().numpy().astype(int)
            traj  = batch["traj_id"].cpu().numpy().astype(int)
            start = batch["start_win"].cpu().numpy().astype(int)
            logx  = batch["logx"].cpu().numpy().astype(float)
            dtb   = batch["dt_bin"].cpu().numpy().astype(float)
            for i in range(len(tid)):
                w.writerow({
                    "task":      "ADS" if tid[i] == 0 else "FOLD",
                    "mode":      int(mode[i]),
                    "traj_id":   int(traj[i]),
                    "start_win": int(start[i]),
                    "logx":      float(logx[i]),
                    "dt_bin_s":  float(dtb[i]),
                })


# =============================================================================
# Main training loop
# =============================================================================

def train(cfg: TrainCfg):
    ensure_dir(cfg.out_dir)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not cfg.cache_dir or str(cfg.cache_dir).strip() == "":
        cfg.cache_dir = default_cache_dir(cfg.parts_dir, "CHICKENBONE_V3_CACHE")
    ensure_dir(cfg.cache_dir)
    print(f"[cache] {cfg.cache_dir}")

    shards = list_npz_shards(cfg.parts_dir, cfg.shard_prefix)

    all_traj_ids = scan_all_traj_ids(shards, cfg.cache_dir, cfg.dt_bin_fallback)
    train_traj, val_traj, test_traj = make_global_splits(all_traj_ids, cfg.seed)
    print(f"[splits] train={len(train_traj)} val={len(val_traj)} test={len(test_traj)}")

    with open(os.path.join(cfg.out_dir, "splits_traj_ids.json"), "w") as f:
        json.dump({"train": train_traj.tolist(),
                   "val":   val_traj.tolist(),
                   "test":  test_traj.tolist()}, f, indent=2)

    x_range = (cfg.x_min, cfg.x_max)
    ds_kwargs = dict(bins=cfg.bins, t_bins=cfg.t_bins,
                     dt_bin_fallback=cfg.dt_bin_fallback,
                     ads_mode=cfg.ads_mode, fold_mode=cfg.fold_mode,
                     x_range=x_range, xbin_count=cfg.xbin_count)

    train_ds = ChickenboneDataset(shards, cfg.cache_dir, train_traj, **ds_kwargs)
    val_ds   = ChickenboneDataset(shards, cfg.cache_dir, val_traj,   **ds_kwargs)
    test_ds  = ChickenboneDataset(shards, cfg.cache_dir, test_traj,  **ds_kwargs)
    print(f"[sizes] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = build_loader(train_ds, cfg, train=True)
    val_loader   = build_loader(val_ds,   cfg, train=False)
    test_loader  = build_loader(test_ds,  cfg, train=False)

    pw = compute_pos_weights(train_ds)

    # [FIX 3] Use new temporal architecture
    model = AdsFoldMultiTaskNetV4(
        t_bins=cfg.t_bins, spatial_bins=cfg.bins,
        gru_hidden=cfg.gru_hidden, gru_layers=cfg.gru_layers,
        dropout=cfg.dropout,
        use_kinetic=cfg.use_kinetic,
    ).to(device).float()

    # [FIX 5] Apply conservative weight initialization before training
    init_weights(model)

    # [DIAG] Confirm head init worked — sample one batch, check logit std at step 0
    model.eval()
    with torch.no_grad():
        _sample    = next(iter(val_loader))
        _vox       = _sample["vox"].to(device, dtype=torch.float32)
        _kde       = _sample["kde"].to(device, dtype=torch.float32)
        _dtb       = _sample["dt_bin"].to(device, dtype=torch.float32)
        _kin       = _sample["kin"].to(device, dtype=torch.float32)
        _kin_avail = (_kin.abs().sum(dim=[1, 2]) > 0).float().to(device)
        _out = model(_vox, _kde, _dtb, kin=_kin, kin_avail=_kin_avail)
        _ss = _out["logits_state_ads"].std().item()
        _ts = _out["logits_trans_ads"].std().item()
        _kin_present = int(_kin_avail.sum().item())
        print(f"[init_check] logit_std at step 0 — state={_ss:.4f}  trans={_ts:.4f}  "
              f"kin_present={_kin_present}/{len(_kin_avail)}")
        if _ss < 0.05:
            print("  [WARN] state logit std still very low after init — check init_weights")
        else:
            print("  [OK] state head producing varied logits")
        if _kin_present == 0:
            print("  [WARN] xyz_coord not found in shards — kinetic features will be zeros")
    model.train()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] AdsFoldMultiTaskNetV4 — {n_params:,} parameters")

    dice             = DiceLoss()
    trans_focal_ads  = FocalBCEWithLogits(alpha=cfg.trans_alpha, gamma=cfg.trans_gamma,
                                          pos_weight=torch.tensor(pw["ADS"],  device=device))
    trans_focal_fold = FocalBCEWithLogits(alpha=cfg.trans_alpha, gamma=cfg.trans_gamma,
                                          pos_weight=torch.tensor(pw["FOLD"], device=device))

    # [FIX 5] Separate LR groups:
    #   - CNN branches (vox_enc, kde_enc, fuse): base lr  — learns spatial features
    #   - GRU backbone:  lr * gru_lr_scale      — lower LR prevents recurrent explosion
    #   - Output heads:  lr * head_lr_scale      — faster adaptation per task
    backbone_params = list(model.backbone.parameters())
    backbone_ids    = {id(p) for p in backbone_params}

    head_params = (list(model.state_head_ads.parameters()) +
                   list(model.trans_head_ads.parameters()) +
                   list(model.state_head_fold.parameters()) +
                   list(model.trans_head_fold.parameters()) +
                   list(model.logx_head.parameters()))   # [FIX 8]
    head_ids = {id(p) for p in head_params}

    cnn_params = [p for p in model.parameters()
                  if id(p) not in backbone_ids and id(p) not in head_ids]

    opt = torch.optim.AdamW([
        {"params": cnn_params,      "lr": cfg.lr,                          "name": "cnn"},
        {"params": backbone_params, "lr": cfg.lr * cfg.gru_lr_scale,       "name": "backbone"},
        {"params": head_params,     "lr": cfg.lr * cfg.head_lr_scale,      "name": "heads"},
    ], weight_decay=cfg.wd)

    print(f"[optim] LR groups — cnn: {cfg.lr:.1e}  "
          f"backbone: {cfg.lr * cfg.gru_lr_scale:.1e}  "
          f"heads: {cfg.lr * cfg.head_lr_scale:.1e}  "
          f"| clip — cnn/heads: {cfg.grad_clip:.2f}  "
          f"backbone: {cfg.grad_clip * cfg.backbone_clip_scale:.2f}")

    steps_per_epoch = max(1, len(train_loader))
    total_steps     = cfg.epochs * steps_per_epoch
    # [FIX 5] Epoch-based warmup — clearer than fraction-of-total
    warmup_steps    = cfg.warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return max(0.01, step / max(1, warmup_steps))  # min 1% LR during warmup
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * t)))  # cosine to min 1%

    sched  = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    best_path    = os.path.join(cfg.out_dir, "best.pt")
    last_path    = os.path.join(cfg.out_dir, "last.pt")
    history_path = os.path.join(cfg.out_dir, "history.jsonl")

    start_epoch  = 1
    global_step  = 0
    best_score   = -1.0
    no_improve   = 0
    thr_ads      = {"state": 0.5, "trans": 0.5}
    thr_fold     = {"state": 0.5, "trans": 0.5}

    if cfg.resume:
        ck = safe_torch_load(cfg.resume, map_location=device)
        model.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
        if "opt" in ck:
            try: opt.load_state_dict(ck["opt"])
            except Exception as e: print(f"[resume] opt load failed: {e}")
        start_epoch = int(ck.get("epoch", 0)) + 1
        global_step = int(ck.get("global_step", 0))
        best_score  = float(ck.get("best_score", best_score))
        no_improve  = int(ck.get("no_improve", no_improve))
        thr_ads     = ck.get("thr_ads", thr_ads)
        thr_fold    = ck.get("thr_fold", thr_fold)
        print(f"[resume] epoch={start_epoch} global_step={global_step} best={best_score:.4f}")

    def save_ckpt(path, epoch):
        torch.save({
            "model":       model.state_dict(),
            "opt":         opt.state_dict(),
            "scaler":      scaler.state_dict() if (cfg.amp and device.type == "cuda") else None,
            "epoch":       epoch,
            "global_step": global_step,
            "cfg":         cfg.__dict__,
            "best_score":  best_score,
            "no_improve":  no_improve,
            "thr_ads":     thr_ads,
            "thr_fold":    thr_fold,
        }, path)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        run_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            vox     = batch["vox"].to(device, dtype=torch.float32)
            kde     = batch["kde"].to(device, dtype=torch.float32)
            dtb     = batch["dt_bin"].to(device, dtype=torch.float32)
            y_state = batch["y_state"].to(device, dtype=torch.float32)
            y_trans = batch["y_trans"].to(device, dtype=torch.float32)
            mask    = batch["mask"].to(device, dtype=torch.float32)

            # [FIX 7] Kinetic features
            kin       = batch["kin"].to(device, dtype=torch.float32)        # (B, T, 4)
            kin_avail = (kin.abs().sum(dim=[1, 2]) > 0).float().to(device)  # (B,) 1=present 0=zeros

            # [FIX 8] GT exchange rate for logx regression
            logx_gt = batch["logx"].to(device, dtype=torch.float32)         # (B,)

            # [FIX 4] Label-smoothed state targets (only used in BCE, not metrics)
            y_state_sm = label_smooth(y_state, cfg.label_smooth_state)

            y_trans_from_state = trans_from_state_tensor(y_state)
            y_trans_d          = dilate_1d_binary(y_trans,             cfg.trans_dilate)
            y_tfs_d            = dilate_1d_binary(y_trans_from_state,  cfg.trans_dilate)

            task_np  = batch["task_id"].cpu().numpy().astype(int)
            sel_ads  = torch.tensor((task_np == 0).astype(np.float32), device=device).unsqueeze(1)
            sel_fold = torch.tensor((task_np == 1).astype(np.float32), device=device).unsqueeze(1)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
                out = model(vox, kde, dtb, kin=kin, kin_avail=kin_avail)

                def task_loss(ls, lt, sel_f, focal_fn):
                    m = mask * sel_f
                    if m.sum() < 0.5:
                        return torch.tensor(0.0, device=device, requires_grad=False)

                    # State loss: BCE with smoothed targets + dice
                    lsb = (F.binary_cross_entropy_with_logits(
                        ls, y_state_sm, reduction="none") * m).sum() / (m.sum() + 1e-6)

                    # Trans loss: plain BCE during warmup → focal after warmup
                    # Focal loss with pos_weight during warmup produces large gradients
                    # that overwhelm the trans head before it has any signal
                    if global_step < warmup_steps:
                        lt_main = (F.binary_cross_entropy_with_logits(
                            lt, y_trans_d, reduction="none") * m).sum() / (m.sum() + 1e-6)
                    else:
                        lt_main = focal_fn(lt, y_trans_d, m)

                    lt_cons = (F.binary_cross_entropy_with_logits(
                        lt, y_tfs_d, reduction="none") * m).sum() / (m.sum() + 1e-6)

                    ps = torch.sigmoid(ls)
                    tv = tv_loss_probs(ps, m)

                    return (
                        cfg.w_state * (lsb + cfg.w_dice * dice(ls, y_state, m))
                        + cfg.w_trans * (lt_main + cfg.w_dice * dice(lt, y_trans_d, m))
                        + cfg.w_consistency * lt_cons
                        + cfg.w_tv_state * tv
                    )

                loss = (task_loss(out["logits_state_ads"],  out["logits_trans_ads"],  sel_ads,  trans_focal_ads) +
                        task_loss(out["logits_state_fold"], out["logits_trans_fold"], sel_fold, trans_focal_fold))

                # [FIX 8] Exchange-rate regression — MSE on log10(ksum_dtbin)
                # MSE gives full gradient at tails (x=-3 slow, x=+1 fast)
                # Huber was down-weighting extremes causing tail compression
                if cfg.w_logx > 0:
                    logx_loss = F.mse_loss(out["logx_pred"], logx_gt)
                    loss = loss + cfg.w_logx * logx_loss

            scaler.scale(loss).backward()

            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                # [FIX 6] Per-group gradient clipping:
                # Backbone (biGRU) gets a tighter clip to prevent recurrent explosion
                # CNN and heads get the standard clip
                bb_gnorm  = torch.nn.utils.clip_grad_norm_(
                    backbone_params, cfg.grad_clip * cfg.backbone_clip_scale)
                cnn_gnorm = torch.nn.utils.clip_grad_norm_(
                    cnn_params, cfg.grad_clip)
                hd_gnorm  = torch.nn.utils.clip_grad_norm_(
                    head_params, cfg.grad_clip)
                total_gnorm = float(bb_gnorm) + float(cnn_gnorm) + float(hd_gnorm)
                # Warn only when backbone explodes post-warmup
                if float(bb_gnorm) > cfg.grad_clip * cfg.backbone_clip_scale * 5 and global_step >= warmup_steps:
                    print(f"  [WARN] backbone grad norm={float(bb_gnorm):.2f} at step {global_step}")

            scaler.step(opt)
            scaler.update()
            sched.step()

            global_step += 1
            run_loss    += float(loss.item())
            n_batches   += 1

        train_loss = run_loss / max(1, n_batches)

        # Threshold sweep on validation
        thr_ads["state"],  thr_ads["trans"]  = sweep_thresholds(model, val_loader, device, cfg, 0)
        thr_fold["state"], thr_fold["trans"] = sweep_thresholds(model, val_loader, device, cfg, 1)

        val_ads  = eval_task(model, val_loader, device, cfg, 0, thr_ads["state"],  thr_ads["trans"])
        val_fold = eval_task(model, val_loader, device, cfg, 1, thr_fold["state"], thr_fold["trans"])

        # [DIAG] Logit statistics
        lstats = compute_logit_stats(model, val_loader, device)
        if lstats["state_logit_std"] < 0.1:
            print(f"  [WARN] state head may be collapsed: std={lstats['state_logit_std']:.4f}")
        if lstats["trans_logit_std"] < 0.1:
            print(f"  [WARN] trans head may be collapsed: std={lstats['trans_logit_std']:.4f}")

        # [DIAG] Per-xbin accuracy
        xbin_res = eval_per_xbin(model, val_loader, device, cfg, thr_ads, thr_fold)
        xbin_acc_str = " ".join(
            f"{a:.2f}" for a in xbin_res["acc"]
        )

        # Score: state accuracy + tol-trans F1, penalise chatter mismatch
        # Use relative penalty: |sw_pr - sw_gt| / max(sw_gt, 1)
        # This penalises sw_pr=0 (under-predicting) as much as sw_pr=2*GT (over-predicting)
        # Also require state_acc > 0.52 on both tasks (above-chance floor)
        rel_chatter = (
            abs(val_ads["sw_pr"]  - val_ads["sw_gt"])  / max(val_ads["sw_gt"],  1.0) +
            abs(val_fold["sw_pr"] - val_fold["sw_gt"]) / max(val_fold["sw_gt"], 1.0)
        )
        chatter_pen = 0.05 * rel_chatter

        # pi1 calibration penalty: if pi1_pr is far from GT, model is degenerate
        pi1_pen = 0.1 * (
            abs(val_ads["pi1_pr"]  - val_ads["pi1_gt"]) +
            abs(val_fold["pi1_pr"] - val_fold["pi1_gt"])
        )

        score = 0.5 * (
            val_ads["state_acc"]  + 0.8 * val_ads["trans_tol_f1"] +
            val_fold["state_acc"] + 0.8 * val_fold["trans_tol_f1"]
        ) - chatter_pen - pi1_pen

        # [FIX 8] Compute logx MAE on validation set
        logx_mae = 0.0
        if cfg.w_logx > 0:
            model.eval()
            logx_errs = []
            with torch.no_grad():
                for _b in val_loader:
                    _vox = _b["vox"].to(device, dtype=torch.float32)
                    _kde = _b["kde"].to(device, dtype=torch.float32)
                    _dtb = _b["dt_bin"].to(device, dtype=torch.float32)
                    _kin = _b["kin"].to(device, dtype=torch.float32)
                    _ka  = (_kin.abs().sum(dim=[1,2]) > 0).float().to(device)
                    _lgt = _b["logx"].to(device, dtype=torch.float32)
                    _out = model(_vox, _kde, _dtb, kin=_kin, kin_avail=_ka)
                    logx_errs.append((_out["logx_pred"] - _lgt).abs().cpu())
            logx_mae = float(torch.cat(logx_errs).mean().item())
            model.train()

        lrs = {g["name"]: g["lr"] for g in opt.param_groups}
        print(
            f"\nEpoch {epoch:03d}/{cfg.epochs} | "
            f"lr cnn={lrs['cnn']:.2e} bb={lrs['backbone']:.2e} hd={lrs['heads']:.2e} | "
            f"loss={train_loss:.4f} | score={score:.3f} "
            f"(chat_pen={chatter_pen:.3f} pi1_pen={pi1_pen:.3f})\n"
            f"  ADS : acc={val_ads['state_acc']:.3f} macroF1={val_ads['state_macro_f1']:.3f} "
            f"transTolF1={val_ads['trans_tol_f1']:.3f} "
            f"pi1 GT/Pr={val_ads['pi1_gt']:.3f}/{val_ads['pi1_pr']:.3f} "
            f"sw GT/Pr={val_ads['sw_gt']:.2f}/{val_ads['sw_pr']:.2f} "
            f"(thrS={thr_ads['state']:.2f} thrT={thr_ads['trans']:.2f})\n"
            f"  FOLD: acc={val_fold['state_acc']:.3f} macroF1={val_fold['state_macro_f1']:.3f} "
            f"transTolF1={val_fold['trans_tol_f1']:.3f} "
            f"pi1 GT/Pr={val_fold['pi1_gt']:.3f}/{val_fold['pi1_pr']:.3f} "
            f"sw GT/Pr={val_fold['sw_gt']:.2f}/{val_fold['sw_pr']:.2f} "
            f"(thrS={thr_fold['state']:.2f} thrT={thr_fold['trans']:.2f})\n"
            f"  logit_std: state={lstats['state_logit_std']:.3f} trans={lstats['trans_logit_std']:.3f}"
            + (f"  logx_MAE={logx_mae:.3f} (ideal→0, random≈1.3)" if cfg.w_logx > 0 else "") + "\n"
            f"  xbin_acc : [{xbin_acc_str}]"
        )

        save_ckpt(last_path, epoch)

        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "epoch":       epoch,
                "train_loss":  train_loss,
                "score":       score,
                "chatter_pen": chatter_pen,
                "pi1_pen":     pi1_pen,
                "thr_ads":     thr_ads,
                "thr_fold":    thr_fold,
                "val_ads":     val_ads,
                "val_fold":    val_fold,
                "logit_stats": lstats,
                "xbin_acc":    xbin_res["acc"].tolist(),
            }) + "\n")

        if score > best_score + 1e-4:
            best_score = score
            no_improve = 0
            save_ckpt(best_path, epoch)
            print(f"  ✓ New best score: {best_score:.4f}")

            with open(os.path.join(cfg.out_dir, "calibration.json"), "w") as f:
                json.dump({
                    "model_version": "v4_temporal",
                    "bins":    cfg.bins,
                    "t_bins":  cfg.t_bins,
                    "checkpoint": "best.pt",
                    "thresholds": {
                        "ads":  {"state_thr": thr_ads["state"],  "trans_thr": thr_ads["trans"]},
                        "fold": {"state_thr": thr_fold["state"], "trans_thr": thr_fold["trans"]},
                    },
                    "postproc_median_size": cfg.postproc_median_size,
                    "eval_trans_tol": cfg.eval_trans_tol,
                    "x_range":   [cfg.x_min, cfg.x_max],
                    "xbin_count": cfg.xbin_count,
                    "sampler": "uniform_xbins(+task_balance)",
                    "regularizers": {
                        "w_tv_state":       cfg.w_tv_state,
                        "w_trans_sparsity": cfg.w_trans_sparsity,
                        "w_consistency":    cfg.w_consistency,
                        "label_smooth":     cfg.label_smooth_state,
                    },
                }, f, indent=2)
        else:
            no_improve += 1
            print(f"  No improvement {no_improve}/{cfg.patience}")
            if no_improve >= cfg.patience:
                print(f"\n[EARLY STOPPING] epoch {epoch}")
                break

    # -----------------------------------------------------------------------
    # Final test evaluation
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE — TEST evaluation")
    print("=" * 70)

    if os.path.exists(best_path):
        ck = safe_torch_load(best_path, map_location=device)
        model.load_state_dict(ck["model"], strict=True)

    ads_s = thr_ads["state"];   ads_t = thr_ads["trans"]
    fold_s = thr_fold["state"]; fold_t = thr_fold["trans"]
    calib_path = os.path.join(cfg.out_dir, "calibration.json")
    if os.path.exists(calib_path):
        calib  = json.load(open(calib_path, "r"))
        ads_s  = float(calib["thresholds"]["ads"]["state_thr"])
        ads_t  = float(calib["thresholds"]["ads"]["trans_thr"])
        fold_s = float(calib["thresholds"]["fold"]["state_thr"])
        fold_t = float(calib["thresholds"]["fold"]["trans_thr"])

    test_ads  = eval_task(model, test_loader, device, cfg, 0, ads_s, ads_t)
    test_fold = eval_task(model, test_loader, device, cfg, 1, fold_s, fold_t)

    print(f"\n[BEST VAL SCORE] {best_score:.4f}")
    print("[TEST ADS ]", json.dumps(test_ads,  indent=2))
    print("[TEST FOLD]", json.dumps(test_fold, indent=2))

    test_results_path = os.path.join(cfg.out_dir, "test_results.json")
    with open(test_results_path, "w") as f:
        json.dump({"best_val_score": best_score,
                   "test_ads": test_ads, "test_fold": test_fold}, f, indent=2)

    if cfg.save_analysis:
        val_csv  = os.path.join(cfg.out_dir, "analysis_val",  "val_window_kinetics.csv")
        test_csv = os.path.join(cfg.out_dir, "analysis_test", "test_window_kinetics.csv")
        write_window_kinetics_csv(model, val_ds,  device, cfg, val_csv,
                                  {"state": ads_s, "trans": ads_t},
                                  {"state": fold_s, "trans": fold_t})
        write_window_kinetics_csv(model, test_ds, device, cfg, test_csv,
                                  {"state": ads_s, "trans": ads_t},
                                  {"state": fold_s, "trans": fold_t})
        print("[analysis] wrote:", val_csv, test_csv)

        points_csv = os.path.join(cfg.out_dir, "analysis_test", "pred_points_chickenbone.csv")
        write_pred_points_chickenbone_csv(test_ds, points_csv)
        print("[analysis] wrote:", points_csv)

    print(f"\n[DONE]\n  best.pt : {best_path}\n  last.pt : {last_path}\n" + "=" * 70)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> TrainCfg:
    ap = argparse.ArgumentParser(description="Chickenbone v4 — temporal GRU training")

    ap.add_argument("--parts_dir",       required=True)
    ap.add_argument("--out_dir",         required=True)
    ap.add_argument("--shard_prefix",    default="")
    ap.add_argument("--bins",            type=int,   default=32)
    ap.add_argument("--t_bins",          type=int,   default=32)
    ap.add_argument("--dt_bin_fallback", type=float, default=0.001)
    ap.add_argument("--cache_dir",       default=None)

    ap.add_argument("--epochs",  type=int,   default=80)
    ap.add_argument("--batch",   type=int,   default=32)
    ap.add_argument("--lr",      type=float, default=2e-4)   # [FIX 2]
    ap.add_argument("--wd",      type=float, default=1e-4)   # [FIX 2]
    ap.add_argument("--seed",    type=int,   default=1)
    ap.add_argument("--amp",     action="store_true")

    ap.add_argument("--ads_mode",  type=int, default=1)
    ap.add_argument("--fold_mode", type=int, default=2)

    ap.add_argument("--x_min",      type=float, default=-3.0)
    ap.add_argument("--x_max",      type=float, default=1.2)
    ap.add_argument("--xbin_count", type=int,   default=18)
    ap.add_argument("--no_task_balance", action="store_true")

    # [FIX 1] loss weights
    ap.add_argument("--w_state",          type=float, default=3.0)
    ap.add_argument("--w_trans",          type=float, default=1.5)
    ap.add_argument("--w_dice",           type=float, default=0.3)
    ap.add_argument("--w_consistency",    type=float, default=0.3)
    ap.add_argument("--w_tv_state",       type=float, default=0.05)
    ap.add_argument("--w_trans_sparsity", type=float, default=0.0)  # disabled

    # [FIX 4]
    ap.add_argument("--label_smooth_state",   type=float, default=0.1)
    ap.add_argument("--postproc_median_size", type=int,   default=3)

    ap.add_argument("--trans_dilate", type=int,   default=1)
    ap.add_argument("--trans_alpha",  type=float, default=0.25)
    ap.add_argument("--trans_gamma",  type=float, default=1.0)   # [FIX 5] was 2.0

    # GRU arch
    ap.add_argument("--gru_hidden", type=int,   default=128)
    ap.add_argument("--gru_layers", type=int,   default=2)
    ap.add_argument("--dropout",    type=float, default=0.2)

    # [FIX 8] Exchange-rate regression
    ap.add_argument("--w_logx", type=float, default=0.5,
                    help="Weight for logx Huber regression loss (0=disabled)")

    # [FIX 7] Kinetic features
    ap.add_argument("--no_kinetic", action="store_true",
                    help="Disable kinetic branch (ablation only)")

    # [FIX 5] Per-group LR scaling and epoch-based warmup
    ap.add_argument("--gru_lr_scale",       type=float, default=0.1)   # lowered from 0.3
    ap.add_argument("--head_lr_scale",      type=float, default=2.0)
    ap.add_argument("--warmup_epochs",      type=int,   default=5)
    # [FIX 6] Per-group gradient clip
    ap.add_argument("--backbone_clip_scale", type=float, default=0.3)

    ap.add_argument("--patience",       type=int,   default=15)
    ap.add_argument("--eval_trans_tol", type=int,   default=1)
    ap.add_argument("--save_analysis",  action="store_true")
    ap.add_argument("--grad_clip",      type=float, default=1.0)

    ap.add_argument("--thr_min",   type=float, default=0.05)
    ap.add_argument("--thr_max",   type=float, default=0.95)
    ap.add_argument("--thr_steps", type=int,   default=19)

    ap.add_argument("--resume", default=None)

    a = ap.parse_args()
    return TrainCfg(
        parts_dir=a.parts_dir,       out_dir=a.out_dir,
        shard_prefix=a.shard_prefix, bins=a.bins,
        t_bins=a.t_bins,             dt_bin_fallback=a.dt_bin_fallback,
        cache_dir=a.cache_dir,

        epochs=a.epochs, batch=a.batch, lr=a.lr, wd=a.wd,
        seed=a.seed,     amp=a.amp,

        ads_mode=a.ads_mode, fold_mode=a.fold_mode,
        x_min=a.x_min, x_max=a.x_max, xbin_count=a.xbin_count,
        task_balance=(not a.no_task_balance),

        w_state=a.w_state,          w_trans=a.w_trans,
        w_dice=a.w_dice,            w_consistency=a.w_consistency,
        w_tv_state=a.w_tv_state,    w_trans_sparsity=a.w_trans_sparsity,

        label_smooth_state=a.label_smooth_state,
        postproc_median_size=a.postproc_median_size,

        trans_dilate=a.trans_dilate, trans_alpha=a.trans_alpha,
        trans_gamma=a.trans_gamma,

        gru_hidden=a.gru_hidden, gru_layers=a.gru_layers,
        dropout=a.dropout,
        w_logx=a.w_logx,
        use_kinetic=not a.no_kinetic,
        gru_lr_scale=a.gru_lr_scale,
        head_lr_scale=a.head_lr_scale,
        warmup_epochs=a.warmup_epochs,
        backbone_clip_scale=a.backbone_clip_scale,

        patience=a.patience,         eval_trans_tol=a.eval_trans_tol,
        save_analysis=a.save_analysis, grad_clip=a.grad_clip,

        thr_min=a.thr_min, thr_max=a.thr_max, thr_steps=a.thr_steps,
        resume=a.resume,
    )


def main():
    cfg = parse_args()
    ensure_dir(cfg.out_dir)
    with open(os.path.join(cfg.out_dir, "train_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)
    train(cfg)


if __name__ == "__main__":
    main()