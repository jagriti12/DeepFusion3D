# Training_clean_STREAM_v8_6_3.py
# -----------------------------------------------------------------------------
# v8.6.3_STREAM_PIPELINE_FIX
#
# Changes vs v8.6.2:
#   ✅ default epochs=20, patience=5 (pipeline debug mode)
#   ✅ NEW: state->transition consistency loss to fight "too few switches"
#        trans_from_state[t] = 1 if state[t]!=state[t-1] else 0
#        We train transition head toward BOTH:
#           (a) provided y_trans labels
#           (b) derived trans_from_state labels
#        This reduces systematic rate underestimation from over-smoothed states.
#
# Windows CMD:
#   cd /d "C:\...\CLEAN_021926"
#   python Training_clean_STREAM_v8_6_3.py ^
#     --parts_dir "C:\...\NPY_PARTS\clean_kinetics_v4_6_3" ^
#     --out_dir   "C:\...\TRAIN_RUNS\v8_6_3_STREAM_PIPEFIX" ^
#     --bins 16 --t_bins 32 ^
#     --epochs 20 --patience 5 --batch 32 ^
#     --lr 1e-5 --wd 5e-4 ^
#     --save_analysis ^
#     --w_trans 4.0 --w_consistency 1.0 ^
#     --trans_dilate 1 ^
#     --eval_trans_tol 1 ^
#     --dt_bin_fallback 0.001 ^
#     --thr_min 0.05 --thr_max 0.95 --thr_steps 19
# -----------------------------------------------------------------------------

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import math
import glob
import argparse
import zipfile
import shutil
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def count_switches(x: np.ndarray) -> int:
    x = np.asarray(x).astype(int)
    return int(np.sum(x[1:] != x[:-1])) if x.size > 1 else 0

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)

def trans_from_state_tensor(y_state: torch.Tensor) -> torch.Tensor:
    """
    y_state: (B,T) in {0,1} float
    returns: (B,T) in {0,1} float, with trans[0]=0 and trans[t]=1 if state changes at t.
    NOTE: aligns with the common convention trans[t] corresponds to (t-1)->t.
    """
    # ensure binary
    ys = (y_state > 0.5).float()
    d = torch.abs(ys[:, 1:] - ys[:, :-1])
    z0 = torch.zeros((ys.shape[0], 1), device=ys.device, dtype=ys.dtype)
    return torch.cat([z0, (d > 0).float()], dim=1)


# -----------------------------
# Metrics
# -----------------------------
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
    f1_pos = bin_f1(y_true, y_pred)
    f1_neg = bin_f1(1 - y_true, 1 - y_pred)
    return 0.5 * (f1_pos + f1_neg)

def _dilate_np(a: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return a
    out = a.copy()
    for i in range(len(a)):
        if a[i] == 1:
            out[max(0, i-r):min(len(a), i+r+1)] = 1
    return out

def dilate_1d_binary(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    x = x.unsqueeze(1)
    x = F.max_pool1d(x, kernel_size=2*radius+1, stride=1, padding=radius)
    return x.squeeze(1)


# -----------------------------
# Losses
# -----------------------------
class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets, mask=None):
        p = torch.sigmoid(logits)
        if mask is None:
            mask = torch.ones_like(targets)
        p = p * mask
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
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        focal = (self.alpha * targets + (1 - self.alpha) * (1 - targets)) * (1 - pt).pow(self.gamma)
        return (focal * bce * mask).sum() / (mask.sum() + 1e-6)


# -----------------------------
# NPZ shards listing + meta
# -----------------------------
def list_npz_shards(parts_dir: str, name: str = "TRAINSET_3D_COMBINED") -> List[str]:
    shards = sorted(glob.glob(os.path.join(parts_dir, f"{name}_arrays_part*.npz")))
    if not shards:
        shards = sorted(glob.glob(os.path.join(parts_dir, "*_arrays_part*.npz")))
    if not shards:
        raise FileNotFoundError(f"No NPZ shards found in: {parts_dir}")
    print(f"[shards] Found {len(shards)} NPZ shards")
    return shards

def load_meta_json(parts_dir: str, name: str = "TRAINSET_3D_COMBINED") -> Dict[str, Any]:
    for p in [os.path.join(parts_dir, f"{name}_meta.json"), os.path.join(parts_dir, "meta.json")]:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


# -----------------------------
# Memmap cache extraction (NPZ -> NPY)
# -----------------------------
REQUIRED_KEYS = ["vox", "kde_xy", "kde_xz", "kde_yz", "state_bins", "trans_bins", "mode", "traj"]
OPTIONAL_KEYS = ["dt_bin"]

def default_cache_dir(parts_dir: str, dataset_name: str) -> str:
    home = os.path.expanduser("~")
    base = os.path.join(home, "npz_mmap_cache")
    return os.path.join(base, os.path.basename(parts_dir), dataset_name)

def _cache_paths_for_shard(cache_dir: str, shard_path: str, key: str) -> str:
    base = os.path.splitext(os.path.basename(shard_path))[0]
    return os.path.join(cache_dir, base, f"{key}.npy")

def extract_npz_members_to_cache(shard_path: str, cache_dir: str, keys: List[str]) -> Dict[str, str]:
    out = {}
    base_dir = os.path.join(cache_dir, os.path.splitext(os.path.basename(shard_path))[0])
    ensure_dir(base_dir)

    with zipfile.ZipFile(shard_path, "r") as zf:
        names = set(zf.namelist())
        for key in keys:
            member = f"{key}.npy"
            dst = _cache_paths_for_shard(cache_dir, shard_path, key)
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
    def __init__(self, shard_path: str, cache_dir: str, dt_bin_fallback: float):
        self.shard_path = shard_path
        self.cache_dir = cache_dir
        self.dt_bin_fallback = float(dt_bin_fallback)

        keys = REQUIRED_KEYS + OPTIONAL_KEYS
        paths = extract_npz_members_to_cache(shard_path, cache_dir, keys)

        for k in REQUIRED_KEYS:
            if not paths.get(k):
                raise KeyError(f"Missing required key '{k}' inside: {shard_path}")

        self.vox        = np.load(paths["vox"],      mmap_mode="r")
        self.kxy        = np.load(paths["kde_xy"],   mmap_mode="r")
        self.kxz        = np.load(paths["kde_xz"],   mmap_mode="r")
        self.kyz        = np.load(paths["kde_yz"],   mmap_mode="r")
        self.state_bins = np.load(paths["state_bins"], mmap_mode="r")
        self.trans_bins = np.load(paths["trans_bins"], mmap_mode="r")
        self.mode_arr   = np.load(paths["mode"], mmap_mode="r")
        self.traj_arr   = np.load(paths["traj"], mmap_mode="r")

        self.dt_bin_arr = None
        if paths.get("dt_bin") and paths["dt_bin"] and os.path.exists(paths["dt_bin"]):
            self.dt_bin_arr = np.load(paths["dt_bin"], mmap_mode="r")

        self.N = int(self.traj_arr.shape[0])

    def get_dt_bin(self, i: int) -> float:
        if self.dt_bin_arr is None:
            return self.dt_bin_fallback
        v = self.dt_bin_arr[i]
        return float(v) if np.ndim(v) == 0 else float(v.item())


def scan_all_traj_ids(shard_paths: List[str], cache_dir: str, dt_bin_fallback: float) -> np.ndarray:
    all_ids = []
    for sp in shard_paths:
        st = ShardStore(sp, cache_dir, dt_bin_fallback)
        all_ids.append(np.unique(np.asarray(st.traj_arr, dtype=np.int64)))
    return np.unique(np.concatenate(all_ids)) if all_ids else np.array([], dtype=np.int64)


# -----------------------------
# Dataset
# -----------------------------
class MultiShardKineticsDataset(Dataset):
    def __init__(
        self,
        shard_paths: List[str],
        cache_dir: str,
        split_traj_ids: np.ndarray,
        bins: int,
        t_bins: int,
        exclude_nd: bool,
        ads_mode: int,
        fold_mode: int,
        dt_bin_fallback: float,
    ):
        super().__init__()
        self.bins = int(bins)
        self.t_bins = int(t_bins)
        self.exclude_nd = bool(exclude_nd)
        self.ads_mode = int(ads_mode)
        self.fold_mode = int(fold_mode)
        self.dt_bin_fallback = float(dt_bin_fallback)

        self.cache_dir = cache_dir
        ensure_dir(self.cache_dir)

        self.stores: List[ShardStore] = [ShardStore(sp, self.cache_dir, self.dt_bin_fallback) for sp in shard_paths]

        split_traj_ids = np.asarray(split_traj_ids, dtype=np.int64)
        self.items: List[Tuple[int, int]] = []
        self.task_id: List[int] = []
        self.has_event: List[bool] = []

        for sid, st in enumerate(self.stores):
            mode = np.asarray(st.mode_arr, dtype=np.int64)
            traj = np.asarray(st.traj_arr, dtype=np.int64)

            task = np.full((st.N,), -1, dtype=np.int64)
            task[mode == self.ads_mode] = 0
            task[mode == self.fold_mode] = 1

            m = (task >= 0) & np.isin(traj, split_traj_ids)
            if self.exclude_nd:
                m = m & (mode != 0)

            idx = np.where(m)[0]
            if idx.size == 0:
                continue

            tb = np.asarray(st.trans_bins[idx], dtype=np.int8)
            hev = np.any(tb > 0, axis=1)

            for j, i in enumerate(idx.tolist()):
                self.items.append((sid, int(i)))
                self.task_id.append(int(task[i]))
                self.has_event.append(bool(hev[j]))

        self.task_id = np.asarray(self.task_id, dtype=np.int64)
        self.has_event = np.asarray(self.has_event, dtype=bool)

    def __len__(self) -> int:
        return len(self.items)

    def _normalize_vox(self, vox: np.ndarray) -> np.ndarray:
        v = np.asarray(vox)
        if v.ndim >= 5:
            v = np.squeeze(v)
        if v.ndim == 4:
            if v.shape == (self.t_bins, self.bins, self.bins, self.bins):
                return v
            if v.shape == (self.bins, self.bins, self.bins, self.t_bins):
                return np.transpose(v, (3, 0, 1, 2))
            if v.shape[0] == 1:
                return np.repeat(v, self.t_bins, axis=0)
            raise ValueError(f"Unrecognized vox shape {v.shape}")
        if v.ndim == 3 and v.shape == (self.bins, self.bins, self.bins):
            return np.repeat(v[None], self.t_bins, axis=0)
        raise ValueError(f"Unexpected vox shape {v.shape}")

    def _normalize_kde_plane(self, p: np.ndarray) -> np.ndarray:
        a = np.asarray(p)
        if a.ndim == 3:
            if a.shape[0] == self.t_bins:
                return a
            if a.shape[-1] == self.t_bins:
                return np.transpose(a, (2, 0, 1))
            raise ValueError(f"Unrecognized KDE plane shape {a.shape}")
        if a.ndim == 2:
            return np.repeat(a[None], self.t_bins, axis=0)
        raise ValueError(f"Unexpected KDE plane shape {a.shape}")

    def __getitem__(self, j: int) -> Dict[str, Any]:
        sid, i = self.items[j]
        st = self.stores[sid]
        task_id = int(self.task_id[j])

        vox_i = self._normalize_vox(st.vox[i]).astype(np.float32, copy=False)
        kxy = self._normalize_kde_plane(st.kxy[i])
        kxz = self._normalize_kde_plane(st.kxz[i])
        kyz = self._normalize_kde_plane(st.kyz[i])
        kde_i = np.stack([kxy, kxz, kyz], axis=1).astype(np.float32, copy=False)  # (T,3,X,Y)

        y_state = np.asarray(st.state_bins[i], dtype=np.float32)
        y_trans = np.asarray(st.trans_bins[i], dtype=np.float32)

        dt_bin = float(st.get_dt_bin(i))

        return {
            "vox":     torch.from_numpy(vox_i).float(),           # (T, B, B, B)
            "kde":     torch.from_numpy(kde_i).float(),           # (T, 3, B, B)
            "y_state": torch.from_numpy(y_state).float(),         # (T,)
            "y_trans": torch.from_numpy(y_trans).float(),         # (T,)
            "mask":    torch.ones(self.t_bins, dtype=torch.float32),
            "task_id": torch.tensor(task_id, dtype=torch.int64),
            "traj":    torch.tensor(int(st.traj_arr[i]), dtype=torch.int64),
            "dt_bin":  torch.tensor(dt_bin, dtype=torch.float32),
        }


# -----------------------------
# Model
# -----------------------------
class VoxBranch(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, 24, 3, padding=1), nn.BatchNorm3d(24), nn.ReLU(inplace=True),
            nn.Conv3d(24, 32, 3, stride=2, padding=1), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, 48, 3, stride=2, padding=1), nn.BatchNorm3d(48), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
    def forward(self, x):
        return self.net(x).flatten(1)  # (B,48)

class KDEBranch(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
    def forward(self, x):
        B, T, C, X, Y = x.shape
        return self.net(x.reshape(B, T*C, X, Y)).flatten(1)  # (B,48)

class AdsFoldMultiTaskNet(nn.Module):
    def __init__(self, t_bins: int, kde_planes: int = 3):
        super().__init__()
        self.t_bins = int(t_bins)

        self.vox  = VoxBranch(in_ch=self.t_bins)
        self.kde  = KDEBranch(in_ch=self.t_bins * kde_planes)
        self.fuse = nn.Sequential(
            nn.Linear(96, 128), nn.ReLU(inplace=True), nn.Dropout(0.25),
            nn.Linear(128, 128), nn.ReLU(inplace=True),
        )

        self.trunk_state = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True))
        self.trunk_trans = nn.Sequential(nn.Linear(129, 128), nn.ReLU(inplace=True))

        self.state_ads  = nn.Linear(128, self.t_bins)
        self.trans_ads  = nn.Linear(128, self.t_bins)
        self.state_fold = nn.Linear(128, self.t_bins)
        self.trans_fold = nn.Linear(128, self.t_bins)

    def forward(self, vox, kde, dt_bin):
        dt_bin = dt_bin.view(-1, 1)
        dt_feat = torch.log1p(torch.clamp(dt_bin * 1000.0, min=0.0))  # ms scale then log1p

        f  = self.fuse(torch.cat([self.vox(vox), self.kde(kde)], dim=1))
        fs = self.trunk_state(f)
        ft = self.trunk_trans(torch.cat([f, dt_feat], dim=1))

        return {
            "logits_state_ads":  self.state_ads(fs),
            "logits_trans_ads":  self.trans_ads(ft),
            "logits_state_fold": self.state_fold(fs),
            "logits_trans_fold": self.trans_fold(ft),
        }


# -----------------------------
# Train config
# -----------------------------
@dataclass
class TrainCfg:
    parts_dir: str
    out_dir: str
    bins: int
    t_bins: int
    dataset_name: str = "TRAINSET_3D_COMBINED"
    dt_bin_fallback: float = 0.001
    cache_dir: Optional[str] = None

    epochs:  int   = 20
    batch:   int   = 32
    lr:      float = 1e-5
    wd:      float = 5e-4
    seed:    int   = 1
    amp:     bool  = False

    exclude_nd: bool = False
    ads_mode:  int   = 1
    fold_mode: int   = 2

    w_state: float = 1.0
    w_trans: float = 4.0
    w_dice:  float = 0.5

    # NEW: consistency loss weight (trans head should match trans implied by GT state)
    w_consistency: float = 1.0

    trans_dilate: int   = 1
    trans_alpha:  float = 0.25
    trans_gamma:  float = 2.0

    event_oversample: float = 0.70
    task_balance:     bool  = True

    patience:       int  = 5
    eval_trans_tol: int  = 1
    save_analysis:  bool = False
    grad_clip:      float = 1.0

    thr_min: float = 0.05
    thr_max: float = 0.95
    thr_steps: int = 19

    resume: Optional[str] = None


# -----------------------------
# Splits + loaders
# -----------------------------
def make_global_splits(all_traj_ids: np.ndarray, seed: int):
    rng  = np.random.default_rng(int(seed))
    uniq = np.array(all_traj_ids, dtype=np.int64)
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = int(round(0.80 * n))
    n_val   = int(round(0.10 * n))
    train = uniq[:n_train]
    val   = uniq[n_train:n_train+n_val]
    test  = uniq[n_train+n_val:]
    return train, val, test

def make_train_sampler(dataset: MultiShardKineticsDataset, event_oversample: float, task_balance: bool):
    has_event = dataset.has_event
    task_ids  = dataset.task_id

    w = np.ones(len(dataset), dtype=np.float64)

    p_evt = max(0.01, float(has_event.mean()))
    p_no  = max(0.01, float((~has_event).mean()))
    w[has_event]  *= event_oversample / p_evt
    w[~has_event] *= (1 - event_oversample) / p_no

    if task_balance:
        for tid in [0, 1]:
            m = (task_ids == tid)
            if m.any():
                p = max(0.01, float(m.mean()))
                w[m] *= 0.5 / p

    w /= (w.mean() + 1e-12)
    return WeightedRandomSampler(torch.from_numpy(w).double(), num_samples=len(dataset), replacement=True)

def build_loader(dataset: Dataset, cfg: TrainCfg, train: bool):
    if train:
        sampler = make_train_sampler(dataset, cfg.event_oversample, cfg.task_balance)
        return DataLoader(dataset, batch_size=cfg.batch, sampler=sampler, num_workers=0, pin_memory=False)
    else:
        return DataLoader(dataset, batch_size=cfg.batch, shuffle=False, num_workers=0, pin_memory=False)


# -----------------------------
# pos_weight from train split (trans only)
# -----------------------------
def compute_pos_weights(train_ds: MultiShardKineticsDataset):
    eps = 1e-6
    out = {}
    for task_id, name in [(0, "ADS"), (1, "FOLD")]:
        pos = 0.0
        neg = 0.0
        for (sid, i), tid in zip(train_ds.items, train_ds.task_id):
            if int(tid) != task_id:
                continue
            st = train_ds.stores[sid]
            y = np.asarray(st.trans_bins[i], dtype=np.int8)
            pos += float(np.sum(y == 1))
            neg += float(np.sum(y == 0))
        pw = float(np.clip(neg / (pos + eps), 1.0, 50.0)) if (pos + neg) > 0 else 1.0
        out[name] = pw
    print(f"[pos_weight] ADS={out['ADS']:.2f}  FOLD={out['FOLD']:.2f}")
    return out


# -----------------------------
# Threshold sweep
# -----------------------------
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

        out = model(vox, kde, dtb)
        key_s = "logits_state_ads" if task_id == 0 else "logits_state_fold"
        key_t = "logits_trans_ads" if task_id == 0 else "logits_trans_fold"
        ps = torch.sigmoid(out[key_s]).detach().cpu().numpy()
        pt = torch.sigmoid(out[key_t]).detach().cpu().numpy()

        ys = batch["y_state"].cpu().numpy().astype(np.float32)
        yt = batch["y_trans"].cpu().numpy().astype(np.float32)
        m  = batch["mask"].cpu().numpy().astype(bool)

        for b in range(ps.shape[0]):
            if not sel[b]:
                continue
            ps_list.append(ps[b][m[b]])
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
        pr = (ps >= thr).astype(int)
        mF1 = bin_macro_f1(ys, pr)
        if mF1 > best_sm:
            best_sm, best_s = float(mF1), float(thr)

    best_t, best_tf1 = 0.5, -1.0
    for thr in grid:
        pr = (pt >= thr).astype(int)
        f1 = bin_f1(yt, pr)
        if f1 > best_tf1:
            best_tf1, best_t = float(f1), float(thr)

    return best_s, best_t


# -----------------------------
# Eval
# -----------------------------
@torch.no_grad()
def eval_task(model, loader, device, cfg, task_id, state_thr, trans_thr):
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

        out   = model(vox, kde, dtb)
        key_s = "logits_state_ads" if task_id == 0 else "logits_state_fold"
        key_t = "logits_trans_ads" if task_id == 0 else "logits_trans_fold"
        ls, lt = out[key_s], out[key_t]

        y_trans_d = dilate_1d_binary(y_trans, cfg.trans_dilate)

        sel_f = torch.tensor(sel.astype(np.float32), device=device).unsqueeze(1)
        m_eff = mask * sel_f

        lsb  = (F.binary_cross_entropy_with_logits(ls, y_state, reduction="none") * m_eff).sum() / (m_eff.sum() + 1e-6)
        ltb  = (F.binary_cross_entropy_with_logits(lt, y_trans_d, reduction="none") * m_eff).sum() / (m_eff.sum() + 1e-6)

        loss = cfg.w_state * (lsb + cfg.w_dice * dice(ls, y_state, m_eff)) + \
               cfg.w_trans * (ltb + cfg.w_dice * dice(lt, y_trans_d, m_eff))

        tot_loss  += float(loss.item())
        tot_state += float(lsb.item())
        tot_trans += float(ltb.item())
        n_batches += 1

        ps = (torch.sigmoid(ls) >= state_thr).float().cpu().numpy()
        pt = (torch.sigmoid(lt) >= trans_thr).float().cpu().numpy()

        y_state_np = batch["y_state"].cpu().numpy().astype(int)
        y_trans_np = batch["y_trans"].cpu().numpy().astype(int)
        mask_np    = batch["mask"].cpu().numpy().astype(bool)

        for b in range(ps.shape[0]):
            if not sel[b]:
                continue
            m = mask_np[b]
            gt_s = y_state_np[b][m]
            pr_s = ps[b][m].astype(int)
            gt_t = y_trans_np[b][m]
            pr_t = pt[b][m].astype(int)

            all_st.append(gt_s); all_sp.append(pr_s)
            all_tt.append(gt_t); all_tp.append(pr_t)
            sw_gt_list.append(count_switches(gt_s))
            sw_pr_list.append(count_switches(pr_s))

    all_st = np.concatenate(all_st) if all_st else np.array([], int)
    all_sp = np.concatenate(all_sp) if all_sp else np.array([], int)
    all_tt = np.concatenate(all_tt) if all_tt else np.array([], int)
    all_tp = np.concatenate(all_tp) if all_tp else np.array([], int)

    tol = int(cfg.eval_trans_tol)

    return {
        "loss":           tot_loss  / max(1, n_batches),
        "state_bce":      tot_state / max(1, n_batches),
        "trans_bce":      tot_trans / max(1, n_batches),
        "state_acc":      bin_acc(all_st, all_sp),
        "state_f1":       bin_f1(all_st, all_sp),
        "state_macro_f1": bin_macro_f1(all_st, all_sp),
        "trans_f1":       bin_f1(all_tt, all_tp),
        "trans_tol_f1":   bin_f1(_dilate_np(all_tt, tol), _dilate_np(all_tp, tol)) if all_tt.size and tol > 0 else 0.0,
        "pi1_gt": float(np.mean(all_st)) if all_st.size else 0.0,
        "pi1_pr": float(np.mean(all_sp)) if all_sp.size else 0.0,
        "sw_gt":  float(np.mean(sw_gt_list)) if sw_gt_list else 0.0,
        "sw_pr":  float(np.mean(sw_pr_list)) if sw_pr_list else 0.0,
    }


# -----------------------------
# Save test kinetics CSV
# -----------------------------
def _pack(a: np.ndarray) -> str:
    a = np.asarray(a).astype(int)
    return "[" + ";".join(str(int(x)) for x in a.tolist()) + "]"

@torch.no_grad()
def write_test_kinetics_csv(model, loader, device, out_dir, task_id, state_thr, trans_thr, task_name):
    analysis_dir = os.path.join(out_dir, "analysis_test")
    ensure_dir(analysis_dir)

    rows = []
    for batch in loader:
        tid = batch["task_id"].cpu().numpy().astype(int)
        sel = (tid == task_id)
        if not sel.any():
            continue

        vox = batch["vox"].to(device, dtype=torch.float32)
        kde = batch["kde"].to(device, dtype=torch.float32)
        dtb = batch["dt_bin"].to(device, dtype=torch.float32)

        out = model(vox, kde, dtb)
        key_s = "logits_state_ads" if task_id == 0 else "logits_state_fold"
        key_t = "logits_trans_ads" if task_id == 0 else "logits_trans_fold"

        ps = torch.sigmoid(out[key_s])
        pt = torch.sigmoid(out[key_t])

        ps_bin    = (ps >= state_thr).long().cpu().numpy()
        pt_bin    = (pt >= trans_thr).long().cpu().numpy()
        ps_bin_05 = (ps >= 0.50).long().cpu().numpy()
        pt_bin_05 = (pt >= 0.50).long().cpu().numpy()

        y_state = batch["y_state"].cpu().numpy().astype(int)
        y_trans = batch["y_trans"].cpu().numpy().astype(int)
        mask    = batch["mask"].cpu().numpy().astype(bool)
        traj    = batch["traj"].cpu().numpy().astype(int)
        dt_np   = batch["dt_bin"].cpu().numpy().astype(np.float32)

        for b in range(ps_bin.shape[0]):
            if not sel[b]:
                continue
            m = mask[b]
            rows.append({
                "task": task_name,
                "traj_id": int(traj[b]),
                "dt_bin_s": float(dt_np[b]),
                "gt_state_bins": _pack(y_state[b][m]),
                "pred_state_bins": _pack(ps_bin[b][m]),
                "pred_state_bins_05": _pack(ps_bin_05[b][m]),
                "gt_trans_bins": _pack(y_trans[b][m]),
                "pred_trans_bins": _pack(pt_bin[b][m]),
                "pred_trans_bins_05": _pack(pt_bin_05[b][m]),
            })

    header = [
        "task","traj_id","dt_bin_s",
        "gt_state_bins","pred_state_bins","pred_state_bins_05",
        "gt_trans_bins","pred_trans_bins","pred_trans_bins_05"
    ]
    out_path = os.path.join(analysis_dir, f"test_window_kinetics_{task_name}.csv")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in header) + "\n")
    print(f"[saved] {out_path}  (rows={len(rows)})")
    return out_path

def combine_task_csvs(out_dir, paths):
    analysis_dir = os.path.join(out_dir, "analysis_test")
    out_path = os.path.join(analysis_dir, "test_window_kinetics.csv")
    hw = False
    with open(out_path, "w", encoding="utf-8") as dst:
        for p in paths:
            if not os.path.exists(p):
                continue
            lines = open(p, "r", encoding="utf-8").readlines()
            if not lines:
                continue
            if not hw:
                dst.write(lines[0]); hw = True
            dst.writelines(lines[1:])
    print(f"[saved] {out_path}")
    return out_path


# -----------------------------
# Training loop
# -----------------------------
def train(cfg: TrainCfg):
    ensure_dir(cfg.out_dir)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if cfg.cache_dir is None or str(cfg.cache_dir).strip() == "":
        cfg.cache_dir = default_cache_dir(cfg.parts_dir, cfg.dataset_name)
    ensure_dir(cfg.cache_dir)
    print(f"[cache] {cfg.cache_dir}")

    shards = list_npz_shards(cfg.parts_dir, cfg.dataset_name)
    meta   = load_meta_json(cfg.parts_dir, cfg.dataset_name)
    if meta:
        print(f"[meta] version={meta.get('version','?')} n_traj={meta.get('n_traj','?')} n_windows={meta.get('n_windows_total','?')}")

    all_traj_ids = scan_all_traj_ids(shards, cfg.cache_dir, cfg.dt_bin_fallback)
    if all_traj_ids.size == 0:
        raise RuntimeError("No traj IDs found.")
    train_traj, val_traj, test_traj = make_global_splits(all_traj_ids, cfg.seed)
    print(f"[splits] train={len(train_traj)} val={len(val_traj)} test={len(test_traj)}")

    train_ds = MultiShardKineticsDataset(
        shards, cfg.cache_dir, train_traj,
        bins=cfg.bins, t_bins=cfg.t_bins,
        exclude_nd=cfg.exclude_nd,
        ads_mode=cfg.ads_mode, fold_mode=cfg.fold_mode,
        dt_bin_fallback=cfg.dt_bin_fallback,
    )
    val_ds = MultiShardKineticsDataset(
        shards, cfg.cache_dir, val_traj,
        bins=cfg.bins, t_bins=cfg.t_bins,
        exclude_nd=cfg.exclude_nd,
        ads_mode=cfg.ads_mode, fold_mode=cfg.fold_mode,
        dt_bin_fallback=cfg.dt_bin_fallback,
    )
    test_ds = MultiShardKineticsDataset(
        shards, cfg.cache_dir, test_traj,
        bins=cfg.bins, t_bins=cfg.t_bins,
        exclude_nd=cfg.exclude_nd,
        ads_mode=cfg.ads_mode, fold_mode=cfg.fold_mode,
        dt_bin_fallback=cfg.dt_bin_fallback,
    )
    print(f"[sizes] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = build_loader(train_ds, cfg, train=True)
    val_loader   = build_loader(val_ds, cfg, train=False)
    test_loader  = build_loader(test_ds, cfg, train=False)

    pw = compute_pos_weights(train_ds)

    model = AdsFoldMultiTaskNet(cfg.t_bins).to(device).float()

    dice = DiceLoss()
    trans_focal_ads  = FocalBCEWithLogits(alpha=cfg.trans_alpha, gamma=cfg.trans_gamma,
                                         pos_weight=torch.tensor(pw["ADS"],  device=device))
    trans_focal_fold = FocalBCEWithLogits(alpha=cfg.trans_alpha, gamma=cfg.trans_gamma,
                                         pos_weight=torch.tensor(pw["FOLD"], device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch
    warmup = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    best_path = os.path.join(cfg.out_dir, "best.pt")
    last_path = os.path.join(cfg.out_dir, "last.pt")

    start_epoch = 1
    global_step = 0
    best_score = -1.0
    no_improve = 0
    thr_ads  = {"state": 0.5, "trans": 0.5}
    thr_fold = {"state": 0.5, "trans": 0.5}

    if cfg.resume:
        if not os.path.exists(cfg.resume):
            raise FileNotFoundError(f"--resume not found: {cfg.resume}")
        print(f"[resume] loading {cfg.resume}")
        ck = safe_torch_load(cfg.resume, map_location=device)

        if "model" in ck:
            model.load_state_dict(ck["model"], strict=True)
        else:
            model.load_state_dict(ck, strict=True)

        if "epoch" in ck and ck["epoch"] is not None:
            start_epoch = int(ck["epoch"]) + 1

        best_score = float(ck.get("best_score", best_score))
        no_improve = int(ck.get("no_improve", no_improve))
        thr_ads    = ck.get("thr_ads", thr_ads)
        thr_fold   = ck.get("thr_fold", thr_fold)
        global_step = int(ck.get("global_step", global_step))

        if "opt" in ck and ck["opt"] is not None:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:
                print(f"[resume] WARNING: could not load optimizer state ({e}).")

        if "scaler" in ck and ck["scaler"] is not None and (cfg.amp and device.type == "cuda"):
            try:
                scaler.load_state_dict(ck["scaler"])
            except Exception as e:
                print(f"[resume] WARNING: could not load scaler state ({e}).")

        try:
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=global_step - 1)
        except Exception:
            pass

        print(f"[resume] start_epoch={start_epoch} global_step={global_step} best_score={best_score:.4f}")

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

            # NEW: transition derived from GT state
            y_trans_from_state = trans_from_state_tensor(y_state)
            y_trans_d = dilate_1d_binary(y_trans, cfg.trans_dilate)
            y_tfs_d   = dilate_1d_binary(y_trans_from_state, cfg.trans_dilate)

            task_np  = batch["task_id"].cpu().numpy().astype(int)
            sel_ads  = torch.tensor((task_np == 0).astype(np.float32), device=device).unsqueeze(1)
            sel_fold = torch.tensor((task_np == 1).astype(np.float32), device=device).unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
                out = model(vox, kde, dtb)

                def task_loss(ls, lt, sel_f, trans_fn):
                    m = mask * sel_f
                    # state loss
                    lsb = (F.binary_cross_entropy_with_logits(ls, y_state, reduction="none") * m).sum() / (m.sum() + 1e-6)
                    # trans loss to provided y_trans
                    lt_main = trans_fn(lt, y_trans_d, m)
                    # NEW: consistency loss (same head, but target is derived from GT state)
                    lt_cons = (F.binary_cross_entropy_with_logits(lt, y_tfs_d, reduction="none") * m).sum() / (m.sum() + 1e-6)
                    return (
                        cfg.w_state * (lsb + cfg.w_dice * dice(ls, y_state, m))
                        + cfg.w_trans * (lt_main + cfg.w_dice * dice(lt, y_trans_d, m))
                        + cfg.w_consistency * lt_cons
                    )

                loss = task_loss(out["logits_state_ads"],  out["logits_trans_ads"],  sel_ads,  trans_focal_ads) + \
                       task_loss(out["logits_state_fold"], out["logits_trans_fold"], sel_fold, trans_focal_fold)

            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()

            global_step += 1
            run_loss += float(loss.item())
            n_batches += 1

        train_loss = run_loss / max(1, n_batches)

        thr_ads["state"],  thr_ads["trans"]  = sweep_thresholds(model, val_loader, device, cfg, 0)
        thr_fold["state"], thr_fold["trans"] = sweep_thresholds(model, val_loader, device, cfg, 1)

        val_ads  = eval_task(model, val_loader, device, cfg, 0, thr_ads["state"],  thr_ads["trans"])
        val_fold = eval_task(model, val_loader, device, cfg, 1, thr_fold["state"], thr_fold["trans"])

        score = 0.5 * (
            val_ads["state_macro_f1"]  + 0.8 * val_ads["trans_tol_f1"]  - 0.02 * val_ads["loss"] +
            val_fold["state_macro_f1"] + 0.8 * val_fold["trans_tol_f1"] - 0.02 * val_fold["loss"]
        )

        print(
            f"\nEpoch {epoch:03d}/{cfg.epochs} | lr={opt.param_groups[0]['lr']:.2e} | loss={train_loss:.4f} | score={score:.3f}\n"
            f"  ADS : acc={val_ads['state_acc']:.3f} macroF1={val_ads['state_macro_f1']:.3f} "
            f"transTolF1={val_ads['trans_tol_f1']:.3f} pi1 GT/Pr={val_ads['pi1_gt']:.3f}/{val_ads['pi1_pr']:.3f} "
            f"sw GT/Pr={val_ads['sw_gt']:.2f}/{val_ads['sw_pr']:.2f} (thrS={thr_ads['state']:.2f} thrT={thr_ads['trans']:.2f})\n"
            f"  FOLD: acc={val_fold['state_acc']:.3f} macroF1={val_fold['state_macro_f1']:.3f} "
            f"transTolF1={val_fold['trans_tol_f1']:.3f} pi1 GT/Pr={val_fold['pi1_gt']:.3f}/{val_fold['pi1_pr']:.3f} "
            f"sw GT/Pr={val_fold['sw_gt']:.2f}/{val_fold['sw_pr']:.2f} (thrS={thr_fold['state']:.2f} thrT={thr_fold['trans']:.2f})"
        )

        torch.save({
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if (cfg.amp and device.type == "cuda") else None,
            "epoch": epoch,
            "global_step": global_step,
            "cfg": cfg.__dict__,
            "best_score": best_score,
            "no_improve": no_improve,
            "thr_ads": thr_ads,
            "thr_fold": thr_fold,
        }, last_path)

        if score > best_score + 1e-4:
            best_score = score
            no_improve = 0
            torch.save({
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict() if (cfg.amp and device.type == "cuda") else None,
                "epoch": epoch,
                "global_step": global_step,
                "cfg": cfg.__dict__,
                "best_score": best_score,
                "no_improve": no_improve,
                "thr_ads": thr_ads,
                "thr_fold": thr_fold,
            }, best_path)
            print(f"  ✓ New best score: {best_score:.4f}")

            with open(os.path.join(cfg.out_dir, "calibration.json"), "w") as f:
                json.dump({
                    "bins": cfg.bins,
                    "t_bins": cfg.t_bins,
                    "checkpoint": "best.pt",
                    "ads_mode": cfg.ads_mode,
                    "fold_mode": cfg.fold_mode,
                    "thresholds": {
                        "ads":  {"state_thr": thr_ads["state"],  "trans_thr": thr_ads["trans"]},
                        "fold": {"state_thr": thr_fold["state"], "trans_thr": thr_fold["trans"]},
                    },
                    "eval_trans_tol": cfg.eval_trans_tol,
                    "parts_dir": cfg.parts_dir,
                    "thr_grid": {"min": cfg.thr_min, "max": cfg.thr_max, "steps": cfg.thr_steps},
                }, f, indent=2)
        else:
            no_improve += 1
            print(f"  No improvement {no_improve}/{cfg.patience}")
            if no_improve >= cfg.patience:
                print(f"\n[EARLY STOPPING] epoch {epoch}")
                break

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE — TEST evaluation")
    print("=" * 70)

    if os.path.exists(best_path):
        ck = safe_torch_load(best_path, map_location=device)
        model.load_state_dict(ck["model"], strict=True)

    ads_s = thr_ads["state"]; ads_t = thr_ads["trans"]
    fold_s = thr_fold["state"]; fold_t = thr_fold["trans"]
    calib_path = os.path.join(cfg.out_dir, "calibration.json")
    if os.path.exists(calib_path):
        try:
            calib = json.load(open(calib_path, "r"))
            ads_s  = float(calib["thresholds"]["ads"]["state_thr"])
            ads_t  = float(calib["thresholds"]["ads"]["trans_thr"])
            fold_s = float(calib["thresholds"]["fold"]["state_thr"])
            fold_t = float(calib["thresholds"]["fold"]["trans_thr"])
        except Exception:
            pass

    test_ads  = eval_task(model, test_loader, device, cfg, 0, ads_s,  ads_t)
    test_fold = eval_task(model, test_loader, device, cfg, 1, fold_s, fold_t)

    print(f"\n[BEST VAL SCORE] {best_score:.4f}")
    print("[TEST ADS ]", json.dumps(test_ads,  indent=2))
    print("[TEST FOLD]", json.dumps(test_fold, indent=2))

    if cfg.save_analysis:
        p_ads  = write_test_kinetics_csv(model, test_loader, device, cfg.out_dir, 0, ads_s,  ads_t,  "ADS")
        p_fold = write_test_kinetics_csv(model, test_loader, device, cfg.out_dir, 1, fold_s, fold_t, "FOLD")
        combine_task_csvs(cfg.out_dir, [p_ads, p_fold])

    print(f"\n[DONE]\n  best.pt  : {best_path}\n  last.pt  : {last_path}\n  cache    : {cfg.cache_dir}\n" + "=" * 70)


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_dir", required=True)
    ap.add_argument("--out_dir",   required=True)
    ap.add_argument("--dataset_name", default="TRAINSET_3D_COMBINED")
    ap.add_argument("--bins", type=int, default=16)
    ap.add_argument("--t_bins", type=int, default=32)
    ap.add_argument("--dt_bin_fallback", type=float, default=0.001)
    ap.add_argument("--cache_dir", default=None)

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch",  type=int, default=32)
    ap.add_argument("--lr",     type=float, default=1e-5)
    ap.add_argument("--wd",     type=float, default=5e-4)
    ap.add_argument("--seed",   type=int, default=1)
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--exclude_nd", action="store_true")
    ap.add_argument("--ads_mode", type=int, default=1)
    ap.add_argument("--fold_mode", type=int, default=2)

    ap.add_argument("--w_state", type=float, default=1.0)
    ap.add_argument("--w_trans", type=float, default=4.0)
    ap.add_argument("--w_dice",  type=float, default=0.5)
    ap.add_argument("--w_consistency", type=float, default=1.0)

    ap.add_argument("--trans_dilate", type=int, default=1)
    ap.add_argument("--trans_alpha", type=float, default=0.25)
    ap.add_argument("--trans_gamma", type=float, default=2.0)

    ap.add_argument("--event_oversample", type=float, default=0.70)
    ap.add_argument("--no_task_balance", action="store_true")

    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--eval_trans_tol", type=int, default=1)
    ap.add_argument("--save_analysis", action="store_true")
    ap.add_argument("--grad_clip", type=float, default=1.0)

    ap.add_argument("--thr_min", type=float, default=0.05)
    ap.add_argument("--thr_max", type=float, default=0.95)
    ap.add_argument("--thr_steps", type=int, default=19)

    ap.add_argument("--resume", default=None)

    a = ap.parse_args()

    return TrainCfg(
        parts_dir=a.parts_dir,
        out_dir=a.out_dir,
        dataset_name=a.dataset_name,
        bins=a.bins,
        t_bins=a.t_bins,
        dt_bin_fallback=a.dt_bin_fallback,
        cache_dir=a.cache_dir,

        epochs=a.epochs,
        batch=a.batch,
        lr=a.lr,
        wd=a.wd,
        seed=a.seed,
        amp=a.amp,

        exclude_nd=bool(a.exclude_nd),
        ads_mode=a.ads_mode,
        fold_mode=a.fold_mode,

        w_state=a.w_state,
        w_trans=a.w_trans,
        w_dice=a.w_dice,
        w_consistency=a.w_consistency,

        trans_dilate=a.trans_dilate,
        trans_alpha=a.trans_alpha,
        trans_gamma=a.trans_gamma,

        event_oversample=a.event_oversample,
        task_balance=(not a.no_task_balance),

        patience=a.patience,
        eval_trans_tol=a.eval_trans_tol,
        save_analysis=a.save_analysis,
        grad_clip=a.grad_clip,

        thr_min=a.thr_min,
        thr_max=a.thr_max,
        thr_steps=a.thr_steps,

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