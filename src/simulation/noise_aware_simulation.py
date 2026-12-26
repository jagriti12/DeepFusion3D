# Simulation_chickenbone_GENERALIST_npz.py
# -------------------------------------------------------------------------
# GENERALIST CHICKENBONE simulator — spans CLEAN -> HEAVY noise.
#
# Based on Simulation_chickenbone_noise_bias_npz_v3_SAVEKEYS.py, with the
# noise distribution extended to include truly clean trajectories so a single
# model can be trained across the full noise spectrum.
#
# Changes from the noise-only simulator:
#   1. --clean_frac : fraction of trajectories with NO noise (sigma=0, blur=0)
#   2. --blur_frac_min default lowered from 0.6 -> 0.0
#   3. --sigma_strat : optional low/med/high banding of localization error
#   4. clean_frac recorded in meta JSON
#
# Everything else (architecture-facing outputs, NPZ keys, CSV columns) is
# IDENTICAL to the noise-only simulator, so the existing training script can
# consume this dataset with no changes.
# -------------------------------------------------------------------------

from __future__ import annotations
import os, csv, json, argparse
from typing import Dict, Any, List, Tuple
import numpy as np

try:
    from scipy.ndimage import gaussian_filter
    _HAVE_SCIPY = True
except Exception:
    gaussian_filter = None
    _HAVE_SCIPY = False


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    low = float(low); high = float(high)
    if low <= 0 or high <= 0 or high <= low:
        raise ValueError("log_uniform needs 0 < low < high.")
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))

def trans_from_state_frames(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.int8)
    t = np.zeros_like(s, dtype=np.int8)
    if s.size > 1:
        t[1:] = (s[1:] != s[:-1]).astype(np.int8)
    return t

def dwell_segments(s: np.ndarray) -> List[Tuple[int,int]]:
    s = np.asarray(s, dtype=np.int8)
    if s.size == 0:
        return []
    out = []
    cur = int(s[0]); run = 1
    for i in range(1, s.size):
        if int(s[i]) == cur:
            run += 1
        else:
            out.append((cur, run))
            cur = int(s[i]); run = 1
    out.append((cur, run))
    return out

def kinetics_from_state(s: np.ndarray, dt_s: float) -> Dict[str, float]:
    s = np.asarray(s, dtype=np.int8)
    dt_s = float(dt_s)
    segs = dwell_segments(s)
    d0 = [L for val, L in segs if val == 0]
    d1 = [L for val, L in segs if val == 1]
    n01 = int(np.sum((s[:-1] == 0) & (s[1:] == 1))) if s.size > 1 else 0
    n10 = int(np.sum((s[:-1] == 1) & (s[1:] == 0))) if s.size > 1 else 0
    T0_s = float(np.sum(s == 0) * dt_s)
    T1_s = float(np.sum(s == 1) * dt_s)
    k01_mle = float(n01 / T0_s) if T0_s > 0 else 0.0
    k10_mle = float(n10 / T1_s) if T1_s > 0 else 0.0
    md0 = float(np.mean(d0) * dt_s) if d0 else float("nan")
    md1 = float(np.mean(d1) * dt_s) if d1 else float("nan")
    return {
        "n01": float(n01), "n10": float(n10),
        "T0_s": float(T0_s), "T1_s": float(T1_s),
        "k01_mle": float(k01_mle), "k10_mle": float(k10_mle),
        "mean_dwell0_s": float(md0), "mean_dwell1_s": float(md1),
    }

def estimate_Deff_from_xyz(xyz_um: np.ndarray, dt_s: float) -> float:
    xyz = np.asarray(xyz_um, dtype=np.float64)
    if xyz.shape[0] < 2 or dt_s <= 0:
        return float("nan")
    dr = xyz[1:] - xyz[:-1]
    msd1 = float(np.mean(np.sum(dr * dr, axis=1)))
    return float(msd1 / (6.0 * float(dt_s)))


# -----------------------------
# CTMC (2-state sampled at dt)
# -----------------------------
def simulate_two_state_ctmc_exact(n_frames: int, dt_s: float, k01: float, k10: float,
                                  rng: np.random.Generator, start_state=None) -> np.ndarray:
    if n_frames < 2:
        raise ValueError("n_frames must be >=2")
    dt_s = float(dt_s)
    k01 = float(max(k01, 0.0))
    k10 = float(max(k10, 0.0))
    ks = float(k01 + k10)

    if start_state is None:
        p1 = float(k01 / ks) if ks > 0 else 0.0
        start_state = 1 if rng.random() < p1 else 0

    s = np.empty((n_frames,), dtype=np.int8)
    s[0] = int(start_state)

    if ks <= 0:
        s[:] = s[0]
        return s

    q = 1.0 - np.exp(-ks * dt_s)
    p01 = (k01 / ks) * q
    p10 = (k10 / ks) * q

    for i in range(1, n_frames):
        if s[i - 1] == 0:
            s[i] = 1 if (rng.random() < p01) else 0
        else:
            s[i] = 0 if (rng.random() < p10) else 1
    return s


# -----------------------------
# Brownian + motion blur (substeps)
# -----------------------------
def simulate_brownian_with_blur(n_frames: int, dt_s: float, D_series: np.ndarray,
                                rng: np.random.Generator, blur_frac: float = 1.0,
                                substeps: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Blur model: simulate substeps; observed frame is average over last blur_frac
    of exposure within each frame. blur_frac=0 -> no blur (single endpoint).
    """
    dt_s = float(dt_s)
    substeps = int(max(1, substeps))
    blur_frac = float(np.clip(blur_frac, 0.0, 1.0))
    dt_sub = dt_s / substeps
    n_exp = max(1, int(round(blur_frac * substeps))) if blur_frac > 0 else 1

    P = np.zeros((n_frames * substeps + 1, 3), dtype=np.float64)
    for k in range(1, n_frames * substeps + 1):
        frame = (k - 1) // substeps
        D = float(D_series[frame])
        sig = np.sqrt(2.0 * max(D, 0.0) * dt_sub)
        P[k] = P[k - 1] + rng.normal(0.0, sig, size=3)

    xyz_true = np.zeros((n_frames, 3), dtype=np.float64)
    xyz_blur = np.zeros((n_frames, 3), dtype=np.float64)
    for i in range(n_frames):
        end_sub = (i + 1) * substeps
        xyz_true[i] = P[end_sub]
        xyz_blur[i] = P[end_sub - n_exp : end_sub + 1].mean(axis=0)

    return xyz_true.astype(np.float32), xyz_blur.astype(np.float32)


# -----------------------------
# Representation helpers
# -----------------------------
def _clip01(a): return np.clip(a, 0.0, 1.0)

def _hist2d_from_xy(xy, bins, box_half_extent=1.0):
    bins = int(bins); L = float(box_half_extent)
    x = xy[:, 0].astype(np.float64); y = xy[:, 1].astype(np.float64)
    H, _, _ = np.histogram2d(x, y, bins=bins, range=[[-L, L], [-L, L]])
    return H.astype(np.float32)

def _time_bin_indices(win, t_bins):
    win = int(win); t_bins = int(t_bins)
    idx = np.floor(np.arange(win) * (t_bins / win)).astype(np.int32)
    return np.clip(idx, 0, t_bins - 1)

def normalize_xyz_window_for_repr(xyz_um, box_half_extent=1.0, pad_frac=0.05):
    xyz = np.asarray(xyz_um, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be (T,3).")
    x = xyz - xyz.mean(axis=0, keepdims=True)
    m = float(np.max(np.abs(x)))
    if not np.isfinite(m) or m < 1e-12:
        return np.zeros_like(x, dtype=np.float32), 0.0
    L = float(box_half_extent)
    scale = (L * (1.0 - float(pad_frac))) / m
    x = x * scale
    return x.astype(np.float32), float(m)

def xyz_to_voxel_timebins_from_xyz_n(xyz_n, bins, t_bins, box_half_extent=1.0, normalize="sum"):
    bins = int(bins); t_bins = int(t_bins)
    xyz_n = np.asarray(xyz_n, dtype=np.float32)
    win = int(xyz_n.shape[0]); L = float(box_half_extent)
    u = _clip01((xyz_n + L) / (2.0 * L))
    sidx = np.clip(np.floor(u * bins).astype(np.int32), 0, bins - 1)
    tidx = _time_bin_indices(win, t_bins)
    out = np.zeros((t_bins, bins, bins, bins), dtype=np.float32)
    for i in range(win):
        out[int(tidx[i]), int(sidx[i, 0]), int(sidx[i, 1]), int(sidx[i, 2])] += 1.0
    if normalize == "sum":
        s = float(out.sum()); out = out / s if s > 0 else out
    elif normalize == "max":
        m = float(out.max()); out = out / m if m > 0 else out
    return out

def xyz_to_kde_heatmaps_timebins_from_xyz_n(
    xyz_n, bins, t_bins, box_half_extent=1.0, kde_sigma_bins=1.0, normalize="sum"
):
    bins = int(bins); t_bins = int(t_bins)
    xyz_n = np.asarray(xyz_n, dtype=np.float32)
    win = int(xyz_n.shape[0])
    tidx = _time_bin_indices(win, t_bins)

    H_xy = np.zeros((t_bins, bins, bins), dtype=np.float32)
    H_xz = np.zeros((t_bins, bins, bins), dtype=np.float32)
    H_yz = np.zeros((t_bins, bins, bins), dtype=np.float32)

    for tb in range(t_bins):
        mask = (tidx == tb)
        if not np.any(mask):
            continue
        pts = xyz_n[mask]
        H_xy[tb] = _hist2d_from_xy(pts[:, [0, 1]], bins=bins, box_half_extent=box_half_extent)
        H_xz[tb] = _hist2d_from_xy(pts[:, [0, 2]], bins=bins, box_half_extent=box_half_extent)
        H_yz[tb] = _hist2d_from_xy(pts[:, [1, 2]], bins=bins, box_half_extent=box_half_extent)

    if _HAVE_SCIPY and kde_sigma_bins and float(kde_sigma_bins) > 0:
        sig = float(kde_sigma_bins)
        for tb in range(t_bins):
            H_xy[tb] = gaussian_filter(H_xy[tb], sigma=sig).astype(np.float32)
            H_xz[tb] = gaussian_filter(H_xz[tb], sigma=sig).astype(np.float32)
            H_yz[tb] = gaussian_filter(H_yz[tb], sigma=sig).astype(np.float32)

    def _norm(H):
        if normalize == "sum":
            s = float(H.sum()); return (H / s) if s > 0 else H
        if normalize == "max":
            m = float(H.max()); return (H / m) if m > 0 else H
        return H

    return _norm(H_xy), _norm(H_xz), _norm(H_yz)


# -----------------------------
# Sharding
# -----------------------------
def flush_npz(out_dir: str, name: str, part_id: int, buf: Dict[str, List[Any]]) -> int:
    n = len(buf["traj"])
    if n == 0:
        return part_id
    arrays = {}
    for k, v in buf.items():
        if isinstance(v[0], np.ndarray):
            arrays[k] = np.stack(v, axis=0)
        else:
            arrays[k] = np.asarray(v)
    out_path = os.path.join(out_dir, f"{name}_arrays_part{part_id:03d}.npz")
    np.savez_compressed(out_path, **arrays)
    print(f"[saved] {out_path} ({n} windows)")
    for k in buf:
        buf[k].clear()
    return part_id + 1


def sample_noise(rng, a):
    """
    GENERALIST noise sampling: spans clean -> heavy noise.
    Returns (sigma_um, blur_frac, is_clean).
    """
    if rng.random() < float(a.clean_frac):
        return 0.0, 0.0, True

    # localization error
    if str(a.sigma_mode) == "fixed":
        sigma = float(a.sigma_fixed_um)
    elif a.sigma_strat:
        # stratified low / med / high bands (equal weight)
        band = rng.integers(0, 3)
        if band == 0:
            sigma = log_uniform(rng, float(a.sigma_min_um), 0.005)   # 1-5 nm
        elif band == 1:
            sigma = log_uniform(rng, 0.005, 0.020)                   # 5-20 nm
        else:
            sigma = log_uniform(rng, 0.020, float(a.sigma_max_um))   # 20-50 nm
    else:
        sigma = log_uniform(rng, float(a.sigma_min_um), float(a.sigma_max_um))

    blur_frac = float(rng.uniform(float(a.blur_frac_min), float(a.blur_frac_max)))
    return float(sigma), float(blur_frac), False


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="CHICKENBONE_GENERALIST")
    ap.add_argument("--seed", type=int, default=1)

    ap.add_argument("--n_traj", type=int, default=4000)
    ap.add_argument("--frames_min", type=int, default=1024)
    ap.add_argument("--frames_max", type=int, default=2048)

    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--repr_t_bins", type=int, default=32)

    ap.add_argument("--log10_ksum_dtbin_low", type=float, default=-3.0)
    ap.add_argument("--log10_ksum_dtbin_high", type=float, default=1.2)

    ap.add_argument("--cb_D0_case1", type=float, default=8.0)
    ap.add_argument("--cb_D1_case1", type=float, default=0.5)
    ap.add_argument("--cb_D0_case2", type=float, default=8.0)
    ap.add_argument("--cb_D1_case2", type=float, default=2.0)

    # ---- noise controls (GENERALIST) ----
    ap.add_argument("--clean_frac", type=float, default=0.20,
                    help="Fraction of trajectories with NO noise (sigma=0, blur=0). "
                         "Set 0.0 to reproduce the original noise-only behavior.")
    ap.add_argument("--sigma_mode", choices=["loguniform", "fixed"], default="loguniform")
    ap.add_argument("--sigma_strat", action="store_true",
                    help="Stratify localization error into low/med/high bands (equal weight).")
    ap.add_argument("--sigma_min_um", type=float, default=0.001)
    ap.add_argument("--sigma_max_um", type=float, default=0.050)
    ap.add_argument("--sigma_fixed_um", type=float, default=0.010)

    ap.add_argument("--blur_frac_min", type=float, default=0.0)   # was 0.6
    ap.add_argument("--blur_frac_max", type=float, default=1.0)
    ap.add_argument("--blur_substeps", type=int, default=20)

    ap.add_argument("--repr_bins", type=int, default=32)
    ap.add_argument("--box_half_extent", type=float, default=1.0)
    ap.add_argument("--repr_pad_frac", type=float, default=0.05)
    ap.add_argument("--kde_sigma_bins", type=float, default=1.0)
    ap.add_argument("--repr_normalize", choices=["sum", "max", "none"], default="sum")

    ap.add_argument("--shard_max_windows", type=int, default=8000)
    ap.add_argument("--store_dtype", choices=["float16", "float32"], default="float16")

    a = ap.parse_args()
    ensure_dir(a.out_dir)
    rng = np.random.default_rng(int(a.seed))

    dtype_map = {"float16": np.float16, "float32": np.float32}
    store_dtype = dtype_map[str(a.store_dtype)]

    dt_s = float(a.dt)
    win = int(a.win)
    stride = int(a.stride)
    t_bins = int(a.repr_t_bins)
    dt_bin_s = float(win * dt_s / t_bins)

    def window_starts(T: int, win: int, stride: int) -> List[int]:
        if T < win:
            return []
        return list(range(0, T - win + 1, stride))

    csv_path = os.path.join(a.out_dir, f"{a.name}_window_summary.csv")
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.DictWriter(csv_f, fieldnames=[
        "traj_id", "start_win", "mode_id",
        "dt_s", "dt_bin_s",
        "log10_ksum_dtbin", "ksum_s_inv", "ksum_dtbin", "k01_s_inv", "k10_s_inv",
        "D0_um2_s", "D1_um2_s", "pi1",
        "sigma_loc_um", "blur_frac", "is_clean",
        "Deff_obs_um2_s", "Deff_obs_corr_um2_s",
        "n01", "n10", "T0_s", "T1_s", "k01_mle", "k10_mle", "mean_dwell0_s", "mean_dwell1_s",
    ])
    csv_w.writeheader()

    buf: Dict[str, List[Any]] = {
        "vox": [], "kde_xy": [], "kde_xz": [], "kde_yz": [],
        "xyz_true": [], "xyz_coord": [], "xyz_scale_um": [],
        "state_frame": [], "trans_frame": [], "state_bins": [], "trans_bins": [],
        "traj": [], "start": [], "mode": [], "dt_bin": [],
        "traj_id": [], "start_win": [],
        "sigma_loc_um": [], "blur_frac": [], "is_clean": [],
        "ksum_s_inv": [], "ksum_dtbin": [], "k01_s_inv": [], "k10_s_inv": [],
        "D0_um2_s": [], "D1_um2_s": [], "pi1": [],
        "Deff_obs_um2_s": [], "Deff_obs_corr_um2_s": [],
    }

    part_id = 0
    total_windows = 0
    n_clean_traj = 0

    for traj_id in range(int(a.n_traj)):
        mode_id = 1 if (traj_id % 2 == 0) else 2  # 1=ADS, 2=FOLD

        if mode_id == 1:
            D0 = float(a.cb_D0_case1); D1 = float(a.cb_D1_case1)
        else:
            D0 = float(a.cb_D0_case2); D1 = float(a.cb_D1_case2)

        logx = float(rng.uniform(float(a.log10_ksum_dtbin_low), float(a.log10_ksum_dtbin_high)))
        ksum_dtbin = float(10.0 ** logx)
        ksum = float(ksum_dtbin / dt_bin_s)
        k01 = 0.5 * ksum
        k10 = 0.5 * ksum

        # ---- GENERALIST noise sampling ----
        sigma, blur_frac, is_clean = sample_noise(rng, a)
        if is_clean:
            n_clean_traj += 1

        T = int(rng.integers(int(a.frames_min), int(a.frames_max) + 1))

        state = simulate_two_state_ctmc_exact(T, dt_s, k01, k10, rng, start_state=None)
        trans = trans_from_state_frames(state)
        D_series = np.where(state == 0, D0, D1).astype(np.float64)

        xyz_true_full, xyz_blur_full = simulate_brownian_with_blur(
            T, dt_s, D_series, rng, blur_frac=blur_frac, substeps=int(a.blur_substeps)
        )
        if sigma > 0:
            xyz_obs_full = xyz_blur_full + rng.normal(0.0, sigma, size=xyz_blur_full.shape).astype(np.float32)
        else:
            xyz_obs_full = xyz_blur_full  # clean: observed == blur-free truth

        for start in window_starts(T, win, stride):
            end = start + win
            xyz_true = xyz_true_full[start:end]
            xyz_obs  = xyz_obs_full[start:end]
            s_win    = state[start:end]
            t_win    = trans[start:end]

            tidx = _time_bin_indices(win, t_bins)
            state_bins = np.zeros((t_bins,), dtype=np.int8)
            trans_bins = np.zeros((t_bins,), dtype=np.int8)
            for tb in range(t_bins):
                m = (tidx == tb)
                if np.any(m):
                    state_bins[tb] = int(np.bincount(s_win[m]).argmax())
                    trans_bins[tb] = int(np.any(t_win[m]))
                else:
                    state_bins[tb] = state_bins[tb - 1] if tb > 0 else int(s_win[0])
                    trans_bins[tb] = 0

            xyz_n, xyz_scale_um = normalize_xyz_window_for_repr(
                xyz_obs, box_half_extent=float(a.box_half_extent), pad_frac=float(a.repr_pad_frac)
            )
            vox = xyz_to_voxel_timebins_from_xyz_n(
                xyz_n, bins=int(a.repr_bins), t_bins=t_bins,
                box_half_extent=float(a.box_half_extent), normalize=str(a.repr_normalize)
            )
            kde_xy, kde_xz, kde_yz = xyz_to_kde_heatmaps_timebins_from_xyz_n(
                xyz_n, bins=int(a.repr_bins), t_bins=t_bins,
                box_half_extent=float(a.box_half_extent), kde_sigma_bins=float(a.kde_sigma_bins),
                normalize=str(a.repr_normalize)
            )

            Deff_obs = estimate_Deff_from_xyz(xyz_obs, dt_s)
            Deff_corr = float(max(((Deff_obs * 6.0 * dt_s) - (6.0 * sigma * sigma)) / (6.0 * dt_s), 0.0))
            pi1 = float(np.mean(state_bins.astype(np.float32)))
            kin = kinetics_from_state(s_win, dt_s)

            buf["vox"].append(vox.astype(store_dtype, copy=False))
            buf["kde_xy"].append(kde_xy.astype(store_dtype, copy=False))
            buf["kde_xz"].append(kde_xz.astype(store_dtype, copy=False))
            buf["kde_yz"].append(kde_yz.astype(store_dtype, copy=False))

            buf["xyz_true"].append(xyz_true.astype(store_dtype, copy=False))
            buf["xyz_coord"].append(xyz_obs.astype(store_dtype, copy=False))
            buf["xyz_scale_um"].append(float(xyz_scale_um))

            buf["state_frame"].append(s_win.astype(np.int8, copy=False))
            buf["trans_frame"].append(t_win.astype(np.int8, copy=False))
            buf["state_bins"].append(state_bins.astype(np.int8, copy=False))
            buf["trans_bins"].append(trans_bins.astype(np.int8, copy=False))

            buf["traj"].append(int(traj_id))
            buf["start"].append(int(start))
            buf["mode"].append(int(mode_id))
            buf["dt_bin"].append(float(dt_bin_s))
            buf["traj_id"].append(int(traj_id))
            buf["start_win"].append(int(start))

            buf["sigma_loc_um"].append(float(sigma))
            buf["blur_frac"].append(float(blur_frac))
            buf["is_clean"].append(int(is_clean))

            buf["ksum_s_inv"].append(float(ksum))
            buf["ksum_dtbin"].append(float(ksum_dtbin))
            buf["k01_s_inv"].append(float(k01))
            buf["k10_s_inv"].append(float(k10))

            buf["D0_um2_s"].append(float(D0))
            buf["D1_um2_s"].append(float(D1))
            buf["pi1"].append(float(pi1))

            buf["Deff_obs_um2_s"].append(float(Deff_obs))
            buf["Deff_obs_corr_um2_s"].append(float(Deff_corr))

            csv_w.writerow({
                "traj_id": int(traj_id), "start_win": int(start), "mode_id": int(mode_id),
                "dt_s": float(dt_s), "dt_bin_s": float(dt_bin_s),
                "log10_ksum_dtbin": float(logx), "ksum_s_inv": float(ksum),
                "ksum_dtbin": float(ksum_dtbin), "k01_s_inv": float(k01), "k10_s_inv": float(k10),
                "D0_um2_s": float(D0), "D1_um2_s": float(D1), "pi1": float(pi1),
                "sigma_loc_um": float(sigma), "blur_frac": float(blur_frac), "is_clean": int(is_clean),
                "Deff_obs_um2_s": float(Deff_obs), "Deff_obs_corr_um2_s": float(Deff_corr),
                "n01": float(kin["n01"]), "n10": float(kin["n10"]),
                "T0_s": float(kin["T0_s"]), "T1_s": float(kin["T1_s"]),
                "k01_mle": float(kin["k01_mle"]), "k10_mle": float(kin["k10_mle"]),
                "mean_dwell0_s": float(kin["mean_dwell0_s"]), "mean_dwell1_s": float(kin["mean_dwell1_s"]),
            })

            total_windows += 1
            if len(buf["traj"]) >= int(a.shard_max_windows):
                part_id = flush_npz(a.out_dir, a.name, part_id, buf)

        if (traj_id + 1) % 200 == 0:
            print(f"[sim] traj {traj_id+1}/{a.n_traj} | windows={total_windows} | clean_traj={n_clean_traj}")

    part_id = flush_npz(a.out_dir, a.name, part_id, buf)
    csv_f.close()

    meta = {
        "dt_s": dt_s, "win": win, "repr_t_bins": t_bins, "dt_bin_s": dt_bin_s,
        "log10_ksum_dtbin_range": [float(a.log10_ksum_dtbin_low), float(a.log10_ksum_dtbin_high)],
        "clean_frac": float(a.clean_frac),
        "n_clean_traj": int(n_clean_traj),
        "noise_sigma_um": {
            "mode": str(a.sigma_mode), "stratified": bool(a.sigma_strat),
            "min": float(a.sigma_min_um), "max": float(a.sigma_max_um),
            "fixed": float(a.sigma_fixed_um),
        },
        "blur_frac_range": [float(a.blur_frac_min), float(a.blur_frac_max)],
        "blur_substeps": int(a.blur_substeps),
        "case1_D": [float(a.cb_D0_case1), float(a.cb_D1_case1)],
        "case2_D": [float(a.cb_D0_case2), float(a.cb_D1_case2)],
        "repr_bins": int(a.repr_bins), "box_half_extent": float(a.box_half_extent),
        "repr_pad_frac": float(a.repr_pad_frac), "kde_sigma_bins": float(a.kde_sigma_bins),
        "repr_normalize": str(a.repr_normalize),
        "n_traj": int(a.n_traj), "frames_min": int(a.frames_min), "frames_max": int(a.frames_max),
        "stride": int(a.stride), "shard_max_windows": int(a.shard_max_windows),
        "store_dtype": str(a.store_dtype), "total_windows": int(total_windows),
        "note": "GENERALIST dataset: spans clean (sigma=0, blur=0) -> heavy noise. "
                "NPZ includes traj_id/start_win aliases and per-window is_clean flag.",
    }
    meta_path = os.path.join(a.out_dir, f"{a.name}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("[saved]", csv_path)
    print("[saved]", meta_path)
    print(f"[done] total windows: {total_windows} | clean trajectories: {n_clean_traj}/{a.n_traj} "
          f"({100.0*n_clean_traj/max(a.n_traj,1):.1f}%)")


if __name__ == "__main__":
    main()