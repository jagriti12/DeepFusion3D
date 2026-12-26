# Simulation_voxel_kde_v4_6_3_clean_kinetics_FINAL.py
# v4.6.3 - per-trajectory dt sampling for temporal generalization
#
# Key fix in this version:
# - The binned "bias-corrected MLE" is now the proper 2-state CTMC inversion:
#     psum = p01_obs + p10_obs = 1 - exp(-(k01+k10)*dt_bin)
#     ksum = -ln(1-psum)/dt_bin
#     k01 = ksum * p01_obs/psum ,  k10 = ksum * p10_obs/psum
#   This replaces the incorrect 1-way Poisson inversion done per direction.
# - Binned naive k01/k10 now use the correct "outgoing" time denominators:
#     k01_naive = n01 / (N0_out * dt_bin),  k10_naive = n10 / (N1_out * dt_bin)
# - expected_bias_frac now correctly depends on ksum*dt_bin (same for both directions).

from __future__ import annotations

import os
import json
import csv
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np

try:
    from scipy.ndimage import gaussian_filter
    _HAVE_SCIPY = True
except Exception:
    gaussian_filter = None
    _HAVE_SCIPY = False


# -----------------------------
# Utils
# -----------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    if low <= 0 or high <= 0 or high <= low:
        raise ValueError("log_uniform needs 0 < low < high.")
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))

def int_log_uniform(rng: np.random.Generator, low: int, high: int) -> int:
    if low < 1 or high < low:
        raise ValueError("int_log_uniform needs 1 <= low <= high.")
    if low == high:
        return int(low)
    x = np.exp(rng.uniform(np.log(low), np.log(high)))
    return int(np.clip(np.round(x), low, high))

def parse_csv_ints(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def count_switches(state_01: np.ndarray) -> int:
    x = np.asarray(state_01, dtype=np.int8)
    if x.size < 2:
        return 0
    return int(np.sum(x[1:] != x[:-1]))

def switch_intensity_lambda(k01: float, k10: float) -> float:
    """Stationary switch intensity (events/s) for 2-state CTMC.
    lambda = pi0*k01 + pi1*k10 = 2*k01*k10 / (k01+k10)
    """
    k01 = float(max(k01, 0.0))
    k10 = float(max(k10, 0.0))
    ks = k01 + k10
    if ks <= 0:
        return 0.0
    return float((2.0 * k01 * k10) / ks)

def persistence_timescale_from_rates(k01: float, k10: float) -> float:
    k01 = float(max(k01, 0.0))
    k10 = float(max(k10, 0.0))
    s = k01 + k10
    return float(1.0 / s) if s > 0 else float("inf")


# -----------------------------
# NEW: Binned CTMC-consistent inversion (fix)
# -----------------------------

def k_corrected_from_binned_state_ctmc(
    state_bins: np.ndarray,
    dt_bin: float,
) -> Tuple[float, float, float]:
    """
    Proper 2-state CTMC inversion from binned observations.

    Let:
      p01_obs = P(bin t is 0 and bin t+1 is 1 | bin t is 0)
      p10_obs = P(bin t is 1 and bin t+1 is 0 | bin t is 1)

    For a continuous-time 2-state CTMC sampled every dt_bin:
      p01 = (k01/(k01+k10)) * (1 - exp(-(k01+k10)*dt_bin))
      p10 = (k10/(k01+k10)) * (1 - exp(-(k01+k10)*dt_bin))

    Define:
      psum = p01 + p10 = 1 - exp(-(k01+k10)*dt_bin)
      ksum = k01 + k10 = -ln(1-psum)/dt_bin
      k01 = ksum * p01/psum
      k10 = ksum * p10/psum

    Returns:
      (k01_corr, k10_corr, ksum_corr)
      Returns (nan, nan, nan) if insufficient data.

    Notes:
      - Requires that both source states appear at least once in s[:-1].
      - Uses outgoing counts (s[:-1]) as the correct opportunity counts.
    """
    s = np.asarray(state_bins, dtype=np.int8)
    dt_bin = float(dt_bin)
    if s.size < 2 or dt_bin <= 0:
        return float("nan"), float("nan"), float("nan")

    in0 = (s[:-1] == 0)
    in1 = (s[:-1] == 1)
    N0 = int(np.sum(in0))
    N1 = int(np.sum(in1))
    if N0 == 0 or N1 == 0:
        return float("nan"), float("nan"), float("nan")

    n01 = int(np.sum(in0 & (s[1:] == 1)))
    n10 = int(np.sum(in1 & (s[1:] == 0)))

    p01 = float(n01) / float(N0)
    p10 = float(n10) / float(N1)

    psum = p01 + p10
    psum = float(np.clip(psum, 0.0, 1.0 - 1e-9))
    if psum <= 0.0:
        return 0.0, 0.0, 0.0

    ksum = -np.log(1.0 - psum) / dt_bin

    # split ksum into directions using p01:p10
    # if psum > 0, safe
    k01 = ksum * (p01 / psum)
    k10 = ksum * (p10 / psum)
    return float(k01), float(k10), float(ksum)

def bias_fraction(k_naive: float, k_corrected: float) -> float:
    """
    Fractional underestimation: (k_naive - k_corrected) / k_corrected.
    Negative means naive < corrected (underestimate, expected).
    Returns nan if k_corrected is zero or nan.
    """
    if not np.isfinite(k_corrected) or k_corrected <= 0:
        return float("nan")
    return float((k_naive - k_corrected) / k_corrected)

def compute_kinetics_binned_corrected(
    state_bins: np.ndarray,
    dt_bin: float,
) -> Dict[str, float]:
    """
    Compute binned naive and CTMC-corrected estimates from binned state sequence.

    Returns:
      k01_naive, k10_naive
      k01_corrected, k10_corrected
      bias_frac_01, bias_frac_10
      expected_bias_frac  (theory): (1-exp(-x))/x - 1 with x = (k01+k10)*dt_bin
    """
    s = np.asarray(state_bins, dtype=np.int8)
    dt_bin = float(dt_bin)

    if s.size < 2 or dt_bin <= 0:
        return {
            "k01_naive": float("nan"),
            "k10_naive": float("nan"),
            "k01_corrected": float("nan"),
            "k10_corrected": float("nan"),
            "bias_frac_01": float("nan"),
            "bias_frac_10": float("nan"),
            "expected_bias_frac": float("nan"),
        }

    # outgoing opportunity counts (correct for discrete steps)
    in0 = (s[:-1] == 0)
    in1 = (s[:-1] == 1)
    N0 = int(np.sum(in0))
    N1 = int(np.sum(in1))

    n01 = int(np.sum(in0 & (s[1:] == 1))) if s.size > 1 else 0
    n10 = int(np.sum(in1 & (s[1:] == 0))) if s.size > 1 else 0

    # naive binned MLE per direction uses outgoing time in that state
    T0_out = float(N0) * dt_bin
    T1_out = float(N1) * dt_bin
    k01_naive = float(n01 / T0_out) if T0_out > 0 else float("nan")
    k10_naive = float(n10 / T1_out) if T1_out > 0 else float("nan")

    # CTMC-corrected inversion (uses both directions)
    k01_corr, k10_corr, ksum_corr = k_corrected_from_binned_state_ctmc(s, dt_bin)

    bf01 = bias_fraction(k01_naive, k01_corr)
    bf10 = bias_fraction(k10_naive, k10_corr)

    # theory: for either direction,
    #   k_dir_naive / k_dir_true = (1 - exp(-ksum*dt_bin)) / (ksum*dt_bin)
    # so bias_frac = (1-exp(-x))/x - 1, x = ksum*dt_bin
    if np.isfinite(ksum_corr) and ksum_corr > 0:
        x = float(ksum_corr * dt_bin)
        expected_bias = float((1.0 - np.exp(-x)) / x - 1.0)
    else:
        expected_bias = float("nan")

    return {
        "k01_naive": k01_naive,
        "k10_naive": k10_naive,
        "k01_corrected": float(k01_corr),
        "k10_corrected": float(k10_corr),
        "bias_frac_01": bf01,
        "bias_frac_10": bf10,
        "expected_bias_frac": expected_bias,
    }


# -----------------------------
# CSV parsing
# -----------------------------

def load_csv_rows(csv_path: str):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = line.split(",")
            if len(vals) != len(header):
                continue
            rows.append({h: v for h, v in zip(header, vals)})
    return rows


# -----------------------------
# Rate sampling helpers (unchanged from v4.6.1)
# -----------------------------

def resample_rates_for_window(
    rng, k_low, k_high, win, dt, min_expected_switches, max_tries=300
):
    T_win = float(win) * float(dt)
    target = float(min_expected_switches)
    if T_win <= 0:
        raise ValueError("win*dt must be > 0")
    if target <= 0:
        return log_uniform(rng, k_low, k_high), log_uniform(rng, k_low, k_high)
    last = (k_low, k_low)
    for _ in range(int(max_tries)):
        k01 = log_uniform(rng, k_low, k_high)
        k10 = log_uniform(rng, k_low, k_high)
        last = (k01, k10)
        lam = switch_intensity_lambda(k01, k10)
        if lam * T_win >= target:
            return float(k01), float(k10)
    return float(last[0]), float(last[1])

def resample_rates_stratified(
    rng, k_low, k_high, win, dt, min_expected_switches,
    regime="random", max_tries=300,
    lam_slow_max=5.0, lam_med_max=15.0, lam_fast_max=50.0,
):
    T_win = float(win) * float(dt)
    target = float(min_expected_switches)
    if regime == "random":
        return resample_rates_for_window(rng, k_low, k_high, win, dt, min_expected_switches, max_tries)
    if regime == "slow":
        lam_low, lam_high = 0.0, float(lam_slow_max)
    elif regime == "medium":
        lam_low, lam_high = float(lam_slow_max), float(lam_med_max)
    elif regime == "fast":
        lam_low, lam_high = float(lam_med_max), float(lam_fast_max)
    else:
        raise ValueError(f"Unknown regime: {regime}")
    last = (k_low, k_low)
    for _ in range(int(max_tries)):
        k01 = log_uniform(rng, k_low, k_high)
        k10 = log_uniform(rng, k_low, k_high)
        last = (k01, k10)
        lam = switch_intensity_lambda(k01, k10)
        if not (lam_low <= lam <= lam_high):
            continue
        if lam * T_win >= target:
            return float(k01), float(k10)
    return float(last[0]), float(last[1])


# -----------------------------
# Representation helpers (unchanged)
# -----------------------------

def _clip01(a):
    return np.clip(a, 0.0, 1.0)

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
        out[int(tidx[i]), int(sidx[i,0]), int(sidx[i,1]), int(sidx[i,2])] += 1.0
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
        if not np.any(mask): continue
        pts = xyz_n[mask]
        H_xy[tb] = _hist2d_from_xy(pts[:, [0,1]], bins=bins, box_half_extent=box_half_extent)
        H_xz[tb] = _hist2d_from_xy(pts[:, [0,2]], bins=bins, box_half_extent=box_half_extent)
        H_yz[tb] = _hist2d_from_xy(pts[:, [1,2]], bins=bins, box_half_extent=box_half_extent)
    if _HAVE_SCIPY and kde_sigma_bins and float(kde_sigma_bins) > 0:
        sig = float(kde_sigma_bins)
        for tb in range(t_bins):
            H_xy[tb] = gaussian_filter(H_xy[tb], sigma=sig).astype(np.float32)
            H_xz[tb] = gaussian_filter(H_xz[tb], sigma=sig).astype(np.float32)
            H_yz[tb] = gaussian_filter(H_yz[tb], sigma=sig).astype(np.float32)
    def _norm(H):
        if normalize == "sum":
            s = float(H.sum()); return (H/s) if s > 0 else H
        if normalize == "max":
            m = float(H.max()); return (H/m) if m > 0 else H
        return H
    return _norm(H_xy), _norm(H_xz), _norm(H_yz)


# -----------------------------
# Physics: Stokes-Einstein (unchanged)
# -----------------------------

_KB = 1.380649e-23

def stokes_einstein_D_um2_s(T_K, eta_Pa_s, Rh_nm):
    Rh_m = float(Rh_nm) * 1e-9
    D_m2_s = (_KB * float(T_K)) / (6.0 * np.pi * float(eta_Pa_s) * max(Rh_m, 1e-15))
    return float(D_m2_s * 1e12)


# -----------------------------
# CTMC simulation (unchanged)
# -----------------------------

def simulate_two_state_ctmc_exact(n_frames, dt, k01, k10, rng, start_state=None):
    if n_frames < 2: raise ValueError("n_frames must be >= 2.")
    if dt <= 0: raise ValueError("dt must be > 0.")
    ks = float(k01 + k10)
    if start_state is None:
        p1 = float(k01 / ks) if ks > 0 else 0.0
        start_state = 1 if rng.random() < p1 else 0
    s = np.empty(n_frames, dtype=np.int8)
    s[0] = int(start_state)
    if ks <= 0:
        s[:] = s[0]; return s
    q = 1.0 - np.exp(-ks * dt)
    p01 = (k01 / ks) * q
    p10 = (k10 / ks) * q
    for i in range(1, n_frames):
        if s[i-1] == 0:
            s[i] = 1 if (rng.random() < p01) else 0
        else:
            s[i] = 0 if (rng.random() < p10) else 1
    return s

def labels_from_state(state):
    state = state.astype(np.int8, copy=False)
    trans = np.zeros_like(state, dtype=np.int8)
    events = []
    for i in range(1, len(state)):
        if state[i] != state[i-1]:
            trans[i] = 1
            events.append((int(i), int(state[i-1]), int(state[i])))
    return trans, events

def dwell_segments(state):
    s = state.astype(np.int8, copy=False)
    if len(s) == 0: return []
    out = []; cur = int(s[0]); run = 1
    for i in range(1, len(s)):
        if int(s[i]) == cur:
            run += 1
        else:
            out.append((cur, run)); cur = int(s[i]); run = 1
    out.append((cur, run))
    return out

def compute_kinetics_from_state(state, dt):
    s = state.astype(np.int8, copy=False)
    segs = dwell_segments(s)
    d0 = [L for val,L in segs if val==0]
    d1 = [L for val,L in segs if val==1]
    n01 = int(np.sum((s[1:]==1)&(s[:-1]==0))) if len(s)>1 else 0
    n10 = int(np.sum((s[1:]==0)&(s[:-1]==1))) if len(s)>1 else 0
    T0_s = float(np.sum(s==0)*dt); T1_s = float(np.sum(s==1)*dt)
    k01_mle = float(n01/T0_s) if T0_s>0 else 0.0
    k10_mle = float(n10/T1_s) if T1_s>0 else 0.0
    mean_dwell0_s = float(np.mean(d0)*dt) if d0 else float(T0_s)
    mean_dwell1_s = float(np.mean(d1)*dt) if d1 else float(T1_s)
    return {
        "uncensored": False,
        "dwell0_frames": d0, "dwell1_frames": d1,
        "dwell0_s": [float(x*dt) for x in d0],
        "dwell1_s": [float(x*dt) for x in d1],
        "n01": n01, "n10": n10, "T0_s": T0_s, "T1_s": T1_s,
        "k01_mle": k01_mle, "k10_mle": k10_mle,
        "mean_dwell0_s": mean_dwell0_s, "mean_dwell1_s": mean_dwell1_s,
        "frac1": float(np.sum(s==1)/max(len(s),1)),
    }

def compute_kinetics_uncensored_from_state(state, dt):
    s = state.astype(np.int8, copy=False)
    segs = dwell_segments(s)
    if len(segs) <= 2:
        full = compute_kinetics_from_state(s, dt)
        full.update({"uncensored": True, "dwell0_frames": [], "dwell1_frames": [],
                     "dwell0_s": [], "dwell1_s": [],
                     "mean_dwell0_s": float("nan"), "mean_dwell1_s": float("nan")})
        return full
    mid = segs[1:-1]
    d0 = [L for val,L in mid if val==0]
    d1 = [L for val,L in mid if val==1]
    n01 = int(np.sum((s[1:]==1)&(s[:-1]==0))) if len(s)>1 else 0
    n10 = int(np.sum((s[1:]==0)&(s[:-1]==1))) if len(s)>1 else 0
    T0_s = float(np.sum(s==0)*dt); T1_s = float(np.sum(s==1)*dt)
    k01_mle = float(n01/T0_s) if T0_s>0 else 0.0
    k10_mle = float(n10/T1_s) if T1_s>0 else 0.0
    mean_dwell0_s = float(np.mean(d0)*dt) if d0 else float("nan")
    mean_dwell1_s = float(np.mean(d1)*dt) if d1 else float("nan")
    return {
        "uncensored": True,
        "dwell0_frames": d0, "dwell1_frames": d1,
        "dwell0_s": [float(x*dt) for x in d0],
        "dwell1_s": [float(x*dt) for x in d1],
        "n01": n01, "n10": n10, "T0_s": T0_s, "T1_s": T1_s,
        "k01_mle": k01_mle, "k10_mle": k10_mle,
        "mean_dwell0_s": mean_dwell0_s, "mean_dwell1_s": mean_dwell1_s,
        "frac1": float(np.mean(s)),
    }


# -----------------------------
# Motion models (unchanged)
# -----------------------------

def brownian_step(x_prev, D, dt, rng):
    return x_prev + rng.normal(0.0, np.sqrt(2.0*max(D,0.0)*dt), size=x_prev.shape)

def ou_exact_step(x_prev, center, kappa, D, dt, rng):
    x_prev = x_prev.astype(np.float64, copy=False)
    center = center.astype(np.float64, copy=False)
    if kappa <= 0 or D <= 0:
        return brownian_step(x_prev, max(D, 0.0), dt, rng)
    a = np.exp(-kappa * dt)
    var = max((D / kappa) * (1.0 - a*a), 0.0)
    return center + (x_prev - center)*a + rng.normal(0.0, np.sqrt(var), size=x_prev.shape)

def simulate_ND_xyzt(n_frames, dt, D, rng):
    xyz = np.zeros((n_frames, 3), dtype=np.float64)
    for i in range(1, n_frames):
        xyz[i] = brownian_step(xyz[i-1], D, dt, rng)
    t = (np.arange(n_frames, dtype=np.float64)*dt)[:,None]
    return np.concatenate([xyz, t], axis=1).astype(np.float32)

def _resample_state_with_constraints(
    n_frames, dt, k01, k10, rng,
    min_run_frames=1, min_trans=1, require_both_directions=False, max_resample=120
):
    min_run_frames = max(int(min_run_frames), 1)
    min_trans = max(int(min_trans), 0)
    for _ in range(max_resample):
        s = simulate_two_state_ctmc_exact(n_frames, dt, k01, k10, rng=rng)
        if count_switches(s) < min_trans: continue
        if any(L < min_run_frames for _,L in dwell_segments(s)): continue
        if require_both_directions:
            if not (np.any((s[1:]==1)&(s[:-1]==0)) and np.any((s[1:]==0)&(s[:-1]==1))): continue
        return s
    return simulate_two_state_ctmc_exact(n_frames, dt, k01, k10, rng=rng)

def simulate_case1_adsorption_xyzt(
    n_frames, dt, D_free, conf_sigma_um, tau_conf_frames, k_ads, k_des, rng,
    min_bound_dwell_frames=0, case1_min_trans=1, case1_min_run_frames=2
):
    conf_sigma_um = max(float(conf_sigma_um), 1e-9)
    tau_conf_s = float(max(int(tau_conf_frames), 1) * dt)
    kappa = 1.0 / max(tau_conf_s, 1e-12)
    D_bound = float(kappa * (conf_sigma_um**2))
    state = None
    for _ in range(200):
        s = _resample_state_with_constraints(
            n_frames, dt, k_ads, k_des, rng,
            min_run_frames=max(case1_min_run_frames,1),
            min_trans=max(case1_min_trans,0),
            require_both_directions=True, max_resample=1)
        if min_bound_dwell_frames <= 0:
            state = s; break
        if max((run for val,run in dwell_segments(s) if val==1), default=0) >= int(min_bound_dwell_frames):
            state = s; break
    if state is None:
        state = _resample_state_with_constraints(
            n_frames, dt, k_ads, k_des, rng,
            min_run_frames=max(case1_min_run_frames,1),
            min_trans=max(case1_min_trans,0), require_both_directions=False)
    xyz = np.zeros((n_frames, 3), dtype=np.float64)
    center = xyz[0].copy()
    for i in range(1, n_frames):
        if state[i]==1 and state[i-1]==0: center = xyz[i-1].copy()
        xyz[i] = ou_exact_step(xyz[i-1], center, kappa, D_bound, dt, rng) if state[i]==1 \
                 else brownian_step(xyz[i-1], D_free, dt, rng)
    t = (np.arange(n_frames, dtype=np.float64)*dt)[:,None]
    xyzt = np.concatenate([xyz, t], axis=1).astype(np.float32)
    gt = {
        "conf_sigma_um": float(conf_sigma_um), "tau_conf_frames": int(tau_conf_frames),
        "tau_conf_s": float(tau_conf_s), "kappa_s_inv": float(kappa),
        "D_bound_um2_s": float(D_bound), "k_ads_s_inv": float(k_ads), "k_des_s_inv": float(k_des),
        "lambda_switch_Hz": float(switch_intensity_lambda(k_ads, k_des)),
        "persistence_true_s": persistence_timescale_from_rates(k_ads, k_des),
    }
    return xyzt, state.astype(np.int8, copy=False), gt

def simulate_case2_fold_unfold_xyzt(
    n_frames, dt, D_unfold, fold_speedup, k_unfold_to_fold, k_fold_to_unfold, rng,
    min_trans=2, min_run_frames=3, fold_speedup_max=12.0
):
    fold_speedup = float(np.clip(max(fold_speedup, 1.05),
                                  1.05, float(fold_speedup_max) if fold_speedup_max else 1e9))
    D_fold = float(D_unfold / fold_speedup)
    state = _resample_state_with_constraints(
        n_frames, dt, k_unfold_to_fold, k_fold_to_unfold, rng,
        min_run_frames=max(int(min_run_frames),1),
        min_trans=max(int(min_trans),0), require_both_directions=True)
    xyz = np.zeros((n_frames, 3), dtype=np.float64)
    for i in range(1, n_frames):
        D = D_fold if state[i]==1 else D_unfold
        xyz[i] = brownian_step(xyz[i-1], D, dt, rng)
    t = (np.arange(n_frames, dtype=np.float64)*dt)[:,None]
    xyzt = np.concatenate([xyz, t], axis=1).astype(np.float32)
    gt = {
        "D_unfold_um2_s": float(D_unfold), "D_fold_um2_s": float(D_fold),
        "fold_speedup": float(fold_speedup),
        "k_uf_s_inv": float(k_unfold_to_fold), "k_fu_s_inv": float(k_fold_to_unfold),
        "lambda_switch_Hz": float(switch_intensity_lambda(k_unfold_to_fold, k_fold_to_unfold)),
        "persistence_true_s": persistence_timescale_from_rates(k_unfold_to_fold, k_fold_to_unfold),
    }
    return xyzt, state.astype(np.int8, copy=False), gt


# -----------------------------
# Priors (unchanged)
# -----------------------------

@dataclass
class Priors:
    Rh_nm_low: float; Rh_nm_high: float
    eta_rel_low: float; eta_rel_high: float
    T_K: float; eta_water_Pa_s: float
    conf_sigma_um_low: float; conf_sigma_um_high: float
    tau_conf_frames_low: int; tau_conf_frames_high: int
    k_ads_low: float; k_ads_high: float
    k_des_low: float; k_des_high: float
    fold_compaction_low: float; fold_compaction_high: float
    k_uf_low: float; k_uf_high: float
    k_fu_low: float; k_fu_high: float

def priors_kexu_v3():
    return Priors(
        Rh_nm_low=0.6, Rh_nm_high=20.0,
        eta_rel_low=1.0, eta_rel_high=12.0,
        T_K=295.0, eta_water_Pa_s=1.0e-3,
        conf_sigma_um_low=0.03, conf_sigma_um_high=0.25,
        tau_conf_frames_low=5, tau_conf_frames_high=80,
        k_ads_low=1.0, k_ads_high=30.0, k_des_low=1.0, k_des_high=30.0,
        fold_compaction_low=0.08, fold_compaction_high=0.33,
        k_uf_low=1.0, k_uf_high=25.0, k_fu_low=1.0, k_fu_high=25.0,
    )

def sample_SE_params_conditioned_on_D(rng, pr, D_min, D_max, max_tries=200):
    last = None
    for _ in range(max_tries):
        Rh_nm = log_uniform(rng, pr.Rh_nm_low, pr.Rh_nm_high)
        eta_rel = log_uniform(rng, pr.eta_rel_low, pr.eta_rel_high)
        eta = pr.eta_water_Pa_s * eta_rel
        D = stokes_einstein_D_um2_s(pr.T_K, eta, Rh_nm)
        last = (Rh_nm, eta_rel, eta, D)
        if D_min <= D <= D_max:
            return float(Rh_nm), float(eta_rel), float(eta), float(D)
    Rh_nm, eta_rel, eta, D = last
    return float(Rh_nm), float(eta_rel), float(eta), float(np.clip(D, D_min, D_max))


# -----------------------------
# Windowing + filters (unchanged)
# -----------------------------

def windowize_starts(T, win, stride):
    T=int(T); win=int(win); stride=int(stride)
    if T < win: return np.array([], dtype=np.int32)
    return np.arange(0, T-win+1, stride, dtype=np.int32)

def has_interior_switch(state_win, win, t_bins, margin_bins=3):
    state_win = np.asarray(state_win, dtype=np.int8)
    if state_win.size < 2: return False
    sw = np.where(state_win[1:] != state_win[:-1])[0] + 1
    if sw.size == 0: return False
    tidx = _time_bin_indices(int(win), int(t_bins))
    b = tidx[sw]
    lo = int(margin_bins); hi = int(t_bins-1-margin_bins)
    if hi < lo: lo=1; hi=int(t_bins-2)
    return bool(np.any((b>=lo)&(b<=hi)))


# -----------------------------
# Config (unchanged)
# -----------------------------

@dataclass
class RunCfg:
    out_dir: str
    name: str = "TRAINSET_3D_COMBINED"
    dt: float = 0.0005
    dt_min: float = 0.0001
    dt_max: float = 0.002
    n_traj: int = 4000
    frames_min: int = 512
    frames_max: int = 4096
    strategy: str = "random"
    seed: int = 1
    frac_ND: float = 0.34
    frac_case1: float = 0.33
    frac_case2: float = 0.33
    win: int = 512
    stride: int = 32
    pad_mode: str = "skip"
    D_min: float = 0.005
    D_max: float = 20.0
    D_resample_tries: int = 200
    min_bound_dwell_frames: int = 20
    case1_min_trans: int = 1
    case1_min_run_frames: int = 3
    case2_min_trans: int = 1
    case2_min_run_frames: int = 5
    fold_speedup_max: float = 12.0
    repr_bins: List[int] = None
    box_half_extent: float = 1.0
    repr_pad_frac: float = 0.05
    kde_sigma_bins: float = 1.0
    repr_normalize: str = "sum"
    repr_t_bins: int = 32
    min_expected_switches_case1: float = 6.0
    min_expected_switches_case2: float = 6.0
    max_rate_resample: int = 300
    min_switches_per_window_case1: int = 2
    min_switches_per_window_case2: int = 2
    require_interior_switch: bool = True
    interior_margin_bins: int = 3
    use_stratified_rates: bool = True
    rate_regime_fractions: Dict[str, float] = None
    shard_max_windows: int = 8000
    repr_store_dtype: str = "float16"
    max_shard_gb: float = 1.0
    save_window_kinetics_csv: bool = True


# -----------------------------
# Streaming shard writer (unchanged)
# -----------------------------

class ShardWriter:
    def __init__(self, cfg, bins):
        self.cfg = cfg; self.bins = int(bins)
        self.t_bins = int(cfg.repr_t_bins); self.win = int(cfg.win)
        dtype_map = {"float16": np.float16, "float32": np.float32}
        self.store_dtype = dtype_map[cfg.repr_store_dtype]
        bpf = np.dtype(self.store_dtype).itemsize
        bpw = (self.t_bins*self.bins**3 + 3*self.t_bins*self.bins**2 + self.win*3)*bpf + 4 + self.win*2 + self.t_bins*2 + 9
        max_bytes = float(cfg.max_shard_gb) * (1024.0**3)
        safe_cap = max(1, int(max_bytes // max(1, bpw)))
        self.max_windows = int(min(cfg.shard_max_windows, safe_cap))
        self.part_id = 0
        self.reset_buffers()
        print(f"[shard] bytes/window~{bpw/1e6:.2f}MB | max_windows/shard={self.max_windows}")

    def reset_buffers(self):
        self.vox_buf=[]; self.kxy_buf=[]; self.kxz_buf=[]; self.kyz_buf=[]
        self.xyz_buf=[]; self.scale_buf=[]
        self.state_frame_buf=[]; self.trans_frame_buf=[]
        self.state_bins_buf=[]; self.trans_bins_buf=[]
        self.traj_buf=[]; self.start_buf=[]; self.mode_buf=[]
        self.dt_bin_buf=[]

    def add_window(self, vox, kde_xy, kde_xz, kde_yz, xyz_coord, xyz_scale_um,
                   state_frame, trans_frame, state_bins, trans_bins, traj_id, start, mode_id,
                   dt_bin=0.008):
        self.vox_buf.append(vox.astype(self.store_dtype, copy=False))
        self.kxy_buf.append(kde_xy.astype(self.store_dtype, copy=False))
        self.kxz_buf.append(kde_xz.astype(self.store_dtype, copy=False))
        self.kyz_buf.append(kde_yz.astype(self.store_dtype, copy=False))
        self.xyz_buf.append(xyz_coord.astype(self.store_dtype, copy=False))
        self.scale_buf.append(float(xyz_scale_um))
        self.state_frame_buf.append(state_frame.astype(np.int8, copy=False))
        self.trans_frame_buf.append(trans_frame.astype(np.int8, copy=False))
        self.state_bins_buf.append(state_bins.astype(np.int8, copy=False))
        self.trans_bins_buf.append(trans_bins.astype(np.int8, copy=False))
        self.traj_buf.append(int(traj_id)); self.start_buf.append(int(start))
        self.mode_buf.append(int(mode_id))
        self.dt_bin_buf.append(float(dt_bin))

    def should_flush(self): return len(self.traj_buf) >= self.max_windows

    def flush(self, out_dir, name):
        n = len(self.traj_buf)
        if n == 0: return 0
        shard_dict = {
            "vox": np.stack(self.vox_buf, axis=0),
            "kde_xy": np.stack(self.kxy_buf, axis=0),
            "kde_xz": np.stack(self.kxz_buf, axis=0),
            "kde_yz": np.stack(self.kyz_buf, axis=0),
            "xyz_coord": np.stack(self.xyz_buf, axis=0),
            "xyz_scale_um": np.asarray(self.scale_buf, dtype=np.float32),
            "state_frame": np.stack(self.state_frame_buf, axis=0),
            "trans_frame": np.stack(self.trans_frame_buf, axis=0),
            "state_bins": np.stack(self.state_bins_buf, axis=0),
            "trans_bins": np.stack(self.trans_bins_buf, axis=0),
            "traj": np.asarray(self.traj_buf, dtype=np.int32),
            "start": np.asarray(self.start_buf, dtype=np.int32),
            "mode": np.asarray(self.mode_buf, dtype=np.int8),
            "dt_bin": np.asarray(self.dt_bin_buf, dtype=np.float32),
        }
        fname = os.path.join(out_dir, f"{name}_arrays_part{self.part_id:03d}.npz")
        np.savez_compressed(fname, **shard_dict)
        print(f"[saved] {fname} ({n} windows)")
        self.part_id += 1; self.reset_buffers()
        return n


# -----------------------------
# Build and Save
# -----------------------------

def build_and_save(cfg: RunCfg) -> None:
    ensure_dir(cfg.out_dir)
    if cfg.strategy != "random":
        raise ValueError("This script supports strategy=random only.")

    rng = np.random.default_rng(cfg.seed)
    pr = priors_kexu_v3()

    probs = np.array([cfg.frac_ND, cfg.frac_case1, cfg.frac_case2], dtype=float)
    if not np.isclose(probs.sum(), 1.0):
        raise ValueError("fractions must sum to 1.0")
    modes = rng.choice(["ND", "CASE1", "CASE2"], size=cfg.n_traj, p=probs)

    if cfg.use_stratified_rates and cfg.rate_regime_fractions:
        regime_names = list(cfg.rate_regime_fractions.keys())
        regime_probs = np.array([cfg.rate_regime_fractions[r] for r in regime_names], dtype=float)
        regime_probs /= regime_probs.sum()
        regimes = np.array(["random"]*cfg.n_traj, dtype=object)
        for i in range(cfg.n_traj):
            if modes[i] in ["CASE1","CASE2"]:
                regimes[i] = rng.choice(regime_names, p=regime_probs)
    else:
        regimes = np.array(["random"]*cfg.n_traj, dtype=object)

    bins_list = cfg.repr_bins if cfg.repr_bins else [16]
    bins = int(bins_list[0])
    writer = ShardWriter(cfg, bins=bins)
    params_all = []; events_all = []

    kin_csv_path = os.path.join(cfg.out_dir, f"{cfg.name}_window_kinetics.csv")
    kin_csv = None; kin_writer = None
    if cfg.save_window_kinetics_csv:
        kin_csv = open(kin_csv_path, "w", newline="")
        kin_writer = csv.DictWriter(kin_csv, fieldnames=[
            "traj_id", "start", "mode_id",
            "dt_s", "dt_bin_s",
            "n01", "n10", "T0_s", "T1_s",
            "k01_mle", "k10_mle", "frac1",
            "mean_dwell0_s", "mean_dwell1_s", "uncensored",
            "mean_dwell0_s_unc", "mean_dwell1_s_unc",
            "k01_binned_naive", "k10_binned_naive",
            "k01_corrected", "k10_corrected",
            "bias_frac_01", "bias_frac_10",
            "expected_bias_frac",
            "expected_switches_win", "lambda_switch_Hz",
        ])
        kin_writer.writeheader()

    n_windows_total = 0
    regime_counts: Dict[str, int] = {}

    print("\n[STEP] Generating trajectories (streaming)...")
    print(f"[dt] sampling log-uniformly from [{cfg.dt_min}, {cfg.dt_max}] s per trajectory")
    for i in range(cfg.n_traj):
        mode = str(modes[i]); regime = str(regimes[i])
        T = int(np.clip(rng.integers(cfg.frames_min, cfg.frames_max+1), 2, None))

        # per-trajectory dt
        if cfg.dt_min < cfg.dt_max:
            dt_traj = float(log_uniform(rng, cfg.dt_min, cfg.dt_max))
        else:
            dt_traj = float(cfg.dt)

        T_win_s = float(cfg.win * dt_traj)
        dt_bin_traj = float(cfg.win * dt_traj / cfg.repr_t_bins)

        Rh_nm, eta_rel, eta, D_free = sample_SE_params_conditioned_on_D(
            rng, pr, D_min=cfg.D_min, D_max=cfg.D_max, max_tries=cfg.D_resample_tries)

        if mode == "ND":
            xyzt = simulate_ND_xyzt(T, dt_traj, D_free, rng)
            state = np.zeros((T,), dtype=np.int8)
            trans, events = labels_from_state(state)
            mode_id = 0; lam = 0.0; expected_switches_win = 0.0
            params = {"mode": "ND", "rate_regime": "N/A", "dt": float(dt_traj),
                      "n_frames": int(T), "T_win_s": float(T_win_s),
                      "expected_switches_win": 0.0, "lambda_switch_Hz": 0.0,
                      "T_K": float(pr.T_K), "eta_Pa_s": float(eta), "eta_rel": float(eta_rel),
                      "Rh_nm": float(Rh_nm), "D_um2_s": float(D_free),
                      "persistence_true_s": float("inf")}

        elif mode == "CASE1":
            conf_sigma_um = log_uniform(rng, pr.conf_sigma_um_low, pr.conf_sigma_um_high)
            tau_conf_frames = int_log_uniform(rng, pr.tau_conf_frames_low, pr.tau_conf_frames_high)
            if cfg.use_stratified_rates and regime != "random":
                k_ads, k_des = resample_rates_stratified(rng, pr.k_ads_low, pr.k_ads_high,
                    win=cfg.win, dt=dt_traj, min_expected_switches=cfg.min_expected_switches_case1,
                    regime=regime, max_tries=cfg.max_rate_resample)
            else:
                k_ads, k_des = resample_rates_for_window(rng, pr.k_ads_low, pr.k_ads_high,
                    win=cfg.win, dt=dt_traj, min_expected_switches=cfg.min_expected_switches_case1,
                    max_tries=cfg.max_rate_resample)
            xyzt, state, gt = simulate_case1_adsorption_xyzt(
                T, dt_traj, D_free=D_free, conf_sigma_um=conf_sigma_um,
                tau_conf_frames=tau_conf_frames, k_ads=k_ads, k_des=k_des, rng=rng,
                min_bound_dwell_frames=cfg.min_bound_dwell_frames,
                case1_min_trans=cfg.case1_min_trans, case1_min_run_frames=cfg.case1_min_run_frames)
            trans, events = labels_from_state(state); mode_id = 1
            lam = float(gt["lambda_switch_Hz"]); expected_switches_win = float(lam * T_win_s)
            params = {"mode": "CASE1", "rate_regime": regime, "dt": float(dt_traj),
                      "n_frames": int(T), "T_win_s": float(T_win_s),
                      "expected_switches_win": float(expected_switches_win),
                      "lambda_switch_Hz": float(lam), "T_K": float(pr.T_K),
                      "eta_Pa_s": float(eta), "eta_rel": float(eta_rel),
                      "Rh_nm": float(Rh_nm), "D_free_um2_s": float(D_free), **gt}
            regime_counts[regime] = regime_counts.get(regime, 0) + 1

        else:  # CASE2
            comp = log_uniform(rng, pr.fold_compaction_low, pr.fold_compaction_high)
            fold_speedup = float(1.0 / max(comp, 1e-12))
            if cfg.use_stratified_rates and regime != "random":
                k_uf, k_fu = resample_rates_stratified(rng, pr.k_uf_low, pr.k_uf_high,
                    win=cfg.win, dt=dt_traj, min_expected_switches=cfg.min_expected_switches_case2,
                    regime=regime, max_tries=cfg.max_rate_resample)
            else:
                k_uf, k_fu = resample_rates_for_window(rng, pr.k_uf_low, pr.k_uf_high,
                    win=cfg.win, dt=dt_traj, min_expected_switches=cfg.min_expected_switches_case2,
                    max_tries=cfg.max_rate_resample)
            xyzt, state, gt = simulate_case2_fold_unfold_xyzt(
                T, dt_traj, D_unfold=D_free, fold_speedup=fold_speedup,
                k_unfold_to_fold=k_uf, k_fold_to_unfold=k_fu, rng=rng,
                min_trans=cfg.case2_min_trans, min_run_frames=cfg.case2_min_run_frames,
                fold_speedup_max=cfg.fold_speedup_max)
            trans, events = labels_from_state(state); mode_id = 2
            lam = float(gt["lambda_switch_Hz"]); expected_switches_win = float(lam * T_win_s)
            Rh_fold_nm = float(Rh_nm / max(comp, 1e-12))
            params = {"mode": "CASE2", "rate_regime": regime, "dt": float(dt_traj),
                      "n_frames": int(T), "T_win_s": float(T_win_s),
                      "expected_switches_win": float(expected_switches_win),
                      "lambda_switch_Hz": float(lam), "T_K": float(pr.T_K),
                      "eta_Pa_s": float(eta), "eta_rel": float(eta_rel),
                      "Rh_unfold_nm": float(Rh_nm), "Rh_fold_nm": float(Rh_fold_nm),
                      "fold_compaction": float(comp), **gt}
            regime_counts[regime] = regime_counts.get(regime, 0) + 1

        params_all.append(params); events_all.append(events)

        # --- windowing ---
        for start in windowize_starts(T, cfg.win, cfg.stride):
            end = start + cfg.win
            if end > T:
                if cfg.pad_mode == "skip": continue
                needed = end - T
                if cfg.pad_mode == "repeat":
                    xyzt_win = np.concatenate([xyzt[start:T], np.repeat(xyzt[-1:], needed, axis=0)])
                    state_win = np.concatenate([state[start:T], np.repeat(state[-1:], needed)])
                    trans_win = np.concatenate([trans[start:T], np.zeros(needed, dtype=np.int8)])
                elif cfg.pad_mode == "zero":
                    xyzt_win = np.concatenate([xyzt[start:T], np.zeros((needed,4), dtype=np.float32)])
                    state_win = np.concatenate([state[start:T], np.zeros(needed, dtype=np.int8)])
                    trans_win = np.concatenate([trans[start:T], np.zeros(needed, dtype=np.int8)])
                else:
                    raise ValueError(f"Unknown pad_mode: {cfg.pad_mode}")
            else:
                xyzt_win = xyzt[start:end]
                state_win = state[start:end]
                trans_win = trans[start:end]

            n_sw = count_switches(state_win)
            if mode_id==1 and n_sw < cfg.min_switches_per_window_case1: continue
            if mode_id==2 and n_sw < cfg.min_switches_per_window_case2: continue
            if cfg.require_interior_switch and mode_id in (1,2):
                if not has_interior_switch(state_win, win=cfg.win, t_bins=cfg.repr_t_bins,
                                           margin_bins=cfg.interior_margin_bins): continue

            # representations
            xyz_um = xyzt_win[:, :3].astype(np.float32, copy=False)
            xyz_n, xyz_scale_um = normalize_xyz_window_for_repr(
                xyz_um, box_half_extent=cfg.box_half_extent, pad_frac=cfg.repr_pad_frac)
            vox = xyz_to_voxel_timebins_from_xyz_n(
                xyz_n, bins=bins, t_bins=cfg.repr_t_bins,
                box_half_extent=cfg.box_half_extent, normalize=cfg.repr_normalize)
            kde_xy, kde_xz, kde_yz = xyz_to_kde_heatmaps_timebins_from_xyz_n(
                xyz_n, bins=bins, t_bins=cfg.repr_t_bins, box_half_extent=cfg.box_half_extent,
                kde_sigma_bins=cfg.kde_sigma_bins, normalize=cfg.repr_normalize)

            # binned labels (majority vote within bin)
            tidx = _time_bin_indices(cfg.win, cfg.repr_t_bins)
            state_bins_arr = np.zeros(cfg.repr_t_bins, dtype=np.int8)
            trans_bins_arr = np.zeros(cfg.repr_t_bins, dtype=np.int8)
            for tb in range(cfg.repr_t_bins):
                mask = (tidx == tb)
                if np.any(mask):
                    state_bins_arr[tb] = int(np.bincount(state_win[mask]).argmax())
                    trans_bins_arr[tb] = int(np.any(trans_win[mask]))

            # kinetics - use per-trajectory dt and dt_bin
            dt_bin = float(cfg.win * dt_traj / cfg.repr_t_bins)
            kin_full = compute_kinetics_from_state(state_win, dt_traj)
            kin_unc  = compute_kinetics_uncensored_from_state(state_win, dt_traj)

            # fixed: CTMC-corrected estimates on the binned state sequence
            kin_binned = compute_kinetics_binned_corrected(state_bins_arr, dt_bin)

            if kin_writer is not None:
                kin_writer.writerow({
                    "traj_id": i, "start": int(start), "mode_id": int(mode_id),
                    "dt_s": float(dt_traj), "dt_bin_s": float(dt_bin),
                    "n01": int(kin_full["n01"]), "n10": int(kin_full["n10"]),
                    "T0_s": float(kin_full["T0_s"]), "T1_s": float(kin_full["T1_s"]),
                    "k01_mle": float(kin_full["k01_mle"]),
                    "k10_mle": float(kin_full["k10_mle"]),
                    "frac1": float(kin_full["frac1"]),
                    "mean_dwell0_s": float(kin_full["mean_dwell0_s"]),
                    "mean_dwell1_s": float(kin_full["mean_dwell1_s"]),
                    "uncensored": bool(kin_unc["uncensored"]),
                    "mean_dwell0_s_unc": float(kin_unc["mean_dwell0_s"])
                        if np.isfinite(kin_unc["mean_dwell0_s"]) else "",
                    "mean_dwell1_s_unc": float(kin_unc["mean_dwell1_s"])
                        if np.isfinite(kin_unc["mean_dwell1_s"]) else "",
                    "k01_binned_naive": float(kin_binned["k01_naive"])
                        if np.isfinite(kin_binned["k01_naive"]) else "",
                    "k10_binned_naive": float(kin_binned["k10_naive"])
                        if np.isfinite(kin_binned["k10_naive"]) else "",
                    "k01_corrected": float(kin_binned["k01_corrected"])
                        if np.isfinite(kin_binned["k01_corrected"]) else "",
                    "k10_corrected": float(kin_binned["k10_corrected"])
                        if np.isfinite(kin_binned["k10_corrected"]) else "",
                    "bias_frac_01": float(kin_binned["bias_frac_01"])
                        if np.isfinite(kin_binned["bias_frac_01"]) else "",
                    "bias_frac_10": float(kin_binned["bias_frac_10"])
                        if np.isfinite(kin_binned["bias_frac_10"]) else "",
                    "expected_bias_frac": float(kin_binned["expected_bias_frac"])
                        if np.isfinite(kin_binned["expected_bias_frac"]) else "",
                    "expected_switches_win": float(expected_switches_win),
                    "lambda_switch_Hz": float(lam),
                })

            writer.add_window(
                vox=vox, kde_xy=kde_xy, kde_xz=kde_xz, kde_yz=kde_yz,
                xyz_coord=xyz_um, xyz_scale_um=xyz_scale_um,
                state_frame=state_win, trans_frame=trans_win,
                state_bins=state_bins_arr, trans_bins=trans_bins_arr,
                traj_id=i, start=int(start), mode_id=int(mode_id),
                dt_bin=dt_bin
            )
            n_windows_total += 1
            if writer.should_flush():
                writer.flush(cfg.out_dir, cfg.name)

        if (i+1) % 250 == 0:
            print(f"[sim] {i+1}/{cfg.n_traj} traj | windows: {n_windows_total}")

    writer.flush(cfg.out_dir, cfg.name)
    if kin_csv is not None:
        kin_csv.close()
        print(f"[saved] {kin_csv_path}")

    params_path = os.path.join(cfg.out_dir, f"{cfg.name}_params.json")
    with open(params_path, "w") as f: json.dump(params_all, f, indent=2)
    events_path = os.path.join(cfg.out_dir, f"{cfg.name}_events.json")
    with open(events_path, "w") as f: json.dump(events_all, f, indent=2)

    # For the meta "bias range" example, assume symmetric directional rates of 9 Hz:
    # k01 = k10 = 9 Hz => ksum = 18 Hz, dt_bin = (win/rep_t_bins)*dt = 16*dt
    ksum_example = 18.0
    dt_bin_min = float(cfg.win * cfg.dt_min / cfg.repr_t_bins)
    dt_bin_max = float(cfg.win * cfg.dt_max / cfg.repr_t_bins)

    def _exp_bias_frac(ksum, dtb):
        x = float(ksum * dtb)
        if x <= 0:
            return 0.0
        return float((1.0 - np.exp(-x)) / x - 1.0)

    meta = {
        "version": "v4.6.3_FINAL",
        "dt_sampling": {
            "mode": "log_uniform_per_trajectory",
            "dt_min": float(cfg.dt_min),
            "dt_max": float(cfg.dt_max),
            "dt_reference": float(cfg.dt),
            "rationale": "temporal generalization across acquisition frame rates",
            "dt_bin_min_s": dt_bin_min,
            "dt_bin_max_s": dt_bin_max,
            "expected_bias_range_example": {
                "assumption": "k01=k10=9 Hz (ksum=18 Hz), dt_bin=16*dt",
                "at_dt_min": float(_exp_bias_frac(ksum_example, dt_bin_min)),
                "at_dt_max": float(_exp_bias_frac(ksum_example, dt_bin_max)),
            }
        },
        "dt_min": float(cfg.dt_min),
        "dt_max": float(cfg.dt_max),
        "n_traj": int(cfg.n_traj),
        "frames_range": [int(cfg.frames_min), int(cfg.frames_max)],
        "mixture": {"ND": cfg.frac_ND, "CASE1": cfg.frac_case1, "CASE2": cfg.frac_case2},
        "win": int(cfg.win), "stride": int(cfg.stride), "pad_mode": str(cfg.pad_mode),
        "representation": {
            "bins": int(bins), "t_bins": int(cfg.repr_t_bins),
            "box_half_extent": float(cfg.box_half_extent),
            "pad_frac": float(cfg.repr_pad_frac),
            "kde_sigma_bins": float(cfg.kde_sigma_bins),
            "normalize": str(cfg.repr_normalize),
            "store_dtype": str(cfg.repr_store_dtype),
        },
        "conditioning": {"D_min": float(cfg.D_min), "D_max": float(cfg.D_max)},
        "observability": {
            "min_expected_switches_case1": float(cfg.min_expected_switches_case1),
            "min_expected_switches_case2": float(cfg.min_expected_switches_case2),
            "expected_switch_proxy": "lambda*T_win, lambda=2*k01*k10/(k01+k10)",
        },
        "filtering": {
            "min_switches_per_window_case1": int(cfg.min_switches_per_window_case1),
            "min_switches_per_window_case2": int(cfg.min_switches_per_window_case2),
            "require_interior_switch": bool(cfg.require_interior_switch),
            "interior_margin_bins": int(cfg.interior_margin_bins),
        },
        "stratified_rates": {
            "enabled": bool(cfg.use_stratified_rates),
            "regime_fractions": cfg.rate_regime_fractions if cfg.rate_regime_fractions else {},
            "actual_distribution": regime_counts,
            "regime_basis": "lambda (stationary switch intensity)",
        },
        "bias_correction": {
            "estimator": "2-state CTMC inversion from binned transitions",
            "core_relations": {
                "p01": "(k01/(k01+k10))*(1-exp(-(k01+k10)*dt_bin))",
                "p10": "(k10/(k01+k10))*(1-exp(-(k01+k10)*dt_bin))",
                "ksum": "-ln(1-(p01+p10))/dt_bin",
                "k01": "ksum*p01/(p01+p10)",
                "k10": "ksum*p10/(p01+p10)",
            },
            "reference": "Qin et al. Biophys J 2000; McKinney et al. Biophys J 2006",
            "csv_columns": ["k01_corrected","k10_corrected","bias_frac_01","bias_frac_10","expected_bias_frac"],
            "expected_bias_formula": "(1-exp(-x))/x - 1 with x=(k01+k10)*dt_bin",
        },
        "priors": asdict(pr),
        "n_windows_total": int(n_windows_total),
        "sharding": {
            "user_shard_max_windows": int(cfg.shard_max_windows),
            "max_shard_gb": float(cfg.max_shard_gb),
            "effective_max_windows_per_shard": int(writer.max_windows),
        },
        "notes": {
            "CTMC_discretization": "exact P01,P10 with ksum=k01+k10",
            "CASE2_Rh_fix": "Rh_fold_nm = Rh_unfold_nm / fold_compaction",
            "state_binning": "majority vote within each time-bin (can be replaced by boundary sampling if desired)",
        }
    }
    meta_path = os.path.join(cfg.out_dir, f"{cfg.name}_meta.json")
    with open(meta_path, "w") as f: json.dump(meta, f, indent=2)
    print(f"[saved] {meta_path}")
    print(f"\n[DONE] {cfg.out_dir} | traj={cfg.n_traj} | windows={n_windows_total} | parts={writer.part_id}")


# -----------------------------
# CLI (unchanged)
# -----------------------------

def parse_args() -> RunCfg:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="TRAINSET_3D_COMBINED")
    ap.add_argument("--dt", type=float, default=0.0005,
                    help="Reference dt (used as fallback if dt_min==dt_max)")
    ap.add_argument("--dt_min", type=float, default=0.0001,
                    help="Min frame interval in seconds (log-uniform sampling lower bound)")
    ap.add_argument("--dt_max", type=float, default=0.002,
                    help="Max frame interval in seconds (log-uniform sampling upper bound)")
    ap.add_argument("--strategy", choices=["random"], default="random")
    ap.add_argument("--n_traj", type=int, default=4000)
    ap.add_argument("--frames_min", type=int, default=512)
    ap.add_argument("--frames_max", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frac_ND", type=float, default=0.34)
    ap.add_argument("--frac_case1", type=float, default=0.33)
    ap.add_argument("--frac_case2", type=float, default=0.33)
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--pad_mode", choices=["skip","repeat","zero"], default="skip")
    ap.add_argument("--D_min", type=float, default=0.005)
    ap.add_argument("--D_max", type=float, default=20.0)
    ap.add_argument("--D_resample_tries", type=int, default=200)
    ap.add_argument("--min_bound_dwell_frames", type=int, default=20)
    ap.add_argument("--case1_min_trans", type=int, default=1)
    ap.add_argument("--case1_min_run_frames", type=int, default=3)
    ap.add_argument("--case2_min_trans", type=int, default=1)
    ap.add_argument("--case2_min_run_frames", type=int, default=5)
    ap.add_argument("--fold_speedup_max", type=float, default=12.0)
    ap.add_argument("--repr_bins", default="16")
    ap.add_argument("--repr_t_bins", type=int, default=32)
    ap.add_argument("--box_half_extent", type=float, default=1.0)
    ap.add_argument("--repr_pad_frac", type=float, default=0.05)
    ap.add_argument("--kde_sigma_bins", type=float, default=1.0)
    ap.add_argument("--repr_normalize", choices=["sum","max","none"], default="sum")
    ap.add_argument("--min_expected_switches_case1", type=float, default=6.0)
    ap.add_argument("--min_expected_switches_case2", type=float, default=6.0)
    ap.add_argument("--max_rate_resample", type=int, default=300)
    ap.add_argument("--min_switches_per_window_case1", type=int, default=2)
    ap.add_argument("--min_switches_per_window_case2", type=int, default=2)
    ap.add_argument("--require_interior_switch", action="store_true")
    ap.add_argument("--interior_margin_bins", type=int, default=3)
    ap.add_argument("--use_stratified_rates", action="store_true")
    ap.add_argument("--rate_regime_slow_frac", type=float, default=0.3)
    ap.add_argument("--rate_regime_medium_frac", type=float, default=0.4)
    ap.add_argument("--rate_regime_fast_frac", type=float, default=0.3)
    ap.add_argument("--shard_max_windows", type=int, default=8000)
    ap.add_argument("--repr_store_dtype", choices=["float16","float32"], default="float16")
    ap.add_argument("--max_shard_gb", type=float, default=1.0)
    ap.add_argument("--no_window_kinetics_csv", action="store_true")
    a = ap.parse_args()
    rate_regime_fractions = None
    if a.use_stratified_rates:
        rate_regime_fractions = {
            "slow": a.rate_regime_slow_frac,
            "medium": a.rate_regime_medium_frac,
            "fast": a.rate_regime_fast_frac,
        }
    return RunCfg(
        out_dir=a.out_dir, name=a.name,
        dt=a.dt, dt_min=a.dt_min, dt_max=a.dt_max, strategy=a.strategy,
        n_traj=a.n_traj, frames_min=a.frames_min, frames_max=a.frames_max,
        seed=a.seed, frac_ND=a.frac_ND, frac_case1=a.frac_case1, frac_case2=a.frac_case2,
        win=a.win, stride=a.stride, pad_mode=a.pad_mode,
        D_min=a.D_min, D_max=a.D_max, D_resample_tries=a.D_resample_tries,
        min_bound_dwell_frames=a.min_bound_dwell_frames,
        case1_min_trans=a.case1_min_trans, case1_min_run_frames=a.case1_min_run_frames,
        case2_min_trans=a.case2_min_trans, case2_min_run_frames=a.case2_min_run_frames,
        fold_speedup_max=a.fold_speedup_max,
        repr_bins=parse_csv_ints(a.repr_bins), repr_t_bins=int(a.repr_t_bins),
        box_half_extent=float(a.box_half_extent), repr_pad_frac=float(a.repr_pad_frac),
        kde_sigma_bins=float(a.kde_sigma_bins), repr_normalize=str(a.repr_normalize),
        min_expected_switches_case1=float(a.min_expected_switches_case1),
        min_expected_switches_case2=float(a.min_expected_switches_case2),
        max_rate_resample=int(a.max_rate_resample),
        min_switches_per_window_case1=int(a.min_switches_per_window_case1),
        min_switches_per_window_case2=int(a.min_switches_per_window_case2),
        require_interior_switch=bool(a.require_interior_switch),
        interior_margin_bins=int(a.interior_margin_bins),
        use_stratified_rates=bool(a.use_stratified_rates),
        rate_regime_fractions=rate_regime_fractions,
        shard_max_windows=int(a.shard_max_windows),
        repr_store_dtype=str(a.repr_store_dtype),
        max_shard_gb=float(a.max_shard_gb),
        save_window_kinetics_csv=(not bool(a.no_window_kinetics_csv)),
    )

def main():
    cfg = parse_args()
    ensure_dir(cfg.out_dir)
    build_and_save(cfg)

if __name__ == "__main__":
    main()
