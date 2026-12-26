# infer_generalist_experimental.py
# -----------------------------------------------------------------------
# Run the generalist DeepFusion3D model on a set of experimental
# trajectories and save a per-window predictions CSV that INCLUDES the
# per-bin state assignment lists (pred_state_bins, pred_trans_bins).
#
# The downstream analysis script (analyze_states_figure5_v2.py) needs
# pred_state_bins to extract per-trajectory k01, k10, D0, D1 from the
# stretches the model assigned to state 0 vs state 1.
#
# This script imports the same representation functions used during
# training (vox/KDE builder from the simulator; kinetic features from
# the training script) so the inference inputs are identical in shape
# and scaling to what the model expects.
#
# Inputs:
#   --trajectories     experimental xyz CSV (traj_id, frame, x, y[, z])
#   --checkpoint       generalist best.pt
#   --simulator_script path to Simulation_chickenbone_GENERALIST_npz.py
#                      (provides voxel/KDE construction)
#   --training_script  path to Training_noise_v4_TEMPORAL.py
#                      (provides AdsFoldMultiTaskNetV4 + compute_kinetic_features)
#   --out_csv          output predictions CSV
#   --dt_frame         per-frame interval in seconds (e.g., 0.180)
#   --ndim             2 for MINFLUX 2D (z padded to 0), 3 for 3D (default 2)
#   --win_len          frames per window (default 512)
#   --t_bins           bins per window (default 32)
#   --bins             spatial voxel/KDE resolution (default 32)
#   --stride           window stride in frames (default = win_len, non-overlapping)
#
# Output CSV columns (matches what analyze_states_figure5_v2.py expects):
#   task, traj_id, start_win, dt_bin_s, logx_pred,
#   pi1_pred, sw_pred, Deff_mean_um2_s,
#   pred_state_bins, pred_trans_bins         <-- the missing piece
# Two rows per window (one for ADS head, one for FOLD head).
# -----------------------------------------------------------------------

import os, sys, json, argparse, importlib.util, math
import numpy as np
import pandas as pd
import torch


# ---------- module loader ----------
def import_module_from_path(name, path):
    """Load a Python module from a file path (handles dataclasses by registering in sys.modules first)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------- helpers ----------
def count_switches(seq):
    seq = np.asarray(seq, dtype=int)
    return int(np.sum(seq[1:] != seq[:-1])) if seq.size > 1 else 0


def normalize_xyz_for_repr_safe(xyz, box_half_extent=1.0, pad_frac=0.05):
    """
    Robust normalization for 2D-with-z=0 case. Replicates the simulator's
    isotropic scaling but guards against zero-extent on any axis (relevant
    when ndim=2 and z is constant).
    Returns (xyz_n, scale_um) where scale_um is the inverse of the
    coordinate-to-box scale factor (units of µm per box unit).
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    lo  = xyz.min(axis=0)
    hi  = xyz.max(axis=0)
    center = 0.5 * (lo + hi)
    half_extent = 0.5 * (hi - lo)
    max_extent  = max(float(np.max(half_extent)), 1e-9)
    pad     = pad_frac * max_extent
    scale   = (box_half_extent - pad) / max_extent
    xyz_n   = (xyz - center) * scale
    return xyz_n, float(1.0 / scale)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories",     required=True)
    ap.add_argument("--checkpoint",       required=True)
    ap.add_argument("--simulator_script", required=True,
                    help="Simulation_chickenbone_GENERALIST_npz.py path")
    ap.add_argument("--training_script",  required=True,
                    help="Training_noise_v4_TEMPORAL.py path")
    ap.add_argument("--out_csv",          required=True)
    ap.add_argument("--dt_frame",         type=float, required=True,
                    help="frame interval in seconds (e.g., 0.180 for RNA glycerol)")
    ap.add_argument("--ndim",             type=int, default=2, choices=[2, 3])
    ap.add_argument("--win_len",          type=int, default=512)
    ap.add_argument("--t_bins",           type=int, default=32)
    ap.add_argument("--bins",             type=int, default=32)
    ap.add_argument("--stride",           type=int, default=None)
    ap.add_argument("--device",           default=None)
    ap.add_argument("--use_simulator_norm", action="store_true",
                    help="Use the simulator's normalize_xyz_window_for_repr "
                         "instead of the safe local version (more faithful to "
                         "training, but may fail on 2D-with-z=0).")
    a = ap.parse_args()

    stride = a.stride if a.stride is not None else a.win_len
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[device] {device}")

    # ---- import modules ----
    print(f"[import] simulator: {a.simulator_script}")
    M_sim = import_module_from_path("sim_mod", a.simulator_script)
    print(f"[import] training:  {a.training_script}")
    M_tr  = import_module_from_path("train_mod", a.training_script)

    # ---- load checkpoint ----
    print(f"[load]   checkpoint: {a.checkpoint}")
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

    # ---- build model ----
    model = M_tr.AdsFoldMultiTaskNetV4(
        t_bins=a.t_bins, spatial_bins=a.bins,
        gru_hidden=128, gru_layers=2, dropout=0.2,
        use_kinetic=True,
    ).to(device).float()
    res = model.load_state_dict(sd, strict=False)
    print(f"[model]  loaded: missing={len(res.missing_keys)}  unexpected={len(res.unexpected_keys)}")
    model.eval()

    # ---- thresholds from checkpoint (fall back to 0.5) ----
    def _thr(key, default=0.5):
        d = ck.get(key, {}) if isinstance(ck, dict) else {}
        return float(d.get("state", default) if isinstance(d, dict) else default)
    def _thr_t(key, default=0.5):
        d = ck.get(key, {}) if isinstance(ck, dict) else {}
        return float(d.get("trans", default) if isinstance(d, dict) else default)
    thr_ads_s  = _thr("thr_ads");   thr_ads_t  = _thr_t("thr_ads")
    thr_fold_s = _thr("thr_fold");  thr_fold_t = _thr_t("thr_fold")
    print(f"[thresh] ADS  state={thr_ads_s:.2f}  trans={thr_ads_t:.2f}")
    print(f"[thresh] FOLD state={thr_fold_s:.2f}  trans={thr_fold_t:.2f}")

    # ---- load trajectories ----
    traj_df = pd.read_csv(a.trajectories)
    needed_cols = {"traj_id", "frame", "x", "y"}
    missing = needed_cols - set(traj_df.columns)
    if missing:
        raise SystemExit(f"trajectories CSV is missing required columns: {missing}\n"
                         f"got: {list(traj_df.columns)}")
    has_z = "z" in traj_df.columns
    n_traj = traj_df["traj_id"].nunique()
    n_frames_total = len(traj_df)
    print(f"[traj]   {n_traj} trajectories, {n_frames_total} frames, z column: {has_z}")

    # ---- compute dt_bin (seconds per t-bin) ----
    frames_per_bin = a.win_len // a.t_bins
    dt_bin_s = a.dt_frame * frames_per_bin
    print(f"[time]   dt_frame={a.dt_frame:.4g} s  frames_per_bin={frames_per_bin}  dt_bin={dt_bin_s:.4g} s")

    # ---- per-trajectory windowing & inference ----
    out_rows = []
    n_windows_total = 0

    for ti, (tid, g) in enumerate(traj_df.groupby("traj_id")):
        g = g.sort_values("frame").reset_index(drop=True)
        if a.ndim == 3 and has_z:
            xyz = g[["x", "y", "z"]].values.astype(np.float32)
        else:
            # 2D — pad z=0 so downstream 3D code still runs
            xyz = np.column_stack([g[["x", "y"]].values,
                                   np.zeros(len(g), dtype=np.float32)]).astype(np.float32)

        n_frames = len(xyz)
        starts = list(range(0, n_frames - a.win_len + 1, stride))
        if not starts:
            continue

        for start in starts:
            xyz_win = xyz[start:start + a.win_len]

            # --- build voxel + KDE representations ---
            if a.use_simulator_norm:
                xyz_n, scale_um = M_sim.normalize_xyz_window_for_repr(
                    xyz_win, box_half_extent=1.0, pad_frac=0.05,
                )
            else:
                xyz_n, scale_um = normalize_xyz_for_repr_safe(
                    xyz_win, box_half_extent=1.0, pad_frac=0.05,
                )

            vox = M_sim.xyz_to_voxel_timebins_from_xyz_n(
                xyz_n, bins=a.bins, t_bins=a.t_bins,
                box_half_extent=1.0, normalize="sum",
            )  # (T, B, B, B)
            kde_xy, kde_xz, kde_yz = M_sim.xyz_to_kde_heatmaps_timebins_from_xyz_n(
                xyz_n, bins=a.bins, t_bins=a.t_bins,
                box_half_extent=1.0, kde_sigma_bins=1.0, normalize="sum",
            )  # each (T, B, B)

            # --- kinetic features (per-bin) ---
            kin = M_tr.compute_kinetic_features(xyz_win, a.t_bins, a.dt_frame)  # (T, 4)

            # --- to tensors (batch size 1) ---
            vox_t = torch.from_numpy(vox.astype(np.float32)).unsqueeze(0).to(device)
            kde_t = torch.from_numpy(
                np.stack([kde_xy, kde_xz, kde_yz], axis=1).astype(np.float32)
            ).unsqueeze(0).to(device)                                          # (1, T, 3, B, B)
            kin_t = torch.from_numpy(kin.astype(np.float32)).unsqueeze(0).to(device)
            dtb_t = torch.tensor([dt_bin_s], dtype=torch.float32, device=device)
            kin_avail = (kin_t.abs().sum(dim=[1, 2]) > 0).float().to(device)

            # --- forward ---
            with torch.no_grad():
                out = model(vox_t, kde_t, dtb_t, kin=kin_t, kin_avail=kin_avail)

            ps_ads_p  = torch.sigmoid(out["logits_state_ads"]).cpu().numpy()[0]   # (T,)
            ps_fold_p = torch.sigmoid(out["logits_state_fold"]).cpu().numpy()[0]
            pt_ads_p  = torch.sigmoid(out["logits_trans_ads"]).cpu().numpy()[0]
            pt_fold_p = torch.sigmoid(out["logits_trans_fold"]).cpu().numpy()[0]
            logx_pr   = float(out["logx_pred"].cpu().numpy()[0])

            pred_state_ads  = (ps_ads_p  >= thr_ads_s).astype(int)
            pred_state_fold = (ps_fold_p >= thr_fold_s).astype(int)
            pred_trans_ads  = (pt_ads_p  >= thr_ads_t).astype(int)
            pred_trans_fold = (pt_fold_p >= thr_fold_t).astype(int)

            # --- observed Deff for this window ---
            steps   = np.diff(xyz_win[:, :a.ndim], axis=0)
            sq_disp = np.sum(steps ** 2, axis=1)
            Deff    = float(np.mean(sq_disp)) / (2.0 * a.ndim * a.dt_frame)

            # --- two rows per window: one per task head ---
            for task_name, pred_s, pred_t in [
                ("ADS",  pred_state_ads,  pred_trans_ads),
                ("FOLD", pred_state_fold, pred_trans_fold),
            ]:
                out_rows.append({
                    "task":            task_name,
                    "traj_id":         int(tid),
                    "start_win":       int(start),
                    "dt_bin_s":        float(dt_bin_s),
                    "logx_pred":       float(logx_pr),
                    "pi1_pred":        float(np.mean(pred_s)),
                    "sw_pred":         count_switches(pred_s),
                    "Deff_mean_um2_s": float(Deff),
                    "pred_state_bins": json.dumps(pred_s.tolist()),
                    "pred_trans_bins": json.dumps(pred_t.tolist()),
                })

            n_windows_total += 1

        if (ti + 1) % 10 == 0 or (ti + 1) == n_traj:
            print(f"  [{ti+1:4d}/{n_traj}] traj_id={int(tid)} done  "
                  f"({n_windows_total} windows so far)")

    # ---- save ----
    out_df = pd.DataFrame(out_rows)
    out_dir = os.path.dirname(a.out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(a.out_csv, index=False)
    print(f"\n[saved] {a.out_csv}")
    print(f"  rows: {len(out_df)}  ({len(out_df)//2} windows × 2 tasks)")
    print(f"  tasks present: {sorted(out_df['task'].unique().tolist())}")
    print(f"\nNext: feed this CSV to analyze_states_figure5_v2.py with --task FOLD (RNA) or --task ADS (polymer brush).")


if __name__ == "__main__":
    main()