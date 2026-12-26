# plot_stair_multitransition.py
# v6 + min_expected_switch_frac filter
# Selects well-predicted example windows from a test-window CSV and plots
# ground-truth vs predicted state traces alongside Delta r^2.

import os, csv, json, glob, argparse
from typing import Dict, List
from collections import defaultdict
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
matplotlib.rcParams["font.weight"] = "bold"

def parse_compact_array(s):
    s = (s or "").strip().strip("[]")
    if not s: return np.array([], dtype=int)
    sep = "," if "," in s else ";"
    out = []
    for x in s.split(sep):
        x = x.strip()
        if x:
            try: out.append(int(float(x)))
            except: return np.array([], dtype=int)
    return np.asarray(out, dtype=int)

def load_csv_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def safe_float(x, default=0.0):
    try:
        v = float((x or "").strip())
        return float(v) if np.isfinite(v) else default
    except: return default

def _fmt(v, unit=""):
    try:
        v = float(v)
        return f"{v:.2f}{unit}" if np.isfinite(v) else "NA"
    except: return "NA"

def count_switches(seq):
    seq = np.asarray(seq, dtype=int)
    return int(np.sum(seq[1:] != seq[:-1])) if seq.size > 1 else 0

def f1_binary(gt, pr):
    gt, pr = np.asarray(gt, dtype=int), np.asarray(pr, dtype=int)
    if gt.size == 0 or gt.shape != pr.shape: return 0.0
    tp = int(np.sum((gt==1)&(pr==1))); fp = int(np.sum((gt==0)&(pr==1)))
    fn = int(np.sum((gt==1)&(pr==0))); d = 2*tp+fp+fn
    return float(2*tp/d) if d > 0 else 0.0

def acc_binary(gt, pr):
    gt, pr = np.asarray(gt, dtype=int), np.asarray(pr, dtype=int)
    return float(np.mean(gt == pr)) if gt.size > 0 and gt.shape == pr.shape else 0.0

def get_dwell_lengths(seq):
    seq = np.asarray(seq, dtype=int)
    if seq.size == 0: return []
    dwells, cur, cnt = [], seq[0], 1
    for v in seq[1:]:
        if v == cur: cnt += 1
        else: dwells.append(cnt); cur, cnt = v, 1
    dwells.append(cnt)
    return dwells

def estimate_rates_from_gt(gt, dt):
    gt = np.asarray(gt, dtype=int)
    if gt.size < 2 or dt <= 0: return float("nan"), float("nan")
    d0, d1, cur, cnt = [], [], gt[0], 1
    for v in gt[1:]:
        if v == cur: cnt += 1
        else:
            (d0 if cur==0 else d1).append(cnt * dt)
            cur, cnt = v, 1
    k01 = 1.0/np.mean(d0) if len(d0) >= 2 else float("nan")
    k10 = 1.0/np.mean(d1) if len(d1) >= 2 else float("nan")
    return k01, k10

def expected_switches_from_rates(k01, k10, L):
    if not all(np.isfinite([k01,k10])) or k01<=0 or k10<=0 or L<=0: return float("nan")
    return float(L * 2.0*k01*k10/(k01+k10))

def mismatches_are_boundary_only(gt, pr, max_boundary_bins=2):
    gt, pr = np.asarray(gt, dtype=int), np.asarray(pr, dtype=int)
    mism = np.where(gt != pr)[0]
    if len(mism) == 0: return True
    trans = np.where(gt[1:] != gt[:-1])[0] + 1
    boundary = {t+off for t in trans for off in range(-max_boundary_bins, max_boundary_bins+1)
                if 0 <= t+off < len(gt)}
    return all(i in boundary for i in mism)

def build_index_from_npz(parts_dir, ads_mode, fold_mode):
    shards = sorted(glob.glob(os.path.join(parts_dir, "*.npz")))
    if not shards: raise FileNotFoundError(f"No NPZ shards in {parts_dir}")
    print(f"[index] scanning {len(shards)} shards...")
    index = defaultdict(list)
    for s in shards:
        with np.load(s, allow_pickle=False) as z:
            traj = np.asarray(z["traj"], dtype=np.int64)
            mode = np.asarray(z["mode"], dtype=np.int64)
        for i in range(len(traj)):
            m = int(mode[i])
            t = "ADS" if m==ads_mode else "FOLD" if m==fold_mode else None
            if t: index[(int(traj[i]), t)].append((s, i))
    print(f"[index] {len(index)} keys")
    return index

def get_xyz_from_npz(index, traj_id, task):
    key = (traj_id, task)
    if key not in index: return None
    shard, idx = index[key][0]
    try:
        with np.load(shard, allow_pickle=False) as z:
            if "xyz_coord" not in z: return None
            arr = np.asarray(z["xyz_coord"])
        return arr[idx] if arr.ndim >= 2 and idx < arr.shape[0] else None
    except: return None

def delta_r2_from_xyz(xyz):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[0] < 2:
        return np.zeros(xyz.shape[0] if xyz.ndim >= 1 else 0)
    d = xyz[1:,:3] - xyz[:-1,:3]
    return np.concatenate([[0.0], np.sum(d*d, axis=1)])

def select_best_examples(rows, task, n_examples,
                          min_switches, min_pred_switches,
                          min_f1, min_acc, max_switch_diff_pct,
                          min_dwell_bins, require_boundary_mismatches,
                          gt_col, pr_col,
                          global_k01_gt, global_k10_gt,
                          min_esw_frac):
    cand = []
    for r in rows:
        if r.get("task","") != task: continue
        gt = parse_compact_array(r.get(gt_col, "[]"))
        pr = parse_compact_array(r.get(pr_col, "[]"))
        if gt.size==0 or pr.size==0 or gt.shape!=pr.shape: continue

        gt_sw = count_switches(gt)
        pr_sw = count_switches(pr)
        if gt_sw < min_switches: continue
        if pr_sw < min_pred_switches: continue

        f1 = f1_binary(gt, pr); ac = acc_binary(gt, pr)
        if f1 < min_f1 or ac < min_acc: continue

        sw_diff_pct = abs(gt_sw - pr_sw) / max(gt_sw, 1)
        if sw_diff_pct > max_switch_diff_pct: continue

        if min(get_dwell_lengths(gt)) < min_dwell_bins: continue
        if min(get_dwell_lengths(pr)) < min_dwell_bins: continue

        if require_boundary_mismatches:
            if not mismatches_are_boundary_only(gt, pr): continue

        if min_esw_frac > 0 and global_k01_gt is not None and global_k10_gt is not None:
            dt = safe_float(r.get("dt_bin_s",""), 0.008)
            L  = gt.size * dt
            esw = expected_switches_from_rates(float(global_k01_gt),
                                               float(global_k10_gt), L)
            if np.isfinite(esw) and esw > 0:
                if gt_sw < min_esw_frac * esw:
                    continue

        sw_agreement = 1.0 - sw_diff_pct
        sw_score     = min(gt_sw / 8.0, 1.0)
        score = 0.50*sw_agreement + 0.30*f1 + 0.20*sw_score
        cand.append((score, gt_sw, pr_sw, f1, ac, r))

    cand.sort(key=lambda x: -x[0])
    print(f"\n  [candidates] {task}: {len(cand)} passed filters")
    for i,(sc,gsw,psw,f1,ac,_) in enumerate(cand[:10]):
        print(f"    #{i+1:2d}  score={sc:.3f}  gt_sw={gsw}  pr_sw={psw}  F1={f1:.3f}  Acc={ac:.3f}")
    return [r for _,_,_,_,_,r in cand[:n_examples]]

def plot_paper_style(gt_state, pr_state, dr2, dt_bin,
                     title, out_png, x_max_override,
                     global_k01_gt=None, global_k10_gt=None,
                     global_k01_pr=None, global_k10_pr=None):
    gt_state = np.asarray(gt_state, dtype=int)
    pr_state = np.asarray(pr_state, dtype=int)
    if gt_state.size==0 or gt_state.shape!=pr_state.shape:
        print("[skip]", title); return

    T = int(gt_state.size); dt = float(dt_bin)
    time_edges = np.arange(T+1, dtype=float)*dt
    time_centers = 0.5*(time_edges[:-1]+time_edges[1:])
    dr2 = np.asarray(dr2, dtype=float)
    if dr2.size != T: dr2 = np.resize(dr2, T)

    if global_k01_gt is not None and global_k10_gt is not None:
        k01_gt, k10_gt = float(global_k01_gt), float(global_k10_gt)
    else:
        k01_gt, k10_gt = estimate_rates_from_gt(gt_state, dt)

    if global_k01_pr is not None and global_k10_pr is not None:
        k01_pr, k10_pr = float(global_k01_pr), float(global_k10_pr)
    else:
        k01_pr, k10_pr = estimate_rates_from_gt(pr_state, dt)

    gt_sw = count_switches(gt_state); pr_sw = count_switches(pr_state)
    f1 = f1_binary(gt_state, pr_state); acc = acc_binary(gt_state, pr_state)
    L = float(T)*dt
    exp_gt = expected_switches_from_rates(k01_gt, k10_gt, L)
    exp_pr = expected_switches_from_rates(k01_pr, k10_pr, L)
    x_max = float(x_max_override) if (x_max_override and x_max_override>0) else float(time_edges[-1])
    boundary_only = mismatches_are_boundary_only(gt_state, pr_state)
    mism_note = "boundary only" if boundary_only else "spans dwell"

    fig = plt.figure(figsize=(16.5, 6.0), constrained_layout=True)
    gs  = fig.add_gridspec(1, 2, width_ratios=[4.8, 1.7])
    ax1 = fig.add_subplot(gs[0,0]); axp = fig.add_subplot(gs[0,1]); axp.axis("off")

    mism = np.where(gt_state != pr_state)[0]
    for j,i in enumerate(mism):
        ax1.axvspan(time_edges[i], time_edges[i+1], color="#ff4d4d", alpha=0.12, zorder=0,
                    label="Mismatch bin" if j==0 else None)

    ax1.plot(time_centers, pr_state, ls="None", marker="o", markersize=14,
             mfc="#1a8f3a", mec="white", mew=1.8, alpha=0.95, label="Prediction", zorder=3)
    ax1.step(time_edges, np.append(gt_state, gt_state[-1]), where="post",
             color="black", lw=4.0, label="Ground truth", zorder=5)

    ax1.set_xlabel("Time (s)", fontsize=20, fontweight="bold")
    ax1.set_ylabel("State", fontsize=20, fontweight="bold")
    ax1.set_yticks([0,1])
    ax1.set_yticklabels(["0  (ND / Unfolded)", "1  (CD / Folded)"], fontsize=13, fontweight="bold")
    ax1.set_ylim(-0.25, 1.35); ax1.set_xlim(0, x_max)
    ax1.set_xticks(np.linspace(0, x_max, 6))
    ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.4f"))
    ax1.tick_params(axis="both", labelsize=15, width=2.0, length=6)
    for lab in ax1.get_xticklabels(): lab.set_fontweight("bold")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_linewidth(2.2); ax1.spines["bottom"].set_linewidth(2.2)
    ax1.grid(axis="x", ls=":", alpha=0.25)

    esw_str = f"{exp_gt:.1f}" if np.isfinite(exp_gt) else "NA"
    ax1.text(0.01, 1.28,
             f"{gt_sw} transitions (E[sw]={esw_str})  |  F1={f1:.3f}  Acc={acc:.3f}",
             transform=ax1.transAxes, fontsize=14, fontweight="bold",
             color="#1a1a1a", va="top",
             bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe6", ec="#ccaa00", lw=1.5, alpha=0.95))

    ax2 = ax1.twinx()
    ax2.scatter(time_centers, dr2, s=78, color="#0b2a8f", alpha=0.88,
                marker="s", label=r"$\Delta r^2$", zorder=4)
    ax2.set_ylabel(r"Displacement ($\Delta r^2$)", fontsize=18, fontweight="bold", color="#0b2a8f")
    ax2.tick_params(axis="y", labelsize=14, width=2.0, length=6, labelcolor="#0b2a8f")
    for lab in ax2.get_yticklabels(): lab.set_fontweight("bold")
    ax1.set_title(title, fontsize=18, fontweight="bold", pad=14)

    stats = [
        "GT:  (global rates)" if global_k01_gt is not None else "GT:  (per-window)",
        f"  sw        = {gt_sw}",
        f"  E[sw]     = {esw_str}",
        f"  sw/E[sw]  = {gt_sw/exp_gt:.2f}" if np.isfinite(exp_gt) and exp_gt>0 else "  sw/E[sw]  = NA",
        f"  k01       = {_fmt(k01_gt,' Hz')}",
        f"  k10       = {_fmt(k10_gt,' Hz')}",
        "",
        "Pred:",
        f"  sw        = {pr_sw}",
        f"  E[sw]     = {_fmt(exp_pr)}",
        f"  k01       = {_fmt(k01_pr,' Hz')}",
        f"  k10       = {_fmt(k10_pr,' Hz')}",
        "",
        f"F1          = {f1:.3f}",
        f"Acc         = {acc:.3f}",
        "",
        f"Mismatches:",
        f"  {mism_note}",
    ]
    axp.text(0.02, 0.98, "\n".join(stats), va="top", ha="left", fontsize=12.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="black", lw=1.8, alpha=0.98))

    h1,l1 = ax1.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
    handles, labels = [], []
    for h,l in zip(h1+h2, l1+l2):
        if l and l not in labels: labels.append(l); handles.append(h)
    axp.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.02,0.02),
               fontsize=13, frameon=True, framealpha=0.98, edgecolor="black", fancybox=False)

    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[saved]", out_png)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib_json",   required=True)
    ap.add_argument("--analysis_dir", required=True)
    ap.add_argument("--out_dir",      required=True)
    ap.add_argument("--parts_dir",    required=True)
    ap.add_argument("--csv_name",     default="test_window_kinetics.csv")
    ap.add_argument("--gt_col",       default="gt_state_bins")
    ap.add_argument("--pred_col",     default="pred_state_bins")
    ap.add_argument("--x_max_time",   type=float, default=None)
    ap.add_argument("--n_examples",             type=int,   default=6)
    ap.add_argument("--min_switches",           type=int,   default=4)
    ap.add_argument("--min_pred_switches",      type=int,   default=3)
    ap.add_argument("--min_f1",                 type=float, default=0.88)
    ap.add_argument("--min_accuracy",           type=float, default=0.90)
    ap.add_argument("--max_switch_diff_pct",    type=float, default=0.40)
    ap.add_argument("--min_dwell_bins",         type=int,   default=3)
    ap.add_argument("--require_boundary_mismatches", action="store_true", default=True)
    ap.add_argument("--min_esw_frac", type=float, default=0.3)
    ap.add_argument("--ads_k01_gt",    type=float, default=None)
    ap.add_argument("--ads_k10_gt",    type=float, default=None)
    ap.add_argument("--ads_k01_pred",  type=float, default=None)
    ap.add_argument("--ads_k10_pred",  type=float, default=None)
    ap.add_argument("--fold_k01_gt",   type=float, default=None)
    ap.add_argument("--fold_k10_gt",   type=float, default=None)
    ap.add_argument("--fold_k01_pred", type=float, default=None)
    ap.add_argument("--fold_k10_pred", type=float, default=None)
    args = ap.parse_args()

    global_rates = {
        "ADS":  dict(k01_gt=args.ads_k01_gt,   k10_gt=args.ads_k10_gt,
                     k01_pr=args.ads_k01_pred,  k10_pr=args.ads_k10_pred),
        "FOLD": dict(k01_gt=args.fold_k01_gt,  k10_gt=args.fold_k10_gt,
                     k01_pr=args.fold_k01_pred, k10_pr=args.fold_k10_pred),
    }
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.calib_json) as f: calib = json.load(f)
    ads_mode  = int(calib.get("ads_mode",  1))
    fold_mode = int(calib.get("fold_mode", 2))

    rows = load_csv_rows(os.path.join(args.analysis_dir, args.csv_name))
    print(f"[loaded] {len(rows):,} rows")
    tasks = sorted({r.get("task","") for r in rows if r.get("task","")})
    if not tasks: raise RuntimeError("No task column found in CSV.")

    index = build_index_from_npz(args.parts_dir, ads_mode, fold_mode)

    for task in tasks:
        gr = global_rates[task]
        sel = select_best_examples(
            rows=rows, task=task, n_examples=args.n_examples,
            min_switches=args.min_switches,
            min_pred_switches=args.min_pred_switches,
            min_f1=args.min_f1, min_acc=args.min_accuracy,
            max_switch_diff_pct=args.max_switch_diff_pct,
            min_dwell_bins=args.min_dwell_bins,
            require_boundary_mismatches=args.require_boundary_mismatches,
            gt_col=args.gt_col, pr_col=args.pred_col,
            global_k01_gt=gr["k01_gt"], global_k10_gt=gr["k10_gt"],
            min_esw_frac=args.min_esw_frac,
        )
        print(f"\n[selected] {task}: {len(sel)} examples")
        if not sel:
            print(f"  [WARNING] No examples for {task}. "
                  "Try --min_esw_frac 0.0 to disable the E[sw] filter.")
            continue

        label = "ND to CD (Adsorption/Desorption)" if task=="ADS" else "Unfolded to Folded"
        for i, r in enumerate(sel, 1):
            traj_id = int(float(r.get("traj_id", r.get("traj","0"))))
            dt_bin  = safe_float(r.get("dt_bin_s",""), 0.008)
            if dt_bin <= 0: dt_bin = 0.008
            gt  = parse_compact_array(r.get(args.gt_col,  "[]"))
            pr  = parse_compact_array(r.get(args.pred_col,"[]"))
            xyz = get_xyz_from_npz(index, traj_id, task)
            dr2 = delta_r2_from_xyz(xyz) if xyz is not None else np.zeros(gt.size)
            gt_sw = count_switches(gt)
            title = f"{task}: {label} | Traj {traj_id} | {gt_sw} transitions"
            out_png = os.path.join(args.out_dir, f"{task.lower()}_best_{i:02d}.png")
            x_max = (args.x_max_time if (args.x_max_time and args.x_max_time>0)
                     else float(gt.size)*dt_bin)
            plot_paper_style(gt, pr, dr2, dt_bin, title, out_png, x_max,
                             global_k01_gt=gr["k01_gt"], global_k10_gt=gr["k10_gt"],
                             global_k01_pr=gr["k01_pr"], global_k10_pr=gr["k10_pr"])

    print("\n[done] saved to:", args.out_dir)

if __name__ == "__main__":
    main()
