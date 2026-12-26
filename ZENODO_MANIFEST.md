# Zenodo Deposit Manifest — DeepFusion3D

What goes in the Zenodo deposit (everything too big for GitHub), what each file is, and where it comes from on disk.

**Target DOI:** 10.5281/zenodo.25644999 (fill in after deposit is created)
**Title:** DeepFusion3D — trained models and datasets
**License:** CC-BY-4.0 (data), MIT (code mirror)
**Related identifier:** doi:10.64898/2026.12.12.773559 (bioRxiv preprint) — isSupplementTo

---

## 1. Model checkpoints (~2 GB)

| File | Source path | Description |
|------|-------------|-------------|
| `best_clean.pt` | `GENERALIST_NOISE/FIGURE2/.../clean_v1/best.pt` | Stage 1 clean-trained checkpoint (used in Fig. 2) |
| `best_generalist.pt` | `GENERALIST_NOISE/RETRAINING/.../generalist_v1/best.pt` | Stage 2 noise-aware generalist (used in Figs. 3, 4, 5) |
| `calibration_clean.json` | `.../clean_v1/calibration.json` | ADS/FOLD state and transition thresholds |
| `calibration_generalist.json` | `.../generalist_v1/calibration.json` | ADS/FOLD state and transition thresholds |

## 2. Training arrays — clean simulation (~5-15 GB)

| File pattern | Source path | Description |
|--------------|-------------|-------------|
| `TRAINSET_3D_CLEAN_arrays_partNNN.npz` | `.../clean_v4_6_3/NPY_PARTS/` | Voxel + KDE + state/trans labels + dt_bin, log-uniform D [0.005, 20] µm²/s via Stokes-Einstein rejection sampling, 4000 trajectories |
| `TRAINSET_3D_CLEAN_meta.json` | same dir | Simulation metadata (priors, mixture, filtering) |
| `TRAINSET_3D_CLEAN_params.json` | same dir | Per-trajectory parameters (D, k, mode) |
| `TRAINSET_3D_CLEAN_events.json` | same dir | Transition events per trajectory |

## 3. Training arrays — noise-aware generalist (~5-15 GB)

| File pattern | Source path | Description |
|--------------|-------------|-------------|
| `CHICKENBONE_GENERALIST_arrays_partNNN.npz` | `GENERALIST_NOISE/RETRAINING/sim_data/` | Fixed D₀=8.0 ADS D₁=0.5, FOLD D₁=2.0; σ_loc 1-50 nm; 32 time bins |
| `CHICKENBONE_GENERALIST_meta.json` | same dir | Noise schedule, rate ranges, binning |
| `CHICKENBONE_GENERALIST_params.json` | same dir | Per-trajectory parameters |
| `CHICKENBONE_GENERALIST_events.json` | same dir | Transition events |

## 4. Experimental data — polymer brush (Fig. 5) (~0.5 GB)

| File | Source path | Description |
|------|-------------|-------------|
| `brush_trajectories.npz` | `NEW_DATA_071126/...` | 3D positions, time stamps, bin indices (brush system) |
| `brush_metadata.json` | same dir | Experimental conditions: solvent, salt, pH, labelling, frame rate, dye |
| `brush_tracking_params.txt` | same dir | MINFLUX/2D tracking parameters used |
| `brush_README.md` | (to write) | Short description of experiment and how to read the file |

## 5. Experimental data — RNA (Fig. 5) (~0.5 GB)

| File | Source path | Description |
|------|-------------|-------------|
| `rna_trajectories.npz` | `NEW_DATA_071126/...` | 3D positions, time stamps, bin indices (RNA system) |
| `rna_metadata.json` | same dir | Buffer, salt, dye, frame rate |
| `rna_tracking_params.txt` | same dir | Tracking parameters |
| `rna_README.md` | (to write) | Short description |

## 6. Figure-regeneration scripts and notebooks

| File | Source path | Description |
|------|-------------|-------------|
| `regen_fig2.py` | `GENERALIST_NOISE/FIGURE2/.../plot_figure2_same_traj_generalist.py` | Regenerate Fig. 2 panels from checkpoints + data |
| `regen_fig3.py` | `GENERALIST_NOISE/FIGURE3/plot_chickenbone_overlay.py` | Regenerate Fig. 3 |
| `regen_fig5.py` | `GENERALIST_NOISE/FIGURE5_FINAL/regen_fig5_panels.py` | Regenerate Fig. 5 |

---

## Deposit metadata (Zenodo form)

| Field | Value |
|-------|-------|
| Resource type | Dataset |
| Title | DeepFusion3D — trained models and datasets |
| Creators | Chatterjee J., Chatterjee S., Alaeen S., Berwick R., Gruebele M., Landes C. F. |
| Description | "This deposit contains the trained model checkpoints, simulation training arrays, and experimental trajectory datasets supporting the DeepFusion3D paper. See the accompanying GitHub repository (https://github.com/jagriti12/DeepFusion3D) for the code and example notebooks." |
| Keywords | single-particle tracking; deep learning; CTMC; polymer brush; RNA dynamics; noise-aware |
| Related identifiers | GitHub repo (isSupplementTo), bioRxiv preprint (isSupplementTo), JCP paper (isSupplementTo, add after acceptance) |
| License | CC-BY-4.0 |
| Funding | UIUC + UC Irvine grants listed in the paper Acknowledgements |

---

## Total estimated size

- Model checkpoints: 2 GB
- Clean training arrays: 10 GB
- Noise-aware arrays: 10 GB
- Experimental data: 1 GB
- **Total: ~23 GB** (well under Zenodo's 50 GB/record free tier)

Multi-part upload via the Zenodo web UI is fine. Save a draft before publishing.
